"""FastAPI application — orchestrates DB queries and Ollama model inference.

Endpoints:
    POST /query   — Receive a natural language question, generate SQL, execute, return results
    GET  /health  — System health check (DB + Ollama connectivity)
    GET  /schema  — Return the database schema (for debugging / transparency)
"""

import decimal
import datetime
import logging
import os
import sys
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import QueryRequest, QueryResponse, HealthResponse, TimingInfo
from database import (
    init_pool,
    close_pool,
    execute_query,
    get_row_count,
    health_check as db_health_check,
)
from ollama_client import (
    generate,
    pull_model,
    wait_for_ollama,
    health_check as ollama_health_check,
)
from prompts import (
    build_text_to_sql_prompt,
    build_nl_translation_prompt,
    build_retry_prompt,
    extract_sql,
    validate_sql,
    TABLE_SCHEMA,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LOG_LEVEL = os.getenv("LOG_LEVEL", "DEBUG").upper()

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
    force=True,  # Override any pre-existing config from uvicorn
)

# Suppress noisy third-party loggers so our pipeline logs stay readable
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("uvicorn.access").setLevel(logging.INFO)
logging.getLogger("asyncpg").setLevel(logging.INFO)

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("MODEL_NAME", "qwen2.5-coder:7b")
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))

# ---------------------------------------------------------------------------
# Application lifespan (startup / shutdown)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup and shutdown tasks."""
    logger.info("=== Starting Text-to-SQL API ===")

    # 1. Initialize database connection pool
    await init_pool()
    row_count = await get_row_count()
    logger.info(f"Database ready — {row_count:,} rows in sales table")

    # 2. Wait for Ollama server and ensure model is downloaded
    await wait_for_ollama()
    await pull_model()
    logger.info("Model ready — API is now accepting requests")

    yield

    # Shutdown
    await close_pool()
    logger.info("=== API shut down ===")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Text-to-SQL API",
    description=(
        "Translates natural language questions into SQL queries, "
        "executes them against a sales database, and returns "
        "human-readable answers."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
async def health():
    """System health check."""
    db_ok = await db_health_check()
    ollama_ok = await ollama_health_check()
    return HealthResponse(
        status="healthy" if (db_ok and ollama_ok) else "degraded",
        database="connected" if db_ok else "disconnected",
        ollama="connected" if ollama_ok else "disconnected",
        model=MODEL_NAME,
    )


@app.get("/schema")
async def schema():
    """Return the database schema for debugging / transparency."""
    return {"schema": TABLE_SCHEMA}


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process a natural language question.

    Pipeline:
        1. Generate SQL via Ollama (text-to-SQL)
        2. Validate the generated SQL
        3. Execute against PostgreSQL (read-only)
        4. On failure → retry with error context (up to MAX_RETRIES)
        5. Translate results to natural language (bonus task)

    Logging checkpoints are annotated [1]–[8] to match the spec.
    """
    request_start = time.perf_counter()
    question = request.question.strip()

    # ── [1] Request Received ─────────────────────────────────────────
    logger.info(f"[REQUEST RECEIVED] question={question!r}")

    # ── Build text-to-SQL prompt ─────────────────────────────────────
    system_prompt, user_prompt = build_text_to_sql_prompt(question)

    # ── [2] Prompt Assembly ──────────────────────────────────────────
    logger.debug(
        f"[PROMPT ASSEMBLY] System prompt assembled "
        f"({len(system_prompt)} chars, schema + rules + few-shot injected)"
    )
    logger.debug(
        f"[PROMPT ASSEMBLY] User prompt assembled "
        f"({len(user_prompt)} chars) for question={question!r}"
    )

    # ── Call Ollama for SQL generation ───────────────────────────────
    try:
        t0 = time.perf_counter()
        raw_response = await generate(
            prompt=user_prompt, system=system_prompt, temperature=0.1
        )
        sql_gen_time = time.perf_counter() - t0
    except Exception as e:
        logger.error(f"[LLM ERROR] Model generation failed: {e}")
        raise HTTPException(
            status_code=503, detail=f"Model service unavailable: {e}"
        )

    # ── [3] LLM SQL Generation (raw) ────────────────────────────────
    logger.debug(f"[LLM RAW RESPONSE] ({len(raw_response)} chars) {raw_response[:120]!r}...")
    logger.info(f"[LLM TIMING] SQL generation took {sql_gen_time:.2f}s")

    sql = extract_sql(raw_response)

    # ── [4] Parsed SQL ───────────────────────────────────────────────
    logger.info(f"[PARSED SQL] {sql}")

    # ── Validate ─────────────────────────────────────────────────────
    is_valid, validation_error = validate_sql(sql)
    if not is_valid:
        logger.warning(f"[SQL VALIDATION FAILED] {validation_error}")
        total_time = time.perf_counter() - request_start
        response = QueryResponse(
            question=question,
            generated_sql=sql,
            results=[],
            row_count=0,
            error=f"SQL validation failed: {validation_error}",
            timing=TimingInfo(
                sql_generation=round(sql_gen_time, 3),
                total=round(total_time, 3),
            ),
        )
        # ── [8] Final Response ───────────────────────────────────────
        logger.info(
            f"[FINAL RESPONSE] question={question!r} | error={validation_error!r} | "
            f"total_time={total_time:.2f}s"
        )
        return response
    
    # ── Out-of-scope guard ───────────────────────────────────────────
    if sql == "NOT_APPLICABLE":
        logger.info("[OUT OF SCOPE] Question not related to sales database")
        total_time = time.perf_counter() - request_start
        response = QueryResponse(
            question=question,
            generated_sql="-- Question is not related to the sales database",
            results=[],
            row_count=0,
            natural_language_answer=(
                "Sorry, I can only answer questions related to the sales database "
                "(products, transactions, revenue, waiters, etc.). "
                "Could you rephrase your question?"
            ),
            timing=TimingInfo(
                sql_generation=round(sql_gen_time, 3),
                total=round(total_time, 3),
            ),
        )
        # ── [8] Final Response ───────────────────────────────────────
        logger.info(
            f"[FINAL RESPONSE] question={question!r} | out_of_scope=True | "
            f"total_time={total_time:.2f}s"
        )
        return response

    # ── Execute with retry loop ──────────────────────────────────────
    results: list[dict] = []
    error: str | None = None
    retries_used = 0
    db_time: float | None = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            # ── [5] Database Execution (success logged in database.py) ──
            t0 = time.perf_counter()
            results = await execute_query(sql)
            db_time = time.perf_counter() - t0
            logger.info(f"[DB TIMING] Query executed in {db_time:.3f}s")
            error = None
            break
        except Exception as e:
            error = str(e)
            # ── [5] Database Execution — error ───────────────────────
            logger.error(
                f"[DB EXECUTION ERROR] Attempt {attempt + 1}/{MAX_RETRIES + 1} "
                f"| PostgreSQL error: {error}"
            )

            if attempt < MAX_RETRIES:
                retries_used = attempt + 1
                retry_system, retry_prompt = build_retry_prompt(
                    question, sql, error
                )
                # ── [6] Retry Loop Trigger ───────────────────────────
                logger.warning(
                    f"[RETRY {retries_used}/{MAX_RETRIES}] "
                    f"Feeding error back to model "
                    f"(retry prompt: {len(retry_prompt)} chars, schema + error context injected)"
                )
                try:
                    t0 = time.perf_counter()
                    raw_response = await generate(
                        prompt=retry_prompt,
                        system=retry_system,
                        temperature=0.1,
                    )
                    retry_gen_time = time.perf_counter() - t0
                    # Log raw retry response at DEBUG
                    logger.debug(
                        f"[RETRY LLM RAW RESPONSE] ({len(raw_response)} chars) "
                        f"{raw_response[:120]!r}..."
                    )
                    logger.info(
                        f"[LLM TIMING] Retry generation took {retry_gen_time:.2f}s"
                    )
                    sql = extract_sql(raw_response)
                    logger.info(f"[RETRY PARSED SQL] Attempt {retries_used + 1}: {sql}")

                    # Re-validate the retry SQL
                    is_valid, validation_error = validate_sql(sql)
                    if not is_valid:
                        error = f"Retry SQL validation failed: {validation_error}"
                        logger.warning(
                            f"[RETRY VALIDATION FAILED] {validation_error}"
                        )
                        break
                except Exception as gen_err:
                    logger.error(f"[RETRY LLM ERROR] {gen_err}")
                    break

    if error:
        total_time = time.perf_counter() - request_start
        response = QueryResponse(
            question=question,
            generated_sql=sql,
            results=[],
            row_count=0,
            error=f"Query failed after {retries_used + 1} attempt(s): {error}",
            retries_used=retries_used,
            timing=TimingInfo(
                sql_generation=round(sql_gen_time, 3),
                db_execution=round(db_time, 3) if db_time is not None else None,
                total=round(total_time, 3),
            ),
        )
        # ── [8] Final Response ───────────────────────────────────────
        logger.info(
            f"[FINAL RESPONSE] question={question!r} | rows=0 | "
            f"retries={retries_used} | error={error!r} | "
            f"total_time={total_time:.2f}s"
        )
        return response

    # ── Serialize results ────────────────────────────────────────────
    serialized = _serialize_results(results)

    # ── Natural language translation (bonus task) ────────────────────
    nl_answer: str | None = None
    nl_gen_time: float | None = None
    try:
        nl_system, nl_prompt = build_nl_translation_prompt(
            question, sql, serialized
        )
        # ── [7] NL Translation — prompt ──────────────────────────────
        logger.debug(
            f"[NL TRANSLATION] Prompt assembled "
            f"(system={len(nl_system)} chars, user={len(nl_prompt)} chars, "
            f"results + question injected)"
        )

        t0 = time.perf_counter()
        nl_raw = await generate(
            prompt=nl_prompt, system=nl_system, temperature=0.3, max_tokens=256
        )
        nl_gen_time = time.perf_counter() - t0
        # ── [7] NL Translation — raw response ────────────────────────
        logger.debug(f"[NL TRANSLATION] Raw response ({len(nl_raw)} chars): {nl_raw[:120]!r}...")
        logger.info(f"[LLM TIMING] NL translation took {nl_gen_time:.2f}s")
        nl_answer = nl_raw.strip()
    except Exception as e:
        logger.warning(f"[NL TRANSLATION ERROR] {e}")

    # ── [8] Final Response ───────────────────────────────────────────
    total_time = time.perf_counter() - request_start
    logger.info(
        f"[FINAL RESPONSE] question={question!r} | rows={len(serialized)} | "
        f"retries={retries_used} | has_nl_answer={nl_answer is not None} | "
        f"total_time={total_time:.2f}s"
    )

    return QueryResponse(
        question=question,
        generated_sql=sql,
        results=serialized,
        row_count=len(serialized),
        natural_language_answer=nl_answer,
        retries_used=retries_used,
        timing=TimingInfo(
            sql_generation=round(sql_gen_time, 3),
            db_execution=round(db_time, 3) if db_time is not None else None,
            nl_translation=round(nl_gen_time, 3) if nl_gen_time is not None else None,
            total=round(total_time, 3),
        ),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _serialize_results(results: list[dict]) -> list[dict]:
    """Convert database types (Decimal, date, etc.) to JSON-safe types."""
    serialized = []
    for row in results:
        new_row = {}
        for key, value in row.items():
            if isinstance(value, decimal.Decimal):
                # Preserve integer representation when possible
                new_row[key] = (
                    int(value) if value == value.to_integral_value() else float(value)
                )
            elif isinstance(value, datetime.date):
                new_row[key] = value.isoformat()
            elif isinstance(value, datetime.timedelta):
                new_row[key] = str(value)
            else:
                new_row[key] = value
        serialized.append(new_row)
    return serialized
