"""FastAPI application — orchestrates DB queries and Ollama model inference.

Endpoints:
    POST /query   — Receive a natural language question, generate SQL, execute, return results
    GET  /health  — System health check (DB + Ollama connectivity)
    GET  /schema  — Return the database schema discovered at startup (for debugging / transparency)

The API is database-agnostic: the schema is introspected from the live
database at startup via schema_inspector.py and injected into every prompt.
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

from models import QueryRequest, QueryResponse, HealthResponse, TimingInfo, TokenUsage
from database import (
    init_pool,
    close_pool,
    execute_query,
    get_pool,
    health_check as db_health_check,
)
from ollama_client import (
    generate,
    pull_model,
    wait_for_ollama,
    health_check as ollama_health_check,
    LLMResult,
)
from prompts import (
    build_text_to_sql_prompt,
    build_nl_translation_prompt,
    build_retry_prompt,
    extract_sql,
    validate_sql,
    FEW_SHOT_EXAMPLES,
    SCHEMA_NOTES,
)
from schema_inspector import load_schema, get_schema, DB_SCHEMA_LABEL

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

    # 2. Introspect the live database schema (database-agnostic)
    schema = await load_schema(get_pool())
    logger.info(
        f"Database ready — {len(schema.tables)} table(s) discovered: "
        + ", ".join(schema.table_names)
    )

    # 2b. Log few-shot and schema notes status (the import-time logs in
    #     prompts.py fire before logging.basicConfig, so repeat here)
    if FEW_SHOT_EXAMPLES:
        logger.info(
            f"Few-shot examples: {len(FEW_SHOT_EXAMPLES)} loaded — "
            + ", ".join(ex["question"][:50] for ex in FEW_SHOT_EXAMPLES)
        )
    else:
        logger.warning("Few-shot examples: NONE (FEW_SHOT_FILE not set or empty)")

    if SCHEMA_NOTES:
        logger.info(f"Schema notes: loaded ({len(SCHEMA_NOTES)} chars)")
    else:
        logger.info("Schema notes: NONE (SCHEMA_NOTES_FILE not set or empty)")

    # 3. Wait for Ollama server and ensure model is downloaded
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
        "executes them against any connected database, and returns "
        "human-readable answers. The schema is discovered automatically "
        "from the live database at startup."
    ),
    version="2.0.0",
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
    """Return database metadata: active dataset, discovered schema, and example questions."""
    return {
        "dataset": os.getenv("DATASET", "sales"),
        "schema": get_schema().ddl_text,
        "tables": get_schema().table_names,
        "example_questions": [ex["question"] for ex in FEW_SHOT_EXAMPLES],
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process a natural language question.

    Pipeline:  question → SQL → validate → execute (with retries) → NL answer
    Logging checkpoints [1]–[8] match the spec.
    """
    request_start = time.perf_counter()
    question = request.question.strip()

    # [1] Request received
    logger.info(f"[REQUEST RECEIVED] question={question!r}")

    # [2]-[4] Generate SQL from natural language
    sql, sql_gen_time, sql_llm = await _generate_sql(question)

    # Validate the generated SQL
    is_valid, validation_error = validate_sql(sql)
    if not is_valid:
        logger.warning(f"[SQL VALIDATION FAILED] {validation_error}")
        return _early_response(
            question=question,
            sql=sql,
            error=f"SQL validation failed: {validation_error}",
            sql_gen_time=sql_gen_time,
            request_start=request_start,
            llm_results=[sql_llm],
        )

    # Out-of-scope guard
    if sql == "NOT_APPLICABLE":
        logger.info("[OUT OF SCOPE] Question not related to the connected database")
        return _early_response(
            question=question,
            sql="-- Question is not related to the connected database",
            nl_answer=(
                f"Sorry, I can only answer questions related to {DB_SCHEMA_LABEL}. "
                "Could you rephrase your question?"
            ),
            sql_gen_time=sql_gen_time,
            request_start=request_start,
            llm_results=[sql_llm],
        )

    # [5]-[6] Execute against the database (with retry loop)
    rows, sql, db_time, retries_used, exec_error, retry_llms = (
        await _execute_with_retries(question, sql)
    )
    if exec_error:
        return _early_response(
            question=question,
            sql=sql,
            error=f"Query failed after {retries_used + 1} attempt(s): {exec_error}",
            sql_gen_time=sql_gen_time,
            db_time=db_time,
            retries_used=retries_used,
            request_start=request_start,
            llm_results=[sql_llm] + retry_llms,
        )

    serialized = _serialize_results(rows)

    # [7] Translate query results to a natural language answer
    nl_answer, nl_gen_time, nl_llm = await _translate_to_nl(question, sql, serialized)

    # [8] Build and return success response
    all_llms = [sql_llm] + retry_llms + ([nl_llm] if nl_llm else [])
    token_usage = _compute_token_usage(all_llms)

    total_time = time.perf_counter() - request_start
    logger.info(
        f"[FINAL RESPONSE] question={question!r} | rows={len(serialized)} | "
        f"retries={retries_used} | has_nl_answer={nl_answer is not None} | "
        f"tokens={token_usage.total_tokens} | "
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
        token_usage=token_usage,
    )


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------


async def _generate_sql(question: str) -> tuple[str, float, LLMResult]:
    """[2]-[4] Build the text-to-SQL prompt, call the LLM, extract SQL.

    Returns:
        (sql, sql_gen_time, llm_result) — extracted SQL, wall-clock time, and LLM metadata.
    Raises:
        HTTPException 503 if the model is unreachable.
    """
    schema_ddl = get_schema().ddl_text
    system_prompt, user_prompt = build_text_to_sql_prompt(question, schema=schema_ddl)

    # [2] Prompt assembly
    logger.debug(
        f"[PROMPT ASSEMBLY] System prompt ({len(system_prompt)} chars):\n"
        f"{system_prompt}\n"
        f"--- END SYSTEM PROMPT ---"
    )
    logger.debug(
        f"[PROMPT ASSEMBLY] User prompt ({len(user_prompt)} chars):\n"
        f"{user_prompt}\n"
        f"--- END USER PROMPT ---"
    )

    # Call Ollama
    try:
        t0 = time.perf_counter()
        llm = await generate(
            prompt=user_prompt, system=system_prompt, temperature=0.1
        )
        sql_gen_time = time.perf_counter() - t0
    except Exception as e:
        logger.error(f"[LLM ERROR] Model generation failed: {e}")
        raise HTTPException(
            status_code=503, detail=f"Model service unavailable: {e}"
        )

    # [3] Raw LLM response
    logger.debug(
        f"[LLM RAW RESPONSE] ({len(llm.text)} chars) "
        f"{llm.text[:120]!r}..."
    )
    tps = f", {llm.tokens_per_second:.1f} tok/s" if llm.tokens_per_second else ""
    logger.info(
        f"[LLM TIMING] SQL generation took {sql_gen_time:.2f}s | "
        f"tokens: prompt={llm.prompt_tokens}, completion={llm.completion_tokens}, "
        f"total={llm.prompt_tokens + llm.completion_tokens}{tps}"
    )

    # [4] Extract and log parsed SQL
    sql = extract_sql(llm.text)
    logger.info(f"[PARSED SQL] {sql}")

    return sql, sql_gen_time, llm


async def _execute_with_retries(
    question: str,
    sql: str,
) -> tuple[list[dict], str, float | None, int, str | None, list[LLMResult]]:
    """[5]-[6] Execute SQL against PostgreSQL, retrying on failure.

    On a DB error the failed SQL and error message are fed back to the LLM
    so it can self-correct (up to MAX_RETRIES times).

    Returns:
        (rows, final_sql, db_time, retries_used, error, retry_llm_results)
        - *rows* is empty when an error persists.
        - *final_sql* may differ from the input if a retry rewrote it.
        - *retry_llm_results* contains LLMResult from each retry call.
    """
    retries_used = 0
    db_time: float | None = None
    error: str | None = None
    retry_llms: list[LLMResult] = []

    for attempt in range(MAX_RETRIES + 1):
        # [5] Attempt database execution
        try:
            t0 = time.perf_counter()
            rows = await execute_query(sql)
            db_time = time.perf_counter() - t0
            logger.info(f"[DB TIMING] Query executed in {db_time:.3f}s")
            return rows, sql, db_time, retries_used, None, retry_llms
        except Exception as e:
            error = str(e)
            logger.error(
                f"[DB EXECUTION ERROR] Attempt {attempt + 1}/{MAX_RETRIES + 1} "
                f"| DB error: {error}"
            )

        # No more retries left — break with the error
        if attempt >= MAX_RETRIES:
            break

        # [6] Retry: feed error back to the model for self-correction
        retries_used = attempt + 1
        sql, retry_ok, retry_llm = await _retry_sql_generation(
            question, sql, error, retries_used
        )
        if retry_llm:
            retry_llms.append(retry_llm)
        if not retry_ok:
            error = f"Retry SQL validation failed"
            break

    return [], sql, db_time, retries_used, error, retry_llms


async def _retry_sql_generation(
    question: str,
    failed_sql: str,
    db_error: str,
    retry_num: int,
) -> tuple[str, bool, LLMResult | None]:
    """Ask the LLM to fix a failed SQL query using the DB error as context.

    Returns:
        (new_sql, is_valid, llm_result) — the corrected SQL, validation status,
        and LLM metadata (None if the call itself failed).
    """
    schema_ddl = get_schema().ddl_text
    retry_system, retry_prompt = build_retry_prompt(
        question, failed_sql, db_error, schema=schema_ddl
    )
    logger.warning(
        f"[RETRY {retry_num}/{MAX_RETRIES}] "
        f"Feeding error back to model "
        f"(retry prompt: {len(retry_prompt)} chars, schema + error context injected)"
    )

    try:
        t0 = time.perf_counter()
        llm = await generate(
            prompt=retry_prompt, system=retry_system, temperature=0.1
        )
        retry_gen_time = time.perf_counter() - t0

        logger.debug(
            f"[RETRY LLM RAW RESPONSE] ({len(llm.text)} chars) "
            f"{llm.text[:120]!r}..."
        )
        tps = f", {llm.tokens_per_second:.1f} tok/s" if llm.tokens_per_second else ""
        logger.info(
            f"[LLM TIMING] Retry generation took {retry_gen_time:.2f}s | "
            f"tokens: prompt={llm.prompt_tokens}, completion={llm.completion_tokens}, "
            f"total={llm.prompt_tokens + llm.completion_tokens}{tps}"
        )

        new_sql = extract_sql(llm.text)
        logger.info(f"[RETRY PARSED SQL] Attempt {retry_num + 1}: {new_sql}")

        # Validate the corrected SQL
        is_valid, validation_error = validate_sql(new_sql)
        if not is_valid:
            logger.warning(f"[RETRY VALIDATION FAILED] {validation_error}")
            return new_sql, False, llm

        return new_sql, True, llm

    except Exception as e:
        logger.error(f"[RETRY LLM ERROR] {e}")
        return failed_sql, False, None


async def _translate_to_nl(
    question: str,
    sql: str,
    results: list[dict],
) -> tuple[str | None, float | None, LLMResult | None]:
    """[7] Ask the LLM to translate SQL results into a human-readable answer.

    Returns:
        (nl_answer, nl_gen_time, llm_result) — all None if translation fails.
    """
    try:
        nl_system, nl_prompt = build_nl_translation_prompt(question, sql, results)
        logger.debug(
            f"[NL TRANSLATION] Prompt assembled "
            f"(system={len(nl_system)} chars, user={len(nl_prompt)} chars, "
            f"results + question injected)"
        )

        t0 = time.perf_counter()
        llm = await generate(
            prompt=nl_prompt, system=nl_system, temperature=0.3, max_tokens=256
        )
        nl_gen_time = time.perf_counter() - t0

        logger.debug(
            f"[NL TRANSLATION] Raw response ({len(llm.text)} chars): "
            f"{llm.text[:120]!r}..."
        )
        tps = f", {llm.tokens_per_second:.1f} tok/s" if llm.tokens_per_second else ""
        logger.info(
            f"[LLM TIMING] NL translation took {nl_gen_time:.2f}s | "
            f"tokens: prompt={llm.prompt_tokens}, completion={llm.completion_tokens}, "
            f"total={llm.prompt_tokens + llm.completion_tokens}{tps}"
        )
        return llm.text.strip(), nl_gen_time, llm

    except Exception as e:
        logger.warning(f"[NL TRANSLATION ERROR] {e}")
        return None, None, None


# ---------------------------------------------------------------------------
# Response builders
# ---------------------------------------------------------------------------


def _compute_token_usage(llm_results: list[LLMResult]) -> TokenUsage:
    """Aggregate token metrics across all LLM calls in a request."""
    total_prompt = sum(r.prompt_tokens for r in llm_results)
    total_completion = sum(r.completion_tokens for r in llm_results)
    total_eval_ns = sum(r.eval_duration_ns for r in llm_results)

    tps: float | None = None
    if total_eval_ns > 0 and total_completion > 0:
        tps = round(total_completion / (total_eval_ns / 1e9), 1)

    return TokenUsage(
        prompt_tokens=total_prompt,
        completion_tokens=total_completion,
        total_tokens=total_prompt + total_completion,
        tokens_per_second=tps,
    )


def _early_response(
    *,
    question: str,
    sql: str,
    sql_gen_time: float,
    request_start: float,
    error: str | None = None,
    nl_answer: str | None = None,
    db_time: float | None = None,
    retries_used: int = 0,
    llm_results: list[LLMResult] | None = None,
) -> QueryResponse:
    """Build a QueryResponse for early-exit paths (validation, OOS, DB errors).

    Logs the [8] FINAL RESPONSE checkpoint before returning.
    """
    total_time = time.perf_counter() - request_start
    token_usage = _compute_token_usage(llm_results) if llm_results else None

    logger.info(
        f"[FINAL RESPONSE] question={question!r} | "
        f"error={error!r} | retries={retries_used} | "
        f"total_time={total_time:.2f}s"
    )

    return QueryResponse(
        question=question,
        generated_sql=sql,
        results=[],
        row_count=0,
        error=error,
        natural_language_answer=nl_answer,
        retries_used=retries_used,
        timing=TimingInfo(
            sql_generation=round(sql_gen_time, 3),
            db_execution=round(db_time, 3) if db_time is not None else None,
            total=round(total_time, 3),
        ),
        token_usage=token_usage,
    )


# ---------------------------------------------------------------------------
# Serialization helpers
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
