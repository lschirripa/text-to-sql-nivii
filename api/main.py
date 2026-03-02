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
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import QueryRequest, QueryResponse, HealthResponse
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

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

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
    """
    question = request.question.strip()
    logger.info(f"Question: {question}")

    # --- Step 1: Generate SQL ---
    system_prompt, user_prompt = build_text_to_sql_prompt(question)

    try:
        raw_response = await generate(
            prompt=user_prompt, system=system_prompt, temperature=0.1
        )
    except Exception as e:
        logger.error(f"Model generation failed: {e}")
        raise HTTPException(
            status_code=503, detail=f"Model service unavailable: {e}"
        )

    sql = extract_sql(raw_response)
    logger.info(f"Generated SQL: {sql}")

    # --- Out-of-scope guard (aovoiding overhead when model responds)---
    if sql == "NOT_APPLICABLE":
        logger.info("Question flagged as out-of-scope by model")
        return QueryResponse(
            question=question,
            generated_sql="-- Question is not related to the sales database",
            results=[],
            row_count=0,
            natural_language_answer=(
                "Sorry, I can only answer questions related to the sales database "
                "(products, transactions, revenue, waiters, etc.). "
                "Could you rephrase your question?"
            ),
        )

    # --- Step 2: Validate ---
    is_valid, validation_error = validate_sql(sql)
    if not is_valid:
        return QueryResponse(
            question=question,
            generated_sql=sql,
            results=[],
            row_count=0,
            error=f"SQL validation failed: {validation_error}",
        )

    # --- Step 3: Execute with retry loop ---
    results: list[dict] = []
    error: str | None = None
    retries_used = 0

    for attempt in range(MAX_RETRIES + 1):
        try:
            results = await execute_query(sql)
            error = None
            break
        except Exception as e:
            error = str(e)
            logger.warning(
                f"SQL execution failed (attempt {attempt + 1}/{MAX_RETRIES + 1}): {error}"
            )

            if attempt < MAX_RETRIES:
                # Retry: feed the error back to the model
                retry_system, retry_prompt = build_retry_prompt(
                    question, sql, error
                )
                try:
                    raw_response = await generate(
                        prompt=retry_prompt,
                        system=retry_system,
                        temperature=0.1,
                    )
                    sql = extract_sql(raw_response)
                    retries_used = attempt + 1
                    logger.info(f"Retry SQL (attempt {retries_used + 1}): {sql}")

                    # Re-validate the retry SQL
                    is_valid, validation_error = validate_sql(sql)
                    if not is_valid:
                        error = f"Retry SQL validation failed: {validation_error}"
                        break
                except Exception as gen_err:
                    logger.error(f"Retry generation failed: {gen_err}")
                    break

    if error:
        return QueryResponse(
            question=question,
            generated_sql=sql,
            results=[],
            row_count=0,
            error=f"Query failed after {retries_used + 1} attempt(s): {error}",
            retries_used=retries_used,
        )

    # --- Step 4: Serialize results ---
    serialized = _serialize_results(results)

    # --- Step 5: Natural language translation (bonus task) ---
    nl_answer: str | None = None
    try:
        nl_system, nl_prompt = build_nl_translation_prompt(
            question, sql, serialized
        )
        nl_answer = await generate(
            prompt=nl_prompt, system=nl_system, temperature=0.3, max_tokens=256
        )
        nl_answer = nl_answer.strip()
    except Exception as e:
        logger.warning(f"NL translation failed (non-critical): {e}")

    logger.info(
        f"Success — {len(serialized)} rows returned, retries={retries_used}"
    )

    return QueryResponse(
        question=question,
        generated_sql=sql,
        results=serialized,
        row_count=len(serialized),
        natural_language_answer=nl_answer,
        retries_used=retries_used,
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
