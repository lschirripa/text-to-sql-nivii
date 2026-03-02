"""Database connection pool and query execution.

Uses asyncpg for async PostgreSQL access. All generated SQL is
executed within READ ONLY transactions for safety.
"""

import asyncio

import asyncpg
import logging
import os

logger = logging.getLogger(__name__)

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://postgres:postgres@db:5432/sales_db"
)

_pool: asyncpg.Pool | None = None


async def init_pool(max_retries: int = 30, delay: float = 2.0) -> None:
    """Initialize the database connection pool with retry logic.

    PostgreSQL may still be running init scripts or restarting after
    the health check passes. This retries until the connection succeeds.
    """
    global _pool
    for attempt in range(max_retries):
        try:
            _pool = await asyncpg.create_pool(
                DATABASE_URL,
                min_size=2,
                max_size=10,
                command_timeout=30,
            )
            logger.info("Database connection pool initialized")
            return
        except (
            asyncpg.exceptions.CannotConnectNowError,
            asyncpg.exceptions.ConnectionDoesNotExistError,
            OSError,
            ConnectionRefusedError,
        ) as e:
            logger.info(
                f"Waiting for database... ({attempt + 1}/{max_retries}): {e}"
            )
            await asyncio.sleep(delay)

    raise RuntimeError(
        f"Could not connect to database after {max_retries} attempts"
    )


async def close_pool() -> None:
    """Close the database connection pool."""
    global _pool
    if _pool:
        await _pool.close()
        logger.info("Database connection pool closed")


async def execute_query(sql: str, max_rows: int = 500) -> list[dict]:
    """Execute a SQL query in a read-only transaction.

    Args:
        sql: The SQL query to execute.
        max_rows: Maximum number of rows to return (safety limit).

    Returns:
        List of result rows as dictionaries.

    Raises:
        Exception: If the query fails (syntax error, timeout, etc.)
    """
    logger.debug(f"[DB EXECUTION] Running SQL: {sql}")
    async with _pool.acquire() as conn:
        # Execute in a read-only transaction for safety —
        # prevents any INSERT/UPDATE/DELETE from model-generated SQL
        async with conn.transaction(readonly=True):
            rows = await conn.fetch(sql)
            result = [dict(row) for row in rows[:max_rows]]
            logger.info(
                f"[DB EXECUTION] Success — {len(result)} rows returned"
                f"{f' (capped from {len(rows)})' if len(rows) > max_rows else ''}"
            )
            return result


async def get_row_count() -> int:
    """Get the total number of rows in the sales table."""
    async with _pool.acquire() as conn:
        return await conn.fetchval("SELECT COUNT(*) FROM sales")


async def health_check() -> bool:
    """Check if the database is reachable and has data."""
    try:
        async with _pool.acquire() as conn:
            count = await conn.fetchval("SELECT COUNT(*) FROM sales")
            return count > 0
    except Exception:
        return False
