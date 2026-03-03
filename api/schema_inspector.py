"""Database schema introspection — database-agnostic.

Queries the information_schema (supported by PostgreSQL, MySQL, and most
relational databases) to discover tables and columns at runtime, then
formats the result as a DDL-like string suitable for LLM prompt injection.

The schema is discovered once at startup and cached.  A manual refresh
is available for long-running deployments via ``reload_schema()``.

Environment variables
---------------------
INCLUDED_TABLES : comma-separated list of table names to expose (default: all)
DB_SCHEMA_LABEL : friendly label used in the OOS guard message (default: auto)
"""

import logging
import os
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Optional allow-list: only expose specific tables to the LLM.
# E.g.  INCLUDED_TABLES=orders,customers,products
_INCLUDED_TABLES_ENV: str = os.getenv("INCLUDED_TABLES", "")
INCLUDED_TABLES: list[str] = (
    [t.strip() for t in _INCLUDED_TABLES_ENV.split(",") if t.strip()]
    if _INCLUDED_TABLES_ENV
    else []
)

# Friendly database label used in the out-of-scope guard message.
# Falls back to "the connected database" when not set.
DB_SCHEMA_LABEL: str = os.getenv("DB_SCHEMA_LABEL", "the connected database")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class ColumnInfo:
    name: str
    data_type: str
    is_nullable: bool
    column_default: str | None = None


@dataclass
class TableInfo:
    name: str
    columns: list[ColumnInfo] = field(default_factory=list)
    row_count: int | None = None
    sample_values: dict[str, list] = field(default_factory=dict)


@dataclass
class SchemaInfo:
    """Complete schema representation discovered from the live database."""

    tables: list[TableInfo] = field(default_factory=list)

    @property
    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]

    @property
    def ddl_text(self) -> str:
        """Return a DDL-like string ready to be injected into an LLM prompt."""
        return _format_ddl(self)

    def __bool__(self) -> bool:
        return bool(self.tables)


# ---------------------------------------------------------------------------
# Module-level cache
# ---------------------------------------------------------------------------

_cached_schema: SchemaInfo | None = None


def get_schema() -> SchemaInfo:
    """Return the cached schema. Must call ``load_schema()`` first."""
    if _cached_schema is None:
        raise RuntimeError(
            "Schema has not been loaded yet. Call load_schema() at startup."
        )
    return _cached_schema


async def load_schema(pool) -> SchemaInfo:
    """Introspect the live database and cache the result.

    Args:
        pool: An active asyncpg connection pool.

    Returns:
        The populated SchemaInfo object.
    """
    global _cached_schema
    logger.info("Introspecting database schema...")

    tables = await _discover_tables(pool)

    if not tables:
        logger.warning(
            "No tables found in the database. "
            "Check INCLUDED_TABLES or database permissions."
        )

    _cached_schema = SchemaInfo(tables=tables)
    logger.info(
        f"Schema loaded: {len(tables)} table(s) — "
        + ", ".join(t.name for t in tables)
    )
    return _cached_schema


async def reload_schema(pool) -> SchemaInfo:
    """Force a fresh schema introspection, discarding the cache."""
    global _cached_schema
    _cached_schema = None
    return await load_schema(pool)


# ---------------------------------------------------------------------------
# Internal introspection helpers
# ---------------------------------------------------------------------------


async def _discover_tables(pool) -> list[TableInfo]:
    """Fetch table + column metadata from information_schema."""
    async with pool.acquire() as conn:
        # ── 1. List tables ────────────────────────────────────────────────
        table_rows = await conn.fetch(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
              AND table_type   IN ('BASE TABLE', 'VIEW')
            ORDER BY table_name
            """
        )

        all_table_names = [r["table_name"] for r in table_rows]

        # Apply the optional allow-list filter
        if INCLUDED_TABLES:
            filtered = [t for t in all_table_names if t in INCLUDED_TABLES]
            skipped = set(all_table_names) - set(filtered)
            if skipped:
                logger.info(
                    f"INCLUDED_TABLES filter active — skipping: {sorted(skipped)}"
                )
            all_table_names = filtered

        if not all_table_names:
            return []

        # ── 2. Column details ─────────────────────────────────────────────
        col_rows = await conn.fetch(
            """
            SELECT
                table_name,
                column_name,
                data_type,
                is_nullable,
                column_default,
                ordinal_position
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name   = ANY($1::text[])
            ORDER BY table_name, ordinal_position
            """,
            all_table_names,
        )

        # Group columns by table
        cols_by_table: dict[str, list[ColumnInfo]] = {t: [] for t in all_table_names}
        for r in col_rows:
            cols_by_table[r["table_name"]].append(
                ColumnInfo(
                    name=r["column_name"],
                    data_type=r["data_type"],
                    is_nullable=r["is_nullable"] == "YES",
                    column_default=r["column_default"],
                )
            )

        # ── 3. Row counts ─────────────────────────────────────────────────
        tables: list[TableInfo] = []
        for table_name in all_table_names:
            try:
                count = await conn.fetchval(
                    f'SELECT COUNT(*) FROM "{table_name}"'
                )
            except Exception as e:
                logger.warning(f"Could not get row count for {table_name!r}: {e}")
                count = None

            tables.append(
                TableInfo(
                    name=table_name,
                    columns=cols_by_table.get(table_name, []),
                    row_count=count,
                )
            )

        return tables


# ---------------------------------------------------------------------------
# DDL formatter
# ---------------------------------------------------------------------------


def _format_ddl(schema: SchemaInfo) -> str:
    """Produce a DDL-like schema string for LLM prompt injection.

    Example output:
        CREATE TABLE orders (
            id INTEGER NOT NULL,
            customer_id INTEGER NOT NULL,
            total NUMERIC,
            created_at TIMESTAMP WITH TIME ZONE NOT NULL
        );  -- 12,450 rows
    """
    if not schema.tables:
        return "-- No tables found in the database."

    parts: list[str] = []
    for table in schema.tables:
        col_lines = []
        for col in table.columns:
            nullable = "" if col.is_nullable else " NOT NULL"
            col_lines.append(f"    {col.name} {col.data_type.upper()}{nullable}")

        col_block = ",\n".join(col_lines)
        ddl = f'CREATE TABLE {table.name} (\n{col_block}\n);'

        if table.row_count is not None:
            ddl += f"  -- {table.row_count:,} rows"

        parts.append(ddl)

    return "\n\n".join(parts)
