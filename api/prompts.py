"""Prompting engine for text-to-SQL generation — database-agnostic.

The schema injected into every prompt is discovered dynamically at startup
by schema_inspector.py and passed in by the caller. No table names or
domain-specific knowledge are hardcoded here.

Implements the quality mitigation strategy:
1. Full schema injection (every request sees the live DDL)
2. Optional schema notes (loaded from SCHEMA_NOTES_FILE — semantic hints per dataset)
3. Optional few-shot examples (loaded from FEW_SHOT_FILE env var or empty)
4. Constrained output format (SQL only, no markdown)
5. SQL extraction and cleanup (strips markdown, fixes formatting)
6. Retry prompt (feeds DB errors back to the model for self-correction)

Environment variables
---------------------
FEW_SHOT_FILE      : path to a JSON file containing few-shot examples.
                     Format: [{"question": "...", "sql": "..."}, ...]
                     When not set, no few-shot examples are injected.
SCHEMA_NOTES_FILE  : path to a plain-text file with dataset-specific semantic
                     hints (column meanings, table usage guidance, etc.).
                     Appended to the DDL schema in every prompt.
                     When not set, no notes are injected.
"""

import json
import logging
import os
import re

import sqlparse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional schema notes — loaded from an external file at import time
# ---------------------------------------------------------------------------

SCHEMA_NOTES_FILE: str = os.getenv("SCHEMA_NOTES_FILE", "")
SCHEMA_NOTES: str = ""

if SCHEMA_NOTES_FILE:
    try:
        with open(SCHEMA_NOTES_FILE) as _f:
            SCHEMA_NOTES = _f.read().strip()
        logger.info(
            f"Loaded schema notes from {SCHEMA_NOTES_FILE!r} ({len(SCHEMA_NOTES)} chars)"
        )
    except Exception as _e:
        logger.warning(f"Could not load SCHEMA_NOTES_FILE={SCHEMA_NOTES_FILE!r}: {_e}")

# ---------------------------------------------------------------------------
# Optional few-shot examples — loaded from an external file at import time
# ---------------------------------------------------------------------------

FEW_SHOT_FILE: str = os.getenv("FEW_SHOT_FILE", "")
FEW_SHOT_EXAMPLES: list[dict] = []

if FEW_SHOT_FILE:
    try:
        with open(FEW_SHOT_FILE) as _f:
            FEW_SHOT_EXAMPLES = json.load(_f)
        logger.info(
            f"Loaded {len(FEW_SHOT_EXAMPLES)} few-shot examples from {FEW_SHOT_FILE!r}"
        )
    except Exception as _e:
        logger.warning(f"Could not load FEW_SHOT_FILE={FEW_SHOT_FILE!r}: {_e}")

# ---------------------------------------------------------------------------
# System prompts — schema-agnostic, schema injected at call time
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_SQL = """You are a PostgreSQL SQL expert. Given a natural language question and a database schema, generate a SQL query that answers the question.

DATABASE SCHEMA:
{schema}

RULES:
1. Output ONLY the SQL query. No explanations, no markdown, no code blocks, no comments.
2. Use ONLY the tables and columns listed in the schema above.
3. Always end your query with a semicolon.
4. Use LIMIT when returning "top N" results.
5. Do NOT reference tables or columns that are not in the schema.
6. When filtering on text columns, use LOWER(column) LIKE '%keyword%' for case-insensitive search.
7. For counting distinct entities use COUNT(DISTINCT column).
8. If the question is NOT related to the data described in the schema, output ONLY the word: NOT_APPLICABLE"""


SYSTEM_PROMPT_NL = """You are a helpful assistant that converts SQL query results into clear, human-readable answers.

RULES:
1. Be concise — answer in 1-3 sentences.
2. Include specific numbers, names, and values from the results.
3. Format large numbers with commas for readability (e.g., 1,234,567).
4. If results are empty, say no data was found.
5. Do NOT mention SQL, tables, columns, or technical details.
6. Answer in the same language as the original question."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _enrich_schema(schema: str) -> str:
    """Append dataset-specific schema notes to the DDL text (if loaded)."""
    if SCHEMA_NOTES:
        return f"{schema}\n\n{SCHEMA_NOTES}"
    return schema


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------


def build_text_to_sql_prompt(
    question: str,
    schema: str,
    few_shots: list[dict] | None = None,
) -> tuple[str, str]:
    """Build the system + user prompts for text-to-SQL generation.

    Args:
        question:  The natural language question from the user.
        schema:    DDL-like schema text from schema_inspector (injected at runtime).
        few_shots: Optional list of {"question": ..., "sql": ...} dicts.
                   Defaults to the module-level FEW_SHOT_EXAMPLES.

    Returns:
        (system_prompt, user_prompt) tuple.
    """
    system = SYSTEM_PROMPT_SQL.format(schema=_enrich_schema(schema))

    examples = few_shots if few_shots is not None else FEW_SHOT_EXAMPLES

    if examples:
        examples_block = "\n\n".join(
            f"Question: {ex['question']}\nSQL: {ex['sql']}" for ex in examples
        )
        user_prompt = f"""{examples_block}

Question: {question}
SQL:"""
    else:
        user_prompt = f"Question: {question}\nSQL:"

    return system, user_prompt


def build_nl_translation_prompt(
    question: str, sql: str, results: list[dict]
) -> tuple[str, str]:
    """Build prompt for translating SQL results to natural language.

    Returns:
        (system_prompt, user_prompt) tuple
    """
    if not results:
        results_text = "No results found."
    else:
        # Limit results shown to the model to avoid exceeding context
        display = results[:20]
        results_text = str(display)
        if len(results) > 20:
            results_text += f"\n... and {len(results) - 20} more rows."

    user_prompt = f"""Original question: {question}

SQL query executed:
{sql}

Query results:
{results_text}

Provide a clear, natural language answer to the original question based on these results."""

    return SYSTEM_PROMPT_NL, user_prompt


def build_retry_prompt(
    question: str,
    failed_sql: str,
    error: str,
    schema: str,
) -> tuple[str, str]:
    """Build a retry prompt when generated SQL fails execution.

    Args:
        question:   The original user question.
        failed_sql: The SQL that caused the error.
        error:      The database error message.
        schema:     DDL-like schema text (same as used in the initial prompt).

    Returns:
        (system_prompt, user_prompt) tuple.
    """
    system = SYSTEM_PROMPT_SQL.format(schema=_enrich_schema(schema))

    user_prompt = f"""The following SQL query was generated for the question but failed:

Question: {question}
Failed SQL: {failed_sql}
Error: {error}

Generate a corrected SQL query. Output ONLY the SQL query.
SQL:"""

    return system, user_prompt


# ---------------------------------------------------------------------------
# SQL extraction and validation
# ---------------------------------------------------------------------------


def extract_sql(raw_response: str) -> str:
    """Extract and clean a SQL query from the model's raw response.

    Handles common model output issues:
    - Out-of-scope questions (returns NOT_APPLICABLE sentinel)
    - Markdown code blocks (```sql ... ```)
    - Leading "SQL:" prefix
    - Extra whitespace / newlines
    - Missing trailing semicolon
    """
    sql = raw_response.strip()

    # Detect out-of-scope sentinel from the model
    if "NOT_APPLICABLE" in sql.upper().replace(" ", "_"):
        return "NOT_APPLICABLE"

    # Remove markdown code fences
    sql = re.sub(r"^```(?:sql)?\s*", "", sql)
    sql = re.sub(r"\s*```$", "", sql)
    sql = sql.strip()

    # Remove leading "SQL:" prefix (case-insensitive)
    sql = re.sub(r"^(?:SQL|sql)\s*:\s*", "", sql)
    sql = sql.strip()

    # Take only the first SQL statement if multiple were generated
    parsed = sqlparse.parse(sql)
    if parsed:
        sql = str(parsed[0]).strip()

    # Ensure trailing semicolon
    if sql and not sql.endswith(";"):
        sql += ";"

    return sql


def validate_sql(sql: str) -> tuple[bool, str]:
    """Basic SQL validation before execution.

    Returns:
        (is_valid, error_message) tuple
    """
    if not sql or sql == ";":
        return False, "Empty SQL query"

    # Check it parses
    parsed = sqlparse.parse(sql)
    if not parsed:
        return False, "Could not parse SQL"

    # Block dangerous statements (extra safety on top of read-only transaction)
    first_token = parsed[0].get_type()
    if first_token in ("DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "CREATE", "TRUNCATE"):
        return False, f"Blocked dangerous SQL statement type: {first_token}"

    return True, ""
