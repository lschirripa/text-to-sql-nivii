"""Unit tests for prompts.py — SQL extraction, validation, and prompt builders.

These are pure-function tests: no async, no mocking, no external dependencies.
They verify the prompt-engineering and SQL-cleaning logic that sits between
the LLM's raw output and the database execution layer.

Since the schema is now injected dynamically, a minimal fake schema is used
in tests that exercise prompt assembly.
"""

import pytest

from prompts import (
    extract_sql,
    validate_sql,
    build_text_to_sql_prompt,
    build_nl_translation_prompt,
    build_retry_prompt,
)

# Minimal fake schema used across prompt-building tests.
FAKE_SCHEMA = (
    "CREATE TABLE orders (\n"
    "    id INTEGER NOT NULL,\n"
    "    customer VARCHAR NOT NULL,\n"
    "    total NUMERIC NOT NULL\n"
    ");"
)

# Minimal few-shot examples used across prompt-building tests.
FAKE_FEW_SHOTS = [
    {"question": "How many orders?", "sql": "SELECT COUNT(*) FROM orders;"},
]


# ---------------------------------------------------------------------------
# extract_sql
# ---------------------------------------------------------------------------


class TestExtractSQL:
    """Verify SQL extraction handles all common LLM output formats."""

    def test_simple_select(self):
        raw = "SELECT COUNT(*) FROM sales_clean;"
        assert extract_sql(raw) == "SELECT COUNT(*) FROM sales_clean;"

    def test_markdown_code_block_with_language(self):
        raw = "```sql\nSELECT * FROM sales_clean;\n```"
        assert extract_sql(raw) == "SELECT * FROM sales_clean;"

    def test_markdown_code_block_no_language(self):
        raw = "```\nSELECT * FROM sales_clean;\n```"
        assert extract_sql(raw) == "SELECT * FROM sales_clean;"

    def test_not_applicable_exact(self):
        assert extract_sql("NOT_APPLICABLE") == "NOT_APPLICABLE"

    def test_not_applicable_with_spaces(self):
        assert extract_sql("NOT APPLICABLE") == "NOT_APPLICABLE"

    def test_not_applicable_mixed_case(self):
        assert extract_sql("not_applicable") == "NOT_APPLICABLE"

    def test_not_applicable_embedded_in_text(self):
        raw = "This question is NOT_APPLICABLE to the database."
        assert extract_sql(raw) == "NOT_APPLICABLE"

    def test_sql_prefix_stripped(self):
        raw = "SQL: SELECT SUM(total) FROM sales_clean;"
        assert extract_sql(raw) == "SELECT SUM(total) FROM sales_clean;"

    def test_sql_prefix_lowercase(self):
        raw = "sql: SELECT 1;"
        assert extract_sql(raw) == "SELECT 1;"

    def test_adds_missing_semicolon(self):
        raw = "SELECT COUNT(*) FROM sales_clean"
        assert extract_sql(raw).endswith(";")

    def test_keeps_existing_semicolon(self):
        raw = "SELECT 1;"
        result = extract_sql(raw)
        assert result == "SELECT 1;"
        assert not result.endswith(";;")

    def test_multiple_statements_returns_first(self):
        raw = "SELECT 1; SELECT 2;"
        result = extract_sql(raw)
        assert "SELECT 1" in result
        assert "SELECT 2" not in result

    def test_whitespace_stripped(self):
        raw = "  \n  SELECT * FROM sales_clean;  \n  "
        assert extract_sql(raw) == "SELECT * FROM sales_clean;"

    def test_empty_response(self):
        assert extract_sql("") == ""

    def test_complex_query_preserved(self):
        raw = (
            "SELECT product_name, SUM(quantity) AS total_qty "
            "FROM sales_clean "
            "GROUP BY product_name ORDER BY total_qty DESC LIMIT 5;"
        )
        result = extract_sql(raw)
        assert "GROUP BY" in result
        assert "LIMIT 5" in result


# ---------------------------------------------------------------------------
# validate_sql
# ---------------------------------------------------------------------------


class TestValidateSQL:
    """Verify SQL validation catches dangerous or empty queries."""

    def test_valid_select(self):
        is_valid, error = validate_sql("SELECT COUNT(*) FROM sales_clean;")
        assert is_valid is True
        assert error == ""

    def test_valid_complex_query(self):
        sql = (
            "SELECT week_day, SUM(total) AS revenue "
            "FROM sales_clean GROUP BY week_day ORDER BY revenue DESC;"
        )
        is_valid, _ = validate_sql(sql)
        assert is_valid is True

    def test_empty_query(self):
        is_valid, error = validate_sql("")
        assert is_valid is False
        assert "Empty" in error

    def test_semicolon_only(self):
        is_valid, error = validate_sql(";")
        assert is_valid is False
        assert "Empty" in error

    def test_none_rejected(self):
        is_valid, error = validate_sql(None)
        assert is_valid is False

    @pytest.mark.parametrize(
        "dangerous_sql",
        [
            "DROP TABLE sales;",
            "DELETE FROM sales;",
            "INSERT INTO sales VALUES (1);",
            "UPDATE sales SET total = 0;",
            "ALTER TABLE sales ADD COLUMN x INT;",
            "CREATE TABLE hack (id INT);",
            "TRUNCATE sales;",
        ],
    )
    def test_blocks_dangerous_statements(self, dangerous_sql):
        is_valid, error = validate_sql(dangerous_sql)
        assert is_valid is False
        assert "Blocked" in error

    def test_not_applicable_passes_validation(self):
        """NOT_APPLICABLE is handled upstream (extract_sql), not by validate_sql.
        sqlparse will parse it as a keyword, so it should NOT be blocked."""
        is_valid, _ = validate_sql("NOT_APPLICABLE")
        # It's not a dangerous statement, so it passes basic validation
        assert is_valid is True


# ---------------------------------------------------------------------------
# build_text_to_sql_prompt
# ---------------------------------------------------------------------------


class TestBuildTextToSQLPrompt:
    """Verify prompt assembly injects schema, examples, and question correctly."""

    def test_returns_tuple_of_two_strings(self):
        system, user = build_text_to_sql_prompt(
            "What is the total revenue?", schema=FAKE_SCHEMA
        )
        assert isinstance(system, str)
        assert isinstance(user, str)

    def test_system_prompt_contains_injected_schema(self):
        system, _ = build_text_to_sql_prompt("test", schema=FAKE_SCHEMA)
        assert "CREATE TABLE orders" in system
        assert "customer" in system

    def test_system_prompt_contains_rules(self):
        system, _ = build_text_to_sql_prompt("test", schema=FAKE_SCHEMA)
        assert "NOT_APPLICABLE" in system
        assert "RULES" in system

    def test_user_prompt_contains_question(self):
        _, user = build_text_to_sql_prompt(
            "What is the total revenue?", schema=FAKE_SCHEMA
        )
        assert "What is the total revenue?" in user

    def test_user_prompt_ends_with_sql_marker(self):
        _, user = build_text_to_sql_prompt("test", schema=FAKE_SCHEMA)
        assert user.strip().endswith("SQL:")

    def test_user_prompt_contains_passed_few_shot_examples(self):
        _, user = build_text_to_sql_prompt(
            "test", schema=FAKE_SCHEMA, few_shots=FAKE_FEW_SHOTS
        )
        for ex in FAKE_FEW_SHOTS:
            assert ex["question"] in user
            assert ex["sql"] in user

    def test_no_few_shots_still_ends_with_sql_marker(self):
        _, user = build_text_to_sql_prompt("test", schema=FAKE_SCHEMA, few_shots=[])
        assert user.strip().endswith("SQL:")


# ---------------------------------------------------------------------------
# build_nl_translation_prompt
# ---------------------------------------------------------------------------


class TestBuildNLTranslationPrompt:
    """Verify NL translation prompt includes question, SQL, and results."""

    def test_returns_tuple(self):
        result = build_nl_translation_prompt("q", "sql", [{"a": 1}])
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_includes_question_and_sql(self):
        _, user = build_nl_translation_prompt(
            "What is total revenue?",
            "SELECT SUM(total) FROM sales_clean;",
            [],
        )
        assert "What is total revenue?" in user
        assert "SELECT SUM(total)" in user

    def test_empty_results_message(self):
        _, user = build_nl_translation_prompt("q", "sql", [])
        assert "No results found" in user

    def test_truncates_large_results(self):
        results = [{"id": i} for i in range(30)]
        _, user = build_nl_translation_prompt("q", "sql", results)
        assert "10 more rows" in user

    def test_small_results_not_truncated(self):
        results = [{"id": i} for i in range(5)]
        _, user = build_nl_translation_prompt("q", "sql", results)
        assert "more rows" not in user


# ---------------------------------------------------------------------------
# build_retry_prompt
# ---------------------------------------------------------------------------


class TestBuildRetryPrompt:
    """Verify retry prompt feeds the error context back to the model."""

    def test_returns_tuple(self):
        result = build_retry_prompt(
            "q", "SELECT x;", "column does not exist", schema=FAKE_SCHEMA
        )
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_system_prompt_contains_injected_schema(self):
        system, _ = build_retry_prompt("q", "sql", "error", schema=FAKE_SCHEMA)
        assert "CREATE TABLE orders" in system

    def test_includes_failed_sql_and_error(self):
        _, user = build_retry_prompt(
            "What is revenue?",
            "SELECT revnue FROM orders;",
            "column 'revnue' does not exist",
            schema=FAKE_SCHEMA,
        )
        assert "revnue" in user
        assert "column" in user

    def test_includes_original_question(self):
        _, user = build_retry_prompt(
            "What is the total revenue?",
            "SELECT bad;",
            "error",
            schema=FAKE_SCHEMA,
        )
        assert "What is the total revenue?" in user
