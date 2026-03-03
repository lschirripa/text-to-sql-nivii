"""Unit tests for the API pipeline — retry loop, OOS detection, serialization, endpoints.

Tests are organised bottom-up:
  1. Pure helpers (_serialize_results, _early_response)
  2. Async pipeline functions (_generate_sql, _execute_with_retries, etc.)
  3. Endpoint integration tests via FastAPI TestClient

External dependencies (Ollama, PostgreSQL) are fully mocked so the suite
runs without any infrastructure.
"""

import decimal
import datetime
import time

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from main import (
    app,
    _serialize_results,
    _generate_sql,
    _execute_with_retries,
    _retry_sql_generation,
    _translate_to_nl,
    _early_response,
)
from ollama_client import LLMResult


def _mock_llm(text: str, prompt_tokens: int = 100, completion_tokens: int = 50) -> LLMResult:
    """Build a fake LLMResult for mocking generate()."""
    return LLMResult(
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        eval_duration_ns=int(completion_tokens * 1e9 / 20),  # ~20 tok/s
    )

# Fake schema DDL reused across tests that exercise the query pipeline.
_FAKE_SCHEMA_DDL = (
    "CREATE TABLE orders (\n"
    "    id INTEGER NOT NULL,\n"
    "    total NUMERIC NOT NULL\n"
    ");  -- 100 rows"
)


def _make_fake_schema():
    """Return a mock SchemaInfo with predictable DDL text and table names."""
    mock = MagicMock()
    mock.ddl_text = _FAKE_SCHEMA_DDL
    mock.table_names = ["orders"]
    mock.tables = [MagicMock()]
    return mock


# ═══════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════


@pytest.fixture
def client():
    """FastAPI test client with all startup/shutdown hooks mocked out."""
    fake_schema = _make_fake_schema()
    with (
        patch("main.init_pool", new_callable=AsyncMock),
        patch("main.close_pool", new_callable=AsyncMock),
        patch("main.get_pool", return_value=MagicMock()),
        patch("main.load_schema", new_callable=AsyncMock, return_value=fake_schema),
        patch("main.get_schema", return_value=fake_schema),
        patch("main.wait_for_ollama", new_callable=AsyncMock),
        patch("main.pull_model", new_callable=AsyncMock),
    ):
        with TestClient(app) as c:
            yield c


# ═══════════════════════════════════════════════════════════════════
# _serialize_results
# ═══════════════════════════════════════════════════════════════════


class TestSerializeResults:
    """Verify database types are converted to JSON-safe values."""

    def test_decimal_integer_becomes_int(self):
        rows = [{"total": decimal.Decimal("100")}]
        result = _serialize_results(rows)
        assert result == [{"total": 100}]
        assert isinstance(result[0]["total"], int)

    def test_decimal_fractional_becomes_float(self):
        rows = [{"price": decimal.Decimal("9.99")}]
        result = _serialize_results(rows)
        assert result == [{"price": 9.99}]
        assert isinstance(result[0]["price"], float)

    def test_date_becomes_isoformat(self):
        rows = [{"date": datetime.date(2024, 10, 15)}]
        result = _serialize_results(rows)
        assert result == [{"date": "2024-10-15"}]

    def test_timedelta_becomes_string(self):
        rows = [{"duration": datetime.timedelta(hours=2, minutes=30)}]
        result = _serialize_results(rows)
        assert result == [{"duration": "2:30:00"}]

    def test_plain_values_unchanged(self):
        rows = [{"name": "Coca Cola", "qty": 5}]
        result = _serialize_results(rows)
        assert result == [{"name": "Coca Cola", "qty": 5}]

    def test_mixed_types_in_single_row(self):
        rows = [
            {
                "product": "Alfajor",
                "total": decimal.Decimal("150"),
                "price": decimal.Decimal("3.50"),
                "date": datetime.date(2024, 11, 1),
            }
        ]
        result = _serialize_results(rows)
        assert result[0]["product"] == "Alfajor"
        assert result[0]["total"] == 150
        assert isinstance(result[0]["total"], int)
        assert result[0]["price"] == 3.5
        assert isinstance(result[0]["price"], float)
        assert result[0]["date"] == "2024-11-01"

    def test_empty_list(self):
        assert _serialize_results([]) == []

    def test_multiple_rows(self):
        rows = [
            {"id": 1, "total": decimal.Decimal("10")},
            {"id": 2, "total": decimal.Decimal("20.5")},
        ]
        result = _serialize_results(rows)
        assert len(result) == 2
        assert result[0]["total"] == 10
        assert result[1]["total"] == 20.5


# ═══════════════════════════════════════════════════════════════════
# _early_response
# ═══════════════════════════════════════════════════════════════════


class TestEarlyResponse:
    """Verify the early-exit response builder."""

    def test_error_response(self):
        response = _early_response(
            question="bad query",
            sql="SELECT bad;",
            error="syntax error near 'bad'",
            sql_gen_time=1.5,
            request_start=time.perf_counter() - 2.0,
        )
        assert response.error == "syntax error near 'bad'"
        assert response.row_count == 0
        assert response.results == []
        assert response.timing is not None
        assert response.timing.total > 0

    def test_out_of_scope_response(self):
        response = _early_response(
            question="capital of France?",
            sql="-- Question is not related to the sales database",
            nl_answer="I can only answer sales questions.",
            sql_gen_time=0.5,
            request_start=time.perf_counter() - 1.0,
        )
        assert response.natural_language_answer == "I can only answer sales questions."
        assert response.error is None
        assert response.row_count == 0

    def test_timing_info_populated(self):
        response = _early_response(
            question="q",
            sql="sql",
            sql_gen_time=1.234,
            db_time=0.005,
            request_start=time.perf_counter() - 2.0,
        )
        assert response.timing.sql_generation == 1.234
        assert response.timing.db_execution == 0.005

    def test_token_usage_from_llm_results(self):
        llm = _mock_llm("SELECT 1;", prompt_tokens=200, completion_tokens=30)
        response = _early_response(
            question="q",
            sql="SELECT 1;",
            sql_gen_time=0.5,
            request_start=time.perf_counter() - 1.0,
            llm_results=[llm],
        )
        assert response.token_usage is not None
        assert response.token_usage.prompt_tokens == 200
        assert response.token_usage.completion_tokens == 30
        assert response.token_usage.total_tokens == 230

    def test_token_usage_none_without_llm_results(self):
        response = _early_response(
            question="q",
            sql="sql",
            sql_gen_time=0.5,
            request_start=time.perf_counter() - 1.0,
        )
        assert response.token_usage is None


# ═══════════════════════════════════════════════════════════════════
# _generate_sql  (async — mocks ollama_client.generate)
# ═══════════════════════════════════════════════════════════════════


class TestGenerateSQL:
    """Verify SQL generation calls the LLM and extracts SQL correctly."""

    @pytest.mark.asyncio
    async def test_success_returns_sql_timing_and_tokens(self):
        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = _mock_llm("SELECT SUM(total) FROM sales_clean;")
            sql, gen_time, llm = await _generate_sql("What is the total revenue?")

            assert sql == "SELECT SUM(total) FROM sales_clean;"
            assert gen_time > 0
            assert llm.prompt_tokens == 100
            assert llm.completion_tokens == 50
            mock_gen.assert_called_once()

    @pytest.mark.asyncio
    async def test_model_unavailable_raises_503(self):
        from fastapi import HTTPException

        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.side_effect = Exception("Connection refused")
            with pytest.raises(HTTPException) as exc_info:
                await _generate_sql("test question")
            assert exc_info.value.status_code == 503

    @pytest.mark.asyncio
    async def test_extracts_sql_from_markdown(self):
        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = _mock_llm("```sql\nSELECT 1;\n```")
            sql, _, llm = await _generate_sql("test")
            assert sql == "SELECT 1;"

    @pytest.mark.asyncio
    async def test_detects_out_of_scope(self):
        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = _mock_llm("NOT_APPLICABLE")
            sql, _, llm = await _generate_sql("What is the capital of France?")
            assert sql == "NOT_APPLICABLE"


# ═══════════════════════════════════════════════════════════════════
# _execute_with_retries  (async — mocks DB + retry generation)
# ═══════════════════════════════════════════════════════════════════


class TestExecuteWithRetries:
    """Verify the retry loop handles success, failure, and recovery."""

    @pytest.mark.asyncio
    async def test_success_on_first_attempt(self):
        with patch("main.execute_query", new_callable=AsyncMock) as mock_exec:
            mock_exec.return_value = [{"count": 100}]

            rows, sql, db_time, retries, error, retry_llms = (
                await _execute_with_retries("q", "SELECT COUNT(*) FROM sales_clean;")
            )
            assert rows == [{"count": 100}]
            assert retries == 0
            assert error is None
            assert db_time > 0
            assert retry_llms == []
            mock_exec.assert_called_once()

    @pytest.mark.asyncio
    async def test_success_after_one_retry(self):
        """First DB call fails → retry generates corrected SQL → second call succeeds."""
        retry_llm = _mock_llm("SELECT SUM(total) FROM sales_clean;", prompt_tokens=300)
        with (
            patch("main.execute_query", new_callable=AsyncMock) as mock_exec,
            patch("main._retry_sql_generation", new_callable=AsyncMock) as mock_retry,
        ):
            mock_exec.side_effect = [
                Exception("column 'revnue' does not exist"),
                [{"total": 500}],
            ]
            mock_retry.return_value = ("SELECT SUM(total) FROM sales_clean;", True, retry_llm)

            rows, sql, db_time, retries, error, retry_llms = (
                await _execute_with_retries(
                    "What is the revenue?", "SELECT revnue FROM sales_clean;"
                )
            )
            assert rows == [{"total": 500}]
            assert retries == 1
            assert error is None
            assert sql == "SELECT SUM(total) FROM sales_clean;"
            assert len(retry_llms) == 1
            assert retry_llms[0].prompt_tokens == 300
            mock_retry.assert_called_once()

    @pytest.mark.asyncio
    async def test_all_retries_exhausted(self):
        """All attempts fail — returns error after MAX_RETRIES + 1 attempts."""
        with (
            patch("main.execute_query", new_callable=AsyncMock) as mock_exec,
            patch("main._retry_sql_generation", new_callable=AsyncMock) as mock_retry,
        ):
            mock_exec.side_effect = Exception("persistent error")
            mock_retry.return_value = ("SELECT corrected;", True, _mock_llm("SELECT corrected;"))

            rows, sql, db_time, retries, error, retry_llms = (
                await _execute_with_retries("q", "SELECT bad;")
            )
            assert rows == []
            assert error is not None
            assert "persistent error" in error
            assert retries == 2  # MAX_RETRIES default
            assert mock_exec.call_count == 3  # original + 2 retries
            assert len(retry_llms) == 2

    @pytest.mark.asyncio
    async def test_retry_validation_failure_stops_loop(self):
        """If retry SQL fails validation, the loop breaks early."""
        with (
            patch("main.execute_query", new_callable=AsyncMock) as mock_exec,
            patch("main._retry_sql_generation", new_callable=AsyncMock) as mock_retry,
        ):
            mock_exec.side_effect = Exception("syntax error")
            mock_retry.return_value = ("DROP TABLE sales;", False, _mock_llm("DROP TABLE sales;"))

            rows, sql, db_time, retries, error, retry_llms = (
                await _execute_with_retries("q", "SELECT bad;")
            )
            assert rows == []
            assert "validation failed" in error.lower()
            # Loop stopped after first retry attempt — no further DB calls
            assert mock_exec.call_count == 1


# ═══════════════════════════════════════════════════════════════════
# _retry_sql_generation  (async — mocks LLM)
# ═══════════════════════════════════════════════════════════════════


class TestRetrySQLGeneration:
    """Verify a single retry attempt: correct SQL, dangerous SQL, and LLM error."""

    @pytest.mark.asyncio
    async def test_successful_correction(self):
        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = _mock_llm("SELECT SUM(total) FROM sales_clean;")
            new_sql, is_valid, llm = await _retry_sql_generation(
                "What is the revenue?",
                "SELECT revnue FROM sales_clean;",
                "column does not exist",
                1,
            )
            assert is_valid is True
            assert new_sql == "SELECT SUM(total) FROM sales_clean;"
            assert llm is not None
            assert llm.prompt_tokens == 100

    @pytest.mark.asyncio
    async def test_dangerous_sql_rejected(self):
        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = _mock_llm("DROP TABLE sales;")
            new_sql, is_valid, llm = await _retry_sql_generation(
                "q", "SELECT bad;", "error", 1
            )
            assert is_valid is False
            assert llm is not None  # LLM call succeeded; validation failed

    @pytest.mark.asyncio
    async def test_llm_error_returns_original_sql(self):
        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.side_effect = Exception("timeout")
            new_sql, is_valid, llm = await _retry_sql_generation(
                "q", "SELECT original;", "error", 1
            )
            assert is_valid is False
            assert new_sql == "SELECT original;"
            assert llm is None  # LLM call itself failed


# ═══════════════════════════════════════════════════════════════════
# _translate_to_nl  (async — mocks LLM)
# ═══════════════════════════════════════════════════════════════════


class TestTranslateToNL:
    """Verify NL translation success and graceful error handling."""

    @pytest.mark.asyncio
    async def test_success(self):
        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = _mock_llm("The total revenue is 1,234,567 ARS.")
            answer, gen_time, llm = await _translate_to_nl(
                "What is the total revenue?",
                "SELECT SUM(total) FROM sales_clean;",
                [{"total_revenue": 1234567}],
            )
            assert answer == "The total revenue is 1,234,567 ARS."
            assert gen_time > 0
            assert llm is not None
            assert llm.completion_tokens == 50

    @pytest.mark.asyncio
    async def test_error_returns_none(self):
        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.side_effect = Exception("model error")
            answer, gen_time, llm = await _translate_to_nl("q", "sql", [])
            assert answer is None
            assert gen_time is None
            assert llm is None


# ═══════════════════════════════════════════════════════════════════
# Endpoint: GET /health
# ═══════════════════════════════════════════════════════════════════


class TestHealthEndpoint:
    """Verify health endpoint reflects DB and Ollama status."""

    def test_all_healthy(self, client):
        with (
            patch("main.db_health_check", new_callable=AsyncMock, return_value=True),
            patch("main.ollama_health_check", new_callable=AsyncMock, return_value=True),
        ):
            resp = client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "healthy"
            assert data["database"] == "connected"
            assert data["ollama"] == "connected"

    def test_degraded_when_db_down(self, client):
        with (
            patch("main.db_health_check", new_callable=AsyncMock, return_value=False),
            patch("main.ollama_health_check", new_callable=AsyncMock, return_value=True),
        ):
            resp = client.get("/health")
            data = resp.json()
            assert data["status"] == "degraded"
            assert data["database"] == "disconnected"

    def test_degraded_when_ollama_down(self, client):
        with (
            patch("main.db_health_check", new_callable=AsyncMock, return_value=True),
            patch("main.ollama_health_check", new_callable=AsyncMock, return_value=False),
        ):
            resp = client.get("/health")
            data = resp.json()
            assert data["status"] == "degraded"
            assert data["ollama"] == "disconnected"


# ═══════════════════════════════════════════════════════════════════
# Endpoint: GET /schema
# ═══════════════════════════════════════════════════════════════════


class TestSchemaEndpoint:

    def test_returns_schema(self, client):
        resp = client.get("/schema")
        assert resp.status_code == 200
        data = resp.json()
        assert "schema" in data
        # The schema is now dynamically discovered; the fixture injects a fake schema.
        assert "CREATE TABLE orders" in data["schema"]

    def test_returns_table_names(self, client):
        resp = client.get("/schema")
        assert resp.status_code == 200
        data = resp.json()
        assert "tables" in data
        assert "orders" in data["tables"]

    def test_returns_dataset_name(self, client):
        resp = client.get("/schema")
        assert resp.status_code == 200
        data = resp.json()
        assert "dataset" in data
        assert isinstance(data["dataset"], str)

    def test_returns_example_questions(self, client):
        resp = client.get("/schema")
        assert resp.status_code == 200
        data = resp.json()
        assert "example_questions" in data
        assert isinstance(data["example_questions"], list)


# ═══════════════════════════════════════════════════════════════════
# Endpoint: POST /query — happy path
# ═══════════════════════════════════════════════════════════════════


class TestQueryEndpointHappyPath:

    def test_successful_query(self, client):
        with (
            patch("main.generate", new_callable=AsyncMock) as mock_gen,
            patch("main.execute_query", new_callable=AsyncMock) as mock_exec,
        ):
            mock_gen.side_effect = [
                # 1st call: SQL generation
                _mock_llm("SELECT SUM(total) AS total_revenue FROM sales_clean;", 500, 30),
                # 2nd call: NL translation
                _mock_llm("The total revenue is 1,500,000 ARS.", 400, 20),
            ]
            mock_exec.return_value = [
                {"total_revenue": decimal.Decimal("1500000")}
            ]

            resp = client.post(
                "/query", json={"question": "What is the total revenue?"}
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["question"] == "What is the total revenue?"
            assert "SELECT" in data["generated_sql"]
            assert data["row_count"] == 1
            assert data["results"] == [{"total_revenue": 1500000}]
            assert data["natural_language_answer"] is not None
            assert data["error"] is None
            assert data["retries_used"] == 0
            assert data["timing"] is not None
            assert data["timing"]["sql_generation"] is not None
            # Token usage
            assert data["token_usage"] is not None
            assert data["token_usage"]["prompt_tokens"] == 900  # 500 + 400
            assert data["token_usage"]["completion_tokens"] == 50  # 30 + 20
            assert data["token_usage"]["total_tokens"] == 950
            assert data["token_usage"]["tokens_per_second"] is not None


# ═══════════════════════════════════════════════════════════════════
# Endpoint: POST /query — out-of-scope
# ═══════════════════════════════════════════════════════════════════


class TestQueryEndpointOutOfScope:

    def test_out_of_scope_returns_friendly_message(self, client):
        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = _mock_llm("NOT_APPLICABLE")

            resp = client.post(
                "/query", json={"question": "What is the capital of France?"}
            )
            assert resp.status_code == 200
            data = resp.json()
            assert "--" in data["generated_sql"]
            assert data["row_count"] == 0
            # The OOS message is now generic (no hardcoded "sales" domain).
            assert data["natural_language_answer"] is not None
            assert "only answer questions" in data["natural_language_answer"]
            assert data["error"] is None
            # Token usage still populated for OOS (the SQL gen call happened)
            assert data["token_usage"] is not None
            assert data["token_usage"]["prompt_tokens"] > 0

    def test_out_of_scope_does_not_call_db(self, client):
        with (
            patch("main.generate", new_callable=AsyncMock) as mock_gen,
            patch("main.execute_query", new_callable=AsyncMock) as mock_exec,
        ):
            mock_gen.return_value = _mock_llm("NOT_APPLICABLE")

            client.post("/query", json={"question": "roses are red or blue?"})
            mock_exec.assert_not_called()


# ═══════════════════════════════════════════════════════════════════
# Endpoint: POST /query — SQL validation failure
# ═══════════════════════════════════════════════════════════════════


class TestQueryEndpointValidation:

    def test_dangerous_sql_blocked(self, client):
        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = _mock_llm("DROP TABLE sales;")

            resp = client.post(
                "/query", json={"question": "Drop the sales table"}
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["error"] is not None
            assert "validation failed" in data["error"].lower()
            assert data["row_count"] == 0

    def test_empty_sql_blocked(self, client):
        with patch("main.generate", new_callable=AsyncMock) as mock_gen:
            mock_gen.return_value = _mock_llm("")

            resp = client.post(
                "/query", json={"question": "something"}
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["error"] is not None


# ═══════════════════════════════════════════════════════════════════
# Endpoint: POST /query — retry on DB error
# ═══════════════════════════════════════════════════════════════════


class TestQueryEndpointRetry:

    def test_retries_on_db_error_and_recovers(self, client):
        with (
            patch("main.generate", new_callable=AsyncMock) as mock_gen,
            patch("main.execute_query", new_callable=AsyncMock) as mock_exec,
        ):
            mock_gen.side_effect = [
                # 1st call: initial SQL generation (has a typo)
                _mock_llm("SELECT revnue FROM sales_clean;", 500, 20),
                # 2nd call: retry generation (corrected SQL)
                _mock_llm("SELECT SUM(total) AS revenue FROM sales_clean;", 600, 25),
                # 3rd call: NL translation
                _mock_llm("The total revenue is 1,500,000 ARS.", 400, 30),
            ]
            mock_exec.side_effect = [
                # 1st DB attempt: fails on the typo
                Exception("column 'revnue' does not exist"),
                # 2nd DB attempt: succeeds with corrected SQL
                [{"revenue": decimal.Decimal("1500000")}],
            ]

            resp = client.post(
                "/query", json={"question": "What is the total revenue?"}
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["retries_used"] == 1
            assert data["error"] is None
            assert data["row_count"] == 1
            assert data["natural_language_answer"] is not None
            # Token usage aggregates all 3 LLM calls
            assert data["token_usage"]["prompt_tokens"] == 1500  # 500+600+400
            assert data["token_usage"]["completion_tokens"] == 75  # 20+25+30
            assert data["token_usage"]["total_tokens"] == 1575

    def test_all_retries_fail_returns_error(self, client):
        with (
            patch("main.generate", new_callable=AsyncMock) as mock_gen,
            patch("main.execute_query", new_callable=AsyncMock) as mock_exec,
        ):
            mock_gen.side_effect = [
                # Initial SQL generation
                _mock_llm("SELECT bad FROM sales_clean;"),
                # Retry 1: still wrong
                _mock_llm("SELECT still_bad FROM sales_clean;"),
                # Retry 2: still wrong
                _mock_llm("SELECT also_bad FROM sales_clean;"),
            ]
            mock_exec.side_effect = Exception("persistent column error")

            resp = client.post(
                "/query", json={"question": "Something tricky"}
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["error"] is not None
            assert data["row_count"] == 0
            assert data["retries_used"] == 2


# ═══════════════════════════════════════════════════════════════════
# Endpoint: POST /query — request validation
# ═══════════════════════════════════════════════════════════════════


class TestQueryEndpointRequestValidation:

    def test_empty_question_rejected(self, client):
        resp = client.post("/query", json={"question": ""})
        assert resp.status_code == 422  # Pydantic validation error

    def test_missing_question_rejected(self, client):
        resp = client.post("/query", json={})
        assert resp.status_code == 422
