"""Pydantic models for API request/response validation."""

from pydantic import BaseModel, Field
from typing import Optional, Any


class QueryRequest(BaseModel):
    """Natural language query request."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Natural language question about the connected database",
        examples=["How many records are in the database?"],
    )


class TimingInfo(BaseModel):
    """Timing breakdown for each pipeline phase (seconds)."""

    sql_generation: Optional[float] = Field(None, description="LLM SQL generation time")
    db_execution: Optional[float] = Field(None, description="Database query execution time")
    nl_translation: Optional[float] = Field(None, description="LLM natural-language translation time")
    total: Optional[float] = Field(None, description="End-to-end request time")


class TokenUsage(BaseModel):
    """Token usage metrics aggregated across all LLM calls in a request."""

    prompt_tokens: int = Field(0, description="Total input tokens (all LLM calls)")
    completion_tokens: int = Field(0, description="Total output tokens (all LLM calls)")
    total_tokens: int = Field(0, description="Sum of prompt + completion tokens")
    tokens_per_second: Optional[float] = Field(
        None, description="Average completion token generation speed (tok/s)"
    )


class QueryResponse(BaseModel):
    """Full query response with SQL, results, and optional NL answer."""

    question: str
    generated_sql: str
    results: list[dict[str, Any]]
    row_count: int
    natural_language_answer: Optional[str] = None
    error: Optional[str] = None
    retries_used: int = 0
    timing: Optional[TimingInfo] = None
    token_usage: Optional[TokenUsage] = None


class HealthResponse(BaseModel):
    """System health status."""

    status: str
    database: str
    ollama: str
    model: str
