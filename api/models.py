"""Pydantic models for API request/response validation."""

from pydantic import BaseModel, Field
from typing import Optional, Any


class QueryRequest(BaseModel):
    """Natural language query request."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Natural language question about the sales data",
        examples=["What is the most bought product on Fridays?"],
    )


class TimingInfo(BaseModel):
    """Timing breakdown for each pipeline phase (seconds)."""

    sql_generation: Optional[float] = Field(None, description="LLM SQL generation time")
    db_execution: Optional[float] = Field(None, description="PostgreSQL query execution time")
    nl_translation: Optional[float] = Field(None, description="LLM natural-language translation time")
    total: Optional[float] = Field(None, description="End-to-end request time")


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


class HealthResponse(BaseModel):
    """System health status."""

    status: str
    database: str
    ollama: str
    model: str
