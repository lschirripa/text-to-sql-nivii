"""Ollama HTTP client for model inference.

Handles model availability checking, pulling, and text generation.
Used for both text-to-SQL and natural language translation (bonus task).
"""

import json
import logging
import os
import asyncio
from dataclasses import dataclass, field

import httpx

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "qwen2.5-coder:7b")


@dataclass
class LLMResult:
    """Metadata from a single Ollama generation call."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    eval_duration_ns: int = 0  # Time generating completion tokens (nanoseconds)

    @property
    def tokens_per_second(self) -> float | None:
        """Completion token generation speed (tok/s)."""
        if self.eval_duration_ns > 0 and self.completion_tokens > 0:
            return self.completion_tokens / (self.eval_duration_ns / 1e9)
        return None


async def wait_for_ollama(max_retries: int = 60, delay: float = 5.0) -> None:
    """Wait for the Ollama server to become available.

    Args:
        max_retries: Maximum number of connection attempts.
        delay: Seconds to wait between attempts.

    Raises:
        RuntimeError: If Ollama is not available after all retries.
    """
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{OLLAMA_BASE_URL}/")
                if resp.status_code == 200:
                    logger.info("Ollama server is ready")
                    return
        except Exception:
            pass
        logger.info(f"Waiting for Ollama... (attempt {attempt + 1}/{max_retries})")
        await asyncio.sleep(delay)

    raise RuntimeError(
        f"Ollama not available at {OLLAMA_BASE_URL} after {max_retries} attempts"
    )


async def pull_model() -> None:
    """Pull the model if not already available.

    Uses streaming to log download progress. This can take several
    minutes on first run (~4GB download for a 7B model).
    """
    logger.info(f"Checking if model '{MODEL_NAME}' is available...")

    # Check if model is already downloaded
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            resp = await client.post(
                f"{OLLAMA_BASE_URL}/api/show", json={"name": MODEL_NAME}
            )
            if resp.status_code == 200:
                logger.info(f"Model '{MODEL_NAME}' is already available")
                return
        except Exception:
            pass

    # Pull with streaming progress
    logger.info(f"Pulling model '{MODEL_NAME}' (this may take several minutes)...")

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(None, connect=30.0)
    ) as client:
        async with client.stream(
            "POST",
            f"{OLLAMA_BASE_URL}/api/pull",
            json={"name": MODEL_NAME, "stream": True},
        ) as response:
            response.raise_for_status()
            last_status = ""
            async for line in response.aiter_lines():
                if line.strip():
                    try:
                        data = json.loads(line)
                        status = data.get("status", "")
                        if status != last_status:
                            logger.info(f"  Pull: {status}")
                            last_status = status
                    except json.JSONDecodeError:
                        pass

    logger.info(f"Model '{MODEL_NAME}' pulled successfully")


async def generate(
    prompt: str,
    system: str = "",
    temperature: float = 0.1,
    max_tokens: int = 512,
) -> LLMResult:
    """Generate a response from the Ollama model.

    Args:
        prompt: The user prompt.
        system: The system prompt (role instructions).
        temperature: Sampling temperature (lower = more deterministic).
        max_tokens: Maximum tokens to generate.

    Returns:
        LLMResult with response text, token counts, and eval timing.
    """
    async with httpx.AsyncClient(timeout=180.0) as client:
        response = await client.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "system": system,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            },
        )
        response.raise_for_status()
        data = response.json()
        return LLMResult(
            text=data["response"],
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            eval_duration_ns=data.get("eval_duration", 0),
        )


async def health_check() -> bool:
    """Check if Ollama is reachable."""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/")
            return resp.status_code == 200
    except Exception:
        return False
