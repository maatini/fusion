"""Integration tests for Fusion with live LiteLLM proxy / commandcode.ai.

These tests require valid API credentials with available credits.
They are SKIPPED by default in CI. Run explicitly with:

    devbox run test -- -m "integration"

Or directly:

    COMMANDCODE_API_KEY=sk-... uv run pytest tests/test_integration.py -v
"""

from __future__ import annotations

import asyncio
import os

import pytest

from fusion.core.classifier import classify
from fusion.core.fusion_engine import run_fusion
from fusion.core.llm import call_model

pytestmark = pytest.mark.core

pytestmark = pytest.mark.integration


def _has_commandcode_key() -> bool:
    return bool(os.environ.get("COMMANDCODE_API_KEY"))


requires_commandcode = pytest.mark.skipif(
    not _has_commandcode_key(),
    reason="COMMANDCODE_API_KEY not set — set it in your shell profile for live API tests",
)


def _skip_if_error(result: dict) -> None:
    """Skip test if API call returned an error (credits, auth, etc.)."""
    if result.get("error"):
        msg = str(result.get("error_message", ""))[:120]
        pytest.skip(f"Live API error: {msg}")


# --- Tests ---


@pytest.mark.asyncio
@requires_commandcode
async def test_live_call_model_simple():
    """End-to-end: call_model against live commandcode API."""
    result = await call_model(
        model="commandcode/deepseek/deepseek-v4-flash",
        messages=[{"role": "user", "content": "Reply with exactly: PONG"}],
        temperature=0.1,
        max_tokens=10,
    )
    _skip_if_error(result)
    assert "PONG" in result.get("content", "").upper()
    assert result.get("latency_s", 0) > 0
    assert result["via"] == "commandcode-api"
    assert "cost_usd" in result


@pytest.mark.asyncio
@requires_commandcode
async def test_live_classify_simple():
    """End-to-end: classify a real prompt through live API."""
    result = await classify("What is the capital of France?")
    if result.complexity == "":
        pytest.skip("Classifier returned empty — API may be unavailable")
    assert result.complexity in ("einfach", "mittel", "komplex")
    assert result.task_type
    assert result.confidence > 0
    assert result.cost_budget in ("low", "balanced", "high")


@pytest.mark.asyncio
@requires_commandcode
async def test_live_fusion_end_to_end():
    """End-to-end: full fusion pipeline with live API."""
    result = await run_fusion("Write a simple Python function that reverses a string.")

    answers = result.get("answers", [])
    if answers:
        _skip_if_error(answers[0])

    assert "classification" in result
    assert "routing" in result
    assert "final_answer" in result
    assert "total_cost_usd" in result
    assert len(answers) >= 1
    assert result["total_cost_usd"] >= 0.0
    assert isinstance(result["final_answer"], str)

    routing = result["routing"]
    assert "use_ensemble" in routing
    assert "panel" in routing
    assert "category" in routing


@pytest.mark.asyncio
@requires_commandcode
async def test_live_fusion_parallel_calls():
    """End-to-end: verify that complex prompts trigger ensemble + judge."""
    result = await run_fusion(
        "Design a complete event-sourcing architecture for a banking platform "
        "with CQRS, projections, and 7-year retention.",
        force_complexity="komplex",
    )

    answers = result.get("answers", [])
    if answers:
        _skip_if_error(answers[0])

    routing = result["routing"]
    assert routing["use_ensemble"] is True
    assert len(routing["panel"]) >= 2
    assert routing["judge_model"]
    assert len(answers) >= 2

    judge = result.get("judge", {})
    assert "analysis" in judge or "error" in judge


@pytest.mark.asyncio
@requires_commandcode
async def test_live_fusion_cost_tracking():
    """End-to-end: verify costs are tracked across multiple runs."""
    for prompt in ("What is 2+2?", "Explain HTTP vs HTTPS"):
        result = await run_fusion(prompt)
        answers = result.get("answers", [])
        if answers:
            _skip_if_error(answers[0])
        assert result["total_cost_usd"] >= 0.0


@pytest.mark.asyncio
@requires_commandcode
async def test_live_concurrent_fusion_calls():
    """End-to-end: run multiple fusion calls concurrently."""
    prompts = [
        "What is the fastest sorting algorithm?",
        "Explain TCP vs UDP in one sentence.",
        "Write a Python decorator for timing functions.",
    ]

    tasks = [run_fusion(p) for p in prompts]
    results = await asyncio.gather(*tasks)

    assert len(results) == 3
    for result in results:
        assert "final_answer" in result
        assert result["total_cost_usd"] >= 0.0


@pytest.mark.asyncio
@requires_commandcode
async def test_live_litellm_proxy_connectivity():
    """Verify LiteLLM proxy is reachable (if running)."""
    import httpx

    proxy_url = os.environ.get("LITELLM_PROXY_URL", "http://localhost:28183")

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{proxy_url}/v1/models")
            if response.status_code == 200:
                data = response.json()
                assert "data" in data
            else:
                pytest.skip(f"Proxy returned {response.status_code}")
    except (httpx.ConnectError, httpx.TimeoutException, OSError):
        pytest.skip("LiteLLM proxy not reachable — skipping proxy test")
