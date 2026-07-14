"""Tests for classifier (mostly mocked LLM)."""

from unittest.mock import AsyncMock, patch

import pytest

from fusion.core.classifier import (
    classify,
    classify_with_prefilter,
    rule_based_classification,
)
from fusion.core.utils.json_helpers import extract_json_raw

pytestmark = pytest.mark.core


def test_extract_json_robust():
    raw = '```json\n{"complexity": "einfach", "task_type": "coding"}\n```'
    assert extract_json_raw(raw)["complexity"] == "einfach"

    raw2 = 'Here is the answer: {"complexity": "mittel", "confidence": 0.82}'
    assert extract_json_raw(raw2)["confidence"] == 0.82


@pytest.mark.asyncio
async def test_classify_falls_back_on_error():
    with patch("fusion.core.classifier.call_model", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = {"error": True, "error_message": "rate limit", "content": ""}
        res = await classify("anything")
        assert res.complexity == "einfach"
        assert res.confidence < 0.5


@pytest.mark.asyncio
async def test_classify_falls_back_on_parse_error():
    with patch("fusion.core.classifier.call_model", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = {"content": "not valid json", "error": False}
        res = await classify("anything")
        assert res.complexity == "einfach"
        assert res.confidence < 0.5


@pytest.mark.asyncio
async def test_classify_happy_path():
    fake = {
        "content": (
            '{"complexity": "komplex", "task_type": "research", '
            '"confidence": 0.91, "needs_tools": true, "risk_level": "low", '
            '"cost_budget": "high"}'
        ),
        "error": False,
    }
    with patch("fusion.core.classifier.call_model", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = fake
        res = await classify("Deep research on quantum error correction")
        assert res.complexity == "komplex"
        assert res.task_type == "research"
        assert res.confidence > 0.9
        assert res.cost_budget == "high"


@pytest.mark.asyncio
async def test_classify_accepts_cost_budget():
    """cost_budget from classifier JSON is parsed correctly."""
    fake = {
        "content": (
            '{"complexity": "einfach", "task_type": "general", '
            '"confidence": 0.95, "cost_budget": "low"}'
        ),
        "error": False,
    }
    with patch("fusion.core.classifier.call_model", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = fake
        res = await classify("What is 2+2?")
        assert res.cost_budget == "low"


def test_rule_based_classification_trivial():
    res = rule_based_classification("What is 2+2?", "einfach")
    assert res.complexity == "einfach"
    assert res.task_type == "reasoning"
    assert res.classification_source == "rule"
    assert res.cost_budget == "low"
    assert res.confidence >= 0.9


def test_rule_based_classification_architecture():
    prompt = "Design a complete event sourcing architecture with CQRS for trading."
    res = rule_based_classification(prompt, "komplex")
    assert res.task_type == "architecture"
    assert res.risk_level == "high"
    assert res.cost_budget == "high"


@pytest.mark.asyncio
async def test_classify_with_prefilter_skips_llm_on_hit():
    with patch("fusion.core.classifier.classify", new_callable=AsyncMock) as mock_classify:
        res = await classify_with_prefilter("What is 2+2?")
    mock_classify.assert_not_called()
    assert res.classification_source == "rule"
    assert res.complexity == "einfach"


@pytest.mark.asyncio
async def test_classify_with_prefilter_calls_llm_when_inconclusive():
    with patch("fusion.core.classifier.classify", new_callable=AsyncMock) as mock_classify:
        mock_classify.return_value.complexity = "mittel"
        mock_classify.return_value.task_type = "coding"
        mock_classify.return_value.classification_source = "llm"
        await classify_with_prefilter(
            "Refactor the authentication middleware to support OAuth2 and JWT rotation "
            "across multiple services without breaking existing sessions."
        )
    mock_classify.assert_called_once()


@pytest.mark.asyncio
async def test_classify_defaults_cost_budget_to_balanced():
    """cost_budget defaults to 'balanced' when missing or invalid."""
    fake = {
        "content": '{"complexity": "einfach", "task_type": "general", "confidence": 0.95}',
        "error": False,
    }
    with patch("fusion.core.classifier.call_model", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = fake
        res = await classify("hello")
        assert res.cost_budget == "balanced"
