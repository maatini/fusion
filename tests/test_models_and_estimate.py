"""Tests for FusionResult / CostEstimate and estimate_run (Slice 23 / P1)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from fusion.core.fusion_engine import estimate_run
from fusion.core.models import CostEstimate, FusionResult, RoutingInfo

pytestmark = pytest.mark.core


def test_fusion_result_roundtrip() -> None:
    fr = FusionResult.from_engine(
        prompt="hi",
        final_answer="ok",
        total_cost_usd=0.001,
        classification={"complexity": "einfach", "task_type": "coding"},
        routing={
            "use_ensemble": False,
            "primary_model": "commandcode/deepseek/deepseek-v4-flash",
            "panel": ["commandcode/deepseek/deepseek-v4-flash"],
            "category": "coding",
        },
        answers=[{"content": "ok", "cost_usd": 0.001}],
        judge={},
        critique=None,
    )
    d = fr.to_dict()
    assert d["final_answer"] == "ok"
    assert d["routing"]["category"] == "coding"
    again = FusionResult.model_validate(d)
    assert again.final_answer == "ok"


def test_routing_info_defaults() -> None:
    r = RoutingInfo()
    assert r.use_ensemble is False
    assert r.panel == []


def test_cost_estimate_to_dict() -> None:
    est = CostEstimate(
        prompt="x",
        classification={"complexity": "einfach"},
        routing=RoutingInfo(primary_model="m"),
        estimated_cost_usd=0.0001,
        path="einfach",
        zero_llm_estimate=True,
    )
    d = est.to_dict()
    assert d["estimated_cost_usd"] == 0.0001
    assert d["zero_llm_estimate"] is True


@pytest.mark.asyncio
async def test_estimate_run_prefilter_zero_llm() -> None:
    # Trivial prompt should hit pre-filter einfach
    result = await estimate_run("Was ist 2+2?", use_classifier=False)
    assert result["zero_llm_estimate"] is True
    assert result["path"] in ("einfach", "mittel", "komplex")
    assert "estimated_cost_usd" in result
    assert result["estimated_cost_usd"] >= 0


@pytest.mark.asyncio
async def test_estimate_run_force_complexity() -> None:
    result = await estimate_run(
        "Design a multi-region SaaS architecture with HA",
        use_classifier=False,
        force_complexity="einfach",
    )
    assert result["path"] == "einfach"
    assert result["routing"]["use_ensemble"] is False


@pytest.mark.asyncio
async def test_estimate_run_with_classifier_mocked() -> None:
    from fusion.core.classifier import ClassificationResult

    cls = ClassificationResult(
        {
            "complexity": "komplex",
            "task_type": "architecture",
            "risk_level": "high",
            "confidence": 0.9,
            "cost_budget": "high",
            "classification_source": "llm",
        }
    )
    with patch(
        "fusion.core.fusion_engine.classify_with_prefilter",
        new_callable=AsyncMock,
        return_value=cls,
    ):
        result = await estimate_run("complex arch prompt xyz", use_classifier=True)
    assert result["zero_llm_estimate"] is False
    assert result["classification"]["complexity"] == "komplex"


@pytest.mark.asyncio
async def test_estimate_heuristic_when_no_prefilter() -> None:
    # Prompt unlikely to match prefilter markers
    with patch("fusion.core.fusion_engine.get_quick_complexity", return_value=None):
        result = await estimate_run(
            "Please elaborate on the nuances of asynchronous event loops in concurrent systems",
            use_classifier=False,
        )
    assert result["zero_llm_estimate"] is True
    assert result["classification"]["classification_source"] == "estimate_heuristic"
    assert result["path"] == "mittel"
