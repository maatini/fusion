"""Tests for eval compare harness (Slice 9, mocked LLM)."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from fusion.core.scripts.eval import EvalCase
from fusion.core.scripts.eval_compare import (
    CompareRow,
    _render_markdown,
    run_eval_mode,
)

pytestmark = pytest.mark.core


@pytest.mark.asyncio
async def test_single_oracle_one_call():
    with (
        patch("fusion.core.scripts.eval_compare.call_model", new_callable=AsyncMock) as mock_call,
        patch(
            "fusion.core.scripts.eval_compare.classify_with_prefilter",
            new_callable=AsyncMock,
        ) as mock_classify,
    ):
        mock_classify.return_value = type(
            "C",
            (),
            {
                "complexity": "komplex",
                "task_type": "architecture",
                "risk_level": "low",
                "confidence": 0.9,
                "cost_budget": "balanced",
            },
        )()
        mock_call.return_value = {
            "content": "CQRS with event store and tenant isolation.",
            "cost_usd": 0.005,
            "latency_s": 0.5,
            "error": False,
        }

        run = await run_eval_mode("Design CQRS SaaS", "single_oracle")

    assert run.mode == "single_oracle"
    assert run.call_count == 1
    mock_call.assert_called_once()


@pytest.mark.asyncio
async def test_single_cheap_uses_default_cheap():
    from fusion.core.config import settings

    with patch("fusion.core.scripts.eval_compare.call_model", new_callable=AsyncMock) as mock_call:
        mock_call.return_value = {
            "content": "ok",
            "cost_usd": 0.0001,
            "latency_s": 0.1,
        }
        run = await run_eval_mode("ping", "single_cheap")

    assert run.mode == "single_cheap"
    mock_call.assert_called_once()
    called_model = mock_call.call_args.kwargs["model"]
    assert called_model == settings.default_cheap_model


@pytest.mark.asyncio
async def test_fusion_mode_delegates_to_run_fusion():
    with patch(
        "fusion.core.scripts.eval_compare.run_fusion", new_callable=AsyncMock
    ) as mock_fusion:
        mock_fusion.return_value = {
            "final_answer": "full answer",
            "total_cost_usd": 0.02,
            "classification": {"complexity": "komplex"},
            "routing": {
                "primary_model": "commandcode/deepseek/deepseek-v4-pro",
                "use_ensemble": True,
            },
            "answers": [{"latency_s": 1.0}, {"latency_s": 1.0}],
            "judge": {"judge_latency_s": 2.0, "judge_model": "judge"},
        }
        run = await run_eval_mode("hard task", "fusion")

    assert run.mode == "fusion"
    assert run.total_cost_usd == 0.02
    mock_fusion.assert_called_once()


def test_render_markdown_includes_roi_summary():
    case = EvalCase(
        prompt="Design CQRS",
        expected_complexity="komplex",
        expected_category="architecture",
        description="Arch",
        quality_rubric="Must mention CQRS and event store",
    )
    from fusion.core.scripts.eval_compare import ModeRun

    row = CompareRow(
        case=case,
        modes={
            "fusion": ModeRun(
                mode="fusion",
                final_answer="CQRS and event store design",
                total_cost_usd=0.02,
                rubric_score=1.0,
                complexity="komplex",
                model="pro",
                latency_s=3.0,
            ),
            "single_oracle": ModeRun(
                mode="single_oracle",
                final_answer="CQRS only",
                total_cost_usd=0.005,
                rubric_score=0.5,
                complexity="komplex",
                model="pro",
                latency_s=0.5,
            ),
        },
    )
    md = _render_markdown([row], ("fusion", "single_oracle"), "single_oracle")
    assert "ROI" in md
    assert "Ensemble lohnt sich" in md or "single_oracle" in md
