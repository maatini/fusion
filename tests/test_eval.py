"""Tests for evaluation harness metrics (Slice 8 + Slice 18 regression/reports)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from fusion.core.eval_metrics import build_extended_metrics, report_to_json_dict
from fusion.core.scripts.eval import (
    EvalCase,
    EvalResult,
    RegressionResult,
    _build_report,
    _render_markdown,
    load_golden,
)

pytestmark = pytest.mark.core


def _sample_fusion_result(
    *,
    complexity: str = "einfach",
    category: str = "reasoning",
    classification_source: str = "rule",
    cost: float = 0.001,
    cost_optimization: str = "",
    use_ensemble: bool = False,
    use_self_critique: bool = False,
) -> dict:
    return {
        "prompt": "test prompt",
        "classification": {
            "complexity": complexity,
            "task_type": category,
            "classification_source": classification_source,
            "confidence": 0.9,
        },
        "routing": {
            "category": category,
            "rule_based": classification_source == "rule",
            "use_ensemble": use_ensemble,
            "use_self_critique": use_self_critique,
            "cost_optimization": cost_optimization,
            "panel": ["commandcode/deepseek/deepseek-v4-flash"],
            "judge_model": "",
        },
        "answers": [{"content": "ok", "cost_usd": cost, "latency_s": 0.1, "error": False}],
        "final_answer": "ok",
        "total_cost_usd": cost,
    }


def test_build_extended_metrics_path_distribution():
    results = [
        _sample_fusion_result(complexity="einfach", cost=0.001),
        _sample_fusion_result(complexity="einfach", cost=0.002),
        _sample_fusion_result(complexity="komplex", cost=0.01, use_ensemble=True),
    ]
    metrics = build_extended_metrics(results)
    assert metrics["prefilter_hit_rate"] == 1.0
    assert metrics["path_distribution"]["einfach"] == pytest.approx(2 / 3, abs=0.01)
    assert metrics["path_distribution"]["komplex"] == pytest.approx(1 / 3, abs=0.01)
    assert metrics["avg_cost_by_path"]["einfach"] == pytest.approx(0.0015, abs=0.0001)
    assert metrics["avg_cost_by_path"]["komplex"] == pytest.approx(0.01, abs=0.0001)


def test_build_extended_metrics_judge_optimization():
    results = [
        _sample_fusion_result(complexity="komplex", cost_optimization="cheaper_judge"),
        _sample_fusion_result(complexity="komplex", cost_optimization=""),
    ]
    metrics = build_extended_metrics(results)
    assert metrics["judge_optimization_rate"] == 0.5


def test_build_extended_metrics_self_critique():
    results = [_sample_fusion_result(complexity="mittel", use_self_critique=True)]
    metrics = build_extended_metrics(results)
    assert metrics["self_critique_rate"] == 1.0


def testload_golden_with_quality_rubric(tmp_path: Path):
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps(
            {
                "prompt": "Design CQRS",
                "expected_complexity": "komplex",
                "expected_category": "architecture",
                "description": "Arch",
                "quality_rubric": "Must mention event store",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cases = load_golden(golden)
    assert len(cases) == 1
    assert cases[0].quality_rubric == "Must mention event store"


def test_render_markdown_includes_extended_metrics():
    case = EvalCase("p", "einfach", "general", "desc", quality_rubric="")
    result = EvalResult(
        case=case,
        fusion_result=_sample_fusion_result(),
        complexity_match=True,
        category_match=True,
    )
    report = _build_report([result], "classified")
    md = _render_markdown(report)
    assert "prefilter_hit_rate" in md or "Pre-filter hit rate" in md
    assert "path_distribution" in md or "Path distribution" in md


def test_report_to_json_dict():
    case = EvalCase("p", "einfach", "general", "desc")
    result = EvalResult(
        case=case,
        fusion_result=_sample_fusion_result(),
        complexity_match=True,
        category_match=True,
    )
    report = _build_report([result], "classified")
    data = report_to_json_dict(report)
    assert "prefilter_hit_rate" in data
    assert "avg_cost_by_path" in data
    assert data["total"] == 1


@pytest.mark.asyncio
async def test_eval_run_one_mocked():
    from fusion.core.scripts.eval import _run_one

    case = EvalCase("What is 2+2?", "einfach", "general", "math")
    mock_result = _sample_fusion_result(complexity="einfach", category="reasoning")

    with patch("fusion.core.scripts.eval.run_fusion", new_callable=AsyncMock) as mock_fusion:
        mock_fusion.return_value = mock_result
        eval_result = await _run_one(case, "classified")

    assert eval_result.complexity_match is True
    mock_fusion.assert_called_once()


# ── Slice 18: enhanced reports tests ─────────────────────────────────────


def test_build_report_has_slice18_fields():
    """_build_report should populate score_distribution, weak_categories, etc."""
    case = EvalCase(
        "Design a CQRS architecture",
        "komplex",
        "architecture",
        "CQRS test",
        quality_rubric="Must mention CQRS and event store.",
    )
    result = EvalResult(
        case=case,
        fusion_result={
            "prompt": "Design CQRS",
            "classification": {"complexity": "komplex", "task_type": "architecture"},
            "routing": {"category": "architecture", "use_ensemble": True},
            "final_answer": "Use CQRS with an event store.",
            "answers": [{"content": "x", "cost_usd": 0.01, "latency_s": 0.1}],
            "total_cost_usd": 0.01,
        },
        complexity_match=True,
        category_match=True,
    )
    report = _build_report([result], "classified")
    assert report.avg_rubric_score > 0
    assert report.score_distribution  # has score buckets
    assert report.weak_categories == []  # score is high enough


def test_build_report_detects_weak_category():
    """Weak categories with avg rubric score < 0.6 should be detected."""
    case = EvalCase(
        "Write a function",
        "einfach",
        "coding",
        "Bad answer",
        quality_rubric="Must mention token bucket, Redis, and circuit breaker.",
    )
    result = EvalResult(
        case=case,
        fusion_result={
            "prompt": "test",
            "classification": {"complexity": "einfach"},
            "routing": {"category": "coding"},
            "final_answer": "Just use a simple counter.",  # None of the rubric terms
            "answers": [{"content": "x", "cost_usd": 0.001, "latency_s": 0.1}],
            "total_cost_usd": 0.001,
        },
        complexity_match=True,
        category_match=True,
    )
    report = _build_report([result], "classified")
    assert len(report.weak_categories) == 1
    assert report.weak_categories[0]["category"] == "coding"
    assert report.weak_categories[0]["avg_score"] == 0.0
    assert report.weak_categories[0]["severity"] == "high"


def test_build_report_complexity_mismatches():
    """When complexity doesn't match expected, it should be in mismatches list."""
    case = EvalCase("What is 2+2?", "mittel", "reasoning", "math")
    result = EvalResult(
        case=case,
        fusion_result={
            "prompt": "What is 2+2?",
            "classification": {"complexity": "einfach"},
            "routing": {"category": "reasoning"},
            "final_answer": "4",
            "answers": [{"content": "4", "cost_usd": 0.001, "latency_s": 0.1}],
            "total_cost_usd": 0.001,
        },
        complexity_match=False,
        category_match=True,
    )
    report = _build_report([result], "classified")
    assert len(report.complexity_mismatches) == 1
    assert report.complexity_mismatches[0]["expected"] == "mittel"
    assert report.complexity_mismatches[0]["actual"] == "einfach"


def test_render_markdown_includes_score_distribution():
    """Markdown report should include score distribution section."""
    case = EvalCase("p", "komplex", "architecture", "test", quality_rubric="Must mention CQRS.")
    result = EvalResult(
        case=case,
        fusion_result={
            "prompt": "p",
            "classification": {"complexity": "komplex"},
            "routing": {"category": "architecture"},
            "final_answer": "CQRS architecture with event sourcing.",
            "answers": [{"content": "x", "cost_usd": 0.01, "latency_s": 0.1}],
            "total_cost_usd": 0.01,
        },
        complexity_match=True,
        category_match=True,
    )
    report = _build_report([result], "classified")
    md = _render_markdown(report)
    assert "Rubric Score Distribution" in md
    assert "Avg rubric score" in md


def test_render_markdown_includes_weak_categories():
    """When weak categories exist, markdown should show them."""
    case = EvalCase("p", "einfach", "reasoning", "test", quality_rubric="Must mention X Y Z.")
    result = EvalResult(
        case=case,
        fusion_result={
            "prompt": "p",
            "classification": {"complexity": "einfach"},
            "routing": {"category": "reasoning"},
            "final_answer": "Just a simple answer.",
            "answers": [{"content": "x", "cost_usd": 0.001, "latency_s": 0.1}],
            "total_cost_usd": 0.001,
        },
        complexity_match=True,
        category_match=True,
    )
    report = _build_report([result], "classified")
    md = _render_markdown(report)
    assert "Weak Categories" in md


def test_render_markdown_includes_complexity_mismatches():
    """Complexity mismatches should appear in markdown."""
    case = EvalCase("What is 2+2?", "komplex", "reasoning", "math")
    result = EvalResult(
        case=case,
        fusion_result={
            "prompt": "What is 2+2?",
            "classification": {"complexity": "einfach"},
            "routing": {"category": "reasoning"},
            "final_answer": "4",
            "answers": [{"content": "4", "cost_usd": 0.001, "latency_s": 0.1}],
            "total_cost_usd": 0.001,
        },
        complexity_match=False,
        category_match=True,
    )
    report = _build_report([result], "classified")
    md = _render_markdown(report)
    assert "Complexity Mismatches" in md


def test_report_no_rubric_scores_no_sections():
    """When no prompts have rubrics, no score/weak section should appear."""
    case = EvalCase("p", "einfach", "general", "desc")
    result = EvalResult(
        case=case,
        fusion_result=_sample_fusion_result(),
        complexity_match=True,
        category_match=True,
    )
    report = _build_report([result], "classified")
    assert report.avg_rubric_score == 0.0
    assert report.score_distribution == {}
    assert report.weak_categories == []


# ── Slice 18: regression tests ──────────────────────────────────────────


def test_regression_result_passes():
    """RegressionResult.passed=True when no regressions."""
    rr = RegressionResult(
        passed=True,
        baseline_total=50,
        current_total=50,
        threshold=0.05,
        metrics={"complexity_accuracy": {"baseline": 0.8, "current": 0.82}},
        regressions=[],
        improvements=[{"metric": "complexity_accuracy", "delta": 0.02}],
        recommendation="All good.",
    )
    assert rr.passed is True
    assert len(rr.regressions) == 0
    assert len(rr.improvements) == 1


def test_regression_result_fails():
    """RegressionResult.passed=False when regressions exist."""
    rr = RegressionResult(
        passed=False,
        baseline_total=50,
        current_total=50,
        threshold=0.05,
        metrics={"complexity_accuracy": {"baseline": 0.8, "current": 0.72}},
        regressions=[{"metric": "complexity_accuracy", "delta": -0.08}],
        improvements=[],
        recommendation="Fix regression.",
    )
    assert rr.passed is False
    assert len(rr.regressions) == 1


def test_load_golden_loads_all(tmp_path: Path):
    """Golden set should load all entries including new Slice 18 prompts."""
    golden = tmp_path / "test_golden.jsonl"
    lines = []
    for i in range(10):
        lines.append(
            json.dumps(
                {
                    "prompt": f"Prompt {i}",
                    "expected_complexity": "einfach",
                    "expected_category": "other",
                    "description": f"Test {i}",
                }
            )
        )
    golden.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cases = load_golden(golden)
    assert len(cases) == 10
    assert cases[0].description == "Test 0"
    assert cases[9].description == "Test 9"


def test_report_to_json_dict_slice18_fields():
    """report_to_json_dict should include avg_rubric_score and weak_categories."""
    case = EvalCase("p", "komplex", "architecture", "test", quality_rubric="Must mention CQRS.")
    result = EvalResult(
        case=case,
        fusion_result={
            "prompt": "p",
            "classification": {"complexity": "komplex"},
            "routing": {"category": "architecture"},
            "final_answer": "CQRS-based architecture.",
            "answers": [{"content": "x", "cost_usd": 0.01, "latency_s": 0.1}],
            "total_cost_usd": 0.01,
        },
        complexity_match=True,
        category_match=True,
    )
    report = _build_report([result], "classified")
    data = report_to_json_dict(report)
    assert "avg_rubric_score" in data
    assert "weak_categories" in data
    assert "complexity_mismatches" in data
    assert isinstance(data["weak_categories"], list)
