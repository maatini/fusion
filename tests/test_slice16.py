"""Tests for self-refinement analysis tool (Slice 16)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from fusion.advanced.scripts.self_refine import (
    _build_analysis_prompt,
    _parse_analysis,
    run_analysis,
)
from fusion.core.utils.cost_tracker import RunFeedback, RunRecord

pytestmark = pytest.mark.advanced


class TestBuildAnalysisPrompt:
    """Tests for prompt construction."""

    def test_empty_runs(self) -> None:
        """Prompt handles empty run list gracefully."""
        prompt = _build_analysis_prompt([], [])
        assert "no runs" in prompt.lower()
        assert "no feedback" in prompt.lower()

    def test_with_runs_and_feedback(self) -> None:
        """Prompt includes run summaries and feedback."""
        runs = [
            RunRecord(
                run_id="abc123",
                timestamp="t",
                prompt="test",
                prompt_hash="h",
                complexity="einfach",
                task_type="general",
                category="reasoning",
                rule_based=True,
                use_ensemble=False,
                panel=[],
                judge_model="",
                judge_type="standard",
                answers=[],
                final_answer="ok",
                total_cost_usd=0.0001,
                total_latency_s=0.5,
                classifier_confidence=0.95,
                escalation_recommended=False,
                success=True,
            )
        ]
        feedback = [
            RunFeedback(
                feedback_id="fb1",
                run_id="abc123",
                score=4,
                comments="Good",
                timestamp="t",
            )
        ]
        prompt = _build_analysis_prompt(runs, feedback)
        assert "abc123" in prompt
        assert "einfach" in prompt
        assert "reasoning" in prompt
        assert "avg_score=4.0" in prompt

    def test_limit_10_runs(self) -> None:
        """Prompt only includes first 10 runs regardless of input size."""
        runs = []
        for i in range(15):
            runs.append(
                RunRecord(
                    run_id=f"run{i}",
                    timestamp="t",
                    prompt=f"p{i}",
                    prompt_hash=f"h{i}",
                    complexity="einfach",
                    task_type="general",
                    category="reasoning",
                    rule_based=True,
                    use_ensemble=False,
                    panel=[],
                    judge_model="",
                    judge_type="standard",
                    answers=[],
                    final_answer="ok",
                    total_cost_usd=0.0001,
                    total_latency_s=0.5,
                    classifier_confidence=0.9,
                    escalation_recommended=False,
                    success=True,
                )
            )
        prompt = _build_analysis_prompt(runs, [])
        # Should contain run0..run9 but not run10+
        assert "run0" in prompt
        assert "run9" in prompt
        assert "run10" not in prompt


class TestParseAnalysis:
    """Tests for JSON extraction from model responses."""

    def test_clean_json(self) -> None:
        """Parses clean JSON directly."""
        raw = (
            '{"overall_assessment": "All good", '
            '"worst_performers": [], "patterns": [], "suggestions": []}'
        )
        result = _parse_analysis(raw)
        assert result["overall_assessment"] == "All good"

    def test_json_in_code_fence(self) -> None:
        """Strips markdown code fences."""
        raw = (
            '```json\n{"overall_assessment": "ok", '
            '"worst_performers": [], "patterns": [], "suggestions": []}\n```'
        )
        result = _parse_analysis(raw)
        assert result["overall_assessment"] == "ok"

    def test_invalid_json(self) -> None:
        """Returns error dict on parse failure."""
        raw = "not json at all"
        result = _parse_analysis(raw)
        assert "error" in result
        assert result["error"] == "Failed to parse analysis"


class TestRunAnalysis:
    """Tests for the async run_analysis function."""

    @pytest.mark.asyncio
    async def test_no_runs(self) -> None:
        """Returns error when no runs exist."""
        with patch("fusion.advanced.scripts.self_refine.load_runs", return_value=[]):
            result = await run_analysis(limit=10)
            assert result == {"error": "no_runs"}

    @pytest.mark.asyncio
    async def test_dry_run(self) -> None:
        """Dry run returns prompt without calling model."""
        runs = [
            RunRecord(
                run_id="abc",
                timestamp="t",
                prompt="test",
                prompt_hash="h",
                complexity="einfach",
                task_type="general",
                category="reasoning",
                rule_based=True,
                use_ensemble=False,
                panel=[],
                judge_model="",
                judge_type="standard",
                answers=[],
                final_answer="ok",
                total_cost_usd=0.0001,
                total_latency_s=0.5,
                classifier_confidence=0.9,
                escalation_recommended=False,
                success=True,
            )
        ]
        with (
            patch("fusion.advanced.scripts.self_refine.load_runs", return_value=runs),
            patch("fusion.advanced.scripts.self_refine.load_feedback", return_value=[]),
        ):
            result = await run_analysis(limit=10, dry_run=True)
            assert result["dry_run"] is True
            assert "prompt_length" in result

    @pytest.mark.asyncio
    async def test_with_model_call(self) -> None:
        """Full analysis with mocked model call."""
        runs = [
            RunRecord(
                run_id="r1",
                timestamp="t",
                prompt="test",
                prompt_hash="h",
                complexity="komplex",
                task_type="architecture",
                category="architecture",
                rule_based=False,
                use_ensemble=True,
                panel=["commandcode/Qwen/Qwen3.7-Max"],
                judge_model="commandcode/Qwen/Qwen3.7-Max",
                judge_type="standard",
                answers=[],
                final_answer="Design answer",
                total_cost_usd=0.015,
                total_latency_s=3.0,
                classifier_confidence=0.45,
                escalation_recommended=False,
                success=True,
            )
        ]
        mock_response = json.dumps(
            {
                "overall_assessment": "Low confidence on architecture tasks",
                "worst_performers": ["r1"],
                "patterns": ["Architecture tasks have low classifier confidence"],
                "suggestions": [
                    {
                        "target": "classifier_prompt",
                        "issue": "Architecture classifier examples are sparse",
                        "fix": "Add 2 more architecture few-shot examples",
                    }
                ],
            }
        )

        with (
            patch("fusion.advanced.scripts.self_refine.load_runs", return_value=runs),
            patch("fusion.advanced.scripts.self_refine.load_feedback", return_value=[]),
            patch(
                "fusion.advanced.scripts.self_refine.call_model", new_callable=AsyncMock
            ) as mock_call,
        ):
            mock_call.return_value = {
                "content": mock_response,
                "cost_usd": 0.001,
                "error": False,
            }
            result = await run_analysis(limit=10)

        assert result["overall_assessment"] == "Low confidence on architecture tasks"
        assert result["worst_performers"] == ["r1"]
        assert len(result["suggestions"]) == 1
        assert result["suggestions"][0]["target"] == "classifier_prompt"

    @pytest.mark.asyncio
    async def test_model_call_error(self) -> None:
        """Handles model call error gracefully."""
        runs = [
            RunRecord(
                run_id="r1",
                timestamp="t",
                prompt="test",
                prompt_hash="h",
                complexity="einfach",
                task_type="general",
                category="reasoning",
                rule_based=True,
                use_ensemble=False,
                panel=[],
                judge_model="",
                judge_type="standard",
                answers=[],
                final_answer="ok",
                total_cost_usd=0.0001,
                total_latency_s=0.5,
                classifier_confidence=0.9,
                escalation_recommended=False,
                success=True,
            )
        ]
        with (
            patch("fusion.advanced.scripts.self_refine.load_runs", return_value=runs),
            patch("fusion.advanced.scripts.self_refine.load_feedback", return_value=[]),
            patch(
                "fusion.advanced.scripts.self_refine.call_model", new_callable=AsyncMock
            ) as mock_call,
        ):
            mock_call.return_value = {
                "content": "",
                "error": True,
                "error_message": "Model timeout",
            }
            result = await run_analysis(limit=10)

        assert "error" in result
        assert result["error"] == "Model timeout"
