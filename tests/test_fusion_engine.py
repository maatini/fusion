"""Tests for the Fusion Engine (Slice 4 + 5) — with cost_budget support."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from fusion.core.fusion_engine import (
    _build_critique_prompt,
    _build_judge_prompt,
    _extract_critique_json,
    _extract_judge_json,
    _fallback_answer,
    run_fusion,
)

pytestmark = pytest.mark.core


@pytest.mark.asyncio
async def test_run_fusion_single_path():
    """Single-model path when complexity is einfach."""
    with patch("fusion.core.fusion_engine.append_run") as mock_log:
        with patch(
            "fusion.core.fusion_engine.classify_with_prefilter", new_callable=AsyncMock
        ) as mock_classify:
            mock_classify.return_value.complexity = "einfach"
            mock_classify.return_value.task_type = "general"
            mock_classify.return_value.risk_level = "low"
            mock_classify.return_value.confidence = 0.9
            mock_classify.return_value.cost_budget = "balanced"
            mock_classify.return_value.classification_source = "llm"
            mock_classify.return_value.to_dict.return_value = {
                "complexity": "einfach",
                "task_type": "general",
                "reasoning_depth": "low",
                "needs_tools": False,
                "risk_level": "low",
                "confidence": 0.9,
                "cost_budget": "balanced",
                "classification_source": "llm",
            }

            with patch("fusion.core.fusion_engine.call_model", new_callable=AsyncMock) as mock_call:
                mock_call.return_value = {
                    "content": "TCP is reliable, UDP is fire-and-forget.",
                    "usage": {},
                    "cost_usd": 0.0001,
                    "model": "commandcode/deepseek/deepseek-v4-flash",
                    "latency_s": 0.5,
                    "error": False,
                }
                result = await run_fusion("Explain TCP vs UDP briefly")

    mock_log.assert_called_once()
    assert result["routing"]["use_ensemble"] is False
    assert result["final_answer"] == "TCP is reliable, UDP is fire-and-forget."
    assert result["total_cost_usd"] == 0.0001
    assert result["answers"][0]["cost_usd"] == 0.0001
    assert result["routing"]["cost_budget"] == "balanced"


@pytest.mark.asyncio
async def test_run_fusion_ensemble_with_judge():
    """Ensemble path calls panel + judge and returns synthesized answer."""
    with patch("fusion.core.fusion_engine.append_run") as mock_log:
        with patch("fusion.core.fusion_engine.classify", new_callable=AsyncMock) as mock_classify:
            mock_classify.return_value.complexity = "komplex"
            mock_classify.return_value.task_type = "architecture"
            mock_classify.return_value.risk_level = "high"
            mock_classify.return_value.confidence = 0.9
            mock_classify.return_value.cost_budget = "balanced"
            mock_classify.return_value.to_dict.return_value = {
                "complexity": "komplex",
                "task_type": "architecture",
                "reasoning_depth": "high",
                "needs_tools": False,
                "risk_level": "high",
                "confidence": 0.9,
                "cost_budget": "balanced",
            }

            with patch("fusion.core.fusion_engine.call_many", new_callable=AsyncMock) as mock_many:
                mock_many.return_value = [
                    {
                        "content": "Answer A",
                        "usage": {},
                        "cost_usd": 0.001,
                        "model": "commandcode/Qwen/Qwen3.7-Max",
                        "latency_s": 1.0,
                        "error": False,
                    },
                    {
                        "content": "Answer B",
                        "usage": {},
                        "cost_usd": 0.001,
                        "model": "commandcode/zai-org/GLM-5.1",
                        "latency_s": 1.0,
                        "error": False,
                    },
                ]

                with patch(
                    "fusion.core.fusion_engine.call_model", new_callable=AsyncMock
                ) as mock_judge:
                    mock_judge.return_value = {
                        "content": (
                            '{"analysis": "Qwen dominated", "final_answer": "Final A", '
                            '"confidence_score": 0.9, "escalation_recommended": false, '
                            '"premium_judge_needed": false, "used_models": [], '
                            '"potential_savings_note": ""}'
                        ),
                        "usage": {},
                        "cost_usd": 0.002,
                        "model": "openrouter/anthropic/claude-opus-4-8",
                        "latency_s": 2.0,
                        "error": False,
                    }

                    result = await run_fusion(
                        "Design a complete architecture", force_complexity="komplex"
                    )

    mock_log.assert_called_once()
    assert result["routing"]["use_ensemble"] is True
    assert result["routing"]["judge_type"] == "premium"
    assert result["final_answer"] == "Final A"
    assert result["judge"]["confidence_score"] == 0.9
    assert result["total_cost_usd"] == pytest.approx(0.004, 0.0001)
    # New cost optimization fields are included in routing
    assert "cost_optimization" in result["routing"]
    assert "original_judge_model" in result["routing"]
    assert "panel_estimated_cost" in result["routing"]
    assert "judge_estimated_cost" in result["routing"]


@pytest.mark.asyncio
async def test_run_fusion_self_critique_path():
    """Mittel uses primary model + flash self-critique instead of ensemble."""
    with patch("fusion.core.fusion_engine.append_run") as mock_log:
        with patch("fusion.core.fusion_engine.classify", new_callable=AsyncMock) as mock_classify:
            mock_classify.return_value.complexity = "mittel"
            mock_classify.return_value.task_type = "coding"
            mock_classify.return_value.risk_level = "low"
            mock_classify.return_value.confidence = 0.8
            mock_classify.return_value.cost_budget = "balanced"
            mock_classify.return_value.classification_source = "llm"
            mock_classify.return_value.to_dict.return_value = {
                "complexity": "mittel",
                "task_type": "coding",
                "reasoning_depth": "medium",
                "needs_tools": False,
                "risk_level": "low",
                "confidence": 0.8,
                "cost_budget": "balanced",
                "classification_source": "llm",
            }

            with patch("fusion.core.fusion_engine.call_model", new_callable=AsyncMock) as mock_call:
                mock_call.side_effect = [
                    {
                        "content": "Draft rate limiter code",
                        "usage": {},
                        "cost_usd": 0.002,
                        "model": "commandcode/deepseek/deepseek-v4-pro",
                        "latency_s": 1.0,
                        "error": False,
                    },
                    {
                        "content": (
                            '{"critique": "add Redis", "final_answer": "Improved limiter", '
                            '"confidence_score": 0.88}'
                        ),
                        "usage": {},
                        "cost_usd": 0.0002,
                        "model": "commandcode/deepseek/deepseek-v4-flash",
                        "latency_s": 0.4,
                        "error": False,
                    },
                ]
                result = await run_fusion("Some coding problem", force_complexity="mittel")

    mock_log.assert_called_once()
    assert result["routing"]["use_self_critique"] is True
    assert result["routing"]["use_ensemble"] is False
    assert result["final_answer"] == "Improved limiter"
    assert result["critique"]["confidence_score"] == 0.88
    assert result["total_cost_usd"] == pytest.approx(0.0022, 0.0001)
    assert mock_call.call_count == 2


@pytest.mark.asyncio
async def test_run_fusion_critique_json_fallback():
    """If critique returns non-JSON, fallback to primary draft answer."""
    with patch("fusion.core.fusion_engine.append_run"):
        with patch("fusion.core.fusion_engine.classify", new_callable=AsyncMock) as mock_classify:
            mock_classify.return_value.complexity = "mittel"
            mock_classify.return_value.task_type = "coding"
            mock_classify.return_value.risk_level = "low"
            mock_classify.return_value.confidence = 0.8
            mock_classify.return_value.cost_budget = "balanced"
            mock_classify.return_value.to_dict.return_value = {
                "complexity": "mittel",
                "task_type": "coding",
                "reasoning_depth": "medium",
                "needs_tools": False,
                "risk_level": "low",
                "confidence": 0.8,
                "cost_budget": "balanced",
                "classification_source": "llm",
            }

            with patch("fusion.core.fusion_engine.call_model", new_callable=AsyncMock) as mock_call:
                mock_call.side_effect = [
                    {
                        "content": "Draft answer",
                        "usage": {},
                        "cost_usd": 0.001,
                        "model": "commandcode/deepseek/deepseek-v4-pro",
                        "latency_s": 1.0,
                        "error": False,
                    },
                    {
                        "content": "not valid json",
                        "usage": {},
                        "cost_usd": 0.0001,
                        "model": "commandcode/deepseek/deepseek-v4-flash",
                        "latency_s": 0.3,
                        "error": False,
                    },
                ]
                result = await run_fusion("Some coding problem", force_complexity="mittel")

    assert result["final_answer"] == "Draft answer"


def test_build_critique_prompt_includes_draft():
    prompt = _build_critique_prompt(
        question="Fix the bug",
        draft="Draft fix",
        category="coding",
        primary_model="commandcode/deepseek/deepseek-v4-pro",
    )
    assert "Fix the bug" in prompt
    assert "Draft fix" in prompt
    assert "deepseek-v4-pro" in prompt


def test_extract_critique_json_valid():
    text = '{"critique": "ok", "final_answer": "done", "confidence_score": 0.9}'
    parsed = _extract_critique_json(text)
    assert parsed["final_answer"] == "done"
    assert parsed["confidence_score"] == 0.9


def test_build_judge_prompt_includes_candidates():
    candidates = [
        {"model": "commandcode/Qwen/Qwen3.7-Max", "content": "Answer A"},
        {"model": "commandcode/zai-org/GLM-5.1", "content": "Answer B"},
    ]
    prompt = _build_judge_prompt(
        question="What is the best architecture?",
        candidates=candidates,
        category="architecture",
        judge_type="standard",
    )
    assert "CANDIDATE (model=commandcode/Qwen/Qwen3.7-Max, weight=1.85)" in prompt
    assert "CANDIDATE (model=commandcode/zai-org/GLM-5.1, weight=1.5)" in prompt
    assert "Answer A" in prompt
    assert "Answer B" in prompt


def test_build_judge_prompt_fallback_no_markers():
    """When template has no CANDIDATES markers, fallback to simple replacement."""
    candidates = [
        {"model": "commandcode/deepseek/deepseek-v4-pro", "content": "Answer"},
    ]
    with patch("fusion.core.fusion_engine.load_judge_template") as mock_load:
        # Template without {{#CANDIDATES}}...{{/CANDIDATES}} markers
        mock_load.return_value = (
            "Question: {{QUESTION}}\nCategory: {{CATEGORY}}\n"
            "Premium: {{PREMIUM_JUDGE}}\n\n{{/CANDIDATES}}"
        )
        prompt = _build_judge_prompt(
            question="Q?",
            candidates=candidates,
            category="coding",
            judge_type="standard",
        )
    assert "{{QUESTION}}" not in prompt
    assert "CANDIDATE" in prompt
    assert "Answer" in prompt


def test_extract_judge_json_valid():
    text = (
        '{"analysis": "ok", "final_answer": "42", "confidence_score": 0.95, '
        '"escalation_recommended": false, "premium_judge_needed": false, '
        '"used_models": [], "potential_savings_note": ""}'
    )
    parsed = _extract_judge_json(text)
    assert parsed["final_answer"] == "42"
    assert parsed["confidence_score"] == 0.95


def test_extract_judge_json_invalid_returns_empty():
    parsed = _extract_judge_json("not json")
    assert "final_answer" not in parsed
    assert parsed == {}


def test_extract_judge_json_non_dict_result():
    """When JSON parses to a non-dict (e.g., a string), wrap in final_answer."""
    result = _extract_judge_json('"just a plain string"')
    assert result == {"final_answer": "just a plain string"}

    result_list = _extract_judge_json("[1, 2, 3]")
    assert result_list == {"final_answer": "[1, 2, 3]"}


def test_extract_judge_json_fallback_success():
    """When initial parse fails, regex fallback finds and parses JSON inside text."""
    text = (
        'Some prefix {"analysis": "ok", '
        '"final_answer": "extracted", "confidence_score": 0.9} trailing'
    )
    result = _extract_judge_json(text)
    assert result["final_answer"] == "extracted"
    assert result["confidence_score"] == 0.9


def test_extract_judge_json_fallback_inner_failure():
    """When regex finds braces but inner parse also fails, return empty dict."""
    text = "prefix {not valid json inside braces} suffix"
    result = _extract_judge_json(text)
    assert result == {}


def test_fallback_answer_picks_first_success():
    answers = [
        {"error": True, "content": ""},
        {"error": False, "content": "Good answer"},
    ]
    assert _fallback_answer(answers) == "Good answer"


def test_fallback_answer_no_valid():
    answers = [{"error": True, "content": ""}]
    assert _fallback_answer(answers) == "[No valid answer from any model]"


# --- Missing coverage tests (Slice 5 error paths) ---


@pytest.mark.asyncio
async def test_run_fusion_judge_error_triggers_fallback():
    """When judge returns error=True, fall back to first successful answer."""
    with patch("fusion.core.fusion_engine.append_run"):
        with patch("fusion.core.fusion_engine.classify", new_callable=AsyncMock) as mock_classify:
            mock_classify.return_value.complexity = "komplex"
            mock_classify.return_value.task_type = "coding"
            mock_classify.return_value.risk_level = "low"
            mock_classify.return_value.confidence = 0.8
            mock_classify.return_value.cost_budget = "balanced"
            mock_classify.return_value.to_dict.return_value = {
                "complexity": "komplex",
                "task_type": "coding",
                "reasoning_depth": "medium",
                "needs_tools": False,
                "risk_level": "low",
                "confidence": 0.8,
                "cost_budget": "balanced",
            }

            with patch("fusion.core.fusion_engine.call_many", new_callable=AsyncMock) as mock_many:
                mock_many.return_value = [
                    {
                        "content": "Worker answer",
                        "usage": {},
                        "cost_usd": 0.001,
                        "model": "commandcode/deepseek/deepseek-v4-pro",
                        "latency_s": 0.5,
                        "error": False,
                    },
                ]

                with patch(
                    "fusion.core.fusion_engine.call_model", new_callable=AsyncMock
                ) as mock_judge:
                    mock_judge.return_value = {
                        "content": "",
                        "usage": {},
                        "cost_usd": 0.001,
                        "model": "commandcode/Qwen/Qwen3.7-Max",
                        "latency_s": 0.3,
                        "error": True,
                        "error_message": "Judge API rate limited",
                    }

                    result = await run_fusion("Some coding problem", force_complexity="komplex")

    assert result["final_answer"] == "Worker answer"
    assert result["judge"]["error"] == "Judge API rate limited"


@pytest.mark.asyncio
async def test_run_fusion_judge_exception_triggers_fallback():
    """When judge call_model raises an exception, fall back to first answer."""
    with patch("fusion.core.fusion_engine.append_run"):
        with patch("fusion.core.fusion_engine.classify", new_callable=AsyncMock) as mock_classify:
            mock_classify.return_value.complexity = "komplex"
            mock_classify.return_value.task_type = "coding"
            mock_classify.return_value.risk_level = "low"
            mock_classify.return_value.confidence = 0.8
            mock_classify.return_value.cost_budget = "balanced"
            mock_classify.return_value.to_dict.return_value = {
                "complexity": "komplex",
                "task_type": "coding",
                "reasoning_depth": "medium",
                "needs_tools": False,
                "risk_level": "low",
                "confidence": 0.8,
                "cost_budget": "balanced",
            }

            with patch("fusion.core.fusion_engine.call_many", new_callable=AsyncMock) as mock_many:
                mock_many.return_value = [
                    {
                        "content": "Worker answer",
                        "usage": {},
                        "cost_usd": 0.001,
                        "model": "commandcode/deepseek/deepseek-v4-pro",
                        "latency_s": 0.5,
                        "error": False,
                    },
                ]

                with patch(
                    "fusion.core.fusion_engine.call_model", new_callable=AsyncMock
                ) as mock_judge:
                    mock_judge.side_effect = RuntimeError("Judge timeout")

                    result = await run_fusion(
                        "Some architecture problem", force_complexity="komplex"
                    )

    assert result["final_answer"] == "Worker answer"
    assert result["judge"]["error"] == "Judge timeout"


@pytest.mark.asyncio
async def test_run_fusion_cost_guard_exceeded():
    """When total_cost > 0.05, cost_guard_exceeded is set in judge_info."""
    with patch("fusion.core.fusion_engine.append_run"):
        with patch("fusion.core.fusion_engine.call_model", new_callable=AsyncMock) as mock_call:
            mock_call.return_value = {
                "content": "Answer",
                "usage": {},
                "cost_usd": 0.10,  # exceeds 0.05 threshold
                "model": "commandcode/deepseek/deepseek-v4-flash",
                "latency_s": 0.5,
                "error": False,
            }
            result = await run_fusion("Simple prompt")

    assert result["classification"]["classification_source"] == "rule"
    assert result["judge"]["cost_guard_exceeded"] is True
    assert result["judge"]["cost_guard_threshold"] == 0.05


@pytest.mark.asyncio
async def test_run_fusion_skips_classifier_on_prefilter_hit():
    """Trivial prompts use rule pre-filter and never call the classifier LLM."""
    with patch("fusion.core.fusion_engine.append_run"):
        with patch("fusion.core.classifier.classify", new_callable=AsyncMock) as mock_classify:
            with patch("fusion.core.fusion_engine.call_model", new_callable=AsyncMock) as mock_call:
                mock_call.return_value = {
                    "content": "4",
                    "usage": {},
                    "cost_usd": 0.0001,
                    "model": "commandcode/deepseek/deepseek-v4-flash",
                    "latency_s": 0.2,
                    "error": False,
                }
                result = await run_fusion("What is 2+2?")

    mock_classify.assert_not_called()
    assert result["classification"]["classification_source"] == "rule"
    assert result["classification"]["complexity"] == "einfach"
    assert result["routing"]["rule_based"] is True
    assert result["routing"]["use_ensemble"] is False


# --- Additional edge case tests (critique error/exception paths) ---


@pytest.mark.asyncio
async def test_run_fusion_critique_call_returns_error():
    """When critique call_model returns error=True, fallback to draft answer."""
    with patch("fusion.core.fusion_engine.append_run"):
        with patch("fusion.core.fusion_engine.classify", new_callable=AsyncMock) as mock_classify:
            mock_classify.return_value.complexity = "mittel"
            mock_classify.return_value.task_type = "coding"
            mock_classify.return_value.risk_level = "low"
            mock_classify.return_value.confidence = 0.8
            mock_classify.return_value.cost_budget = "balanced"
            mock_classify.return_value.to_dict.return_value = {
                "complexity": "mittel",
                "task_type": "coding",
                "reasoning_depth": "medium",
                "needs_tools": False,
                "risk_level": "low",
                "confidence": 0.8,
                "cost_budget": "balanced",
                "classification_source": "llm",
            }

            with patch("fusion.core.fusion_engine.call_model", new_callable=AsyncMock) as mock_call:
                mock_call.side_effect = [
                    {
                        "content": "Draft code answer",
                        "usage": {},
                        "cost_usd": 0.002,
                        "model": "commandcode/deepseek/deepseek-v4-pro",
                        "latency_s": 1.0,
                        "error": False,
                    },
                    {
                        "content": "",
                        "usage": {},
                        "cost_usd": 0.0,
                        "model": "commandcode/deepseek/deepseek-v4-flash",
                        "latency_s": 0.3,
                        "error": True,
                        "error_message": "Critique API error",
                    },
                ]
                result = await run_fusion("Some coding problem", force_complexity="mittel")

    assert result["final_answer"] == "Draft code answer"
    assert result["critique"]["error"] == "Critique API error"
    assert result["total_cost_usd"] == 0.002


@pytest.mark.asyncio
async def test_run_fusion_critique_call_raises_exception():
    """When critique call_model raises exception, fallback to draft answer."""
    with patch("fusion.core.fusion_engine.append_run"):
        with patch("fusion.core.fusion_engine.classify", new_callable=AsyncMock) as mock_classify:
            mock_classify.return_value.complexity = "mittel"
            mock_classify.return_value.task_type = "coding"
            mock_classify.return_value.risk_level = "low"
            mock_classify.return_value.confidence = 0.8
            mock_classify.return_value.cost_budget = "balanced"
            mock_classify.return_value.to_dict.return_value = {
                "complexity": "mittel",
                "task_type": "coding",
                "reasoning_depth": "medium",
                "needs_tools": False,
                "risk_level": "low",
                "confidence": 0.8,
                "cost_budget": "balanced",
                "classification_source": "llm",
            }

            with patch("fusion.core.fusion_engine.call_model", new_callable=AsyncMock) as mock_call:
                mock_call.side_effect = [
                    {
                        "content": "Draft from primary",
                        "usage": {},
                        "cost_usd": 0.003,
                        "model": "commandcode/deepseek/deepseek-v4-pro",
                        "latency_s": 1.0,
                        "error": False,
                    },
                    RuntimeError("Critique timeout"),
                ]
                result = await run_fusion("Some coding problem", force_complexity="mittel")

    assert result["final_answer"] == "Draft from primary"
    assert result["critique"]["error"] == "Critique timeout"


@pytest.mark.asyncio
async def test_run_fusion_critique_empty_draft():
    """When primary returns empty content + critique error, final_answer is fallback text."""
    with patch("fusion.core.fusion_engine.append_run"):
        with patch("fusion.core.fusion_engine.classify", new_callable=AsyncMock) as mock_classify:
            mock_classify.return_value.complexity = "mittel"
            mock_classify.return_value.task_type = "coding"
            mock_classify.return_value.risk_level = "low"
            mock_classify.return_value.confidence = 0.8
            mock_classify.return_value.cost_budget = "balanced"
            mock_classify.return_value.to_dict.return_value = {
                "complexity": "mittel",
                "task_type": "coding",
                "reasoning_depth": "medium",
                "needs_tools": False,
                "risk_level": "low",
                "confidence": 0.8,
                "cost_budget": "balanced",
                "classification_source": "llm",
            }

            with patch("fusion.core.fusion_engine.call_model", new_callable=AsyncMock) as mock_call:
                mock_call.side_effect = [
                    {
                        "content": "",  # empty draft
                        "usage": {},
                        "cost_usd": 0.001,
                        "model": "commandcode/deepseek/deepseek-v4-pro",
                        "latency_s": 1.0,
                        "error": False,
                    },
                    {
                        "content": "",
                        "usage": {},
                        "cost_usd": 0.0,
                        "model": "commandcode/deepseek/deepseek-v4-flash",
                        "latency_s": 0.3,
                        "error": True,
                        "error_message": "Critique failed",
                    },
                ]
                result = await run_fusion("Some coding problem", force_complexity="mittel")

    assert result["final_answer"] == "[No valid answer]"


def test_extract_critique_json_non_dict():
    """When critique JSON parses to a non-dict, wrap in final_answer."""
    result = _extract_critique_json('"just a string comment"')
    assert result == {"final_answer": "just a string comment"}


def test_extract_critique_json_invalid():
    """Invalid JSON returns empty dict from critique extraction."""
    assert _extract_critique_json("not json {{") == {}
