"""Tests for cost tracking and run persistence (Slice 5)."""

from __future__ import annotations

import json

import pytest

from fusion.core.utils.cost_tracker import (
    RunFeedback,
    RunRecord,
    _detect_estimation_method,
    _estimate_cost_for_usage,
    append_feedback,
    append_run,
    calibrate_cost_model,
    check_cost_guard,
    compute_feedback_stats,
    compute_stats,
    estimate_judge_cost,
    estimate_panel_cost,
    estimate_tokens,
    find_cheapest_model,
    load_feedback,
    load_runs,
    make_run_record,
)

pytestmark = pytest.mark.core


def test__estimate_cost_for_usage_known_model():
    cost = _estimate_cost_for_usage(
        "commandcode/deepseek/deepseek-v4-pro",
        {"prompt_tokens": 2000, "completion_tokens": 1000},
    )
    expected = round((2000 / 1000) * 0.0006 + (1000 / 1000) * 0.0018, 6)
    assert cost == expected


def test__estimate_cost_for_usage_unknown_model():
    cost = _estimate_cost_for_usage(
        "unknown/model", {"prompt_tokens": 1000, "completion_tokens": 1000}
    )
    assert cost == 0.0


def test_estimate_cost_zero_usage():
    assert _estimate_cost_for_usage("commandcode/deepseek/deepseek-v4-pro", {}) == 0.0


def test_run_record_roundtrip():
    data = {
        "run_id": "abc123",
        "timestamp": "2026-01-01T00:00:00Z",
        "prompt": "Hello",
        "prompt_hash": "deadbeef",
        "complexity": "einfach",
        "task_type": "general",
        "category": "general",
        "rule_based": True,
        "use_ensemble": False,
        "panel": ["commandcode/deepseek/deepseek-v4-flash"],
        "judge_model": "commandcode/deepseek/deepseek-v4-flash",
        "judge_type": "standard",
        "answers": [],
        "final_answer": "Hi",
        "total_cost_usd": 0.0001,
        "total_latency_s": 0.5,
        "classifier_confidence": 0.9,
        "escalation_recommended": False,
        "success": True,
        "cost_optimization": "",
        "original_judge_model": "",
        "panel_estimated_cost": 0.0,
        "judge_estimated_cost": 0.0,
        "cost_estimation_method": "",
        "estimated_char_count": 0,
        "estimated_token_count": 0,
    }
    record = RunRecord.from_dict(data)
    assert record.to_dict() == data


def test_make_run_record_from_fusion_result():
    result = {
        "classification": {
            "complexity": "einfach",
            "task_type": "general",
            "confidence": 0.95,
        },
        "routing": {
            "use_ensemble": False,
            "primary_model": "commandcode/deepseek/deepseek-v4-flash",
            "panel": ["commandcode/deepseek/deepseek-v4-flash"],
            "category": "general",
            "judge_model": "commandcode/deepseek/deepseek-v4-flash",
            "judge_type": "standard",
            "rule_based": True,
        },
        "answers": [
            {
                "content": "Hi",
                "cost_usd": 0.0001,
                "latency_s": 0.5,
                "error": False,
            }
        ],
        "final_answer": "Hi",
        "judge": {},
        "total_cost_usd": 0.0001,
        "prompt": "Hello",
    }
    record = make_run_record(result)
    assert record.complexity == "einfach"
    assert record.category == "general"
    assert record.rule_based is True
    assert record.total_cost_usd == 0.0001
    assert record.success is True


def test_make_run_record_with_judge_latency():
    """Judge latency is included in total_latency_s when present."""
    result = {
        "classification": {
            "complexity": "komplex",
            "task_type": "architecture",
            "confidence": 0.9,
        },
        "routing": {
            "use_ensemble": True,
            "primary_model": "commandcode/deepseek/deepseek-v4-pro",
            "panel": ["commandcode/Qwen/Qwen3.7-Max", "commandcode/zai-org/GLM-5.1"],
            "category": "architecture",
            "judge_model": "commandcode/Qwen/Qwen3.7-Max",
            "judge_type": "standard",
            "rule_based": False,
        },
        "answers": [
            {"content": "A", "cost_usd": 0.001, "latency_s": 1.0, "error": False},
            {"content": "B", "cost_usd": 0.001, "latency_s": 1.5, "error": False},
        ],
        "final_answer": "Final",
        "judge": {
            "judge_cost_usd": 0.002,
            "judge_latency_s": 0.8,
            "error": None,
        },
        "total_cost_usd": 0.004,
        "prompt": "Design architecture",
    }
    record = make_run_record(result)
    assert record.total_latency_s == pytest.approx(3.3, 0.01)  # 1.0 + 1.5 + 0.8
    assert record.total_cost_usd == 0.004
    assert record.use_ensemble is True


def test_load_runs_and_compute_stats(tmp_path):
    log_file = tmp_path / "test_runs.jsonl"
    records = [
        {
            "run_id": "1",
            "timestamp": "2026-01-01T00:00:00Z",
            "prompt": "p1",
            "prompt_hash": "h1",
            "complexity": "einfach",
            "task_type": "general",
            "category": "general",
            "rule_based": True,
            "use_ensemble": False,
            "panel": [],
            "judge_model": "",
            "judge_type": "standard",
            "answers": [],
            "final_answer": "a1",
            "total_cost_usd": 0.0001,
            "total_latency_s": 0.5,
            "classifier_confidence": 0.9,
            "escalation_recommended": False,
            "success": True,
        },
        {
            "run_id": "2",
            "timestamp": "2026-01-01T00:00:01Z",
            "prompt": "p2",
            "prompt_hash": "h2",
            "complexity": "komplex",
            "task_type": "architecture",
            "category": "architecture",
            "rule_based": False,
            "use_ensemble": True,
            "panel": [],
            "judge_model": "",
            "judge_type": "standard",
            "answers": [],
            "final_answer": "a2",
            "total_cost_usd": 0.005,
            "total_latency_s": 2.0,
            "classifier_confidence": 0.8,
            "escalation_recommended": False,
            "success": True,
        },
    ]
    with log_file.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(f"{json.dumps(r)}\n")

    runs = load_runs(log_file)
    assert len(runs) == 2
    stats = compute_stats(runs)
    assert stats["count"] == 2
    assert stats["total_cost_usd"] == pytest.approx(0.0051, 0.00001)
    assert stats["avg_cost_usd"] == pytest.approx(0.00255, 0.00001)
    assert stats["rule_based_rate"] == 0.5
    assert stats["ensemble_rate"] == 0.5
    assert "general" in stats["by_category"]
    assert "architecture" in stats["by_category"]


def test_compute_stats_empty():
    stats = compute_stats([])
    assert stats == {"count": 0}


def test_check_cost_guard_exceeded():
    assert check_cost_guard(0.1, threshold=0.05) is True


def test_check_cost_guard_not_exceeded():
    assert check_cost_guard(0.01, threshold=0.05) is False


# --- Additional coverage tests (Slice 5 edge cases) ---


def test_append_run_writes_jsonl(tmp_path):
    """The real append_run writes a JSONL line and returns a RunRecord."""
    log_file = tmp_path / "runs.jsonl"
    result = {
        "classification": {
            "complexity": "einfach",
            "task_type": "general",
            "confidence": 0.9,
        },
        "routing": {
            "use_ensemble": False,
            "primary_model": "commandcode/deepseek/deepseek-v4-flash",
            "panel": ["commandcode/deepseek/deepseek-v4-flash"],
            "category": "general",
            "judge_model": "commandcode/deepseek/deepseek-v4-flash",
            "judge_type": "standard",
            "rule_based": False,
        },
        "answers": [{"content": "ok", "cost_usd": 0.0001, "latency_s": 0.3, "error": False}],
        "final_answer": "ok",
        "judge": {},
        "total_cost_usd": 0.0001,
        "prompt": "test",
    }

    record = append_run(result, path=log_file)

    assert record.complexity == "einfach"
    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert data["prompt"] == "test"
    assert data["total_cost_usd"] == 0.0001


def test_load_runs_file_not_found(tmp_path):
    """load_runs returns empty list when file doesn't exist."""
    missing = tmp_path / "nonexistent.jsonl"
    assert load_runs(missing) == []


def test_load_runs_skips_empty_lines(tmp_path):
    """load_runs skips blank lines in the JSONL file."""
    log_file = tmp_path / "runs.jsonl"
    log_file.write_text(
        encoding="utf-8",
        data=(
            '{"run_id":"1","timestamp":"2026-01-01T00:00:00Z","prompt":"p1",'
            '"prompt_hash":"h1","complexity":"einfach","task_type":"general",'
            '"category":"general","rule_based":true,"use_ensemble":false,"panel":[],'
            '"judge_model":"","judge_type":"standard","answers":[],"final_answer":"a1",'
            '"total_cost_usd":0.0001,"total_latency_s":0.5,"classifier_confidence":0.9,'
            '"escalation_recommended":false,"success":true}\n'
            "\n"
            '{"run_id":"2","timestamp":"2026-01-01T00:00:01Z","prompt":"p2",'
            '"prompt_hash":"h2","complexity":"komplex","task_type":"architecture",'
            '"category":"architecture","rule_based":false,"use_ensemble":true,"panel":[],'
            '"judge_model":"","judge_type":"standard","answers":[],"final_answer":"a2",'
            '"total_cost_usd":0.005,"total_latency_s":2.0,"classifier_confidence":0.8,'
            '"escalation_recommended":false,"success":true}\n'
            "\n"
        ),
    )

    runs = load_runs(log_file)
    assert len(runs) == 2


def test_load_runs_skips_corrupted_json(tmp_path):
    """load_runs silently skips lines with invalid JSON."""
    log_file = tmp_path / "runs.jsonl"
    log_file.write_text(
        encoding="utf-8",
        data=(
            '{"run_id":"1","timestamp":"2026-01-01T00:00:00Z","prompt":"p1",'
            '"prompt_hash":"h1","complexity":"einfach","task_type":"general",'
            '"category":"general","rule_based":true,"use_ensemble":false,"panel":[],'
            '"judge_model":"","judge_type":"standard","answers":[],"final_answer":"a1",'
            '"total_cost_usd":0.0001,"total_latency_s":0.5,"classifier_confidence":0.9,'
            '"escalation_recommended":false,"success":true}\n'
            "this is not json at all\n"
            '{"run_id":"3","timestamp":"2026-01-01T00:00:02Z","prompt":"p3",'
            '"prompt_hash":"h3","complexity":"mittel","task_type":"coding",'
            '"category":"coding","rule_based":false,"use_ensemble":true,"panel":[],'
            '"judge_model":"","judge_type":"standard","answers":[],"final_answer":"a3",'
            '"total_cost_usd":0.003,"total_latency_s":1.0,"classifier_confidence":0.7,'
            '"escalation_recommended":false,"success":true}\n'
        ),
    )

    runs = load_runs(log_file)
    assert len(runs) == 2
    assert runs[0].run_id == "1"
    assert runs[1].run_id == "3"


# --- Cost estimation helpers (Slice 8 — cost-aware judge optimization) ---


def test_estimate_tokens_empty():
    assert estimate_tokens("") == 0


def test_estimate_tokens_short():
    assert estimate_tokens("hello") >= 1  # at least 1 for non-empty


def test_estimate_tokens_typical():
    text = "x" * 100
    tokens = estimate_tokens(text)
    # With 4.0 chars/token: 25. With calibrated ratio (~2.8): ~35.
    # Just verify it's in a reasonable range.
    assert 20 <= tokens <= 50


def test_estimate_panel_cost_known_models():
    panel = [
        "commandcode/deepseek/deepseek-v4-pro",
        "commandcode/xiaomi/mimo-v2.5-pro",
    ]
    prompt = "x" * 2000  # tokens depend on calibrated ratio
    cost = estimate_panel_cost(panel, prompt, expected_output_tokens=800)
    # Cost should be positive and reasonable (< $0.01 for 2 models)
    assert 0.001 < cost < 0.01


def test_estimate_panel_cost_empty_panel():
    assert estimate_panel_cost([], "test") == 0.0


def test_estimate_panel_cost_free_model():
    panel = ["commandcode/MiniMaxAI/MiniMax-M3-Free"]
    cost = estimate_panel_cost(panel, "test", expected_output_tokens=800)
    assert cost == 0.0  # free model has zero cost rates


def test_estimate_judge_cost():
    template = "You are a judge. Evaluate answers. Question: {{QUESTION}}"
    question = "What is 2+2?"
    cost = estimate_judge_cost(
        "commandcode/Qwen/Qwen3.7-Max",
        template,
        question,
        candidate_count=2,
    )
    # Should produce a positive, non-zero result
    assert cost > 0.0
    assert cost < 0.1  # should not be unreasonably high


def test_estimate_judge_cost_zero_candidates():
    template = "Judge template here. Question: {{QUESTION}}"
    question = "A question"
    cost = estimate_judge_cost(
        "commandcode/deepseek/deepseek-v4-flash",
        template,
        question,
        candidate_count=0,
    )
    assert cost >= 0.0


def test_find_cheapest_model():
    models = [
        "commandcode/Qwen/Qwen3.7-Max",  # 0.0012 + 0.0035 = 0.0047
        "commandcode/deepseek/deepseek-v4-flash",  # 0.00008 + 0.00035 = 0.00043
        "commandcode/deepseek/deepseek-v4-pro",  # 0.0006 + 0.0018 = 0.0024
    ]
    cheapest = find_cheapest_model(models)
    assert cheapest is not None
    assert "flash" in cheapest.lower()


def test_find_cheapest_model_empty():
    assert find_cheapest_model([]) is None


def test_find_cheapest_model_single():
    result = find_cheapest_model(["commandcode/deepseek/deepseek-v4-pro"])
    assert result == "commandcode/deepseek/deepseek-v4-pro"


def test_make_run_record_includes_cost_optimization_fields():
    """RunRecord from fusion result extracts new cost optimization fields."""
    result = {
        "classification": {
            "complexity": "mittel",
            "task_type": "coding",
            "confidence": 0.8,
        },
        "routing": {
            "use_ensemble": True,
            "primary_model": "commandcode/deepseek/deepseek-v4-pro",
            "panel": ["commandcode/deepseek/deepseek-v4-pro", "commandcode/xiaomi/mimo-v2.5-pro"],
            "category": "coding",
            "judge_model": "commandcode/deepseek/deepseek-v4-pro",
            "judge_type": "standard",
            "rule_based": False,
            "cost_optimization": "cheaper_judge",
            "original_judge_model": "commandcode/Qwen/Qwen3.7-Max",
            "panel_estimated_cost": 0.0031,
            "judge_estimated_cost": 0.0054,
        },
        "answers": [
            {"content": "Answer", "cost_usd": 0.001, "latency_s": 0.5, "error": False},
        ],
        "final_answer": "Answer",
        "judge": {},
        "total_cost_usd": 0.002,
        "prompt": "Write a function",
    }
    record = make_run_record(result)
    assert record.cost_optimization == "cheaper_judge"
    assert record.original_judge_model == "commandcode/Qwen/Qwen3.7-Max"
    assert record.panel_estimated_cost == 0.0031
    assert record.judge_estimated_cost == 0.0054


# --- compute_stats with complex data ---


def test_compute_stats_with_all_categories(tmp_path):
    """Test compute_stats with runs across multiple categories and complexities."""
    records = []
    for i in range(5):
        records.append(
            {
                "run_id": str(i),
                "timestamp": f"2026-01-01T00:00:0{i}Z",
                "prompt": f"p{i}",
                "prompt_hash": f"h{i}",
                "complexity": "einfach" if i < 3 else "komplex",
                "task_type": "general" if i < 3 else "architecture",
                "category": "reasoning" if i < 3 else "architecture",
                "rule_based": i < 2,
                "use_ensemble": i >= 3,
                "panel": [],
                "judge_model": "",
                "judge_type": "standard",
                "answers": [],
                "final_answer": f"a{i}",
                "total_cost_usd": 0.0001 if i < 3 else 0.005,
                "total_latency_s": 1.0,
                "classifier_confidence": 0.9,
                "escalation_recommended": False,
                "success": i != 2,
            }
        )
    log_file = tmp_path / "runs.jsonl"
    with log_file.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(f"{json.dumps(r)}\n")

    runs = load_runs(log_file)
    stats = compute_stats(runs)

    assert stats["count"] == 5
    assert stats["total_cost_usd"] > 0.0
    assert stats["avg_cost_usd"] > 0.0
    assert stats["rule_based_rate"] == 0.4  # 2/5
    assert stats["ensemble_rate"] == 0.4  # 2/5
    assert stats["success_rate"] == 0.8  # 4/5
    assert "reasoning" in stats["by_category"]
    assert "architecture" in stats["by_category"]
    assert "einfach" in stats["by_complexity"]
    assert "komplex" in stats["by_complexity"]


def test_compute_stats_by_category_empty_bucket():
    """When a bucket has no entries, it returns {count: 0}."""
    stats = compute_stats([])
    assert stats == {"count": 0}


def test_compute_stats_single_run():
    """Single run stats should have rule_based_rate and ensemble_rate as 0 or 1."""
    runs = [
        RunRecord(
            run_id="1",
            timestamp="2026-01-01T00:00:00Z",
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
    stats = compute_stats(runs)
    assert stats["count"] == 1
    assert stats["rule_based_rate"] == 1.0
    assert stats["ensemble_rate"] == 0.0
    assert stats["success_rate"] == 1.0
    assert len(stats["by_category"]) == 1
    assert len(stats["by_complexity"]) == 1


def test_estimate_panel_cost_with_unknown_model():
    """Panel cost estimation with unknown models returns 0 for those models."""
    panel = ["unknown/model", "commandcode/deepseek/deepseek-v4-flash"]
    cost = estimate_panel_cost(panel, "hello world")
    assert cost > 0.0  # cost from the flash model
    # Total should be less than if both were known
    cost_known = estimate_panel_cost(["commandcode/deepseek/deepseek-v4-flash"] * 2, "hello world")
    assert cost <= cost_known


# --- Slice 13: Cost estimation method detection ---


def test_detect_estimation_method_api_usage():
    """Detects api_usage when answers have real usage data."""
    answers = [
        {
            "content": "test",
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "cost_usd": 0.001,
            "via": "commandcode-api",
        }
    ]
    assert _detect_estimation_method(answers, None) == "api_usage"


def test_detect_estimation_method_cli_heuristic():
    """Detects cli_heuristic when answers come via commandcode-cli."""
    answers = [
        {
            "content": "test",
            "usage": {},
            "cost_usd": 0.001,
            "via": "commandcode-cli",
        }
    ]
    assert _detect_estimation_method(answers, None) == "cli_heuristic"


def test_detect_estimation_method_model_weight():
    """Detects model_weight when no usage and no CLI via."""
    answers = [
        {
            "content": "test",
            "usage": {},
            "cost_usd": 0.001,
            "via": "litellm",
        }
    ]
    assert _detect_estimation_method(answers, None) == "model_weight"


def test_detect_estimation_method_zero_cost():
    """Detects zero when total cost is 0."""
    answers = [
        {
            "content": "test",
            "usage": {},
            "cost_usd": 0.0,
            "via": "commandcode-cli",
        }
    ]
    assert _detect_estimation_method(answers, None) == "zero"


def test_detect_estimation_method_empty_answers():
    """Detects zero when there are no answers."""
    assert _detect_estimation_method([], None) == "zero"


def test_detect_estimation_method_with_judge():
    """Includes judge cost in zero-detection."""
    answers = [{"content": "test", "usage": {}, "cost_usd": 0.0}]
    judge = {"judge_cost_usd": 0.0}
    assert _detect_estimation_method(answers, judge) == "zero"


# --- Slice 13: Calibration ---


def test_calibrate_cost_model_empty():
    """Calibration returns defaults when no runs exist."""
    result = calibrate_cost_model("/tmp/nonexistent_fusion_runs.jsonl")
    assert result["runs_analyzed"] == 0
    assert result["chars_per_token"] == 4.0


def test_calibrate_cost_model_from_data(tmp_path):
    """Calibration learns from real usage data."""
    log_file = tmp_path / "cal_runs.jsonl"
    run = {
        "run_id": "1",
        "timestamp": "2026-01-01T00:00:00Z",
        "prompt": "Test prompt with some text for token estimation",
        "prompt_hash": "h1",
        "complexity": "einfach",
        "task_type": "general",
        "category": "general",
        "rule_based": True,
        "use_ensemble": False,
        "panel": [],
        "judge_model": "",
        "judge_type": "standard",
        "answers": [
            {
                "content": "Response text here",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "cost_usd": 0.001,
                "model": "commandcode/deepseek/deepseek-v4-pro",
                "via": "commandcode-api",
            }
        ],
        "final_answer": "Response text here",
        "total_cost_usd": 0.001,
        "total_latency_s": 0.5,
        "classifier_confidence": 0.9,
        "escalation_recommended": False,
        "success": True,
    }
    with log_file.open("w", encoding="utf-8") as f:
        f.write(json.dumps(run) + "\n")

    result = calibrate_cost_model(log_file)
    assert result["runs_analyzed"] == 1
    assert result["api_runs"] == 1
    assert result["chars_per_token_samples"] >= 1
    assert 2.0 <= result["chars_per_token"] <= 5.0


def test_make_run_record_includes_new_fields():
    """Slice 13: RunRecord includes cost_estimation_method and token counts."""
    result = {
        "classification": {
            "complexity": "einfach",
            "task_type": "general",
            "confidence": 0.95,
        },
        "routing": {
            "use_ensemble": False,
            "primary_model": "commandcode/deepseek/deepseek-v4-flash",
            "panel": ["commandcode/deepseek/deepseek-v4-flash"],
            "category": "general",
            "judge_model": "commandcode/deepseek/deepseek-v4-flash",
            "judge_type": "standard",
            "rule_based": True,
        },
        "answers": [
            {
                "content": "Hi",
                "cost_usd": 0.0001,
                "latency_s": 0.5,
                "error": False,
                "via": "commandcode-cli",
                "estimation_method": "cli_heuristic",
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            }
        ],
        "final_answer": "Hi",
        "judge": {},
        "total_cost_usd": 0.0001,
        "prompt": "Hello",
    }
    record = make_run_record(result)
    assert record.cost_estimation_method == "api_usage"
    assert record.estimated_char_count > 0
    assert record.estimated_token_count > 0


def test_calibrate_cost_model_with_cli_runs(tmp_path):
    """Calibration handles CLI heuristic runs for bias computation."""
    log_file = tmp_path / "cli_runs.jsonl"
    run = {
        "run_id": "1",
        "timestamp": "2026-01-01T00:00:00Z",
        "prompt": "Write a function",
        "prompt_hash": "h1",
        "complexity": "mittel",
        "task_type": "coding",
        "category": "coding",
        "rule_based": False,
        "use_ensemble": False,
        "panel": [],
        "judge_model": "",
        "judge_type": "standard",
        "answers": [
            {
                "content": "def foo(): pass",
                "usage": {},
                "cost_usd": 0.002,
                "model": "commandcode/deepseek/deepseek-v4-pro",
                "via": "commandcode-cli",
            }
        ],
        "final_answer": "def foo(): pass",
        "total_cost_usd": 0.002,
        "total_latency_s": 1.0,
        "classifier_confidence": 0.8,
        "escalation_recommended": False,
        "success": True,
    }
    with log_file.open("w", encoding="utf-8") as f:
        f.write(json.dumps(run) + "\n")

    result = calibrate_cost_model(log_file)
    assert result["runs_analyzed"] == 1
    assert result["cli_runs"] == 1
    assert result["cli_bias_samples"] >= 0  # bias only if both heuristic and actual > 0


# ---------------------------------------------------------------------------
# Slice 16: Feedback Loop Tests
# ---------------------------------------------------------------------------


class TestRunFeedback:
    """Tests for RunFeedback dataclass and JSONL I/O."""

    def test_run_feedback_roundtrip(self) -> None:
        """RunFeedback dict roundtrip preserves all fields."""
        data = {
            "feedback_id": "fb001",
            "run_id": "abc12345",
            "score": 4,
            "comments": "Good answer, but could be more concise",
            "timestamp": "2026-06-22T12:00:00Z",
        }
        fb = RunFeedback.from_dict(data)
        assert fb.to_dict() == data

    def test_run_feedback_defaults(self) -> None:
        """RunFeedback handles missing optional fields."""
        fb = RunFeedback.from_dict({"feedback_id": "fb001", "run_id": "abc", "score": 3})
        assert fb.comments == ""
        assert fb.timestamp == ""

    def test_append_feedback_writes_jsonl(self, tmp_path) -> None:
        """append_feedback writes a JSONL line and returns RunFeedback."""
        log_file = tmp_path / "feedback.jsonl"
        record = {
            "feedback_id": "fb001",
            "run_id": "abc12345",
            "score": 5,
            "comments": "Excellent!",
            "timestamp": "2026-06-22T12:00:00Z",
        }
        fb = append_feedback(record, path=log_file)
        assert fb.feedback_id == "fb001"
        assert fb.score == 5
        assert log_file.exists()

        lines = log_file.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data["score"] == 5
        assert data["run_id"] == "abc12345"

    def test_load_feedback_empty_file(self, tmp_path) -> None:
        """load_feedback returns empty list for missing file."""
        assert load_feedback(tmp_path / "nope.jsonl") == []

    def test_load_feedback_multiple_records(self, tmp_path) -> None:
        """load_feedback reads multiple records correctly."""
        log_file = tmp_path / "fb.jsonl"
        records = [
            {"feedback_id": "fb1", "run_id": "r1", "score": 4, "comments": "", "timestamp": "t1"},
            {"feedback_id": "fb2", "run_id": "r2", "score": 2, "comments": "", "timestamp": "t2"},
            {"feedback_id": "fb3", "run_id": "r3", "score": 5, "comments": "", "timestamp": "t3"},
        ]
        with log_file.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

        loaded = load_feedback(log_file)
        assert len(loaded) == 3
        assert loaded[0].score == 4
        assert loaded[1].score == 2
        assert loaded[2].score == 5

    def test_load_feedback_skips_corrupted(self, tmp_path) -> None:
        """load_feedback skips invalid lines."""
        log_file = tmp_path / "fb.jsonl"
        log_file.write_text(
            encoding="utf-8",
            data=(
                '{"feedback_id":"fb1","run_id":"r1","score":3,"comments":"","timestamp":"t1"}\n'
                "not json\n"
                '{"feedback_id":"fb3","run_id":"r3","score":5,"comments":"","timestamp":"t3"}\n'
            ),
        )
        loaded = load_feedback(log_file)
        assert len(loaded) == 2
        assert loaded[0].feedback_id == "fb1"
        assert loaded[1].feedback_id == "fb3"


class TestComputeFeedbackStats:
    """Tests for compute_feedback_stats aggregation."""

    def test_empty_feedback(self, tmp_path) -> None:
        """Returns empty stats when no feedback exists."""
        stats = compute_feedback_stats(tmp_path / "nope.jsonl")
        assert stats == {"total_feedback": 0}

    def test_basic_stats(self, tmp_path) -> None:
        """Computes avg, min, max, distribution from feedback."""
        fb_path = tmp_path / "fb.jsonl"
        runs_path = tmp_path / "runs.jsonl"
        # Write runs to link with feedback
        runs_data = [
            {
                "run_id": "r1",
                "timestamp": "t",
                "prompt": "p1",
                "prompt_hash": "h1",
                "complexity": "einfach",
                "task_type": "general",
                "category": "reasoning",
                "rule_based": True,
                "use_ensemble": False,
                "panel": [],
                "judge_model": "",
                "judge_type": "standard",
                "answers": [],
                "final_answer": "a1",
                "total_cost_usd": 0.0001,
                "total_latency_s": 0.5,
                "classifier_confidence": 0.9,
                "escalation_recommended": False,
                "success": True,
            },
            {
                "run_id": "r2",
                "timestamp": "t",
                "prompt": "p2",
                "prompt_hash": "h2",
                "complexity": "komplex",
                "task_type": "architecture",
                "category": "architecture",
                "rule_based": False,
                "use_ensemble": True,
                "panel": [],
                "judge_model": "",
                "judge_type": "standard",
                "answers": [],
                "final_answer": "a2",
                "total_cost_usd": 0.005,
                "total_latency_s": 2.0,
                "classifier_confidence": 0.8,
                "escalation_recommended": False,
                "success": True,
            },
        ]
        with runs_path.open("w", encoding="utf-8") as f:
            for r in runs_data:
                f.write(json.dumps(r) + "\n")

        feedback_data = [
            {"feedback_id": "f1", "run_id": "r1", "score": 4, "comments": "", "timestamp": "t"},
            {"feedback_id": "f2", "run_id": "r1", "score": 5, "comments": "", "timestamp": "t"},
            {"feedback_id": "f3", "run_id": "r2", "score": 2, "comments": "", "timestamp": "t"},
        ]
        with fb_path.open("w", encoding="utf-8") as f:
            for fb in feedback_data:
                f.write(json.dumps(fb) + "\n")

        stats = compute_feedback_stats(fb_path, runs_path)
        assert stats["total_feedback"] == 3
        assert stats["avg_score"] == pytest.approx(3.67, 0.01)
        assert stats["min_score"] == 2
        assert stats["max_score"] == 5
        assert stats["score_distribution"]["4"] == 1
        assert stats["score_distribution"]["5"] == 1
        assert stats["score_distribution"]["2"] == 1
        assert stats["unique_runs_with_feedback"] == 2
        assert "reasoning" in stats["by_category"]
        assert "architecture" in stats["by_category"]

    def test_feedback_unknown_run_gets_unknown_category(self, tmp_path) -> None:
        """Feedback for a run_id not in runs gets 'unknown' category."""
        fb_path = tmp_path / "fb.jsonl"
        runs_path = tmp_path / "runs.jsonl"
        runs_path.write_text("")  # empty runs

        with fb_path.open("w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "feedback_id": "f1",
                        "run_id": "unknown_run",
                        "score": 3,
                        "comments": "",
                        "timestamp": "t",
                    }
                )
                + "\n"
            )

        stats = compute_feedback_stats(fb_path, runs_path)
        assert stats["total_feedback"] == 1
        assert "unknown" in stats["by_category"]
        assert stats["by_category"]["unknown"]["count"] == 1
