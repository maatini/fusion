"""Tests for prompt optimizer (Slice 14)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from fusion.advanced.scripts.prompt_optimizer import (
    EvalFailure,
    _build_diagnosis_prompt,
    app,
    apply_prompt_change,
    backup_prompt,
    load_eval_failures,
)

pytestmark = pytest.mark.advanced


@pytest.fixture
def sample_eval_failures() -> list[EvalFailure]:
    """Three sample eval failures for testing."""
    return [
        EvalFailure(
            description="Write a Python function",
            expected_complexity="einfach",
            expected_category="coding",
            quality_rubric="Must be correct Python.",
            fusion_score=0.3,
            baseline_score=0.8,
            fusion_cost=0.001,
            fusion_answer="def foo(): pass",
            fusion_complexity="mittel",
            baseline_complexity="einfach",
            roi=-0.5,
        ),
        EvalFailure(
            description="Explain TCP vs UDP",
            expected_complexity="einfach",
            expected_category="reasoning",
            quality_rubric="Must mention connection-oriented vs connectionless.",
            fusion_score=0.5,
            baseline_score=0.9,
            fusion_cost=0.0005,
            fusion_answer="TCP is connection-oriented...",
            fusion_complexity="einfach",
            baseline_complexity="einfach",
            roi=0.8,
        ),
        EvalFailure(
            description="Design event-sourcing with CQRS",
            expected_complexity="komplex",
            expected_category="architecture",
            quality_rubric="Must mention event store, CQRS, audit trail.",
            fusion_score=0.15,
            baseline_score=0.6,
            fusion_cost=0.005,
            fusion_answer="Event sourcing is...",
            fusion_complexity="komplex",
            baseline_complexity="komplex",
            roi=0.1,
        ),
    ]


# --- load_eval_failures ---


def test_load_eval_failures_empty_report(tmp_path: Path):
    """Returns empty list when report doesn't exist."""
    result = load_eval_failures(tmp_path / "nonexistent.json", worst_n=5)
    assert result == []


def test_load_eval_failures_basic(tmp_path: Path):
    """Loads and sorts failures by score."""
    report = {
        "rows": [
            {
                "description": "Task A",
                "expected_complexity": "komplex",
                "expected_category": "coding",
                "quality_rubric": "Must include tests.",
                "modes": {
                    "fusion": {
                        "rubric_score": 0.3,
                        "cost_usd": 0.002,
                        "complexity": "komplex",
                        "content": "answer A",
                    },
                    "single_oracle": {
                        "rubric_score": 0.8,
                        "cost_usd": 0.001,
                        "complexity": "komplex",
                    },
                },
            },
            {
                "description": "Task B",
                "expected_complexity": "mittel",
                "expected_category": "reasoning",
                "quality_rubric": "Must be logical.",
                "modes": {
                    "fusion": {
                        "rubric_score": 0.9,
                        "cost_usd": 0.001,
                        "complexity": "mittel",
                        "content": "answer B",
                    },
                    "single_oracle": {
                        "rubric_score": 0.7,
                        "cost_usd": 0.001,
                        "complexity": "mittel",
                    },
                },
            },
        ]
    }
    report_path = tmp_path / "compare_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    result = load_eval_failures(report_path, worst_n=5)
    assert len(result) == 2
    # Sorted by fusion_score ascending → Task A (0.3) before Task B (0.9)
    assert result[0].description == "Task A"
    assert result[0].fusion_score == 0.3
    assert result[1].description == "Task B"
    assert result[1].fusion_score == 0.9


def test_load_eval_failures_respects_worst_n(tmp_path: Path):
    """Only returns worst N failures."""
    report = {
        "rows": [
            {
                "description": f"Task {i}",
                "expected_complexity": "komplex",
                "expected_category": "coding",
                "quality_rubric": "rubric",
                "modes": {
                    "fusion": {
                        "rubric_score": float(i) / 10,
                        "cost_usd": 0.001,
                        "complexity": "komplex",
                        "content": "x",
                    },
                    "single_oracle": {
                        "rubric_score": 0.5,
                        "cost_usd": 0.001,
                        "complexity": "komplex",
                    },
                },
            }
            for i in range(5)
        ]
    }
    report_path = tmp_path / "compare_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    result = load_eval_failures(report_path, worst_n=2)
    assert len(result) == 2
    assert result[0].fusion_score == 0.0
    assert result[1].fusion_score == 0.1


def test_load_eval_failures_skips_no_rubric(tmp_path: Path):
    """Skips rows without quality_rubric."""
    report = {
        "rows": [
            {
                "description": "No rubric",
                "expected_complexity": "einfach",
                "expected_category": "other",
                "quality_rubric": "",
                "modes": {
                    "fusion": {
                        "rubric_score": 0.5,
                        "cost_usd": 0.001,
                        "complexity": "einfach",
                        "content": "x",
                    },
                    "single_oracle": {
                        "rubric_score": 0.5,
                        "cost_usd": 0.001,
                        "complexity": "einfach",
                    },
                },
            },
            {
                "description": "Has rubric",
                "expected_complexity": "einfach",
                "expected_category": "other",
                "quality_rubric": "Must be correct.",
                "modes": {
                    "fusion": {
                        "rubric_score": 0.5,
                        "cost_usd": 0.001,
                        "complexity": "einfach",
                        "content": "x",
                    },
                    "single_oracle": {
                        "rubric_score": 0.5,
                        "cost_usd": 0.001,
                        "complexity": "einfach",
                    },
                },
            },
        ]
    }
    report_path = tmp_path / "compare_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    result = load_eval_failures(report_path, worst_n=5)
    assert len(result) == 1
    assert result[0].description == "Has rubric"


def test_load_eval_failures_roi_calculation(tmp_path: Path):
    """ROI = (fusion_score - baseline_score) / max(fusion_cost - baseline_cost, 1e-9)."""
    report = {
        "rows": [
            {
                "description": "Test",
                "expected_complexity": "komplex",
                "expected_category": "coding",
                "quality_rubric": "rubric",
                "modes": {
                    "fusion": {
                        "rubric_score": 0.8,
                        "cost_usd": 0.004,
                        "complexity": "komplex",
                        "content": "x",
                    },
                    "single_oracle": {
                        "rubric_score": 0.5,
                        "cost_usd": 0.001,
                        "complexity": "komplex",
                    },
                },
            }
        ]
    }
    report_path = tmp_path / "compare_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    result = load_eval_failures(report_path)
    assert len(result) == 1
    # ROI = (0.8 - 0.5) / (0.004 - 0.001) = 0.3 / 0.003 = 100.0
    assert result[0].roi == 100.0


# --- _build_diagnosis_prompt ---


def test_build_diagnosis_prompt_structure(sample_eval_failures: list[EvalFailure]):
    """Diagnosis prompt includes prompt name, prompt text, and failure details."""
    result = _build_diagnosis_prompt(sample_eval_failures, "classifier", "TEST PROMPT TEXT")

    assert "classifier" in result
    assert "TEST PROMPT TEXT" in result
    assert "Failure 1" in result
    assert "Write a Python function" in result
    assert "Failure 2" in result
    assert "Failure 3" in result
    assert "ROOT CAUSE" in result
    assert "CONCRETE TEXT CHANGE" in result
    assert "valid minified JSON" in result


def test_build_diagnosis_prompt_empty_failures():
    """Handles empty failures list gracefully."""
    result = _build_diagnosis_prompt([], "judge", "PROMPT")
    assert "judge" in result
    assert "PROMPT" in result
    assert "Failure Cases" in result


# --- apply_prompt_change ---


def test_apply_prompt_change_appends_suggestion():
    """Applies suggestion as comment block at end of prompt."""
    original = "Original prompt text."
    suggestion = {
        "root_cause": "Missing instruction for X",
        "suggested_change": "Add: 'Always do X before Y.'",
        "expected_impact": "Improves accuracy on task X.",
    }

    result = apply_prompt_change(original, suggestion)

    assert original in result
    assert "SUGGESTED IMPROVEMENT" in result
    assert "Missing instruction for X" in result
    assert "Always do X before Y" in result
    assert "Improves accuracy" in result


def test_apply_prompt_change_empty_suggestion():
    """Returns original unchanged if suggestion is empty."""
    original = "Original."
    result = apply_prompt_change(original, {})
    assert result == original


def test_apply_prompt_change_no_suggested_change_key():
    """Returns original unchanged if suggested_change key is missing."""
    original = "Original."
    result = apply_prompt_change(original, {"root_cause": "test"})
    assert result == original


# --- backup_prompt ---


def test_backup_prompt_creates_file(tmp_path: Path, monkeypatch):
    """Backup creates a timestamped copy of the prompt."""
    import fusion.advanced.scripts.prompt_optimizer as pmod

    # Use a temp directory for prompts
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    backup_dir = prompts_dir / "_backups"
    monkeypatch.setattr(pmod, "PROMPTS_DIR", prompts_dir)
    monkeypatch.setattr(pmod, "BACKUP_DIR", backup_dir)
    monkeypatch.setattr(
        pmod,
        "PROMPT_FILES",
        {"classifier": prompts_dir / "classifier_prompt.txt"},
    )

    # Write a test prompt
    prompt_path = prompts_dir / "classifier_prompt.txt"
    prompt_path.write_text("Test classifier prompt v1", encoding="utf-8")

    result = backup_prompt("classifier")

    assert result.exists()
    assert result.read_text(encoding="utf-8") == "Test classifier prompt v1"
    assert "classifier_" in result.name
    assert result.name.endswith(".txt")


# --- CLI commands ---


def test_cli_analyze_no_report():
    """Analyze shows message when no eval report exists."""
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmp:
        import fusion.advanced.scripts.prompt_optimizer as pmod

        with patch.object(pmod, "REPORT_PATH", Path(tmp) / "nonexistent.json"):
            with patch.object(pmod, "PROMPTS_DIR", Path(tmp)):
                # Create empty prompts so they can be "read"
                (Path(tmp) / "classifier_prompt.txt").write_text("test", encoding="utf-8")
                (Path(tmp) / "judge_weighted_prompt.txt").write_text("test", encoding="utf-8")
                monkeypatch = patch.object(
                    pmod,
                    "PROMPT_FILES",
                    {
                        "classifier": Path(tmp) / "classifier_prompt.txt",
                        "judge": Path(tmp) / "judge_weighted_prompt.txt",
                    },
                )
                monkeypatch.start()

                result = runner.invoke(app, ["analyze", "--dry-run"])
                assert result.exit_code == 0
                assert "No failures found" in result.output


def test_cli_analyze_dry_run(tmp_path: Path):
    """Analyze dry-run shows failure table without API calls."""
    import fusion.advanced.scripts.prompt_optimizer as pmod

    # Create a minimal eval report
    report = {
        "rows": [
            {
                "description": "Test task",
                "expected_complexity": "komplex",
                "expected_category": "coding",
                "quality_rubric": "Must be correct.",
                "modes": {
                    "fusion": {
                        "rubric_score": 0.3,
                        "cost_usd": 0.002,
                        "complexity": "komplex",
                        "content": "x",
                    },
                    "single_oracle": {
                        "rubric_score": 0.8,
                        "cost_usd": 0.001,
                        "complexity": "komplex",
                    },
                },
            }
        ]
    }
    report_path = tmp_path / "compare_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "classifier_prompt.txt").write_text("test prompt", encoding="utf-8")
    (prompts_dir / "judge_weighted_prompt.txt").write_text("test judge", encoding="utf-8")

    with patch.object(pmod, "REPORT_PATH", report_path):
        with patch.object(pmod, "PROMPTS_DIR", prompts_dir):
            with patch.object(
                pmod,
                "PROMPT_FILES",
                {
                    "classifier": prompts_dir / "classifier_prompt.txt",
                    "judge": prompts_dir / "judge_weighted_prompt.txt",
                },
            ):
                runner = CliRunner()
                result = runner.invoke(app, ["analyze", "--dry-run", "--worst", "3"])
                assert result.exit_code == 0
                assert "Top" in result.output
                assert "Test task" in result.output
                assert "DRY RUN" in result.output


def test_cli_verify_with_report(tmp_path: Path):
    """Verify shows summary from eval report."""
    import fusion.advanced.scripts.prompt_optimizer as pmod

    report = {
        "total": 3,
        "summary": {
            "eligible_count": 1,
            "worth_it_rate": 0.33,
            "avg_roi": 0.5,
            "recommendation": "Fusion worth it for 1/3 prompts.",
        },
        "rows": [
            {
                "description": "Task A",
                "expected_complexity": "komplex",
                "expected_category": "coding",
                "quality_rubric": "rubric",
                "modes": {
                    "fusion": {
                        "rubric_score": 0.2,
                        "cost_usd": 0.003,
                        "complexity": "komplex",
                        "content": "x",
                    },
                    "single_oracle": {
                        "rubric_score": 0.8,
                        "cost_usd": 0.001,
                        "complexity": "komplex",
                    },
                },
            },
            {
                "description": "Task B",
                "expected_complexity": "komplex",
                "expected_category": "architecture",
                "quality_rubric": "rubric",
                "modes": {
                    "fusion": {
                        "rubric_score": 0.9,
                        "cost_usd": 0.005,
                        "complexity": "komplex",
                        "content": "x",
                    },
                    "single_oracle": {
                        "rubric_score": 0.4,
                        "cost_usd": 0.001,
                        "complexity": "komplex",
                    },
                },
            },
        ],
    }
    report_path = tmp_path / "compare_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    # Also need golden.jsonl for verify
    golden_path = tmp_path / "golden.jsonl"
    golden_path.write_text(
        json.dumps(
            {
                "prompt": "Test",
                "expected_complexity": "komplex",
                "expected_category": "coding",
                "rubric": "x",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with patch.object(pmod, "REPORT_PATH", report_path):
        with patch.object(pmod, "GOLDEN_PATH", golden_path):
            with patch("fusion.core.scripts.eval.load_golden", return_value=[]):
                runner = CliRunner()
                result = runner.invoke(app, ["verify", "--limit", "3"])
                assert result.exit_code == 0
                assert "Avg Rubric Score" in result.output
                assert "Worth-it Rate" in result.output


def test_cli_verify_no_report():
    """Verify shows message when no report exists."""
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmp:
        import fusion.advanced.scripts.prompt_optimizer as pmod

        with patch.object(pmod, "REPORT_PATH", Path(tmp) / "nonexistent.json"):
            with patch.object(pmod, "GOLDEN_PATH", Path(tmp) / "nonexistent.jsonl"):
                result = runner.invoke(app, ["verify"])
                assert result.exit_code == 0
                assert "No golden.jsonl found" in result.output


def test_cli_optimize_dry_run(tmp_path: Path):
    """Optimize dry-run analyzes without modifying files."""
    import fusion.advanced.scripts.prompt_optimizer as pmod

    report = {
        "rows": [
            {
                "description": "Test",
                "expected_complexity": "komplex",
                "expected_category": "coding",
                "quality_rubric": "rubric",
                "modes": {
                    "fusion": {
                        "rubric_score": 0.3,
                        "cost_usd": 0.002,
                        "complexity": "komplex",
                        "content": "x",
                    },
                    "single_oracle": {
                        "rubric_score": 0.8,
                        "cost_usd": 0.001,
                        "complexity": "komplex",
                    },
                },
            }
        ]
    }
    report_path = tmp_path / "compare_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    classifier_path = prompts_dir / "classifier_prompt.txt"
    classifier_path.write_text("classifier prompt", encoding="utf-8")

    with patch.object(pmod, "REPORT_PATH", report_path):
        with patch.object(pmod, "PROMPTS_DIR", prompts_dir):
            with patch.object(pmod, "PROMPT_FILES", {"classifier": classifier_path}):
                runner = CliRunner()
                result = runner.invoke(
                    app, ["optimize", "--prompt", "classifier", "--dry-run", "--worst", "2"]
                )
                assert result.exit_code == 0
                assert "Optimizing: classifier" in result.output
                assert "Dry run complete" in result.output


def test_cli_optimize_unknown_prompt():
    """Optimize shows error for unknown prompt name."""
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmp:
        import fusion.advanced.scripts.prompt_optimizer as pmod

        with patch.object(pmod, "PROMPT_FILES", {}):
            with patch.object(pmod, "REPORT_PATH", Path(tmp) / "nonexistent.json"):
                result = runner.invoke(app, ["optimize", "--prompt", "unknown"])
                assert result.exit_code == 0
                assert "Unknown prompt" in result.output
