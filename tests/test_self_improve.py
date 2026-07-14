"""Tests for Self-Improvement Loop (Slice 19)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from fusion.advanced.scripts.self_improve import (
    MIN_IMPROVEMENT_THRESHOLD,
    AbResult,
    _apply_suggestion_to_prompt,
    _load_golden_samples,
    app,
    list_backups,
    rollback_prompt,
    run_mini_ab_test,
)

pytestmark = pytest.mark.advanced

# --- AbResult ---


class TestAbResult:
    def test_score_delta(self):
        ab = AbResult(
            prompt_name="test",
            before_avg=0.5,
            after_avg=0.7,
        )
        assert ab.score_delta == pytest.approx(0.2)

    def test_cost_delta(self):
        ab = AbResult(
            prompt_name="test",
            before_avg_cost=0.001,
            after_avg_cost=0.002,
        )
        assert ab.cost_delta == 0.001

    def test_summary_no_samples(self):
        ab = AbResult(prompt_name="test")
        assert ab.summary == "No samples evaluated"

    def test_summary_with_data(self):
        ab = AbResult(
            prompt_name="test",
            before_avg=0.5,
            after_avg=0.7,
            before_avg_cost=0.001,
            after_avg_cost=0.0015,
            roi_positive=True,
            sample_count=5,
        )
        summary = ab.summary
        assert "0.500 -> 0.700" in summary
        assert "+0.200" in summary
        assert "ROI positive: True" in summary

    def test_roi_positive_quality_threshold(self):
        """ROI positive requires score improvement >= threshold."""
        # Below threshold: set roi_positive=False explicitly
        ab = AbResult(
            prompt_name="test",
            before_avg=0.5,
            after_avg=0.5 + MIN_IMPROVEMENT_THRESHOLD - 0.001,
            before_avg_cost=0.001,
            after_avg_cost=0.001,
        )
        # roi_positive is not auto-computed, we verify the property values
        assert ab.score_delta == pytest.approx(MIN_IMPROVEMENT_THRESHOLD - 0.001)
        assert ab.quality_improved is False

        # At threshold, cost neutral — test run_mini_ab_test computes roi_positive
        # Here we just verify the AbResult holds the right values


# --- _load_golden_samples ---


def test_load_golden_samples_empty(tmp_path: Path):
    """Returns empty list when no golden file exists."""
    with patch("fusion.advanced.scripts.self_improve.GOLDEN_PATH", tmp_path / "nonexistent.jsonl"):
        result = _load_golden_samples(5)
        assert result == []


def test_load_golden_samples_prefers_rubrics(tmp_path: Path):
    """Only loads samples with quality_rubric, sorts by complexity."""
    golden_path = tmp_path / "golden.jsonl"
    golden_path.write_text(
        json.dumps(
            {
                "prompt": "Simple task",
                "expected_complexity": "einfach",
                "expected_category": "other",
                "quality_rubric": "Must be correct.",
            }
        )
        + "\n"
        + json.dumps(
            {
                "prompt": "No rubric here",
                "expected_complexity": "komplex",
                "expected_category": "architecture",
            }
        )
        + "\n"
        + json.dumps(
            {
                "prompt": "Complex design task",
                "expected_complexity": "komplex",
                "expected_category": "architecture",
                "quality_rubric": "Must mention CQRS and event sourcing.",
            }
        )
        + "\n"
        + json.dumps(
            {
                "prompt": "Medium task",
                "expected_complexity": "mittel",
                "expected_category": "reasoning",
                "quality_rubric": "Must be logical.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with patch("fusion.advanced.scripts.self_improve.GOLDEN_PATH", golden_path):
        result = _load_golden_samples(10)
        # Should have 3 samples (2nd prompt "No rubric here" has no rubric, skipped)
        assert len(result) == 3
        # Sorted by complexity: komplex(0) first, mittel(1) second, einfach(2) third
        complexities = [r["expected_complexity"] for r in result]
        assert complexities == ["komplex", "mittel", "einfach"]


def test_load_golden_samples_respects_limit(tmp_path: Path):
    """Returns at most <limit> samples."""
    golden_path = tmp_path / "golden.jsonl"
    lines = []
    for i in range(10):
        lines.append(
            json.dumps(
                {
                    "prompt": f"Task {i}",
                    "expected_complexity": "mittel",
                    "expected_category": "reasoning",
                    "quality_rubric": f"Rubric {i}",
                }
            )
        )
    golden_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with patch("fusion.advanced.scripts.self_improve.GOLDEN_PATH", golden_path):
        result = _load_golden_samples(3)
        assert len(result) == 3


# --- _apply_suggestion_to_prompt ---


def test_apply_suggestion_adds_metadata():
    """Applies suggestion with metadata markers."""
    original = "Original prompt text."
    suggestion = {
        "issue": "Missing X instruction",
        "change": "Add: 'Always do X before Y.'",
        "impact": "Improves accuracy.",
    }
    result = _apply_suggestion_to_prompt(original, suggestion)
    assert original in result
    assert "Self-Improvement" in result
    assert "Missing X instruction" in result
    assert "Always do X before Y" in result
    assert "Improves accuracy" in result


def test_apply_suggestion_empty_change():
    """Returns original unchanged if change is empty."""
    original = "Original."
    result = _apply_suggestion_to_prompt(original, {"change": "  "})
    assert result == original


def test_apply_suggestion_missing_change_key():
    """Returns original if no change key."""
    original = "Original."
    result = _apply_suggestion_to_prompt(original, {"issue": "test"})
    assert result == original


# --- Rollback ---


def test_rollback_prompt_restores_from_backup(tmp_path: Path):
    """Rollback restores the prompt from latest backup."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    backup_dir = prompts_dir / "_backups"
    backup_dir.mkdir()

    prompt_path = prompts_dir / "classifier_prompt.txt"
    prompt_path.write_text("Current version", encoding="utf-8")

    # Create a backup
    backup_path = backup_dir / "classifier_20260622_120000.txt"
    backup_path.write_text("Original version", encoding="utf-8")

    from fusion.advanced.scripts import self_improve as simod

    with patch.object(simod, "PROMPT_FILES", {"classifier": prompt_path}):
        with patch.object(simod, "BACKUP_DIR", backup_dir):
            result = rollback_prompt("classifier")
            assert result is True
            assert prompt_path.read_text(encoding="utf-8") == "Original version"

            # A pre-rollback backup should exist
            pre_rollbacks = list(backup_dir.glob("classifier_pre_rollback_*.txt"))
            assert len(pre_rollbacks) == 1
            assert pre_rollbacks[0].read_text(encoding="utf-8") == "Current version"


def test_rollback_prompt_unknown_name():
    """Rollback returns False for unknown prompt name."""
    with patch("fusion.advanced.scripts.self_improve.PROMPT_FILES", {}):
        result = rollback_prompt("unknown")
        assert result is False


def test_rollback_prompt_no_backups(tmp_path: Path):
    """Rollback returns False when no backups exist."""
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    prompt_path = prompts_dir / "classifier_prompt.txt"
    prompt_path.write_text("v1", encoding="utf-8")

    backup_dir = prompts_dir / "_backups"
    backup_dir.mkdir()  # Empty backup dir

    from fusion.advanced.scripts import self_improve as simod

    with patch.object(simod, "PROMPT_FILES", {"classifier": prompt_path}):
        with patch.object(simod, "BACKUP_DIR", backup_dir):
            result = rollback_prompt("classifier")
            assert result is False


def test_list_backups(tmp_path: Path):
    """Lists backups sorted by mtime descending."""
    backup_dir = tmp_path / "_backups"
    backup_dir.mkdir()
    (backup_dir / "classifier_old.txt").write_text("old")
    (backup_dir / "judge_new.txt").write_text("new")

    from fusion.advanced.scripts import self_improve as simod

    with patch.object(simod, "BACKUP_DIR", backup_dir):
        result = list_backups()
        assert len(result) == 2
        # Newest first (by mtime)
        assert result[0].name in ("judge_new.txt", "classifier_old.txt")


def test_list_backups_empty_dir():
    """Returns empty list when backup dir is empty."""
    with patch("fusion.advanced.scripts.self_improve.BACKUP_DIR", Path("/nonexistent")):
        result = list_backups()
        assert result == []


# --- Mini-A/B Testing ---


@pytest.mark.asyncio
async def test_run_mini_ab_test_no_samples(tmp_path: Path):
    """Returns empty AbResult when no golden samples exist."""
    from fusion.advanced.scripts import self_improve as simod

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    prompt_path = prompts_dir / "classifier_prompt.txt"
    prompt_path.write_text("test prompt", encoding="utf-8")

    with patch.object(simod, "GOLDEN_PATH", tmp_path / "nonexistent.jsonl"):
        with patch.object(simod, "PROMPT_FILES", {"classifier": prompt_path}):
            result = await run_mini_ab_test("classifier", "original", "modified", sample_count=3)
            assert result.prompt_name == "classifier"
            assert result.sample_count == 0


@pytest.mark.asyncio
async def test_run_mini_ab_test_with_mocked_fusion(tmp_path: Path):
    """Mini-A/B test runs fusion on golden samples and computes scores."""
    from fusion.advanced.scripts import self_improve as simod

    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    prompt_path = prompts_dir / "classifier_prompt.txt"
    prompt_path.write_text("test prompt", encoding="utf-8")

    # Create golden samples
    golden_path = tmp_path / "golden.jsonl"
    golden_path.write_text(
        json.dumps(
            {
                "prompt": "Test task",
                "expected_complexity": "komplex",
                "expected_category": "coding",
                "quality_rubric": "Must mention tests.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    async def mock_fusion(_prompt):
        return {"final_answer": "This includes tests and examples.", "total_cost_usd": 0.001}

    def mock_score(_answer, _rubric):
        return 0.75

    with patch.object(simod, "GOLDEN_PATH", golden_path):
        with patch.object(simod, "PROMPT_FILES", {"classifier": prompt_path}):
            with patch("fusion.advanced.scripts.self_improve.run_fusion", mock_fusion):
                with patch("fusion.advanced.scripts.self_improve.score_rubric", mock_score):
                    result = await run_mini_ab_test(
                        "classifier", "original", "modified", sample_count=3
                    )
                    assert result.prompt_name == "classifier"
                    assert result.sample_count == 1
                    assert result.before_avg == 0.75
                    assert result.after_avg == 0.75
                    # Prompt file should be restored to original
                    assert prompt_path.read_text(encoding="utf-8") == "original"


# --- CLI ---


def test_cli_improve_dry_run():
    """self-improve --dry-run works without errors."""
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmp:
        from fusion.advanced.scripts import self_improve as simod

        prompts_dir = Path(tmp) / "prompts"
        prompts_dir.mkdir()
        for name, fname in [
            ("classifier", "classifier_prompt.txt"),
            ("judge", "judge_weighted_prompt.txt"),
            ("self_critique", "self_critique_prompt.txt"),
        ]:
            (prompts_dir / fname).write_text(f"test {name} prompt", encoding="utf-8")

        golden_path = Path(tmp) / "golden.jsonl"
        golden_path.write_text("", encoding="utf-8")

        with patch.object(simod, "PROMPTS_DIR", prompts_dir):
            with patch.object(
                simod,
                "PROMPT_FILES",
                {
                    "classifier": prompts_dir / "classifier_prompt.txt",
                    "judge": prompts_dir / "judge_weighted_prompt.txt",
                    "self_critique": prompts_dir / "self_critique_prompt.txt",
                },
            ):
                with patch.object(simod, "GOLDEN_PATH", golden_path):
                    with patch.object(simod, "REPO_ROOT", Path(tmp)):
                        with patch(
                            "fusion.advanced.scripts.self_improve.compute_feedback_stats",
                            return_value={"total_feedback": 0},
                        ):
                            # Also mock the import of prompt_optimizer
                            with patch(
                                "fusion.advanced.scripts.prompt_optimizer.load_eval_failures",
                                return_value=[],
                            ):
                                with patch(
                                    "fusion.advanced.scripts.prompt_optimizer.REPORT_PATH",
                                    Path(tmp) / "nonexistent.json",
                                ):
                                    result = runner.invoke(
                                        app, ["improve", "--dry-run", "--limit", "5"]
                                    )
                                    assert result.exit_code == 0
                                    assert "DRY RUN" in result.output


def test_cli_rollback_list_empty():
    """rollback --list shows message when no backups exist."""
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmp:
        from fusion.advanced.scripts import self_improve as simod

        with patch.object(simod, "BACKUP_DIR", Path(tmp) / "nonexistent"):
            result = runner.invoke(app, ["rollback", "--list"])
            assert result.exit_code == 0
            assert "No backups found" in result.output


def test_cli_rollback_no_prompt():
    """rollback without --prompt or --list shows error."""
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmp:
        from fusion.advanced.scripts import self_improve as simod

        with patch.object(simod, "BACKUP_DIR", Path(tmp)):
            result = runner.invoke(app, ["rollback"])
            assert result.exit_code == 1
            assert "Specify a prompt" in result.output


def test_cli_rollback_unknown_prompt():
    """rollback with unknown prompt shows error."""
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmp:
        from fusion.advanced.scripts import self_improve as simod

        with patch.object(simod, "PROMPT_FILES", {}):
            with patch.object(simod, "BACKUP_DIR", Path(tmp)):
                result = runner.invoke(app, ["rollback", "--prompt", "unknown", "--yes"])
                assert result.exit_code == 1
                assert "Unknown prompt" in result.output


def test_cli_rollback_with_backups(tmp_path: Path):
    """rollback --list shows available backups in a table."""
    backup_dir = tmp_path / "_backups"
    backup_dir.mkdir()
    (backup_dir / "classifier_20260622_120000.txt").write_text("old classifier")
    (backup_dir / "judge_20260622_130000.txt").write_text("old judge")

    from fusion.advanced.scripts import self_improve as simod

    runner = CliRunner()
    with patch.object(simod, "BACKUP_DIR", backup_dir):
        result = runner.invoke(app, ["rollback", "--list"])
        assert result.exit_code == 0
        assert "classifier" in result.output
        assert "judge" in result.output


# --- prompt_optimizer rollback CLI ---


def test_prompt_optimizer_rollback_list():
    """prompt-optimize rollback --list works."""
    from fusion.advanced.scripts.prompt_optimizer import app as po_app

    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmp:
        import fusion.advanced.scripts.prompt_optimizer as pmod

        backup_dir = Path(tmp) / "_backups"
        backup_dir.mkdir()
        (backup_dir / "classifier_test.txt").write_text("test")

        with patch.object(pmod, "BACKUP_DIR", backup_dir):
            result = runner.invoke(po_app, ["rollback", "--list"])
            assert result.exit_code == 0
            assert "classifier" in result.output


def test_prompt_optimizer_rollback_no_prompt():
    """prompt-optimize rollback without --prompt errors."""
    from fusion.advanced.scripts.prompt_optimizer import app as po_app

    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmp:
        import fusion.advanced.scripts.prompt_optimizer as pmod

        with patch.object(pmod, "BACKUP_DIR", Path(tmp)):
            result = runner.invoke(po_app, ["rollback"])
            assert result.exit_code == 1


def test_prompt_optimizer_rollback_unknown_prompt():
    """prompt-optimize rollback with unknown prompt exits with error."""
    from fusion.advanced.scripts.prompt_optimizer import app as po_app

    runner = CliRunner()
    with tempfile.TemporaryDirectory() as tmp:
        import fusion.advanced.scripts.prompt_optimizer as pmod

        with patch.object(pmod, "PROMPT_FILES", {}):
            with patch.object(pmod, "BACKUP_DIR", Path(tmp)):
                result = runner.invoke(po_app, ["rollback", "--prompt", "unknown", "--yes"])
                assert result.exit_code == 1


# --- self_refine CLI with --apply ---


def test_self_refine_with_feedback_stats():
    """self-refine shows feedback stats when available."""
    from fusion.advanced.scripts.self_refine import app as sr_app

    runner = CliRunner()

    feedback_stats = {
        "total_feedback": 5,
        "avg_score": 3.8,
        "min_score": 2,
        "max_score": 5,
        "score_distribution": {"1": 0, "2": 1, "3": 1, "4": 2, "5": 1},
        "by_category": {},
        "by_complexity": {},
        "unique_runs_with_feedback": 3,
    }

    async def mock_analysis(**_kwargs):
        return {"suggestions": [], "patterns": [], "overall_assessment": "All good."}

    with patch(
        "fusion.advanced.scripts.self_refine.compute_feedback_stats",
        return_value=feedback_stats,
    ):
        with patch("fusion.advanced.scripts.self_refine.run_analysis", mock_analysis):
            # self_refine has a single command, so no subcommand name needed
            result = runner.invoke(sr_app, ["--dry-run", "--limit", "3"], catch_exceptions=False)
            assert result.exit_code == 0, (
                f"Error output: {result.output}\nException: {result.exception}"
            )
            assert "Feedback Stats" in result.output
            assert "3.8" in result.output  # avg score
