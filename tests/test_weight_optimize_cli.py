"""CLI coverage for weight_optimize (Slice 22 / P0)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from fusion.advanced.scripts.weight_optimize import app
from fusion.advanced.utils.weight_optimizer import DynamicWeights, WeightAdjustment

pytestmark = pytest.mark.advanced

runner = CliRunner()


def test_show_empty_weights() -> None:
    with patch(
        "fusion.advanced.scripts.weight_optimize.load_dynamic_weights",
        return_value=DynamicWeights(),
    ):
        result = runner.invoke(app, ["show"])
    assert result.exit_code == 0
    assert "No dynamic weights" in result.stdout or "DEFAULT_WEIGHTS" in result.stdout


def test_analyze_no_runs() -> None:
    with (
        patch("fusion.advanced.scripts.weight_optimize.load_runs", return_value=[]),
        patch("fusion.advanced.scripts.weight_optimize.load_feedback", return_value=[]),
    ):
        result = runner.invoke(app, ["analyze", "--last-days", "7"])
    assert result.exit_code == 0
    assert "No runs" in result.stdout


def test_analyze_with_adjustments() -> None:
    adj = WeightAdjustment(
        model_id="commandcode/deepseek/deepseek-v4-pro",
        category="coding",
        current_weight=1.9,
        proposed_weight=2.0,
        delta=0.1,
        reason="strong performance",
        sample_count=20,
        confidence=0.8,
    )
    mock_run = MagicMock()
    with (
        patch("fusion.advanced.scripts.weight_optimize.load_runs", return_value=[mock_run]),
        patch("fusion.advanced.scripts.weight_optimize.load_feedback", return_value=[]),
        patch(
            "fusion.advanced.scripts.weight_optimize.compute_weight_adjustments",
            return_value=[adj],
        ),
    ):
        result = runner.invoke(app, ["analyze"])
    assert result.exit_code == 0
    assert "Weight Adjustments" in result.stdout or "significant" in result.stdout.lower()


def test_apply_dry_run() -> None:
    adj = WeightAdjustment(
        model_id="commandcode/deepseek/deepseek-v4-pro",
        category="coding",
        current_weight=1.9,
        proposed_weight=2.05,
        delta=0.15,
        reason="feedback boost",
        sample_count=30,
        confidence=0.9,
    )
    with (
        patch("fusion.advanced.scripts.weight_optimize.load_runs", return_value=[MagicMock()]),
        patch("fusion.advanced.scripts.weight_optimize.load_feedback", return_value=[]),
        patch(
            "fusion.advanced.scripts.weight_optimize.compute_weight_adjustments",
            return_value=[adj],
        ),
    ):
        result = runner.invoke(app, ["apply", "--dry-run"])
    assert result.exit_code == 0
    assert "DRY RUN" in result.stdout


def test_apply_no_significant() -> None:
    adj = WeightAdjustment(
        model_id="commandcode/deepseek/deepseek-v4-flash",
        category="batch",
        current_weight=0.65,
        proposed_weight=0.66,
        delta=0.01,
        reason="noise",
        sample_count=5,
        confidence=0.5,
    )
    with (
        patch("fusion.advanced.scripts.weight_optimize.load_runs", return_value=[MagicMock()]),
        patch("fusion.advanced.scripts.weight_optimize.load_feedback", return_value=[]),
        patch(
            "fusion.advanced.scripts.weight_optimize.compute_weight_adjustments",
            return_value=[adj],
        ),
    ):
        result = runner.invoke(app, ["apply", "--force"])
    assert result.exit_code == 0
    assert "No significant" in result.stdout


def test_apply_force() -> None:
    adj = WeightAdjustment(
        model_id="commandcode/deepseek/deepseek-v4-pro",
        category="coding",
        current_weight=1.9,
        proposed_weight=2.0,
        delta=0.1,
        reason="good",
        sample_count=25,
        confidence=0.85,
    )
    updated = DynamicWeights(
        version="1",
        last_updated="2026-07-25T00:00:00Z",
        analysis_period_days=30,
        runs_analyzed=10,
        feedback_analyzed=0,
        weights={},
    )
    with (
        patch("fusion.advanced.scripts.weight_optimize.load_runs", return_value=[MagicMock()]),
        patch("fusion.advanced.scripts.weight_optimize.load_feedback", return_value=[]),
        patch(
            "fusion.advanced.scripts.weight_optimize.compute_weight_adjustments",
            return_value=[adj],
        ),
        patch(
            "fusion.advanced.scripts.weight_optimize.load_dynamic_weights",
            return_value=DynamicWeights(),
        ),
        patch(
            "fusion.advanced.scripts.weight_optimize.apply_adjustments",
            return_value=updated,
        ) as mock_apply,
        patch("fusion.core.config.invalidate_dynamic_weights_cache"),
    ):
        result = runner.invoke(app, ["apply", "--force"])
    assert result.exit_code == 0
    mock_apply.assert_called_once()
    assert "Applied" in result.stdout
