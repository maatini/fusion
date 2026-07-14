"""Tests for dynamic weight optimization (Slice 20)."""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from fusion.advanced.utils.weight_optimizer import (
    MAX_WEIGHT,
    MIN_SAMPLES,
    MIN_WEIGHT,
    DynamicWeightRecord,
    DynamicWeights,
    ModelPerformance,
    WeightAdjustment,
    _compute_performance,
    _filter_by_days,
    apply_adjustments,
    compute_weight_adjustments,
    get_dynamic_weight,
    load_dynamic_weights,
    save_dynamic_weights,
)
from fusion.core.config import (
    DEFAULT_WEIGHTS,
    get_model_weight,
    invalidate_dynamic_weights_cache,
)
from fusion.core.utils.cost_tracker import RunFeedback, RunRecord

pytestmark = pytest.mark.advanced

# ---------------------------------------------------------------------------
# Helpers for creating test data
# ---------------------------------------------------------------------------

MODEL_A = "commandcode/deepseek/deepseek-v4-pro"
MODEL_B = "commandcode/deepseek/deepseek-v4-flash"


def _make_run(
    run_id: str,
    category: str = "coding",
    panel: list[str] | None = None,
    success: bool = True,
    cost: float = 0.001,
    days_ago: int = 0,
) -> RunRecord:
    ts = (datetime.now(UTC) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return RunRecord(
        run_id=run_id,
        timestamp=ts,
        prompt="test prompt",
        prompt_hash="h",
        complexity="mittel",
        task_type="general",
        category=category,
        rule_based=False,
        use_ensemble=True,
        panel=panel or [MODEL_A],
        judge_model="",
        judge_type="standard",
        answers=[],
        final_answer="ok",
        total_cost_usd=cost,
        total_latency_s=0.5,
        classifier_confidence=0.8,
        escalation_recommended=False,
        success=success,
    )


def _make_feedback(run_id: str, score: int, feedback_id: str = "") -> RunFeedback:
    fid = feedback_id or f"fb_{run_id}"
    return RunFeedback(feedback_id=fid, run_id=run_id, score=score, comments="test", timestamp="")


# ---------------------------------------------------------------------------
# ModelPerformance
# ---------------------------------------------------------------------------


class TestModelPerformance:
    def test_empty_performance(self) -> None:
        mp = ModelPerformance(model_id="test", category="coding")
        assert mp.sample_count == 0
        assert mp.avg_feedback_score == 0.0
        assert mp.avg_cost == 0.0
        assert mp.composite_score == 0.5
        assert mp.cost_efficiency == 1.0

    def test_with_data(self) -> None:
        mp = ModelPerformance(model_id=MODEL_A, category="coding")
        mp.sample_count = 5
        mp.feedback_scores = [5.0, 4.0, 5.0]
        mp.run_costs = [0.001, 0.002, 0.001, 0.003, 0.001]
        mp.success_count = 4
        mp.failure_count = 1

        assert mp.avg_feedback_score == pytest.approx(4.667, abs=0.01)
        assert mp.avg_cost == pytest.approx(0.0016, abs=0.001)
        assert mp.success_rate == 0.8
        # fb_norm = (4.667-1)/4 = 0.917, composite = 0.8*0.917 + 0.2*0.8 = 0.894
        assert mp.composite_score == pytest.approx(0.894, abs=0.01)

    def test_no_feedback_neutral_score(self) -> None:
        mp = ModelPerformance(model_id=MODEL_A, category="coding")
        mp.sample_count = 5
        mp.success_count = 5
        # No feedback: composite = 0.8 * 0.5 + 0.2 * 1.0 = 0.6
        assert mp.composite_score == pytest.approx(0.6)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


class TestFilterByDays:
    def test_empty(self) -> None:
        assert _filter_by_days([], 30) == []

    def test_no_cutoff(self) -> None:
        runs = [_make_run("r1", days_ago=0)]
        assert len(_filter_by_days(runs, 0)) == 1

    def test_all_recent(self) -> None:
        runs = [_make_run("r1", days_ago=1), _make_run("r2", days_ago=2)]
        assert len(_filter_by_days(runs, 30)) == 2

    def test_some_old(self) -> None:
        runs = [_make_run("r1", days_ago=1), _make_run("r2", days_ago=60)]
        assert len(_filter_by_days(runs, 30)) == 1


class TestComputePerformance:
    def test_empty(self) -> None:
        perf = _compute_performance([], [])
        assert perf == {}

    def test_single_run_single_model(self) -> None:
        runs = [_make_run("r1", category="coding", panel=[MODEL_A])]
        perf = _compute_performance(runs, [])
        assert "coding" in perf
        assert MODEL_A in perf["coding"]
        assert perf["coding"][MODEL_A].sample_count == 1

    def test_runs_with_feedback(self) -> None:
        runs = [
            _make_run("r1", category="coding", panel=[MODEL_A]),
            _make_run("r2", category="coding", panel=[MODEL_A]),
        ]
        feedback = [_make_feedback("r1", 5), _make_feedback("r1", 4)]
        perf = _compute_performance(runs, feedback)
        mp = perf["coding"][MODEL_A]
        assert mp.sample_count == 2
        assert mp.feedback_scores == [5.0, 4.0]

    def test_multiple_categories(self) -> None:
        runs = [
            _make_run("r1", category="coding", panel=[MODEL_A]),
            _make_run("r2", category="reasoning", panel=[MODEL_B]),
        ]
        perf = _compute_performance(runs, [])
        assert set(perf.keys()) == {"coding", "reasoning"}
        assert perf["coding"][MODEL_A].sample_count == 1
        assert perf["reasoning"][MODEL_B].sample_count == 1

    def test_failed_runs_tracked(self) -> None:
        runs = [
            _make_run("r1", category="coding", panel=[MODEL_A], success=False),
            _make_run("r2", category="coding", panel=[MODEL_A], success=True),
        ]
        perf = _compute_performance(runs, [])
        mp = perf["coding"][MODEL_A]
        assert mp.success_count == 1
        assert mp.failure_count == 1
        assert mp.success_rate == 0.5


# ---------------------------------------------------------------------------
# Weight adjustment algorithm
# ---------------------------------------------------------------------------


class TestComputeWeightAdjustments:
    def test_insufficient_samples(self) -> None:
        """Models with < MIN_SAMPLES runs should not get adjustments."""
        runs = [_make_run("r1", category="coding", panel=[MODEL_A])]
        adjustments = compute_weight_adjustments(runs, [], min_samples=MIN_SAMPLES)
        # Only 1 sample (< MIN_SAMPLES=3), no adjustments
        assert len(adjustments) == 0

    def test_neutral_scores_produce_small_adjustments(self) -> None:
        """Models with only runs but no feedback should get conservative adjustments."""
        runs = [_make_run(f"r{i}", category="coding", panel=[MODEL_A]) for i in range(5)]
        adjustments = compute_weight_adjustments(runs, [], min_samples=3)
        # Should produce an adjustment but with low confidence
        assert len(adjustments) >= 1
        a = adjustments[0]
        assert a.model_id == MODEL_A
        assert a.sample_count == 5
        assert a.confidence < 0.6  # No feedback = lower confidence
        assert MIN_WEIGHT <= a.proposed_weight <= MAX_WEIGHT

    def test_positive_feedback_increases_weight(self) -> None:
        """Good feedback should increase model weight."""
        runs = [_make_run(f"r{i}", category="coding", panel=[MODEL_A]) for i in range(5)]
        feedback = [_make_feedback(f"r{i}", 5) for i in range(5)]
        adjustments = compute_weight_adjustments(runs, feedback, min_samples=3)
        assert len(adjustments) >= 1
        a = next(adj for adj in adjustments if adj.model_id == MODEL_A)
        assert a.delta > 0  # Weight should increase

    def test_poor_feedback_decreases_weight(self) -> None:
        """Poor feedback should decrease model weight."""
        runs = [_make_run(f"r{i}", category="coding", panel=[MODEL_A]) for i in range(5)]
        feedback = [_make_feedback(f"r{i}", 1) for i in range(5)]
        adjustments = compute_weight_adjustments(runs, feedback, min_samples=3)
        assert len(adjustments) >= 1
        a = next(adj for adj in adjustments if adj.model_id == MODEL_A)
        assert a.delta < 0  # Weight should decrease

    def test_weights_clamped_to_bounds(self) -> None:
        """Proposed weights must stay within MIN_WEIGHT..MAX_WEIGHT."""
        runs = [_make_run(f"r{i}", category="coding", panel=[MODEL_A]) for i in range(20)]
        # Very high scores
        feedback = [_make_feedback(f"r{i}", 5) for i in range(20)]
        adjustments = compute_weight_adjustments(runs, feedback, min_samples=3)
        for a in adjustments:
            assert MIN_WEIGHT <= a.proposed_weight <= MAX_WEIGHT, (
                f"{a.model_id} weight {a.proposed_weight} out of bounds"
            )

    def test_confidence_scales_with_samples(self) -> None:
        """More samples should mean higher confidence."""
        runs_small = [_make_run(f"r{i}", category="coding", panel=[MODEL_A]) for i in range(3)]
        runs_large = [_make_run(f"r{i}", category="coding", panel=[MODEL_A]) for i in range(30)]

        feedback = [_make_feedback(f"r{i}", 4) for i in range(30)]

        adj_small = compute_weight_adjustments(runs_small, feedback[:3], min_samples=3)
        adj_large = compute_weight_adjustments(runs_large, feedback[:30], min_samples=3)

        # Large sample should have higher confidence
        if adj_small and adj_large:
            assert adj_large[0].confidence > adj_small[0].confidence

    def test_sorted_by_confidence_desc(self) -> None:
        """Adjustments should be sorted by confidence, then abs delta."""
        runs_a = [_make_run(f"r{i}", category="coding", panel=[MODEL_A]) for i in range(20)]
        runs_b = [_make_run(f"r{i}", category="reasoning", panel=[MODEL_B]) for i in range(5)]
        feedback_a = [_make_feedback(f"r{i}", 5) for i in range(20)]
        feedback_b = [_make_feedback(f"r{i}", 3) for i in range(5)]

        adjustments = compute_weight_adjustments(
            runs_a + runs_b, feedback_a + feedback_b, min_samples=3
        )
        if len(adjustments) >= 2:
            assert adjustments[0].confidence >= adjustments[1].confidence

    def test_min_delta_threshold(self) -> None:
        """Adjustments below MIN_DELTA are flagged as not significant."""
        adj = WeightAdjustment(
            model_id=MODEL_A,
            category="coding",
            current_weight=1.9,
            proposed_weight=1.901,
            delta=0.001,
            reason="test",
            sample_count=10,
            confidence=0.8,
        )
        assert not adj.is_significant

        adj2 = WeightAdjustment(
            model_id=MODEL_A,
            category="coding",
            current_weight=1.9,
            proposed_weight=1.95,
            delta=0.05,
            reason="test",
            sample_count=10,
            confidence=0.8,
        )
        assert adj2.is_significant


# ---------------------------------------------------------------------------
# DynamicWeights persistence
# ---------------------------------------------------------------------------


class TestDynamicWeightsPersistence:
    def test_save_and_load_roundtrip(self) -> None:
        dw = DynamicWeights(
            version="1",
            last_updated="2026-06-22T00:00:00Z",
            runs_analyzed=10,
            feedback_analyzed=5,
            weights={
                "coding:test/model": DynamicWeightRecord(
                    model_id="test/model",
                    category="coding",
                    weight=1.5,
                    original_weight=1.0,
                    reason="test_reason",
                    confidence=0.8,
                    samples=10,
                    last_updated="2026-06-22T00:00:00Z",
                )
            },
        )
        with tempfile.NamedTemporaryFile(suffix=".json", mode="w+", delete=False) as f:
            path = f.name

        try:
            save_dynamic_weights(dw, path)
            loaded = load_dynamic_weights(path)
            assert loaded.version == "1"
            assert loaded.runs_analyzed == 10
            assert len(loaded.weights) == 1
            assert "coding:test/model" in loaded.weights
            assert loaded.weights["coding:test/model"].weight == 1.5
        finally:
            Path(path).unlink(missing_ok=True)

    def test_load_missing_file(self) -> None:
        dw = load_dynamic_weights(Path("/tmp/nonexistent_fusion_weights_test.json"))
        assert dw.version == "1"
        assert len(dw.weights) == 0

    def test_load_corrupted_file(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".json", mode="w+", delete=False) as f:
            f.write("not valid json {{{")
            path = f.name

        try:
            dw = load_dynamic_weights(path)
            assert len(dw.weights) == 0  # Graceful fallback
        finally:
            Path(path).unlink(missing_ok=True)


class TestApplyAdjustments:
    def test_apply_significant_only(self) -> None:
        adjustments = [
            WeightAdjustment(
                model_id=MODEL_A,
                category="coding",
                current_weight=1.9,
                proposed_weight=2.0,
                delta=0.1,
                reason="good scores",
                sample_count=10,
                confidence=0.9,
            ),
            WeightAdjustment(
                model_id=MODEL_B,
                category="coding",
                current_weight=0.65,
                proposed_weight=0.66,
                delta=0.01,
                reason="minor",
                sample_count=5,
                confidence=0.5,
            ),
        ]
        with tempfile.NamedTemporaryFile(suffix=".json", mode="w+", delete=False) as f:
            path = f.name

        try:
            dw = apply_adjustments(adjustments, path)
            assert len(dw.weights) == 1  # Only significant one
            key = f"coding:{MODEL_A}"
            assert key in dw.weights
            assert dw.weights[key].weight == 2.0
        finally:
            Path(path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# get_dynamic_weight (lookup function)
# ---------------------------------------------------------------------------


class TestGetDynamicWeight:
    def test_category_specific_lookup(self) -> None:
        dw = DynamicWeights(
            weights={
                "coding:test/model": DynamicWeightRecord(
                    model_id="test/model",
                    category="coding",
                    weight=1.5,
                    original_weight=1.0,
                    reason="test",
                    confidence=0.8,
                    samples=10,
                    last_updated="",
                )
            }
        )
        with patch("fusion.advanced.utils.weight_optimizer.load_dynamic_weights", return_value=dw):
            assert get_dynamic_weight("test/model", "coding") == 1.5
            assert get_dynamic_weight("test/model", "reasoning") is None

    def test_global_lookup(self) -> None:
        dw = DynamicWeights(
            weights={
                "test/model": DynamicWeightRecord(
                    model_id="test/model",
                    category="",
                    weight=1.5,
                    original_weight=1.0,
                    reason="test",
                    confidence=0.8,
                    samples=10,
                    last_updated="",
                )
            }
        )
        with patch("fusion.advanced.utils.weight_optimizer.load_dynamic_weights", return_value=dw):
            assert get_dynamic_weight("test/model", "") == 1.5
            assert get_dynamic_weight("other/model", "") is None

    def test_no_dynamic_weights_returns_none(self) -> None:
        assert get_dynamic_weight("nonexistent/model") is None


# ---------------------------------------------------------------------------
# Integration with config.py get_model_weight
# ---------------------------------------------------------------------------


class TestConfigDynamicWeights:
    def test_fallback_to_static_weights(self) -> None:
        """When no dynamic weights exist, use DEFAULT_WEIGHTS."""
        invalidate_dynamic_weights_cache()
        with patch(
            "fusion.core.config._load_dynamic_weights_cache",
            return_value={},
        ):
            mw = get_model_weight(MODEL_A)
            assert mw.weight == DEFAULT_WEIGHTS[MODEL_A].weight

    def test_dynamic_weight_overrides_static(self) -> None:
        """When a dynamic weight exists, it overrides the static weight."""
        invalidate_dynamic_weights_cache()
        with patch(
            "fusion.core.config._load_dynamic_weights_cache",
            return_value={"coding:commandcode/deepseek/deepseek-v4-pro": 2.2},
        ):
            mw = get_model_weight(MODEL_A, "coding")
            assert mw.weight == 2.2
            assert mw.cost_per_1k_in == DEFAULT_WEIGHTS[MODEL_A].cost_per_1k_in
            assert "[dyn=2.20]" in mw.notes

    def test_cache_invalidation(self) -> None:
        """After invalidation, weights should re-read."""
        invalidate_dynamic_weights_cache()
        with patch(
            "fusion.core.config._load_dynamic_weights_cache",
            return_value={"coding:test/model": 1.8},
        ):
            mw1 = get_model_weight("test/model", "coding")
            assert mw1.weight == 1.8

        invalidate_dynamic_weights_cache()
        with patch(
            "fusion.core.config._load_dynamic_weights_cache",
            return_value={},
        ):
            mw2 = get_model_weight("test/model", "coding")
            assert mw2.weight == 1.0  # Fallback to neutral


# ---------------------------------------------------------------------------
# compute_weight_adjustments edge cases
# ---------------------------------------------------------------------------


class TestComputeAdjustmentsEdgeCases:
    def test_empty_data(self) -> None:
        adjustments = compute_weight_adjustments([], [])
        assert adjustments == []

    def test_unknown_category_defaults_to_other(self) -> None:
        """Models in unknown categories should map to 'other'."""
        runs = [_make_run(f"r{i}", category="unknown_cat", panel=[MODEL_A]) for i in range(5)]
        adjustments = compute_weight_adjustments(runs, [], min_samples=3)
        assert len(adjustments) >= 1
        assert adjustments[0].category == "other"

    def test_alpha_parameter_affects_smoothing(self) -> None:
        """Higher alpha should produce more reactive adjustments."""
        runs = [_make_run(f"r{i}", category="coding", panel=[MODEL_A]) for i in range(10)]
        feedback = [_make_feedback(f"r{i}", 5) for i in range(10)]

        adj_low = compute_weight_adjustments(runs, feedback, alpha=0.1, min_samples=3)
        adj_high = compute_weight_adjustments(runs, feedback, alpha=0.8, min_samples=3)

        if adj_low and adj_high:
            a_low = next(a for a in adj_low if a.model_id == MODEL_A)
            a_high = next(a for a in adj_high if a.model_id == MODEL_A)
            assert abs(a_high.delta) >= abs(a_low.delta)
