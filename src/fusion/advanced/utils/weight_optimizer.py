"""Feedback- and run-data-driven dynamic weight optimization (Slice 20).

Computes per-model performance metrics from fusion_feedback.jsonl and
fusion_runs.jsonl, applies Exponential Moving Average weight adjustment
per category, and persists dynamic weights to config/dynamic_weights.json.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import structlog

from fusion.core.config import CATEGORY_CONFIGS, DEFAULT_WEIGHTS, ModelWeight, get_model_weight
from fusion.core.utils.cost_tracker import (
    RunFeedback,
    RunRecord,
)

logger = structlog.get_logger(__name__)

DYNAMIC_WEIGHTS_PATH = Path("config/dynamic_weights.json")

# EMA smoothing factor: lower = more gradual, higher = more reactive
EMA_ALPHA = 0.3
# Minimum samples required before a model's weight can be adjusted
MIN_SAMPLES = 3
# Safety bounds for dynamic weights
MIN_WEIGHT = 0.3
MAX_WEIGHT = 2.5
# Minimum absolute delta to apply (avoids noise)
MIN_DELTA = 0.02


@dataclass
class ModelPerformance:
    """Aggregated performance metrics for a model in a category."""

    model_id: str
    category: str
    sample_count: int = 0
    feedback_scores: list[float] = field(default_factory=list)
    run_costs: list[float] = field(default_factory=list)
    run_latencies: list[float] = field(default_factory=list)
    success_count: int = 0
    failure_count: int = 0

    @property
    def avg_feedback_score(self) -> float:
        if not self.feedback_scores:
            return 0.0
        return sum(self.feedback_scores) / len(self.feedback_scores)

    @property
    def avg_cost(self) -> float:
        if not self.run_costs:
            return 0.0
        return sum(self.run_costs) / len(self.run_costs)

    @property
    def avg_latency(self) -> float:
        if not self.run_latencies:
            return 0.0
        return sum(self.run_latencies) / len(self.run_latencies)

    @property
    def success_rate(self) -> float:
        total = self.success_count + self.failure_count
        return self.success_count / total if total > 0 else 1.0

    @property
    def composite_score(self) -> float:
        """Normalized 0-1 composite score from feedback + success rate.

        Maps avg feedback (1-5) to 0-1 range, then blends 80% feedback + 20% success rate.
        Returns 0.5 (neutral) when no feedback data exists.
        """
        if self.sample_count == 0:
            return 0.5
        fb_norm = (self.avg_feedback_score - 1.0) / 4.0 if self.feedback_scores else 0.5
        return 0.8 * fb_norm + 0.2 * self.success_rate

    @property
    def cost_efficiency(self) -> float:
        """Score per dollar — higher is better. Capped at reasonable values."""
        if self.avg_cost <= 0:
            return 1.0
        efficiency = self.composite_score / max(self.avg_cost, 0.000001)
        return min(efficiency, 100.0)


@dataclass
class WeightAdjustment:
    """A single proposed weight adjustment."""

    model_id: str
    category: str
    current_weight: float
    proposed_weight: float
    delta: float
    reason: str
    sample_count: int
    confidence: float  # 0-1: how confident we are in this adjustment

    @property
    def is_significant(self) -> bool:
        return abs(self.delta) >= MIN_DELTA


@dataclass
class DynamicWeightRecord:
    """Per-model weight entry in dynamic_weights.json."""

    model_id: str
    category: str
    weight: float
    original_weight: float
    reason: str
    confidence: float
    samples: int
    last_updated: str


@dataclass
class DynamicWeights:
    """Full dynamic weights configuration."""

    version: str = "1"
    last_updated: str = ""
    analysis_period_days: int = 30
    runs_analyzed: int = 0
    feedback_analyzed: int = 0
    weights: dict[str, DynamicWeightRecord] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "last_updated": self.last_updated,
            "analysis_period_days": self.analysis_period_days,
            "runs_analyzed": self.runs_analyzed,
            "feedback_analyzed": self.feedback_analyzed,
            "weights": {
                key: {
                    "model_id": w.model_id,
                    "category": w.category,
                    "weight": w.weight,
                    "original_weight": w.original_weight,
                    "reason": w.reason,
                    "confidence": w.confidence,
                    "samples": w.samples,
                    "last_updated": w.last_updated,
                }
                for key, w in self.weights.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DynamicWeights:
        weights: dict[str, DynamicWeightRecord] = {}
        for key, wdata in data.get("weights", {}).items():
            weights[key] = DynamicWeightRecord(
                model_id=wdata.get("model_id", ""),
                category=wdata.get("category", ""),
                weight=float(wdata.get("weight", 0.0)),
                original_weight=float(wdata.get("original_weight", 0.0)),
                reason=wdata.get("reason", ""),
                confidence=float(wdata.get("confidence", 0.0)),
                samples=int(wdata.get("samples", 0)),
                last_updated=wdata.get("last_updated", ""),
            )
        return cls(
            version=data.get("version", "1"),
            last_updated=data.get("last_updated", ""),
            analysis_period_days=int(data.get("analysis_period_days", 30)),
            runs_analyzed=int(data.get("runs_analyzed", 0)),
            feedback_analyzed=int(data.get("feedback_analyzed", 0)),
            weights=weights,
        )


# ---------------------------------------------------------------------------
# Data loading and performance computation
# ---------------------------------------------------------------------------


def _filter_by_days(runs: list[RunRecord], days: int) -> list[RunRecord]:
    """Filter runs to those within the last N days."""
    if not runs or days <= 0:
        return runs
    cutoff = datetime.now(UTC) - timedelta(days=days)
    filtered: list[RunRecord] = []
    for r in runs:
        try:
            ts = datetime.fromisoformat(r.timestamp.replace("Z", "+00:00"))
            if ts >= cutoff:
                filtered.append(r)
        except (ValueError, TypeError):
            # Keep runs with unparseable timestamps (don't lose data)
            filtered.append(r)
    return filtered


def _compute_performance(
    runs: list[RunRecord],
    feedback_list: list[RunFeedback],
    days: int = 30,
) -> dict[str, dict[str, ModelPerformance]]:
    """Compute per-category, per-model performance from runs and feedback.

    Returns: {category: {model_id: ModelPerformance}}
    """
    # Build feedback lookup by run_id
    fb_by_run: dict[str, list[RunFeedback]] = {}
    for fb in feedback_list:
        fb_by_run.setdefault(fb.run_id, []).append(fb)

    filtered_runs = _filter_by_days(runs, days)

    perf: dict[str, dict[str, ModelPerformance]] = {}

    for r in filtered_runs:
        cat = r.category or "other"
        if cat not in CATEGORY_CONFIGS:
            cat = "other"

        # Collect models from panel
        for model_id in r.panel:
            if cat not in perf:
                perf[cat] = {}
            if model_id not in perf[cat]:
                perf[cat][model_id] = ModelPerformance(model_id=model_id, category=cat)

            mp = perf[cat][model_id]
            mp.sample_count += 1
            mp.run_costs.append(r.total_cost_usd)
            mp.run_latencies.append(r.total_latency_s)
            if r.success:
                mp.success_count += 1
            else:
                mp.failure_count += 1

            # Attach feedback scores
            run_fbs = fb_by_run.get(r.run_id, [])
            for fb in run_fbs:
                mp.feedback_scores.append(float(fb.score))

    return perf


# ---------------------------------------------------------------------------
# EMA-based weight adjustment
# ---------------------------------------------------------------------------


def compute_weight_adjustments(
    runs: list[RunRecord],
    feedback_list: list[RunFeedback],
    days: int = 30,
    alpha: float = EMA_ALPHA,
    min_samples: int = MIN_SAMPLES,
) -> list[WeightAdjustment]:
    """Compute proposed weight adjustments using EMA.

    For each model in each category:
    - Computes composite_score (feedback + success rate)
    - Maps to a target weight using the current weight as anchor
    - Applies EMA: proposed = current * (1-alpha) + target * alpha
    - Only returns adjustments with >= min_samples and significant delta.

    Args:
        runs: Run records from fusion_runs.jsonl.
        feedback_list: Feedback records from fusion_feedback.jsonl.
        days: Number of days to look back.
        alpha: EMA smoothing factor.
        min_samples: Minimum samples required to adjust a weight.

    Returns:
        List of WeightAdjustment proposals, sorted by confidence descending.
    """
    perf = _compute_performance(runs, feedback_list, days=days)

    adjustments: list[WeightAdjustment] = []

    for category, models in perf.items():
        for model_id, mp in models.items():
            if mp.sample_count < min_samples:
                continue

            current_weight = get_model_weight(model_id).weight

            # Map composite_score (0-1) to weight scale
            # A score of 0.5 (neutral) maps to current_weight
            # A score of 1.0 (perfect) maps to current_weight * 1.2 (cap)
            # A score of 0.0 (terrible) maps to current_weight * 0.5
            score = mp.composite_score

            scale = 1.0 + (score - 0.5) * 0.6 if score >= 0.5 else 1.0 - (0.5 - score) * 1.0

            scale = max(0.5, min(1.3, scale))
            target_weight = current_weight * scale

            # EMA smoothing
            proposed = current_weight * (1 - alpha) + target_weight * alpha

            # Clamp to safety bounds
            proposed = max(MIN_WEIGHT, min(MAX_WEIGHT, round(proposed, 3)))

            # Build reason
            parts = []
            if mp.feedback_scores:
                parts.append(f"avg_feedback={mp.avg_feedback_score:.1f}/5")
            parts.append(f"success_rate={mp.success_rate:.0%}")
            parts.append(f"n={mp.sample_count}")
            reason = "; ".join(parts)

            # Confidence: function of sample count and feedback availability
            has_feedback = len(mp.feedback_scores) > 0
            sample_factor = min(1.0, mp.sample_count / 20.0)  # max confidence at 20 samples
            confidence = 0.5 * sample_factor + 0.5 * (0.9 if has_feedback else 0.3)

            adjustments.append(
                WeightAdjustment(
                    model_id=model_id,
                    category=category,
                    current_weight=current_weight,
                    proposed_weight=proposed,
                    delta=round(proposed - current_weight, 3),
                    reason=reason,
                    sample_count=mp.sample_count,
                    confidence=round(confidence, 2),
                )
            )

    # Sort by confidence descending, then by abs delta descending
    adjustments.sort(key=lambda a: (a.confidence, abs(a.delta)), reverse=True)
    return adjustments


# ---------------------------------------------------------------------------
# Persistence: load/save dynamic_weights.json
# ---------------------------------------------------------------------------


def load_dynamic_weights(path: Path | str = DYNAMIC_WEIGHTS_PATH) -> DynamicWeights:
    """Load dynamic weights from JSON file. Returns empty config if file missing."""
    import json

    p = Path(path)
    if not p.exists():
        return DynamicWeights()

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return DynamicWeights.from_dict(data)
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        logger.warning("weight_optimizer.load_failed", path=str(p), error=str(e))
        return DynamicWeights()


def save_dynamic_weights(dw: DynamicWeights, path: Path | str = DYNAMIC_WEIGHTS_PATH) -> None:
    """Persist dynamic weights to JSON file."""
    import json

    dw.last_updated = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dw.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("weight_optimizer.saved", path=str(p), entries=len(dw.weights))


def get_dynamic_weight(model_id: str, category: str = "") -> float | None:
    """Get a dynamic weight for a model (optionally per category).

    Returns None if no dynamic weight exists (caller should fall back to DEFAULT_WEIGHTS).
    """
    dw = load_dynamic_weights()

    # Try category-specific key first
    if category:
        key = f"{category}:{model_id}"
        if key in dw.weights:
            return dw.weights[key].weight

    # Try global key
    if model_id in dw.weights:
        return dw.weights[model_id].weight

    return None


def apply_adjustments(
    adjustments: list[WeightAdjustment],
    path: Path | str = DYNAMIC_WEIGHTS_PATH,
) -> DynamicWeights:
    """Apply a list of weight adjustments to the dynamic weights file.

    Significant adjustments (|delta| >= MIN_DELTA) are persisted.
    Existing entries for the same model+category are overwritten.

    Returns the updated DynamicWeights.
    """
    dw = load_dynamic_weights(path)

    applied_count = 0
    for adj in adjustments:
        if not adj.is_significant:
            continue

        key = f"{adj.category}:{adj.model_id}"
        record = DynamicWeightRecord(
            model_id=adj.model_id,
            category=adj.category,
            weight=adj.proposed_weight,
            original_weight=DEFAULT_WEIGHTS.get(
                adj.model_id, ModelWeight(model_id=adj.model_id, weight=1.0)
            ).weight,
            reason=adj.reason,
            confidence=adj.confidence,
            samples=adj.sample_count,
            last_updated=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        dw.weights[key] = record
        applied_count += 1

    if applied_count > 0:
        save_dynamic_weights(dw, path)

    return dw
