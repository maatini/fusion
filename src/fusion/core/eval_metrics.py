"""Aggregate metrics for the evaluation harness (Slice 8+)."""

from __future__ import annotations

from typing import Any

from fusion.core.utils.cost_tracker import compute_stats, make_run_record

PATH_KEYS = ("einfach", "mittel", "komplex")
JUDGE_OPTIMIZATIONS = frozenset({"cheaper_judge", "single_model_fallback"})


def build_extended_metrics(fusion_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute routing/cost metrics from raw ``run_fusion()`` result dicts."""
    if not fusion_results:
        return {
            "prefilter_hit_rate": 0.0,
            "path_distribution": dict.fromkeys(PATH_KEYS, 0.0),
            "avg_cost_by_path": dict.fromkeys(PATH_KEYS, 0.0),
            "judge_optimization_rate": 0.0,
            "self_critique_rate": 0.0,
            "by_complexity": {},
            "by_category": {},
        }

    records = [make_run_record(r) for r in fusion_results]
    stats = compute_stats(records)
    total = len(fusion_results)

    prefilter_hits = sum(
        1
        for r in fusion_results
        if r.get("classification", {}).get("classification_source") == "rule"
    )
    path_counts = dict.fromkeys(PATH_KEYS, 0)
    path_costs: dict[str, list[float]] = {k: [] for k in PATH_KEYS}
    judge_optimized = 0
    self_critique = 0

    for r in fusion_results:
        complexity = r.get("classification", {}).get("complexity", "") or "other"
        if complexity in path_counts:
            path_counts[complexity] += 1
            path_costs[complexity].append(float(r.get("total_cost_usd", 0.0)))

        routing = r.get("routing", {})
        opt = routing.get("cost_optimization", "") or ""
        if opt in JUDGE_OPTIMIZATIONS:
            judge_optimized += 1
        if routing.get("use_self_critique"):
            self_critique += 1

    path_distribution = {k: round(path_counts[k] / total, 3) for k in PATH_KEYS}
    avg_cost_by_path = {
        k: round(sum(path_costs[k]) / len(path_costs[k]), 6) if path_costs[k] else 0.0
        for k in PATH_KEYS
    }

    return {
        "prefilter_hit_rate": round(prefilter_hits / total, 3),
        "path_distribution": path_distribution,
        "avg_cost_by_path": avg_cost_by_path,
        "judge_optimization_rate": round(judge_optimized / total, 3),
        "self_critique_rate": round(self_critique / total, 3),
        "by_complexity": stats.get("by_complexity", {}),
        "by_category": stats.get("by_category", {}),
    }


def report_to_json_dict(report: Any) -> dict[str, Any]:  # noqa: ANN401
    """Serialize EvalReport + extended metrics to a JSON-safe dict."""
    extended = build_extended_metrics([r.fusion_result for r in report.results])
    return {
        "mode": report.mode,
        "total": report.total,
        "complexity_accuracy": report.complexity_accuracy,
        "category_accuracy": report.category_accuracy,
        "rule_based_rate": report.rule_based_rate,
        "ensemble_rate": report.ensemble_rate,
        "avg_cost": report.avg_cost,
        "avg_latency": report.avg_latency,
        "total_cost": report.total_cost,
        "avg_rubric_score": getattr(report, "avg_rubric_score", 0.0),
        "weak_categories": getattr(report, "weak_categories", []),
        "complexity_mismatches": getattr(report, "complexity_mismatches", []),
        **extended,
    }
