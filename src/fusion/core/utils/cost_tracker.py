"""Cost tracking and run persistence for Fusion.

Stores one JSONL record per run and provides aggregated statistics.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog

from fusion.core.config import ModelWeight, get_model_weight

logger = structlog.get_logger(__name__)

DEFAULT_RUN_LOG = Path("fusion_runs.jsonl")
DEFAULT_FEEDBACK_LOG = Path("fusion_feedback.jsonl")
COST_WARNING_THRESHOLD = 0.05


@dataclass
class RunFeedback:
    """A single piece of human/agent feedback on a Fusion run."""

    feedback_id: str
    run_id: str
    score: int  # 1-5
    comments: str = ""
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "feedback_id": self.feedback_id,
            "run_id": self.run_id,
            "score": self.score,
            "comments": self.comments,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunFeedback:
        return cls(
            feedback_id=data.get("feedback_id", ""),
            run_id=data.get("run_id", ""),
            score=int(data.get("score", 0)),
            comments=data.get("comments", ""),
            timestamp=data.get("timestamp", ""),
        )


@dataclass
class RunRecord:
    run_id: str
    timestamp: str
    prompt: str
    prompt_hash: str
    complexity: str
    task_type: str
    category: str
    rule_based: bool
    use_ensemble: bool
    panel: list[str] = field(default_factory=list)
    judge_model: str = ""
    judge_type: str = "standard"
    answers: list[dict[str, Any]] = field(default_factory=list)
    final_answer: str = ""
    total_cost_usd: float = 0.0
    total_latency_s: float = 0.0
    classifier_confidence: float = 0.0
    escalation_recommended: bool = False
    success: bool = True
    cost_optimization: str = ""
    original_judge_model: str = ""
    panel_estimated_cost: float = 0.0
    judge_estimated_cost: float = 0.0
    # --- Slice 13: Cost estimation metadata ---
    cost_estimation_method: str = ""  # "api_usage" | "model_weight" | "cli_heuristic" | "unknown"
    estimated_char_count: int = 0  # prompt + output chars for CLI heuristic
    estimated_token_count: int = 0  # tokens estimated from chars/ratio

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "prompt": self.prompt,
            "prompt_hash": self.prompt_hash,
            "complexity": self.complexity,
            "task_type": self.task_type,
            "category": self.category,
            "rule_based": self.rule_based,
            "use_ensemble": self.use_ensemble,
            "panel": self.panel,
            "judge_model": self.judge_model,
            "judge_type": self.judge_type,
            "answers": self.answers,
            "final_answer": self.final_answer,
            "total_cost_usd": self.total_cost_usd,
            "total_latency_s": self.total_latency_s,
            "classifier_confidence": self.classifier_confidence,
            "escalation_recommended": self.escalation_recommended,
            "success": self.success,
            "cost_optimization": self.cost_optimization,
            "original_judge_model": self.original_judge_model,
            "panel_estimated_cost": self.panel_estimated_cost,
            "judge_estimated_cost": self.judge_estimated_cost,
            "cost_estimation_method": self.cost_estimation_method,
            "estimated_char_count": self.estimated_char_count,
            "estimated_token_count": self.estimated_token_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunRecord:
        return cls(
            run_id=data.get("run_id", ""),
            timestamp=data.get("timestamp", ""),
            prompt=data.get("prompt", ""),
            prompt_hash=data.get("prompt_hash", ""),
            complexity=data.get("complexity", ""),
            task_type=data.get("task_type", ""),
            category=data.get("category", ""),
            rule_based=bool(data.get("rule_based", False)),
            use_ensemble=bool(data.get("use_ensemble", False)),
            panel=list(data.get("panel", [])),
            judge_model=data.get("judge_model", ""),
            judge_type=data.get("judge_type", "standard"),
            answers=list(data.get("answers", [])),
            final_answer=data.get("final_answer", ""),
            total_cost_usd=float(data.get("total_cost_usd", 0.0)),
            total_latency_s=float(data.get("total_latency_s", 0.0)),
            classifier_confidence=float(data.get("classifier_confidence", 0.0)),
            escalation_recommended=bool(data.get("escalation_recommended", False)),
            success=bool(data.get("success", True)),
            cost_optimization=data.get("cost_optimization", ""),
            original_judge_model=data.get("original_judge_model", ""),
            panel_estimated_cost=float(data.get("panel_estimated_cost", 0.0)),
            judge_estimated_cost=float(data.get("judge_estimated_cost", 0.0)),
            cost_estimation_method=data.get("cost_estimation_method", ""),
            estimated_char_count=int(data.get("estimated_char_count", 0)),
            estimated_token_count=int(data.get("estimated_token_count", 0)),
        )


def _hash_prompt(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def _estimate_cost(model_id: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate USD cost from known weights or model_id string.

    Returns 0.0 if the model is unknown and we have no cost info.
    """
    weight: ModelWeight = get_model_weight(model_id)
    if weight.cost_per_1k_in or weight.cost_per_1k_out:
        in_cost = (tokens_in / 1000.0) * weight.cost_per_1k_in
        out_cost = (tokens_out / 1000.0) * weight.cost_per_1k_out
        return round(in_cost + out_cost, 6)
    return 0.0


def _estimate_cost_for_usage(model_id: str, usage: dict[str, Any]) -> float:
    """Estimate cost from a LiteLLM-style usage dict."""
    if not usage:
        return 0.0
    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    return _estimate_cost(model_id, prompt_tokens, completion_tokens)


def estimate_tokens(text: str) -> int:
    """Estimate token count from text using calibrated chars/token ratio.

    Uses character-count heuristic with ratio learned from historical API runs.
    Falls back to 4.0 chars/token when no calibration data is available.
    Returns at least 1 token for non-empty text.
    """
    if not text:
        return 0
    # Try to use calibrated ratio from runs.jsonl
    ratio = _get_calibrated_chars_per_token()
    return max(1, int(len(text) / ratio))


# Cache for calibrated ratio (avoids re-reading runs.jsonl on every call)
_CALIBRATED_RATIO: float | None = None


def _get_calibrated_chars_per_token() -> float:
    """Load calibrated chars/token ratio from historical runs, with caching.

    Falls back to 4.0 default when no calibration data exists.
    """
    global _CALIBRATED_RATIO
    if _CALIBRATED_RATIO is not None:
        return _CALIBRATED_RATIO

    cal = calibrate_cost_model()
    ratio = cal.get("chars_per_token", 4.0)
    if ratio <= 0 or cal.get("chars_per_token_samples", 0) < 3:
        _CALIBRATED_RATIO = 4.0
    else:
        # Clamp to reasonable range (2.0-5.0)
        _CALIBRATED_RATIO = max(2.0, min(5.0, float(ratio)))
    return _CALIBRATED_RATIO


def estimate_panel_cost(
    panel_models: list[str],
    prompt: str,
    expected_output_tokens: int = 800,
) -> float:
    """Estimate total USD cost for a panel of models on the same prompt.

    Each model processes the full prompt as input and produces
    ~expected_output_tokens. Sums cost across all panel members.
    """
    input_tokens = estimate_tokens(prompt)
    total = 0.0
    for model_id in panel_models:
        total += _estimate_cost(model_id, input_tokens, expected_output_tokens)
    return round(total, 6)


def estimate_judge_cost(
    judge_model: str,
    judge_template: str,
    question: str,
    candidate_count: int,
    expected_candidate_tokens: int = 800,
    expected_output_tokens: int = 2000,
) -> float:
    """Estimate USD cost for the judge call.

    The judge receives: template + question + N candidate answer blocks.
    Each candidate block adds ~60 chars of overhead
    (\"--- CANDIDATE (model=..., weight=...) ---\\n\").
    """
    # Template tokens + question tokens
    template_tokens = estimate_tokens(judge_template)
    question_tokens = estimate_tokens(question)

    # Candidate tokens: each answer's content plus the candidate header overhead
    overhead_per_candidate = estimate_tokens(
        "--- CANDIDATE (model=commandcode/xxxxx/xxxxx-xxxx, weight=9.99) ---\n"
    )
    candidate_input_tokens = candidate_count * (expected_candidate_tokens + overhead_per_candidate)

    total_input_tokens = template_tokens + question_tokens + candidate_input_tokens
    return round(_estimate_cost(judge_model, total_input_tokens, expected_output_tokens), 6)


def find_cheapest_model(model_ids: list[str]) -> str | None:
    """Return the model_id with the lowest combined cost per 1k tokens.

    Falls back to the first model if costs are unknown or equal.
    Returns None for an empty list.
    """
    if not model_ids:
        return None

    best_model: str | None = None
    best_cost: float = float("inf")

    for model_id in model_ids:
        weight: ModelWeight = get_model_weight(model_id)
        combined = weight.cost_per_1k_in + weight.cost_per_1k_out
        if combined < best_cost:
            best_cost = combined
            best_model = model_id

    return best_model


def make_run_record(result: dict[str, Any]) -> RunRecord:
    """Build a RunRecord from a fusion_engine result dict."""
    routing = result.get("routing", {})
    classification = result.get("classification", {})
    answers = result.get("answers", [])
    total_latency = sum(a.get("latency_s", 0.0) or 0.0 for a in answers)
    if routing.get("judge_model") and result.get("judge"):
        total_latency += float(result["judge"].get("judge_latency_s", 0.0) or 0.0)

    # Determine cost estimation method from answers
    method = _detect_estimation_method(answers, result.get("judge"))

    # Count chars for CLI heuristic transparency
    prompt = result.get("prompt", "")
    output_chars = sum(len(str(a.get("content", ""))) for a in answers)
    char_count = len(prompt) + output_chars
    token_estimate = estimate_tokens(prompt) + sum(
        estimate_tokens(str(a.get("content", ""))) for a in answers
    )

    run_id = str(uuid.uuid4())[:8]
    return RunRecord(
        run_id=run_id,
        timestamp=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        prompt=prompt,
        prompt_hash=_hash_prompt(prompt),
        complexity=classification.get("complexity", ""),
        task_type=classification.get("task_type", ""),
        category=routing.get("category", ""),
        rule_based=bool(routing.get("rule_based", False)),
        use_ensemble=bool(routing.get("use_ensemble", False)),
        panel=list(routing.get("panel", [])),
        judge_model=routing.get("judge_model", ""),
        judge_type=routing.get("judge_type", "standard"),
        answers=answers,
        final_answer=result.get("final_answer", ""),
        total_cost_usd=round(float(result.get("total_cost_usd", 0.0)), 6),
        total_latency_s=round(total_latency, 3),
        classifier_confidence=float(classification.get("confidence", 0.0)),
        escalation_recommended=bool(
            (result.get("judge") or {}).get("escalation_recommended", False)
        ),
        success=not any(a.get("error") for a in answers),
        cost_optimization=routing.get("cost_optimization", ""),
        original_judge_model=routing.get("original_judge_model", ""),
        panel_estimated_cost=float(routing.get("panel_estimated_cost", 0.0)),
        judge_estimated_cost=float(routing.get("judge_estimated_cost", 0.0)),
        cost_estimation_method=method,
        estimated_char_count=char_count,
        estimated_token_count=token_estimate,
    )


def append_run(
    result: dict[str, Any],
    path: Path | str = DEFAULT_RUN_LOG,
) -> RunRecord:
    """Append a run record to the JSONL log."""
    record = make_run_record(result)
    log_path = Path(path)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
    logger.info(
        "cost_tracker.recorded",
        run_id=record.run_id,
        cost=record.total_cost_usd,
        complexity=record.complexity,
        rule_based=record.rule_based,
    )
    return record


def load_runs(path: Path | str = DEFAULT_RUN_LOG) -> list[RunRecord]:
    """Load all run records from a JSONL file."""
    log_path = Path(path)
    if not log_path.exists():
        return []
    records: list[RunRecord] = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(RunRecord.from_dict(json.loads(line)))
            except (json.JSONDecodeError, ValueError):
                continue
    return records


def check_cost_guard(total_cost_usd: float, threshold: float = COST_WARNING_THRESHOLD) -> bool:
    """Return True if the estimated cost exceeds the warning threshold."""
    if total_cost_usd > threshold:
        logger.warning("cost_tracker.guard_exceeded", cost=total_cost_usd, threshold=threshold)
        return True
    return False


def _detect_estimation_method(answers: list[dict[str, Any]], judge: dict[str, Any] | None) -> str:
    """Determine how costs were estimated for this run.

    Returns:
        "api_usage" — costs came from real LiteLLM usage data
        "model_weight" — costs estimated from ModelWeight config
        "cli_heuristic" — costs estimated via character-count heuristic
        "zero" — costs are zero (errors or free models)
        "unknown" — cannot determine
    """
    all_answers = list(answers)
    if judge and judge.get("judge_cost_usd", 0) > 0:
        all_answers.append(judge)

    has_usage = any(a.get("usage") and a["usage"].get("prompt_tokens") for a in all_answers)
    has_via_cli = any(a.get("via") == "commandcode-cli" for a in all_answers)

    if not all_answers:
        return "zero"

    total_cost = sum(a.get("cost_usd", 0) or 0 for a in all_answers)
    if total_cost == 0:
        return "zero"

    if has_usage:
        return "api_usage"
    if has_via_cli:
        return "cli_heuristic"
    return "model_weight"


def calibrate_cost_model(
    path: str | Path = DEFAULT_RUN_LOG,
) -> dict[str, Any]:
    """Learn cost estimation calibration factors from historical runs.

    Analyzes past fusion runs to compute:
    - chars_per_token: actual ratio from runs with real usage data
    - cli_heuristic_bias: average over/under-estimation of the CLI heuristic
    - per_model_accuracy: how close ModelWeight estimates are to real costs

    Returns a dict with calibration factors that can be applied to future
    cost estimates.
    """
    runs = load_runs(path)
    if not runs:
        return {"chars_per_token": 4.0, "runs_analyzed": 0}

    # Collect stats from runs with real API usage
    api_runs: list[RunRecord] = []
    cli_runs_list: list[RunRecord] = []

    for r in runs:
        # Detect method for historical runs that lack the field
        method = r.cost_estimation_method or _detect_estimation_method(r.answers, {})
        if method == "api_usage":
            api_runs.append(r)
        elif method == "cli_heuristic":
            cli_runs_list.append(r)

    chars_per_token_samples: list[float] = []
    model_accuracy: dict[str, list[float]] = {}

    for r in api_runs:
        for a in r.answers:
            usage = a.get("usage", {})
            if not usage:
                continue
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)
            total_tokens = prompt_tokens + completion_tokens

            if total_tokens == 0:
                continue

            # Actual chars / token ratio from this run
            content_chars = len(str(a.get("content", "")))
            prompt_chars = len(r.prompt)
            total_chars = prompt_chars + content_chars

            ratio = total_chars / total_tokens
            chars_per_token_samples.append(ratio)

            # Model-specific accuracy
            model_id = a.get("model", "")
            actual_cost = float(a.get("cost_usd", 0.0) or 0)
            if actual_cost > 0 and model_id:
                # What would the ModelWeight-based estimate be?
                weight = get_model_weight(model_id)
                if weight.cost_per_1k_in or weight.cost_per_1k_out:
                    estimated = (prompt_tokens / 1000.0) * weight.cost_per_1k_in + (
                        completion_tokens / 1000.0
                    ) * weight.cost_per_1k_out
                    if estimated > 0:
                        model_accuracy.setdefault(model_id, []).append(actual_cost / estimated)

    # CLI heuristic comparison
    cli_ratios: list[float] = []
    for r in cli_runs_list:
        for a in r.answers:
            content = str(a.get("content", ""))
            if not content or a.get("error"):
                continue
            prompt_chars = len(r.prompt)
            output_chars = len(content)
            # What chars/4 heuristic would estimate
            heuristic_tokens = max(1, (prompt_chars + output_chars) // 4)
            if heuristic_tokens > 0 and a.get("model"):
                model_id = str(a["model"])
                weight = get_model_weight(model_id)
                if weight.cost_per_1k_in or weight.cost_per_1k_out:
                    estimated = (heuristic_tokens / 1000.0) * (
                        weight.cost_per_1k_in + weight.cost_per_1k_out
                    )
                    actual = float(a.get("cost_usd", 0.0) or 0)
                    if estimated > 0 and actual > 0:
                        cli_ratios.append(actual / estimated)

    # Compute aggregates
    avg_chars_per_token = (
        round(sum(chars_per_token_samples) / len(chars_per_token_samples), 2)
        if chars_per_token_samples
        else 4.0
    )

    cli_bias = round(sum(cli_ratios) / len(cli_ratios), 3) if cli_ratios else 1.0

    model_stats = {}
    for mid, ratios in model_accuracy.items():
        short_name = mid.split("/")[-1] if "/" in mid else mid
        model_stats[short_name] = {
            "model_id": mid,
            "samples": len(ratios),
            "avg_ratio": round(sum(ratios) / len(ratios), 3),
            "range": (round(min(ratios), 3), round(max(ratios), 3)),
        }

    return {
        "runs_analyzed": len(runs),
        "api_runs": len(api_runs),
        "cli_runs": len(cli_runs_list),
        "chars_per_token": avg_chars_per_token,
        "chars_per_token_samples": len(chars_per_token_samples),
        "cli_heuristic_bias": cli_bias,
        "cli_bias_samples": len(cli_ratios),
        "cli_bias_interpretation": (
            f"CLI heuristic {'overestimates' if cli_bias < 1.0 else 'underestimates'} "
            f"by factor {1 / cli_bias:.1f}x"
            if cli_bias > 0
            else "no CLI data"
        ),
        "per_model_accuracy": model_stats,
    }


def compute_stats(runs: list[RunRecord]) -> dict[str, Any]:
    """Compute aggregate stats over a list of run records."""
    if not runs:
        return {"count": 0}
    total_cost = sum(r.total_cost_usd for r in runs)
    total_latency = sum(r.total_latency_s for r in runs)
    count = len(runs)
    rule_based_count = sum(1 for r in runs if r.rule_based)
    ensemble_count = sum(1 for r in runs if r.use_ensemble)
    success_count = sum(1 for r in runs if r.success)

    by_category: dict[str, list[RunRecord]] = {}
    by_complexity: dict[str, list[RunRecord]] = {}
    for r in runs:
        by_category.setdefault(r.category, []).append(r)
        by_complexity.setdefault(r.complexity, []).append(r)

    def _bucket_stats(bucket: list[RunRecord]) -> dict[str, Any]:
        if not bucket:
            return {"count": 0}
        return {
            "count": len(bucket),
            "avg_cost_usd": round(sum(r.total_cost_usd for r in bucket) / len(bucket), 6),
            "avg_latency_s": round(sum(r.total_latency_s for r in bucket) / len(bucket), 3),
            "rule_based_rate": round(sum(1 for r in bucket if r.rule_based) / len(bucket), 2),
            "ensemble_rate": round(sum(1 for r in bucket if r.use_ensemble) / len(bucket), 2),
            "success_rate": round(sum(1 for r in bucket if r.success) / len(bucket), 2),
        }

    return {
        "count": count,
        "total_cost_usd": round(total_cost, 6),
        "avg_cost_usd": round(total_cost / count, 6),
        "avg_latency_s": round(total_latency / count, 3),
        "rule_based_rate": round(rule_based_count / count, 2),
        "ensemble_rate": round(ensemble_count / count, 2),
        "success_rate": round(success_count / count, 2),
        "by_category": {k: _bucket_stats(v) for k, v in sorted(by_category.items())},
        "by_complexity": {k: _bucket_stats(v) for k, v in sorted(by_complexity.items())},
    }


# ---------------------------------------------------------------------------
# Slice 16: Feedback Loop
# ---------------------------------------------------------------------------


def append_feedback(
    record: dict[str, Any],
    path: Path | str = DEFAULT_FEEDBACK_LOG,
) -> RunFeedback:
    """Append a feedback record to the JSONL feedback log.

    Args:
        record: Dict with feedback_id, run_id, score, comments, timestamp.
        path: Path to the feedback JSONL file.

    Returns:
        RunFeedback dataclass instance.
    """
    feedback = RunFeedback.from_dict(record)
    log_path = Path(path)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(feedback.to_dict(), ensure_ascii=False) + "\n")
    logger.info(
        "feedback.recorded",
        feedback_id=feedback.feedback_id,
        run_id=feedback.run_id,
        score=feedback.score,
    )
    return feedback


def load_feedback(path: Path | str = DEFAULT_FEEDBACK_LOG) -> list[RunFeedback]:
    """Load all feedback records from a JSONL file."""
    log_path = Path(path)
    if not log_path.exists():
        return []
    records: list[RunFeedback] = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(RunFeedback.from_dict(json.loads(line)))
            except (json.JSONDecodeError, ValueError):
                continue
    return records


def compute_feedback_stats(
    feedback_path: Path | str = DEFAULT_FEEDBACK_LOG,
    runs_path: Path | str = DEFAULT_RUN_LOG,
) -> dict[str, Any]:
    """Compute aggregate feedback statistics.

    Links feedback records to run records (by run_id) to enrich
    stats with complexity, category, and cost context.

    Returns:
        Dict with overall stats and per-category/per-complexity breakdowns.
    """
    feedback_list = load_feedback(feedback_path)
    if not feedback_list:
        return {"total_feedback": 0}

    # Build run lookup by run_id for enrichment
    runs = load_runs(runs_path)
    runs_by_id: dict[str, RunRecord] = {r.run_id: r for r in runs}

    scores: list[int] = []
    by_category: dict[str, list[int]] = {}
    by_complexity: dict[str, list[int]] = {}
    by_run_id: dict[str, list[int]] = {}

    for fb in feedback_list:
        scores.append(fb.score)
        run = runs_by_id.get(fb.run_id)
        category = run.category if run else "unknown"
        complexity = run.complexity if run else "unknown"
        by_category.setdefault(category, []).append(fb.score)
        by_complexity.setdefault(complexity, []).append(fb.score)
        by_run_id.setdefault(fb.run_id, []).append(fb.score)

    def _avg(s: list[int]) -> float:
        return round(sum(s) / len(s), 2) if s else 0.0

    return {
        "total_feedback": len(feedback_list),
        "avg_score": _avg(scores),
        "min_score": min(scores) if scores else 0,
        "max_score": max(scores) if scores else 0,
        "score_distribution": {str(i): scores.count(i) for i in range(1, 6)},
        "by_category": {
            k: {"count": len(v), "avg_score": _avg(v)} for k, v in sorted(by_category.items())
        },
        "by_complexity": {
            k: {"count": len(v), "avg_score": _avg(v)} for k, v in sorted(by_complexity.items())
        },
        "unique_runs_with_feedback": len(by_run_id),
    }
