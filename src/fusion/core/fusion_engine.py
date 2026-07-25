"""Core Fusion Engine with category-specific ensembles and hybrid judge.

Current state: full routing with category-specific panels, risk-aware judge selection.
Weighted judge synthesis (Slice 4) calls the judge model with candidate answers.
Slice 5 additions: run logging, cost guard, and graceful JSON fallback.
"""

from __future__ import annotations

from typing import Any

import structlog

from fusion.core.classifier import (
    ClassificationResult,
    classify,
    classify_with_prefilter,
    rule_based_classification,
)
from fusion.core.config import (
    Complexity,
    get_model_weight,
    get_quick_complexity,
    get_quick_task_type,
    get_routing,
    load_judge_template,
    load_self_critique_template,
)
from fusion.core.llm import call_many, call_model
from fusion.core.models import CostEstimate, FusionResult, RoutingInfo
from fusion.core.utils.cost_tracker import (
    append_run,
    check_cost_guard,
    estimate_judge_cost,
    estimate_panel_cost,
)
from fusion.core.utils.json_helpers import extract_json_raw

logger = structlog.get_logger(__name__)


def _classification_to_dict(classification: ClassificationResult) -> dict[str, Any]:
    """Serialize classification; tolerate incomplete test mocks for to_dict()."""
    raw = classification.to_dict()
    if isinstance(raw, dict):
        return raw
    return {
        "complexity": getattr(classification, "complexity", "mittel"),
        "task_type": getattr(classification, "task_type", "other"),
        "reasoning_depth": getattr(classification, "reasoning_depth", "medium"),
        "needs_tools": bool(getattr(classification, "needs_tools", False)),
        "risk_level": getattr(classification, "risk_level", "low"),
        "confidence": float(getattr(classification, "confidence", 0.6)),
        "cost_budget": getattr(classification, "cost_budget", "balanced"),
        "classification_source": getattr(classification, "classification_source", "llm"),
    }


_JUDGE_SCHEMA_KEYS = {
    "analysis",
    "final_answer",
    "confidence_score",
    "escalation_recommended",
    "premium_judge_needed",
    "used_models",
    "potential_savings_note",
    "worker_confidences",
}

_CRITIQUE_SCHEMA_KEYS = {"critique", "final_answer", "confidence_score"}


def _build_judge_prompt(
    question: str,
    candidates: list[dict[str, Any]],
    category: str,
    judge_type: str,
    risk_level: str = "low",
) -> str:
    """Build the weighted judge prompt from template and candidates."""
    template = load_judge_template()

    candidate_blocks = []
    for c in candidates:
        model = c.get("model", "unknown")
        weight = get_model_weight(model, category).weight
        content = c.get("content", "")
        block = f"--- CANDIDATE (model={model}, weight={weight}) ---\n{content}"
        candidate_blocks.append(block)

    candidates_text = "\n\n".join(candidate_blocks)

    prompt = template.replace("{{QUESTION}}", question)
    prompt = prompt.replace("{{CATEGORY}}", category)
    prompt = prompt.replace("{{RISK_LEVEL}}", risk_level)
    prompt = prompt.replace("{{PREMIUM_JUDGE}}", str(judge_type == "premium").lower())
    # Replace the block between markers with the actual candidates
    start_marker = "{{#CANDIDATES}}"
    end_marker = "{{/CANDIDATES}}"
    start_idx = prompt.find(start_marker)
    end_idx = prompt.find(end_marker)
    if start_idx != -1 and end_idx != -1:
        prefix = prompt[:start_idx]
        suffix = prompt[end_idx + len(end_marker) :]
        prompt = prefix + candidates_text + suffix
    else:
        # Fallback: simple replacement for backwards compatibility
        prompt = prompt.replace(start_marker, "")
        prompt = prompt.replace(end_marker, candidates_text)

    return prompt


def _build_critique_prompt(
    question: str,
    draft: str,
    category: str,
    primary_model: str,
) -> str:
    """Build the self-critique prompt from template and draft answer."""
    template = load_self_critique_template()
    prompt = template.replace("{{QUESTION}}", question)
    prompt = prompt.replace("{{CATEGORY}}", category)
    prompt = prompt.replace("{{DRAFT}}", draft)
    prompt = prompt.replace("{{PRIMARY_MODEL}}", primary_model)
    return prompt


async def run_fusion(
    prompt: str,
    force_complexity: str | None = None,
) -> dict[str, Any]:
    """Main entry point. Returns rich result with classification, routing, answer(s), cost, etc."""
    if force_complexity:
        classification = await classify(prompt)
        classification.complexity = force_complexity  # type: ignore
        routing_prompt: str | None = None
    else:
        classification = await classify_with_prefilter(prompt)
        routing_prompt = prompt

    decision = get_routing(
        classification.complexity,
        classification.task_type,
        prompt=routing_prompt,
        risk_level=classification.risk_level,
        confidence=classification.confidence,
        cost_budget=classification.cost_budget,
    )

    logger.info(
        "fusion.route",
        complexity=decision.complexity,
        task_type=decision.task_type,
        category=decision.category,
        ensemble=decision.use_ensemble,
        self_critique=decision.use_self_critique,
        panel=decision.panel,
        critique_model=decision.critique_model,
        judge_model=decision.judge_model,
        judge_type=decision.judge_type,
        rule_based=decision.rule_based,
        cost_budget=decision.cost_budget,
        cost_optimization=decision.cost_optimization,
        panel_estimated_cost=decision.panel_estimated_cost,
        judge_estimated_cost=decision.judge_estimated_cost,
        original_judge_model=decision.original_judge_model,
    )

    critique_info: dict[str, Any] | None = None

    if decision.use_self_critique:
        primary_result = await call_model(
            model=decision.primary_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )
        answers = [primary_result]
        draft = primary_result.get("content", "")
        critique_prompt = _build_critique_prompt(
            question=prompt,
            draft=draft,
            category=decision.category,
            primary_model=decision.primary_model,
        )
        try:
            critique_result = await call_model(
                model=decision.critique_model,
                messages=[{"role": "user", "content": critique_prompt}],
                temperature=0.2,
                max_tokens=2000,
            )
            if critique_result.get("error"):
                logger.warning(
                    "fusion.critique_error",
                    error=critique_result.get("error_message"),
                )
                final_answer = draft or "[No valid answer]"
                critique_info = {"error": critique_result.get("error_message")}
            else:
                parsed = _extract_critique_json(critique_result.get("content", ""))
                final_answer = parsed.get("final_answer") or draft or "[No valid answer]"
                critique_info = {
                    "critique": parsed.get("critique", ""),
                    "confidence_score": parsed.get("confidence_score", 0.0),
                    "critique_model": decision.critique_model,
                    "primary_model": decision.primary_model,
                    "critique_cost_usd": critique_result.get("cost_usd", 0.0),
                    "critique_latency_s": critique_result.get("latency_s", 0.0),
                }
        except Exception as exc:
            logger.error("fusion.critique_exception", error=str(exc))
            final_answer = draft or "[No valid answer]"
            critique_info = {"error": str(exc)}

        total_cost = primary_result["cost_usd"] + (
            critique_info.get("critique_cost_usd", 0.0) if critique_info else 0.0
        )
        judge_info = None
    elif not decision.use_ensemble:
        result = await call_model(
            model=decision.primary_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )
        total_cost = result["cost_usd"]
        answers = [result]
        final_answer = result.get("content", "")
        judge_info = None
    else:
        calls = [
            {"model": m, "messages": [{"role": "user", "content": prompt}]} for m in decision.panel
        ]
        answers = await call_many(calls)

        judge_prompt = _build_judge_prompt(
            question=prompt,
            candidates=answers,
            category=decision.category,
            judge_type=decision.judge_type,
            risk_level=decision.risk_level,
        )

        try:
            judge_result = await call_model(
                model=decision.judge_model,
                messages=[{"role": "user", "content": judge_prompt}],
                temperature=0.2,
                max_tokens=2000,
            )

            if judge_result.get("error"):
                logger.warning("fusion.judge_error", error=judge_result.get("error_message"))
                final_answer = _fallback_answer(answers)
                judge_info = {"error": judge_result.get("error_message")}
            else:
                parsed = _extract_judge_json(judge_result.get("content", ""))
                final_answer = parsed.get("final_answer", _fallback_answer(answers))
                judge_info = {
                    "analysis": parsed.get("analysis", ""),
                    "confidence_score": parsed.get("confidence_score", 0.0),
                    "escalation_recommended": parsed.get("escalation_recommended", False),
                    "premium_judge_needed": parsed.get("premium_judge_needed", False),
                    "used_models": parsed.get("used_models", []),
                    "potential_savings_note": parsed.get("potential_savings_note", ""),
                    "worker_confidences": parsed.get("worker_confidences", {}),
                    "judge_model": decision.judge_model,
                    "judge_type": decision.judge_type,
                    "judge_cost_usd": judge_result.get("cost_usd", 0.0),
                    "judge_latency_s": judge_result.get("latency_s", 0.0),
                }
        except Exception as exc:
            logger.error("fusion.judge_exception", error=str(exc))
            final_answer = _fallback_answer(answers)
            judge_info = {"error": str(exc)}

        total_cost = sum(a["cost_usd"] for a in answers) + (
            judge_info.get("judge_cost_usd", 0.0) if judge_info else 0.0
        )

    guard_exceeded = check_cost_guard(total_cost)
    if judge_info is None:
        judge_info = {}
    if guard_exceeded:
        judge_info["cost_guard_exceeded"] = True
        judge_info["cost_guard_threshold"] = 0.05

    logger.info(
        "fusion.cost",
        estimated_panel=decision.panel_estimated_cost if decision.use_ensemble else 0.0,
        estimated_judge=decision.judge_estimated_cost if decision.use_ensemble else 0.0,
        estimated_total=round(
            (decision.panel_estimated_cost + decision.judge_estimated_cost)
            if decision.use_ensemble
            else 0.0,
            6,
        ),
        actual_total=round(total_cost, 6),
        optimization=decision.cost_optimization or "",
        use_ensemble=decision.use_ensemble,
        classification_source=classification.classification_source,
    )

    fusion_result = FusionResult.from_engine(
        prompt=prompt,
        final_answer=final_answer if isinstance(final_answer, str) else str(final_answer),
        total_cost_usd=round(total_cost, 6),
        classification=_classification_to_dict(classification),
        routing={
            "use_ensemble": decision.use_ensemble,
            "use_self_critique": decision.use_self_critique,
            "primary_model": decision.primary_model,
            "critique_model": decision.critique_model,
            "panel": decision.panel,
            "category": decision.category,
            "judge_model": decision.judge_model,
            "judge_type": decision.judge_type,
            "rule_based": decision.rule_based,
            "cost_budget": decision.cost_budget,
            "cost_optimization": decision.cost_optimization,
            "original_judge_model": decision.original_judge_model,
            "panel_estimated_cost": decision.panel_estimated_cost,
            "judge_estimated_cost": decision.judge_estimated_cost,
        },
        answers=answers,
        judge=judge_info,
        critique=critique_info,
    )
    result = fusion_result.to_dict()

    append_run(result)
    return result


async def estimate_run(
    prompt: str,
    *,
    use_classifier: bool = False,
    force_complexity: str | None = None,
) -> dict[str, Any]:
    """Estimate routing path and USD cost without generating an answer.

    By default uses only the rule pre-filter + heuristics (zero LLM calls).
    With ``use_classifier=True``, runs the cheap classifier when pre-filter misses.

    Returns a plain dict (``CostEstimate.to_dict()``).
    """
    classification: ClassificationResult
    zero_llm = True
    notes = ""

    if force_complexity is not None:
        complexity: Complexity = force_complexity  # type: ignore[assignment]
        if use_classifier:
            classification = await classify(prompt)
            classification.complexity = complexity
            zero_llm = False
            notes = "forced complexity + classifier"
        else:
            classification = rule_based_classification(prompt, complexity)
            notes = "forced complexity (rule/heuristic classification)"
    elif use_classifier:
        classification = await classify_with_prefilter(prompt)
        zero_llm = classification.classification_source == "rule"
        notes = (
            "pre-filter hit (no classifier LLM)" if zero_llm else "classifier LLM used for estimate"
        )
    else:
        quick = get_quick_complexity(prompt)
        if quick is not None:
            classification = rule_based_classification(prompt, quick)
            notes = "pre-filter hit — zero LLM"
        else:
            # Heuristic without LLM: assume mittel + inferred task type
            task = get_quick_task_type(prompt, "mittel")
            classification = ClassificationResult(
                {
                    "complexity": "mittel",
                    "task_type": task,
                    "reasoning_depth": "medium",
                    "needs_tools": False,
                    "risk_level": "low",
                    "confidence": 0.5,
                    "cost_budget": "balanced",
                    "classification_source": "estimate_heuristic",
                }
            )
            notes = "no pre-filter hit — heuristic mittel (use --classify for LLM)"

    decision = get_routing(
        classification.complexity,
        classification.task_type,
        prompt=prompt,
        risk_level=classification.risk_level,
        confidence=classification.confidence,
        cost_budget=classification.cost_budget,
    )

    panel_cost = 0.0
    judge_cost = 0.0
    critique_cost = 0.0

    if decision.use_ensemble:
        panel_cost = decision.panel_estimated_cost or estimate_panel_cost(
            decision.panel, prompt, expected_output_tokens=800
        )
        if decision.judge_model:
            judge_cost = decision.judge_estimated_cost or estimate_judge_cost(
                judge_model=decision.judge_model,
                judge_template=load_judge_template(),
                question=prompt,
                candidate_count=len(decision.panel),
            )
    elif decision.use_self_critique:
        panel_cost = estimate_panel_cost(
            [decision.primary_model], prompt, expected_output_tokens=800
        )
        if decision.critique_model:
            critique_cost = estimate_panel_cost(
                [decision.critique_model], prompt, expected_output_tokens=400
            )
    else:
        panel_cost = estimate_panel_cost(
            [decision.primary_model], prompt, expected_output_tokens=500
        )

    estimated_total = round(panel_cost + judge_cost + critique_cost, 6)

    estimate = CostEstimate(
        prompt=prompt,
        classification=classification.to_dict(),
        routing=RoutingInfo(
            use_ensemble=decision.use_ensemble,
            use_self_critique=decision.use_self_critique,
            primary_model=decision.primary_model,
            critique_model=decision.critique_model,
            panel=list(decision.panel),
            category=decision.category,
            judge_model=decision.judge_model,
            judge_type=decision.judge_type,
            rule_based=decision.rule_based,
            cost_budget=decision.cost_budget,
            cost_optimization=decision.cost_optimization,
            original_judge_model=decision.original_judge_model,
            panel_estimated_cost=panel_cost,
            judge_estimated_cost=judge_cost,
        ),
        estimated_cost_usd=estimated_total,
        estimated_panel_cost_usd=round(panel_cost, 6),
        estimated_judge_cost_usd=round(judge_cost, 6),
        estimated_critique_cost_usd=round(critique_cost, 6),
        path=decision.complexity,
        zero_llm_estimate=zero_llm,
        notes=notes,
    )
    return estimate.to_dict()


def _fallback_answer(answers: list[dict[str, Any]]) -> str:
    """Pick the first non-error answer as fallback."""
    for a in answers:
        if not a.get("error") and a.get("content"):
            return str(a["content"])
    return "[No valid answer from any model]"


def _extract_critique_json(text: str) -> dict[str, Any]:
    """Robust JSON extraction from self-critique output."""
    _defaults: dict[str, Any] = {
        "critique": "",
        "final_answer": "",
        "confidence_score": 0.0,
    }
    try:
        result = extract_json_raw(text)
        if isinstance(result, dict):
            return {k: result.get(k, _defaults.get(k)) for k in _CRITIQUE_SCHEMA_KEYS}
        return {"final_answer": str(result)}
    except Exception:
        return {}


def _extract_judge_json(text: str) -> dict[str, Any]:
    """Robust JSON extraction from judge output. Returns safe dict on failure."""
    _defaults: dict[str, Any] = {
        "analysis": "",
        "final_answer": "",
        "confidence_score": 0.0,
        "escalation_recommended": False,
        "premium_judge_needed": False,
        "used_models": [],
        "potential_savings_note": "",
        "worker_confidences": {},
    }
    try:
        result = extract_json_raw(text)
        if isinstance(result, dict):
            return {k: result.get(k, _defaults.get(k)) for k in _JUDGE_SCHEMA_KEYS}
        return {"final_answer": str(result)}
    except Exception:
        return {}
