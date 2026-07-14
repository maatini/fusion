"""Prompt classifier service. Vertical slice 2 deliverable."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog

from fusion.core.config import (
    Complexity,
    CostBudget,
    get_quick_complexity,
    get_quick_cost_budget,
    get_quick_task_type,
    get_supported_task_types,
)
from fusion.core.llm import call_model
from fusion.core.utils.json_helpers import extract_json_raw

logger = structlog.get_logger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
CLASSIFIER_PROMPT_PATH = _PROJECT_ROOT / "prompts" / "classifier_prompt.txt"


def _load_classifier_prompt() -> str:
    return CLASSIFIER_PROMPT_PATH.read_text(encoding="utf-8")


class ClassificationResult:
    def __init__(self, data: dict[str, Any]) -> None:
        self.complexity: Complexity = data.get("complexity", "mittel")
        raw_task_type = data.get("task_type", "other")
        self.task_type: str = (
            raw_task_type if raw_task_type in get_supported_task_types() else "other"
        )
        self.reasoning_depth: str = data.get("reasoning_depth", "medium")
        self.needs_tools: bool = bool(data.get("needs_tools", False))
        self.risk_level: str = data.get("risk_level", "low")
        self.confidence: float = float(data.get("confidence", 0.6))
        raw_budget = data.get("cost_budget", "balanced")
        self.cost_budget: CostBudget = (
            raw_budget if raw_budget in ("low", "balanced", "high") else "balanced"
        )
        self.classification_source: str = data.get("classification_source", "llm")
        self.raw = data

    def to_dict(self) -> dict[str, Any]:
        return {
            "complexity": self.complexity,
            "task_type": self.task_type,
            "reasoning_depth": self.reasoning_depth,
            "needs_tools": self.needs_tools,
            "risk_level": self.risk_level,
            "confidence": self.confidence,
            "cost_budget": self.cost_budget,
            "classification_source": self.classification_source,
        }


def rule_based_classification(prompt: str, complexity: Complexity) -> ClassificationResult:
    """Build a ClassificationResult from rule pre-filter (zero LLM cost)."""
    task_type = get_quick_task_type(prompt, complexity)
    risk_level = "high" if complexity == "komplex" and task_type == "architecture" else "low"
    reasoning_depth = (
        "high" if complexity == "komplex" else "low" if complexity == "einfach" else "medium"
    )
    p_lower = prompt.lower()
    return ClassificationResult(
        {
            "complexity": complexity,
            "task_type": task_type,
            "reasoning_depth": reasoning_depth,
            "needs_tools": task_type == "architecture" and "agent" in p_lower,
            "risk_level": risk_level,
            "confidence": 0.92,
            "cost_budget": get_quick_cost_budget(task_type, complexity),
            "classification_source": "rule",
        }
    )


async def classify_with_prefilter(prompt: str, model: str | None = None) -> ClassificationResult:
    """Run rule pre-filter first; only call classifier LLM when rules are inconclusive."""
    quick = get_quick_complexity(prompt)
    if quick is not None:
        logger.info(
            "classifier.prefilter_hit",
            complexity=quick,
            task_type=get_quick_task_type(prompt, quick),
        )
        return rule_based_classification(prompt, quick)
    return await classify(prompt, model=model)


async def classify(prompt: str, model: str | None = None) -> ClassificationResult:
    """Classify a user prompt. Falls back to 'mittel' on any error."""
    model = model or "commandcode/deepseek/deepseek-v4-flash"  # cheap & fast classifier
    template = _load_classifier_prompt()
    full_prompt = template.replace("{{QUESTION}}", prompt)

    result = await call_model(
        model=model,
        messages=[{"role": "user", "content": full_prompt}],
        temperature=0.2,
        max_tokens=400,
    )

    if result.get("error"):
        logger.warning("classifier.error_fallback", error=result.get("error_message"))
        return ClassificationResult(
            {
                "complexity": "einfach",
                "task_type": "other",
                "confidence": 0.3,
                "cost_budget": "balanced",
            }
        )

    try:
        parsed = extract_json_raw(result["content"])
        if not isinstance(parsed, dict):
            parsed = {"task_type": "other"}
        parsed.setdefault("classification_source", "llm")
        return ClassificationResult(parsed)
    except Exception as exc:
        logger.warning("classifier.parse_failed", content=result["content"][:200], error=str(exc))
        return ClassificationResult(
            {
                "complexity": "einfach",
                "task_type": "other",
                "confidence": 0.4,
                "cost_budget": "balanced",
            }
        )
