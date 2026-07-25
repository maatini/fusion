"""Typed Fusion result models (Slice 23 / P1).

``run_fusion`` still returns a plain ``dict`` for backward compatibility;
build and validate via ``FusionResult`` then call ``.to_dict()``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RoutingInfo(BaseModel):
    """Routing decision snapshot embedded in a fusion result."""

    model_config = ConfigDict(extra="allow")

    use_ensemble: bool = False
    use_self_critique: bool = False
    primary_model: str = ""
    critique_model: str = ""
    panel: list[str] = Field(default_factory=list)
    category: str = "other"
    judge_model: str = ""
    judge_type: str = "standard"
    rule_based: bool = False
    cost_budget: str = "balanced"
    cost_optimization: str = ""
    original_judge_model: str = ""
    panel_estimated_cost: float = 0.0
    judge_estimated_cost: float = 0.0


class FusionResult(BaseModel):
    """Structured outcome of a full fusion run.

    Use ``FusionResult.from_engine_parts(...)`` or construct from a dict via
    ``FusionResult.model_validate(data)``. Convert back with ``to_dict()``.
    """

    model_config = ConfigDict(extra="allow")

    prompt: str = ""
    final_answer: str = ""
    total_cost_usd: float = 0.0
    classification: dict[str, Any] = Field(default_factory=dict)
    routing: RoutingInfo = Field(default_factory=RoutingInfo)
    answers: list[dict[str, Any]] = Field(default_factory=list)
    judge: dict[str, Any] | None = None
    critique: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Plain dict for logging, JSONL, and legacy call sites."""
        return self.model_dump()

    @classmethod
    def from_engine(
        cls,
        *,
        prompt: str,
        final_answer: str,
        total_cost_usd: float,
        classification: dict[str, Any],
        routing: dict[str, Any],
        answers: list[dict[str, Any]],
        judge: dict[str, Any] | None,
        critique: dict[str, Any] | None,
    ) -> FusionResult:
        """Build a validated result from engine components."""
        return cls(
            prompt=prompt,
            final_answer=final_answer,
            total_cost_usd=total_cost_usd,
            classification=classification,
            routing=RoutingInfo.model_validate(routing),
            answers=answers,
            judge=judge,
            critique=critique,
        )


class CostEstimate(BaseModel):
    """Pre-execution cost / routing estimate (no answer generation)."""

    model_config = ConfigDict(extra="allow")

    prompt: str
    classification: dict[str, Any]
    routing: RoutingInfo
    estimated_cost_usd: float
    estimated_panel_cost_usd: float = 0.0
    estimated_judge_cost_usd: float = 0.0
    estimated_critique_cost_usd: float = 0.0
    path: str = ""  # einfach | mittel | komplex (effective)
    zero_llm_estimate: bool = True
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()
