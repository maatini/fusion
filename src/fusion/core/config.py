"""Central configuration, model registry, task panels and weights for Fusion.

Kategorie-spezifische Ensembles (5 categories, 2 cost tiers) + hybrider Judge.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

COMMANDCODE_PROVIDER_API_BASE = "https://api.commandcode.ai/provider/v1"
_LEGACY_COMMANDCODE_API_BASES = frozenset(
    {
        "https://api.commandcode.ai/v1",
        "https://api.commandcode.ai",
    }
)


def normalize_commandcode_api_base(base: str | None) -> str:
    """Map legacy /v1 docs URLs to the hosted Provider API base."""
    if not base:
        return COMMANDCODE_PROVIDER_API_BASE
    normalized = base.rstrip("/")
    if normalized in _LEGACY_COMMANDCODE_API_BASES:
        return COMMANDCODE_PROVIDER_API_BASE
    return normalized


def canonical_model(model: str) -> str:
    """Normalize legacy or short commandcode model names to canonical form.

    Fixes the main cause of broken single_oracle baselines (0-cost, tiny answers).
    """
    if not model or not isinstance(model, str):
        return model
    if not model.startswith("commandcode/"):
        return model

    # Direct legacy mappings (common in old reports / examples)
    legacy = {
        "commandcode/deepseek-v4-pro": "commandcode/deepseek/deepseek-v4-pro",
        "commandcode/deepseek-v4-flash": "commandcode/deepseek/deepseek-v4-flash",
    }
    if model in legacy:
        return legacy[model]

    # Fix incomplete sub-path forms like commandcode/deepseek-v4-pro → full
    if model == "commandcode/deepseek-v4-pro":
        return "commandcode/deepseek/deepseek-v4-pro"
    if model == "commandcode/deepseek-v4-flash":
        return "commandcode/deepseek/deepseek-v4-flash"

    # Generic fix for common short deepseek forms
    if "commandcode/deepseek-v4-pro" in model:
        model = model.replace("commandcode/deepseek-v4-pro", "commandcode/deepseek/deepseek-v4-pro")
    if "commandcode/deepseek-v4-flash" in model:
        model = model.replace(
            "commandcode/deepseek-v4-flash", "commandcode/deepseek/deepseek-v4-flash"
        )

    return model


# Complexity levels (used by classifier + pure routing)
Complexity = Literal["einfach", "mittel", "komplex"]

# 5 Kategorien (legacy 8-category names map via TASK_TYPE_ALIASES)
Category = Literal["coding", "reasoning", "architecture", "batch", "other"]

# Judge-Typ
JudgeType = Literal["standard", "premium"]


# Cost budget levels
CostBudget = Literal["low", "balanced", "high"]


class Settings(BaseSettings):
    """Environment-driven settings. Load from .env or process env."""

    model_config = SettingsConfigDict(
        env_file=None,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    commandcode_api_key: str | None = None
    commandcode_api_base: str | None = COMMANDCODE_PROVIDER_API_BASE

    @field_validator("commandcode_api_base", mode="before")
    @classmethod
    def _normalize_commandcode_api_base(cls, value: object) -> str | None:
        if value is None:
            return None
        return normalize_commandcode_api_base(str(value))

    openrouter_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None

    log_level: str = "INFO"

    # Best cheap/fast default
    default_cheap_model: str = "commandcode/deepseek/deepseek-v4-flash"
    # Best strong default
    default_strong_model: str = "commandcode/deepseek/deepseek-v4-pro"

    # Judge models
    default_judge_model: str = "commandcode/Qwen/Qwen3.7-Max"
    premium_judge_model: str = "openrouter/anthropic/claude-opus-4-8"

    # Cost budget configuration
    default_cost_budget: str = "balanced"
    category_cost_budgets: dict[str, str] = {}  # e.g. {"batch": "low"}

    litellm_master_key: str | None = None


settings = Settings()

# Prompt template paths (shared with fusion_engine.py)
_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
_JUDGE_PROMPT_PATH = _PROJECT_ROOT / "prompts" / "judge_weighted_prompt.txt"
_SELF_CRITIQUE_PROMPT_PATH = _PROJECT_ROOT / "prompts" / "self_critique_prompt.txt"


def load_judge_template() -> str:
    """Load the judge prompt template from disk."""
    return _JUDGE_PROMPT_PATH.read_text(encoding="utf-8")


def load_self_critique_template() -> str:
    """Load the self-critique prompt template from disk."""
    return _SELF_CRITIQUE_PROMPT_PATH.read_text(encoding="utf-8")


# --- Model weight configuration ---
@dataclass
class ModelWeight:
    model_id: str
    weight: float
    cost_per_1k_in: float = 0.0
    cost_per_1k_out: float = 0.0
    notes: str = ""


DEFAULT_WEIGHTS: dict[str, ModelWeight] = {
    # === DeepSeek (best overall price/performance + cheap cache) ===
    "commandcode/deepseek/deepseek-v4-pro": ModelWeight(
        model_id="commandcode/deepseek/deepseek-v4-pro",
        weight=1.9,
        cost_per_1k_in=0.0006,
        cost_per_1k_out=0.0018,
        notes="Primary workhorse — coding/math/reasoning + excellent cache. Best price/perf.",
    ),
    "commandcode/deepseek/deepseek-v4-flash": ModelWeight(
        model_id="commandcode/deepseek/deepseek-v4-flash",
        weight=0.65,
        cost_per_1k_in=0.00008,
        cost_per_1k_out=0.00035,
        notes="Fast, cheap default for high-volume and simple tasks.",
    ),
    # === Qwen 3.7 (strongest for agentic + complex architecture) ===
    "commandcode/Qwen/Qwen3.7-Max": ModelWeight(
        model_id="commandcode/Qwen/Qwen3.7-Max",
        weight=1.85,
        cost_per_1k_in=0.0012,
        cost_per_1k_out=0.0035,
        notes="Frontier for long-horizon agentic + complex architecture.",
    ),
    # === Kimi (long-horizon coding + large context) ===
    "commandcode/moonshotai/Kimi-K2.7-Code": ModelWeight(
        model_id="commandcode/moonshotai/Kimi-K2.7-Code",
        weight=1.55,
        cost_per_1k_in=0.0009,
        cost_per_1k_out=0.0028,
        notes="Excellent long-horizon coding with vision. Top for large context.",
    ),
    # === GLM-5.1 (best bilingual CN/EN + low hallucination) ===
    "commandcode/zai-org/GLM-5.1": ModelWeight(
        model_id="commandcode/zai-org/GLM-5.1",
        weight=1.5,
        cost_per_1k_in=0.0007,
        cost_per_1k_out=0.0021,
        notes="Best bilingual (CN-EN) + low hallucination. Strong for architecture + agentic.",
    ),
    # === MiniMax (excellent general + coding P/L) ===
    "commandcode/MiniMaxAI/MiniMax-M3": ModelWeight(
        model_id="commandcode/MiniMaxAI/MiniMax-M3",
        weight=1.45,
        cost_per_1k_in=0.00065,
        cost_per_1k_out=0.0020,
        notes="Frontier coding + native multimodality. Not in active panels.",
    ),
    # === MiMo (strong agentic + coding at low cost + good cache) ===
    "commandcode/xiaomi/mimo-v2.5-pro": ModelWeight(
        model_id="commandcode/xiaomi/mimo-v2.5-pro",
        weight=1.4,
        cost_per_1k_in=0.0006,
        cost_per_1k_out=0.0019,
        notes="High-capability long-context agentic coding at very attractive cost + cache.",
    ),
    # === Nemotron (high throughput + instruction following) ===
    "commandcode/nvidia/nemotron-3-ultra-550b-a55b": ModelWeight(
        model_id="commandcode/nvidia/nemotron-3-ultra-550b-a55b",
        weight=1.6,
        cost_per_1k_in=0.0010,
        cost_per_1k_out=0.0030,
        notes="High throughput + strong instruction following. Good for agentic/research.",
    ),
    # === Step (best speed-to-quality for volume) ===
    "commandcode/stepfun/Step-3.7-Flash": ModelWeight(
        model_id="commandcode/stepfun/Step-3.7-Flash",
        weight=0.85,
        cost_per_1k_in=0.00012,
        cost_per_1k_out=0.00045,
        notes="Best speed/quality for high-volume tasks (Sparse-MoE).",
    ),
    # === Step 3.5 Flash (even cheaper volume model) ===
    "commandcode/stepfun/Step-3.5-Flash": ModelWeight(
        model_id="commandcode/stepfun/Step-3.5-Flash",
        weight=0.7,
        cost_per_1k_in=0.00007,
        cost_per_1k_out=0.00028,
        notes="Fast sparse-MoE agentic reasoning. Even cheaper than 3.7 Flash.",
    ),
    # === MiniMax M3 Free (zero-cost!) ===
    "commandcode/MiniMaxAI/MiniMax-M3-Free": ModelWeight(
        model_id="commandcode/MiniMaxAI/MiniMax-M3-Free",
        weight=0.5,
        cost_per_1k_in=0.0,
        cost_per_1k_out=0.0,
        notes="FREE frontier coding model. Zero cost for high-volume/budget tasks.",
    ),
    # === Qwen 3.7 Plus (cheaper Qwen tier) ===
    "commandcode/Qwen/Qwen3.7-Plus": ModelWeight(
        model_id="commandcode/Qwen/Qwen3.7-Plus",
        weight=1.4,
        cost_per_1k_in=0.0007,
        cost_per_1k_out=0.0020,
        notes="Agentic coding & reasoning at lower cost than Max.",
    ),
    # === Qwen 3.6 series (previous gen) ===
    "commandcode/Qwen/Qwen3.6-Max-Preview": ModelWeight(
        model_id="commandcode/Qwen/Qwen3.6-Max-Preview",
        weight=1.6,
        cost_per_1k_in=0.0010,
        cost_per_1k_out=0.0028,
        notes="Previous gen Max. Not in active panels.",
    ),
    "commandcode/Qwen/Qwen3.6-Plus": ModelWeight(
        model_id="commandcode/Qwen/Qwen3.6-Plus",
        weight=1.3,
        cost_per_1k_in=0.0006,
        cost_per_1k_out=0.0018,
        notes="Previous gen Plus. Not in active panels.",
    ),
    # === Kimi K2.6 / K2.5 (previous gen long-context) ===
    "commandcode/moonshotai/Kimi-K2.6": ModelWeight(
        model_id="commandcode/moonshotai/Kimi-K2.6",
        weight=1.4,
        cost_per_1k_in=0.0007,
        cost_per_1k_out=0.0022,
        notes="Previous gen (K2.7 is latest). Not in active panels.",
    ),
    "commandcode/moonshotai/Kimi-K2.5": ModelWeight(
        model_id="commandcode/moonshotai/Kimi-K2.5",
        weight=1.2,
        cost_per_1k_in=0.0005,
        cost_per_1k_out=0.0015,
        notes="Previous gen. Not in active panels.",
    ),
    # === GLM-5 (previous gen of GLM-5.1) ===
    "commandcode/zai-org/GLM-5": ModelWeight(
        model_id="commandcode/zai-org/GLM-5",
        weight=1.35,
        cost_per_1k_in=0.00055,
        cost_per_1k_out=0.0016,
        notes="Previous gen (GLM-5.1 is latest). Not in active panels.",
    ),
    # === MiniMax M2.7 / M2.5 (previous gen agentic) ===
    "commandcode/MiniMaxAI/MiniMax-M2.7": ModelWeight(
        model_id="commandcode/MiniMaxAI/MiniMax-M2.7",
        weight=1.3,
        cost_per_1k_in=0.0005,
        cost_per_1k_out=0.0015,
        notes="Previous gen. Not in active panels.",
    ),
    "commandcode/MiniMaxAI/MiniMax-M2.5": ModelWeight(
        model_id="commandcode/MiniMaxAI/MiniMax-M2.5",
        weight=1.1,
        cost_per_1k_in=0.0004,
        cost_per_1k_out=0.0012,
        notes="Previous gen. Not in active panels.",
    ),
    # === MiMo v2.5 (cheaper variant of v2.5-pro) ===
    "commandcode/xiaomi/mimo-v2.5": ModelWeight(
        model_id="commandcode/xiaomi/mimo-v2.5",
        weight=1.2,
        cost_per_1k_in=0.0004,
        cost_per_1k_out=0.0013,
        notes="Cheaper than v2.5-pro. Not in active panels (Pro is used).",
    ),
    # === Premium closed fallback ===
    "openrouter/anthropic/claude-opus-4-8": ModelWeight(
        model_id="openrouter/anthropic/claude-opus-4-8",
        weight=2.0,
        cost_per_1k_in=0.015,
        cost_per_1k_out=0.075,
        notes="Premium judge for critical architecture decisions. Very expensive — use sparingly.",
    ),
    "openrouter/anthropic/claude-sonnet-4-6": ModelWeight(
        model_id="openrouter/anthropic/claude-sonnet-4-6",
        weight=1.9,
        cost_per_1k_in=0.003,
        cost_per_1k_out=0.015,
        notes="Best closed fallback. Not in active panels (Opus is premium judge).",
    ),
}


# Cache for dynamic weights to avoid filesystem reads on every routing call
_DYNAMIC_WEIGHTS_CACHE: dict[str, float] | None = None
_DYNAMIC_WEIGHTS_CACHE_TS: float = 0.0


def _load_dynamic_weights_cache() -> dict[str, float]:
    """Load dynamic weights from disk into memory cache (with TTL).

    Re-reads at most every 60 seconds to avoid filesystem churn during
    routing decisions.
    """
    global _DYNAMIC_WEIGHTS_CACHE, _DYNAMIC_WEIGHTS_CACHE_TS
    import time as _time

    now = _time.monotonic()
    if _DYNAMIC_WEIGHTS_CACHE is not None and (now - _DYNAMIC_WEIGHTS_CACHE_TS) < 60:
        return _DYNAMIC_WEIGHTS_CACHE

    import json as _json
    from pathlib import Path as _Path

    cache: dict[str, float] = {}
    dw_path = _Path("config/dynamic_weights.json")
    if dw_path.exists():
        try:
            data = _json.loads(dw_path.read_text(encoding="utf-8"))
            for key, wdata in data.get("weights", {}).items():
                cache[key] = float(wdata.get("weight", 0))
        except (_json.JSONDecodeError, ValueError, KeyError):
            pass

    _DYNAMIC_WEIGHTS_CACHE = cache
    _DYNAMIC_WEIGHTS_CACHE_TS = now
    return cache


def _get_dynamic_weight_cached(model_id: str, category: str = "") -> float | None:
    """Check dynamic weights cache for a model's adjusted weight.

    Tries category-specific key first, then global key.
    Returns None if no dynamic weight exists.
    """
    cache = _load_dynamic_weights_cache()
    if category:
        key = f"{category}:{model_id}"
        if key in cache:
            return cache[key]
    if model_id in cache:
        return cache[model_id]
    return None


def invalidate_dynamic_weights_cache() -> None:
    """Force next get_model_weight() call to re-read dynamic_weights.json."""
    global _DYNAMIC_WEIGHTS_CACHE, _DYNAMIC_WEIGHTS_CACHE_TS
    _DYNAMIC_WEIGHTS_CACHE = None
    _DYNAMIC_WEIGHTS_CACHE_TS = 0.0


def get_model_weight(model_id: str, category: str = "") -> ModelWeight:
    """Return weight config, checking dynamic weights first.

    If a dynamic weight exists for this model+category, it overrides
    the static DEFAULT_WEIGHTS value. Falls back to DEFAULT_WEIGHTS
    or a neutral weight=1.0 for unknown models.
    """
    dyn = _get_dynamic_weight_cached(model_id, category)
    if dyn is not None:
        base = DEFAULT_WEIGHTS.get(model_id)
        if base:
            return ModelWeight(
                model_id=model_id,
                weight=dyn,
                cost_per_1k_in=base.cost_per_1k_in,
                cost_per_1k_out=base.cost_per_1k_out,
                notes=f"{base.notes} [dyn={dyn:.2f}]",
            )
        return ModelWeight(model_id=model_id, weight=dyn, notes="dynamic weight - unknown model")

    if model_id in DEFAULT_WEIGHTS:
        return DEFAULT_WEIGHTS[model_id]
    return ModelWeight(model_id=model_id, weight=1.0, notes="unknown model - neutral weight")


# --- Kategorie-spezifische Panels (5 canonical categories) ---


@dataclass
class CategoryConfig:
    category: str
    panels: dict[str, list[str]]  # {"cheap": [...], "strong": [...]}
    judge_model: str  # Standard-Judge
    premium_judge_allowed: bool = False  # Premium-Judge (Claude Opus) erlaubt?
    premium_judge_condition: str = ""  # Wann Premium-Judge?
    description: str = ""

    def get_panel(self, cost_budget: str = "balanced") -> list[str]:
        """Get panel models for a cost budget.

        Maps classifier cost_budget to 2 tiers:
        - low → cheap
        - balanced / high → strong
        """
        tier_map = {
            "low": "cheap",
            "balanced": "strong",
            "high": "strong",
            # legacy tier keys (tests / old configs)
            "budget": "cheap",
            "quality": "strong",
        }
        tier = tier_map.get(cost_budget, "strong")
        return self.panels.get(tier, self.panels.get("strong", []))


CATEGORY_CONFIGS: dict[str, CategoryConfig] = {
    "coding": CategoryConfig(
        category="coding",
        panels={
            "cheap": [
                "commandcode/deepseek/deepseek-v4-flash",
                "commandcode/stepfun/Step-3.7-Flash",
            ],
            "strong": [
                "commandcode/deepseek/deepseek-v4-pro",
                "commandcode/xiaomi/mimo-v2.5-pro",
                "commandcode/moonshotai/Kimi-K2.7-Code",
            ],
        },
        judge_model="commandcode/deepseek/deepseek-v4-pro",
        premium_judge_allowed=False,
        premium_judge_condition="",
        description="Coding + long context — cheap: Flash, strong: Pro+MiMo+Kimi, judge: Pro",
    ),
    "reasoning": CategoryConfig(
        category="reasoning",
        panels={
            "cheap": [
                "commandcode/MiniMaxAI/MiniMax-M3-Free",
                "commandcode/deepseek/deepseek-v4-flash",
            ],
            "strong": [
                "commandcode/deepseek/deepseek-v4-pro",
                "commandcode/zai-org/GLM-5.1",
                "commandcode/Qwen/Qwen3.7-Plus",
            ],
        },
        judge_model="commandcode/Qwen/Qwen3.7-Max",
        premium_judge_allowed=False,
        premium_judge_condition="",
        description="Math/science — cheap: Free+Flash, strong: Pro+GLM+Plus, judge: Qwen 3.7 Max",
    ),
    "architecture": CategoryConfig(
        category="architecture",
        panels={
            "cheap": [
                "commandcode/deepseek/deepseek-v4-pro",
                "commandcode/zai-org/GLM-5.1",
            ],
            "strong": [
                "commandcode/Qwen/Qwen3.7-Max",
                "commandcode/zai-org/GLM-5.1",
                "commandcode/nvidia/nemotron-3-ultra-550b-a55b",
                "commandcode/moonshotai/Kimi-K2.7-Code",
            ],
        },
        judge_model="commandcode/Qwen/Qwen3.7-Max",
        premium_judge_allowed=True,
        premium_judge_condition="risk_level=high AND critical/irreversible or long-horizon agentic",
        description="Architecture — cheap: Pro+GLM, strong: Qwen3.7Max+GLM+Nemotron+Kimi",
    ),
    "batch": CategoryConfig(
        category="batch",
        panels={
            "cheap": [
                "commandcode/stepfun/Step-3.5-Flash",
                "commandcode/MiniMaxAI/MiniMax-M3-Free",
            ],
            "strong": [
                "commandcode/stepfun/Step-3.7-Flash",
                "commandcode/deepseek/deepseek-v4-flash",
                "commandcode/Qwen/Qwen3.7-Plus",
            ],
        },
        judge_model="commandcode/deepseek/deepseek-v4-flash",
        premium_judge_allowed=False,
        premium_judge_condition="",
        description="Batch/high-volume — cheap: Free+3.5Flash, strong: 3.7F+DeepSeek+Plus",
    ),
    "other": CategoryConfig(
        category="other",
        panels={
            "cheap": [
                "commandcode/deepseek/deepseek-v4-flash",
                "commandcode/stepfun/Step-3.7-Flash",
            ],
            "strong": [
                "commandcode/deepseek/deepseek-v4-pro",
                "commandcode/Qwen/Qwen3.7-Max",
            ],
        },
        judge_model="commandcode/deepseek/deepseek-v4-pro",
        premium_judge_allowed=False,
        premium_judge_condition="",
        description="Fallback — cheap: Flash, strong: Pro+Qwen, judge: Pro",
    ),
}

# Map legacy task_type / category names to the 5 canonical categories
TASK_TYPE_ALIASES: dict[str, str] = {
    "math_science": "reasoning",
    "long_context": "coding",
    "high_volume": "batch",
    "agentic": "architecture",
    "general": "reasoning",
    "simple": "reasoning",
    "fast_coding": "coding",
    "deep_coding": "coding",
    "research": "architecture",
}


def get_supported_task_types() -> set[str]:
    """Return all known task types (canonical categories + legacy aliases)."""
    return set(CATEGORY_CONFIGS) | set(TASK_TYPE_ALIASES)


def resolve_category(task_type: str) -> str:
    """Map old or new task_type to canonical category name."""
    if task_type in CATEGORY_CONFIGS:
        return task_type
    if task_type in TASK_TYPE_ALIASES:
        return TASK_TYPE_ALIASES[task_type]
    return "other"


def get_category_config(task_type: str) -> CategoryConfig:
    """Get CategoryConfig for a task_type (resolves aliases)."""
    category = resolve_category(task_type)
    return CATEGORY_CONFIGS.get(category, CATEGORY_CONFIGS["other"])


def get_judge_type(category: str, risk_level: str, confidence: float) -> JudgeType:
    """Determine if premium judge should be used.

    Premium judge (Claude Opus 4.8) only when:
    - Category allows it (architecture — includes agentic via alias)
    - risk_level is "high"
    - confidence is reasonably high (>=0.7) — don't waste premium on uncertain cases
    """
    cfg = get_category_config(category)
    if not cfg.premium_judge_allowed:
        return "standard"
    if risk_level == "high" and confidence >= 0.7:
        return "premium"
    return "standard"


# 5 canonical categories (see get_supported_task_types() for full set including aliases)
SUPPORTED_TASK_TYPES: list[str] = list(CATEGORY_CONFIGS.keys())


# --- Hybrid Rule-based Pre-Filter ---

# Cost optimization threshold: if estimated judge cost exceeds this ratio of
# estimated panel cost, the system will try a cheaper judge or fall back to
# single-model mode.
COST_RATIO_THRESHOLD: float = 0.8

# Pre-filter-Marker für regelbasiertes Routing (kein LLM-Call nötig)
_BATCH_MARKERS: tuple[str, ...] = (
    "batch ",
    "1000 ",
    "process these",
    "for each line",
    "high volume",
    "repetitive",
)
_ARCHITECTURE_MARKERS: tuple[str, ...] = (
    "design a complete",
    "full architecture",
    "event sourcing",
    "cqrs",
    "long-term evolution",
    "end-to-end system",
    "design the full",
    "architecture for",
)
_AGENTIC_MARKERS: tuple[str, ...] = (
    "autonomous agent",
    "over the next",
    "multi-step plan",
    "40 steps",
)


def get_quick_complexity(prompt: str) -> Complexity | None:
    """Hybrid rule-based fast path (zero LLM cost for obvious cases)."""
    if not prompt or not prompt.strip():
        return "einfach"
    p = prompt.lower().strip()
    if len(prompt) <= 55:
        return "einfach"
    trivial_markers = (
        "what is ",
        "what are ",
        "define ",
        "translate ",
        "hello",
        "hi ",
        "ping",
        "2+2",
        "yes or no",
        "true or false",
        "one sentence",
        "summarize in one line",
        "fix typo",
        "add a comment",
        "print hello",
        "simple function that",
    )
    if any(m in p for m in trivial_markers):
        return "einfach"
    if any(
        m in p
        for m in (
            "batch ",
            "1000 ",
            "process these",
            "for each line",
            "high volume",
            "repetitive",
        )
    ):
        return "einfach" if len(prompt) < 400 else "mittel"
    if any(
        m in p
        for m in (
            "design a complete",
            "full architecture",
            "event sourcing",
            "cqrs",
            "long-term evolution",
            "autonomous agent",
            "over the next",
            "multi-step plan",
            "40 steps",
            "end-to-end system",
            "design the full",
            "architecture for",
        )
    ):
        return "komplex"
    if any(
        m in p
        for m in ("prove ", "imo", "math problem", "symbolic", "induction", "complexity proof")
    ):
        return "komplex"
    return None


def get_quick_task_type(prompt: str, complexity: Complexity) -> str:
    """Infer task_type for rule-based pre-filter hits (no classifier LLM call)."""
    p = prompt.lower().strip()
    if any(m in p for m in _BATCH_MARKERS):
        return "batch"
    if any(m in p for m in _AGENTIC_MARKERS):
        return "architecture"
    if any(m in p for m in _ARCHITECTURE_MARKERS):
        return "architecture"
    if any(m in p for m in ("prove ", "imo", "math problem", "symbolic", "induction")):
        return "reasoning"
    if any(
        m in p
        for m in (
            "fix typo",
            "add a comment",
            "simple function",
            "refactor",
            "bugfix",
            "fastapi",
            "python function",
            "implement ",
        )
    ):
        return "coding"
    if any(m in p for m in ("entire repo", "all files", "codebase", "50 files", "whole project")):
        return "coding"
    if complexity == "einfach":
        return "reasoning"
    return "other"


def get_quick_cost_budget(task_type: str, complexity: Complexity) -> CostBudget:
    """Cost budget heuristic for rule-based classifications."""
    if task_type == "batch" or complexity == "einfach":
        return "low"
    if complexity == "komplex" and task_type in ("architecture",):
        return "high"
    return "balanced"


@dataclass
class RoutingDecision:
    complexity: Complexity
    task_type: str
    category: str
    use_ensemble: bool
    primary_model: str
    panel: list[str]
    judge_model: str = ""
    judge_type: JudgeType = "standard"
    rule_based: bool = False
    risk_level: str = "low"
    cost_budget: str = "balanced"
    use_self_critique: bool = False
    critique_model: str = ""
    # Cost-aware optimization fields
    cost_optimization: str = (
        ""  # "cheaper_judge" | "single_model_fallback" | "self_critique" | "none" | ""
    )
    original_judge_model: str = ""  # judge that would have been used without optimization
    panel_estimated_cost: float = 0.0
    judge_estimated_cost: float = 0.0


def get_routing(
    complexity: Complexity,
    task_type: str,
    prompt: str | None = None,
    risk_level: str = "low",
    confidence: float = 0.6,
    cost_budget: str = "balanced",
) -> RoutingDecision:
    """Pure routing logic with hybrid pre-classify, cost-budget-aware ensemble panels.

    cost_budget is determined by the classifier (low/balanced/high) and can be
    overridden per category via settings.category_cost_budgets.
    """
    # Hybrid: rule-based override
    rule_based = False
    effective_complexity = complexity
    if prompt is not None:
        quick = get_quick_complexity(prompt)
        if quick is not None:
            effective_complexity = quick
            rule_based = True

    category = resolve_category(task_type)
    cfg = get_category_config(task_type)

    # Per-category cost budget override (takes precedence over classifier)
    budget = settings.category_cost_budgets.get(category, cost_budget)

    if effective_complexity == "einfach":
        # einfach: always single cheap model (no ensemble)
        # But for cost_budget="high", use a stronger single model
        if budget == "high":
            single_model = settings.default_strong_model
        elif budget == "low" and category == "batch":
            # Ultra-cheap for batch category with low budget
            single_model = "commandcode/MiniMaxAI/MiniMax-M3-Free"
        else:
            single_model = settings.default_cheap_model

        single_model = canonical_model(single_model)

        return RoutingDecision(
            complexity=effective_complexity,
            task_type=task_type,
            category=category,
            use_ensemble=False,
            primary_model=single_model,
            panel=[single_model],
            judge_model=single_model,
            judge_type="standard",
            rule_based=rule_based,
            risk_level=risk_level,
            cost_budget=budget,
        )

    # mittel: single strong model + cheap self-critique (no ensemble, no judge)
    if effective_complexity == "mittel":
        panel = cfg.get_panel(budget) or cfg.get_panel("balanced")
        primary = max(panel, key=lambda m: get_model_weight(m, category).weight)
        primary = canonical_model(primary)
        critique = canonical_model(settings.default_cheap_model)
        return RoutingDecision(
            complexity=effective_complexity,
            task_type=task_type,
            category=category,
            use_ensemble=False,
            use_self_critique=True,
            primary_model=primary,
            panel=[primary],
            critique_model=critique,
            judge_model="",
            judge_type="standard",
            rule_based=rule_based,
            risk_level=risk_level,
            cost_budget=budget,
            cost_optimization="self_critique",
        )

    # komplex: ensemble with tiered panel + weighted judge
    panel = cfg.get_panel(budget)
    if not panel:
        panel = cfg.get_panel("balanced")  # fallback

    judge = cfg.judge_model
    judge_type = get_judge_type(category, risk_level, confidence)
    if judge_type == "premium":
        judge = settings.premium_judge_model

    # Cost-aware optimization: check if judge cost exceeds panel cost
    cost_optimization = ""
    original_judge = judge
    panel_estimated: float = 0.0
    judge_estimated: float = 0.0

    if prompt is not None:
        # Lazy import to avoid circular dependency (config → cost_tracker → config)
        from fusion.core.utils.cost_tracker import (
            estimate_judge_cost,
            estimate_panel_cost,
            find_cheapest_model,
        )

        judge_template = load_judge_template()
        panel_estimated = estimate_panel_cost(panel, prompt, expected_output_tokens=800)
        judge_estimated = estimate_judge_cost(
            judge_model=judge,
            judge_template=judge_template,
            question=prompt,
            candidate_count=len(panel),
        )

        # Check if judge is too expensive relative to panel
        if panel_estimated > 0 and judge_estimated > panel_estimated * COST_RATIO_THRESHOLD:
            # Strategy 1: try cheapest panel model as judge
            cheapest_panel = find_cheapest_model(panel)
            if cheapest_panel and cheapest_panel != judge:
                cheaper_judge_est = estimate_judge_cost(
                    judge_model=cheapest_panel,
                    judge_template=judge_template,
                    question=prompt,
                    candidate_count=len(panel),
                )
                if cheaper_judge_est <= panel_estimated * COST_RATIO_THRESHOLD:
                    judge = cheapest_panel
                    judge_type = "standard"
                    judge_estimated = cheaper_judge_est
                    cost_optimization = "cheaper_judge"

            # Strategy 2: if still too expensive, fall back to single model
            if cost_optimization != "cheaper_judge":
                strongest = max(panel, key=lambda m: get_model_weight(m, category).weight)
                strongest = canonical_model(strongest)
                return RoutingDecision(
                    complexity=effective_complexity,
                    task_type=task_type,
                    category=category,
                    use_ensemble=False,
                    primary_model=strongest,
                    panel=[strongest],
                    judge_model=strongest,
                    judge_type="standard",
                    rule_based=rule_based,
                    risk_level=risk_level,
                    cost_budget=budget,
                    cost_optimization="single_model_fallback",
                    original_judge_model=original_judge,
                    panel_estimated_cost=panel_estimated,
                    judge_estimated_cost=judge_estimated,
                )
        else:
            cost_optimization = "none"

    primary_model = canonical_model(settings.default_strong_model)
    panel = [canonical_model(m) for m in panel]
    judge = canonical_model(judge)

    return RoutingDecision(
        complexity=effective_complexity,
        task_type=task_type,
        category=category,
        use_ensemble=True,
        primary_model=primary_model,
        panel=panel,
        judge_model=judge,
        judge_type=judge_type,
        rule_based=rule_based,
        risk_level=risk_level,
        cost_budget=budget,
        cost_optimization=cost_optimization,
        original_judge_model=original_judge if cost_optimization else "",
        panel_estimated_cost=panel_estimated,
        judge_estimated_cost=judge_estimated,
    )
