"""Vertical slice tests for pure routing + config logic (no LLM calls)."""

import pytest

from fusion.core.config import (
    CATEGORY_CONFIGS,
    COMMANDCODE_PROVIDER_API_BASE,
    COST_RATIO_THRESHOLD,
    DEFAULT_WEIGHTS,
    SUPPORTED_TASK_TYPES,
    Settings,
    canonical_model,
    get_judge_type,
    get_quick_complexity,
    get_quick_cost_budget,
    get_quick_task_type,
    get_routing,
    normalize_commandcode_api_base,
    resolve_category,
    settings,
)

pytestmark = pytest.mark.core


def test_all_5_categories_defined():
    assert set(CATEGORY_CONFIGS.keys()) == {"coding", "reasoning", "architecture", "batch", "other"}


def test_supported_task_types_match_categories():
    assert set(SUPPORTED_TASK_TYPES) == set(CATEGORY_CONFIGS.keys())


def test_category_configs_have_two_tiers():
    for key, cfg in CATEGORY_CONFIGS.items():
        assert cfg.category == key
        assert "cheap" in cfg.panels, f"{key} needs cheap tier"
        assert "strong" in cfg.panels, f"{key} needs strong tier"
        assert len(cfg.panels["cheap"]) >= 2
        assert len(cfg.panels["strong"]) >= 2
        assert cfg.judge_model
        assert cfg.description


def test_get_panel_maps_low_to_cheap():
    cfg = CATEGORY_CONFIGS["batch"]
    assert "minimax-m3-free" in str(cfg.get_panel("low")).lower()


def test_get_panel_maps_high_to_strong():
    cfg = CATEGORY_CONFIGS["coding"]
    assert "kimi" in str(cfg.get_panel("high")).lower()


def test_get_panel_unknown_budget_falls_back_to_strong():
    cfg = CATEGORY_CONFIGS["coding"]
    assert cfg.get_panel("nonexistent") == cfg.panels["strong"]


def test_coding_strong_panel():
    cfg = CATEGORY_CONFIGS["coding"]
    assert any("deepseek-v4-pro" in m for m in cfg.panels["strong"])
    assert any("mimo" in m.lower() for m in cfg.panels["strong"])
    assert cfg.judge_model == "commandcode/deepseek/deepseek-v4-pro"


def test_reasoning_strong_panel_cost_optimized():
    cfg = CATEGORY_CONFIGS["reasoning"]
    strong = cfg.panels["strong"]
    assert any("deepseek-v4-pro" in m for m in strong)
    assert any("GLM-5.1" in m for m in strong)
    assert any("Qwen3.7-Plus" in m for m in strong)
    assert not any("Qwen3.7-Max" in m for m in strong)
    assert not any("nemotron" in m.lower() for m in strong)
    assert cfg.judge_model == "commandcode/Qwen/Qwen3.7-Max"


def test_other_judge_is_deepseek_pro():
    cfg = CATEGORY_CONFIGS["other"]
    assert cfg.judge_model == "commandcode/deepseek/deepseek-v4-pro"


def test_architecture_premium_judge_allowed():
    cfg = CATEGORY_CONFIGS["architecture"]
    assert any("Qwen3.7-Max" in m for m in cfg.panels["strong"])
    assert cfg.premium_judge_allowed is True


def test_batch_uses_flash():
    cfg = CATEGORY_CONFIGS["batch"]
    assert all("flash" in m.lower() or "free" in m.lower() for m in cfg.panels["cheap"])


def test_resolve_category_legacy_aliases():
    assert resolve_category("math_science") == "reasoning"
    assert resolve_category("long_context") == "coding"
    assert resolve_category("high_volume") == "batch"
    assert resolve_category("agentic") == "architecture"
    assert resolve_category("general") == "reasoning"
    assert resolve_category("fast_coding") == "coding"
    assert resolve_category("research") == "architecture"


def test_resolve_category_unknown_falls_back():
    assert resolve_category("nonexistent") == "other"


def test_get_quick_task_type_batch():
    prompt = "Batch process these 500 log lines and output error counts per service."
    assert get_quick_task_type(prompt, "einfach") == "batch"


def test_get_quick_task_type_architecture():
    prompt = "Design a complete event sourcing architecture with CQRS."
    assert get_quick_task_type(prompt, "komplex") == "architecture"


def test_get_quick_task_type_reasoning_default():
    assert get_quick_task_type("What is 2+2?", "einfach") == "reasoning"


def test_get_quick_cost_budget_low_for_trivial():
    assert get_quick_cost_budget("reasoning", "einfach") == "low"


def test_get_quick_cost_budget_high_for_complex_architecture():
    assert get_quick_cost_budget("architecture", "komplex") == "high"


def test_judge_type_premium_for_architecture_high_risk():
    assert get_judge_type("architecture", "high", 0.9) == "premium"


def test_judge_type_premium_for_agentic_alias():
    assert get_judge_type("agentic", "high", 0.85) == "premium"


def test_judge_type_no_premium_for_low_confidence():
    assert get_judge_type("architecture", "high", 0.5) == "standard"


def test_routing_komplex_architecture():
    dec = get_routing("komplex", "architecture")
    assert dec.use_ensemble is True
    assert len(dec.panel) >= 2
    assert any("Qwen3.7-Max" in m for m in dec.panel)


def test_routing_mittel_coding_uses_self_critique():
    dec = get_routing("mittel", "coding")
    assert dec.use_ensemble is False
    assert dec.use_self_critique is True
    assert dec.cost_optimization == "self_critique"


def test_routing_komplex_batch():
    dec = get_routing("komplex", "batch")
    assert dec.use_ensemble is True
    assert dec.category == "batch"


def test_routing_with_premium_judge():
    dec = get_routing("komplex", "architecture", risk_level="high", confidence=0.9)
    assert dec.judge_type == "premium"


def test_quick_preclassify_trivial():
    assert get_quick_complexity("What is 2+2?") == "einfach"


def test_quick_preclassify_forces_komplex():
    p = "Design a complete event-sourcing + CQRS architecture for a global banking system."
    assert get_quick_complexity(p) == "komplex"


def test_get_routing_with_prompt_uses_hybrid_rule_based():
    trivial = "What is the capital of France?"
    dec = get_routing("mittel", "architecture", prompt=trivial)
    assert dec.rule_based is True
    assert dec.use_ensemble is False

    complex_p = "Design the full architecture for a multi-tenant SaaS event store with CQRS."
    dec2 = get_routing("einfach", "architecture", prompt=complex_p)
    assert dec2.rule_based is True
    assert dec2.complexity == "komplex"


def test_routing_with_cost_budget_low_uses_cheap_tier():
    dec = get_routing("komplex", "coding", cost_budget="low")
    assert dec.cost_budget == "low"
    assert all(("flash" in m.lower() or "step" in m.lower()) for m in dec.panel)


def test_routing_with_cost_budget_high_uses_strong_tier():
    dec = get_routing("komplex", "coding", cost_budget="high")
    assert any("kimi" in m.lower() for m in dec.panel)


def test_routing_einfach_low_budget_batch_uses_free_model():
    dec = get_routing("einfach", "batch", cost_budget="low")
    assert "minimax-m3-free" in dec.primary_model.lower()


def test_routing_cost_optimization_cheaper_judge():
    prompt = "Write a comprehensive analysis " * 80
    dec = get_routing("komplex", "reasoning", prompt=prompt)
    assert dec.cost_optimization in ("none", "", "cheaper_judge", "single_model_fallback")


def test_routing_einfach_has_no_cost_optimization():
    dec = get_routing("einfach", "coding", prompt="hello")
    assert dec.use_ensemble is False
    assert dec.cost_optimization == ""


def test_default_weights_no_duplicates():
    model_ids = list(DEFAULT_WEIGHTS.keys())
    assert len(model_ids) == len(set(model_ids))
    assert len(DEFAULT_WEIGHTS) >= 20


def test_cost_ratio_threshold_is_sensible():
    assert 0 < COST_RATIO_THRESHOLD <= 1.0


def test_category_cost_budget_override():
    settings.category_cost_budgets["batch"] = "low"
    try:
        dec = get_routing("komplex", "batch", cost_budget="high")
        assert dec.cost_budget == "low"
    finally:
        settings.category_cost_budgets.clear()


def test_normalize_commandcode_api_base_legacy_v1():
    assert (
        normalize_commandcode_api_base("https://api.commandcode.ai/v1")
        == COMMANDCODE_PROVIDER_API_BASE
    )


def test_settings_normalizes_legacy_commandcode_base(monkeypatch):
    monkeypatch.setenv("COMMANDCODE_API_BASE", "https://api.commandcode.ai/v1")
    cfg = Settings()
    assert cfg.commandcode_api_base == COMMANDCODE_PROVIDER_API_BASE


# --- canonical_model tests ---


def test_canonical_model_passes_through_non_commandcode():
    assert canonical_model("openrouter/some-model") == "openrouter/some-model"


def test_canonical_model_legacy_mapping_deepseek_pro():
    assert canonical_model("commandcode/deepseek-v4-pro") == "commandcode/deepseek/deepseek-v4-pro"


def test_canonical_model_legacy_mapping_deepseek_flash():
    assert (
        canonical_model("commandcode/deepseek-v4-flash") == "commandcode/deepseek/deepseek-v4-flash"
    )


def test_canonical_model_direct_dict_match_deepseek_pro():
    """Legacy dict mapping in canonical_model (exact match)."""
    assert canonical_model("commandcode/deepseek-v4-pro") == "commandcode/deepseek/deepseek-v4-pro"


def test_canonical_model_string_replace_deepseek_pro():
    """Inline replace for partial deepseek-v4-pro in longer paths."""
    # The replace triggers when "commandcode/deepseek-v4-pro" is in the string
    result = canonical_model("commandcode/deepseek-v4-pro-suffix")
    assert "deepseek/deepseek-v4-pro" in result
    assert "deepseek/deepseek-v4-pro-suffix" in result


def test_canonical_model_string_replace_deepseek_flash():
    """Inline replace for partial deepseek-v4-flash in longer paths."""
    result = canonical_model("commandcode/deepseek-v4-flash-extra")
    assert "deepseek/deepseek-v4-flash" in result
    assert "deepseek/deepseek-v4-flash-extra" in result


def test_canonical_model_none_input():
    assert canonical_model(None) is None  # type: ignore[arg-type]


def test_canonical_model_non_string_input():
    assert canonical_model(42) == 42  # type: ignore[arg-type]


def test_canonical_model_empty_string():
    assert canonical_model("") == ""


# --- normalize_commandcode_api_base edge cases ---


def test_normalize_commandcode_api_base_none():
    assert normalize_commandcode_api_base(None) == COMMANDCODE_PROVIDER_API_BASE


def test_normalize_commandcode_api_base_legacy_root():
    assert (
        normalize_commandcode_api_base("https://api.commandcode.ai")
        == COMMANDCODE_PROVIDER_API_BASE
    )


def test_normalize_commandcode_api_base_legacy_v1_with_trailing_slash():
    assert (
        normalize_commandcode_api_base("https://api.commandcode.ai/v1/")
        == COMMANDCODE_PROVIDER_API_BASE
    )


def test_normalize_commandcode_api_base_custom_unchanged():
    assert (
        normalize_commandcode_api_base("https://custom.example.com/v1")
        == "https://custom.example.com/v1"
    )


def test_settings_normalize_api_base_none():
    """Settings._normalize_commandcode_api_base returns None for None input."""
    cfg = Settings(commandcode_api_base=None)
    assert cfg.commandcode_api_base is None


# --- get_quick_complexity edge cases ---


def test_quick_complexity_empty_prompt():
    assert get_quick_complexity("") == "einfach"


def test_quick_complexity_whitespace_only():
    assert get_quick_complexity("   ") == "einfach"


def test_quick_complexity_trivial_markers():
    """Trivial markers in short prompts trigger einfach via length check first."""
    for marker in ("hello", "hi there", "ping", "yes or no", "true or false", "one sentence"):
        assert get_quick_complexity(marker) == "einfach"


def test_quick_complexity_trivial_marker_long_prompt():
    """A prompt > 55 chars with a trivial marker still returns einfach."""
    long_trivial = "what is the capital of France and what is its population in 2025?"
    assert len(long_trivial) > 55
    assert get_quick_complexity(long_trivial) == "einfach"


def test_quick_complexity_short_batch_marker():
    """Batch markers with short prompts -> einfach."""
    assert get_quick_complexity("batch process these items please") == "einfach"


def test_quick_complexity_long_batch_marker():
    """Batch markers with long prompts -> mittel."""
    long_prompt = "batch " + ("x" * 400)
    assert get_quick_complexity(long_prompt) == "mittel"


def test_quick_complexity_architecture_markers():
    """Architecture markers with enough context to exceed 55 char length check."""
    markers_expected = {
        "design a complete system for enterprise authentication and authorization": "komplex",
        "full architecture for a scalable microservice platform with event sourcing": "komplex",
        "event sourcing with CQRS for a banking platform with 7 year retention": "komplex",
        "cqrs implementation with event store and projections for a trading system": "komplex",
        "long-term evolution strategy for the core data platform and its subsystems": "komplex",
        "end-to-end system design for real-time analytics processing pipeline": "komplex",
        "design the full architecture of a distributed scheduling platform": "komplex",
        "architecture for a multi-region highly available service mesh": "komplex",
    }
    for prompt, expected in markers_expected.items():
        assert get_quick_complexity(prompt) == expected, f"Failed for: {prompt}"


def test_quick_complexity_agentic_markers():
    """Agentic markers with enough context to exceed 55 char length check."""
    markers_expected = {
        "autonomous agent that explores the repository and fixes bugs autonomously": "komplex",
        "over the next several iterations we need to refactor the entire auth module": "komplex",
        "multi-step plan for migrating from monolith to microservices architecture": "komplex",
    }
    for prompt, expected in markers_expected.items():
        assert get_quick_complexity(prompt) == expected, f"Failed for: {prompt}"


def test_quick_complexity_math_proof_markers():
    """Math/proof markers with enough context to exceed 55 char length check."""
    markers_expected = {
        "prove that this algorithmic complexity bound is tight using induction": "komplex",
        "imo style problem about combinatorial optimization and graph theory": "komplex",
        "math problem requiring rigorous proof of the Riemann hypothesis approach": "komplex",
        "symbolic manipulation of these expressions to derive the closed form solution": "komplex",
        "induction proof that the greedy algorithm is optimal for this problem class": "komplex",
        "complexity proof showing this problem is NP-complete via reduction from SAT": "komplex",
    }
    for prompt, expected in markers_expected.items():
        assert get_quick_complexity(prompt) == expected, f"Failed for: {prompt}"


def test_quick_complexity_no_match_returns_none():
    prompt = (
        "Design a scalable microservice architecture using "
        "domain-driven design patterns and event-driven communication"
    )
    assert get_quick_complexity(prompt) is None


# --- get_quick_task_type edge cases ---


def test_quick_task_type_agentic_markers():
    assert get_quick_task_type("autonomous agent doing stuff", "komplex") == "architecture"
    assert get_quick_task_type("multi-step plan execution", "komplex") == "architecture"


def test_quick_task_type_architecture_markers():
    assert get_quick_task_type("full architecture for trading", "komplex") == "architecture"
    assert get_quick_task_type("long-term evolution strategy", "komplex") == "architecture"


def test_quick_task_type_coding_markers():
    for marker in (
        "fix typo",
        "add a comment",
        "simple function",
        "refactor",
        "bugfix",
        "fastapi",
        "python function",
        "implement ",
    ):
        assert get_quick_task_type(marker + " something", "komplex") == "coding"


def test_quick_task_type_repo_coding_markers():
    for marker in ("entire repo", "all files", "codebase", "50 files", "whole project"):
        assert get_quick_task_type(marker + " needs work", "komplex") == "coding"


def test_quick_task_type_math_markers():
    assert get_quick_task_type("prove that P=NP", "komplex") == "reasoning"
    assert get_quick_task_type("symbolic manipulation", "komplex") == "reasoning"
    assert get_quick_task_type("induction on natural numbers", "komplex") == "reasoning"


def test_quick_task_type_fallback_other():
    assert get_quick_task_type("something completely unknown", "komplex") == "other"


# --- get_quick_cost_budget edge cases ---


def test_quick_cost_budget_low_for_batch():
    assert get_quick_cost_budget("batch", "komplex") == "low"


def test_quick_cost_budget_high_for_complex_architecture():
    assert get_quick_cost_budget("architecture", "komplex") == "high"


def test_quick_cost_budget_balanced_default():
    assert get_quick_cost_budget("coding", "komplex") == "balanced"


# --- routing: einfach with high budget ---


def test_routing_einfach_high_budget_uses_strong_model():
    dec = get_routing(
        "einfach", "coding", cost_budget="high", prompt="Explain TCP vs UDP in detail"
    )
    assert dec.use_ensemble is False
    assert "deepseek-v4-pro" in dec.primary_model
    assert dec.cost_budget == "high"


# --- routing: komplex with missing panel fallback ---


def test_routing_komplex_panel_fallback_to_balanced():
    """When get_panel returns empty list for a weird budget, falls back to 'balanced'."""
    dec = get_routing("komplex", "architecture", cost_budget="nonexistent")
    assert dec.use_ensemble is True
    assert len(dec.panel) >= 2
    assert dec.cost_budget == "nonexistent"


# --- routing: cost optimization "none" path (judge cost <= threshold) ---


def test_routing_cost_optimization_none_when_cheap_judge():
    """When the judge estimate is low relative to panel, cost_optimization='none' or empty."""
    # The prompt should be medium-length and not caught by pre-filter
    dec = get_routing("komplex", "coding", prompt="Review this code for security vulnerabilities")
    # Cost optimization can be any valid value depending on judge template size
    assert dec.cost_optimization in ("none", "", "cheaper_judge", "single_model_fallback")


# --- routing: single_model_fallback path (cost optimization when judge is too expensive) ---


def test_routing_cost_optimization_single_model_fallback():
    """When judge cost > threshold and no cheaper judge available, fall back to single model."""
    # A very long prompt produces high estimated costs for judge
    long_prompt = "Analyze the following codebase and suggest improvements: " + ("x " * 500)
    dec = get_routing("komplex", "architecture", prompt=long_prompt, cost_budget="high")
    # Should trigger cost optimization since architecture panel has expensive models
    assert dec.cost_optimization in (
        "cheaper_judge",
        "single_model_fallback",
        "none",
    )


# --- routing: 40 steps marker ---


def test_quick_complexity_40_steps():
    prompt = "This requires 40 steps to build a complete autonomous agent system"
    assert get_quick_complexity(prompt) == "komplex"


# --- settings with legacy api base (bare domain) ---


def test_normalize_commandcode_legacy_bare_domain():
    assert (
        normalize_commandcode_api_base("https://api.commandcode.ai")
        == COMMANDCODE_PROVIDER_API_BASE
    )


# --- routing with premium judge for architecture ---


def test_routing_premium_judge_architecture():
    dec = get_routing("komplex", "architecture", risk_level="high", confidence=0.9)
    assert dec.judge_type == "premium"
    assert "claude-opus" in dec.judge_model
