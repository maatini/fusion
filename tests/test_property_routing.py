"""Property-based tests for routing decisions and cost estimation.

Uses pytest parametrize with generated inputs instead of Hypothesis
to avoid adding a dependency.
"""

from __future__ import annotations

import random
import string

import pytest

from fusion.core.config import (
    CATEGORY_CONFIGS,
    get_quick_complexity,
    get_routing,
    resolve_category,
)
from fusion.core.utils.cost_tracker import estimate_judge_cost, estimate_panel_cost, estimate_tokens

pytestmark = pytest.mark.core

# --- Helper: generate random prompts ---


def _random_prompt(min_len: int = 10, max_len: int = 200) -> str:
    """Generate a random string of words."""
    words = [
        "the",
        "a",
        "is",
        "are",
        "code",
        "function",
        "test",
        "system",
        "design",
        "implement",
        "analyze",
        "review",
        "architecture",
        "algorithm",
        "database",
        "server",
        "client",
        "api",
        "endpoint",
    ]
    length = random.randint(min_len, max_len)
    result = []
    while len(" ".join(result)) < length:
        result.append(random.choice(words))
    return " ".join(result)


def _random_model_id() -> str:
    """Pick a random model from DEFAULT_WEIGHTS."""
    from fusion.core.config import DEFAULT_WEIGHTS

    return random.choice(list(DEFAULT_WEIGHTS.keys()))


# --- Routing properties ---


@pytest.mark.parametrize("seed", list(range(20)))
def test_routing_einfach_never_uses_ensemble(seed: int):
    """Property: einfach complexity always produces use_ensemble=False."""
    random.seed(seed)
    prompt = _random_prompt()
    # Use a prompt that triggers "einfach" via pre-filter
    short_prompt = "what is " + prompt[:40]
    dec = get_routing("einfach", "coding", prompt=short_prompt)
    assert dec.use_ensemble is False
    assert len(dec.panel) == 1


@pytest.mark.parametrize("category", list(CATEGORY_CONFIGS.keys()))
def test_routing_category_always_has_valid_judge(category: str):
    """Property: routing decisions always have a valid judge model string."""
    dec = get_routing("komplex", category)
    assert dec.judge_model, f"No judge model for {category}"
    assert isinstance(dec.judge_model, str)


@pytest.mark.parametrize("seed", list(range(10)))
def test_routing_rule_based_never_contradicts_prefilter(seed: int):
    """Property: when pre-filter gives a result, routing's rule_based is True."""
    random.seed(seed)
    # Generate a prompt that the pre-filter should catch
    complex_prefixes = [
        "design a complete",
        "full architecture",
        "event sourcing",
        "autonomous agent",
        "multi-step plan",
    ]
    prefix = random.choice(complex_prefixes)
    prompt = prefix + " " + _random_prompt(min_len=50)
    dec = get_routing("komplex", "architecture", prompt=prompt)
    assert dec.rule_based is True


@pytest.mark.parametrize("complexity", ["einfach", "mittel", "komplex"])
@pytest.mark.parametrize("category", list(CATEGORY_CONFIGS.keys()))
def test_routing_returns_consistent_category(complexity: str, category: str):
    """Property: routing category matches resolved category."""
    dec = get_routing(complexity, category)
    assert dec.category == resolve_category(category)


# --- Cost estimation properties ---


@pytest.mark.parametrize("seed", list(range(20)))
def test_estimate_tokens_never_negative(seed: int):
    """Property: estimate_tokens always returns >= 0."""
    random.seed(seed)
    text = "".join(random.choices(string.ascii_letters, k=random.randint(0, 500)))
    assert estimate_tokens(text) >= 0


@pytest.mark.parametrize("seed", list(range(20)))
def test_estimate_tokens_monotonic(seed: int):
    """Property: longer text never produces fewer estimated tokens."""
    random.seed(seed)
    n = random.randint(10, 200)
    text1 = "x" * n
    text2 = "x" * (n + random.randint(10, 50))
    assert estimate_tokens(text1) <= estimate_tokens(text2)


@pytest.mark.parametrize("seed", list(range(20)))
def test_estimate_panel_cost_never_negative(seed: int):
    """Property: estimate_panel_cost always returns >= 0."""
    random.seed(seed)
    panel = [_random_model_id() for _ in range(random.randint(1, 3))]
    prompt = _random_prompt()
    cost = estimate_panel_cost(panel, prompt)
    assert cost >= 0.0


@pytest.mark.parametrize("seed", list(range(20)))
def test_estimate_panel_cost_additive(seed: int):
    """Property: cost of combined panel >= cost of any single model."""
    random.seed(seed)
    panel = [_random_model_id() for _ in range(random.randint(2, 4))]
    prompt = _random_prompt()
    total = estimate_panel_cost(panel, prompt)
    for model in panel:
        single = estimate_panel_cost([model], prompt)
        assert total >= single - 0.00001  # allow floating point fuzz


@pytest.mark.parametrize("seed", list(range(10)))
def test_estimate_judge_cost_positive_for_valid_models(seed: int):
    """Property: judge cost is > 0 for models with known costs."""
    random.seed(seed)
    expensive_models = [
        "commandcode/Qwen/Qwen3.7-Max",
        "commandcode/deepseek/deepseek-v4-pro",
        "commandcode/moonshotai/Kimi-K2.7-Code",
    ]
    model = random.choice(expensive_models)
    template = "You are a judge. Evaluate answers. Question: {{QUESTION}}"
    question = _random_prompt(min_len=30, max_len=100)
    cost = estimate_judge_cost(model, template, question, candidate_count=3)
    assert cost > 0.0


# --- Pre-filter properties ---


@pytest.mark.parametrize("seed", list(range(20)))
def test_prefilter_short_prompts_always_einfach(seed: int):
    """Property: any prompt <= 55 chars returns einfach (or None for
    rare edge cases where architecture/agentic markers fit in 55 chars)."""
    random.seed(seed)
    # Generate short random text that won't accidentally match markers
    prompt = "".join(random.choices("abcdefghijklmnopqrstuvwxyz ", k=random.randint(1, 50)))
    result = get_quick_complexity(prompt)
    # Short prompts always classified as einfach
    assert result == "einfach"


@pytest.mark.parametrize("seed", list(range(10)))
def test_prefilter_batch_markers_detected(seed: int):
    """Property: prompts containing batch markers are at most mittel."""
    random.seed(seed)
    markers = ["batch ", "process these", "high volume", "repetitive"]
    marker = random.choice(markers)
    prompt = marker + " " + _random_prompt(min_len=50, max_len=150)
    result = get_quick_complexity(prompt)
    assert result in ("einfach", "mittel", None)
