"""Golden set integrity (Slice 22 / P0) — canonical categories only."""

from __future__ import annotations

from pathlib import Path

import pytest

from fusion.core.config import CATEGORY_CONFIGS, resolve_category
from fusion.core.scripts.eval import load_golden

pytestmark = pytest.mark.core

CANONICAL = set(CATEGORY_CONFIGS.keys())
GOLDEN_PATH = Path("eval/golden.jsonl")


def test_golden_file_exists() -> None:
    assert GOLDEN_PATH.is_file()


def test_golden_load_count() -> None:
    cases = load_golden(GOLDEN_PATH)
    assert len(cases) >= 200


def test_golden_categories_are_canonical() -> None:
    cases = load_golden(GOLDEN_PATH)
    unexpected = sorted(
        {c.expected_category for c in cases if c.expected_category not in CANONICAL}
    )
    assert unexpected == [], f"non-canonical expected_category values: {unexpected}"


def test_golden_complexity_values() -> None:
    cases = load_golden(GOLDEN_PATH)
    allowed = {"einfach", "mittel", "komplex"}
    bad = sorted({c.expected_complexity for c in cases if c.expected_complexity not in allowed})
    assert bad == []


def test_resolve_category_aliases_still_work() -> None:
    assert resolve_category("high_volume") == "batch"
    assert resolve_category("math_science") == "reasoning"
    assert resolve_category("agentic") == "architecture"
    assert resolve_category("general") == "reasoning"
    assert resolve_category("coding") == "coding"
