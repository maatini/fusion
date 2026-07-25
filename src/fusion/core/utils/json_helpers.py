"""Shared JSON extraction helpers for model output parsing."""

from __future__ import annotations

import json
import re
from typing import Any


def extract_json_raw(text: str) -> Any:  # noqa: ANN401
    """Robust JSON extraction: strips fences, parses, falls back to {…} regex.

    Args:
        text: Raw model output that may contain JSON with ```fences or prefix text.

    Returns:
        Parsed JSON value (typically a dict).

    Raises:
        json.JSONDecodeError: If no valid JSON can be extracted.
    """
    text = text.strip()
    # Remove common fences
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try to find first {…} block
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise
