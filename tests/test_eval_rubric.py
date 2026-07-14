"""Tests for rubric scoring and ROI (Slice 9 + Slice 18 hybrid scoring)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from fusion.core.eval_rubric import (
    _cosine_similarity,
    _embedding_cache,
    compute_ensemble_roi,
    extract_rubric_terms,
    hybrid_score_sync,
    rubric_passed,
    score_embedding_similarity,
    score_rubric,
    summarize_roi,
)

pytestmark = pytest.mark.core


def test_extract_rubric_terms():
    terms = extract_rubric_terms("Must mention event store, CQRS, and audit trail.")
    assert "event store" in terms
    assert "cqrs" in terms
    assert "audit trail" in terms


def test_score_rubric_partial_match():
    rubric = "Must mention token bucket, Redis, and failure mode."
    answer = "Use a token bucket in Redis for rate limiting."
    assert score_rubric(answer, rubric) == pytest.approx(2 / 3, abs=0.01)


def test_score_rubric_empty_rubric():
    assert score_rubric("any answer", "") == 1.0


def test_compute_ensemble_roi():
    roi = compute_ensemble_roi(0.8, 0.5, 0.02, 0.005)
    assert roi == (0.3 / 0.015)


def test_summarize_roi_worth_it():
    rows = [
        {
            "expected_complexity": "komplex",
            "quality_rubric": "Must mention CQRS",
            "modes": {
                "fusion": {"rubric_score": 1.0, "cost_usd": 0.02},
                "single_oracle": {"rubric_score": 0.5, "cost_usd": 0.005},
            },
        },
        {
            "expected_complexity": "komplex",
            "quality_rubric": "Must mention Redis",
            "modes": {
                "fusion": {"rubric_score": 0.4, "cost_usd": 0.03},
                "single_oracle": {"rubric_score": 0.4, "cost_usd": 0.004},
            },
        },
    ]
    summary = summarize_roi(rows)
    assert summary["eligible_count"] == 2
    assert summary["worth_it_rate"] == 0.5
    assert "Ensemble lohnt sich" in summary["recommendation"]


def test_rubric_passed():
    assert rubric_passed(0.7) is True
    assert rubric_passed(0.4) is False


# ── Slice 18: hybrid scoring tests ────────────────────────────────────────


def test_cosine_similarity_identical():
    vec = [1.0, 2.0, 3.0]
    assert _cosine_similarity(vec, vec) == pytest.approx(1.0, abs=0.001)


def test_cosine_similarity_orthogonal():
    assert _cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0, abs=0.001)


def test_cosine_similarity_empty_or_mismatched():
    assert _cosine_similarity([], [1.0]) == 0.0
    assert _cosine_similarity([1.0], [1.0, 2.0]) == 0.0


def test_score_embedding_similarity_empty_rubric():
    assert score_embedding_similarity("any answer", "") == 1.0


def test_score_embedding_similarity_empty_answer():
    assert score_embedding_similarity("", "Must mention CQRS") == 0.0


def test_score_embedding_similarity_fallback_to_keyword(monkeypatch):
    """When embedding API fails, fall back to keyword scoring."""
    monkeypatch.setattr(
        "fusion.core.eval_rubric._get_embedding",
        lambda _text, _model=None: [],
    )
    score = score_embedding_similarity(
        "We use CQRS and event sourcing for the architecture.",
        "Must mention CQRS and event store.",
    )
    # Keyword score: "cqrs" matches, "event store" doesn't → 1/2 = 0.5
    assert score == 0.5


def test_score_embedding_similarity_with_mock():
    """Test embedding scoring with mocked embeddings."""
    # Simple mock: same text → high similarity
    with patch("fusion.core.eval_rubric._get_embedding") as mock_emb:
        mock_emb.side_effect = lambda text, _model=None: [
            float(ord(c) % 10) for c in text[:10].ljust(10, "a")
        ]
        score = score_embedding_similarity(
            "CQRS and event sourcing architecture",
            "Must mention CQRS and event sourcing.",
        )
        assert 0.0 <= score <= 1.0


def test_hybrid_score_sync_no_rubric():
    result = hybrid_score_sync("any answer", "", complexity="mittel")
    assert result["final_score"] == 1.0
    assert result["method"] == "no_rubric"


def test_hybrid_score_sync_einfach():
    """einfache: keyword only, no embedding call."""
    result = hybrid_score_sync(
        "We use token bucket in Redis.",
        "Must mention token bucket and Redis.",
        complexity="einfach",
    )
    assert result["method"] == "keyword"
    assert "embedding_score" not in result
    assert result["final_score"] == 1.0  # Both terms present


def test_hybrid_score_sync_mittel_with_mock(monkeypatch):
    """mittel: blend keyword + embedding."""

    # Force embedding to return a known vector
    def mock_embedding(text, _model=None):
        return [float(hash(text) % 100) / 100.0 for _ in range(10)]

    monkeypatch.setattr("fusion.core.eval_rubric._get_embedding", mock_embedding)
    result = hybrid_score_sync(
        "Token bucket rate limiter",
        "Must mention token bucket and Redis.",
        complexity="mittel",
    )
    assert result["method"] == "keyword_embedding_blend"
    assert "keyword_score" in result
    assert "embedding_score" in result
    assert 0.0 <= result["final_score"] <= 1.0


def test_hybrid_score_sync_komplex_with_mock(monkeypatch):
    """komplex without LLM judge: blend keyword + embedding."""

    def mock_embedding(text, _model=None):
        return [float(hash(text) % 100) / 100.0 for _ in range(10)]

    monkeypatch.setattr("fusion.core.eval_rubric._get_embedding", mock_embedding)
    result = hybrid_score_sync(
        "Full architecture with event sourcing",
        "Must mention event store, CQRS, and audit trail.",
        complexity="komplex",
    )
    assert result["method"] == "keyword_embedding_blend"
    assert 0.0 <= result["final_score"] <= 1.0


def test_embedding_cache_used():
    """Verify that the embedding cache prevents duplicate API calls."""
    _embedding_cache.clear()
    # Pre-populate the cache with keys matching _get_embedding format
    _embedding_cache["test-model::Test rubric"] = [0.1, 0.2, 0.3]
    _embedding_cache["test-model::Test answer text"] = [0.4, 0.5, 0.6]

    # Patch litellm.embedding (the real API call) — should NOT be called due to cache
    with patch("fusion.core.eval_rubric.litellm.embedding") as mock_litellm:
        score_embedding_similarity("Test answer text", "Test rubric", model="test-model")
        mock_litellm.assert_not_called()

    _embedding_cache.clear()


def test_hybrid_score_sync_einfach_not_calls_embedding(monkeypatch):
    """einfache should NOT call embedding API (cost optimization)."""
    call_count = 0

    def counting_embedding(_text, _model=None):
        nonlocal call_count
        call_count += 1
        return [0.1] * 10

    monkeypatch.setattr("fusion.core.eval_rubric._get_embedding", counting_embedding)
    hybrid_score_sync(
        "Simple answer",
        "Must mention simple.",
        complexity="einfach",
    )
    # Embedding should NOT be called for einfache
    assert call_count == 0


@pytest.mark.asyncio
async def test_score_llm_judge_fallback_on_error():
    """LLM judge should fall back to embedding on API error."""
    from fusion.core.eval_rubric import score_llm_judge

    with patch("fusion.core.eval_rubric.score_embedding_similarity_async") as mock_emb:
        mock_emb.return_value = 0.75
        # Force litellm.acompletion to fail
        with patch("litellm.acompletion", side_effect=RuntimeError("API down")):
            score = await score_llm_judge(
                "Answer about CQRS",
                "Must mention CQRS.",
                judge_model="fake-model",
            )
        mock_emb.assert_called_once()
        assert score == 0.75
