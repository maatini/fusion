"""Hybrid rubric scoring for eval harness (Slice 9, extended Slice 18).

Tiered scoring:
  - Level 1: Keyword-based matching (fast, free)
  - Level 2: Embedding similarity via LiteLLM (moderate cost, more nuanced)
  - Level 3: LLM-as-Judge (highest accuracy, for komplex prompts only)
"""

from __future__ import annotations

import math
import re
from typing import Any

import litellm

_ROI_COST_FLOOR = 1e-9
_DEFAULT_ROI_THRESHOLD = 0.5
_RUBRIC_PASS_THRESHOLD = 0.6

# Embedding model for semantic similarity (cheap, fast)
_DEFAULT_EMBEDDING_MODEL = "commandcode/deepseek/deepseek-v4-flash"
# LLM Judge model (used only for komplex prompts with rubric)
_DEFAULT_JUDGE_MODEL = "commandcode/deepseek/deepseek-v4-pro"

# Cached embeddings to avoid repeated API calls
_embedding_cache: dict[str, list[float]] = {}


def extract_rubric_terms(rubric: str) -> list[str]:
    """Pull checkable terms from a short natural-language rubric."""
    text = rubric.strip()
    if not text:
        return []

    lowered = text.lower()
    for prefix in (
        "must mention",
        "must include",
        "must cover",
        "must state",
        "must describe",
    ):
        if lowered.startswith(prefix):
            text = text[len(prefix) :].strip()
            break

    text = text.rstrip(".")
    parts = re.split(r",|\band\b", text, flags=re.IGNORECASE)
    terms: list[str] = []
    for part in parts:
        term = part.strip().strip("'\"")
        if len(term) >= 3:
            terms.append(term.lower())
    return terms


def score_rubric(answer: str, rubric: str) -> float:
    """Return fraction of rubric terms found in *answer* (0.0-1.0).

    Empty rubric → 1.0 (no quality gate for that prompt).
    """
    if not rubric.strip():
        return 1.0

    terms = extract_rubric_terms(rubric)
    if not terms:
        return 0.0

    answer_lower = (answer or "").lower()
    hits = sum(1 for term in terms if term in answer_lower)
    return round(hits / len(terms), 3)


def rubric_passed(score: float, threshold: float = _RUBRIC_PASS_THRESHOLD) -> bool:
    return score >= threshold


def compute_ensemble_roi(
    quality_fusion: float,
    quality_baseline: float,
    cost_fusion: float,
    cost_baseline: float,
) -> float:
    """Quality gain per additional USD (Δquality / Δcost)."""
    delta_q = quality_fusion - quality_baseline
    delta_c = max(cost_fusion - cost_baseline, _ROI_COST_FLOOR)
    return round(delta_q / delta_c, 3)


# ── Embedding-based similarity scoring ──────────────────────────────────────


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Cosine similarity between two vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _get_embedding(text: str, model: str = _DEFAULT_EMBEDDING_MODEL) -> list[float]:
    """Get embedding vector for a text, with local cache."""
    cache_key = f"{model}::{text[:200]}"
    if cache_key in _embedding_cache:
        return _embedding_cache[cache_key]

    try:
        result = litellm.embedding(
            model=model,
            input=[text],
        )
        vector: list[float] = result.data[0]["embedding"]
        _embedding_cache[cache_key] = vector
        return vector
    except Exception:
        return []


async def _get_embedding_async(text: str, model: str = _DEFAULT_EMBEDDING_MODEL) -> list[float]:
    """Async wrapper for embedding retrieval."""
    cache_key = f"{model}::{text[:200]}"
    if cache_key in _embedding_cache:
        return _embedding_cache[cache_key]

    try:
        result = await litellm.aembedding(
            model=model,
            input=[text],
        )
        vector: list[float] = result.data[0]["embedding"]
        _embedding_cache[cache_key] = vector
        return vector
    except Exception:
        return []


def score_embedding_similarity(
    answer: str,
    rubric: str,
    *,
    model: str = _DEFAULT_EMBEDDING_MODEL,
) -> float:
    """Score answer against rubric using embedding similarity (0.0-1.0).

    Computes cosine similarity between the rubric and answer embeddings.
    Falls back to keyword scoring if embeddings are unavailable.
    """
    if not rubric.strip():
        return 1.0
    if not (answer or "").strip():
        return 0.0

    rubric_emb = _get_embedding(rubric, model)
    answer_emb = _get_embedding(answer[:2000], model)  # Truncate long answers

    if not rubric_emb or not answer_emb:
        # Fallback to keyword scoring
        return score_rubric(answer, rubric)

    similarity = _cosine_similarity(rubric_emb, answer_emb)
    return round(max(0.0, min(1.0, similarity)), 3)


async def score_embedding_similarity_async(
    answer: str,
    rubric: str,
    *,
    model: str = _DEFAULT_EMBEDDING_MODEL,
) -> float:
    """Async version of score_embedding_similarity."""
    if not rubric.strip():
        return 1.0
    if not (answer or "").strip():
        return 0.0

    rubric_emb = await _get_embedding_async(rubric, model)
    answer_emb = await _get_embedding_async(answer[:2000], model)

    if not rubric_emb or not answer_emb:
        return score_rubric(answer, rubric)

    similarity = _cosine_similarity(rubric_emb, answer_emb)
    return round(max(0.0, min(1.0, similarity)), 3)


# ── LLM-as-Judge scoring ───────────────────────────────────────────────────


async def score_llm_judge(
    answer: str,
    rubric: str,
    *,
    judge_model: str = _DEFAULT_JUDGE_MODEL,
) -> float:
    """Use a strong LLM to judge answer quality against the rubric (0.0-1.0).

    Only call this for komplex prompts — it's the most expensive method.
    Falls back to embedding scoring if the LLM call fails.
    """
    if not rubric.strip():
        return 1.0
    if not (answer or "").strip():
        return 0.0

    prompt = (
        "You are a rubric-based quality judge. Score the following answer "
        "against the rubric on a scale of 0.0 to 1.0.\n\n"
        f"Rubric: {rubric}\n\n"
        f"Answer: {answer[:3000]}\n\n"
        "Respond with ONLY a JSON object with these fields:\n"
        '- "score": float between 0.0 and 1.0\n'
        '- "reasoning": short explanation (1-2 sentences) why this score\n\n'
        'Example: {"score": 0.75, "reasoning": "Covers most rubric items but misses X."}'
    )

    try:
        result = await litellm.acompletion(
            model=judge_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=200,
        )
        content = result.choices[0].message.content or ""
        # Extract JSON from response
        import json as _json

        try:
            data = _json.loads(content.strip())
            score = float(data.get("score", 0.5))
            return round(max(0.0, min(1.0, score)), 3)
        except (_json.JSONDecodeError, ValueError):
            # Try to extract score via regex
            match = re.search(r'"score"\s*:\s*([\d.]+)', content)
            if match:
                return round(max(0.0, min(1.0, float(match.group(1)))), 3)
            return 0.5
    except Exception:
        # Fallback to embedding similarity
        return await score_embedding_similarity_async(answer, rubric)


# ── Hybrid scoring (tiered) ─────────────────────────────────────────────────


async def hybrid_score(
    answer: str,
    rubric: str,
    *,
    complexity: str = "mittel",
    use_llm_judge: bool = False,
) -> dict[str, Any]:
    """Tiered hybrid scoring: keyword + embedding + optional LLM judge.

    Args:
        answer: The model's answer text.
        rubric: Quality rubric string (can be empty).
        complexity: One of 'einfach', 'mittel', 'komplex'.
        use_llm_judge: If True and rubric exists, use LLM judge (komplex only).

    Returns:
        Dict with 'keyword_score', 'embedding_score', 'llm_judge_score' (optional),
        'final_score', and 'method' (which method was the primary scorer).
    """
    if not rubric.strip():
        return {
            "keyword_score": 1.0,
            "final_score": 1.0,
            "method": "no_rubric",
        }

    result: dict[str, Any] = {}

    # Level 1: Always compute keyword score (free)
    kw_score = score_rubric(answer, rubric)
    result["keyword_score"] = kw_score

    if complexity == "einfach":
        # einfache: keyword only
        result["final_score"] = kw_score
        result["method"] = "keyword"
        return result

    # Level 2: Embedding similarity for mittel and komplex
    emb_score = await score_embedding_similarity_async(answer, rubric)
    result["embedding_score"] = emb_score

    if complexity == "mittel":
        # mittel: blend keyword + embedding
        blended = round(0.4 * kw_score + 0.6 * emb_score, 3)
        result["final_score"] = blended
        result["method"] = "keyword_embedding_blend"
        return result

    # Level 3: LLM Judge for komplex (optional, based on flag)
    if complexity == "komplex" and use_llm_judge:
        llm_score = await score_llm_judge(answer, rubric)
        result["llm_judge_score"] = llm_score
        # Weighted blend: 20% keyword + 30% embedding + 50% LLM judge
        blended = round(0.2 * kw_score + 0.3 * emb_score + 0.5 * llm_score, 3)
        result["final_score"] = blended
        result["method"] = "hybrid_full"
    else:
        # komplex without LLM judge: blend keyword + embedding
        blended = round(0.3 * kw_score + 0.7 * emb_score, 3)
        result["final_score"] = blended
        result["method"] = "keyword_embedding_blend"

    return result


def hybrid_score_sync(
    answer: str,
    rubric: str,
    *,
    complexity: str = "mittel",
) -> dict[str, Any]:
    """Synchronous wrapper for hybrid_score (no LLM judge, no async).

    For einfache: keyword only. For mittel/komplex: keyword + embedding (sync).
    """
    if not rubric.strip():
        return {
            "keyword_score": 1.0,
            "final_score": 1.0,
            "method": "no_rubric",
        }

    kw_score = score_rubric(answer, rubric)

    if complexity == "einfach":
        return {"keyword_score": kw_score, "final_score": kw_score, "method": "keyword"}

    emb_score = score_embedding_similarity(answer, rubric)

    if complexity == "mittel":
        blended = round(0.4 * kw_score + 0.6 * emb_score, 3)
        return {
            "keyword_score": kw_score,
            "embedding_score": emb_score,
            "final_score": blended,
            "method": "keyword_embedding_blend",
        }

    # komplex ohne LLM judge
    blended = round(0.3 * kw_score + 0.7 * emb_score, 3)
    return {
        "keyword_score": kw_score,
        "embedding_score": emb_score,
        "final_score": blended,
        "method": "keyword_embedding_blend",
    }


def _is_valid_baseline(run: dict[str, Any]) -> bool:
    """Detect obviously broken baseline runs (the main source of distorted ROI)."""
    cost = float(run.get("cost_usd", 0.0) or 0.0)
    answer = run.get("final_answer") or run.get("content", "") or ""
    answer_len = len(answer)
    has_error = "ERROR" in str(answer[:80]).upper() or run.get("error")
    # Fast zero-cost or extremely short answers are typical of model ID / API failures
    if cost <= 0.00001 and (answer_len < 300 or has_error):
        return False
    return not has_error


def summarize_roi(
    rows: list[dict[str, Any]],
    *,
    baseline_mode: str = "single_oracle",
    roi_threshold: float = _DEFAULT_ROI_THRESHOLD,
    complexity_filter: str = "komplex",
) -> dict[str, Any]:
    """Aggregate ROI stats for komplex (or filtered) prompts with rubrics.

    Excludes broken baselines (0-cost crashes etc.) so that ROI numbers become trustworthy.
    """
    raw_eligible = [
        r
        for r in rows
        if r.get("expected_complexity") == complexity_filter
        and r.get("quality_rubric")
        and baseline_mode in r.get("modes", {})
        and "fusion" in r.get("modes", {})
    ]

    eligible = []
    skipped = 0
    for r in raw_eligible:
        base = r["modes"].get(baseline_mode, {})
        if _is_valid_baseline(base):
            eligible.append(r)
        else:
            skipped += 1

    if not eligible:
        return {
            "eligible_count": 0,
            "worth_it_rate": 0.0,
            "avg_roi": 0.0,
            "recommendation": "No valid komplex rubric prompts (many baselines were broken).",
            "skipped_broken_baselines": skipped,
        }

    rois: list[float] = []
    worth_it = 0
    for row in eligible:
        fusion = row["modes"]["fusion"]
        baseline = row["modes"][baseline_mode]
        roi = compute_ensemble_roi(
            fusion["rubric_score"],
            baseline["rubric_score"],
            fusion["cost_usd"],
            baseline["cost_usd"],
        )
        rois.append(roi)
        if roi > roi_threshold:
            worth_it += 1

    rate = worth_it / len(eligible)
    avg_roi = sum(rois) / len(rois) if rois else 0.0
    if rate >= 0.5:
        rec = (
            f"Ensemble lohnt sich bei {rate:.0%} der {complexity_filter}-Prompts "
            f"(ROI > {roi_threshold}, Ø ROI {avg_roi:.2f})."
        )
    else:
        rec = (
            f"Ensemble lohnt sich nur bei {rate:.0%} der {complexity_filter}-Prompts "
            f"(ROI > {roi_threshold}) — öfter single_oracle oder mittel prüfen."
        )

    result = {
        "eligible_count": len(eligible),
        "worth_it_rate": round(rate, 3),
        "avg_roi": round(avg_roi, 3),
        "recommendation": rec,
    }
    if skipped:
        result["skipped_broken_baselines"] = skipped
    return result
