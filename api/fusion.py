"""
Score fusion: combines TF-IDF and RAKE keyword scores.

Key improvements over the notebook/previous version:
1. Phrase-over-word preference: multi-word phrases are boosted
2. Subsumption dedup: if "machine learning" is in results,
   "machine" and "learning" individually are demoted
3. Proper MinMax normalization that handles edge cases
4. TF-IDF token scores contribute to RAKE phrase scores
5. Stem/lemma matching for cross-source alignment
"""

import re
import math
from collections import defaultdict
from api.config import ALPHA


def _normalize_scores(scores: list) -> list:
    """MinMax normalize to [0, 1]. Edge case: all equal -> 0.5."""
    if not scores:
        return []
    if len(scores) == 1:
        return [1.0]
    min_v = min(scores)
    max_v = max(scores)
    if max_v == min_v:
        return [0.5] * len(scores)
    return [(s - min_v) / (max_v - min_v) for s in scores]


def _tokenize(text: str) -> set:
    """Get lowercase token set from a keyword phrase."""
    return set(text.lower().split())


def _is_subsumed(keyword: str, other_keywords: list) -> bool:
    """
    Check if a keyword is subsumed by any longer keyword.
    E.g., "machine" is subsumed by "machine learning".
    """
    kw_tokens = _tokenize(keyword)
    for other in other_keywords:
        other_tokens = _tokenize(other)
        if kw_tokens != other_tokens and kw_tokens.issubset(other_tokens):
            return True
    return False


def _stem_normalize(text: str) -> str:
    """
    Simple normalizer for cross-source alignment.
    Handles common English suffixes and Persian lemma markers.
    """
    text = text.lower().strip()
    # Remove hazm # markers for comparison
    text = re.sub(r'#\S+', '', text)
    return text


def fuse_keywords(
    tfidf_keywords: list,
    rake_keywords: list,
    top_n: int = 10,
    alpha: float = ALPHA,
) -> list:
    """
    Fuse TF-IDF and RAKE keyword scores with intelligent merging.

    Algorithm:
    1. Collect all unique keywords from both sources (case-insensitive).
    2. For each keyword, collect raw TF-IDF and RAKE scores.
    3. For RAKE phrases, boost score by aggregating TF-IDF scores
       of constituent tokens.
    4. Normalize each source independently.
    5. Compute fusion = alpha*tfidf_norm + (1-alpha)*rake_norm.
    6. Apply phrase bonus (multi-word phrases get +10% boost).
    7. Apply subsumption penalty (single words inside longer phrases).
    8. Re-normalize and sort.

    Returns:
        list of {"keyword": str, "tfidf_norm": float, "rake_norm": float,
                 "fusion_score": float}
    """
    if not tfidf_keywords and not rake_keywords:
        return []

    # ---- Collect all keywords ----
    keyword_map = {}  # normalized_key -> {display, tfidf_raw, rake_raw}

    # TF-IDF tokens and their scores (for cross-scoring RAKE phrases)
    tfidf_token_scores = {}

    for item in tfidf_keywords:
        kw = item.get("keyword", "")
        if not kw:
            continue
        nk = _stem_normalize(kw)
        score = float(item.get("tfidf_score", 0))
        tfidf_token_scores[nk] = max(tfidf_token_scores.get(nk, 0), score)

        if nk not in keyword_map:
            keyword_map[nk] = {"display": kw, "tfidf_raw": 0.0, "rake_raw": 0.0}
        keyword_map[nk]["tfidf_raw"] = max(keyword_map[nk]["tfidf_raw"], score)
        # Keep the shorter display form
        if len(kw) < len(keyword_map[nk]["display"]):
            keyword_map[nk]["display"] = kw

    for item in rake_keywords:
        kw = item.get("keyword", "")
        if not kw:
            continue
        nk = _stem_normalize(kw)
        score = float(item.get("rake_score", 0))

        if nk not in keyword_map:
            keyword_map[nk] = {"display": kw, "tfidf_raw": 0.0, "rake_raw": 0.0}
        keyword_map[nk]["rake_raw"] = max(keyword_map[nk]["rake_raw"], score)
        # Keep the shorter display form
        if len(kw) < len(keyword_map[nk]["display"]):
            keyword_map[nk]["display"] = kw

    if not keyword_map:
        return []

    # ---- Cross-score: boost RAKE phrases with TF-IDF token scores ----
    for nk, info in keyword_map.items():
        if info["rake_raw"] > 0:
            phrase_tokens = nk.split()
            tfidf_boost = 0.0
            for token in phrase_tokens:
                if token in tfidf_token_scores:
                    tfidf_boost += tfidf_token_scores[token]
            if tfidf_boost > 0:
                # Strong boost: TF-IDF token scores contribute fully to RAKE phrase
                info["rake_raw"] = info["rake_raw"] + tfidf_boost * 1.0

        # RAKE-only keywords: boost them since TF-IDF can't capture these phrases
        if info["rake_raw"] > 0 and info["tfidf_raw"] == 0:
            # Give a synthetic TF-IDF contribution based on the RAKE score
            # This ensures RAKE-only phrases aren't penalized in the fusion
            info["tfidf_raw"] = info["rake_raw"] * 0.6

    # ---- Normalize per source ----
    keywords_list = list(keyword_map.keys())
    tfidf_raw_vals = [keyword_map[k]["tfidf_raw"] for k in keywords_list]
    rake_raw_vals = [keyword_map[k]["rake_raw"] for k in keywords_list]

    tfidf_norm = _normalize_scores(tfidf_raw_vals)
    rake_norm = _normalize_scores(rake_raw_vals)

    # ---- Compute fusion ----
    results = []
    for i, nk in enumerate(keywords_list):
        fusion = alpha * tfidf_norm[i] + (1 - alpha) * rake_norm[i]
        results.append({
            "keyword": keyword_map[nk]["display"],
            "tfidf_norm": round(tfidf_norm[i], 6),
            "rake_norm": round(rake_norm[i], 6),
            "fusion_score": fusion,
            "word_count": len(nk.split()),
        })

    # ---- Phrase bonus: multi-word phrases get a boost ----
    for r in results:
        if r["word_count"] >= 2:
            r["fusion_score"] *= 1.15  # 15% bonus for 2+ word phrases
        if r["word_count"] >= 3:
            r["fusion_score"] *= 1.05  # Additional 5% for 3+ word phrases

    # ---- Subsumption penalty ----
    # If a single word is part of a higher-scoring longer phrase, demote it
    results.sort(key=lambda x: x["fusion_score"], reverse=True)
    keyword_texts = [r["keyword"] for r in results]
    for r in results:
        if r["word_count"] == 1 and _is_subsumed(r["keyword"], keyword_texts):
            r["fusion_score"] *= 0.75  # 25% penalty

    # ---- Re-normalize fusion scores ----
    fusion_vals = [r["fusion_score"] for r in results]
    fusion_norm = _normalize_scores(fusion_vals)
    for r, fn in zip(results, fusion_norm):
        r["fusion_score"] = round(fn, 6)

    # ---- Sort and return ----
    results.sort(key=lambda x: x["fusion_score"], reverse=True)

    # Remove internal word_count field
    out = []
    for r in results[:top_n]:
        out.append({
            "keyword": r["keyword"],
            "tfidf_norm": r["tfidf_norm"],
            "rake_norm": r["rake_norm"],
            "fusion_score": r["fusion_score"],
        })

    return out
