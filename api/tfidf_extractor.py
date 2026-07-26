"""
TF-IDF keyword extraction using pre-trained vectorizers with ngram support.

Vectorizers are loaded once and reused. The vectorizers expect
already-preprocessed (whitespace-tokenized) text as input.
"""

import os
import numpy as np
import joblib
from typing import Optional

from api.config import (
    TFIDF_VECTORIZER_EN_PATH,
    TFIDF_VECTORIZER_FA_PATH,
)
from api.vectorizer_utils import whitespace_tokenizer  # noqa: F401 — for unpickling

# Lazy-loaded stopword sets for post-filtering stopword-only keywords
_stops_en = None
_stops_fa = None


def _is_stopword_only(keyword: str, lang: str) -> bool:
    """Check if all tokens in a keyword are stopwords."""
    global _stops_en, _stops_fa
    tokens = keyword.lower().split()
    if not tokens:
        return True
    if lang == "en":
        if _stops_en is None:
            from api.preprocessing import _get_stopwords_en
            sw = _get_stopwords_en()
            _stops_en = sw if sw else set()
        return all(t in _stops_en for t in tokens)
    else:
        if _stops_fa is None:
            from api.preprocessing import load_persian_stopwords
            _stops_fa = load_persian_stopwords()
        return all(t in _stops_fa for t in tokens)


def _has_bad_boundary(keyword: str, lang: str) -> bool:
    """
    Check if a bigram has a stopword at the start or end.
    E.g., 'from data', 'intelligence that', 'مصنوعی است', 'از شاخه'.
    """
    global _stops_en, _stops_fa
    tokens = keyword.lower().split()
    if len(tokens) < 2:
        return False  # Single-word keywords are fine
    if lang == "en":
        if _stops_en is None:
            from api.preprocessing import _get_stopwords_en
            _stops_en = _get_stopwords_en() if _get_stopwords_en() else set()
        stops = _stops_en
    else:
        if _stops_fa is None:
            from api.preprocessing import load_persian_stopwords
            _stops_fa = load_persian_stopwords()
        stops = _stops_fa
    # Check first and last token
    first_is_stop = tokens[0] in stops
    last_is_stop = tokens[-1] in stops
    return first_is_stop or last_is_stop


class TfidfExtractor:
    """
    Loads TF-IDF vectorizers and extracts top keywords from preprocessed text.
    Supports unigram+bigram features for phrase extraction.
    """

    def __init__(self):
        self._en_vectorizer = None
        self._fa_vectorizer = None
        self._en_features = None
        self._fa_features = None

    # ---- Lazy loading ----

    def _load_if_needed(self, lang: str):
        path = TFIDF_VECTORIZER_EN_PATH if lang == "en" else TFIDF_VECTORIZER_FA_PATH
        if lang == "en" and self._en_vectorizer is not None:
            return
        if lang == "fa" and self._fa_vectorizer is not None:
            return

        if os.path.exists(path) and os.path.getsize(path) > 100:
            vec = joblib.load(path)
            feats = vec.get_feature_names_out()
            if lang == "en":
                self._en_vectorizer = vec
                self._en_features = feats
            else:
                self._fa_vectorizer = vec
                self._fa_features = feats

    @property
    def en_loaded(self) -> bool:
        try:
            self._load_if_needed("en")
            return self._en_vectorizer is not None
        except Exception:
            return False

    @property
    def fa_loaded(self) -> bool:
        try:
            self._load_if_needed("fa")
            return self._fa_vectorizer is not None
        except Exception:
            return False

    @property
    def en_vectorizer(self):
        self._load_if_needed("en")
        return self._en_vectorizer

    @property
    def fa_vectorizer(self):
        self._load_if_needed("fa")
        return self._fa_vectorizer

    @property
    def en_features(self):
        self._load_if_needed("en")
        return self._en_features

    @property
    def fa_features(self):
        self._load_if_needed("fa")
        return self._fa_features

    # ---- Extraction ----

    def extract(self, preprocessed_text: str, language: str, top_n: int = 10) -> list:
        """
        Extract top TF-IDF keywords (unigrams + bigrams) from preprocessed text.

        Post-filters stopword-only keywords to avoid returning useless bigrams
        like 'of the' or 'به از' while keeping natural bigrams like 'in data'.
        """
        if not preprocessed_text or not preprocessed_text.strip():
            return []

        vec = self.en_vectorizer if language == "en" else self.fa_vectorizer
        feats = self.en_features if language == "en" else self.fa_features

        if vec is None or feats is None:
            return []

        tfidf_vector = vec.transform([preprocessed_text])
        row = tfidf_vector.toarray().flatten()
        top_indices = np.argsort(row)[::-1][:top_n * 3]  # Extra for filtering

        keywords = []
        seen = set()
        for idx in top_indices:
            if row[idx] <= 0:
                continue
            kw = str(feats[idx])
            if len(kw) <= 1:
                continue
            # Post-filter: skip stopword-only keywords
            if _is_stopword_only(kw, language):
                continue
            # Post-filter: skip multi-word keywords with stopword boundaries
            if ' ' in kw and _has_bad_boundary(kw, language):
                continue
            if kw not in seen:
                seen.add(kw)
                keywords.append({
                    "keyword": kw,
                    "tfidf_score": float(row[idx])
                })
            if len(keywords) >= top_n:
                break

        return keywords
