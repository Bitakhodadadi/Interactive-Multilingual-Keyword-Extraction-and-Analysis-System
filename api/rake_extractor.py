"""
RAKE keyword extraction for English and Persian.

English: uses the rake_nltk library on raw (cleaned) text.
Persian: custom RAKE implementation with extensive stopword-based
         phrase segmentation.
"""

import re
from collections import defaultdict
from typing import Optional

from api.config import MAX_PHRASE_LENGTH, MIN_TEXT_LENGTH_EN
from api.preprocessing import load_persian_rake_stopwords


# ===================================================================
# English: text cleaning before RAKE
# ===================================================================

def prepare_for_rake(text: str) -> str:
    """Clean English raw text before RAKE extraction."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'archive-name:\s*[^\n]*', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'alt-[^\n]*', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'last-modified:\s*[^\n]*', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'version:\s*[^\n]*', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'organization:\s*[^\n]*', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'distribution:\s*[^\n]*', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'keywords:\s*[^\n]*', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'nntp-posting-host:\s*[^\n]*', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'reply-to:\s*[^\n]*', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'lines:\s*\d+', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'mailto:[^\s]+', ' ', text)
    text = re.sub(r'^\s*>.*$', ' ', text, flags=re.MULTILINE)
    text = re.sub(r'in article .*? writes:', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'writes:', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\b\d[\d\s\-]{5,}\b', ' ', text)
    text = re.sub(r'\b[a-z]{1,2}\d[a-z\d]?\s*\d[a-z]{2}\b', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ===================================================================
# English RAKE Extractor
# ===================================================================

class EnglishRakeExtractor:
    def __init__(self):
        from rake_nltk import Rake
        self._rake = Rake()

    def extract(self, text: str, top_n: int = 10) -> list:
        if not text or not text.strip():
            return []
        clean = prepare_for_rake(text)
        if len(clean.strip()) < MIN_TEXT_LENGTH_EN:
            return []
        self._rake.extract_keywords_from_text(clean)
        ranked = self._rake.get_ranked_phrases_with_scores()
        results = []
        for score, phrase in ranked:
            phrase = phrase.strip()
            if len(phrase.split()) > MAX_PHRASE_LENGTH:
                continue
            if re.search(r"\d", phrase):
                continue
            results.append({"keyword": phrase, "rake_score": float(score)})
            if len(results) >= top_n:
                break
        return results


# ===================================================================
# Persian RAKE (custom, with extended stopwords)
# ===================================================================

# Persian punctuation and sentence separators
_PUNCT_FA = re.compile(r'[،؛:\.\!\?\(\)\[\]\{\}"«»„‚…\-–—/+*=×÷<>|\\@#$%^&~`\n\r\t]')


class PersianRakeExtractor:
    """
    Custom RAKE for Persian text using extended stopwords for
    accurate phrase boundary detection.

    Key improvements over the notebook version:
    - Much larger stopword set (verbs, pronouns, functional words)
    - Normalize half-spaces and character variants before processing
    - Filter obviously bad phrases (verb-heavy, too many stopwords)
    """

    def __init__(self):
        self._stopwords: Optional[set] = None

    @property
    def stopwords(self) -> set:
        if self._stopwords is None:
            self._stopwords = load_persian_rake_stopwords()
        return self._stopwords

    def _normalize_text(self, text: str) -> str:
        """Light normalization before RAKE: keep original words but unify spacing."""
        if not isinstance(text, str):
            return ""
        from api.preprocessing import _get_hazm_normalizer
        normalizer = _get_hazm_normalizer()
        text = normalizer.normalize(text)
        # Remove URLs, emails, numbers (they are not useful keywords)
        text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
        text = re.sub(r'\S+@\S+', ' ', text)
        text = re.sub(r'[0-9۰-۹]+', ' ', text)
        # Remove non-Persian non-space characters
        text = re.sub(r'[^؀-ۿ\s‌‍]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _generate_candidate_phrases(self, text: str) -> list:
        """
        Split text by punctuation then by stopwords to get candidate phrases.
        """
        # Split into sentence-like segments on punctuation
        segments = _PUNCT_FA.split(text)
        phrases = []
        for segment in segments:
            words = segment.split()
            current = []
            for word in words:
                word = word.strip()
                if not word:
                    continue
                if word in self.stopwords:
                    if current:
                        phrases.append(current)
                        current = []
                else:
                    current.append(word)
            if current:
                phrases.append(current)
        return phrases

    @staticmethod
    def _calculate_word_scores(phrases: list) -> dict:
        """RAKE word scores: degree / frequency."""
        word_freq = defaultdict(int)
        word_degree = defaultdict(int)
        for phrase in phrases:
            degree = len(phrase) - 1
            for word in phrase:
                word_freq[word] += 1
                word_degree[word] += degree
        for word in word_freq:
            word_degree[word] += word_freq[word]
        return {
            word: word_degree[word] / word_freq[word]
            for word in word_freq
        }

    def _score_phrase(self, phrase_words: list, word_scores: dict, stopwords: set) -> float:
        """
        Score a phrase as sum of its word scores.
        Penalize phrases that contain any stopword (shouldn't happen,
        but acts as a safety check).
        """
        score = 0.0
        for w in phrase_words:
            if w in stopwords:
                return 0.0  # Penalize entirely
            score += word_scores.get(w, 0)
        return score

    def extract(self, text: str, top_n: int = 10) -> list:
        """
        Extract RAKE keywords from Persian raw text.
        Returns list of {"keyword": str, "rake_score": float}.
        """
        if not text or not text.strip():
            return []

        normalized = self._normalize_text(text)
        if len(normalized) < 10:
            return []

        phrases = self._generate_candidate_phrases(normalized)
        if not phrases:
            return []

        word_scores = self._calculate_word_scores(phrases)
        stopwords = self.stopwords

        # Score, filter, deduplicate
        seen = set()
        scored = []

        for phrase in phrases:
            # Length constraint
            if not (1 <= len(phrase) <= MAX_PHRASE_LENGTH):
                continue

            # Build phrase string
            phrase_str = " ".join(phrase)

            # Skip duplicates
            if phrase_str in seen:
                continue

            # Skip phrases with digits
            if re.search(r"\d", phrase_str):
                continue

            # Skip single-word phrases that are actually stopwords
            if len(phrase) == 1 and phrase[0] in stopwords:
                continue

            # Check that the phrase content is meaningful:
            # A meaningful phrase should have at least one content word
            # that isn't just a common suffix/prefix
            all_stop = all(w in stopwords for w in phrase)
            if all_stop:
                continue

            score = self._score_phrase(phrase, word_scores, stopwords)
            if score <= 0:
                continue

            seen.add(phrase_str)
            scored.append({"keyword": phrase_str, "rake_score": float(score)})

        # Sort by score descending
        scored.sort(key=lambda x: x["rake_score"], reverse=True)

        return scored[:top_n]
