"""
Language detection for English/Persian text.

Uses character-range heuristics to distinguish Persian (Arabic-script)
from English (Latin-script) text. This mirrors the Persian character
filtering logic used in the preprocessing pipeline.
"""

from api.config import PERSIAN_CHAR_RATIO_THRESHOLD


def detect_language(text: str) -> str:
    """
    Detect whether the given text is English or Persian.

    Algorithm:
    - Count characters in the Persian/Arabic Unicode block (U+0600-U+06FF)
      and ZWNJ (U+200C).
    - Count total alphabetic characters (any script).
    - If Persian characters make up > PERSIAN_CHAR_RATIO_THRESHOLD of all
      alphabetic characters, classify as Persian ("fa"); otherwise English ("en").

    Returns "en" or "fa".
    """
    if not text or not text.strip():
        return "en"

    persian_count = 0
    total_alpha = 0

    for ch in text:
        if '؀' <= ch <= 'ۿ' or ch == '‌':
            persian_count += 1
        if ch.isalpha():
            total_alpha += 1

    if total_alpha == 0:
        return "en"

    ratio = persian_count / total_alpha

    return "fa" if ratio > PERSIAN_CHAR_RATIO_THRESHOLD else "en"
