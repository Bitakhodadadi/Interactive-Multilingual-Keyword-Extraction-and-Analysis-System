"""
Module-level tokenizer for TF-IDF vectorizer pickling.

The whitespace_tokenizer MUST be defined in a proper module
(not __main__ or a lambda) so that joblib can serialize and
deserialize TfidfVectorizer objects correctly.
"""


def whitespace_tokenizer(text):
    """Whitespace-based tokenizer for already-preprocessed texts."""
    return text.split()
