"""
Central configuration for the Keyword Extraction API.
All paths are resolved relative to this file's location.
"""

import os

# --- Project Root ---
_API_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_API_DIR)

# --- Directory Paths ---
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CLEAN_DATA_DIR = os.path.join(PROJECT_ROOT, "clean_data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
DATABASE_DIR = os.path.join(PROJECT_ROOT, "database")

# --- File Paths ---
DB_PATH = os.path.join(DATABASE_DIR, "keyword_extraction.db")
PERSIAN_STOPWORDS_PATH = os.path.join(DATA_DIR, "persian", "persian_stopwords.txt")
CLEAN_DATA_PATH = os.path.join(CLEAN_DATA_DIR, "all_texts.json")

# --- Model Paths ---
TFIDF_VECTORIZER_EN_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer_en.joblib")
TFIDF_VECTORIZER_FA_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer_fa.joblib")
CLUSTERING_MODEL_PATH = os.path.join(MODELS_DIR, "clustering_model.joblib")
CLUSTERING_VECTORIZER_PATH = os.path.join(MODELS_DIR, "clustering_vectorizer.joblib")
CLUSTERING_MODEL_EN = os.path.join(MODELS_DIR, "clustering_model_en.joblib")
CLUSTERING_VECTORIZER_EN = os.path.join(MODELS_DIR, "clustering_vectorizer_en.joblib")
CLUSTERING_MODEL_FA = os.path.join(MODELS_DIR, "clustering_model_fa.joblib")
CLUSTERING_VECTORIZER_FA = os.path.join(MODELS_DIR, "clustering_vectorizer_fa.joblib")
CLUSTERING_SVD_EN = os.path.join(MODELS_DIR, "clustering_svd_en.joblib")
CLUSTERING_SVD_FA = os.path.join(MODELS_DIR, "clustering_svd_fa.joblib")
CLUSTER_KEYWORDS_JSON = os.path.join(MODELS_DIR, "cluster_keywords_api.json")

# --- Fusion Parameters ---
ALPHA = 0.5  # weight for TF-IDF in fusion: alpha*TFIDF + (1-alpha)*RAKE
DEFAULT_TOP_N = 10
MAX_PHRASE_LENGTH = 5  # max words in a RAKE keyphrase
MIN_TEXT_LENGTH_EN = 20  # minimum text length for English RAKE

# --- Language Detection ---
PERSIAN_CHAR_RATIO_THRESHOLD = 0.30  # if > 30% Persian chars, classify as Persian
