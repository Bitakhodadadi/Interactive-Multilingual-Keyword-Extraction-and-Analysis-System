"""
Retrain all models with correct ngram construction.

Key fix: Preprocessing keeps stopwords so ngrams are formed from
naturally adjacent words. TfidfVectorizer filters stopwords AFTER
ngram construction, avoiding artificial bigrams like "pattern data".
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

from api.config import (
    CLEAN_DATA_PATH, MODELS_DIR,
    TFIDF_VECTORIZER_EN_PATH, TFIDF_VECTORIZER_FA_PATH,
)
from api.vectorizer_utils import whitespace_tokenizer
from api.preprocessing import (
    preprocess_text_en, preprocess_text_fa, _clean_lemma,
    get_english_stopwords_list, get_persian_stopwords_list,
)

# Paths
CLUSTERING_MODEL_EN = os.path.join(MODELS_DIR, "clustering_model_en.joblib")
CLUSTERING_MODEL_FA = os.path.join(MODELS_DIR, "clustering_model_fa.joblib")
CLUSTERING_VECTORIZER_EN = os.path.join(MODELS_DIR, "clustering_vectorizer_en.joblib")
CLUSTERING_VECTORIZER_FA = os.path.join(MODELS_DIR, "clustering_vectorizer_fa.joblib")
# Legacy combined paths
CLUSTERING_MODEL_PATH = os.path.join(MODELS_DIR, "clustering_model.joblib")
CLUSTERING_VECTORIZER_PATH = os.path.join(MODELS_DIR, "clustering_vectorizer.joblib")

# Domain-specific words to exclude from cluster labels
EN_DOMAIN_STOPS = {
    'just', 'like', 'know', 'don', 'new', 'good', 'time', 'people',
    'does', 'thing', 'made', 'make', 'did', 'got', 'say', 'said',
    'really', 'also', 'way', 'think', 'well', 'much', 'back',
    'edu', 'com', 'writes', 'article', 'subject', 'lines', 'wrote',
    'thanks', 'does', 'anyone', 'mail', 'email', 'university',
    'use', 'used', 'using', 'get', 'go', 'see', 'even', 'still',
    'us', 'would', 'could', 'may', 'might', 'one', 'two', 'three',
    'first', 'last', 'many', 'year', 'years', 'day', 'days',
    'need', 'want', 'right', 'left', 'found', 'find',
}
FA_DOMAIN_STOPS = {
    'سال', 'کشور', 'کار', 'کتاب', 'روز', 'ماه', 'امروز', 'دیروز',
    'اسلامی', 'تهران', 'ایران', 'جهان', 'جهانی', 'بین‌الملل', 'بین',
    'گزارش', 'خبر', 'خبرگزاری', 'خبرنگار', 'جمهوری',
    'دولت', 'ملت', 'مردم', 'جامعه', 'اجتماعی',
    'سازمان', 'وزارت', 'رئیس', 'مدیر', 'رسمی',
    'عمومی', 'خصوصی', 'دولتی', 'ملی',
    'بزرگ', 'کوچک', 'جدید', 'قدیم', 'نو', 'کهنه',
    'زیبا', 'خوب', 'بد', 'عالی', 'مناسب', 'نامناسب',
    'اصلی', 'فرعی', 'مختلف', 'متعدد', 'متنوع',
    'شهر', 'روستا', 'منطقه', 'استان', 'شهرستان',
    'آقا', 'خانم', 'آقای', 'جناب', 'سرکار',
    'بله', 'خیر', 'آری', 'بلی',
    'آباد', 'زاده', 'پور', 'نژاد',
}


def _preprocess_corpus(raw_texts: pd.Series, lang: str) -> list:
    """Preprocess corpus keeping stopwords for proper ngram formation."""
    results = []
    for text in raw_texts:
        if lang == 'en':
            ppt = preprocess_text_en(str(text), keep_stopwords=True)
        else:
            ppt = preprocess_text_fa(str(text), keep_stopwords=True)
        results.append(ppt if ppt else " ")
    return results


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # ---- Load data ----
    print("Loading raw data for proper preprocessing...")
    # We need RAW text to re-preprocess with keep_stopwords=True
    df_en_raw = pd.read_csv(os.path.join(
        os.path.dirname(CLEAN_DATA_PATH), "english_raw.csv"
    ))
    df_fa_raw = pd.read_csv(os.path.join(
        os.path.dirname(CLEAN_DATA_PATH), "persian_raw.csv"
    ))
    print(f"English raw: {len(df_en_raw)}, Persian raw: {len(df_fa_raw)}")

    # ---- Preprocess with keep_stopwords=True ----
    print("\nPreprocessing English corpus (keep_stopwords=True)...")
    en_corpus = _preprocess_corpus(df_en_raw['text'], 'en')
    print(f"  Sample: {en_corpus[0][:200]}...")

    print("\nPreprocessing Persian corpus (keep_stopwords=True)...")
    fa_corpus = _preprocess_corpus(df_fa_raw['text'], 'fa')
    print(f"  Sample length: {len(fa_corpus[0])} chars")

    # ================================================================
    # 1. English TF-IDF (ngram 1-2, NO stop_words - post-filter instead)
    # ================================================================
    print("\n[1/4] Training English TF-IDF (1,2)-grams (post-filter stopwords)...")
    vec_en = TfidfVectorizer(
        tokenizer=whitespace_tokenizer,
        ngram_range=(1, 2),
        lowercase=False,
        preprocessor=None,
        token_pattern=None,
        max_df=0.7,
        min_df=2,
    )
    vec_en.fit(en_corpus)
    print(f"  Features: {len(vec_en.vocabulary_):,}")
    joblib.dump(vec_en, TFIDF_VECTORIZER_EN_PATH)
    print(f"  Saved: {TFIDF_VECTORIZER_EN_PATH}")

    # ================================================================
    # 2. Persian TF-IDF (ngram 1-2, NO stop_words - post-filter instead)
    # ================================================================
    print("\n[2/4] Training Persian TF-IDF (1,2)-grams (post-filter stopwords)...")
    vec_fa = TfidfVectorizer(
        tokenizer=whitespace_tokenizer,
        ngram_range=(1, 2),
        lowercase=False,
        preprocessor=None,
        token_pattern=None,
        min_df=1,
    )
    vec_fa.fit(fa_corpus)
    print(f"  Features: {len(vec_fa.vocabulary_):,}")
    joblib.dump(vec_fa, TFIDF_VECTORIZER_FA_PATH)
    print(f"  Saved: {TFIDF_VECTORIZER_FA_PATH}")

    # ================================================================
    # 3. English Clustering — explore k values, use domain stopwords
    # ================================================================
    print("\n[3/4] Training English clustering...")

    # Also preprocess without stopwords for clustering (cleaner features)
    en_corpus_clean = [preprocess_text_en(t, keep_stopwords=True) for t in df_en_raw['text']]

    cvec_en = TfidfVectorizer(
        max_features=5000,
        stop_words=get_english_stopwords_list(),
        ngram_range=(1, 2),
    )
    X_en = cvec_en.fit_transform(en_corpus_clean)
    print(f"  Matrix: {X_en.shape}")

    # Try different k values
    best_k, best_score = 10, -1
    for k in [6, 8, 10, 12, 15]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_en)
        sil = silhouette_score(X_en[:5000], labels[:5000], sample_size=5000)
        db = davies_bouldin_score(X_en[:5000].toarray(), labels[:5000])
        print(f"    k={k}: silhouette={sil:.4f}, davies-bouldin={db:.4f}")
        if sil > best_score:
            best_score = sil
            best_k = k

    print(f"  Best k={best_k} (silhouette={best_score:.4f})")

    # Train with best k
    km_en = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    km_en.fit(X_en)

    joblib.dump(cvec_en, CLUSTERING_VECTORIZER_EN)
    joblib.dump(km_en, CLUSTERING_MODEL_EN)

    # Extract clean cluster keywords (filter domain stopwords)
    en_feats = cvec_en.get_feature_names_out()
    en_centers = km_en.cluster_centers_
    print("  English cluster top words (filtered):")
    for cid in range(best_k):
        top_idx = en_centers[cid].argsort()[-15:][::-1]
        words = [en_feats[i] for i in top_idx
                 if en_feats[i].lower() not in EN_DOMAIN_STOPS
                 and len(en_feats[i]) > 2][:5]
        print(f"    cluster_{cid}: {words}")

    # ================================================================
    # 4. Persian Clustering
    # ================================================================
    print("\n[4/4] Training Persian clustering...")

    fa_corpus_clean = [preprocess_text_fa(t, keep_stopwords=True) for t in df_fa_raw['text']]

    cvec_fa = TfidfVectorizer(
        max_features=3000,
        stop_words=get_persian_stopwords_list(),
        ngram_range=(1, 2),
        tokenizer=whitespace_tokenizer,
        lowercase=False,
        preprocessor=None,
        token_pattern=None,
    )
    X_fa = cvec_fa.fit_transform(fa_corpus_clean)
    print(f"  Matrix: {X_fa.shape}")

    best_k_fa, best_score_fa = 10, -1
    for k in [6, 8, 10, 12]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_fa)
        sil = silhouette_score(X_fa.toarray()[:3000], labels[:3000], sample_size=3000)
        db = davies_bouldin_score(X_fa.toarray()[:3000], labels[:3000])
        print(f"    k={k}: silhouette={sil:.4f}, davies-bouldin={db:.4f}")
        if sil > best_score_fa:
            best_score_fa = sil
            best_k_fa = k

    print(f"  Best k={best_k_fa} (silhouette={best_score_fa:.4f})")

    km_fa = KMeans(n_clusters=best_k_fa, random_state=42, n_init=10)
    km_fa.fit(X_fa)

    joblib.dump(cvec_fa, CLUSTERING_VECTORIZER_FA)
    joblib.dump(km_fa, CLUSTERING_MODEL_FA)

    fa_feats = cvec_fa.get_feature_names_out()
    fa_centers = km_fa.cluster_centers_
    print("  Persian cluster top words (filtered):")
    fa_data = []
    for cid in range(best_k_fa):
        top_idx = fa_centers[cid].argsort()[-15:][::-1]
        words = [fa_feats[i] for i in top_idx
                 if fa_feats[i] not in FA_DOMAIN_STOPS
                 and len(fa_feats[i]) > 2][:5]
        fa_data.append(f"    cluster_{cid}: {words}")
    # Write Persian cluster data to avoid Unicode issues
    with open(os.path.join(MODELS_DIR, '_fa_clusters.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(fa_data))
    print(f"  Saved cluster info to models/_fa_clusters.txt")

    # Save combined (legacy)
    cvec_all = TfidfVectorizer(max_features=5000, stop_words="english", ngram_range=(1, 2))
    X_all = cvec_all.fit_transform(en_corpus[:10000] + fa_corpus[:1000])
    km_all = KMeans(n_clusters=10, random_state=42, n_init=10)
    km_all.fit(X_all)
    joblib.dump(cvec_all, CLUSTERING_VECTORIZER_PATH)
    joblib.dump(km_all, CLUSTERING_MODEL_PATH)

    print("\nAll models trained and saved.")


if __name__ == "__main__":
    main()
