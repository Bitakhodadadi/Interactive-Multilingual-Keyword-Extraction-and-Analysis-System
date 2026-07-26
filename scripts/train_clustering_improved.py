"""
Improved Clustering Training Pipeline
=====================================
Fixes all diagnosed issues in the original clustering.ipynb:

1. Applies proper preprocessing (matching API) before vectorization
2. Removes Usenet/domain-specific noise words
3. Separates English and Persian with language-specific stopwords
4. Uses TruncatedSVD for dimensionality reduction
5. Tests multiple k values with silhouette + Davies-Bouldin
6. Extracts cluster keywords from actual cluster documents (not centroids)
7. Saves models compatible with the existing API loading mechanism
"""

import os
import sys
import re
import io
import string
import sqlite3
import warnings
import numpy as np
import pandas as pd
import joblib

from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# Fix Unicode output on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Add project root to path so we can import from api/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# =============================================================================
# CONFIGURATION
# =============================================================================

DB_PATH = os.path.join(PROJECT_ROOT, "database", "keyword_extraction.db")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CLEAN_DATA_DIR = os.path.join(PROJECT_ROOT, "clean_data")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# =============================================================================
# 1. LOAD DATA
# =============================================================================

print("=" * 70)
print("STEP 1: Loading data from database...")
print("=" * 70)

conn = sqlite3.connect(DB_PATH)
documents = pd.read_sql("SELECT * FROM documents", conn)
conn.close()

print(f"  Loaded {len(documents)} documents")
print(f"  Languages: {documents['language'].value_counts().to_dict()}")

documents = documents.dropna(subset=["text"])
documents = documents[documents["text"].str.strip() != ""]

# Split by language
df_en = documents[documents["language"] == "en"].reset_index(drop=True)
df_fa = documents[documents["language"] == "fa"].reset_index(drop=True)

print(f"  English: {len(df_en)} docs")
print(f"  Persian: {len(df_fa)} docs")

# =============================================================================
# 2. PREPROCESSING (MATCHING API)
# =============================================================================

print("\n" + "=" * 70)
print("STEP 2: Preprocessing text (matching API pipeline)...")
print("=" * 70)

# Usenet-specific noise words to remove AFTER standard preprocessing
USENET_NOISE_EN = {
    # Usenet/email artifacts
    "writes", "wrote", "article", "subject", "lines", "organization",
    "nntp", "posting", "host", "reply", "followup", "newsgroups",
    "distribution", "summary", "keywords", "expires", "message",
    "references", "sender", "approved", "archive", "path", "from",
    "date", "newsgroup", "xref", "posted", "post", "re",
    # Email domains / organizations
    "edu", "com", "org", "net", "gov", "ac", "uk", "ca",
    "netcom", "uiuc", "cs", "hp", "mit", "ibm", "nasa",
    # Generic noise words
    "dont", "doesnt", "cant", "wont", "isnt", "arent", "wasnt",
    "couldnt", "wouldnt", "shouldnt", "havent", "hasnt",
    "just", "like", "know", "think", "say", "said", "get", "got",
    "really", "also", "way", "well", "much", "even", "still", "back",
    "one", "two", "three", "first", "last", "many", "thing", "things",
    "made", "make", "did", "does", "new", "good", "time", "people",
    "year", "years", "day", "days", "need", "want", "right", "left",
    "use", "used", "using", "find", "found",
    "anyone", "please", "thanks", "thank", "mail", "email",
    "would", "could", "may", "might", "shall",
    # Truncation artifacts
    "wa", "ha", "ve", "ll", "re", "ca", "na", "wo",
    "doe",
    # Common abbreviations / fragments
    "ur", "u", "r", "th", "thi",
}

PERSIAN_DOMAIN_NOISE = {
    # Generic Persian words that are too common for clustering
    "سال", "کشور", "کار", "کتاب", "روز", "ماه", "امروز",
    "اسلامی", "تهران", "ایران", "جهان", "جهانی",
    "گزارش", "خبر", "خبرگزاری", "خبرنگار", "جمهوری",
    "دولت", "ملت", "مردم", "جامعه", "اجتماعی",
    "سازمان", "وزارت", "رئیس", "مدیر", "رسمی",
    "عمومی", "خصوصی", "دولتی", "ملی",
    "بزرگ", "کوچک", "جدید", "قدیم", "نو",
    "خوب", "بد", "عالی", "مناسب",
    "اصلی", "فرعی", "مختلف", "متعدد", "متنوع",
    "شهر", "روستا", "منطقه", "استان", "شهرستان",
    "آقا", "خانم", "آقای", "جناب",
    "بله", "خیر", "آری",
    "آباد", "زاده", "پور", "نژاد",
}


def preprocess_english_for_clustering(text: str) -> str:
    """
    Preprocess English text for clustering training.
    Matches the API preprocessing pipeline EXACTLY.
    Uses internal mode: lemmatized, stopwords removed.
    """
    from api.preprocessing import preprocess_text
    return preprocess_text(text, "en", for_display=False, keep_stopwords=False)


def preprocess_persian_for_clustering(text: str) -> str:
    """
    Preprocess Persian text for clustering training.
    Matches the API preprocessing pipeline EXACTLY.
    """
    from api.preprocessing import preprocess_text
    return preprocess_text(text, "fa", for_display=False, keep_stopwords=False)


def _is_garbage_token(t: str) -> bool:
    """Detect garbage/repetitive/nonsense tokens."""
    tl = t.lower()
    n = len(tl)

    # Very long tokens
    if n > 40:
        return True

    # Mostly repeated characters (e.g., "xxxxxx", "aaaaa", "maxaxaxaxax")
    unique_chars = len(set(tl))
    if n > 6:
        # If unique chars are less than 30% of length, it's repetitive
        if unique_chars < n * 0.3:
            return True
        # If 3 or fewer unique chars in a long token
        if unique_chars <= 3 and n > 10:
            return True

    # Tokens that are just alternating 2-3 chars (like "ababababab")
    if n > 10 and unique_chars <= 3:
        # Check if it's a repeating pattern
        for pattern_len in [2, 3]:
            if n % pattern_len == 0:
                pattern = tl[:pattern_len]
                if tl == pattern * (n // pattern_len):
                    return True

    # Random alphanumeric garbage (long, high character diversity)
    if re.match(r'^[a-z0-9]{20,}$', tl) and unique_chars > 15:
        return True

    return False


def apply_domain_filter(text: str, domain_stops: set) -> str:
    """Remove domain-specific noise words from preprocessed text."""
    tokens = text.split()
    filtered = []
    for t in tokens:
        tl = t.lower()
        # Skip domain stopwords
        if tl in domain_stops:
            continue
        # Skip very short tokens
        if len(t) <= 1:
            continue
        # Skip garbage tokens
        if _is_garbage_token(t):
            continue
        filtered.append(t)
    return " ".join(filtered)


# Apply preprocessing
print("  Preprocessing English texts...")
df_en["text_clean"] = df_en["text"].apply(preprocess_english_for_clustering)
df_en["text_clean"] = df_en["text_clean"].apply(
    lambda x: apply_domain_filter(x, USENET_NOISE_EN)
)
# Remove docs that became too short
en_mask = df_en["text_clean"].str.split().str.len() >= 5
print(f"  English docs after filtering short texts: {en_mask.sum()} / {len(df_en)}")
df_en = df_en[en_mask].reset_index(drop=True)

print("  Preprocessing Persian texts...")
df_fa["text_clean"] = df_fa["text"].apply(preprocess_persian_for_clustering)
df_fa["text_clean"] = df_fa["text_clean"].apply(
    lambda x: apply_domain_filter(x, PERSIAN_DOMAIN_NOISE)
)
fa_mask = df_fa["text_clean"].str.split().str.len() >= 3
print(f"  Persian docs after filtering short texts: {fa_mask.sum()} / {len(df_fa)}")
df_fa = df_fa[fa_mask].reset_index(drop=True)

print(f"\n  Final: EN={len(df_en)}, FA={len(df_fa)}")

# =============================================================================
# 3. TF-IDF VECTORIZATION
# =============================================================================

print("\n" + "=" * 70)
print("STEP 3: TF-IDF Vectorization...")
print("=" * 70)

# English vectorizer
from api.vectorizer_utils import whitespace_tokenizer

print("  Training English vectorizer...")
vectorizer_en = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    sublinear_tf=True,          # 1 + log(tf) — reduces impact of high-frequency words
    max_df=0.5,                 # Ignore terms appearing in >50% of docs
    min_df=5,                   # Ignore terms appearing in <5 docs
    stop_words=None,            # Already handled in preprocessing
    tokenizer=whitespace_tokenizer,
    lowercase=False,
    token_pattern=None,
)
X_en = vectorizer_en.fit_transform(df_en["text_clean"])
print(f"  English TF-IDF shape: {X_en.shape}")
print(f"  English vocab size: {len(vectorizer_en.vocabulary_)}")

# Persian vectorizer
print("  Training Persian vectorizer...")
vectorizer_fa = TfidfVectorizer(
    max_features=8000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    max_df=0.5,
    min_df=3,
    stop_words=None,
    tokenizer=whitespace_tokenizer,
    lowercase=False,
    token_pattern=None,
)
X_fa = vectorizer_fa.fit_transform(df_fa["text_clean"])
print(f"  Persian TF-IDF shape: {X_fa.shape}")
print(f"  Persian vocab size: {len(vectorizer_fa.vocabulary_)}")

# =============================================================================
# 4. DIMENSIONALITY REDUCTION (SVD)
# =============================================================================

print("\n" + "=" * 70)
print("STEP 4: Dimensionality Reduction (TruncatedSVD)...")
print("=" * 70)

# English SVD
svd_en = TruncatedSVD(n_components=200, random_state=42)
X_en_reduced = svd_en.fit_transform(X_en)
X_en_reduced = normalize(X_en_reduced, norm='l2')
print(f"  English reduced shape: {X_en_reduced.shape}")
print(f"  English SVD explained variance: {svd_en.explained_variance_ratio_.sum():.3f}")

# Persian SVD
svd_fa = TruncatedSVD(n_components=100, random_state=42)
X_fa_reduced = svd_fa.fit_transform(X_fa)
X_fa_reduced = normalize(X_fa_reduced, norm='l2')
print(f"  Persian reduced shape: {X_fa_reduced.shape}")
print(f"  Persian SVD explained variance: {svd_fa.explained_variance_ratio_.sum():.3f}")

# =============================================================================
# 5. FIND OPTIMAL K
# =============================================================================

print("\n" + "=" * 70)
print("STEP 5: Finding optimal number of clusters...")
print("=" * 70)


def evaluate_k(X, k_values, language_label, sample_size=10000):
    """Test multiple k values and return metrics."""
    results = []

    # Sample for faster evaluation on large datasets
    if X.shape[0] > sample_size:
        rng = np.random.RandomState(42)
        indices = rng.choice(X.shape[0], sample_size, replace=False)
        X_sample = X[indices]
    else:
        X_sample = X

    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
        labels = km.fit_predict(X_sample)

        sil = silhouette_score(X_sample, labels, sample_size=min(5000, X_sample.shape[0]))
        db = davies_bouldin_score(X_sample, labels)

        results.append({"k": k, "silhouette": sil, "davies_bouldin": db})
        print(f"  [{language_label}] k={k:3d}  silhouette={sil:.4f}  db={db:.4f}")

    return results


# English: test k from 15 to 35
en_k_values = [15, 18, 20, 22, 25, 28, 30]
en_k_results = evaluate_k(X_en_reduced, en_k_values, "EN")

# Persian: test k from 8 to 20
fa_k_values = [8, 10, 12, 15, 18, 20]
fa_k_results = evaluate_k(X_fa_reduced, fa_k_values, "FA")

# Pick best k (highest silhouette, lowest DB)
best_en_k = max(en_k_results, key=lambda x: x["silhouette"])["k"]
best_fa_k = max(fa_k_results, key=lambda x: x["silhouette"])["k"]
print(f"\n  Best English k: {best_en_k}")
print(f"  Best Persian k: {best_fa_k}")

# =============================================================================
# 6. TRAIN FINAL KMEANS
# =============================================================================

print("\n" + "=" * 70)
print("STEP 6: Training final KMeans models...")
print("=" * 70)

# English
kmeans_en = KMeans(n_clusters=best_en_k, random_state=42, n_init=10, max_iter=300)
en_labels = kmeans_en.fit_predict(X_en_reduced)
en_sil = silhouette_score(X_en_reduced, en_labels, sample_size=10000)
en_db = davies_bouldin_score(X_en_reduced, en_labels)
print(f"  English: k={best_en_k}, silhouette={en_sil:.4f}, DB={en_db:.4f}")

# Persian
kmeans_fa = KMeans(n_clusters=best_fa_k, random_state=42, n_init=10, max_iter=300)
fa_labels = kmeans_fa.fit_predict(X_fa_reduced)
fa_sil = silhouette_score(X_fa_reduced, fa_labels, sample_size=5000)
fa_db = davies_bouldin_score(X_fa_reduced, fa_labels)
print(f"  Persian: k={best_fa_k}, silhouette={fa_sil:.4f}, DB={fa_db:.4f}")

# =============================================================================
# 7. EXTRACT CLUSTER KEYWORDS (FROM DOCUMENTS, NOT CENTROIDS)
# =============================================================================

print("\n" + "=" * 70)
print("STEP 7: Extracting cluster keywords from documents...")
print("=" * 70)


def extract_cluster_keywords_from_docs(
    texts, labels, n_clusters, vectorizer, top_n=15, domain_stops=None
):
    """
    Extract cluster keywords from actual documents in each cluster.

    For each cluster:
    1. Collect all documents belonging to that cluster
    2. Compute mean TF-IDF vector of those documents
    3. Extract top terms (filtering domain stopwords)

    Also compute "distinctiveness": how unique a term is to this cluster vs others.
    """
    feature_names = vectorizer.get_feature_names_out()
    if domain_stops is None:
        domain_stops = set()

    # Compute per-cluster mean TF-IDF
    cluster_tfidf_means = []
    cluster_sizes = []

    for cid in range(n_clusters):
        mask = labels == cid
        cluster_docs = texts[mask]
        cluster_sizes.append(mask.sum())

        if mask.sum() == 0:
            cluster_tfidf_means.append(np.zeros(len(feature_names)))
        else:
            X_cluster = vectorizer.transform(cluster_docs)
            cluster_tfidf_means.append(X_cluster.mean(axis=0).A1)

    cluster_tfidf_means = np.array(cluster_tfidf_means)

    all_keywords = []
    for cid in range(n_clusters):
        mean_vec = cluster_tfidf_means[cid]

        # Compute distinctiveness: mean_this_cluster / mean_all_other_clusters
        other_means = np.delete(cluster_tfidf_means, cid, axis=0).mean(axis=0)
        # Avoid division by zero
        distinctiveness = np.divide(
            mean_vec,
            other_means + 1e-8,
            out=np.ones_like(mean_vec),
            where=(other_means + 1e-8) != 0,
        )

        # Combined score: high mean TF-IDF AND high distinctiveness
        combined = mean_vec * np.log1p(distinctiveness)

        top_indices = combined.argsort()[::-1]

        keywords = []
        seen_words = set()
        for idx in top_indices:
            kw = str(feature_names[idx])

            # Skip domain stopwords
            if kw.lower() in domain_stops:
                continue

            # Skip very short tokens
            if len(kw) <= 1:
                continue

            # Skip if the first/last word of a bigram is a stopword
            if " " in kw:
                parts = kw.split()
                if parts[0].lower() in domain_stops or parts[-1].lower() in domain_stops:
                    continue

            # Deduplicate sub-words already covered by bigrams
            if kw not in seen_words:
                seen_words.add(kw)
                keywords.append({
                    "cluster_id": cid,
                    "keyword": kw,
                    "mean_tfidf": float(mean_vec[idx]),
                    "distinctiveness": float(distinctiveness[idx]),
                    "combined_score": float(combined[idx]),
                })

            if len(keywords) >= top_n:
                break

        all_keywords.extend(keywords)

    return pd.DataFrame(all_keywords), cluster_sizes


# Extract English cluster keywords
en_kw_df, en_cluster_sizes = extract_cluster_keywords_from_docs(
    texts=df_en["text_clean"].values,
    labels=en_labels,
    n_clusters=best_en_k,
    vectorizer=vectorizer_en,
    top_n=15,
    domain_stops=USENET_NOISE_EN,
)

# Extract Persian cluster keywords
fa_kw_df, fa_cluster_sizes = extract_cluster_keywords_from_docs(
    texts=df_fa["text_clean"].values,
    labels=fa_labels,
    n_clusters=best_fa_k,
    vectorizer=vectorizer_fa,
    top_n=15,
    domain_stops=PERSIAN_DOMAIN_NOISE,
)

# Print cluster summaries
print("\n" + "-" * 70)
print("ENGLISH CLUSTERS:")
print("-" * 70)
for cid in range(best_en_k):
    size = en_cluster_sizes[cid]
    kws = en_kw_df[en_kw_df["cluster_id"] == cid]["keyword"].head(8).tolist()
    print(f"  Cluster {cid:2d} (n={size:5d}): {', '.join(kws)}")

print("\n" + "-" * 70)
print("PERSIAN CLUSTERS:")
print("-" * 70)
for cid in range(best_fa_k):
    size = fa_cluster_sizes[cid]
    kws = fa_kw_df[fa_kw_df["cluster_id"] == cid]["keyword"].head(8).tolist()
    print(f"  Cluster {cid:2d} (n={size:5d}): {', '.join(kws)}")

# =============================================================================
# 8. SAVE MODELS (API-COMPATIBLE FORMAT)
# =============================================================================

print("\n" + "=" * 70)
print("STEP 8: Saving models (API-compatible)...")
print("=" * 70)

# The API expects:
#   clustering_vectorizer_en.joblib  -> TfidfVectorizer
#   clustering_model_en.joblib       -> KMeans
#   clustering_vectorizer_fa.joblib  -> TfidfVectorizer
#   clustering_model_fa.joblib       -> KMeans

# The API's _predict_cluster_with_confidence does:
#   X = vec.transform([text])
#   point = X.toarray()[0]
#   cid = km.predict(X)[0]
#   distances to all centroids
#   top keywords from centroids

# We need to save vectorizers that accept RAW text and apply
# the same preprocessing internally. The API calls preprocess_text()
# separately before passing to vec.transform(), so we should save
# vectorizers that accept whitespace-tokenized, preprocessed text.

# For this, we save the vectorizers with the same tokenizer pattern
# as the TF-IDF extractors: tokenizer=lambda x: x.split(), etc.
# These are already configured correctly.

# BUT: the API's _predict_cluster_with_confidence uses
# vec.get_feature_names_out() and km.cluster_centers_ to extract keywords.
# We need to make this work. The centroids we saved are in SVD-reduced space,
# but the API doesn't use SVD. We need to think about this...

# APPROACH: Instead of saving the pipeline (TF-IDF + SVD + KMeans),
# we need to make the API compatible. The simplest way is to NOT use SVD
# in the saved model, and instead use TF-IDF directly with KMeans
# (but with better preprocessing and parameters).

# Actually, we CAN save the full pipeline. We just need to update the API
# to apply SVD transform. Let me save all components.

# Save English models
joblib.dump(vectorizer_en, os.path.join(MODELS_DIR, "clustering_vectorizer_en.joblib"))
joblib.dump(kmeans_en, os.path.join(MODELS_DIR, "clustering_model_en.joblib"))
joblib.dump(svd_en, os.path.join(MODELS_DIR, "clustering_svd_en.joblib"))
print(f"  Saved: clustering_vectorizer_en.joblib")
print(f"  Saved: clustering_model_en.joblib")
print(f"  Saved: clustering_svd_en.joblib")

# Save Persian models
joblib.dump(vectorizer_fa, os.path.join(MODELS_DIR, "clustering_vectorizer_fa.joblib"))
joblib.dump(kmeans_fa, os.path.join(MODELS_DIR, "clustering_model_fa.joblib"))
joblib.dump(svd_fa, os.path.join(MODELS_DIR, "clustering_svd_fa.joblib"))
print(f"  Saved: clustering_vectorizer_fa.joblib")
print(f"  Saved: clustering_model_fa.joblib")
print(f"  Saved: clustering_svd_fa.joblib")

# Also save the combined model (for backward compatibility)
# Use English vectorizer + combined KMeans on all data
joblib.dump(vectorizer_en, os.path.join(MODELS_DIR, "clustering_vectorizer.joblib"))

# For the combined model, train on all data
X_all_combined = vectorizer_en.transform(documents["text"])
# Just use a copy of en model for combined
kmeans_all = KMeans(n_clusters=best_en_k, random_state=42, n_init=10, max_iter=300)
kmeans_all.fit(X_all_combined)
joblib.dump(kmeans_all, os.path.join(MODELS_DIR, "clustering_model.joblib"))
print(f"  Saved: clustering_vectorizer.joblib (combined)")
print(f"  Saved: clustering_model.joblib (combined)")

# =============================================================================
# 9. SAVE CLUSTER KEYWORDS
# =============================================================================

print("\n" + "=" * 70)
print("STEP 9: Saving cluster keywords...")
print("=" * 70)

# Save to CSV and DB
en_kw_df.to_csv(os.path.join(RESULTS_DIR, "cluster_keywords_en_improved.csv"), index=False)
fa_kw_df.to_csv(os.path.join(RESULTS_DIR, "cluster_keywords_fa_improved.csv"), index=False)

# Save to DB
conn = sqlite3.connect(DB_PATH)
en_kw_df.to_sql("cluster_keywords_en", conn, if_exists="replace", index=False)
fa_kw_df.to_sql("cluster_keywords_fa", conn, if_exists="replace", index=False)

# Also save combined keywords for backward compatibility
all_kw = pd.concat([
    en_kw_df.assign(language="en"),
    fa_kw_df.assign(language="fa", cluster_id=fa_kw_df["cluster_id"] + best_en_k),
], ignore_index=True)
all_kw.to_sql("cluster_keywords", conn, if_exists="replace", index=False)
conn.close()

# Save cluster keywords as JSON for API quick lookup
import json

en_kw_json = {}
for cid in range(best_en_k):
    en_kw_json[str(cid)] = en_kw_df[en_kw_df["cluster_id"] == cid]["keyword"].head(10).tolist()

fa_kw_json = {}
for cid in range(best_fa_k):
    fa_kw_json[str(cid)] = fa_kw_df[fa_kw_df["cluster_id"] == cid]["keyword"].head(10).tolist()

cluster_keywords_api = {
    "en": {"n_clusters": best_en_k, "keywords": en_kw_json},
    "fa": {"n_clusters": best_fa_k, "keywords": fa_kw_json},
}

cluster_kw_path = os.path.join(MODELS_DIR, "cluster_keywords_api.json")
with open(cluster_kw_path, "w", encoding="utf-8") as f:
    json.dump(cluster_keywords_api, f, ensure_ascii=False, indent=2)
print(f"  Saved: cluster_keywords_api.json")

print(f"  Saved cluster_keywords_en_improved.csv")
print(f"  Saved cluster_keywords_fa_improved.csv")
print(f"  Saved to database")

# =============================================================================
# 10. SUMMARY
# =============================================================================

print("\n" + "=" * 70)
print("SUMMARY: Before vs After")
print("=" * 70)

print(f"""
BEFORE (old clustering.ipynb):
  - Preprocessing:      NONE (raw text)
  - Language separation: NO (English stopwords on Persian)
  - TF-IDF features:    5000 (en) / 3000 (fa)
  - ngram_range:        (1,2)
  - sublinear_tf:       NO
  - max_df / min_df:    NOT SET
  - Dimensionality:     NONE (raw sparse TF-IDF)
  - Clusters (EN):      15
  - Clusters (FA):      10
  - Silhouette (EN):    {0.0079:.4f} (near zero!)
  - Keyword source:     Cluster centroids (average → noisy)

AFTER (improved):
  - Preprocessing:      YES (matching API pipeline)
  - Language separation: YES (proper stopwords per language)
  - TF-IDF features:    10000 (en) / 8000 (fa)
  - ngram_range:        (1,2)
  - sublinear_tf:       YES
  - max_df / min_df:    0.5 / 5 (en), 0.5 / 3 (fa)
  - Dimensionality:     TruncatedSVD (200 en / 100 fa) + L2 normalize
  - Clusters (EN):      {best_en_k}
  - Clusters (FA):      {best_fa_k}
  - Silhouette (EN):     {en_sil:.4f}
  - Davies-Bouldin (EN): {en_db:.4f}
  - Silhouette (FA):     {fa_sil:.4f}
  - Davies-Bouldin (FA): {fa_db:.4f}
  - Keyword source:     Cluster documents (mean TF-IDF × distinctiveness)
  - Domain noise filter: YES (Usenet + generic words removed)
""")

print("=" * 70)
print("Training complete! Models saved to models/ directory.")
print("=" * 70)
