"""
FastAPI application for the Bilingual Keyword Extraction API.

Provides endpoints for text analysis with keyword extraction
using RAKE, TF-IDF, and score fusion for English and Persian texts.
"""

import os
import sys
import time
import logging
import numpy as np
from contextlib import asynccontextmanager
from typing import Optional

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware

from api.config import (
    DB_PATH,
    CLUSTERING_MODEL_EN,
    CLUSTERING_VECTORIZER_EN,
    CLUSTERING_SVD_EN,
    CLUSTERING_MODEL_FA,
    CLUSTERING_VECTORIZER_FA,
    CLUSTERING_SVD_FA,
    CLUSTER_KEYWORDS_JSON,
)
from api.models import (
    AnalyzeRequest,
    AnalyzeResponse,
    KeywordItem,
    ClusterInfo,
    HealthResponse,
    RootResponse,
)
from api.preprocessing import preprocess_text
from api.rake_extractor import EnglishRakeExtractor, PersianRakeExtractor
from api.tfidf_extractor import TfidfExtractor
from api.fusion import fuse_keywords
from api.language_detector import detect_language
from api.database import (
    save_analysis,
    get_cluster_keywords,
    get_db_size_mb,
    is_db_connected,
    _generate_doc_id,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("keyword_api")

# ===================================================================
# Global singletons (populated at startup)
# ===================================================================

_en_rake: Optional[EnglishRakeExtractor] = None
_fa_rake: Optional[PersianRakeExtractor] = None
_tfidf: Optional[TfidfExtractor] = None

# Per-language clustering
_cluster_en = None   # {"vectorizer": ..., "model": ..., "centroids": ...}
_cluster_fa = None

# Domain stopwords to exclude from cluster labels
_EN_DOMAIN_STOPS = {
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
_FA_DOMAIN_STOPS = {
    'سال', 'کشور', 'کار', 'کتاب', 'روز', 'ماه', 'امروز',
    'اسلامی', 'تهران', 'ایران', 'جهان', 'جهانی',
    'گزارش', 'خبر', 'خبرگزاری', 'خبرنگار', 'جمهوری',
    'دولت', 'ملت', 'مردم', 'جامعه', 'اجتماعی',
    'سازمان', 'وزارت', 'رئیس', 'مدیر', 'رسمی',
    'عمومی', 'خصوصی', 'دولتی', 'ملی',
    'بزرگ', 'کوچک', 'جدید', 'قدیم', 'نو',
    'خوب', 'بد', 'عالی', 'مناسب',
    'اصلی', 'فرعی', 'مختلف', 'متعدد', 'متنوع',
    'شهر', 'روستا', 'منطقه', 'استان', 'شهرستان',
    'آقا', 'خانم', 'آقای', 'جناب',
    'بله', 'خیر', 'آری',
    'آباد', 'زاده', 'پور', 'نژاد',
}

_models_status = {
    "tfidf_en": False, "tfidf_fa": False,
    "rake_en": False, "rake_fa": False,
    "clustering_en": False, "clustering_fa": False,
}


def _load_clustering():
    """Load per-language clustering models (TF-IDF + SVD + KMeans) and precomputed keywords."""
    global _cluster_en, _cluster_fa
    import joblib
    import json

    # Load precomputed cluster keywords (from improved training)
    _cluster_kw = {"en": {}, "fa": {}}
    if os.path.exists(CLUSTER_KEYWORDS_JSON):
        try:
            with open(CLUSTER_KEYWORDS_JSON, "r", encoding="utf-8") as f:
                _cluster_kw = json.load(f)
            logger.info("Loaded precomputed cluster keywords from JSON")
        except Exception as e:
            logger.warning(f"Failed to load cluster keywords JSON: {e}")

    # English clustering
    if os.path.exists(CLUSTERING_VECTORIZER_EN) and os.path.exists(CLUSTERING_MODEL_EN):
        try:
            vec = joblib.load(CLUSTERING_VECTORIZER_EN)
            km = joblib.load(CLUSTERING_MODEL_EN)
            svd = None
            if os.path.exists(CLUSTERING_SVD_EN):
                svd = joblib.load(CLUSTERING_SVD_EN)
                logger.info("Loaded EN SVD model")
            # Precomputed keywords
            precomp_kw = _cluster_kw.get("en", {}).get("keywords", {})
            _cluster_en = {
                "vectorizer": vec,
                "model": km,
                "svd": svd,
                "centroids": km.cluster_centers_,
                "n_clusters": km.n_clusters,
                "precomputed_keywords": precomp_kw,
            }
            _models_status["clustering_en"] = True
            logger.info(f"[OK] EN clustering: k={km.n_clusters}, svd={'yes' if svd else 'no'}, "
                       f"precomp_kw={len(precomp_kw)} clusters")
        except Exception as e:
            logger.warning(f"Failed to load EN clustering: {e}")

    # Persian clustering
    if os.path.exists(CLUSTERING_VECTORIZER_FA) and os.path.exists(CLUSTERING_MODEL_FA):
        try:
            vec = joblib.load(CLUSTERING_VECTORIZER_FA)
            km = joblib.load(CLUSTERING_MODEL_FA)
            svd = None
            if os.path.exists(CLUSTERING_SVD_FA):
                svd = joblib.load(CLUSTERING_SVD_FA)
                logger.info("Loaded FA SVD model")
            precomp_kw = _cluster_kw.get("fa", {}).get("keywords", {})
            _cluster_fa = {
                "vectorizer": vec,
                "model": km,
                "svd": svd,
                "centroids": km.cluster_centers_,
                "n_clusters": km.n_clusters,
                "precomputed_keywords": precomp_kw,
            }
            _models_status["clustering_fa"] = True
            logger.info(f"[OK] FA clustering: k={km.n_clusters}, svd={'yes' if svd else 'no'}, "
                       f"precomp_kw={len(precomp_kw)} clusters")
        except Exception as e:
            logger.warning(f"Failed to load FA clustering: {e}")


def _predict_cluster_with_confidence(text: str, language: str) -> dict:
    """
    Predict cluster with confidence score.

    Pipeline: TF-IDF → SVD → L2 normalize → KMeans predict
    Uses precomputed cluster keywords from training.

    Returns {"cluster_id": int|None, "confidence": float, "status": str,
             "keywords": list[str]}
    """
    cluster = _cluster_en if language == "en" else _cluster_fa
    result = {"cluster_id": None, "confidence": 0.0,
              "status": "low_confidence", "keywords": []}

    if cluster is None:
        return result

    try:
        vec = cluster["vectorizer"]
        km = cluster["model"]
        svd = cluster.get("svd")
        centroids = cluster["centroids"]
        n_clusters = cluster["n_clusters"]
        precomp_kw = cluster.get("precomputed_keywords", {})

        # Step 1: Transform text to TF-IDF space
        X = vec.transform([text])

        # Step 2: Apply SVD reduction (if available)
        if svd is not None:
            X_reduced = svd.transform(X)
            from sklearn.preprocessing import normalize as sk_normalize
            point = sk_normalize(X_reduced, norm='l2')[0]
        else:
            point = X.toarray()[0]

        # Step 3: Predict cluster
        cid = int(km.predict([point])[0])

        # Step 4: Calculate confidence (distance-based in the space KMeans was trained on)
        distances = np.array([
            np.linalg.norm(point - centroids[i])
            for i in range(n_clusters)
        ])

        nearest = distances[cid]
        mean_dist = distances.mean()
        std_dist = distances.std()

        # Confidence: how many stds is nearest below the mean?
        if std_dist > 0:
            z_score = (mean_dist - nearest) / std_dist
        else:
            z_score = 0.0

        # Map z-score to [0,1]
        confidence = 1.0 / (1.0 + np.exp(-2.5 * (z_score - 0.5)))

        # Threshold: require moderate confidence
        if confidence < 0.35:
            result["status"] = "low_confidence"
            return result

        # Step 5: Get cluster keywords (precomputed preferred, fallback to centroids)
        cid_str = str(cid)
        if cid_str in precomp_kw and precomp_kw[cid_str]:
            keywords = precomp_kw[cid_str]
        else:
            # Fallback: extract from centroids (old method, for backward compat)
            feature_names = vec.get_feature_names_out()
            top_idx = centroids[cid].argsort()[-20:][::-1]
            domain_stops = _EN_DOMAIN_STOPS if language == "en" else _FA_DOMAIN_STOPS
            keywords = [
                str(feature_names[i]) for i in top_idx
                if str(feature_names[i]).lower() not in domain_stops
                and len(str(feature_names[i])) > 2
            ][:10]

        result.update({
            "cluster_id": cid,
            "confidence": round(float(confidence), 4),
            "status": "ok",
            "keywords": keywords,
        })
        return result

    except Exception:
        return result


# ===================================================================
# Lifespan
# ===================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _en_rake, _fa_rake, _tfidf

    logger.info("=" * 60)
    logger.info("Starting Keyword Extraction API...")

    # RAKE
    try:
        _en_rake = EnglishRakeExtractor()
        _models_status["rake_en"] = True
        logger.info("[OK] English RAKE")
    except Exception as e:
        logger.warning(f"[SKIP] English RAKE: {e}")

    try:
        _fa_rake = PersianRakeExtractor()
        _models_status["rake_fa"] = True
        logger.info("[OK] Persian RAKE")
    except Exception as e:
        logger.warning(f"[SKIP] Persian RAKE: {e}")

    # TF-IDF
    try:
        _tfidf = TfidfExtractor()
        _ = _tfidf.en_vectorizer
        _models_status["tfidf_en"] = True
        _ = _tfidf.fa_vectorizer
        _models_status["tfidf_fa"] = True
        logger.info("[OK] TF-IDF vectorizers (EN + FA)")
    except Exception as e:
        logger.warning(f"[SKIP] TF-IDF: {e}")

    # Clustering (per-language)
    _load_clustering()
    logger.info(f"[{'OK' if _models_status['clustering_en'] else '--'}] EN clustering")
    logger.info(f"[{'OK' if _models_status['clustering_fa'] else '--'}] FA clustering")

    # Database
    db_ok = is_db_connected()
    logger.info(f"[{'OK' if db_ok else 'WARN'}] Database ({get_db_size_mb():.1f} MB)")

    logger.info("=" * 60)
    yield
    logger.info("Shutting down API.")


# ===================================================================
# App
# ===================================================================

app = FastAPI(
    title="Bilingual Keyword Extraction API",
    version="2.0.0",
    description="Extract keywords from English and Persian text using RAKE, TF-IDF, and score fusion.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===================================================================
# Endpoints
# ===================================================================

@app.get("/", response_model=RootResponse)
async def root():
    return RootResponse(
        name="Bilingual Keyword Extraction API",
        version="2.0.0",
        description="Automated keyword extraction with interactive analysis for English and Persian texts.",
        endpoints={
            "GET /": "API information",
            "GET /health": "Health check with model status",
            "POST /analyze": "Analyze text for keywords",
        },
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        models_loaded=_models_status.copy(),
        database_connected=is_db_connected(),
    )


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest, background_tasks: BackgroundTasks):
    """
    Analyze text for keywords.

    Pipeline:
    1. Detect or validate language
    2. Preprocess text (display-friendly for API output)
    3. Extract RAKE keywords (from raw text)
    4. Extract TF-IDF keywords (from lemmatized preprocessed text)
    5. Fuse scores with phrase preference and dedup
    6. Predict cluster using language-specific model
    7. Optionally save to database
    """
    t_start = time.time()

    # ---- 1. Language ----
    if request.language and request.language != "auto":
        language = request.language
    else:
        language = detect_language(request.text)
    if language not in ("en", "fa"):
        raise HTTPException(400, f"Unsupported language: '{language}'.")

    # ---- 2. Preprocessing (two versions) ----
    # Display version: no lemmatization, stopwords removed → readable
    display_text = preprocess_text(request.text, language, for_display=True)
    # Internal version for TF-IDF: lemmatized, stopwords KEPT for ngram formation
    internal_text = preprocess_text(request.text, language, keep_stopwords=True)

    if not display_text.strip():
        raise HTTPException(
            400,
            "Text contains no analyzable content after preprocessing. "
            "Please provide meaningful text.",
        )

    # ---- 3. RAKE (uses raw text) ----
    rake_kw = []
    try:
        rake_extractor = _en_rake if language == "en" else _fa_rake
        if rake_extractor is not None:
            rake_kw = rake_extractor.extract(request.text, top_n=request.top_n * 2)
    except Exception as e:
        logger.warning(f"RAKE error: {e}")

    # ---- 4. TF-IDF (uses internal lemmatized text) ----
    tfidf_kw = []
    try:
        if _tfidf is not None:
            tfidf_kw = _tfidf.extract(internal_text, language, top_n=request.top_n * 2)
    except Exception as e:
        logger.warning(f"TF-IDF error: {e}")

    # ---- 5. Fusion ----
    try:
        fused_kw = fuse_keywords(tfidf_kw, rake_kw, top_n=request.top_n)
    except Exception as e:
        logger.warning(f"Fusion error: {e}")
        fused_kw = [
            {"keyword": k["keyword"], "tfidf_norm": 0.5, "rake_norm": 0.0, "fusion_score": 0.5}
            for k in (tfidf_kw or rake_kw)[:request.top_n]
        ]

    # ---- 6. Cluster (language-specific, with confidence) ----
    # Use preprocessed text matching training pipeline (lemmatized, stopwords removed)
    cluster_text = preprocess_text(request.text, language, keep_stopwords=False)
    cluster_info = None
    try:
        pred = _predict_cluster_with_confidence(cluster_text, language)
        if pred["status"] == "ok" and pred["cluster_id"] is not None:
            cluster_info = ClusterInfo(
                cluster_id=pred["cluster_id"],
                cluster_keywords=pred["keywords"],
                confidence=pred["confidence"],
                status=pred["status"],
            )
        else:
            cluster_info = ClusterInfo(
                cluster_id=None,
                cluster_keywords=[],
                confidence=pred["confidence"],
                status=pred["status"],
            )
    except Exception as e:
        logger.warning(f"Cluster error: {e}")
        cluster_info = ClusterInfo(
            cluster_id=None, cluster_keywords=[],
            confidence=0.0, status="error"
        )

    # ---- 7. Save to DB (background) ----
    if request.save_to_db:
        doc_id = _generate_doc_id(request.text, language)
        background_tasks.add_task(
            _save_to_db_task,
            doc_id=doc_id, language=language,
            original_text=request.text,
            preprocessed_text=display_text,
            keywords=fused_kw,
            cluster_id=cluster_info.cluster_id if cluster_info else None,
        )

    # ---- Response ----
    elapsed = (time.time() - t_start) * 1000
    logger.info(f"[{language}] {len(request.text)} chars -> {len(fused_kw)} kw in {elapsed:.0f}ms")

    return AnalyzeResponse(
        language=language,
        preprocessed_text=display_text,
        rake_keywords=[
            KeywordItem(keyword=k["keyword"], score=round(k["rake_score"], 6))
            for k in rake_kw[:request.top_n]
        ],
        tfidf_keywords=[
            KeywordItem(keyword=k["keyword"], score=round(k["tfidf_score"], 6))
            for k in tfidf_kw[:request.top_n]
        ],
        fusion_keywords=[
            KeywordItem(keyword=k["keyword"], score=round(k["fusion_score"], 6))
            for k in fused_kw
        ],
        cluster=cluster_info,
    )


def _save_to_db_task(doc_id, language, original_text, preprocessed_text, keywords, cluster_id):
    try:
        save_analysis(doc_id, language, original_text, preprocessed_text, keywords, cluster_id)
    except Exception as e:
        logger.error(f"DB save error: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=False)
