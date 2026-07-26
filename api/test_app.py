"""
Comprehensive tests for the Keyword Extraction API v3.
"""

import sys, os
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import pytest
from fastapi.testclient import TestClient
import logging
logging.getLogger("keyword_api").setLevel(logging.WARNING)
logging.getLogger("gensim").setLevel(logging.WARNING)


@pytest.fixture(scope="module")
def client():
    from api.app import app
    with TestClient(app) as tc:
        yield tc


EN_TEXT = (
    "Machine learning is a subset of artificial intelligence that enables "
    "computers to learn from data and improve their performance over time "
    "without being explicitly programmed. Deep learning and neural networks "
    "are popular techniques in modern artificial intelligence research."
)

FA_TEXT = (
    "یادگیری ماشین یکی از شاخه‌های مهم و رو به رشد هوش مصنوعی است که "
    "در سال‌های اخیر توجه بسیاری از پژوهشگران و متخصصان علوم رایانه را "
    "به خود جلب کرده است. این فناوری به سیستم‌های رایانه‌ای اجازه می‌دهد "
    "تا بدون برنامه‌نویسی صریح، از داده‌ها بیاموزند و عملکرد خود را بهبود "
    "بخشند. الگوریتم‌های یادگیری عمیق با الهام از ساختار مغز انسان طراحی "
    "شده‌اند و قادر به تشخیص الگوهای پیچیده در داده‌ها هستند."
)


# ===================================================================
# Basic
# ===================================================================

class TestBasic:
    def test_root(self, client):
        assert client.get("/").status_code == 200

    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


# ===================================================================
# Preprocessing Quality
# ===================================================================

class TestPreprocessing:
    def test_no_hash_in_preprocessed(self, client):
        r = client.post("/analyze", json={"text": FA_TEXT, "language": "fa", "top_n": 5})
        assert "#" not in r.json()["preprocessed_text"]

    def test_no_hash_in_keywords(self, client):
        r = client.post("/analyze", json={"text": FA_TEXT, "language": "fa", "top_n": 5})
        for kw_list in ["rake_keywords", "tfidf_keywords", "fusion_keywords"]:
            for kw in r.json()[kw_list]:
                assert "#" not in kw["keyword"]


# ===================================================================
# RAKE Quality
# ===================================================================

class TestRake:
    def test_persian_rake_multiword(self, client):
        r = client.post("/analyze", json={"text": FA_TEXT, "language": "fa", "top_n": 10})
        multi = [k for k in r.json()["rake_keywords"] if " " in k["keyword"]]
        assert len(multi) > 0

    def test_english_rake_multiword(self, client):
        r = client.post("/analyze", json={"text": EN_TEXT, "language": "en", "top_n": 10})
        multi = [k for k in r.json()["rake_keywords"] if " " in k["keyword"]]
        assert len(multi) > 0

    def test_persian_no_stopword_suffix(self, client):
        r = client.post("/analyze", json={"text": FA_TEXT, "language": "fa", "top_n": 10})
        bad_ends = {"یکی", "است", "که", "را", "به", "از", "با", "در", "بر", "تا"}
        for kw in r.json()["rake_keywords"]:
            tokens = kw["keyword"].split()
            if tokens:
                assert tokens[-1] not in bad_ends


# ===================================================================
# TF-IDF Quality
# ===================================================================

class TestTfidf:
    def test_english_has_bigrams(self, client):
        r = client.post("/analyze", json={"text": EN_TEXT, "language": "en", "top_n": 15})
        bigrams = [k for k in r.json()["tfidf_keywords"] if " " in k["keyword"]]
        assert len(bigrams) > 0

    def test_persian_has_bigrams(self, client):
        r = client.post("/analyze", json={"text": FA_TEXT, "language": "fa", "top_n": 15})
        bigrams = [k for k in r.json()["tfidf_keywords"] if " " in k["keyword"]]
        assert len(bigrams) > 0

    def test_no_stopword_boundary_bigrams_en(self, client):
        """TF-IDF should not return bigrams with stopwords at boundaries."""
        r = client.post("/analyze", json={"text": EN_TEXT, "language": "en", "top_n": 15})
        en_stops = {'the', 'and', 'for', 'that', 'with', 'this', 'from', 'have',
                    'are', 'was', 'were', 'been', 'being', 'they', 'them', 'their',
                    'its', 'his', 'her', 'our', 'your', 'into', 'than', 'then',
                    'also', 'very', 'just', 'about', 'between', 'through', 'during',
                    'before', 'after', 'above', 'below', 'under', 'over', 'each',
                    'every', 'both', 'few', 'more', 'most', 'other', 'some', 'such',
                    'only', 'own', 'same', 'will', 'can', 'may', 'might', 'could',
                    'should', 'would'}
        for kw in r.json()["tfidf_keywords"]:
            tokens = kw["keyword"].split()
            if len(tokens) >= 2:
                assert tokens[0] not in en_stops, f"Bad start: {kw['keyword']}"
                assert tokens[-1] not in en_stops, f"Bad end: {kw['keyword']}"


# ===================================================================
# Fusion Quality
# ===================================================================

class TestFusion:
    def test_no_duplicates(self, client):
        r = client.post("/analyze", json={"text": EN_TEXT, "language": "en", "top_n": 10})
        keywords = [k["keyword"].lower() for k in r.json()["fusion_keywords"]]
        assert len(keywords) == len(set(keywords))

    def test_no_duplicates_persian(self, client):
        r = client.post("/analyze", json={"text": FA_TEXT, "language": "fa", "top_n": 10})
        keywords = [k["keyword"] for k in r.json()["fusion_keywords"]]
        assert len(keywords) == len(set(keywords))

    def test_scores_are_varied(self, client):
        r = client.post("/analyze", json={"text": EN_TEXT, "language": "en", "top_n": 10})
        scores = [k["score"] for k in r.json()["fusion_keywords"]]
        assert len(set(scores)) >= 3

    def test_english_has_ai_ml_terms(self, client):
        """'machine learning' and 'artificial intelligence' should be in top 8."""
        r = client.post("/analyze", json={"text": EN_TEXT, "language": "en", "top_n": 8})
        keywords = [k["keyword"].lower() for k in r.json()["fusion_keywords"]]
        assert any("machine learning" in k for k in keywords), f"No 'machine learning' in: {keywords}"
        assert any("artificial intelligence" in k for k in keywords), f"No 'artificial intelligence' in: {keywords}"

    def test_persian_has_ml_ai_terms(self, client):
        """'یادگیری ماشین' and 'هوش مصنوعی' should be in top 8."""
        r = client.post("/analyze", json={"text": FA_TEXT, "language": "fa", "top_n": 8})
        keywords = [k["keyword"] for k in r.json()["fusion_keywords"]]
        assert any("یادگیری ماشین" in k for k in keywords), f"No 'یادگیری ماشین' in: {keywords}"
        assert any("هوش مصنوعی" in k for k in keywords), f"No 'هوش مصنوعی' in: {keywords}"


# ===================================================================
# Clustering
# ===================================================================

class TestClustering:
    def test_english_no_persian_stopwords(self, client):
        r = client.post("/analyze", json={"text": EN_TEXT, "language": "en", "top_n": 5})
        c = r.json().get("cluster")
        if c and c.get("status") == "ok" and c.get("cluster_keywords"):
            persian_stops = {"در", "به", "از", "كه", "مي", "اين", "را", "است", "هاي", "با"}
            for kw in c["cluster_keywords"]:
                assert kw not in persian_stops

    def test_persian_no_english_stopwords(self, client):
        r = client.post("/analyze", json={"text": FA_TEXT, "language": "fa", "top_n": 5})
        c = r.json().get("cluster")
        if c and c.get("status") == "ok" and c.get("cluster_keywords"):
            eng_stops = {"the", "and", "for", "that", "with", "this", "from", "have"}
            for kw in c["cluster_keywords"]:
                assert kw.lower() not in eng_stops

    def test_cluster_has_confidence(self, client):
        r = client.post("/analyze", json={"text": EN_TEXT, "language": "en", "top_n": 5})
        c = r.json().get("cluster")
        assert c is not None
        assert "confidence" in c
        assert "status" in c
        assert c["status"] in ("ok", "low_confidence", "error")

    def test_persian_cluster_meaningful(self, client):
        r = client.post("/analyze", json={"text": FA_TEXT, "language": "fa", "top_n": 5})
        c = r.json().get("cluster")
        if c and c.get("status") == "ok" and c.get("cluster_keywords"):
            long_enough = [k for k in c["cluster_keywords"] if len(k) > 2]
            assert len(long_enough) >= 3


# ===================================================================
# Language Detection
# ===================================================================

class TestLanguage:
    def test_auto_en(self, client):
        r = client.post("/analyze", json={"text": "This is English text.", "top_n": 3})
        assert r.json()["language"] == "en"

    def test_auto_fa(self, client):
        r = client.post("/analyze", json={"text": "این یک متن فارسی است.", "top_n": 3})
        assert r.json()["language"] == "fa"

    def test_explicit_auto(self, client):
        r = client.post("/analyze", json={"text": FA_TEXT, "language": "auto", "top_n": 3})
        assert r.json()["language"] == "fa"

    def test_mixed_english_dominant(self, client):
        r = client.post("/analyze", json={"text": "The word کتاب means book in Persian.", "top_n": 3})
        assert r.json()["language"] == "en"


# ===================================================================
# Validation
# ===================================================================

class TestValidation:
    def test_empty_422(self, client):
        assert client.post("/analyze", json={"text": "", "language": "en"}).status_code == 422

    def test_whitespace_400(self, client):
        assert client.post("/analyze", json={"text": "   \n  ", "language": "en"}).status_code == 400

    def test_invalid_language_422(self, client):
        assert client.post("/analyze", json={"text": "hello", "language": "fr"}).status_code == 422

    def test_top_n_zero_422(self, client):
        assert client.post("/analyze", json={"text": "test", "top_n": 0}).status_code == 422


# ===================================================================
# Response Shape
# ===================================================================

class TestResponseShape:
    def test_all_required_fields(self, client):
        r = client.post("/analyze", json={"text": EN_TEXT, "language": "en", "top_n": 5})
        required = {"language", "preprocessed_text", "rake_keywords",
                     "tfidf_keywords", "fusion_keywords", "cluster"}
        assert required.issubset(r.json().keys())

    def test_keyword_items(self, client):
        r = client.post("/analyze", json={"text": EN_TEXT, "language": "en", "top_n": 5})
        for kw_list in ["rake_keywords", "tfidf_keywords", "fusion_keywords"]:
            for kw in r.json()[kw_list]:
                assert isinstance(kw["keyword"], str)
                assert isinstance(kw["score"], (int, float))
