# Bilingual Keyword Extraction API

REST API for automatic keyword extraction from **English** and **Persian** texts using RAKE, TF-IDF, and score fusion.

## Architecture

```
api/
├── app.py                  # FastAPI application entry point
├── config.py               # Central configuration and paths
├── models.py               # Pydantic request/response schemas
├── preprocessing.py        # Text preprocessing (EN + FA)
├── rake_extractor.py       # RAKE keyword extraction (EN + FA)
├── tfidf_extractor.py      # TF-IDF keyword extraction
├── fusion.py               # Score fusion logic
├── database.py             # SQLite database operations
├── language_detector.py    # Language auto-detection
├── vectorizer_utils.py     # Shared tokenizer for pickling
├── train_models.py         # Script to train & save models
├── test_app.py             # Automated tests (17 tests)
└── README.md
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | API information and available endpoints |
| `GET` | `/health` | Health check with model load status |
| `POST` | `/analyze` | Analyze text and extract keywords |

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train models (first time only)
```bash
python api/train_models.py
```

### 3. Start the server
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### 4. Test the API
```bash
# Health check
curl http://localhost:8000/health

# Analyze English text
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text":"Machine learning is transforming artificial intelligence.","language":"en","top_n":5}'

# Analyze Persian text (auto-detect language)
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text":"یادگیری ماشین در حال تغییر روش‌های پردازش زبان طبیعی است.","top_n":5}'
```

## POST /analyze

### Request Body
```json
{
  "text": "Input text to analyze (required)",
  "language": "en or fa (optional, auto-detected if omitted)",
  "top_n": 10,
  "save_to_db": false
}
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `text` | string | Yes | — | Text to analyze (1-100000 chars) |
| `language` | string | No | auto | "en" or "fa"; auto-detected based on character distribution |
| `top_n` | integer | No | 10 | Number of top keywords (1-50) |
| `save_to_db` | boolean | No | false | Save results to SQLite database |

### Response Body
```json
{
  "language": "en",
  "preprocessed_text": "machine learning transforming artificial intelligence",
  "rake_keywords": [
    {"keyword": "machine learning", "score": 4.0}
  ],
  "tfidf_keywords": [
    {"keyword": "intelligence", "score": 0.42}
  ],
  "fusion_keywords": [
    {"keyword": "intelligence", "score": 1.0}
  ],
  "cluster": {
    "cluster_id": 1,
    "cluster_keywords": ["keyword1", "keyword2", "..."]
  }
}
```

| Field | Type | Description |
|-------|------|-------------|
| `language` | string | Detected or specified language |
| `preprocessed_text` | string | Text after cleaning and normalization |
| `rake_keywords` | array | RAKE-extracted keywords with scores |
| `tfidf_keywords` | array | TF-IDF-extracted keywords with scores |
| `fusion_keywords` | array | Combined fusion keywords (sorted by score) |
| `cluster` | object/null | Predicted cluster with top cluster keywords |

## Processing Pipeline

1. **Language Detection** — Auto-detect or validate language (Persian char ratio > 30%)
2. **Preprocessing** — Clean, normalize, tokenize, lemmatize, remove stopwords
3. **RAKE Extraction** — Rapid Automatic Keyword Extraction (phrase-level)
4. **TF-IDF Extraction** — Term frequency-inverse document frequency (word-level)
5. **Fusion** — Combine scores: `alpha × TF-IDF + (1-alpha) × RAKE` (alpha=0.5)
6. **Clustering** — Predict document cluster (KMeans, k=10)
7. **Save to DB** — Optionally persist results (background task)

## Running Tests

```bash
pytest api/test_app.py -v
```

Tests cover:
- Root and health endpoints
- English text analysis
- Persian text analysis
- Auto language detection
- Input validation (empty text, invalid language, out-of-range top_n)
- Database save functionality
- Graceful degradation
- Response shape validation

## Key Libraries

| Library | Purpose |
|---------|---------|
| FastAPI + Uvicorn | Web framework and ASGI server |
| scikit-learn | TF-IDF vectorization, KMeans clustering |
| NLTK | English tokenization, lemmatization |
| hazm | Persian normalization, tokenization, lemmatization |
| rake-nltk | English RAKE keyword extraction |
| numpy, pandas | Data processing |
| joblib | Model serialization |

## Notes

- Models are loaded once at startup and reused across requests
- TF-IDF vectorizers: English (365K features), Persian (43K features)
- Clustering uses a separate vectorizer with 5000 features
- Persian RAKE is a custom implementation (no library available)
- Database is SQLite (WAL mode for concurrent access)
- Language auto-detection uses Persian Unicode range (U+0600-U+06FF)
