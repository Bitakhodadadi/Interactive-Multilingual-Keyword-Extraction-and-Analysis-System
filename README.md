# 🔍 Bilingual Keyword Extraction & Topic Clustering

<div align="center">

**A production-ready NLP system for automated keyword extraction from English and Persian texts, combining RAKE, TF-IDF, and score fusion with KMeans-based topic clustering.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100.0-green.svg)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## 📖 Overview

This project provides a complete pipeline for **bilingual keyword extraction** and **topic clustering** across English and Persian texts. It combines two complementary keyword extraction algorithms — **RAKE** (Rapid Automatic Keyword Extraction) for multi-word phrase detection and **TF-IDF** (Term Frequency–Inverse Document Frequency) for statistical word importance — then fuses their scores through an intelligent merging algorithm. Extracted keywords are further enriched by predicting each document's topic cluster using pre-trained KMeans models.

The entire system is exposed through a **FastAPI REST API**, making it suitable for integration into larger applications, research workflows, or interactive analysis tools.

### Why Bilingual?

Most keyword extraction tools target English exclusively. Persian (Farsi), with its rich morphology, right-to-left script, and distinct grammatical structure, requires specialized preprocessing and extraction logic. This project treats both languages as first-class citizens, with:

- **Language-specific preprocessing pipelines** (NLTK for English, Hazm for Persian)
- **Custom Persian RAKE implementation** (no off-the-shelf library exists for Persian)
- **Per-language clustering models** trained with appropriate stopwords and hyperparameters
- **Automatic language detection** using Unicode character-range heuristics

---

## 🎯 Motivation

This project was developed as part of a university research initiative to address the following challenges:

1. **Bilingual text analysis gap**: Most NLP keyword extraction research focuses on English; Persian remains underserved despite being spoken by over 110 million people worldwide.

2. **Complementary extraction methods**: TF-IDF excels at identifying statistically significant single words, while RAKE captures meaningful multi-word phrases. Neither alone is sufficient — their combination produces more comprehensive results.

3. **Topic discovery in unlabeled corpora**: Given a large collection of documents without labels, automatically discovering latent topics and assigning documents to them is a fundamental unsupervised learning challenge.

4. **Reproducible research**: The entire pipeline — from raw data ingestion to trained models to a deployable API — is packaged in a single repository, enabling full reproducibility.

---

## ✨ Features

### Core Capabilities

| Feature | Description |
|---------|-------------|
| 🌐 **Bilingual Support** | Full support for English and Persian with automatic language detection |
| 🔑 **Dual Extraction** | RAKE (phrase-level) + TF-IDF (statistical) keyword extraction |
| 🔗 **Score Fusion** | Intelligent merging with phrase preference, subsumption handling, and cross-source boosting |
| 🏷️ **Topic Clustering** | Per-language KMeans clustering with SVD dimensionality reduction |
| 📊 **Confidence Scoring** | Cluster predictions include confidence scores based on distance distributions |
| 🗄️ **Persistent Storage** | Optional SQLite-backed storage for analysis results |

### API Features

| Feature | Description |
|---------|-------------|
| ⚡ **FastAPI Backend** | Modern, high-performance async Python web framework |
| 📝 **Auto Documentation** | Interactive Swagger UI and ReDoc auto-generated from Pydantic models |
| 🏥 **Health Checking** | `/health` endpoint reports model load status and database connectivity |
| 🔄 **Graceful Degradation** | API continues operating even if some models fail to load |
| 🧪 **Comprehensive Tests** | 28+ pytest tests covering correctness, quality, and edge cases |

### Engineering Quality

| Feature | Description |
|---------|-------------|
| 🧹 **Robust Preprocessing** | Three-mode preprocessing pipeline (display, internal, training) |
| 🚫 **Stopword Filtering** | Post-hoc filtering of stopword-only and bad-boundary bigrams |
| 📦 **Lazy Loading** | NLP resources loaded on-demand to minimize startup time |
| 🔧 **Modular Design** | Clean separation of concerns across 14 Python modules |

---

## 🏗️ Project Architecture

### System Architecture

```mermaid
graph TB
    subgraph "Client Layer"
        A[REST Client<br/>curl / Postman / Browser]
    end

    subgraph "API Layer (FastAPI + Uvicorn)"
        B[GET /<br/>API Info]
        C[GET /health<br/>Health Check]
        D[POST /analyze<br/>Keyword Extraction]
    end

    subgraph "Processing Pipeline"
        E[Language Detector<br/>Unicode Heuristics]
        F[Preprocessor<br/>EN: NLTK | FA: Hazm]
        G[RAKE Extractor<br/>EN: rake-nltk | FA: Custom]
        H[TF-IDF Extractor<br/>Pre-trained Vectorizers]
        I[Score Fusion<br/>Weighted Combination]
        J[Cluster Predictor<br/>KMeans + SVD]
    end

    subgraph "Data Layer"
        K[(SQLite Database<br/>keyword_extraction.db)]
        L[Models<br/>joblib files]
        M[Datasets<br/>20 Newsgroups + Hamshahri]
    end

    A --> B
    A --> C
    A --> D
    D --> E --> F
    F --> G
    F --> H
    G --> I
    H --> I
    I --> J
    D --> K
    J -.-> L
    G -.-> L
    H -.-> L
```

### Data Flow: POST /analyze

```mermaid
flowchart LR
    A[📝 Raw Text] --> B{🌐 Language<br/>Detection}
    B -->|en| C[🇬🇧 English<br/>Preprocessing]
    B -->|fa| D[🇮🇷 Persian<br/>Preprocessing]

    C --> E[📊 TF-IDF<br/>Extraction]
    C --> F[🔑 RAKE<br/>Extraction]
    D --> E
    D --> F

    E --> G[🔗 Score Fusion]
    F --> G

    C --> H[🏷️ Cluster<br/>Prediction]
    D --> H

    G --> I[📤 Response]
    H --> I

    I --> J{💾 Save to DB?}
    J -->|Yes| K[(SQLite)]
    J -->|No| L[✅ Done]
```

### Processing Pipeline Detail

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant LangDetect
    participant Preprocess
    participant RAKE
    participant TFIDF
    participant Fusion
    participant Cluster
    participant DB

    Client->>API: POST /analyze {text, language, top_n}
    API->>LangDetect: Detect language
    LangDetect-->>API: "en" or "fa"

    par Parallel Preprocessing
        API->>Preprocess: for_display=True (readable output)
        API->>Preprocess: keep_stopwords=True (for TF-IDF)
        API->>Preprocess: default (for clustering)
    end

    API->>RAKE: Extract from raw text
    RAKE-->>API: Phrase-level keywords

    API->>TFIDF: Extract from lemmatized text
    TFIDF-->>API: Statistical keywords

    API->>Fusion: Combine scores
    Fusion-->>API: Fused keyword list

    API->>Cluster: Predict topic
    Cluster-->>API: Cluster ID + confidence

    opt save_to_db = true
        API->>DB: Background save
    end

    API-->>Client: JSON Response
```

---

## 📁 Project Structure

```
MyProject/
│
├── README.md                           # Project documentation
├── requirements.txt                    # Core Python dependencies
├── .gitignore                          # Git ignore rules
├── LICENSE                             # MIT License
│
├── api/                                # 🚀 FastAPI Application
│   ├── __init__.py                     # Package marker
│   ├── app.py                          # Main application & endpoints
│   ├── config.py                       # Central configuration & paths
│   ├── models.py                       # Pydantic request/response schemas
│   ├── database.py                     # SQLite database operations
│   ├── preprocessing.py                # Text preprocessing (EN + FA)
│   ├── rake_extractor.py               # RAKE keyword extraction (EN + FA)
│   ├── tfidf_extractor.py              # TF-IDF keyword extraction
│   ├── fusion.py                       # Score fusion algorithm
│   ├── language_detector.py            # Language auto-detection
│   ├── vectorizer_utils.py             # Shared tokenizer for pickling
│   ├── train_models.py                 # Model training script
│   ├── test_app.py                     # Automated test suite
│   └── requirements.txt               # Full dependency freeze
│
├── scripts/                            # 🛠️ Standalone Scripts
│   ├── train_clustering_improved.py    # Advanced clustering pipeline
│   └── final_eval.py                   # Clustering evaluation & comparison
│
├── notebooks/                          # 📓 Jupyter Notebooks (Development)
│   ├── 01_preprocessing.ipynb          # Data ingestion & cleaning
│   ├── 02_tfidf_module.ipynb           # TF-IDF keyword extraction
│   ├── 03_rake_module.ipynb            # RAKE keyword extraction
│   ├── 04_fusion.ipynb                 # Score fusion
│   ├── 05_database.ipynb              # Database construction
│   ├── 06_clustering.ipynb            # Clustering model training
│   └── 07_eda.ipynb                   # Exploratory data analysis
│
├── data/                               # 📦 Raw Data
│   └── persian/                        # Hamshahri Corpus
│       ├── persian_stopwords.txt       # Persian stopword list
│       ├── RelativeAssesment/          # Query relevance judgments
│       ├── Queries/                    # Topic query texts (1.q–50.q)
│       ├── 2003/ – 2007/              # Yearly article folders (.ham)
│
├── clean_data/                         # 🧹 Processed Data
│   ├── english_raw.csv                 # Raw extracted English texts
│   ├── english_clean.csv               # Preprocessed English texts
│   ├── persian_raw.csv                 # Raw extracted Persian texts
│   ├── persian_clean.csv               # Preprocessed Persian texts
│   ├── all_texts.csv                   # Combined dataset (CSV)
│   ├── all_texts.json                  # Combined dataset (JSON)
│   ├── tfidf_keywords.csv              # Per-document TF-IDF keywords
│   ├── tfidf_keywords.json             # Per-document TF-IDF keywords
│   ├── rake_keywords_en.csv/json       # English RAKE keywords
│   ├── rake_keywords_fa.csv/json       # Persian RAKE keywords
│   └── rake_keywords_all.csv/json      # Combined RAKE keywords
│
├── models/                             # 🧠 Trained Models
│   ├── tfidf_vectorizer_en.joblib      # English TF-IDF (365K features)
│   ├── tfidf_vectorizer_fa.joblib      # Persian TF-IDF (43K features)
│   ├── clustering_vectorizer_en.joblib # English clustering vectorizer
│   ├── clustering_model_en.joblib      # English KMeans (k=30)
│   ├── clustering_svd_en.joblib        # English SVD (200 components)
│   ├── clustering_vectorizer_fa.joblib # Persian clustering vectorizer
│   ├── clustering_model_fa.joblib      # Persian KMeans (k=20)
│   ├── clustering_svd_fa.joblib        # Persian SVD (100 components)
│   ├── clustering_vectorizer.joblib    # Legacy combined vectorizer
│   ├── clustering_model.joblib         # Legacy combined KMeans
│   └── cluster_keywords_api.json       # Precomputed cluster keywords
│
├── database/                           # 🗄️ Database
│   └── keyword_extraction.db           # SQLite database (~119 MB)
│
└── results/                            # 📊 Output Results
    ├── fusion_keywords.csv/json        # Fused keyword results
    ├── cluster_keywords.csv            # Cluster keyword assignments
    ├── cluster_keywords_en_improved.csv # Improved English cluster keywords
    └── cluster_keywords_fa_improved.csv # Improved Persian cluster keywords
```

---

## 🛠️ Technologies Used

### Core

| Technology | Version | Purpose |
|-----------|---------|---------|
| **Python** | 3.10+ | Primary programming language |
| **FastAPI** | 0.100.0 | REST API framework |
| **Uvicorn** | 0.23.2 | ASGI server |
| **Pydantic** | 2.3.0 | Data validation & serialization |

### NLP Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| **NLTK** | 3.8.1 | English tokenization, lemmatization, stopwords |
| **Hazm** | 0.10.0 | Persian normalization, tokenization, lemmatization |
| **rake-nltk** | 1.0.6 | English RAKE keyword extraction |
| **Parsivar** | 0.2.3.1 | Persian text processing utilities |
| **PersianTools** | 4.0.0 | Persian language utilities |

### Machine Learning

| Library | Version | Purpose |
|---------|---------|---------|
| **scikit-learn** | 1.3.0 | TF-IDF, KMeans, TruncatedSVD, metrics |
| **NumPy** | 1.24.3 | Numerical computing |
| **SciPy** | 1.10.1 | Sparse matrix operations |
| **Joblib** | 1.3.2 | Model serialization |

### Data & Storage

| Library | Version | Purpose |
|---------|---------|---------|
| **pandas** | 2.0.3 | Data manipulation |
| **SQLite3** | (stdlib) | Database storage |
| **SQLAlchemy** | 2.0.19 | Database ORM (for pandas integration) |

### Visualization

| Library | Version | Purpose |
|---------|---------|---------|
| **Matplotlib** | 3.7.2 | Data visualization |
| **WordCloud** | 1.9.3 | Keyword visualization |

---

## 📊 Dataset Description

### English: 20 Newsgroups Dataset

- **Source**: The classic 20 Newsgroups text dataset
- **Size**: 37,584 documents across 20 Usenet newsgroups
- **Topics**: Religion, politics, sports, technology, science, and more
- **Format**: Raw text files with `Newsgroup:`, `Document_id:`, `From:`, and `Subject:` headers
- **Preprocessing**: Lowercasing, URL/email/number removal, punctuation removal, NLTK tokenization, WordNet lemmatization, stopword removal

### Persian: Hamshahri Corpus

- **Source**: Hamshahri Newspaper Corpus (2003–2007)
- **Size**: 5,372 articles from Iran's Hamshahri newspaper
- **Topics**: 50 query-defined categories including politics, economy, sports, health, culture
- **Format**: `.ham` files organized by year, with relevance judgments in `judgements.txt`
- **Preprocessing**: Hazm normalization, tokenization, lemmatization, custom Persian stopword removal (~300+ words)

### Combined Dataset

| Property | Value |
|----------|-------|
| **Total Documents** | 42,956 |
| **English Documents** | 37,584 (87.5%) |
| **Persian Documents** | 5,372 (12.5%) |
| **Unique Categories** | 71 |
| **Avg. Document Length** | 156 words |
| **Vocabulary Size** | 168,205 unique tokens |

---

## 🚀 Installation

### Prerequisites

- **Python 3.10** or higher
- **pip** package manager
- **Git** (for cloning)

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd MyProject
```

### Step 2: Create a Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download NLTK Data

The API downloads required NLTK resources automatically on first run. To pre-download them:

```python
python -c "
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
"
```

### Step 5: Train Models (First Time Only)

> ⚠️ **Important**: Models must be trained before starting the API. This step requires the processed datasets in `clean_data/`.

```bash
# Train TF-IDF vectorizers and clustering models
python api/train_models.py

# (Optional) Run the improved clustering pipeline
python scripts/train_clustering_improved.py
```

### Step 6: Start the API Server

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

The API is now available at `http://localhost:8000`.

### Step 7: Verify Installation

```bash
# Check health endpoint
curl http://localhost:8000/health

# Expected output:
# {"status":"ok","models_loaded":{...},"database_connected":true}
```

---

## 📡 API Documentation

### Interactive Documentation

Once the server is running, access:

- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | API information and available endpoints |
| `GET` | `/health` | Health check with model load status |
| `POST` | `/analyze` | Analyze text and extract keywords |

---

### `GET /`

Returns API metadata.

**Response Example:**

```json
{
  "name": "Bilingual Keyword Extraction API",
  "version": "2.0.0",
  "description": "Automated keyword extraction with interactive analysis for English and Persian texts.",
  "endpoints": {
    "GET /": "API information",
    "GET /health": "Health check with model status",
    "POST /analyze": "Analyze text for keywords"
  }
}
```

---

### `GET /health`

Returns health status and which models loaded successfully.

**Response Example:**

```json
{
  "status": "ok",
  "models_loaded": {
    "tfidf_en": true,
    "tfidf_fa": true,
    "rake_en": true,
    "rake_fa": true,
    "clustering_en": true,
    "clustering_fa": true
  },
  "database_connected": true
}
```

---

### `POST /analyze`

The main endpoint. Accepts text and returns keywords from all extraction methods plus cluster prediction.

#### Request Body

```json
{
  "text": "Machine learning is a subset of artificial intelligence that enables computers to learn from data without explicit programming.",
  "language": "en",
  "top_n": 10,
  "save_to_db": false
}
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `text` | `string` | ✅ Yes | — | Input text to analyze (1–100,000 characters) |
| `language` | `string` | No | `"auto"` | `"en"`, `"fa"`, or `"auto"` (auto-detection) |
| `top_n` | `integer` | No | `10` | Number of top keywords per method (1–50) |
| `save_to_db` | `boolean` | No | `false` | Persist results to SQLite database |

#### Response Body

```json
{
  "language": "en",
  "preprocessed_text": "machine learning subset artificial intelligence enables computer learn datum explicit programming",
  "rake_keywords": [
    {"keyword": "machine learning", "score": 4.0},
    {"keyword": "artificial intelligence", "score": 3.5},
    {"keyword": "explicit programming", "score": 2.0}
  ],
  "tfidf_keywords": [
    {"keyword": "intelligence", "score": 0.4231},
    {"keyword": "machine learning", "score": 0.3892},
    {"keyword": "artificial", "score": 0.3541}
  ],
  "fusion_keywords": [
    {"keyword": "machine learning", "score": 1.0},
    {"keyword": "artificial intelligence", "score": 0.8923},
    {"keyword": "intelligence", "score": 0.6734}
  ],
  "cluster": {
    "cluster_id": 19,
    "cluster_keywords": ["computer", "science", "university", "engineering", "research"],
    "confidence": 0.7234,
    "status": "ok"
  }
}
```

| Field | Type | Description |
|-------|------|-------------|
| `language` | `string` | Detected or specified language (`"en"` or `"fa"`) |
| `preprocessed_text` | `string` | Text after cleaning (readable, no lemmatization) |
| `rake_keywords` | `array` | RAKE-extracted phrase-level keywords |
| `tfidf_keywords` | `array` | TF-IDF-extracted statistical keywords |
| `fusion_keywords` | `array` | Combined fusion keywords (best of both methods) |
| `cluster` | `object` | Predicted topic cluster with keywords and confidence |

---

## 📝 Usage Examples

### Example 1: English Text (AI/ML Topic)

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Deep learning and neural networks have revolutionized natural language processing. Models like transformers use attention mechanisms to understand context and generate human-like text.",
    "language": "en",
    "top_n": 5
  }'
```

<details>
<summary>📤 Click to see response</summary>

```json
{
  "language": "en",
  "preprocessed_text": "deep learning neural network revolutionized natural language processing model like transformer use attention mechanism understand context generate human text",
  "rake_keywords": [
    {"keyword": "deep learning", "score": 9.0},
    {"keyword": "natural language processing", "score": 4.0},
    {"keyword": "neural networks", "score": 4.0},
    {"keyword": "attention mechanisms", "score": 3.0},
    {"keyword": "human-like text", "score": 2.0}
  ],
  "tfidf_keywords": [
    {"keyword": "learning", "score": 0.4521},
    {"keyword": "neural", "score": 0.3982},
    {"keyword": "language", "score": 0.3512},
    {"keyword": "processing", "score": 0.3301},
    {"keyword": "attention", "score": 0.2987}
  ],
  "fusion_keywords": [
    {"keyword": "deep learning", "score": 1.0},
    {"keyword": "natural language processing", "score": 0.8567},
    {"keyword": "neural networks", "score": 0.8234},
    {"keyword": "attention mechanisms", "score": 0.6789},
    {"keyword": "language", "score": 0.5234}
  ],
  "cluster": {
    "cluster_id": 19,
    "cluster_keywords": ["computer", "science", "university", "engineering", "research"],
    "confidence": 0.7123,
    "status": "ok"
  }
}
```
</details>

### Example 2: Persian Text (AI/ML Topic)

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "یادگیری ماشین یکی از شاخه‌های مهم و رو به رشد هوش مصنوعی است که در سال‌های اخیر توجه بسیاری از پژوهشگران را به خود جلب کرده است. الگوریتم‌های یادگیری عمیق با الهام از ساختار مغز انسان طراحی شده‌اند.",
    "language": "auto",
    "top_n": 5
  }'
```

<details>
<summary>📤 Click to see response</summary>

```json
{
  "language": "fa",
  "preprocessed_text": "یادگیری ماشین شاخه‌های مهم رشد هوش مصنوعی سال‌های اخیر توجه پژوهشگران جلب الگوریتم‌های یادگیری عمیق الهام ساختار مغز انسان طراحی",
  "rake_keywords": [
    {"keyword": "یادگیری ماشین", "score": 9.0},
    {"keyword": "هوش مصنوعی", "score": 4.0},
    {"keyword": "یادگیری عمیق", "score": 4.0},
    {"keyword": "ساختار مغز انسان", "score": 3.0},
    {"keyword": "توجه پژوهشگران", "score": 2.0}
  ],
  "tfidf_keywords": [
    {"keyword": "یادگیری", "score": 0.4321},
    {"keyword": "مصنوعی", "score": 0.3891},
    {"keyword": "هوش", "score": 0.3542},
    {"keyword": "عمیق", "score": 0.3210},
    {"keyword": "الگوریتم‌های", "score": 0.2987}
  ],
  "fusion_keywords": [
    {"keyword": "یادگیری ماشین", "score": 1.0},
    {"keyword": "هوش مصنوعی", "score": 0.8734},
    {"keyword": "یادگیری عمیق", "score": 0.8456},
    {"keyword": "ساختار مغز انسان", "score": 0.6890},
    {"keyword": "الگوریتم‌های", "score": 0.5123}
  ],
  "cluster": {
    "cluster_id": 6,
    "cluster_keywords": ["کامپیوتر", "نرم‌افزار", "اینترنت", "فناوری", "اطلاعات"],
    "confidence": 0.6890,
    "status": "ok"
  }
}
```
</details>

### Example 3: Auto Language Detection

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "این یک متن فارسی درباره هوش مصنوعی و یادگیری ماشین است.",
    "top_n": 3
  }'
```

The API automatically detects Persian based on the ratio of characters in the Arabic Unicode block (U+0600–U+06FF) exceeding 30%.

---

## 🔬 Processing Pipeline

The `POST /analyze` endpoint executes the following 7-stage pipeline:

### Stage 1: Language Detection

Uses **Unicode character-range heuristics** to classify input as English or Persian:

- Counts characters in the Persian/Arabic Unicode block (`U+0600`–`U+06FF`) plus Zero-Width Non-Joiner (`U+200C`)
- Computes the ratio of Persian characters to total alphabetic characters
- If the ratio exceeds 30% (`PERSIAN_CHAR_RATIO_THRESHOLD`), the text is classified as Persian
- Otherwise, it is classified as English

This approach is fast, requires no ML model, and works reliably for texts longer than a few words.

### Stage 2: Preprocessing

Text is preprocessed in **three parallel modes**:

| Mode | Lemmatization | Stopwords | Purpose |
|------|:---:|:---:|---------|
| **Display** | ❌ | Removed | Human-readable output in API response |
| **Internal** | ✅ | Kept | For TF-IDF ngram formation (preserves natural word adjacency) |
| **Cluster** | ✅ | Removed | For cluster prediction (cleaner features) |

**English pipeline**: Lowercase → Remove URLs/emails/numbers → Remove punctuation → NLTK tokenize → WordNet lemmatize → Clean `#` markers

**Persian pipeline**: Hazm normalize → Remove URLs/emails/numbers → Keep Persian chars only → Hazm tokenize → Hazm lemmatize → Clean `#` markers → Filter by stopwords

### Stage 3: RAKE Extraction

**RAKE** (Rapid Automatic Keyword Extraction) identifies multi-word keyphrases by:

1. Splitting text on stopwords and punctuation to form candidate phrases
2. Computing word scores as `degree(word) / frequency(word)`
3. Scoring each phrase as the sum of its constituent word scores

- **English**: Uses the `rake-nltk` library with aggressive text cleaning (removes Usenet headers, quoted lines, HTML tags)
- **Persian**: **Custom implementation** with an extended stopword set (~300+ words including verb forms) for accurate phrase boundary detection

### Stage 4: TF-IDF Extraction

**TF-IDF** identifies statistically important terms by:

1. Transforming preprocessed text using pre-trained `TfidfVectorizer` models
2. Extracting top-scoring unigrams and bigrams
3. Post-filtering: removing stopword-only keywords and bigrams with stopword boundaries

- **English vectorizer**: 365,127 features, ngram_range=(1,2), max_df=0.7, min_df=2
- **Persian vectorizer**: 43,000+ features, ngram_range=(1,2), min_df=1

### Stage 5: Score Fusion

The fusion algorithm combines TF-IDF and RAKE scores through:

1. **Collection**: Gather all unique keywords from both sources (case-normalized)
2. **Cross-scoring**: Boost RAKE phrase scores by aggregating TF-IDF scores of constituent tokens
3. **RAKE-only compensation**: Give phrases found only by RAKE a synthetic TF-IDF contribution (60% of RAKE score)
4. **MinMax normalization**: Normalize each source independently to [0, 1]
5. **Weighted combination**: `fusion = α × TF-IDF + (1-α) × RAKE` where `α = 0.5`
6. **Phrase bonus**: Multi-word phrases get up to 20% boost (15% for 2+ words, additional 5% for 3+ words)
7. **Subsumption penalty**: Single words that are part of a higher-scoring longer phrase are demoted by 25%
8. **Final normalization**: Re-normalize fusion scores to [0, 1]

### Stage 6: Cluster Prediction

Documents are assigned to pre-discovered topic clusters:

1. Transform preprocessed text using the language-specific clustering TF-IDF vectorizer
2. Reduce dimensionality with TruncatedSVD (200 components for English, 100 for Persian)
3. L2-normalize the reduced vector
4. Predict the nearest KMeans cluster
5. Calculate **confidence** using a z-score-based sigmoid mapping:
   - `z = (mean_distance - nearest_distance) / std_distance`
   - `confidence = 1 / (1 + exp(-2.5 × (z - 0.5)))`
6. Return cluster ID, top keywords, and confidence score

**Models**:
- English: KMeans (k=30), SVD (200d), TF-IDF (10,000 features)
- Persian: KMeans (k=20), SVD (100d), TF-IDF (8,000 features)

### Stage 7: Database Persistence (Optional)

If `save_to_db=true`, results are saved to the `api_analyses` table as a **background task** (non-blocking).

---

## 🧪 Running Tests

```bash
pytest api/test_app.py -v
```

### Test Coverage

| Test Class | Tests | What It Verifies |
|-----------|:-----:|------------------|
| `TestBasic` | 2 | Root and health endpoints respond correctly |
| `TestPreprocessing` | 2 | No `#` markers in output or keywords |
| `TestRake` | 3 | Multi-word extraction, no stopword suffixes |
| `TestTfidf` | 3 | Bigram presence, no stopword-boundary bigrams |
| `TestFusion` | 4 | No duplicates, varied scores, key terms present |
| `TestClustering` | 4 | Cross-language stopword filtering, confidence scoring |
| `TestLanguage` | 4 | Auto-detect EN/FA, explicit, mixed text |
| `TestValidation` | 4 | Empty/whitespace/invalid input handling |
| `TestResponseShape` | 2 | All required fields present, keyword structure valid |
| **Total** | **28** | |

---

## 📈 Evaluation Results

### Clustering Quality: Before vs. After

The clustering pipeline underwent a significant improvement:

| Metric | Before (Original) | After (Improved) | Improvement |
|--------|:---:|:---:|:---:|
| **Silhouette Score (EN)** | 0.0079 | 0.0539 | **6.8×** |
| **Preprocessing** | None | Full API pipeline | ✅ |
| **Language Separation** | ❌ | ✅ Per-language models | ✅ |
| **Dimensionality** | None (sparse TF-IDF) | TruncatedSVD (200d EN / 100d FA) | ✅ |
| **Cluster Keywords** | Centroid extraction | Document-based (mean TF-IDF × distinctiveness) | ✅ |
| **English Clusters** | 15 | 30 | More granular topics |
| **Persian Clusters** | 10 | 20 | More granular topics |

### English Cluster Examples

| Cluster | Topic | Top Keywords |
|:-------:|-------|--------------|
| 6 | FBI/Waco | waco, fbi, compound, koresh, batf |
| 9 | Motorcycles | bike, dod, motorcycle, ride, honda |
| 12 | Christianity | god, christian, jesus, bible, church |
| 15 | Space | space, nasa, shuttle, launch, orbit |
| 16 | Encryption | key, encryption, clipper, chip, nsa |
| 19 | Computer Science | computer, university, science, engineering, research |
| 22 | Baseball | game, baseball, team, player, pitch |
| 24 | Atheism | atheist, atheism, religion, moral, belief |

### Persian Cluster Examples

| Cluster | Topic | Top Keywords |
|:-------:|-------|--------------|
| 0 | Cinema/Film | فیلم, سینما, کارگردان, بازیگر, جشنواره |
| 1 | Bam Earthquake | زلزله, بم, امداد, آوار, مصدوم |
| 3 | Diabetes/Health | دیابت, قند, خون, انسولین, بیماران |
| 6 | Iraq/Foreign Policy | عراق, آمریکا, صدام, سازمان ملل, جنگ |
| 7 | Football/Sports | فوتبال, تیم, لیگ, بازیکن, مسابقات |

---

## ⚠️ Current Limitations

| Limitation | Details |
|-----------|---------|
| **Language Support** | Only English and Persian are supported. Adding new languages requires implementing language-specific preprocessing and RAKE extraction. |
| **RAKE Quality (FA)** | The custom Persian RAKE implementation, while functional, does not match the sophistication of established English RAKE libraries. |
| **Clustering Resolution** | With 30 (EN) and 20 (FA) clusters, topics are moderately granular but may not capture very fine-grained distinctions. |
| **Cold Start** | TF-IDF extraction requires pre-trained vectorizers. Documents with out-of-vocabulary terms receive zero scores. |
| **Database Scale** | SQLite is suitable for moderate workloads but not for high-concurrency production deployments. |
| **SVD Approximation** | TruncatedSVD loses some information; full PCA or UMAP might preserve more structure. |
| **No Incremental Learning** | Models are static; adding new documents requires full retraining. |
| **Fusion Alpha** | The α=0.5 weight is fixed; optimal weighting may vary by domain and language. |

---

## 🔮 Future Improvements

### Planned Enhancements

- [ ] **Deep Learning Models**: Integrate transformer-based keyword extraction (KeyBERT, BERTopic) for improved semantic understanding
- [ ] **Persian BERT**: Fine-tune ParsBERT for Persian keyword extraction and topic modeling
- [ ] **Incremental TF-IDF**: Support online vocabulary updates without full retraining
- [ ] **Adaptive Fusion**: Learn language-specific and domain-specific α weights from data
- [ ] **UMAP Visualization**: Replace SVD with UMAP for better cluster separation and visualization
- [ ] **PostgreSQL Migration**: Support PostgreSQL for production deployments with higher concurrency
- [ ] **Docker Support**: Add Dockerfile and docker-compose for containerized deployment
- [ ] **Streaming API**: Support WebSocket endpoint for real-time keyword extraction on streaming text
- [ ] **Evaluation Framework**: Add quantitative evaluation against human-annotated keyword datasets
- [ ] **Multi-language Extension**: Abstract language-specific components to support additional languages

---

## 🤝 Troubleshooting

### Common Issues

<details>
<summary><b>ImportError: No module named 'hazm'</b></summary>

Ensure all dependencies are installed:
```bash
pip install -r requirements.txt
```

Hazm may require additional system dependencies on Linux. See the [Hazm documentation](https://github.com/sobhe/hazm) for details.
</details>

<details>
<summary><b>NLTK data not found</b></summary>

The API auto-downloads NLTK data on first run. If you're behind a proxy or firewall, pre-download manually:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```
</details>

<details>
<summary><b>Models fail to load on startup</b></summary>

Check that model files exist in the `models/` directory:
```bash
ls models/
```

If missing, run the training script:
```bash
python api/train_models.py
```
</details>

<details>
<summary><b>Persian text displays as gibberish</b></summary>

Ensure your terminal supports UTF-8 encoding. On Windows PowerShell:
```powershell
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
```
</details>

<details>
<summary><b>Database is locked</b></summary>

SQLite uses file-level locking. If you have multiple processes accessing the database simultaneously, consider:
- Using WAL mode (already enabled in the API)
- Migrating to PostgreSQL for production use
</details>

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Bita**

University project — Bilingual Keyword Extraction & Topic Clustering for English and Persian Texts.

---

## 🙏 Acknowledgments

- **20 Newsgroups Dataset** — for providing the English text corpus
- **Hamshahri Corpus** — for providing the Persian text corpus
- **NLTK** — Natural Language Toolkit for English NLP
- **Hazm** — Persian NLP toolkit
- **scikit-learn** — Machine learning library
- **FastAPI** — Modern web framework for building APIs

---

<div align="center">
  <sub>Built with ❤️ for NLP research and education</sub>
</div>
