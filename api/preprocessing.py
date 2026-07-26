"""
Text preprocessing for English and Persian texts.

Three modes:
- for_display=True: normalized, cleaned, stopwords removed, NO lemmatization → API output
- keep_stopwords=True: normalized, lemmatized, #-cleaned, stopwords KEPT → TF-IDF training
- default: normalized, lemmatized, #-cleaned, stopwords removed → internal matching
"""

import re
import string
import os

# ---------------------------------------------------------------------------
# Lazy-loaded singletons
# ---------------------------------------------------------------------------

_nltk_downloaded = False
_stopwords_en = None
_lemmatizer_en = None

_hazm_normalizer = None
_hazm_tokenizer = None
_hazm_lemmatizer = None
_persian_preproc_stopwords = None
_persian_rake_stopwords = None


# ===================================================================
# English
# ===================================================================

def _ensure_nltk():
    global _nltk_downloaded
    if not _nltk_downloaded:
        import nltk
        for r in ("punkt", "stopwords", "wordnet", "omw-1.4"):
            try:
                nltk.data.find(f"tokenizers/{r}" if r == "punkt" else f"corpora/{r}")
            except LookupError:
                nltk.download(r, quiet=True)
        _nltk_downloaded = True


def _get_stopwords_en():
    global _stopwords_en
    if _stopwords_en is None:
        from nltk.corpus import stopwords
        _stopwords_en = set(stopwords.words("english"))
    return _stopwords_en


def _get_lemmatizer_en():
    global _lemmatizer_en
    if _lemmatizer_en is None:
        from nltk.stem import WordNetLemmatizer
        _lemmatizer_en = WordNetLemmatizer()
    return _lemmatizer_en


def get_english_stopwords_list() -> list:
    """Return English stopwords as a list (for TfidfVectorizer)."""
    return sorted(_get_stopwords_en())


def preprocess_text_en(text: str, for_display: bool = False,
                       keep_stopwords: bool = False) -> str:
    """
    Preprocess English text.

    for_display=True:  no lemmatization, stopwords removed → readable
    keep_stopwords=True: lemmatized, stopwords KEPT → for TF-IDF ngram formation
    default:           lemmatized, stopwords removed → internal matching
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    _ensure_nltk()
    from nltk.tokenize import word_tokenize

    stop_words = _get_stopwords_en()

    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))

    tokens = word_tokenize(text)

    clean_tokens = []
    for token in tokens:
        # Always remove very short tokens
        if len(token) <= 2:
            continue

        if for_display:
            # Display: no lemmatization, remove stopwords
            if token in stop_words:
                continue
            clean_tokens.append(token)
        elif keep_stopwords:
            # TF-IDF training: lemmatize but KEEP stopwords for ngram formation
            lemmatizer = _get_lemmatizer_en()
            token = lemmatizer.lemmatize(token)
            if "#" in token:
                token = token.split("#")[0]
            clean_tokens.append(token)
        else:
            # Internal: lemmatize + remove stopwords
            if token in stop_words:
                continue
            lemmatizer = _get_lemmatizer_en()
            token = lemmatizer.lemmatize(token)
            if "#" in token:
                token = token.split("#")[0]
            clean_tokens.append(token)

    return ' '.join(clean_tokens)


# ===================================================================
# Persian helpers
# ===================================================================

def _get_hazm_normalizer():
    global _hazm_normalizer
    if _hazm_normalizer is None:
        from hazm import Normalizer
        _hazm_normalizer = Normalizer()
    return _hazm_normalizer


def _get_hazm_tokenizer():
    global _hazm_tokenizer
    if _hazm_tokenizer is None:
        from hazm import WordTokenizer
        _hazm_tokenizer = WordTokenizer()
    return _hazm_tokenizer


def _get_hazm_lemmatizer():
    global _hazm_lemmatizer
    if _hazm_lemmatizer is None:
        from hazm import Lemmatizer
        _hazm_lemmatizer = Lemmatizer()
    return _hazm_lemmatizer


def _clean_lemma(lemma: str) -> str:
    """Clean hazm lemma: 'داد#ده' -> 'ده' (present stem)."""
    if '#' in lemma:
        parts = lemma.split('#')
        return parts[-1] if len(parts[-1]) > 0 else parts[0]
    return lemma


def _build_persian_stopwords() -> set:
    """Build the comprehensive Persian stopword set (lemmatized forms)."""
    from api.config import PERSIAN_STOPWORDS_PATH

    s = set()
    if os.path.exists(PERSIAN_STOPWORDS_PATH):
        with open(PERSIAN_STOPWORDS_PATH, 'r', encoding='utf-8') as f:
            for line in f:
                w = line.strip()
                if w and not w.startswith(('.', '-', '!', '"', '#', '(', ')', '*')):
                    # Clean # forms from stopword file
                    s.add(_clean_lemma(w))

    # Extended custom stopwords — clean lemmatized forms
    custom = {
        # Function words
        "که", "این", "آن", "برای", "یک", "یا", "نیز",
        "در", "از", "به", "با", "بر", "تا",
        "اگر", "اما", "هم", "هر", "را", "می",
        "باشد", "بود", "است", "هست",
        "وی", "دیگر", "باید",
        # Verb stems (cleaned from # forms)
        "کن", "شو", "دار", "ده", "گو", "توان", "گیر",
        "آ", "رو", "خواه", "باش",
        # Common surface verb forms
        "کرد", "شد", "داشت", "داد", "گفت",
        "توانست", "گرفت", "آمد", "رفت", "خواست", "بود",
        "هستم", "هستی", "هستیم", "هستید", "هستند",
        "باشم", "باشی", "باشیم", "باشید", "باشند",
        "کرده", "شده", "داده", "گفته", "آمده", "رفته",
        "کرده_است", "شده_است", "داده_است",
        "کرده_بود", "شده_بود",
        "کرده‌اند", "شده‌اند",
        "کردند", "شدند", "دادند", "گفتند", "آمدند", "رفتند",
        "خواهد", "خواهند", "خواهیم", "خواهید",
        "می‌شود", "می‌شوند", "می‌کرد", "می‌کردند",
        "می‌دهد", "می‌دهند", "می‌دهیم",
        "می‌کند", "می‌کنند", "می‌کنیم",
        "می‌گوید", "می‌گویند",
        "می‌رود", "می‌روند",
        "می‌آید", "می‌آیند",
        "می‌باشد", "می‌باشند",
        "می‌تواند", "می‌توانند",
        "نمی‌شود", "نمی‌کند", "نمی‌دهد",
        "بکند", "بکنند", "بدهد", "بدهند",
        # Pronouns
        "من", "تو", "او", "ما", "شما", "ایشان",
        "خود", "خویش", "خویشتن",
        # Question words
        "کی", "کجا", "چرا", "چطور", "چگونه", "چقدر", "چند",
        "چه", "کدام", "کدامین",
        # Quantifiers / determiners — CRITICAL for blocking bad ngrams
        "یکی", "یکی از", "بعضی", "تعدادی", "مقدار", "میزان",
        "همه", "هرکس", "هرکسی", "همگی", "کس", "کسی",
        "همین", "همان", "چنین", "چنان",
        "اینها", "آنان", "اینان",
        "تمام", "کل", "کلیه", "تمامی", "سراسر",
        "اغلب", "اکثر", "عمدتا", "معمولا",
        "بسیار", "بسیاری", "اندک", "اندکی", "قدری",
        "کم", "کمی", "زیاد", "زیادی",
        # Prepositions
        "روی", "زیر", "بالای", "پایین", "جلو", "عقب",
        "کنار", "داخل", "خارج", "بین", "میان",
        "بدون", "غیر", "غیراز", "بجز",
        "طی", "طبق", "براساس", "مورد", "درباره",
        "بعد", "بعداز", "قبل", "قبلاز", "پیش", "پس",
        "مگر", "جز", "الا", "همچون", "چون", "مانند", "مثل",
        # Conjunctions
        "و", "ولی", "هرچند", "اگرچه",
        "زیرا", "بنابرین", "لذا",
        "حتی", "همچنین", "علاوه", "بعلاوه",
        "ضمن", "همراه",
        # Time expressions
        "امروز", "دیروز", "فردا", "امسال", "پارسال",
        "ماه", "هفته", "روز", "دقیقه", "ثانیه", "ساعت",
        "اخیرا", "اخیر", "کنون", "اکنون", "حال", "حالا",
        "قبلا", "بعدا", "همیشه", "گاه", "گاهی", "برخی",
        "هنگام", "زمان", "موقع", "طول", "مدت",
        # Generic nouns (low keyword value)
        "موارد", "مورد", "نوع", "نوعی", "انواع",
        "بخش", "قسمت", "نظر", "لحاظ", "جهت", "صورت",
        "امر", "وضع", "وضعیت", "حالت",
        "نحوه", "روش", "طریق", "شیوه",
        "حد", "حدود", "نهایت",
        "نتیجه", "نتایج",
        "وجود", "عدم", "علت", "دلیل",
        "مساله", "مسئله", "موضوع", "مطلب",
        "باعث", "شامل", "مربوط", "مربوطه",
        "مذکور", "فوق", "ذیل", "آتی",
        "بعدی", "قبلی", "اول", "آخر",
        "دوم", "سوم", "چهارم", "پنجم",
        # Titles
        "دکتر", "مهندس", "آقای", "خانم", "جناب",
        "بله", "بلی", "خیر", "آری", "نه",
        # Years and numbers
        "سال", "ساله", "ماهه", "روزه",
    }
    s.update(custom)
    return s


def load_persian_stopwords() -> set:
    global _persian_preproc_stopwords
    if _persian_preproc_stopwords is None:
        _persian_preproc_stopwords = _build_persian_stopwords()
    return _persian_preproc_stopwords


def get_persian_stopwords_list() -> list:
    """Return Persian stopwords as a sorted list (for TfidfVectorizer stop_words)."""
    return sorted(load_persian_stopwords())


def load_persian_rake_stopwords() -> set:
    """Extended stopwords for RAKE (includes all preprocessing + raw surface forms)."""
    global _persian_rake_stopwords
    if _persian_rake_stopwords is not None:
        return _persian_rake_stopwords

    base = load_persian_stopwords().copy()

    # Additional raw/surface-form words for RAKE phrase splitting
    raw = {
        # Surface verb forms that RAKE might encounter
        "می‌دهد", "می‌دهند", "می‌دهیم", "می‌دهید",
        "می‌کند", "می‌کنند", "می‌کنیم", "می‌کنید",
        "می‌گوید", "می‌گویند", "می‌گوییم", "می‌گویید",
        "می‌شود", "می‌شوند", "می‌شویم", "می‌شوید",
        "می‌رود", "می‌روند", "می‌رویم", "می‌روید",
        "می‌آید", "می‌آیند", "می‌آییم", "می‌آیید",
        "می‌باشد", "می‌باشند", "می‌باشیم", "می‌باشید",
        "می‌تواند", "می‌توانند", "می‌توانیم", "می‌توانید",
        "می‌خواهد", "می‌خواهند", "می‌خواهیم", "می‌خواهید",
        "می‌داشت", "می‌داشتند", "می‌داشتیم", "می‌داشتید",
        "نمی‌شود", "نمی‌کند", "نمی‌دهد", "نمی‌گوید",
        "نمی‌رود", "نمی‌آید", "نمی‌باشد", "نمی‌تواند",
        "بکند", "بکن", "بدهد", "بده", "بگوید", "بگو",
        "بشود", "بشو", "برود", "برو", "بیاید", "بیا",
        "کرده‌اند", "کرده‌ایم", "کرده‌اید", "کرده‌ام",
        "شده‌اند", "شده‌ایم", "شده‌اید", "شده‌ام",
        "داده‌اند", "داده‌ایم", "داده‌اید", "داده‌ام",
        "گفته‌اند", "گفته‌ایم", "گفته‌اید", "گفته‌ام",
        "رفته‌اند", "رفته‌ایم", "رفته‌اید", "رفته‌ام",
        "آمده‌اند", "آمده‌ایم", "آمده‌اید", "آمده‌ام",
        # Common nouns that act as light verbs
        "انجام", "دادن", "شدن", "کردن", "گفتن", "رفتن", "آمدن",
        "داشتن", "بودن", "هستن", "توانستن", "خواستن",
        "گیرد", "گیرند", "گیریم", "گیرید", "گیرم",
        "یابد", "یابند", "یابیم", "یابید", "یابم",
    }
    _persian_rake_stopwords = base | raw
    return _persian_rake_stopwords


def preprocess_text_fa(text: str, for_display: bool = False,
                       keep_stopwords: bool = False) -> str:
    """
    Preprocess Persian text.

    for_display=True:   normalized, stopwords removed, NO lemmatization → API display
    keep_stopwords=True: normalized, lemmatized, stopwords KEPT → TF-IDF training
    default:            normalized, lemmatized, stopwords removed → internal
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    normalizer = _get_hazm_normalizer()
    tokenizer = _get_hazm_tokenizer()
    stopwords = load_persian_stopwords()
    lemmatizer = _get_hazm_lemmatizer() if not for_display else None

    # Normalize
    text = normalizer.normalize(text)

    # Remove noise
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'[0-9۰-۹]+', ' ', text)
    text = re.sub(r'[^؀-ۿ\s‌‍]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    # Tokenize
    tokens = tokenizer.tokenize(text)

    clean_tokens = []
    for token in tokens:
        if len(token) <= 1:
            continue

        if for_display:
            # Display: no lemmatization, remove stopwords
            if token in stopwords:
                continue
            clean_tokens.append(token)
        elif keep_stopwords:
            # TF-IDF training: lemmatize, KEEP stopwords for proper ngram formation
            lemma = _clean_lemma(lemmatizer.lemmatize(token))
            if len(lemma) <= 1:
                continue
            clean_tokens.append(lemma)
        else:
            # Internal: lemmatize + remove stopwords
            lemma = _clean_lemma(lemmatizer.lemmatize(token))
            if lemma in stopwords or token in stopwords:
                continue
            if len(lemma) <= 1:
                continue
            clean_tokens.append(lemma)

    return " ".join(clean_tokens)


# ===================================================================
# Convenience dispatcher
# ===================================================================

def preprocess_text(text: str, language: str, for_display: bool = False,
                    keep_stopwords: bool = False) -> str:
    """Dispatch to correct preprocessor."""
    if language == "fa":
        return preprocess_text_fa(text, for_display=for_display, keep_stopwords=keep_stopwords)
    else:
        return preprocess_text_en(text, for_display=for_display, keep_stopwords=keep_stopwords)
