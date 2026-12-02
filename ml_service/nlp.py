"""
TruthLens NLP Preprocessing Pipeline
Performs text cleaning, Unicode normalization, tokenization, stopword removal,
suffix stemming, numeric/stylistic normalization, and n-gram feature generation.
Identical preprocessing is used at both training time and prediction time.
"""

import re
from typing import List, Dict, Any

ENGLISH_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "while", "with", "of", "at",
    "by", "for", "to", "from", "in", "on", "into", "onto", "upon", "out", "up",
    "down", "over", "under", "again", "further", "then", "once", "here", "there",
    "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same",
    "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should",
    "now", "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "as", "until", "about", "against",
    "between", "through", "during", "before", "after", "above", "below", "off",
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
    "because", "could", "would", "might", "must", "shall", "also", "may"
})

CONTRACTIONS = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "won't": "will not",
    "wouldn't": "would not",
    "can't": "cannot",
    "couldn't": "could not",
    "shouldn't": "should not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "they're": "they are",
    "we're": "we are",
    "you're": "you are",
    "i'm": "i am",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PCT_RE = re.compile(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(%|percent\b)", re.IGNORECASE)
_DECIMAL_RE = re.compile(r"\b\d+\.\d+\b")
_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")
_ALLCAPS_WORD_RE = re.compile(r"\b[A-Z]{4,}\b")
_NON_ALPHA_RE = re.compile(r"[^a-z_\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def simple_stem(word: str) -> str:
    """Lightweight deterministic suffix stemmer for English tokens."""
    if word.startswith("__") or len(word) <= 3:
        return word

    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("ied") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("sses") and len(word) > 5:
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        word = word[:-1]

    for suffix in ("ational", "tional", "ization", "fulness", "ousness", "iveness"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("ate" if suffix in ("ational", "ization") else "")

    for suffix in ("ment", "ness", "able", "ible", "ance", "ence", "ally", "ing", "ed", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            stem = word[: -len(suffix)]
            if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in ("l", "s", "z"):
                stem = stem[:-1]
            return stem

    for suffix in ("er", "or"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 5:
            stem = word[: -len(suffix)]
            if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in ("l", "s", "z"):
                stem = stem[:-1]
            return stem

    return word


def _normalize_unicode(text: str) -> str:
    return (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", " ")
        .replace("\u2013", " ")
    )


def _replace_percentage(match: re.Match) -> str:
    raw_num = match.group(1).replace(",", "")
    try:
        val = float(raw_num)
    except ValueError:
        return " percent "
    if val >= 100.0:
        return " tok_pct_triple_digit percent "
    if "." in raw_num:
        return " tok_pct_decimal percent "
    return " tok_pct_standard percent "


def clean_text(raw_text: str) -> str:
    """Clean and normalize raw news headline or article text."""
    normalized = _normalize_unicode(raw_text)

    # Capture structural cues before lowercasing/stripping punctuation
    exclam_count = normalized.count("!")
    allcaps_words = [
        w for w in _ALLCAPS_WORD_RE.findall(normalized)
        if w not in {"NASA", "NATO", "USSR", "WHO", "FDA", "CDC", "USDA", "NOAA", "FEMA", "IEEE", "HTTP", "HTML", "SARS", "AIDS"}
    ]

    text = normalized.lower()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)

    for contraction, expansion in CONTRACTIONS.items():
        text = text.replace(contraction, expansion)

    text = _PCT_RE.sub(_replace_percentage, text)
    text = _DECIMAL_RE.sub(" tok_decimal ", text)
    text = _YEAR_RE.sub(" tok_year ", text)

    text = _NON_ALPHA_RE.sub(" ", text)

    if exclam_count >= 1:
        text += " tok_exclamation"
    if len(allcaps_words) >= 2:
        text += " tok_allcaps_emphasis"

    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def tokenize(cleaned_text: str, remove_stopwords: bool = True, stem: bool = True) -> List[str]:
    """Tokenize cleaned text into normalized unigrams."""
    raw_tokens = cleaned_text.split()
    tokens: List[str] = []
    for tok in raw_tokens:
        if tok.startswith("tok_"):
            tokens.append(tok)
            continue
        if len(tok) < 2:
            continue
        if remove_stopwords and tok in ENGLISH_STOPWORDS:
            continue
        processed = simple_stem(tok) if stem else tok
        if len(processed) >= 2:
            tokens.append(processed)
    return tokens


def extract_ngrams(tokens: List[str], ngram_range=(1, 2)) -> List[str]:
    """Generate unigrams and bigrams from lexical tokens (skipping synthetic style tokens in bigrams)."""
    lexical_tokens = [t for t in tokens if not t.startswith("tok_")]
    style_tokens = [t for t in tokens if t.startswith("tok_")]

    features: List[str] = list(lexical_tokens) + style_tokens
    min_n, max_n = ngram_range
    if max_n >= 2:
        for n in range(max(2, min_n), max_n + 1):
            for i in range(len(lexical_tokens) - n + 1):
                features.append(" ".join(lexical_tokens[i : i + n]))
    return features


def preprocess_document(raw_text: str) -> Dict[str, Any]:
    """Run the full NLP preprocessing pipeline and return both features and summary stats."""
    cleaned = clean_text(raw_text)
    raw_word_count = len([w for w in cleaned.split() if not w.startswith("tok_")]) if cleaned else 0
    tokens = tokenize(cleaned, remove_stopwords=True, stem=True)
    ngrams = extract_ngrams(tokens, ngram_range=(1, 2))
    lexical_count = len([t for t in tokens if not t.startswith("tok_")])
    return {
        "cleaned_text": cleaned,
        "raw_word_count": raw_word_count,
        "tokens": tokens,
        "lexical_token_count": lexical_count,
        "ngrams": ngrams,
    }
