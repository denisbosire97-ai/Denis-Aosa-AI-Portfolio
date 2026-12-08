"""Enhanced multi-stage text normalization and lemmatization pipeline (Modules 1-2)."""
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


class TextPreprocessor:
    """Cleans HTML/URLs, normalizes tokens, removes stopwords, and lemmatizes text."""

    def __init__(self, language: str = "english"):
        for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
            nltk.download(pkg, quiet=True)
        self.stop_words = set(stopwords.words(language))
        self.lemmatizer = WordNetLemmatizer()

    def clean_raw(self, text: str) -> str:
        if not text:
            return ""
        cleaned = re.sub(r"<[^>]+>|https?://\S+|\S+@\S+", " ", str(text).lower())
        cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()

    def preprocess(self, text: str) -> str:
        cleaned = self.clean_raw(text)
        tokens = [
            self.lemmatizer.lemmatize(tok)
            for tok in word_tokenize(cleaned)
            if len(tok) > 2 and tok not in self.stop_words
        ]
        return " ".join(tokens)
