"""Hybrid TF-IDF, VADER sentiment, and structural length feature engineering (Module 3)."""
import numpy as np
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler


class FeatureExtractor:
    """Combines sublinear n-gram TF-IDF features with leak-free scaled metadata features."""

    def __init__(self, max_features: int = 6000, ngram_range=(1, 2)):
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,
            max_df=0.85,
            sublinear_tf=True,
        )
        self.scaler = MinMaxScaler()
        self.sia = SentimentIntensityAnalyzer()

    def _metadata_matrix(self, raw_texts, fit: bool = False) -> np.ndarray:
        rows = []
        for txt in raw_texts:
            s = str(txt)
            sc = self.sia.polarity_scores(s)
            words = s.split()
            avg_w = float(np.mean([len(w) for w in words])) if words else 0.0
            rows.append([(sc["compound"] + 1.0) / 2.0, sc["pos"], sc["neg"], sc["neu"], len(s), len(words), avg_w])
        mat = np.asarray(rows, dtype=float)
        return self.scaler.fit_transform(mat) if fit else self.scaler.transform(mat)

    def fit_transform(self, processed_texts, raw_texts) -> np.ndarray:
        x_tf = self.tfidf.fit_transform(processed_texts).toarray()
        x_meta = self._metadata_matrix(raw_texts, fit=True)
        return np.hstack([x_tf, x_meta])

    def transform(self, processed_texts, raw_texts) -> np.ndarray:
        x_tf = self.tfidf.transform(processed_texts).toarray()
        x_meta = self._metadata_matrix(raw_texts, fit=False)
        return np.hstack([x_tf, x_meta])
