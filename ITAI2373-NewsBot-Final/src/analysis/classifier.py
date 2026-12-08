"""Calibrated soft-voting ensemble news classifier with feature attributions (Module 7)."""
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier


class NewsClassifier:
    """Soft-voting ensemble combining MultinomialNB, LogisticRegression, and Calibrated LinearSVC."""

    def __init__(self, min_confidence: float = 0.65, multilabel_threshold: float = 0.22):
        self.min_confidence = min_confidence
        self.multilabel_threshold = multilabel_threshold
        self.models = {
            "MultinomialNB": MultinomialNB(alpha=0.3),
            "LogisticRegression": LogisticRegression(max_iter=1000, C=2.0, random_state=42),
            "CalibratedLinearSVC": CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), cv=3),
        }
        self.ensemble = VotingClassifier(
            estimators=list(self.models.items()),
            voting="soft",
            weights=[1.1, 1.2, 1.3],
        )
        self.classes_ = None

    def fit(self, X_train: np.ndarray, y_train):
        self.ensemble.fit(X_train, y_train)
        self.classes_ = self.ensemble.classes_
        return self

    def predict_with_confidence(self, x_combined: np.ndarray, x_tfidf_row: np.ndarray, vocab) -> dict:
        probs = self.ensemble.predict_proba(x_combined)[0]
        order = np.argsort(probs)[::-1]
        cls_idx = int(order[0])
        primary = str(self.classes_[cls_idx])
        secondary = [str(self.classes_[i]) for i in order[1:] if probs[i] >= self.multilabel_threshold]

        lr = self.ensemble.named_estimators_["LogisticRegression"]
        contrib = x_tfidf_row * lr.coef_[cls_idx, : len(vocab)]
        top_idx = np.argsort(contrib)[::-1][:5]
        top_features = [str(vocab[i]) for i in top_idx if contrib[i] > 0]

        return {
            "primary_category": primary,
            "confidence": round(float(probs[cls_idx]), 4),
            "secondary_categories": secondary,
            "probabilities": {str(self.classes_[i]): round(float(probs[i]), 4) for i in order},
            "top_influential_features": top_features,
            "needs_human_review": bool(probs[cls_idx] < self.min_confidence),
        }
