"""Unified evaluation metrics for classification, topic coherence, and summarization."""
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


class Evaluator:
    """Computes macro/weighted classification metrics."""

    @staticmethod
    def classification_summary(y_true, y_pred) -> dict:
        acc = accuracy_score(y_true, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro")
        return {
            "accuracy": round(float(acc), 4),
            "macro_precision": round(float(p), 4),
            "macro_recall": round(float(r), 4),
            "macro_f1": round(float(f1), 4),
        }
