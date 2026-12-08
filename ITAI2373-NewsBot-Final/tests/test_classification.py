import unittest
import numpy as np
from src.analysis.classifier import NewsClassifier


class TestClassification(unittest.TestCase):
    def test_ensemble_fit_and_predict(self):
        rng = np.random.RandomState(42)
        X = rng.rand(60, 25)
        y = np.array(["Business", "Sports", "Technology"] * 20)
        clf = NewsClassifier().fit(X, y)
        res = clf.predict_with_confidence(X[:1], X[0, :20], [f"w{i}" for i in range(20)])
        self.assertIn(res["primary_category"], {"Business", "Sports", "Technology"})
        self.assertGreater(res["confidence"], 0.0)


if __name__ == "__main__":
    unittest.main()
