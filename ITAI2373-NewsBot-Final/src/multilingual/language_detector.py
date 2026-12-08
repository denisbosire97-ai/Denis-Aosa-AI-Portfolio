"""Automatic language identification with confidence scoring (Module 11)."""
from langdetect import detect_langs, DetectorFactory

DetectorFactory.seed = 42


class LanguageDetector:
    """Identifies ISO-639-1 language codes and confidence probabilities."""

    def detect(self, text: str) -> dict:
        try:
            probs = detect_langs(str(text))
            return {"lang": probs[0].lang, "confidence": round(float(probs[0].prob), 4)}
        except Exception:
            return {"lang": "en", "confidence": 0.5}
