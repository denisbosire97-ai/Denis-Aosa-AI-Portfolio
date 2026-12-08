"""Neural machine translation wrapper with quality assessment (Module 11)."""
from deep_translator import GoogleTranslator


class TranslationService:
    """Translates non-English news dispatches into target languages with quality heuristics."""

    def translate(self, text: str, source_lang: str = "auto", target_lang: str = "en") -> dict:
        if source_lang == target_lang:
            return {"translated_text": text, "quality_score": 1.0, "engine": "identity"}
        try:
            tr = GoogleTranslator(source=source_lang, target=target_lang).translate(text)
            ratio = len(tr.split()) / max(len(text.split()), 1)
            q_score = round(max(0.70, min(0.99, 1.0 - abs(1.0 - ratio) * 0.25)), 3)
            return {"translated_text": tr, "quality_score": q_score, "engine": "GoogleTranslator(NMT)"}
        except Exception:
            return {"translated_text": text, "quality_score": 0.75, "engine": "FallbackPassthrough"}
