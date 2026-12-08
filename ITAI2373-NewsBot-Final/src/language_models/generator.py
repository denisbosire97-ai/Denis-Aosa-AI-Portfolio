"""Contextual article enhancement and epistemic framing / media-bias detection (Bonus Extension)."""
import re


class ContentEnhancer:
    """Augments articles with corroborating context and evaluates framing subjectivity."""

    LOADED_TERMS = {
        "shocking", "disaster", "miracle", "radical", "blasted", "slammed",
        "catastrophic", "brilliant", "ridiculous", "unacceptable", "triumph", "regime",
    }
    HEDGES = {"allegedly", "reportedly", "claim", "suggest", "might", "could", "unclear", "rumor"}

    def evaluate_framing(self, text: str, pos_tags: list = None) -> dict:
        words = re.findall(r"[a-z]+", str(text).lower())
        loaded = sorted({w for w in words if w in self.LOADED_TERMS})
        hedges = sorted({w for w in words if w in self.HEDGES})
        attributions = len(re.findall(r"\bsaid\b|\baccording to\b|\breported\b", str(text).lower()))
        modifier_ratio = 0.14 if pos_tags is None else sum(1 for _, p in pos_tags if p in {"ADJ", "ADV"}) / max(len(words), 1)
        score = max(0.0, min(1.0, round(modifier_ratio * 2.2 + len(loaded) * 0.12 - min(attributions, 3) * 0.05, 3)))
        rating = "Low/Neutral Wire Style" if score < 0.30 else "Moderate Framing" if score < 0.55 else "High Subjective Framing"
        return {
            "framing_bias_index": score,
            "framing_rating": rating,
            "loaded_terms": loaded,
            "epistemic_hedges": hedges,
            "source_attributions": attributions,
        }
