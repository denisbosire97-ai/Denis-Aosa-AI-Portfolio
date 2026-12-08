"""Natural-language intent detection for NewsBot 2.0 conversational queries (Module 12)."""
import re


class IntentClassifier:
    """Classifies user utterances into actionable analytical intents."""

    PATTERNS = {
        "compare": r"\bcompare\b|\bversus\b|\bvs\b|\bdifference between\b",
        "summarize": r"\bsummarize\b|\bsummary\b|\bbrief\b|\btldr\b",
        "sentiment_trend": r"\bsentiment\b|\bmood\b|\btone\b|\banomal",
        "entity_graph": r"\bconnected\b|\brelationship\b|\bnetwork\b|\bwho\b|\bentities\b",
        "translate": r"\btranslate\b|\bspanish\b|\bfrench\b|\bswahili\b|\bgerman\b",
        "search": r"\bshow\b|\bfind\b|\bsearch\b|\bnews about\b|\barticles\b",
    }

    def predict_intent(self, query: str, has_prior_results: bool = False) -> str:
        q = str(query).lower()
        for intent, pat in self.PATTERNS.items():
            if re.search(pat, q):
                return intent
        if has_prior_results and ("them" in q or "those" in q):
            return "summarize"
        return "search"
