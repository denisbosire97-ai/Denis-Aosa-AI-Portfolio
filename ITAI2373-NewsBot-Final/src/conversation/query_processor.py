"""Stateful natural-language query processor with multi-turn slot memory (Module 12)."""
import re
from .intent_classifier import IntentClassifier
from .response_generator import ResponseGenerator


class QueryProcessor:
    """Maintains dialogue context and executes natural-language analytical queries."""

    CATEGORIES = {
        "business": "Business", "entertainment": "Entertainment",
        "politics": "Politics", "sports": "Sports",
        "tech": "Technology", "technology": "Technology",
    }

    def __init__(self, system=None):
        self.system = system
        self.intent_clf = IntentClassifier()
        self.responder = ResponseGenerator()
        self.context = {"last_category": None, "last_results": []}
        self.history = []

    def extract_slots(self, query: str) -> dict:
        q = str(query).lower()
        cat = next((v for k, v in self.CATEGORIES.items() if re.search(rf"\b{k}\b", q)), self.context["last_category"])
        sentiment = "positive" if "positive" in q else "negative" if "negative" in q else None
        return {"category": cat, "sentiment": sentiment}

    def process(self, query: str) -> dict:
        intent = self.intent_clf.predict_intent(query, bool(self.context["last_results"]))
        slots = self.extract_slots(query)
        if slots["category"]:
            self.context["last_category"] = slots["category"]
        reply = self.responder.format_response(intent, slots, query, self.system, self.context)
        turn = {"query": query, "intent": intent, "slots": slots, "response": reply}
        self.history.append(turn)
        return turn
