"""Natural-language response synthesis for NewsBot 2.0 conversational interface."""


class ResponseGenerator:
    """Formats structured analytical outputs into clear natural-language briefings."""

    def format_response(self, intent: str, slots: dict, query: str, system, context: dict) -> str:
        if system is None:
            return f"Processed intent '{intent}' with slots {slots}."
        if intent == "summarize" and context.get("last_results"):
            ids = [r["article_id"] for r in context["last_results"][:3]]
            texts = system.df[system.df["article_id"].isin(ids)]["content"].tolist()
            return "Summary: " + system.summarizer.summarize(" ".join(texts), mode="balanced")
        hits = system.search_engine.search(query, top_k=3)
        context["last_results"] = hits
        formatted = "; ".join(f"[{h['category']}] {h['title']} ({h['similarity']})" for h in hits)
        return f"Top semantic matches: {formatted}"
