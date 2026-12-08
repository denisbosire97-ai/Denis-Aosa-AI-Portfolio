"""Cross-lingual framing and regional perspective comparator (Module 11)."""
import pandas as pd


class CrossLingualAnalyzer:
    """Compares sentiment, framing, and regional priorities across multilingual coverage."""

    CULTURAL_FRAMES = {
        "en": "Market-innovation & enterprise efficiency framing",
        "es": "Labor protection & SME financial inclusion emphasis",
        "fr": "Digital sovereignty & institutional regulatory framing",
        "de": "Industrial reliability, privacy & macroeconomic caution",
        "sw": "Mobile-first leapfrogging & grassroots economic inclusion",
    }

    def summarize_perspectives(self, df_multilingual: pd.DataFrame) -> pd.DataFrame:
        return (
            df_multilingual.groupby("lang_true")
            .agg(mean_sentiment=("sentiment_compound", "mean"), articles=("lang_true", "count"))
            .reset_index()
        )
