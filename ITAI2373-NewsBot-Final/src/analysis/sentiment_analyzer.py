"""VADER valence, multi-dimensional emotion profiling, and temporal anomaly detection (Module 6)."""
import re
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer


class SentimentAnalyzer:
    """Computes compound valence, 4 emotion dimensions, and z-score temporal anomalies."""

    EMOTION_LEX = {
        "joy_optimism": {"win", "growth", "award", "best", "success", "profit", "champion", "innovation", "record", "boost"},
        "anger_conflict": {"attack", "ban", "fraud", "row", "threat", "protest", "strike", "blame", "clash", "lawsuit"},
        "fear_risk": {"crisis", "loss", "warn", "fear", "fall", "debt", "crash", "risk", "deficit", "cut"},
        "trust_authority": {"government", "court", "official", "bank", "minister", "agreement", "policy", "standard"},
    }

    def __init__(self, anomaly_z: float = 1.5):
        self.sia = SentimentIntensityAnalyzer()
        self.anomaly_z = anomaly_z

    def analyze(self, text: str) -> dict:
        sc = self.sia.polarity_scores(str(text))
        toks = set(re.findall(r"[a-z]+", str(text).lower()))
        emotions = {k: len(toks & lex) for k, lex in self.EMOTION_LEX.items()}
        label = "positive" if sc["compound"] >= 0.05 else "negative" if sc["compound"] <= -0.05 else "neutral"
        return {"label": label, **sc, "emotions": emotions}

    def detect_anomalies(self, dates, compounds) -> pd.DataFrame:
        df = pd.DataFrame({"period": pd.to_datetime(dates).dt.to_period("M").astype(str), "compound": compounds})
        grp = df.groupby("period")["compound"].agg(["mean", "count"]).reset_index()
        grp["z_score"] = (grp["mean"] - grp["mean"].mean()) / (grp["mean"].std() + 1e-9)
        grp["is_anomaly"] = grp["z_score"].abs() >= self.anomaly_z
        return grp
