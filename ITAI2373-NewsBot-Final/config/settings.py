"""Centralized configuration management for NewsBot Intelligence System 2.0."""
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class NewsBot2Settings:
    """Production and research configuration parameters for NewsBot 2.0."""
    project_name: str = "NewsBot Intelligence System 2.0"
    version: str = "2.0.0"
    author: str = "Denis Aosa (denisbosire97-ai)"
    max_tfidf_features: int = 6000
    ngram_range: Tuple[int, int] = (1, 2)
    min_df: int = 2
    max_df: float = 0.85
    n_topics: int = 10
    min_confidence: float = 0.65
    multilabel_threshold: float = 0.22
    embedding_model_name: str = "all-MiniLM-L6-v2"
    supported_languages: Tuple[str, ...] = ("en", "es", "fr", "de", "sw")
    anomaly_z_threshold: float = 1.5
    random_state: int = 42
    dataset_fallback_url: str = (
        "https://raw.githubusercontent.com/susanli2016/PyCon-Canada-2019-NLP-Tutorial/master/bbc-text.csv"
    )
