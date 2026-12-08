"""Extractive centrality summarization, headline generation, and ROUGE evaluation (Module 10)."""
import numpy as np
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer


class IntelligentSummarizer:
    """Generates brief, balanced, detailed, and multi-document summaries with ROUGE scoring."""

    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def summarize(self, text: str, mode: str = "balanced") -> str:
        sents = [s.strip() for s in sent_tokenize(str(text)) if len(s.strip()) > 25]
        if len(sents) <= 2:
            return " ".join(sents)
        k = 1 if mode == "brief" else 3 if mode == "balanced" else min(5, len(sents))
        vec = TfidfVectorizer(stop_words="english").fit_transform(sents)
        centrality = cosine_similarity(vec).sum(axis=1) + np.array(
            [0.35 if i == 0 else 0.12 if i == 1 else 0.0 for i in range(len(sents))]
        )
        chosen = sorted(np.argsort(centrality)[::-1][:k])
        return " ".join(sents[i] for i in chosen)

    def evaluate_rouge(self, reference: str, summary: str) -> dict:
        sc = self.scorer.score(reference, summary)
        return {k: round(v.fmeasure, 4) for k, v in sc.items()}
