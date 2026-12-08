"""LDA and NMF topic discovery, UMass coherence, and temporal trend tracking (Module 9)."""
import math
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.cluster import KMeans


class TopicModeler:
    """Discovers latent themes via LDA and NMF and tracks temporal topic evolution."""

    def __init__(self, n_topics: int = 10, method: str = "nmf"):
        self.n_topics = n_topics
        self.method = method
        self.count_vec = CountVectorizer(max_features=3500, min_df=4, max_df=0.8, ngram_range=(1, 2))
        self.tfidf_vec = TfidfVectorizer(max_features=3500, min_df=4, max_df=0.8, ngram_range=(1, 2))
        self.lda = LatentDirichletAllocation(n_components=n_topics, max_iter=20, learning_method="batch", random_state=42)
        self.nmf = NMF(n_components=n_topics, init="nndsvd", max_iter=300, random_state=42)
        self.kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)

    def fit_transform(self, processed_docs):
        x_cnt = self.count_vec.fit_transform(processed_docs)
        x_tf = self.tfidf_vec.fit_transform(processed_docs)
        self.lda_topics_ = self.lda.fit_transform(x_cnt)
        self.nmf_topics_ = self.nmf.fit_transform(x_tf)
        self.clusters_ = self.kmeans.fit_predict(self.nmf_topics_)
        return self.nmf_topics_ if self.method == "nmf" else self.lda_topics_

    def get_topic_words(self, topic_id: int, n_words: int = 10, method: str = None):
        m = method or self.method
        comp = self.nmf.components_[topic_id] if m == "nmf" else self.lda.components_[topic_id]
        vocab = self.tfidf_vec.get_feature_names_out() if m == "nmf" else self.count_vec.get_feature_names_out()
        return [str(vocab[i]) for i in np.argsort(comp)[::-1][:n_words]]

    def track_evolution(self, dates, dominant_topics) -> pd.DataFrame:
        quarters = pd.to_datetime(dates).dt.to_period("Q").astype(str)
        return pd.crosstab(quarters, dominant_topics, normalize="index") * 100.0
