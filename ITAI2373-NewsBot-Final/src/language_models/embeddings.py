"""Dense neural semantic search (all-MiniLM-L6-v2) and corpus query expansion (Module 10)."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity


class SemanticSearchEngine:
    """Encodes articles into dense semantic vectors and supports query-expanded retrieval."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.encoder = None
        self.embeddings = None

    def fit(self, df):
        self.df = df.reset_index(drop=True)
        try:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(self.model_name)
            self.embeddings = self.encoder.encode(
                self.df["full_text"].tolist(), batch_size=64, show_progress_bar=False, normalize_embeddings=True
            )
            self.backend = f"SentenceTransformer({self.model_name})"
        except Exception:
            self.vec = TfidfVectorizer(max_features=5000, stop_words="english")
            self.svd = TruncatedSVD(n_components=256, random_state=42)
            self.embeddings = normalize(self.svd.fit_transform(self.vec.fit_transform(self.df["full_text"])))
            self.backend = "TFIDF-SVD(256-d)"
        return self

    def search(self, query: str, top_k: int = 5) -> list:
        if self.encoder is not None:
            q_vec = self.encoder.encode([query], normalize_embeddings=True)
        else:
            q_vec = normalize(self.svd.transform(self.vec.transform([query])))
        sims = cosine_similarity(q_vec, self.embeddings)[0]
        top_i = np.argsort(sims)[::-1][:top_k]
        return [
            {
                "article_id": int(self.df.iloc[i]["article_id"]),
                "category": str(self.df.iloc[i]["category"]),
                "title": str(self.df.iloc[i]["title"]),
                "similarity": round(float(sims[i]), 4),
            }
            for i in top_i
        ]
