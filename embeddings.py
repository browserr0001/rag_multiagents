"""
Custom embedding function for the RAG demo.

Why this exists: sentence-transformer / neural embedding model downloads are
blocked in this sandbox's network egress, so this project uses a TF-IDF +
Truncated SVD (Latent Semantic Analysis) pipeline instead, fit once on the
document corpus at ingestion time and reused at query time. This produces
fixed-length dense vectors that Chroma stores and searches exactly like it
would neural embeddings -- the vector database mechanics (indexing, cosine/L2
similarity search, persistence) are identical to a production setup; only the
embedding *model* differs. Swapping this for `sentence-transformers` or a
hosted embeddings API (Bedrock Titan Embeddings, OpenAI, Voyage, etc.) later
is a one-file change -- see `SentenceTransformerEmbeddingFunction` stub below.
"""

import pickle
from pathlib import Path
from typing import List

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
import numpy as np

MODEL_PATH = Path(__file__).parent / "models" / "embedder.pkl"


class LSAEmbeddingFunction:
    """Chroma-compatible embedding function backed by TF-IDF + LSA."""

    def __init__(self, n_components: int = 128):
        self.n_components = n_components
        self.pipeline: Pipeline | None = None
        if MODEL_PATH.exists():
            self.load()

    def fit(self, corpus: List[str]) -> None:
        """Fit TF-IDF + SVD on the full chunk corpus. Call once at ingestion."""
        n_components = min(self.n_components, max(2, len(corpus) - 1))
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(stop_words="english", max_features=20000)),
                ("svd", TruncatedSVD(n_components=n_components, random_state=42)),
            ]
        )
        self.pipeline.fit(corpus)

    def save(self) -> None:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(self.pipeline, f)

    def load(self) -> None:
        with open(MODEL_PATH, "rb") as f:
            self.pipeline = pickle.load(f)

    def __call__(self, input: List[str]) -> List[List[float]]:
        if self.pipeline is None:
            raise RuntimeError(
                "Embedding pipeline not fit yet. Run ingest.py first, "
                "or call .fit()/.load()."
            )
        vecs = self.pipeline.transform(list(input))
        vecs = np.asarray(vecs, dtype=float)
        return vecs.tolist()

    def embed_query(self, input: List[str]) -> List[List[float]]:
        # Chroma calls this for query-time embedding; some embedding models
        # embed queries differently from documents, but our LSA pipeline uses
        # the same transform for both.
        return self.__call__(input)

    def name(self) -> str:
        # Required by Chroma's EmbeddingFunction protocol so it can detect
        # conflicts between the function passed in code and the one recorded
        # in the collection's persisted config.
        return "lsa_tfidf_svd"


# ---------------------------------------------------------------------------
# Drop-in replacement once real network/API access is available. Not used by
# default in this demo -- kept here so the swap is a single line in ingest.py
# and rag_graph.py (change LSAEmbeddingFunction() -> this class).
# ---------------------------------------------------------------------------
class SentenceTransformerEmbeddingFunction:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # pip install sentence-transformers

        self.model = SentenceTransformer(model_name)

    def __call__(self, input: List[str]) -> List[List[float]]:
        return self.model.encode(list(input), convert_to_numpy=True).tolist()
