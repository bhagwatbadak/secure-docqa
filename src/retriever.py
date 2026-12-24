"""
retriever.py - STEP 3 of RAG: find the chunks that best match a question.

Two interchangeable retrievers. Both have the same two methods:
    build(chunks)          -> prepare the search index
    search(question, k)    -> top-k chunks, each with a similarity score (0 to 1)

1. TfidfRetriever      matches WORDS. Fast, no downloads. Misses synonyms
                       ("holiday" will not match "leave").
2. EmbeddingRetriever  matches MEANING. Each chunk becomes a list of numbers
                       (an "embedding") from a neural model. Chunks with a
                       similar meaning get similar numbers, so "holiday" finds
                       "leave". The vectors are stored in FAISS, a vector
                       database/index built for fast similarity search.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class TfidfRetriever:
    default_min_score = 0.12          # below this, the system refuses to answer

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.chunks = []
        self.matrix = None

    def build(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def search(self, question: str, k: int = 3) -> list[dict]:
        q_vec = self.vectorizer.transform([question])
        scores = linear_kernel(q_vec, self.matrix).ravel()
        top = scores.argsort()[::-1][:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]


class EmbeddingRetriever:
    default_min_score = 0.30          # cosine similarity; tune this on your own documents

    def __init__(self, embed_fn=None,
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        embed_fn: optional function (list of texts -> 2D array). Used in tests so
                  they do not need to download a model. Normally leave it None:
                  the sentence-transformers model is then loaded on first use
                  (about 90 MB download, only once).
        """
        self._embed_fn = embed_fn
        self.model_name = model_name
        self.chunks = []
        self.index = None

    def _embed(self, texts: list[str]) -> np.ndarray:
        import faiss
        if self._embed_fn is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(self.model_name)
            self._embed_fn = lambda t: model.encode(t, convert_to_numpy=True,
                                                    show_progress_bar=False)
        vecs = np.asarray(self._embed_fn(texts), dtype="float32")
        # Normalising to length 1 makes "inner product" equal to cosine similarity.
        faiss.normalize_L2(vecs)
        return vecs

    def build(self, chunks: list[dict]) -> None:
        import faiss
        self.chunks = chunks
        vecs = self._embed([c["text"] for c in chunks])
        self.index = faiss.IndexFlatIP(vecs.shape[1])   # exact inner-product search
        self.index.add(vecs)                            # store all chunk vectors

    def search(self, question: str, k: int = 3) -> list[dict]:
        q = self._embed([question])
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [{**self.chunks[i], "score": float(s)}
                for s, i in zip(scores[0], ids[0]) if i != -1]
