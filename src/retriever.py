"""
retriever.py - STEP 3 of RAG: find the chunks that best match a question.

Two interchangeable retrievers. Both have the same two methods:
    build(chunks)          -> prepare the search index
    search(question, k)    -> top-k chunks, each with a similarity score (0 to 1)

1. TfidfRetriever      matches words (English) or character pieces (Hindi/Marathi).
2. EmbeddingRetriever  matches MEANING with a multilingual neural model, so a
                       Marathi question can find a Hindi or English passage.
"""
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from src.text_utils import has_devanagari, prepare_for_char_search


class TfidfRetriever:
    """
    English documents  -> classic word TF-IDF (stop words removed).
    Hindi/Marathi docs -> TF-IDF on character n-grams. Marathi and Hindi words
                          change their endings a lot (रजा, रजेचे, रजेसाठी), and
                          character pieces still overlap, so they match.
    The mode is chosen automatically when the documents are indexed.
    """
    WORD_MIN_SCORE = 0.12
    CHAR_MIN_SCORE = 0.21

    def __init__(self):
        self.mode = "word"
        self.vectorizer = None
        self.chunks = []
        self.matrix = None

    @property
    def default_min_score(self) -> float:
        return self.CHAR_MIN_SCORE if self.mode == "char" else self.WORD_MIN_SCORE

    def build(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.mode = "char" if any(has_devanagari(t) for t in texts) else "word"
        if self.mode == "word":
            self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        else:
            self.vectorizer = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True,
                preprocessor=prepare_for_char_search)
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, question: str, k: int = 3) -> list[dict]:
        q_vec = self.vectorizer.transform([question])
        scores = linear_kernel(q_vec, self.matrix).ravel()
        top = scores.argsort()[::-1][:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]


class EmbeddingRetriever:
    default_min_score = 0.30          # cosine similarity; tune this on your own documents

    # Multilingual model: understands English, Hindi, Marathi and about 50 other languages.
    # Change it with the EMBEDDING_MODEL environment variable.
    DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self, embed_fn=None, model_name: str | None = None):
        """
        embed_fn: optional function (list of texts -> 2D array). Used in tests so
                  they do not need to download a model. Normally leave it None.
        """
        self._embed_fn = embed_fn
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", self.DEFAULT_MODEL)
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
        faiss.normalize_L2(vecs)      # length 1 -> inner product equals cosine similarity
        return vecs

    def build(self, chunks: list[dict]) -> None:
        import faiss
        self.chunks = chunks
        vecs = self._embed([c["text"] for c in chunks])
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    def search(self, question: str, k: int = 3) -> list[dict]:
        q = self._embed([question])
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [{**self.chunks[i], "score": float(s)}
                for s, i in zip(scores[0], ids[0]) if i != -1]
