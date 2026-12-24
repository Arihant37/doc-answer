"""Three retrievers over the same paragraphs: BM25 (words), embeddings (meaning), hybrid (both)."""

import re

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
METHODS = ("bm25", "embedding", "hybrid")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf(rankings: list[list[int]], c: int = 60) -> list[int]:
    """Reciprocal rank fusion: score = sum of 1/(c + rank). Uses ranks only, so score scales don't matter."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (c + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Index:
    # shortcut: everything is in memory and scored by brute force; use a vector DB beyond ~100k passages.
    def __init__(self, docs: list[Document], embeddings: Embeddings):
        self.docs = docs
        self.embeddings = embeddings
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in docs])
        self.vectors = np.array(embeddings.embed_documents([d.page_content for d in docs]))

    def rank(self, query: str, method: str, vector: np.ndarray | None = None) -> list[int]:
        """All document positions, best first. `vector` lets the evaluation embed queries in one batch."""
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
        if method == "hybrid":
            return rrf([self.rank(query, "bm25"), self.rank(query, "embedding", vector)])
        if method == "bm25":
            scores = self.bm25.get_scores(tokenize(query))
        else:
            if vector is None:
                vector = np.array(self.embeddings.embed_query(query))
            scores = self.vectors @ vector  # vectors are unit length, so dot product = cosine
        return np.argsort(-scores, kind="stable").tolist()

    def search(self, query: str, method: str = "hybrid", k: int = 4) -> list[Document]:
        return [self.docs[i] for i in self.rank(query, method)[:k]]


def minilm() -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings  # slow import, not needed by tests

    return HuggingFaceEmbeddings(
        model_name=MODEL, model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True}
    )
