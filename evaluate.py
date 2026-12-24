"""Measure recall@k and MRR@10 for each retriever.  Usage: python evaluate.py"""

import time

import numpy as np

from data import load
from retrieval import METHODS, MODEL, Index, minilm

KS = (1, 3, 5, 10)


def metrics(ranks: list[int]) -> dict[str, float]:
    """`ranks` = 1-based position of the correct paragraph for each question (one correct answer each)."""
    result = {f"recall@{k}": sum(r <= k for r in ranks) / len(ranks) for k in KS}
    result["MRR@10"] = sum(1 / r for r in ranks if r <= 10) / len(ranks)
    return result


def main() -> None:
    docs, questions = load()
    print(f"{len(docs)} paragraphs, {len(questions)} questions, embedding model {MODEL}")
    embeddings = minilm()
    index = Index(docs, embeddings)
    vectors = np.array(embeddings.embed_documents([q for q, _ in questions]))
    position = {d.metadata["id"]: i for i, d in enumerate(docs)}

    print("| method | " + " | ".join([f"recall@{k}" for k in KS] + ["MRR@10"]) + " |")
    print("|---" * (len(KS) + 2) + "|")
    for method in METHODS:
        start = time.perf_counter()
        ranks = [
            index.rank(question, method, vector).index(position[doc_id]) + 1
            for (question, doc_id), vector in zip(questions, vectors)
        ]
        print(f"| {method} | " + " | ".join(f"{v:.4f}" for v in metrics(ranks).values()) + " |")
        print(f"  ({method}: {time.perf_counter() - start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
