"""Run real generation on a random sample of questions.

Usage: set LLM_BASE_URL and LLM_MODEL, then: python evaluate_generation.py
Waits between calls (31 s, for a 2 requests/minute limit) and retries on HTTP 429.
"""

import json
import random
import re
import string
import sys
import time
from pathlib import Path

from openai import RateLimitError

from app import cite, generate, llm_from_env
from data import download, load
from retrieval import Index, minilm

N, SEED, K, WAIT_SECONDS = 20, 0, 4, 31
OUT = Path(__file__).parent / "results" / "generation.jsonl"


def normalize(text: str) -> str:
    """SQuAD-style: lower case, no punctuation or articles, single spaces."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def contains_answer(text: str, golds: list[str]) -> bool:
    """Whole-word match, so a gold answer "4" does not match "1945"."""
    padded = f" {normalize(text)} "
    return any(f" {normalize(g)} " in padded for g in golds)


def cited_numbers(answer: str, k: int) -> list[int]:
    """Passage numbers in [1], [1, 2] or the 【1†...】 style some models use."""
    groups = re.findall(r"[\[【]\s*(\d+(?:\s*,\s*\d+)*)", answer)
    return sorted({n for g in groups for n in map(int, g.split(",")) if 1 <= n <= k})


def score(answer: str, sources: list[dict], gold_id: str, golds: list[str]) -> dict:
    cited = cited_numbers(answer, len(sources))
    # Citation markers are removed first so that "[1]" cannot count as the answer "1".
    prose = re.sub(r"\[[\d,\s]+\]|【[^】]*】", " ", answer)
    return {
        "gold_retrieved": any(s["id"] == gold_id for s in sources),
        "correct": contains_answer(prose, golds),
        "cited": cited,
        "cites_gold": any(sources[n - 1]["id"] == gold_id for n in cited),
        "abstained": normalize(answer).replace("’", "").startswith("i dont know"),
    }


def ask_with_retry(llm, question: str, sources: list[dict]) -> str:
    for attempt in range(6):
        try:
            return generate(llm, question, sources)
        except RateLimitError as error:
            retry_after = error.response.headers.get("retry-after", "")
            print(f"  429, retry-after={retry_after!r}", flush=True)
            wait = int(retry_after) if retry_after.isdigit() else 60
            if attempt == 5 or wait > 600:
                raise
            time.sleep(wait + 1)


def main() -> None:
    llm = llm_from_env()
    if llm is None:
        sys.exit("Set LLM_BASE_URL and LLM_MODEL first.")
    llm.max_retries = 0  # retries are handled here, so they respect the rate limit
    docs, questions = load()
    index = Index(docs, minilm())
    raw = json.loads(download().read_text(encoding="utf-8"))
    golds = {
        qa["question"]: [a["text"] for a in qa["answers"]]
        for article in raw["data"]
        for paragraph in article["paragraphs"]
        for qa in paragraph["qas"]
    }
    sample = random.Random(SEED).sample(questions, N)

    OUT.parent.mkdir(exist_ok=True)
    rows = []
    with OUT.open("w", encoding="utf-8", newline="\n") as out:
        for i, (question, gold_id) in enumerate(sample, start=1):
            if i > 1:
                time.sleep(WAIT_SECONDS)
            sources = cite(index.search(question, "hybrid", K))
            answer = ask_with_retry(llm, question, sources)
            row = {
                "question": question,
                "gold_answers": sorted(set(golds[question])),
                "gold_paragraph": gold_id,
                "retrieved": [s["id"] for s in sources],
                "answer": answer,
                **score(answer, sources, gold_id, golds[question]),
            }
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{i}/{N} correct={row['correct']} cites_gold={row['cites_gold']} {question}", flush=True)

    print(f"\n{N} questions, seed {SEED}, hybrid top-{K}, model {llm.model_name}")
    for name in ("gold_retrieved", "correct", "cites_gold", "abstained"):
        print(f"{name}: {sum(r[name] for r in rows)}/{N}")
    print(f"answers with a citation: {sum(bool(r['cited']) for r in rows)}/{N}")


if __name__ == "__main__":
    main()
