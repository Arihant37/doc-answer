# DocAnswer

A small FastAPI service that answers questions over a set of documents and cites the passages it used.
Built with LangChain. Retrieval is measured; answer generation is **not yet evaluated** (see below).

## In plain words

You ask a question. The service first finds the few paragraphs most likely to hold the answer, then asks a language model to answer using only those, and shows which paragraphs it used. Without a model it still returns the paragraphs.

## Flow

```mermaid
flowchart LR
    Q[Question] --> B["Keyword search (BM25)"]
    Q --> V["Embedding search (MiniLM)"]
    B --> H["Hybrid: reciprocal rank fusion"]
    V --> H
    H --> K[Top numbered passages]
    K --> C{LLM configured?}
    C -- yes --> L[LLM answer with citations]
    C -- no --> R[Passages only]
```

## Sample output

`POST /ask` with no model configured (real response, passage text shortened here):

```json
{"question": "Who won Super Bowl 50?", "k": 2, "method": "hybrid"}
```

```json
{
  "answer": null,
  "generation": "off",
  "sources": [
    {
      "n": 1,
      "id": "p0",
      "title": "Super Bowl 50",
      "text": "Super Bowl 50 was an American football game to determine the champion of the National Football League (NFL) for the 2015 season. The American Football Conferenc..."
    },
    {
      "n": 2,
      "id": "p31",
      "title": "Super Bowl 50",
      "text": "In addition to the Vince Lombardi Trophy that all Super Bowl champions receive, the winner of Super Bowl 50 will also receive a large, 18-karat gold-plated \"50\"..."
    }
  ],
  "message": "Generation is off: set LLM_BASE_URL and LLM_MODEL (and LLM_API_KEY if the server needs one)."
}
```

## How it works

```
question -> retrieve top-k paragraphs (BM25 / embeddings / hybrid) -> numbered passages
         -> prompt -> any OpenAI-compatible LLM -> answer with [n] citations
```

| file | what it does |
|---|---|
| `data.py` | downloads SQuAD once (checksum pinned) and turns paragraphs into LangChain `Document`s |
| `retrieval.py` | BM25 (`rank-bm25`), embeddings (`all-MiniLM-L6-v2`, CPU), hybrid (reciprocal rank fusion) |
| `app.py` | FastAPI endpoints, prompt, LLM call |
| `evaluate.py` | recall@k and MRR@10 for the three retrievers |
| `evaluate_generation.py` | answer and citation scoring on 20 sampled questions |
| `test_app.py` | tests; no dataset, model or real LLM needed |

## Run (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python evaluate.py          # retrieval numbers below
.venv\Scripts\python -m uvicorn app:app   # http://127.0.0.1:8000/docs
```

The first run downloads the dataset (about 5 MB) and the embedding model from Hugging Face.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ask -Method Post -ContentType application/json -Body '{"question": "Who won Super Bowl 50?", "k": 3, "method": "hybrid"}'
```

The response has `answer`, `generation` (`on` / `off` / `error`) and `sources`: the passages, numbered to match
the citations, each with its paragraph id and article title.

## Generation

Set `LLM_BASE_URL` and `LLM_MODEL`, plus `LLM_API_KEY` if the server needs one. Without the first two, `/ask`
returns the retrieved passages and says generation is off. With no key, no `Authorization` header is sent.

A keyless endpoint that works this way is OVHcloud AI Endpoints:

```powershell
$env:LLM_BASE_URL = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
$env:LLM_MODEL = "gpt-oss-20b"
```

It rejects a made-up key (HTTP 403). The anonymous quota can be very small: the one call made here succeeded and
its headers reported a limit of 1 per year with 0 remaining (reset in about 7 days). Use your own endpoint or key
for real use. Questions and passages are sent to whatever server you configure.

### What was and was not tested

- The request and response path is tested against a local stub server that imitates `/chat/completions`.
- One trivial prompt ("Reply with the word ok.") was sent to the OVH endpoint with `curl`, not through this app.
- **No real answers were generated**, so answer correctness and citation accuracy are unknown.
  `evaluate_generation.py` is ready to measure them: it samples 20 questions (seed 0) and checks whether the answer
  contains a reference answer and whether it cites the paragraph the question was written for.

## Retrieval results

Measured with `python evaluate.py` on all 10,570 questions over 2,067 paragraphs, CPU only (takes several minutes):

| method | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 |
|---|---|---|---|---|---|
| BM25 | **0.7503** | 0.8746 | 0.9054 | 0.9362 | 0.8179 |
| embedding | 0.6251 | 0.8077 | 0.8640 | 0.9172 | 0.7270 |
| hybrid | 0.7395 | **0.8892** | **0.9255** | **0.9604** | **0.8203** |

- BM25 clearly beats this embedding model on this dataset (see the first limit below).
- Hybrid finds the right paragraph most often from k=3 upward (+2.4 points over BM25 at k=10), but BM25 is
  slightly better at k=1. MRR is nearly the same.
- The service therefore defaults to hybrid with k=4. That default was picked from these same questions; there is no
  separate held-out set.

## Limits

- SQuAD questions were written while looking at their paragraph, so they share many words with it. This favours
  BM25; results on real user questions may rank the methods differently.
- Each question has one "correct" paragraph, so another paragraph that also answers it counts as a miss.
- Questions were written with the article in view; some are ambiguous across 48 articles.
- The embedding model reads at most 256 tokens, so embedding search ignores the tail of longer paragraphs (168 of 2,067).
- One embedding model, no reranker, no chunking or parameter tuning.
- The index is built in memory at every start and searched by brute force. There is no upload endpoint,
  authentication or rate limiting; do not expose it publicly.

## Data

[SQuAD v1.1 dev set](https://rajpurkar.github.io/SQuAD-explorer/) (Rajpurkar et al., 2016),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It is downloaded at run time and not stored in
this repository.
