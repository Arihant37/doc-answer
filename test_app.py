"""Fast tests: no dataset or model download. Embeddings are fake; the LLM is a local stub server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding

from app import app, get_index
from data import parse
from evaluate import metrics
from evaluate_generation import cited_numbers, contains_answer, score
from retrieval import Index, rrf

SQUAD = {
    "data": [
        {
            "title": "Test_Article",
            "paragraphs": [
                {"context": "Paris is the capital of France.", "qas": [{"question": "Capital of France?"}]},
                {"context": "Water boils at 100 degrees Celsius.", "qas": [{"question": "When does water boil?"}]},
                {"context": "The Nile flows through Egypt.", "qas": []},
            ],
        }
    ]
}


@pytest.fixture
def client(monkeypatch):
    for name in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    index = Index(parse(SQUAD)[0], DeterministicFakeEmbedding(size=8))
    app.dependency_overrides[get_index] = lambda: index
    yield TestClient(app)  # not used as a context manager, so the real index is never built
    app.dependency_overrides.clear()


def test_parse_links_questions_to_paragraphs():
    docs, questions = parse(SQUAD)
    assert [d.metadata for d in docs][0] == {"id": "p0", "title": "Test Article"}
    assert questions == [("Capital of France?", "p0"), ("When does water boil?", "p1")]


def test_rrf_prefers_documents_ranked_well_by_both():
    assert rrf([[1, 2, 3], [2, 3, 1]])[0] == 2


def test_metrics():
    result = metrics([1, 2, 20])
    assert result["recall@1"] == pytest.approx(1 / 3)
    assert result["recall@3"] == pytest.approx(2 / 3)
    assert result["MRR@10"] == pytest.approx((1 + 0.5) / 3)


def test_generation_off_returns_cited_passages(client):
    body = client.post("/ask", json={"question": "capital of France", "method": "bm25", "k": 1}).json()
    assert body["generation"] == "off" and body["answer"] is None
    assert body["sources"] == [
        {"n": 1, "id": "p0", "title": "Test Article", "text": "Paris is the capital of France."}
    ]


@pytest.mark.parametrize("bad", [{"question": ""}, {"question": "x", "k": 0}, {"question": "x", "method": "magic"}])
def test_invalid_requests_are_rejected(client, bad):
    assert client.post("/ask", json=bad).status_code == 422


class StubLLM(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible /chat/completions that records what it was sent."""

    received: dict = {}

    def do_POST(self):
        StubLLM.auth = self.headers.get("Authorization")
        StubLLM.received = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        reply = json.dumps(
            {
                "id": "1",
                "object": "chat.completion",
                "created": 0,
                "model": "stub",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Paris [1]"}}
                ],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


def set_llm(monkeypatch, url, key="not-a-real-key"):
    monkeypatch.setenv("LLM_BASE_URL", url)
    monkeypatch.setenv("LLM_MODEL", "stub")
    if key:
        monkeypatch.setenv("LLM_API_KEY", key)


@pytest.mark.parametrize("key, header", [("not-a-real-key", "Bearer not-a-real-key"), (None, None)])
def test_generation_sends_passages_to_openai_compatible_server(client, monkeypatch, key, header):
    server = HTTPServer(("127.0.0.1", 0), StubLLM)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    set_llm(monkeypatch, f"http://127.0.0.1:{server.server_port}/v1", key)
    try:
        body = client.post("/ask", json={"question": "capital of France", "method": "bm25", "k": 1}).json()
    finally:
        server.shutdown()
        server.server_close()
    assert body["generation"] == "on" and body["answer"] == "Paris [1]"
    assert StubLLM.auth == header
    assert "[1] (Test Article) Paris is the capital of France." in StubLLM.received["messages"][1]["content"]


def test_llm_failure_still_returns_passages(client, monkeypatch):
    set_llm(monkeypatch, "http://127.0.0.1:1/v1")  # nothing listens on port 1
    body = client.post("/ask", json={"question": "capital of France"}).json()
    assert body["generation"] == "error" and body["sources"]


def test_generation_scoring():
    assert cited_numbers("a [1] b [2, 3] c 【4†L1-L2】 d [9]", k=4) == [1, 2, 3, 4]
    assert contains_answer("It is The Eiffel Tower.", ["Eiffel Tower"])
    assert not contains_answer("in 1945", ["4"])
    sources = [{"id": "p0"}, {"id": "p1"}]
    result = score("Paris [1]", sources, "p1", ["1"])
    assert not result["correct"] and not result["cites_gold"] and result["gold_retrieved"]
