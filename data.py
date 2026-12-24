"""SQuAD v1.1 dev set (CC BY-SA 4.0): paragraphs are the corpus, questions are the retrieval test."""

import hashlib
import json
import urllib.request
from pathlib import Path

from langchain_core.documents import Document

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
SHA256 = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
PATH = Path(__file__).parent / "data" / "squad-dev-v1.1.json"


def download() -> Path:
    """Fetch the file once; refuse content that differs from the version the results were measured on."""
    if not PATH.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != SHA256:
            raise RuntimeError(f"checksum mismatch for {URL}")
        PATH.parent.mkdir(exist_ok=True)
        PATH.write_bytes(raw)
    return PATH


def parse(squad: dict) -> tuple[list[Document], list[tuple[str, str]]]:
    """Return (paragraph documents, [(question, id of the paragraph that answers it)])."""
    docs, questions, ids = [], [], {}
    for article in squad["data"]:
        title = article["title"].replace("_", " ")
        for paragraph in article["paragraphs"]:
            text = paragraph["context"]
            if text not in ids:  # a repeated paragraph must not become two competing documents
                ids[text] = f"p{len(ids)}"
                docs.append(Document(page_content=text, metadata={"id": ids[text], "title": title}))
            questions += [(qa["question"], ids[text]) for qa in paragraph["qas"]]
    return docs, questions


def load() -> tuple[list[Document], list[tuple[str, str]]]:
    return parse(json.loads(download().read_text(encoding="utf-8")))
