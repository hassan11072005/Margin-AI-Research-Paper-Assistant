from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.embeddings import build_embedder
from app.main import create_app
from app.papers_data import SAMPLE_PAPERS, load_seed_papers, parse_arxiv_atom


def test_empty_replacement_preserves_existing_document():
    client = TestClient(create_app())
    client.post("/ingest", json={"doc_id": "notes", "text": "Original research findings."})
    response = client.post("/ingest", json={"doc_id": "notes", "text": "   "})
    assert response.status_code == 422
    assert client.get("/health").json()["chunks"] == 1
    result = client.post("/query", json={"question": "research", "mode": "keyword"}).json()
    assert result["sources"][0]["text"] == "Original research findings."


@pytest.mark.parametrize("paper_upload", [False, True])
def test_embedding_failure_preserves_existing_content(monkeypatch, paper_upload):
    embedder = build_embedder("hashing")
    monkeypatch.setattr("app.main.build_embedder", lambda _: embedder)
    client = TestClient(create_app(), raise_server_exceptions=False)

    def upload(text):
        if paper_upload:
            return client.post("/papers/upload", files={"file": ("notes.txt", text, "text/plain")})
        return client.post("/ingest", json={"doc_id": "notes", "text": text})

    assert upload("Original research findings.").status_code == 200

    def fail(_):
        raise RuntimeError("Embedding service unavailable")

    monkeypatch.setattr(embedder, "embed", fail)
    assert upload("Replacement research findings.").status_code == 500
    result = client.post("/query", json={"question": "research", "mode": "keyword"}).json()
    assert result["sources"][0]["text"] == "Original research findings."


def test_delete_paper_updates_library_and_reader():
    client = TestClient(create_app(seed_papers=True))
    expected_after_delete = len(load_seed_papers()) - 1
    assert client.delete("/documents/1706.03762").status_code == 200
    library = client.get("/papers").json()
    assert library["eda"]["total_papers"] == expected_after_delete
    assert all(paper["id"] != "1706.03762" for paper in library["papers"])
    assert client.get("/papers/1706.03762/summary").status_code == 404
    assert client.post("/papers/1706.03762/ask", json={"question": "method?"}).status_code == 404


def test_legacy_arxiv_id_can_be_read_and_queried(monkeypatch):
    record = replace(SAMPLE_PAPERS[0], id="cs/9901001")
    monkeypatch.setattr("app.main.fetch_arxiv_paper", lambda _: record)
    client = TestClient(create_app())
    assert client.post("/papers/upload", data={"arxiv_id": record.id}).status_code == 200
    assert client.get("/papers/cs%2F9901001/summary").status_code == 200
    assert client.get("/papers/cs%2F9901001/related").status_code == 200
    assert client.post("/papers/cs%2F9901001/ask", json={"question": "attention"}).status_code == 200


def test_arxiv_error_entry_is_not_imported_as_a_paper():
    error_feed = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
        <id>http://arxiv.org/api/errors</id><title>Error</title>
        <summary>incorrect id format</summary></entry></feed>"""
    with pytest.raises(ValueError, match="arXiv"):
        parse_arxiv_atom(error_feed, "invalid")
