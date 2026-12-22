from fastapi.testclient import TestClient

from app.main import create_app
from app.papers_data import parse_arxiv_atom


def seeded_client() -> TestClient:
    return TestClient(create_app(seed_papers=True))


def test_list_papers_and_eda():
    c = seeded_client()
    r = c.get("/papers")
    assert r.status_code == 200
    data = r.json()
    assert len(data["papers"]) >= 15
    assert data["eda"]["total_papers"] >= 15
    assert len(data["eda"]["category_counts"]) >= 4
    assert data["silhouette_score"] is not None
    assert data["classifier_metrics"]["macro_f1"] > 0.0

    filtered = c.get("/papers", params={"category": "cs.CV"})
    assert filtered.status_code == 200
    assert all(
        p["primary_category"] == "cs.CV" or "cs.CV" in p["categories"] for p in filtered.json()["papers"]
    )


def test_paper_summary_and_ask():
    c = seeded_client()
    summary = c.get("/papers/2005.11401/summary")
    assert summary.status_code == 200
    body = summary.json()
    assert body["paper_id"] == "2005.11401"
    for field in ("problem", "method", "dataset", "results", "limitations"):
        assert field in body and len(body[field]) > 10

    ask = c.post(
        "/papers/2005.11401/ask",
        json={"question": "What retriever does RAG combine with BART?", "k": 3},
    )
    assert ask.status_code == 200
    ans = ask.json()
    assert len(ans["sources"]) >= 1
    assert all(s["doc_id"] == "2005.11401" for s in ans["sources"])


def test_predict_category():
    c = seeded_client()
    r = c.post(
        "/predict-category",
        json={
            "title": "Vision Transformers for Object Detection",
            "abstract": "We train convolutional and image patch transformer encoders on ImageNet and COCO.",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["predicted_category"] == "cs.CV"
    assert 0.0 < data["confidence"] <= 1.0
    assert len(data["scores"]) >= 4


def test_related_papers():
    c = seeded_client()
    r = c.get("/papers/2005.11401/related", params={"k": 3})
    assert r.status_code == 200
    related = r.json()["related"]
    assert len(related) == 3
    assert all(item["id"] != "2005.11401" for item in related)


def test_upload_text_paper():
    c = seeded_client()
    r = c.post(
        "/papers/upload",
        files={
            "file": (
                "my_paper.txt",
                b"# Graph Neural Networks\n\nWe study message passing for molecular property prediction.",
                "text/plain",
            )
        },
        data={"title": "Graph Neural Networks Study", "primary_category": "cs.LG"},
    )
    assert r.status_code == 200
    assert r.json()["paper_id"] == "my_paper"
    assert c.get("/papers/my_paper/summary").status_code == 200


def test_parse_arxiv_atom():
    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <title>Test Paper Title</title>
        <summary>First sentence. Second sentence.</summary>
        <published>2024-03-15T00:00:00Z</published>
        <author><name>Jane Doe</name></author>
        <arxiv:primary_category term="cs.CL"/>
        <category term="cs.CL"/>
      </entry>
    </feed>"""
    record = parse_arxiv_atom(sample_xml, "2403.00001")
    assert record.id == "2403.00001"
    assert record.title == "Test Paper Title"
    assert record.primary_category == "cs.CL"
    assert record.year == 2024
    assert record.authors == ["Jane Doe"]
