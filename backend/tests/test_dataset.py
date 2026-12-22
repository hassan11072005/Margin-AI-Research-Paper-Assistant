from collections import Counter

from fastapi.testclient import TestClient

from app.dataset import load_dataset_classifier, load_metadata_papers, resolve_dataset_path
from app.main import create_app
from app.papers_data import fetch_arxiv_paper, load_seed_papers
from app.settings import Settings


def test_metadata_subset_is_present_and_balanced():
    path = resolve_dataset_path()
    assert path is not None and path.name == "arxiv_metadata_subset.csv"
    papers = load_metadata_papers()
    assert len(papers) == 600
    counts = Counter(p.primary_category for p in papers)
    assert counts == {"cs.AI": 120, "cs.CL": 120, "cs.CV": 120, "cs.IR": 120, "cs.LG": 120}
    assert len({p.id for p in papers}) == 600
    assert all(p.title and p.abstract and p.year in {2019, 2021, 2023, 2025} for p in papers)


def test_dataset_classifier_cross_validation_metrics():
    result = load_dataset_classifier()
    assert result is not None
    _, metrics, count = result
    assert count == 600
    assert metrics["n_papers"] == 600 and metrics["n_splits"] == 5
    assert metrics["classes"] == ["cs.AI", "cs.CL", "cs.CV", "cs.IR", "cs.LG"]
    assert 0.6 <= float(metrics["accuracy"]) <= 0.95
    assert 0.6 <= float(metrics["macro_f1"]) <= 0.95
    assert "arXiv metadata subset" in str(metrics["source"])


def test_missing_dataset_falls_back_to_indexed_papers():
    settings = Settings.from_env({"CLASSIFIER_DATASET": "does/not/exist.csv"})
    client = TestClient(create_app(settings, seed_papers=True))
    data = client.get("/papers").json()
    assert data["classifier_source"] == "indexed library"
    assert data["classifier_metrics"]["n_papers"] == len(load_seed_papers())
    assert data["classifier_metrics"]["best_model"] in data["classifier_metrics"]["model_comparison"]
    assert (
        client.post("/predict-category", json={"title": "Graph networks", "abstract": "Graph"}).status_code
        == 200
    )


def test_blank_inputs_are_rejected_with_422():
    client = TestClient(create_app(seed_papers=True))
    assert client.post("/predict-category", json={"title": " ", "abstract": "x"}).status_code == 422
    assert client.post("/predict-category", json={"title": "x", "abstract": "\t\n"}).status_code == 422
    assert client.post("/papers/1706.03762/ask", json={"question": "   "}).status_code == 422
    assert client.post("/query", json={"question": "  "}).status_code == 422


def test_malformed_arxiv_id_is_rejected_before_network_call():
    client = TestClient(create_app(seed_papers=True))
    response = client.post("/papers/upload", data={"arxiv_id": "not-an-id"})
    assert response.status_code == 422
    assert "Invalid arXiv ID" in response.json()["error"]["message"]
    for bad in ("", "../../etc/passwd", "1234", "https://arxiv.org/abs/1706.03762"):
        try:
            fetch_arxiv_paper(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad!r}")


def test_predict_category_uses_metadata_classifier_without_library():
    client = TestClient(create_app())
    response = client.post(
        "/predict-category",
        json={
            "title": "Dense Passage Retrieval for Open-Domain Question Answering",
            "abstract": (
                "We train a dual-encoder retriever over Wikipedia passages and improve BM25 retrieval."
            ),
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["scores"]) == 5
    assert data["predicted_category"] in {"cs.AI", "cs.CL", "cs.CV", "cs.IR", "cs.LG"}
