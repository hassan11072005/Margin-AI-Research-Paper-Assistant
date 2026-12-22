import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.answer import ExtractiveAnswerer, OpenRouterAnswerer, build_answerer
from app.chunking import chunk_text
from app.main import create_app
from app.papers_data import SAMPLE_PAPERS
from app.settings import Settings
from app.store import Hit


def hits() -> list[Hit]:
    chunks = chunk_text(
        "p1", "# Method\n\nRAG combines DPR with BART. It uses a FAISS index.", size=6, overlap=0
    )
    return [Hit(chunk, 0.9) for chunk in chunks]


def mock_client(calls: list[httpx.Request], responses: list[httpx.Response]) -> httpx.Client:
    queue = iter(responses)

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        return next(queue)

    return httpx.Client(transport=httpx.MockTransport(handler))


def completion(text: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def test_extractive_answer_strips_markdown_headings():
    chunks = chunk_text("p1", "# Dataset\n\nEvaluated on WMT 2014 English-to-German.", size=20, overlap=0)
    result = ExtractiveAnswerer().answer("Which dataset was evaluated?", [Hit(chunks[0], 0.9)])
    assert "##" not in result.text and "# Dataset" not in result.text
    assert "Dataset Evaluated on WMT 2014" in result.text
    assert result.citations == [1]


def test_openrouter_request_uses_retrieved_passages_and_returns_meta():
    calls: list[httpx.Request] = []
    client = mock_client(calls, [completion("RAG combines DPR with BART [1].")])
    answerer = OpenRouterAnswerer(
        "secret", "google/gemma-4-31b-it:free", client=client, fallback=ExtractiveAnswerer()
    )
    result = answerer.answer("What does RAG combine?", hits())
    assert result.provider == "openrouter"
    assert result.model == "google/gemma-4-31b-it:free"
    assert result.citations == [1]
    assert result.warning is None
    req = calls[0]
    assert str(req.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer secret"
    body = json.loads(req.content)
    assert body["model"] == "google/gemma-4-31b-it:free"
    prompt = body["messages"][1]["content"]
    assert "RAG combines DPR" in prompt
    assert "FAISS index" in prompt
    assert "[1]" in prompt and "[2]" in prompt
    assert "What does RAG combine?" in prompt


def test_citations_are_normalised_and_out_of_range_removed():
    calls: list[httpx.Request] = []
    client = mock_client(calls, [completion("**First point** [1, 4]. Second point [9][2].")])
    result = OpenRouterAnswerer("k", "m:free", client=client).answer("q", hits())
    assert result.text == "First point [1]. Second point [2]."
    assert result.citations == [1, 2]


def test_answer_without_citation_gets_grounded_to_top_passage():
    calls: list[httpx.Request] = []
    client = mock_client(calls, [completion("RAG combines DPR with BART.")])
    result = OpenRouterAnswerer("k", "m:free", client=client).answer("q", hits())
    assert result.text.endswith("[1]")
    assert result.citations == [1]


def test_insufficient_evidence_answer_keeps_no_citation():
    calls: list[httpx.Request] = []
    client = mock_client(
        calls,
        [completion("The paper's retrieved passages do not provide enough information to answer that.")],
    )
    result = OpenRouterAnswerer("k", "m:free", client=client).answer("q", hits())
    assert result.citations == []
    assert "do not provide enough information" in result.text


def test_falls_back_to_next_free_model_on_rate_limit():
    calls: list[httpx.Request] = []
    client = mock_client(calls, [httpx.Response(429), completion("Second model answers [1].")])
    answerer = OpenRouterAnswerer("k", "first:free", ("second:free",), client=client)
    result = answerer.answer("q", hits())
    assert result.model == "second:free"
    assert result.provider == "openrouter"
    assert [json.loads(c.content)["model"] for c in calls] == ["first:free", "second:free"]


def test_all_models_failing_returns_extractive_fallback_with_warning():
    calls: list[httpx.Request] = []
    client = mock_client(calls, [httpx.Response(429), httpx.Response(503)])
    answerer = OpenRouterAnswerer(
        "k", "first:free", ("second:free",), client=client, fallback=ExtractiveAnswerer()
    )
    result = answerer.answer("What does RAG combine?", hits())
    assert result.provider == "extractive"
    assert result.model is None
    assert result.fallback is True
    assert result.warning and "OpenRouter" in result.warning
    assert result.citations == [1]


def test_invalid_key_is_not_retried():
    calls: list[httpx.Request] = []
    client = mock_client(calls, [httpx.Response(401), completion("should not be used [1]")])
    answerer = OpenRouterAnswerer("bad", "first:free", ("second:free",), client=client)
    result = answerer.answer("What does RAG combine?", hits())
    assert result.provider == "extractive"
    assert len(calls) == 1


def test_no_hits_skips_the_model():
    calls: list[httpx.Request] = []
    client = mock_client(calls, [completion("unused")])
    answerer = OpenRouterAnswerer("k", "m:free", client=client)
    result = answerer.answer("anything", [])
    assert result.citations == []
    assert calls == []


def test_settings_select_openrouter_only_when_key_exists():
    default = Settings.from_env({})
    assert default.answerer == "auto"
    assert isinstance(build_answerer(default), ExtractiveAnswerer)
    assert build_answerer(default).warning is not None

    offline = Settings.from_env({"ANSWERER": "extractive"})
    assert build_answerer(offline).warning is None

    live = Settings.from_env({"OPENROUTER_API_KEY": "k"})
    assert isinstance(build_answerer(live), OpenRouterAnswerer)
    assert build_answerer(live).models[0] == "google/gemma-4-31b-it:free"

    custom = Settings.from_env(
        {
            "OPENROUTER_API_KEY": "k",
            "OPENROUTER_MODEL": "x:free",
            "OPENROUTER_FALLBACK_MODELS": "y:free, z:free",
        }
    )
    assert build_answerer(custom).models == ("x:free", "y:free", "z:free")

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        Settings.from_env({"ANSWERER": "openrouter"})


def test_ask_endpoint_exposes_answer_meta(monkeypatch):
    fake = OpenRouterAnswerer(
        "k",
        "google/gemma-4-31b-it:free",
        client=mock_client([], [completion("DPR is paired with BART [1].")]),
    )
    monkeypatch.setattr("app.main.build_answerer", lambda _: fake)
    client = TestClient(create_app(seed_papers=True))
    paper = SAMPLE_PAPERS[2]
    r = client.post(f"/papers/{paper.id}/ask", json={"question": "What generator is used?"})
    assert r.status_code == 200
    data = r.json()
    assert data["meta"] == {
        "provider": "openrouter",
        "model": "google/gemma-4-31b-it:free",
        "fallback": False,
        "warning": None,
    }
    assert "[1]" in data["answer"]
