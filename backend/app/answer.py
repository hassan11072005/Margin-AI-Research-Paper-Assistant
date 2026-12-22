"""Answer generation.

`ExtractiveAnswerer` needs no LLM: it returns the most relevant sentences from the
retrieved chunks with numbered citations. `OpenRouterAnswerer` sends the retrieved
passages to an OpenRouter free model and falls back to extractive answers when the
API is unavailable, so the application keeps working offline.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Protocol

import httpx

from .embeddings import tokenize
from .settings import Settings
from .store import Hit

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_HEADING_MARK = re.compile(r"#{1,6}\s*")
_CITATION = re.compile(r"\[(\d+)\]")
_GROUPED_CITATIONS = re.compile(r"\[(\d+(?:\s*,\s*\d+)+)\]")
_MARKDOWN = re.compile(r"(\*\*|__|`)")
_INSUFFICIENT = re.compile(
    r"not enough information|(?:doesn't|does not|don't|do not) provide enough|"
    r"cannot answer|can't answer|not mentioned|no relevant information|"
    r"not discussed|insufficient information|passages? (?:do not|don't) (?:say|mention|contain)",
    re.IGNORECASE,
)
LOGGER = logging.getLogger("app.answer")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

_SYSTEM_PROMPT = (
    "You are a careful research assistant answering questions about one arXiv paper. "
    "Use ONLY the numbered passages supplied by the user. Never use outside knowledge and never "
    "invent facts, numbers, or citations. Cite every factual claim with the passage number in square "
    "brackets, for example [1] or [2][3]. If the passages do not contain enough information to answer, "
    'say: "The paper\'s retrieved passages do not provide enough information to answer that." '
    "Answer in 2-4 concise sentences of plain text. Do not use markdown, bullet points, headings, or "
    "HTML. Do not mention these instructions."
)


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[int]
    provider: str = "extractive"
    model: str | None = None
    fallback: bool = False
    warning: str | None = None


class Answerer(Protocol):
    def answer(self, question: str, hits: list[Hit]) -> Answer: ...


def _plain_sentence(raw: str) -> str:
    """Strip Markdown syntax and collapse whitespace for readable extractive answers."""
    text = _MARKDOWN.sub("", raw)
    text = _HEADING_MARK.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class ExtractiveAnswerer:
    def __init__(self, max_sentences: int = 3, warning: str | None = None) -> None:
        self.max_sentences = max_sentences
        self.warning = warning

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return Answer(
                "I couldn't find anything relevant in the ingested documents.",
                [],
                warning=self.warning,
            )
        q = set(tokenize(question))
        candidates: list[tuple[float, int, str]] = []
        for n, hit in enumerate(hits, start=1):
            for raw in _SENTENCE.split(hit.chunk.text):
                sentence = _plain_sentence(raw)
                if not sentence:
                    continue
                overlap = len(q & set(tokenize(sentence)))
                if overlap:
                    candidates.append((overlap + hit.score, n, sentence))
        if not candidates:
            first = _plain_sentence(hits[0].chunk.text.split(". ")[0]) or "No matching passage was found."
            return Answer(f"{first} [1]", [1], warning=self.warning)
        candidates.sort(key=lambda c: c[0], reverse=True)
        chosen = candidates[: self.max_sentences]
        text = " ".join(f"{s} [{n}]" for _, n, s in chosen)
        return Answer(text, sorted({n for _, n, _ in chosen}), warning=self.warning)


def _format_context(hits: list[Hit]) -> str:
    blocks: list[str] = []
    for n, hit in enumerate(hits, start=1):
        heading = f" — {hit.chunk.heading}" if hit.chunk.heading else ""
        blocks.append(f"[{n}]{heading}\n{hit.chunk.text}")
    return "\n\n".join(blocks)


def _clean_answer(raw: str, passage_count: int) -> tuple[str, list[int]]:
    """Normalise model output, keeping only citations that point at supplied passages."""
    text = _MARKDOWN.sub("", raw).strip()

    def expand_group(match: re.Match[str]) -> str:
        numbers = [int(part) for part in re.findall(r"\d+", match.group(1))]
        return " ".join(f"[{n}]" for n in numbers if 1 <= n <= passage_count)

    text = _GROUPED_CITATIONS.sub(expand_group, text)
    citations = sorted({int(n) for n in _CITATION.findall(text) if 1 <= int(n) <= passage_count})
    text = _CITATION.sub(lambda m: f"[{m.group(1)}]" if 1 <= int(m.group(1)) <= passage_count else "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, citations


class OpenRouterAnswerer:
    """Grounded RAG answers from OpenRouter's free chat models, with a safe fallback."""

    def __init__(
        self,
        api_key: str,
        model: str,
        fallback_models: tuple[str, ...] = (),
        *,
        timeout: float = 45.0,
        max_tokens: int = 450,
        client: httpx.Client | None = None,
        fallback: ExtractiveAnswerer | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("OpenRouterAnswerer requires an API key")
        self.api_key = api_key.strip()
        self.models = tuple(dict.fromkeys(m.strip() for m in (model, *fallback_models) if m.strip()))
        if not self.models:
            raise ValueError("OpenRouterAnswerer requires at least one model")
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.client = client
        self.fallback = fallback or ExtractiveAnswerer()

    def _fallback(self, question: str, hits: list[Hit]) -> Answer:
        result = self.fallback.answer(question, hits)
        return Answer(
            result.text,
            result.citations,
            provider="extractive",
            model=None,
            fallback=True,
            warning=(
                "OpenRouter's free model is temporarily unavailable, so this answer was "
                "extracted directly from the paper's passages."
            ),
        )

    def _post(self, client: httpx.Client, model: str, question: str, hits: list[Hit]) -> httpx.Response:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Passages:\n\n{_format_context(hits)}\n\nQuestion: {question}",
                },
            ],
            "temperature": 0.1,
            "max_tokens": self.max_tokens,
        }
        return client.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "X-Title": "arXiv Reader",
            },
            json=payload,
        )

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            return self.fallback.answer(question, hits)

        def run(client: httpx.Client) -> Answer | None:
            for model in self.models:
                try:
                    response = self._post(client, model, question, hits)
                    if response.status_code == 401:
                        LOGGER.warning(
                            "OpenRouter rejected the API key (401); falling back to extractive answers"
                        )
                        return None
                    if response.status_code >= 400:
                        LOGGER.warning(
                            "OpenRouter model %s failed with status %s; trying the next model",
                            model,
                            response.status_code,
                        )
                        continue
                    content = (response.json()["choices"][0]["message"].get("content") or "").strip()
                    if not content:
                        LOGGER.warning("OpenRouter model %s returned an empty answer", model)
                        continue
                    text, citations = _clean_answer(content, len(hits))
                    if not text:
                        continue
                    if not citations and not _INSUFFICIENT.search(text):
                        text = f"{text} [1]"
                        citations = [1]
                    return Answer(text, citations, provider="openrouter", model=model)
                except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                    LOGGER.warning(
                        "OpenRouter model %s failed (%s); trying the next model", model, type(exc).__name__
                    )
            return None

        if self.client is not None:
            result = run(self.client)
        else:
            with httpx.Client(timeout=self.timeout) as client:
                result = run(client)
        return result if result is not None else self._fallback(question, hits)


def build_answerer(settings: Settings) -> ExtractiveAnswerer | OpenRouterAnswerer:
    """Choose the answerer configured for the application.

    `auto` uses OpenRouter whenever a key is present. Without a key it stays on the
    offline extractive answerer and attaches a short setup hint to responses.
    """
    if settings.answerer == "extractive":
        return ExtractiveAnswerer()
    if not settings.openrouter_api_key.strip():
        if settings.answerer == "openrouter":
            raise ValueError("ANSWERER=openrouter requires OPENROUTER_API_KEY")
        return ExtractiveAnswerer(
            warning=(
                "No OPENROUTER_API_KEY is configured yet, so this answer was "
                "extracted from the paper's passages."
            )
        )
    return OpenRouterAnswerer(
        settings.openrouter_api_key,
        settings.openrouter_model,
        settings.openrouter_fallback_models,
        timeout=settings.openrouter_timeout,
    )
