"""FastAPI app: ingest documents, then ask questions answered from them with citations."""

from __future__ import annotations

import logging
from http import HTTPStatus
from pathlib import PurePath
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints
from starlette.exceptions import HTTPException as StarletteHTTPException

from .analytics import (
    compute_clusters,
    compute_eda,
    extract_structured_summary,
    find_related_papers,
)
from .answer import build_answerer
from .chunking import chunk_document
from .classifier import CategoryClassifier
from .dataset import load_dataset_classifier
from .embeddings import build_embedder
from .loaders import LOADERS, Loaded, PdfReadError, PdfUnavailableError, load_pdf
from .logging_setup import REQUEST_ID_HEADER, RequestIDMiddleware, configure_logging
from .papers_data import PaperRecord, fetch_arxiv_paper, load_seed_papers
from .settings import Settings
from .store import InMemoryVectorStore


class IngestRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)
    title: str | None = None


class IngestResponse(BaseModel):
    doc_id: str
    chunks: int


# Trim surrounding whitespace before length checks so blank questions / titles are rejected.
QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class QueryRequest(BaseModel):
    question: QuestionText
    k: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["vector", "keyword", "hybrid"] = "vector"
    doc_ids: list[str] | None = None
    title_contains: str | None = None


class Source(BaseModel):
    n: int
    doc_id: str
    title: str | None
    chunk: int
    score: float
    text: str
    start: int
    end: int
    heading: str | None


class AnswerMeta(BaseModel):
    provider: Literal["openrouter", "extractive"] = "extractive"
    model: str | None = None
    fallback: bool = False
    warning: str | None = None


class QueryResponse(BaseModel):
    answer: str
    citations: list[int]
    sources: list[Source]
    meta: AnswerMeta = AnswerMeta()


class PredictCategoryRequest(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    abstract: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10000)]


class PaperAskRequest(BaseModel):
    question: QuestionText
    k: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid"


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


_ERRORS: dict[int | str, dict[str, object]] = {
    status: {"model": ErrorResponse, "description": desc}
    for status, desc in ((404, "Not found"), (422, "Validation error"), (500, "Unexpected error"))
}


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def _code_for(status: int) -> str:
    if status == 422:
        return "unprocessable_entity"
    try:
        return HTTPStatus(status).name.lower()
    except ValueError:
        return "error"


def _install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(StarletteHTTPException)
    async def on_http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, _code_for(exc.status_code), str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def on_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        parts = [
            f"{'.'.join(str(p) for p in e['loc'] if p != 'body')}: {e['msg']}".lstrip(": ")
            for e in exc.errors()
        ]
        return _error(422, "validation_error", "; ".join(parts) or "Invalid request")

    @app.exception_handler(Exception)
    async def on_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logging.getLogger("app.error").error("unhandled exception", exc_info=exc)
        return _error(500, "internal_error", "Internal server error")


async def _load_pdf_upload(file: UploadFile) -> Loaded:
    try:
        return load_pdf(await file.read())
    except PdfUnavailableError as e:
        raise HTTPException(status_code=415, detail=str(e)) from None
    except PdfReadError as e:
        raise HTTPException(status_code=422, detail=str(e)) from None


def create_app(settings: Settings | None = None, seed_papers: bool = False) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging()
    app = FastAPI(title="AI Research Paper Assistant", version="0.2.0", responses=_ERRORS)
    _install_error_handlers(app)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[REQUEST_ID_HEADER],
    )
    app.add_middleware(RequestIDMiddleware)

    embedder = build_embedder(settings.embedder)
    store = InMemoryVectorStore()
    answerer = build_answerer(settings)
    titles: dict[str, str | None] = {}
    papers: dict[str, PaperRecord] = {}
    dataset_classifier = load_dataset_classifier(settings.classifier_dataset)
    if dataset_classifier is not None:
        classifier, dataset_metrics, dataset_size = dataset_classifier
        classifier_source: str | None = str(dataset_metrics["source"])
        logging.getLogger("app.dataset").info(
            "category classifier trained on %d metadata records (accuracy %.3f, macro-F1 %.3f)",
            dataset_size,
            dataset_metrics["accuracy"],
            dataset_metrics["macro_f1"],
        )
    else:
        classifier = CategoryClassifier()
        dataset_metrics = None
        classifier_source = None
    state: dict[str, object] = {
        "silhouette_score": None,
        "classifier_metrics": dataset_metrics,
        "classifier_source": classifier_source or "indexed library",
        "classifier_from_dataset": dataset_classifier is not None,
    }

    def _index_paper(record: PaperRecord) -> int:
        chunks = chunk_document(
            settings.chunker, record.id, record.full_text, settings.chunk_size, settings.chunk_overlap
        )
        if not chunks:
            raise HTTPException(status_code=422, detail="Paper has no extractable text")
        vectors = embedder.embed([c.text for c in chunks])
        store.replace_document(record.id, chunks, vectors)
        titles[record.id] = record.title
        papers[record.id] = record
        return len(chunks)

    def _refresh_models() -> None:
        paper_list = list(papers.values())
        state["silhouette_score"] = compute_clusters(paper_list)
        if state["classifier_from_dataset"]:
            # The category classifier is trained once on the fixed metadata subset.
            return
        classifier.fit(paper_list)
        state["classifier_metrics"] = None
        if len(paper_list) >= 10:
            try:
                state["classifier_metrics"] = classifier.evaluate_cv(paper_list)
            except ValueError:
                state["classifier_metrics"] = None

    if seed_papers:
        for sample in load_seed_papers():
            _index_paper(sample)
        _refresh_models()

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "chunks": len(store), "documents": len(titles)}

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(req: IngestRequest) -> IngestResponse:
        chunks = chunk_document(
            settings.chunker, req.doc_id, req.text, settings.chunk_size, settings.chunk_overlap
        )
        if not chunks:
            raise HTTPException(status_code=422, detail="Document has no text")
        vectors = embedder.embed([c.text for c in chunks])
        store.replace_document(req.doc_id, chunks, vectors)
        titles[req.doc_id] = req.title
        return IngestResponse(doc_id=req.doc_id, chunks=len(chunks))

    @app.post("/ingest/file", response_model=IngestResponse)
    async def ingest_file(
        file: Annotated[UploadFile, File()],
        doc_id: Annotated[str | None, Form(max_length=200)] = None,
        title: Annotated[str | None, Form()] = None,
    ) -> IngestResponse:
        name = PurePath(file.filename or "").name
        suffix = PurePath(name).suffix.lower()
        if suffix == ".pdf":
            loaded = await _load_pdf_upload(file)
        else:
            loader = LOADERS.get(suffix)
            if loader is None:
                raise HTTPException(status_code=415, detail="Supported files: .md, .html, .txt, .pdf")
            try:
                content = (await file.read()).decode("utf-8-sig")
            except UnicodeDecodeError:
                raise HTTPException(status_code=422, detail="File must be UTF-8 text") from None
            loaded = loader(content)
        return ingest(
            IngestRequest(
                doc_id=doc_id or name or "upload",
                text=loaded.text or " ",
                title=title or loaded.title or name or None,
            )
        )

    @app.delete("/documents/{doc_id:path}")
    def delete(doc_id: str) -> dict[str, int]:
        removed = store.delete_document(doc_id)
        if not removed:
            raise HTTPException(status_code=404, detail="Unknown document")
        titles.pop(doc_id, None)
        if papers.pop(doc_id, None) is not None:
            _refresh_models()
        return {"removed_chunks": removed}

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        allowed: set[str] | None = None
        if req.doc_ids is not None:
            allowed = set(req.doc_ids)
        if req.title_contains:
            needle = req.title_contains.lower()
            matching = {d for d, t in titles.items() if t and needle in t.lower()}
            allowed = matching if allowed is None else allowed & matching
        k = req.k or settings.top_k
        if req.mode == "keyword":
            hits = store.keyword_search(req.question, k=k, doc_ids=allowed)
        elif req.mode == "hybrid":
            hits = store.hybrid_search(req.question, embedder.embed([req.question])[0], k=k, doc_ids=allowed)
        else:
            hits = store.search(embedder.embed([req.question])[0], k=k, doc_ids=allowed)
        result = answerer.answer(req.question, hits)
        sources = [
            Source(
                n=i,
                doc_id=h.chunk.doc_id,
                title=titles.get(h.chunk.doc_id),
                chunk=h.chunk.index,
                score=round(h.score, 4),
                text=h.chunk.text,
                start=h.chunk.start,
                end=h.chunk.end,
                heading=h.chunk.heading,
            )
            for i, h in enumerate(hits, start=1)
        ]
        return QueryResponse(
            answer=result.text,
            citations=result.citations,
            sources=sources,
            meta=AnswerMeta(
                provider="openrouter" if result.provider == "openrouter" else "extractive",
                model=result.model,
                fallback=result.fallback,
                warning=result.warning,
            ),
        )

    @app.get("/papers")
    def list_papers(
        category: str | None = None,
        year: int | None = None,
        q: str | None = None,
    ) -> dict[str, object]:
        all_papers = list(papers.values())
        filtered = all_papers
        if category:
            filtered = [p for p in filtered if p.primary_category == category or category in p.categories]
        if year is not None:
            filtered = [p for p in filtered if p.year == year]
        if q:
            needle = q.strip().lower()
            filtered = [
                p
                for p in filtered
                if needle in p.title.lower()
                or needle in p.abstract.lower()
                or any(needle in a.lower() for a in p.authors)
            ]
        return {
            "papers": [
                {
                    "id": p.id,
                    "title": p.title,
                    "authors": p.authors,
                    "categories": p.categories,
                    "primary_category": p.primary_category,
                    "year": p.year,
                    "abstract": p.abstract,
                    "arxiv_url": p.arxiv_url,
                    "cluster_id": p.cluster_id,
                    "x": p.x,
                    "y": p.y,
                }
                for p in filtered
            ],
            "eda": compute_eda(all_papers),
            "silhouette_score": state["silhouette_score"],
            "classifier_metrics": state["classifier_metrics"],
            "classifier_source": state["classifier_source"],
        }

    @app.post("/papers/upload")
    async def upload_paper(
        file: Annotated[UploadFile | None, File()] = None,
        arxiv_id: Annotated[str | None, Form(max_length=64)] = None,
        title: Annotated[str | None, Form()] = None,
        primary_category: Annotated[str, Form()] = "cs.AI",
    ) -> dict[str, object]:
        if file is not None:
            name = PurePath(file.filename or "").name
            suffix = PurePath(name).suffix.lower()
            if suffix == ".pdf":
                loaded = await _load_pdf_upload(file)
            else:
                loader = LOADERS.get(suffix)
                if loader is None:
                    raise HTTPException(status_code=415, detail="Supported files: .md, .html, .txt, .pdf")
                try:
                    content = (await file.read()).decode("utf-8-sig")
                except UnicodeDecodeError:
                    raise HTTPException(status_code=422, detail="File must be UTF-8 text") from None
                loaded = loader(content)
            text = (loaded.text or "").strip()
            if not text:
                raise HTTPException(status_code=422, detail="Uploaded file has no extractable text")
            paper_id = PurePath(name).stem or "uploaded-paper"
            paper_title = title or loaded.title or name or paper_id
            abstract = " ".join(text.split()[:80])
            record = PaperRecord(
                id=paper_id,
                title=paper_title,
                authors=["Uploaded document"],
                categories=[primary_category],
                primary_category=primary_category,
                year=2026,
                abstract=abstract,
                full_text=text,
            )
            chunks_count = _index_paper(record)
            _refresh_models()
            return {"paper_id": record.id, "title": record.title, "chunks": chunks_count}

        if arxiv_id and arxiv_id.strip():
            try:
                record = fetch_arxiv_paper(arxiv_id)
            except ValueError as e:
                raise HTTPException(status_code=422, detail=str(e)) from None
            except Exception as e:
                raise HTTPException(status_code=502, detail=f"Failed to fetch arXiv paper: {e}") from None
            chunks_count = _index_paper(record)
            _refresh_models()
            return {"paper_id": record.id, "title": record.title, "chunks": chunks_count}

        raise HTTPException(status_code=422, detail="Provide either a file upload or an arxiv_id")

    @app.get("/papers/{paper_id:path}/summary")
    def get_paper_summary(paper_id: str) -> dict[str, str]:
        record = papers.get(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Unknown paper")
        return extract_structured_summary(record)

    @app.post("/papers/{paper_id:path}/ask", response_model=QueryResponse)
    def ask_paper(paper_id: str, req: PaperAskRequest) -> QueryResponse:
        if paper_id not in papers:
            raise HTTPException(status_code=404, detail="Unknown paper")
        response = query(
            QueryRequest(
                question=req.question,
                k=req.k,
                mode=req.mode,
                doc_ids=[paper_id],
            )
        )
        if response.sources:
            return response

        k = req.k or settings.top_k
        fallback_hits = store.get_document_chunks(paper_id, k=k)
        if not fallback_hits:
            return response
        result = answerer.answer(req.question, fallback_hits)
        sources = [
            Source(
                n=i,
                doc_id=h.chunk.doc_id,
                title=titles.get(h.chunk.doc_id),
                chunk=h.chunk.index,
                score=round(h.score, 4),
                text=h.chunk.text,
                start=h.chunk.start,
                end=h.chunk.end,
                heading=h.chunk.heading,
            )
            for i, h in enumerate(fallback_hits, start=1)
        ]
        return QueryResponse(
            answer=result.text,
            citations=result.citations,
            sources=sources,
            meta=AnswerMeta(
                provider="openrouter" if result.provider == "openrouter" else "extractive",
                model=result.model,
                fallback=result.fallback,
                warning=result.warning,
            ),
        )

    @app.post("/predict-category")
    def predict_category(req: PredictCategoryRequest) -> dict[str, object]:
        try:
            pred = classifier.predict(req.title, req.abstract)
        except RuntimeError:
            raise HTTPException(
                status_code=422,
                detail="No classifier is trained yet. Add papers or set CLASSIFIER_DATASET.",
            ) from None
        return {
            "predicted_category": pred.predicted_category,
            "confidence": pred.confidence,
            "scores": pred.scores,
        }

    @app.get("/papers/{paper_id:path}/related")
    def get_related_papers(paper_id: str, k: int = 4) -> dict[str, object]:
        if paper_id not in papers:
            raise HTTPException(status_code=404, detail="Unknown paper")
        return {
            "paper_id": paper_id,
            "related": find_related_papers(paper_id, list(papers.values()), top_k=max(1, min(k, 10))),
        }

    return app


app = create_app(seed_papers=True)
