"""Load the arXiv metadata subset that trains the category classifier.

The CSV is collected with ``scripts/collect_dataset.py`` and lives in the
repository-level ``dataset/`` folder.  At runtime the classifier is trained on
this balanced metadata subset (600 papers across five categories) instead of
only the small full-text library, which matches the methodology in the project
proposal.  If the file is missing, callers fall back to the indexed papers.
"""

from __future__ import annotations

import csv
import logging
from functools import lru_cache
from pathlib import Path

from .classifier import CategoryClassifier
from .papers_data import PaperRecord

LOGGER = logging.getLogger("app.dataset")
DATASET_FILENAME = "arxiv_metadata_subset.csv"
_REQUIRED = {"id", "title", "abstract", "primary_category", "year"}


def _candidate_paths() -> list[Path]:
    here = Path(__file__).resolve()
    backend_dir = here.parents[1]
    repo_root = here.parents[2]
    return [
        here.parent / "data" / DATASET_FILENAME,  # bundled in the Docker image (/app/data)
        repo_root / "dataset" / DATASET_FILENAME,  # normal checkout
        backend_dir / "data" / DATASET_FILENAME,  # optional backend-local copy
    ]


def resolve_dataset_path(configured: str = "") -> Path | None:
    """Return the configured or auto-detected dataset CSV, or None if absent."""
    if configured.strip():
        path = Path(configured.strip()).expanduser().resolve()
        return path if path.is_file() else None
    for candidate in _candidate_paths():
        if candidate.is_file():
            return candidate.resolve()
    return None


@lru_cache(maxsize=8)
def _load_cached(path_str: str) -> tuple[PaperRecord, ...]:
    papers: list[PaperRecord] = []
    seen: set[str] = set()
    with Path(path_str).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or not _REQUIRED.issubset(reader.fieldnames):
            LOGGER.warning("classifier dataset %s is missing required columns", path_str)
            return ()
        for row in reader:
            paper_id = (row.get("id") or "").strip()
            title = " ".join((row.get("title") or "").split())
            abstract = " ".join((row.get("abstract") or "").split())
            category = (row.get("primary_category") or "").strip()
            if not paper_id or not title or not abstract or not category or paper_id in seen:
                continue
            try:
                year = int((row.get("year") or "").strip())
            except ValueError:
                year = 0
            seen.add(paper_id)
            papers.append(
                PaperRecord(
                    id=paper_id,
                    title=title,
                    authors=[a.strip() for a in (row.get("authors") or "").split(";") if a.strip()],
                    categories=(row.get("categories") or category).split(),
                    primary_category=category,
                    year=year,
                    abstract=abstract,
                    full_text="",
                    arxiv_url=(row.get("arxiv_url") or "").strip(),
                )
            )
    return tuple(papers)


def load_metadata_papers(configured: str = "") -> tuple[PaperRecord, ...]:
    """Load and cache metadata records; returns an empty tuple when unavailable."""
    path = resolve_dataset_path(configured)
    if path is None:
        if configured.strip():
            LOGGER.warning("CLASSIFIER_DATASET=%s was not found; using indexed papers", configured)
        return ()
    try:
        return _load_cached(str(path))
    except OSError as exc:
        LOGGER.warning("could not read classifier dataset %s: %s", path, exc)
        return ()


@lru_cache(maxsize=4)
def _trained_cached(path_str: str) -> tuple[CategoryClassifier, dict[str, object], int]:
    papers = list(_load_cached(path_str))
    classifier = CategoryClassifier()
    metrics = classifier.evaluate_cv(papers)
    classifier.fit(papers, model_name=str(metrics.get("best_model") or "Logistic Regression"))
    return classifier, metrics, len(papers)


def load_dataset_classifier(
    configured: str = "",
) -> tuple[CategoryClassifier, dict[str, object], int] | None:
    """Fit (once per process) and return the metadata-trained classifier + CV metrics."""
    path = resolve_dataset_path(configured)
    if path is None:
        return None
    if len(_load_cached(str(path))) < 10:
        return None
    classifier, metrics, count = _trained_cached(str(path))
    metrics = {
        **metrics,
        "dataset": path.name,
        "source": f"the arXiv metadata subset ({count} papers, {len(metrics['classes'])} categories)",
    }
    return classifier, metrics, count
