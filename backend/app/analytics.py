"""EDA statistics, 2D embedding clustering, semantic similarity, and structured summarization."""

from __future__ import annotations

import re
from collections import Counter

from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

from .papers_data import PaperRecord

_SECTION_KEYS = ("problem", "method", "dataset", "results", "limitations")


def compute_eda(papers: list[PaperRecord]) -> dict[str, object]:
    """Compute exploratory data analysis summaries for the indexed paper collection."""
    if not papers:
        return {
            "total_papers": 0,
            "avg_abstract_words": 0.0,
            "category_counts": [],
            "year_counts": [],
            "top_keywords": [],
        }

    cat_counts = Counter(p.primary_category for p in papers)
    year_counts = Counter(p.year for p in papers)
    word_lengths = [len(p.abstract.split()) for p in papers]

    term_counts: Counter[str] = Counter()
    for p in papers:
        tokens = re.findall(r"[a-z]{3,}", f"{p.title} {p.abstract}".lower())
        term_counts.update(t for t in tokens if t not in ENGLISH_STOP_WORDS)

    return {
        "total_papers": len(papers),
        "avg_abstract_words": round(sum(word_lengths) / len(word_lengths), 1),
        "category_counts": [{"category": cat, "count": count} for cat, count in cat_counts.most_common()],
        "year_counts": [{"year": year, "count": count} for year, count in sorted(year_counts.items())],
        "top_keywords": [{"term": term, "count": count} for term, count in term_counts.most_common(12)],
    }


def compute_clusters(papers: list[PaperRecord], n_clusters: int = 5) -> float | None:
    """Compute 2D coordinates (TF-IDF + TruncatedSVD) and KMeans clusters on papers."""
    if len(papers) < 3:
        for i, p in enumerate(papers):
            p.x = float(i)
            p.y = 0.0
            p.cluster_id = 0
        return None

    texts = [f"{p.title}. {p.abstract}" for p in papers]
    vec = TfidfVectorizer(max_features=1000, stop_words="english")
    x = vec.fit_transform(texts)

    n_components = min(2, x.shape[0] - 1, x.shape[1])
    if n_components >= 2:
        coords = TruncatedSVD(n_components=2, random_state=42).fit_transform(x)
    else:
        coords = [[float(i), 0.0] for i in range(len(papers))]

    k = max(2, min(n_clusters, len(papers) - 1))
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(x)

    for p, (cx, cy), cid in zip(papers, coords, labels, strict=True):
        p.x = round(float(cx), 4)
        p.y = round(float(cy), 4)
        p.cluster_id = int(cid)

    if len(set(labels)) > 1 and len(papers) > len(set(labels)):
        return round(float(silhouette_score(x, labels)), 4)
    return None


def find_related_papers(paper_id: str, papers: list[PaperRecord], top_k: int = 4) -> list[dict[str, object]]:
    """Return top-k semantically similar papers using TF-IDF cosine similarity."""
    idx_map = {p.id: i for i, p in enumerate(papers)}
    if paper_id not in idx_map or len(papers) < 2:
        return []

    texts = [f"{p.title}. {p.abstract}" for p in papers]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2000, stop_words="english")
    matrix = vec.fit_transform(texts)
    target_idx = idx_map[paper_id]
    sims = cosine_similarity(matrix[target_idx : target_idx + 1], matrix)[0]

    ranked = sorted(
        ((i, float(score)) for i, score in enumerate(sims) if i != target_idx),
        key=lambda pair: pair[1],
        reverse=True,
    )[:top_k]

    return [
        {
            "id": papers[i].id,
            "title": papers[i].title,
            "primary_category": papers[i].primary_category,
            "year": papers[i].year,
            "score": round(score, 4),
        }
        for i, score in ranked
    ]


def extract_structured_summary(paper: PaperRecord) -> dict[str, str]:
    """Extract a 5-part structured summary (problem, method, dataset, results, limitations)."""
    sections: dict[str, str] = {}
    current_key: str | None = None
    buffer: list[str] = []

    for raw_line in paper.full_text.splitlines():
        line = raw_line.strip()
        heading_match = re.match(r"^#{1,3}\s+(.+)$", line)
        if heading_match:
            if current_key and buffer:
                sections[current_key] = " ".join(buffer).strip()
            heading = heading_match.group(1).strip().lower()
            current_key = heading if heading in _SECTION_KEYS else None
            buffer = []
        elif current_key and line:
            buffer.append(line)

    if current_key and buffer:
        sections[current_key] = " ".join(buffer).strip()

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", paper.abstract.strip()) if s.strip()]
    fallback_problem = sentences[0] if sentences else paper.title
    fallback_method = sentences[1] if len(sentences) > 1 else paper.abstract
    fallback_results = sentences[2] if len(sentences) > 2 else "See full paper text for experimental results."

    return {
        "paper_id": paper.id,
        "title": paper.title,
        "problem": sections.get("problem", fallback_problem),
        "method": sections.get("method", fallback_method),
        "dataset": sections.get("dataset", "Not explicitly separated in abstract; inspect uploaded text."),
        "results": sections.get("results", fallback_results),
        "limitations": sections.get(
            "limitations", "Not explicitly stated in abstract; verify in the source paper."
        ),
    }
