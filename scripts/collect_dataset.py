"""Collect a balanced arXiv metadata subset using the public arXiv Atom API.

The script samples primary-category papers for five computer-science categories
across several calendar years.  arXiv's API allows one request every three
seconds, so every request is followed by a polite delay.  The result is a
reproducible CSV under ``dataset/arxiv_metadata_subset.csv``.

Usage:
    python scripts/collect_dataset.py                 # 5 categories x 4 years x 30
    python scripts/collect_dataset.py --per-cell 25 --years 2019,2021,2023,2025
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
API_URL = "https://export.arxiv.org/api/query"
DEFAULT_CATEGORIES = ("cs.AI", "cs.CL", "cs.CV", "cs.IR", "cs.LG")
DEFAULT_YEARS = (2019, 2021, 2023, 2025)
ATOM = "http://www.w3.org/2005/Atom"
ARXIV = "http://arxiv.org/schemas/atom"
NS = {"atom": ATOM, "arxiv": ARXIV}


@dataclass(frozen=True)
class MetadataRecord:
    id: str
    title: str
    authors: list[str]
    primary_category: str
    categories: list[str]
    published: str
    updated: str
    year: int
    abstract: str
    comments: str
    journal_ref: str
    doi: str
    arxiv_url: str


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _base_id(raw_id: str) -> str:
    match = re.search(r"arxiv\.org/abs/(.+?)(?:v\d+)?$", raw_id.strip())
    ident = match.group(1) if match else raw_id.rsplit("/", 1)[-1]
    return re.sub(r"v\d+$", "", ident)


def parse_feed(xml_text: str) -> list[MetadataRecord]:
    """Parse one arXiv Atom feed page into metadata records."""
    root = ET.fromstring(xml_text)
    records: list[MetadataRecord] = []
    for entry in root.findall("atom:entry", NS):
        raw_id = entry.findtext("atom:id", default="", namespaces=NS)
        if "arxiv.org/api/errors" in raw_id:
            raise RuntimeError(_clean(entry.findtext("atom:summary", default="", namespaces=NS)))
        title = _clean(entry.findtext("atom:title", default="", namespaces=NS))
        abstract = _clean(entry.findtext("atom:summary", default="", namespaces=NS))
        published = _clean(entry.findtext("atom:published", default="", namespaces=NS))
        if not title or not abstract or not published:
            continue
        authors = [
            _clean(a.findtext("atom:name", default="", namespaces=NS))
            for a in entry.findall("atom:author", NS)
        ]
        categories = [c.attrib.get("term", "") for c in entry.findall("atom:category", NS)]
        primary_el = entry.find("arxiv:primary_category", NS)
        primary = (
            primary_el.attrib.get("term", "")
            if primary_el is not None
            else (categories[0] if categories else "")
        )
        ident = _base_id(raw_id)
        records.append(
            MetadataRecord(
                id=ident,
                title=title,
                authors=[a for a in authors if a],
                primary_category=primary,
                categories=[c for c in categories if c],
                published=published,
                updated=_clean(entry.findtext("atom:updated", default="", namespaces=NS)),
                year=int(published[:4]),
                abstract=abstract,
                comments=_clean(entry.findtext("arxiv:comment", default="", namespaces=NS)),
                journal_ref=_clean(entry.findtext("arxiv:journal_ref", default="", namespaces=NS)),
                doi=_clean(entry.findtext("arxiv:doi", default="", namespaces=NS)),
                arxiv_url=f"https://arxiv.org/abs/{ident}",
            )
        )
    return records


def fetch_window(
    client: httpx.Client,
    category: str,
    year: int,
    wanted: int,
    *,
    page_size: int = 150,
    max_pages: int = 8,
    pause: float = 3.2,
) -> list[MetadataRecord]:
    """Fetch the most recent primary-category papers submitted in `year`.

    A listing query such as ``cat:cs.AI`` also returns papers whose *primary*
    category is another field (cs.LG, cs.CV, ...), so pages are read until
    `wanted` records whose primary category matches `category` are collected.
    """
    query = f"cat:{category} AND submittedDate:[{year}01010000 TO {year}12312359]"
    selected: list[MetadataRecord] = []
    seen: set[str] = set()
    for page in range(max_pages):
        params = {
            "search_query": query,
            "start": page * page_size,
            "max_results": page_size,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        for attempt in range(4):
            try:
                response = client.get(API_URL, params=params)
                if response.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"arXiv returned {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == 3:
                    raise
                time.sleep(8 * (attempt + 1))
        records = parse_feed(response.text)
        time.sleep(pause)
        for record in records:
            if record.primary_category != category or record.id in seen:
                continue
            seen.add(record.id)
            selected.append(record)
            if len(selected) == wanted:
                return selected
        if len(records) < page_size:
            return selected
    return selected


def collect(
    categories: tuple[str, ...],
    years: tuple[int, ...],
    per_cell: int,
    out_dir: Path,
) -> list[MetadataRecord]:
    collected_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    headers = {"User-Agent": "Margin-Research-Assistant/1.0 (student data-science project)"}
    rows: list[MetadataRecord] = []
    with httpx.Client(timeout=60.0, headers=headers, follow_redirects=True) as client:
        for category in categories:
            for year in years:
                got = fetch_window(client, category, year, per_cell)
                print(f"  {category} {year}: {len(got)} primary-category records")
                rows.extend(got)
    # De-duplicate across windows (rare cross-listing overlap) while preserving order.
    unique: list[MetadataRecord] = []
    seen: set[str] = set()
    for record in rows:
        if record.id in seen:
            continue
        seen.add(record.id)
        unique.append(record)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "arxiv_metadata_subset.csv"
    fieldnames = [
        "id",
        "title",
        "authors",
        "primary_category",
        "categories",
        "published",
        "updated",
        "year",
        "abstract",
        "abstract_words",
        "title_words",
        "comments",
        "journal_ref",
        "doi",
        "arxiv_url",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in unique:
            row = asdict(r)
            row["authors"] = "; ".join(r.authors)
            row["categories"] = " ".join(r.categories)
            row["abstract_words"] = len(r.abstract.split())
            row["title_words"] = len(r.title.split())
            writer.writerow({key: row[key] for key in fieldnames})

    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    counts: dict[str, int] = {}
    for r in unique:
        counts[r.primary_category] = counts.get(r.primary_category, 0) + 1
    meta = {
        "source": "arXiv public Atom API (https://export.arxiv.org/api/query)",
        "source_dataset": "Cornell University arXiv metadata (CC0), https://www.kaggle.com/datasets/Cornell-University/arxiv",
        "collected_at_utc": collected_at,
        "query_categories": list(categories),
        "query_years": list(years),
        "per_category_year_target": per_cell,
        "sampling": (
            "Most recent primary-category papers per category-year window, sorted by "
            "submittedDate descending, filtered to primary_category == queried category."
        ),
        "records": len(unique),
        "primary_category_counts": counts,
        "csv": csv_path.name,
        "sha256": digest,
    }
    (out_dir / "arxiv_metadata_subset.meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(unique)} records to {csv_path}")
    print(f"Category counts: {counts}")
    print(f"SHA-256: {digest}")
    return unique


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", default=",".join(DEFAULT_CATEGORIES))
    parser.add_argument("--years", default=",".join(str(y) for y in DEFAULT_YEARS))
    parser.add_argument("--per-cell", type=int, default=30)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dataset")
    args = parser.parse_args()
    collect(
        tuple(c.strip() for c in args.categories.split(",") if c.strip()),
        tuple(int(y) for y in args.years.split(",") if y.strip()),
        args.per_cell,
        args.out_dir,
    )


if __name__ == "__main__":
    main()
