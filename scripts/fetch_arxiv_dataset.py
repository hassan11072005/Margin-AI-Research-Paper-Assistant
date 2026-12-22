"""Fetch a balanced, multi-year subset of real arXiv papers into backend/data/arxiv_papers.json."""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import httpx

ARXIV_API_URL = "https://export.arxiv.org/api/query"
CATEGORIES = ["cs.CL", "cs.IR", "cs.CV", "cs.LG", "cs.AI"]
YEARS = [2024, 2025, 2026]
TARGET_PER_SLICE = 40      # 5 categories * 3 years * 40 = 600 balanced papers
BATCH_SIZE = 100           # over-fetch per call to survive primary-category filtering
MAX_PAGES_PER_SLICE = 4    # safety cap on pagination per (category, year)
REQUEST_DELAY = 3.0        # arXiv API rate-limit courtesy delay (seconds)
OUT_PATH = Path(__file__).resolve().parents[1] / "backend" / "data" / "arxiv_papers.json"

NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def fetch_page(category: str, year: int, start: int, max_results: int) -> list[dict[str, object]]:
    date_filter = f"submittedDate:[{year}01010000 TO {year}12312359]"
    params = {
        "search_query": f"cat:{category} AND {date_filter}",
        "start": start,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    headers = {"User-Agent": "arXiv-Reader-DS-Lab/1.0 (academic coursework)"}

    for attempt in range(3):
        try:
            resp = httpx.get(
                ARXIV_API_URL,
                params=params,
                headers=headers,
                timeout=30.0,
                follow_redirects=True,
            )
            resp.raise_for_status()
            break
        except httpx.HTTPError as exc:
            if attempt == 2:
                raise
            wait = 5.0 * (attempt + 1)
            print(f"    Retry {attempt + 1}/2 after error ({exc}); waiting {wait:.0f}s...")
            time.sleep(wait)

    root = ET.fromstring(resp.text)
    records: list[dict[str, object]] = []

    for entry in root.findall("atom:entry", NS):
        id_url = (entry.findtext("atom:id", default="", namespaces=NS) or "").strip()
        arxiv_id = id_url.split("/abs/")[-1].split("v")[0] if "/abs/" in id_url else id_url
        title = re.sub(r"\s+", " ", (entry.findtext("atom:title", default="", namespaces=NS) or "").strip())
        abstract = re.sub(r"\s+", " ", (entry.findtext("atom:summary", default="", namespaces=NS) or "").strip())
        if not arxiv_id or not title or not abstract:
            continue

        authors = [
            (a.findtext("atom:name", default="", namespaces=NS) or "").strip()
            for a in entry.findall("atom:author", NS)
        ]
        authors = [a for a in authors if a] or ["Unknown"]
        cats = [c.attrib.get("term", "") for c in entry.findall("atom:category", NS)]
        cats = [c for c in cats if c] or [category]
        primary_el = entry.find("arxiv:primary_category", NS)
        primary = primary_el.attrib.get("term", category) if primary_el is not None else cats[0]

        # Keep strictly papers whose PRIMARY category matches the slice we are filling
        if primary != category:
            continue

        published = (entry.findtext("atom:published", default="", namespaces=NS) or "").strip()
        m = re.match(r"(\d{4})", published)
        paper_year = int(m.group(1)) if m else year

        full_text = f"# {title}\n\n## Abstract\n{abstract}\n"
        records.append(
            {
                "id": arxiv_id,
                "title": title,
                "authors": authors,
                "categories": cats,
                "primary_category": primary,
                "year": paper_year,
                "abstract": abstract,
                "full_text": full_text,
                "arxiv_url": f"https://arxiv.org/abs/{arxiv_id}",
            }
        )
    return records


def main() -> None:
    seen: set[str] = set()
    all_papers: list[dict[str, object]] = []

    for cat in CATEGORIES:
        for year in YEARS:
            print(f"Fetching up to {TARGET_PER_SLICE} primary {cat} papers for {year}...")
            slice_added = 0
            start = 0

            for page in range(MAX_PAGES_PER_SLICE):
                batch = fetch_page(cat, year, start=start, max_results=BATCH_SIZE)
                time.sleep(REQUEST_DELAY)

                if not batch and page == 0:
                    print(f"  No matching entries returned for {cat} ({year}).")
                    break

                for rec in batch:
                    pid = str(rec["id"])
                    if pid not in seen:
                        seen.add(pid)
                        all_papers.append(rec)
                        slice_added += 1
                        if slice_added >= TARGET_PER_SLICE:
                            break

                if slice_added >= TARGET_PER_SLICE:
                    break
                start += BATCH_SIZE

            print(f"  Added {slice_added} unique papers for {cat} ({year}).")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(all_papers, indent=2, ensure_ascii=False), encoding="utf-8")

    by_cat = Counter(str(p["primary_category"]) for p in all_papers)
    by_year = Counter(int(str(p["year"])) for p in all_papers)
    print(f"\nSaved {len(all_papers)} unique papers to {OUT_PATH}")
    print("By category:", dict(sorted(by_cat.items())))
    print("By year:    ", dict(sorted(by_year.items())))


if __name__ == "__main__":
    main()