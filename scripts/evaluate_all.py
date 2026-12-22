"""Reproducible evaluation for the Margin / AI Research Paper Assistant project.

Runs four evaluations and writes machine-readable results to ``results/``:

1. EDA + dataset quality on the 600-record arXiv metadata subset.
2. Category classification (5 models x 5-fold stratified CV) and clustering.
3. Retrieval ablation (vector vs BM25 vs hybrid RRF) on 30 hand-built QA pairs.
4. Extractive RAG answers (citation validity + key-fact coverage) and the
   structured summaries for the 15-paper corpus.

Usage (from the repository root, using the backend virtualenv):
    backend/.venv/Scripts/python.exe scripts/evaluate_all.py   (Windows)
    backend/.venv/bin/python scripts/evaluate_all.py           (macOS / Linux)
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    precision_recall_fscore_support,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from app.analytics import compute_clusters, extract_structured_summary  # noqa: E402
from app.answer import ExtractiveAnswerer  # noqa: E402
from app.chunking import chunk_document  # noqa: E402
from app.embeddings import HashingEmbedder, tokenize  # noqa: E402
from app.papers_data import SAMPLE_PAPERS  # noqa: E402
from app.store import InMemoryVectorStore  # noqa: E402
from eval_qa import QA_PAIRS  # noqa: E402

DATASET = ROOT / "dataset" / "arxiv_metadata_subset.csv"
RESULTS = ROOT / "results"
CATEGORIES = ["cs.AI", "cs.CL", "cs.CV", "cs.IR", "cs.LG"]
SEED = 42


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def eda_section(df: pd.DataFrame) -> dict[str, object]:
    texts = (df["title"] + ". " + df["abstract"]).tolist()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    vec.fit(texts)
    all_tokens = Counter(re.findall(r"[a-z]{3,}", " ".join(texts).lower()))
    vocab = {t for t in all_tokens if t not in ENGLISH_STOP_WORDS and len(t) > 2}

    top_terms: dict[str, list[dict[str, object]]] = {}
    for category in CATEGORIES:
        sub = df[df["primary_category"] == category]
        class_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=4000)
        x = class_vec.fit_transform(sub["title"] + ". " + sub["abstract"])
        means = np.asarray(x.mean(axis=0)).ravel()
        terms = class_vec.get_feature_names_out()
        top = sorted(zip(terms, means, strict=True), key=lambda t: t[1], reverse=True)[:10]
        top_terms[category] = [{"term": t, "mean_tfidf": round(float(v), 4)} for t, v in top]

    by_category = []
    for category in CATEGORIES:
        sub = df[df["primary_category"] == category]
        by_category.append(
            {
                "category": category,
                "papers": int(len(sub)),
                "avg_abstract_words": round(float(sub["abstract_words"].mean()), 1),
                "median_abstract_words": float(sub["abstract_words"].median()),
                "min_abstract_words": int(sub["abstract_words"].min()),
                "max_abstract_words": int(sub["abstract_words"].max()),
                "top_terms": [t["term"] for t in top_terms[category][:6]],
            }
        )

    # Top unigram/bigram keywords overall by document frequency.
    binary_df = (vec.transform(texts) > 0).sum(axis=0)
    # Recompute simple document frequency for interpretable bigrams.
    df_counter: Counter[str] = Counter()
    for text in texts:
        tokens = re.findall(r"[a-z]{3,}", text.lower())
        doc_terms = {t for t in tokens if t not in ENGLISH_STOP_WORDS}
        doc_terms.update(
            f"{a} {b}"
            for a, b in zip(tokens, tokens[1:], strict=False)
            if len(a) > 2 and len(b) > 2 and a not in ENGLISH_STOP_WORDS and b not in ENGLISH_STOP_WORDS
        )
        df_counter.update(doc_terms)
    top_keywords = [{"term": t, "documents": c} for t, c in df_counter.most_common(20)]

    missing = {col: int(df[col].isna().sum()) for col in df.columns}
    return {
        "total_papers": int(len(df)),
        "features": int(df.shape[1]),
        "categories": int(df["primary_category"].nunique()),
        "category_counts": {k: int(v) for k, v in df["primary_category"].value_counts().sort_index().items()},
        "year_counts": {str(k): int(v) for k, v in df["year"].value_counts().sort_index().items()},
        "missing_values": missing,
        "duplicate_ids": int(df["id"].duplicated().sum()),
        "duplicate_titles": int(df["title"].str.lower().duplicated().sum()),
        "avg_abstract_words": round(float(df["abstract_words"].mean()), 1),
        "median_abstract_words": float(df["abstract_words"].median()),
        "min_abstract_words": int(df["abstract_words"].min()),
        "max_abstract_words": int(df["abstract_words"].max()),
        "avg_title_words": round(float(df["title_words"].mean()), 1),
        "vocabulary_size": int(len(vocab)),
        "total_abstract_words": int(df["abstract_words"].sum()),
        "avg_authors": round(float(df["authors"].str.split(";").str.len().mean()), 2),
        "multi_category_papers": int((df["categories"].str.split().str.len() > 1).sum()),
        "by_category": by_category,
        "top_keywords": top_keywords,
        "tfidf_bigrams_in_vocab": int(len(vec.vocabulary_)),
        "binary_df_nonzero": int(binary_df.sum()),
    }


def classification_section(df: pd.DataFrame) -> dict[str, object]:
    x_text = (df["title"] + ". " + df["abstract"]).tolist()
    x_title = df["title"].tolist()
    y = df["primary_category"].to_numpy()
    labels = sorted(set(y))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    hashing = HashingEmbedder(dim=512)
    x_hash = np.asarray(hashing.embed(x_text), dtype=float)

    def lr_pipeline() -> Pipeline:
        return Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
            ]
        )

    models: dict[str, object] = {
        "TF-IDF + Logistic Regression": (lr_pipeline(), x_text),
        "TF-IDF + Linear SVM": (
            Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")),
                    ("clf", LinearSVC(class_weight="balanced", random_state=SEED, max_iter=5000)),
                ]
            ),
            x_text,
        ),
        "TF-IDF + Multinomial NB": (
            Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")),
                    ("clf", MultinomialNB()),
                ]
            ),
            x_text,
        ),
        "Title-only TF-IDF + Logistic Regression": (
            Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")),
                    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
                ]
            ),
            x_title,
        ),
        "Hashing embeddings (512-d) + Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
            x_hash,
        ),
    }

    comparison: list[dict[str, object]] = []
    oof_preds: dict[str, np.ndarray] = {}
    for name, (model, x_data) in models.items():
        start = time.perf_counter()
        preds = cross_val_predict(model, x_data, y, cv=cv)
        elapsed = time.perf_counter() - start
        oof_preds[name] = preds
        comparison.append(
            {
                "model": name,
                "accuracy": round(float(accuracy_score(y, preds)), 4),
                "macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
                "weighted_f1": round(float(f1_score(y, preds, average="weighted")), 4),
                "cv_folds": 5,
                "fit_predict_seconds": round(elapsed, 2),
            }
        )
        print(f"  {name}: acc={comparison[-1]['accuracy']} macro-F1={comparison[-1]['macro_f1']}")

    best = max(comparison, key=lambda row: float(row["macro_f1"]))
    best_name = str(best["model"])
    best_preds = oof_preds[best_name]
    cm = confusion_matrix(y, best_preds, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, best_preds, labels=labels, zero_division=0
    )
    per_class = [
        {
            "category": label,
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f), 4),
            "support": int(s),
        }
        for label, p, r, f, s in zip(labels, precision, recall, f1, support, strict=True)
    ]

    # Hold-out sanity check for the selected pipeline.
    x_train, x_test, y_train, y_test = train_test_split(
        x_text, y, test_size=0.2, random_state=SEED, stratify=y
    )
    holdout_model = lr_pipeline().fit(x_train, y_train)
    holdout_preds = holdout_model.predict(x_test)
    holdout = {
        "model": "TF-IDF + Logistic Regression",
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "accuracy": round(float(accuracy_score(y_test, holdout_preds)), 4),
        "macro_f1": round(float(f1_score(y_test, holdout_preds, average="macro")), 4),
    }

    return {
        "dataset": DATASET.name,
        "n_papers": int(len(df)),
        "n_features": int(df.shape[1]),
        "classes": labels,
        "cv": comparison,
        "best_model": best_name,
        "holdout": holdout,
        "per_class_best": per_class,
        "confusion_matrix": {
            "labels": labels,
            "matrix": cm.tolist(),
        },
        "oof_predictions": {name: [str(v) for v in preds] for name, preds in oof_preds.items()},
    }


def clustering_section(df: pd.DataFrame) -> dict[str, object]:
    texts = (df["title"] + ". " + df["abstract"]).tolist()
    y = df["primary_category"].to_numpy()
    vec = TfidfVectorizer(max_features=1000, stop_words="english")
    x = vec.fit_transform(texts)
    labels = KMeans(n_clusters=5, n_init=10, random_state=SEED).fit_predict(x)
    silhouette = float(silhouette_score(x, labels))
    crosstab = pd.crosstab(labels, y, rownames=["cluster"], colnames=["category"])
    cluster_majority = [
        {"cluster": int(c), "size": int(crosstab.loc[c].sum()), "majority_category": crosstab.loc[c].idxmax()}
        for c in crosstab.index
    ]
    # Same 15-paper corpus as the running app.
    seed_silhouette = compute_clusters(SAMPLE_PAPERS, n_clusters=5)
    return {
        "n_papers": int(len(df)),
        "n_clusters": 5,
        "vectorizer": "TF-IDF (max_features=1000, stop_words=english)",
        "silhouette_score": round(silhouette, 4),
        "adjusted_rand_index": round(float(adjusted_rand_score(y, labels)), 4),
        "normalized_mutual_info": round(float(normalized_mutual_info_score(y, labels)), 4),
        "cluster_majority": cluster_majority,
        "crosstab": crosstab.to_dict(),
        "cluster_assignments": [int(v) for v in labels],
        "samples_silhouette": seed_silhouette,
    }


def _unique_docs(hits) -> list[str]:
    docs: list[str] = []
    for hit in hits:
        if hit.chunk.doc_id not in docs:
            docs.append(hit.chunk.doc_id)
    return docs


def _rank_metrics(ranked: list[str], gold: str) -> dict[str, float]:
    return {
        "hit@1": 1.0 if gold in ranked[:1] else 0.0,
        "hit@3": 1.0 if gold in ranked[:3] else 0.0,
        "hit@5": 1.0 if gold in ranked[:5] else 0.0,
        "mrr@5": round(1.0 / (ranked.index(gold) + 1), 4) if gold in ranked[:5] else 0.0,
    }


def _fact_stats(answer: str, groups: list[list[str]]) -> tuple[int, int]:
    text = answer.lower()
    hit_groups = sum(1 for group in groups if any(alt.lower() in text for alt in group))
    return hit_groups, len(groups)


def retrieval_section() -> dict[str, object]:
    embedder = HashingEmbedder()
    store = InMemoryVectorStore()
    for p in SAMPLE_PAPERS:
        chunks = chunk_document("words", p.id, p.full_text, 120, 20)
        store.add(chunks, embedder.embed([c.text for c in chunks]))

    modes = ("vector", "keyword", "hybrid")
    per_mode: dict[str, list[dict[str, object]]] = {m: [] for m in modes}
    for item in QA_PAIRS:
        q = str(item["question"])
        gold = str(item["paper_id"])
        qv = embedder.embed([q])[0]
        ranked = {
            "vector": _unique_docs(store.search(qv, k=5)),
            "keyword": _unique_docs(store.keyword_search(q, k=5)),
            "hybrid": _unique_docs(store.hybrid_search(q, qv, k=5)),
        }
        for mode in modes:
            metrics = _rank_metrics(ranked[mode], gold)
            per_mode[mode].append({"id": item["id"], "gold": gold, **metrics, "top5": ranked[mode]})

    ablation = []
    for mode in modes:
        rows = per_mode[mode]
        ablation.append(
            {
                "mode": mode,
                "hit@1": round(float(np.mean([r["hit@1"] for r in rows])), 4),
                "hit@3": round(float(np.mean([r["hit@3"] for r in rows])), 4),
                "hit@5": round(float(np.mean([r["hit@5"] for r in rows])), 4),
                "mrr@5": round(float(np.mean([r["mrr@5"] for r in rows])), 4),
            }
        )

    # Extractive RAG answers over the hybrid top-4 passages.  `scoped` restricts
    # retrieval to the gold paper, matching the in-app "Ask the paper" workflow
    # (/papers/{id}/ask); the unscoped run is a harder cross-corpus setting.
    answerer = ExtractiveAnswerer()

    def run_extractive(scoped: bool) -> tuple[list[dict[str, object]], dict[str, object]]:
        rows: list[dict[str, object]] = []
        for item in QA_PAIRS:
            q = str(item["question"])
            gold = str(item["paper_id"])
            facts = item["facts"]
            assert isinstance(facts, list)
            hits = store.hybrid_search(
                q, embedder.embed([q])[0], k=4, doc_ids=[gold] if scoped else None
            )
            ans = answerer.answer(q, hits)
            cited = set(ans.citations)
            valid = bool(cited) and all(1 <= c <= len(hits) for c in cited)
            cited_docs = {hits[c - 1].chunk.doc_id for c in cited if 1 <= c <= len(hits)}
            hit_groups, total_groups = _fact_stats(ans.text, facts)
            rows.append(
                {
                    "id": item["id"],
                    "gold": gold,
                    "question": q,
                    "answer": ans.text,
                    "citations": " ".join(f"[{c}]" for c in ans.citations),
                    "citation_valid": valid,
                    "citations_only_gold_paper": valid and cited_docs == {gold},
                    "fact_groups_hit": hit_groups,
                    "fact_groups_total": total_groups,
                    "fact_coverage": round(hit_groups / total_groups, 4),
                    "full_fact_match": hit_groups == total_groups,
                    "top_source_doc": hits[0].chunk.doc_id if hits else "",
                }
            )
        count = len(rows)
        summary = {
            "questions": count,
            "citation_valid_rate": round(sum(r["citation_valid"] for r in rows) / count, 4),
            "citations_only_gold_paper_rate": round(
                sum(r["citations_only_gold_paper"] for r in rows) / count, 4
            ),
            "avg_fact_coverage": round(float(np.mean([r["fact_coverage"] for r in rows])), 4),
            "full_fact_match_rate": round(sum(r["full_fact_match"] for r in rows) / count, 4),
            "fact_groups_hit": int(sum(r["fact_groups_hit"] for r in rows)),
            "fact_groups_total": int(sum(r["fact_groups_total"] for r in rows)),
        }
        return rows, summary

    qa_rows, extractive = run_extractive(scoped=False)
    scoped_rows, scoped_extractive = run_extractive(scoped=True)
    return {
        "corpus_papers": len(SAMPLE_PAPERS),
        "chunk_size_words": 120,
        "chunk_overlap_words": 20,
        "embedder": "HashingEmbedder(512)",
        "questions": len(QA_PAIRS),
        "ablation": ablation,
        "extractive_qa": extractive,
        "scoped_extractive_qa": scoped_extractive,
        "qa_rows": qa_rows,
        "qa_rows_scoped": scoped_rows,
        "per_mode_rows": {m: per_mode[m] for m in modes},
    }


def _rouge_1(ref: list[str], cand: list[str]) -> dict[str, float]:
    from collections import Counter as C

    if not ref or not cand:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    overlap = sum((C(ref) & C(cand)).values())
    p = overlap / len(cand)
    r = overlap / len(ref)
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for token in a:
        cur = [0]
        for j, other in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if token == other else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def _rouge_l(ref: list[str], cand: list[str]) -> dict[str, float]:
    if not ref or not cand:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    lcs = _lcs_len(ref, cand)
    p = lcs / len(cand)
    r = lcs / len(ref)
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def _content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if len(t) > 1 and not t.isdigit()]


def summary_section() -> dict[str, object]:
    fields = ("problem", "method", "dataset", "results", "limitations")
    rows: list[dict[str, object]] = []
    for p in SAMPLE_PAPERS:
        s = extract_structured_summary(p)
        full = " ".join(s[f] for f in fields if s.get(f))
        summary_tokens = _content_tokens(full)
        abstract_tokens = _content_tokens(p.abstract)
        r1 = _rouge_1(abstract_tokens, summary_tokens)
        rl = _rouge_l(abstract_tokens, summary_tokens)
        rows.append(
            {
                "id": p.id,
                "title": p.title,
                "non_empty_fields": sum(1 for f in fields if len(s.get(f, "").strip()) > 10),
                "summary_words": len(full.split()),
                "field_words": {f: len(s.get(f, "").split()) for f in fields},
                "rouge1_f1": round(r1["f1"], 4),
                "rougel_f1": round(rl["f1"], 4),
                "rouge1_precision": round(r1["precision"], 4),
                "rouge1_recall": round(r1["recall"], 4),
            }
        )
    field_means = {
        f: round(float(np.mean([r["field_words"][f] for r in rows])), 1) for f in fields
    }
    return {
        "papers": len(rows),
        "fields_per_paper": 5,
        "complete_papers": sum(1 for r in rows if r["non_empty_fields"] == 5),
        "mean_summary_words": round(float(np.mean([r["summary_words"] for r in rows])), 1),
        "mean_words_by_field": field_means,
        "rouge1_f1_vs_abstract": round(float(np.mean([r["rouge1_f1"] for r in rows])), 4),
        "rougel_f1_vs_abstract": round(float(np.mean([r["rougel_f1"] for r in rows])), 4),
        "rouge1_precision_vs_abstract": round(float(np.mean([r["rouge1_precision"] for r in rows])), 4),
        "rouge1_recall_vs_abstract": round(float(np.mean([r["rouge1_recall"] for r in rows])), 4),
        "rows": rows,
        "note": (
            "Lexical overlap between the curated 5-field summaries and the paper abstracts. "
            "It checks grounding but is not a substitute for a human faithfulness rubric."
        ),
    }


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATASET)
    print("== EDA")
    eda = eda_section(df)
    print(f"  {eda['total_papers']} papers, {eda['features']} features, vocab={eda['vocabulary_size']}")
    print("== Classification")
    classification = classification_section(df)
    print("== Clustering")
    clustering = clustering_section(df)
    print(
        f"  silhouette={clustering['silhouette_score']} ARI={clustering['adjusted_rand_index']} "
        f"NMI={clustering['normalized_mutual_info']}"
    )
    print("== Retrieval + extractive QA")
    retrieval = retrieval_section()
    for row in retrieval["ablation"]:
        print(
            f"  {row['mode']}: Hit@1={row['hit@1']} Hit@3={row['hit@3']} "
            f"Hit@5={row['hit@5']} MRR@5={row['mrr@5']}"
        )
    print(f"  extractive QA (unscoped): {retrieval['extractive_qa']}")
    print(f"  extractive QA (per-paper scoped): {retrieval['scoped_extractive_qa']}")
    print("== Summaries")
    summaries = summary_section()
    print(
        f"  complete={summaries['complete_papers']}/{summaries['papers']} "
        f"ROUGE-1 F1={summaries['rouge1_f1_vs_abstract']} ROUGE-L F1={summaries['rougel_f1_vs_abstract']}"
    )

    payload = {
        "generated_at_utc": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
            "random_state": SEED,
        },
        "eda": eda,
        "classification": classification,
        "clustering": clustering,
        "retrieval": retrieval,
        "summaries": summaries,
    }
    (RESULTS / "evaluation.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    _write_csv(RESULTS / "classification_model_comparison.csv", classification["cv"])
    _write_csv(RESULTS / "classification_per_class.csv", classification["per_class_best"])
    cm_rows = []
    for label, row in zip(classification["confusion_matrix"]["labels"], classification["confusion_matrix"]["matrix"], strict=True):
        cm_rows.append({"actual": label, **dict(zip(classification["confusion_matrix"]["labels"], row, strict=True))})
    _write_csv(RESULTS / "confusion_matrix.csv", cm_rows)
    _write_csv(RESULTS / "retrieval_ablation.csv", retrieval["ablation"])
    _write_csv(RESULTS / "qa_extractive_results.csv", retrieval["qa_rows"])
    _write_csv(RESULTS / "qa_extractive_scoped_results.csv", retrieval["qa_rows_scoped"])
    _write_csv(RESULTS / "summary_evaluation.csv", summaries["rows"])
    print(f"Wrote results to {RESULTS}")


if __name__ == "__main__":
    main()
