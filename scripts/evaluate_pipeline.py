"""Offline evaluation script for classification, clustering, and RAG retrieval metrics."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.analytics import compute_clusters
from app.chunking import chunk_document
from app.classifier import CategoryClassifier
from app.embeddings import build_embedder
from app.papers_data import SAMPLE_PAPERS
from app.store import InMemoryVectorStore

EVAL_QA = [
    ("How does the Transformer dispense with recurrence?", "1706.03762"),
    ("What pre-training objectives does BERT use?", "1810.04805"),
    ("What retriever does RAG combine with BART?", "2005.11401"),
    ("How does DPR outperform BM25?", "2004.04906"),
    ("What is late interaction MaxSim in ColBERT?", "2004.12832"),
    ("How does HyDE perform zero-shot dense retrieval?", "2212.10496"),
    ("How do ResNet skip connections solve degradation?", "1512.03385"),
    ("What patch size does Vision Transformer ViT use?", "2010.11929"),
    ("How does CLIP train on 400M image-text pairs?", "2103.00020"),
    ("How does LoRA reduce trainable parameters?", "2106.09685"),
]


def main() -> None:
    clf = CategoryClassifier()
    cv_metrics = clf.evaluate_cv(SAMPLE_PAPERS)
    silhouette = compute_clusters(SAMPLE_PAPERS)

    embedder = build_embedder("hashing")
    store = InMemoryVectorStore()
    for p in SAMPLE_PAPERS:
        chunks = chunk_document("recursive", p.id, p.full_text, 120, 20)
        store.add(chunks, embedder.embed([c.text for c in chunks]))

    hits_at_3 = 0
    mrr_sum = 0.0
    for question, expected_id in EVAL_QA:
        results = store.hybrid_search(question, embedder.embed([question])[0], k=5)
        doc_ids = [h.chunk.doc_id for h in results]
        if expected_id in doc_ids[:3]:
            hits_at_3 += 1
        if expected_id in doc_ids:
            mrr_sum += 1.0 / (doc_ids.index(expected_id) + 1)

    n = len(EVAL_QA)
    print("=== Classification (TF-IDF + LogisticRegression) ===")
    print(f"Accuracy: {cv_metrics['accuracy']} | Macro-F1: {cv_metrics['macro_f1']}")
    print("=== Clustering (TF-IDF + KMeans) ===")
    print(f"Silhouette Score: {silhouette}")
    print("=== Retrieval (Hybrid Vector + BM25) ===")
    print(f"Hit@3: {hits_at_3 / n:.4f} | MRR@5: {mrr_sum / n:.4f}")


if __name__ == "__main__":
    main()
