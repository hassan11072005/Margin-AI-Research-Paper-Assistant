# ruff: noqa: E501
"""Sample arXiv research paper corpus and live arXiv metadata fetcher."""

from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import httpx

ARXIV_API_URL = "https://export.arxiv.org/api/query"


@dataclass
class PaperRecord:
    id: str
    title: str
    authors: list[str]
    categories: list[str]
    primary_category: str
    year: int
    abstract: str
    full_text: str
    arxiv_url: str = ""
    cluster_id: int = 0
    x: float = 0.0
    y: float = 0.0
    sections: dict[str, str] = field(default_factory=dict)


def _build_full_text(
    title: str,
    abstract: str,
    problem: str,
    method: str,
    dataset: str,
    results: str,
    limitations: str,
) -> str:
    return (
        f"# {title}\n\n"
        f"## Abstract\n{abstract}\n\n"
        f"## Problem\n{problem}\n\n"
        f"## Method\n{method}\n\n"
        f"## Dataset\n{dataset}\n\n"
        f"## Results\n{results}\n\n"
        f"## Limitations\n{limitations}\n"
    )


SAMPLE_PAPERS: list[PaperRecord] = [
    PaperRecord(
        id="1706.03762",
        title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit"],
        categories=["cs.CL", "cs.LG"],
        primary_category="cs.CL",
        year=2017,
        arxiv_url="https://arxiv.org/abs/1706.03762",
        abstract=(
            "The dominant sequence transduction models are based on complex recurrent or convolutional "
            "neural networks. We propose a new simple network architecture, the Transformer, based solely "
            "on attention mechanisms, dispensing with recurrence and convolutions entirely."
        ),
        full_text=_build_full_text(
            "Attention Is All You Need",
            "We propose the Transformer, a sequence transduction architecture based solely on self-attention.",
            "Recurrent neural networks process tokens sequentially, preventing parallelization within training examples and struggling with long-range dependencies.",
            "The Transformer uses stacked multi-head self-attention and point-wise feed-forward layers with positional encodings in an encoder-decoder setup.",
            "Evaluated on WMT 2014 English-to-German (4.5M sentence pairs) and English-to-French (36M sentence pairs) translation benchmarks.",
            "Achieved 28.4 BLEU on WMT14 En-De and 41.8 BLEU on En-Fr while requiring a fraction of the training cost of recurrent baselines.",
            "Self-attention has quadratic memory and compute complexity with respect to sequence length.",
        ),
    ),
    PaperRecord(
        id="1810.04805",
        title="BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        authors=["Jacob Devlin", "Ming-Wei Chang", "Kenton Lee", "Kristina Toutanova"],
        categories=["cs.CL"],
        primary_category="cs.CL",
        year=2018,
        arxiv_url="https://arxiv.org/abs/1810.04805",
        abstract=(
            "We introduce BERT, Bidirectional Encoder Representations from Transformers, designed to "
            "pre-train deep bidirectional representations from unlabeled text by jointly conditioning on "
            "both left and right context in all layers."
        ),
        full_text=_build_full_text(
            "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
            "BERT pre-trains deep bidirectional Transformer encoders using masked language modeling and next sentence prediction.",
            "Standard language models are unidirectional, limiting representations for token-level tasks like question answering and named entity recognition.",
            "Uses Masked Language Modeling (MLM) to predict randomly masked tokens and Next Sentence Prediction (NSP) on a multi-layer Transformer encoder, followed by task-specific fine-tuning.",
            "Pre-trained on BooksCorpus (800M words) and English Wikipedia (2,500M words); evaluated on GLUE, SQuAD v1.1/v2.0, and SWAG.",
            "Pushed GLUE score to 80.5% (+7.7% absolute), MultiNLI accuracy to 86.7%, and SQuAD v1.1 F1 to 93.2.",
            "Pre-training is computationally expensive and the [MASK] token creates a pre-train/fine-tune discrepancy.",
        ),
    ),
    PaperRecord(
        id="2005.11401",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        authors=["Patrick Lewis", "Ethan Perez", "Aleksandra Piktus", "Fabio Petroni"],
        categories=["cs.CL", "cs.IR"],
        primary_category="cs.CL",
        year=2020,
        arxiv_url="https://arxiv.org/abs/2005.11401",
        abstract=(
            "Large pre-trained language models store factual knowledge in their parameters, but their "
            "ability to access and precisely manipulate knowledge is still limited. We explore a general "
            "fine-tuning recipe for retrieval-augmented generation (RAG) combining parametric and non-parametric memory."
        ),
        full_text=_build_full_text(
            "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
            "RAG combines a pre-trained seq2seq generator with a dense Wikipedia vector index via maximum inner product search.",
            "Parametric language models cannot easily update world knowledge, hallucinate facts, and lack provenance for generated claims.",
            "Combines a Dense Passage Retriever (DPR) over FAISS with a BART-large generator, marginalizing over top-k retrieved passages per query.",
            "Evaluated on Natural Questions, TriviaQA, WebQuestions, CuratedTrec, Jeopardy Question Generation, and FEVER.",
            "Set state-of-the-art on open-domain QA tasks and generated more specific, diverse, and factual text than pure parametric BART.",
            "Dependent on retrieval index coverage and quality; retrieved passages can still be misread by the generator.",
        ),
    ),
    PaperRecord(
        id="2004.04906",
        title="Dense Passage Retrieval for Open-Domain Question Answering",
        authors=["Vladimir Karpukhin", "Barlas Oguz", "Sewon Min", "Patrick Lewis"],
        categories=["cs.IR", "cs.CL"],
        primary_category="cs.IR",
        year=2020,
        arxiv_url="https://arxiv.org/abs/2004.04906",
        abstract=(
            "Open-domain question answering relies on efficient passage retrieval to select candidate "
            "contexts. We show that retrieval can be practically implemented using dense representations "
            "alone, where embeddings are learned from a small number of questions and passages by a dual-encoder."
        ),
        full_text=_build_full_text(
            "Dense Passage Retrieval for Open-Domain Question Answering",
            "DPR uses a BERT dual-encoder trained with in-batch negatives to outperform BM25 on open-domain passage retrieval.",
            "Sparse lexical methods like TF-IDF and BM25 miss semantic paraphrases and synonyms in open-domain question answering.",
            "Trains separate question and passage BERT encoders with contrastive loss using positive passages and BM25 hard negatives, indexed in FAISS.",
            "Wikipedia dump split into 21M 100-word passages; evaluated on Natural Questions, TriviaQA, WebQuestions, CuratedTrec, and SQuAD.",
            "Outperformed BM25 by 9% to 19% absolute in top-20 passage retrieval accuracy across benchmarks.",
            "Requires labeled question-passage pairs for training and struggles with exact lexical matches such as rare entity names.",
        ),
    ),
    PaperRecord(
        id="2004.12832",
        title="ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT",
        authors=["Omar Khattab", "Matei Zaharia"],
        categories=["cs.IR", "cs.CL"],
        primary_category="cs.IR",
        year=2020,
        arxiv_url="https://arxiv.org/abs/2004.12832",
        abstract=(
            "We introduce ColBERT, a ranking model that adapts deep LMs (in particular, BERT) for "
            "efficient retrieval via late interaction, independently encoding queries and documents into "
            "multi-vector token representations and computing MaxSim similarity."
        ),
        full_text=_build_full_text(
            "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT",
            "ColBERT introduces late interaction between token-level BERT embeddings for fast and accurate neural passage ranking.",
            "Cross-encoders are too slow for large-scale retrieval while single-vector bi-encoders compress whole documents into one vector, losing fine-grained term matching.",
            "Encodes query and document tokens separately with BERT, projects to lower dimensions, and sums maximum cosine similarities (MaxSim) per query token.",
            "Evaluated on MS MARCO Passage Ranking and TREC CAR datasets.",
            "Matched cross-encoder MRR@10 quality while running over 100x faster and enabling offline document pre-computation.",
            "Storing per-token embeddings increases index memory footprint compared to single-vector dense retrieval.",
        ),
    ),
    PaperRecord(
        id="2212.10496",
        title="Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)",
        authors=["Luyu Gao", "Xueguang Ma", "Jimmy Lin", "Jamie Callan"],
        categories=["cs.IR", "cs.CL"],
        primary_category="cs.IR",
        year=2022,
        arxiv_url="https://arxiv.org/abs/2212.10496",
        abstract=(
            "While dense retrieval has been shown effective across tasks, creating an effective zero-shot "
            "dense retriever without relevance labels remains challenging. We propose Hypothetical Document "
            "Embeddings (HyDE), which uses an LLM to generate a hypothetical document and embeds it for search."
        ),
        full_text=_build_full_text(
            "Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)",
            "HyDE prompts an instruction-following LLM to hallucinate a hypothetical answer document, then uses its embedding for dense retrieval.",
            "Zero-shot dense retrievers suffer when query phrasing differs greatly from document style and no labeled query-passage pairs exist.",
            "Generates a hypothetical passage with an LLM, encodes it with an unsupervised contrastive encoder (Contriever), and retrieves real documents by cosine similarity.",
            "Evaluated on MS MARCO, TREC DL19/DL20, and BEIR zero-shot retrieval benchmarks.",
            "Significantly outperformed Contriever and matched fine-tuned DPR models without any relevance supervision.",
            "Adds LLM generation latency at query time and can fail if the LLM lacks domain knowledge for niche topics.",
        ),
    ),
    PaperRecord(
        id="1512.03385",
        title="Deep Residual Learning for Image Recognition",
        authors=["Kaiming He", "Xiangyu Zhang", "Shaoqing Ren", "Jian Sun"],
        categories=["cs.CV"],
        primary_category="cs.CV",
        year=2015,
        arxiv_url="https://arxiv.org/abs/1512.03385",
        abstract=(
            "Deeper neural networks are more difficult to train. We present a residual learning framework "
            "to ease the training of networks that are substantially deeper than those used previously, "
            "reformulating layers as learning residual functions with reference to the layer inputs."
        ),
        full_text=_build_full_text(
            "Deep Residual Learning for Image Recognition",
            "ResNet introduces identity shortcut connections enabling optimization of networks with over 100 layers.",
            "Plain deep convolutional networks suffer from a degradation problem where training accuracy saturates and then degrades rapidly as depth increases.",
            "Adds skip connections that perform identity mapping summed with stacked convolutional residual blocks F(x) + x.",
            "Evaluated on ImageNet 2012 (1.28M training images, 1000 classes), CIFAR-10, and MS COCO object detection.",
            "Achieved 3.57% top-5 error on ImageNet test set with a 152-layer ResNet, winning ILSVRC 2015.",
            "Very deep residual networks still carry substantial parameter counts and memory footprints during training.",
        ),
    ),
    PaperRecord(
        id="2010.11929",
        title="An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
        authors=["Alexey Dosovitskiy", "Lucas Beyer", "Alexander Kolesnikov", "Dirk Weissenborn"],
        categories=["cs.CV", "cs.LG"],
        primary_category="cs.CV",
        year=2020,
        arxiv_url="https://arxiv.org/abs/2010.11929",
        abstract=(
            "While the Transformer architecture has become the de-facto standard for natural language "
            "processing tasks, its applications to computer vision remain limited. We show that a pure "
            "transformer applied directly to sequences of image patches performs very well on image classification."
        ),
        full_text=_build_full_text(
            "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
            "Vision Transformer (ViT) splits images into fixed-size 16x16 patches and processes them with a standard Transformer encoder.",
            "Convolutional networks impose strong spatial inductive biases; applying pure self-attention to pixels scales poorly.",
            "Flattens 16x16 image patches into linear embeddings with positional embeddings and prepends a learnable class token for Transformer encoding.",
            "Pre-trained on ImageNet-21k and JFT-300M; evaluated on ImageNet, CIFAR-100, and VTAB.",
            "Reached 88.55% top-1 accuracy on ImageNet while requiring fewer computational resources to train than ResNet-based BiT.",
            "Lacks CNN inductive bias, so ViT underperforms ResNets when trained from scratch on mid-sized datasets like ImageNet-1k.",
        ),
    ),
    PaperRecord(
        id="2103.00020",
        title="Learning Transferable Visual Models From Natural Language Supervision (CLIP)",
        authors=["Alec Radford", "Jong Wook Kim", "Chris Hallacy", "Aditya Ramesh"],
        categories=["cs.CV", "cs.CL"],
        primary_category="cs.CV",
        year=2021,
        arxiv_url="https://arxiv.org/abs/2103.00020",
        abstract=(
            "State-of-the-art computer vision systems are trained to predict a fixed set of predetermined "
            "object categories. We demonstrate that the simple pre-training task of predicting which caption "
            "goes with which image is an efficient way to learn transferable visual representations."
        ),
        full_text=_build_full_text(
            "Learning Transferable Visual Models From Natural Language Supervision (CLIP)",
            "CLIP aligns image and text encoders via contrastive learning on 400M web image-text pairs for zero-shot classification.",
            "Supervised vision models are locked to fixed label sets and generalize poorly to distribution shifts and unseen classes.",
            "Jointly trains a ViT/ResNet image encoder and a Transformer text encoder using a symmetric cross-entropy InfoNCE contrastive objective.",
            "Trained on WebImageText (WIT, 400M pairs); evaluated zero-shot across 30+ vision benchmarks including ImageNet and OCR.",
            "Matched fully supervised ResNet-50 on ImageNet zero-shot (76.2%) without using a single ImageNet training label.",
            "Struggles with fine-grained counting, abstract reasoning, and out-of-distribution tasks like MNIST digit classification.",
        ),
    ),
    PaperRecord(
        id="2106.09685",
        title="LoRA: Low-Rank Adaptation of Large Language Models",
        authors=["Edward J. Hu", "Yelong Shen", "Phillip Wallis", "Zeyuan Allen-Zhu"],
        categories=["cs.LG", "cs.CL"],
        primary_category="cs.LG",
        year=2021,
        arxiv_url="https://arxiv.org/abs/2106.09685",
        abstract=(
            "Full fine-tuning of large language models is prohibitively expensive. We propose Low-Rank "
            "Adaptation (LoRA), which freezes pre-trained model weights and injects trainable rank "
            "decomposition matrices into each layer of the Transformer architecture."
        ),
        full_text=_build_full_text(
            "LoRA: Low-Rank Adaptation of Large Language Models",
            "LoRA freezes base LLM weights and learns low-rank update matrices A and B, cutting trainable parameters by up to 10,000x.",
            "Fine-tuning models with billions of parameters requires massive GPU memory and produces full-size model checkpoints per downstream task.",
            "Constrains weight updates Delta W = B*A where rank r << d, injected into attention query and value projection matrices with zero inference latency after merging.",
            "Evaluated on RoBERTa, DeBERTa, GPT-2, and GPT-3 175B across GLUE, WikiSQL, and SAMSum.",
            "Matched or exceeded full fine-tuning quality on GPT-3 175B while reducing trainable parameters by 10,000x and GPU memory by 3x.",
            "Choosing optimal rank r and target layers remains empirical, and batching multiple distinct LoRA adapters adds serving complexity.",
        ),
    ),
    PaperRecord(
        id="2302.13971",
        title="LLaMA: Open and Efficient Foundation Language Models",
        authors=["Hugo Touvron", "Thibaut Lavril", "Gautier Izacard", "Xavier Martinet"],
        categories=["cs.CL", "cs.LG"],
        primary_category="cs.LG",
        year=2023,
        arxiv_url="https://arxiv.org/abs/2302.13971",
        abstract=(
            "We introduce LLaMA, a collection of foundation language models ranging from 7B to 65B "
            "parameters. We train our models on trillions of tokens and show that it is possible to train "
            "state-of-the-art models using publicly available datasets exclusively."
        ),
        full_text=_build_full_text(
            "LLaMA: Open and Efficient Foundation Language Models",
            "LLaMA trains 7B to 65B parameter models on 1.4T public tokens, emphasizing inference efficiency over parameter count.",
            "Prior large language models relied on proprietary datasets and massive parameter counts that make local or academic inference impractical.",
            "Decoder-only Transformer incorporating RMSNorm pre-normalization, SwiGLU activations, and Rotary Positional Embeddings (RoPE).",
            "Trained exclusively on public corpora (CommonCrawl, C4, GitHub, Wikipedia, Books, arXiv, StackExchange) totaling 1.4T tokens.",
            "LLaMA-13B outperformed GPT-3 (175B) on most reasoning and QA benchmarks while running on a single V100 GPU.",
            "Base models are not instruction-tuned or aligned for safety and inherit biases from web-crawled pre-training text.",
        ),
    ),
    PaperRecord(
        id="1802.03426",
        title="UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction",
        authors=["Leland McInnes", "John Healy", "James Melville"],
        categories=["cs.LG", "stat.ML"],
        primary_category="cs.LG",
        year=2018,
        arxiv_url="https://arxiv.org/abs/1802.03426",
        abstract=(
            "UMAP is a novel manifold learning technique for dimension reduction constructed from a "
            "theoretical framework based in Riemannian geometry and algebraic topology. It is competitive "
            "with t-SNE for visualization quality and preserves more global structure."
        ),
        full_text=_build_full_text(
            "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction",
            "UMAP constructs fuzzy simplicial sets on high-dimensional neighborhoods and optimizes a low-dimensional layout via cross-entropy.",
            "t-SNE is computationally slow on large datasets and often distorts global distances between distant clusters.",
            "Builds a weighted k-nearest neighbor graph using local Riemannian metrics and minimizes fuzzy set cross-entropy using stochastic gradient descent.",
            "Evaluated on MNIST, Fashion-MNIST, COIL-20, and single-cell RNA-seq datasets.",
            "Achieved significantly faster runtimes than t-SNE while better preserving global manifold topology and cluster separation.",
            "Hyperparameters such as n_neighbors and min_dist strongly affect cluster tightness and distances in 2D plots cannot be interpreted linearly.",
        ),
    ),
    PaperRecord(
        id="2203.11171",
        title="Self-Consistency Improves Chain of Thought Reasoning in Language Models",
        authors=["Xuezhi Wang", "Jason Wei", "Dale Schuurmans", "Quoc Le"],
        categories=["cs.AI", "cs.CL"],
        primary_category="cs.AI",
        year=2022,
        arxiv_url="https://arxiv.org/abs/2203.11171",
        abstract=(
            "Chain-of-thought prompting combined with pre-trained language models has achieved encouraging "
            "results on complex reasoning tasks. We propose a new decoding strategy, self-consistency, to "
            "replace naive greedy decoding by sampling diverse reasoning paths and marginalizing out."
        ),
        full_text=_build_full_text(
            "Self-Consistency Improves Chain of Thought Reasoning in Language Models",
            "Self-consistency samples multiple chain-of-thought reasoning paths and selects the most consistent final answer via majority vote.",
            "Greedy decoding in chain-of-thought prompting is brittle because a single early reasoning error derails the final answer.",
            "Samples k diverse reasoning chains with temperature sampling from the LLM and aggregates final answers by majority voting.",
            "Evaluated on GSM8K, SVAMP, AQuA, StrategyQA, and ARC-challenge reasoning benchmarks.",
            "Boosted GSM8K accuracy by +17.9% and SVAMP by +11.0% over greedy chain-of-thought decoding on PaLM-540B.",
            "Multiplies inference cost and latency by the number of sampled reasoning paths k.",
        ),
    ),
    PaperRecord(
        id="2210.03629",
        title="ReAct: Synergizing Reasoning and Acting in Language Models",
        authors=["Shunyu Yao", "Jeffrey Zhao", "Dian Yu", "Nan Du"],
        categories=["cs.AI", "cs.CL"],
        primary_category="cs.AI",
        year=2022,
        arxiv_url="https://arxiv.org/abs/2210.03629",
        abstract=(
            "While large language models have demonstrated impressive capabilities in reasoning and "
            "decision making, these abilities have mostly been studied separately. We explore ReAct, "
            "where LLMs generate both reasoning traces and task-specific actions in an interleaved manner."
        ),
        full_text=_build_full_text(
            "ReAct: Synergizing Reasoning and Acting in Language Models",
            "ReAct interleaves verbal reasoning thoughts with external tool actions such as Wikipedia search to ground multi-hop decisions.",
            "Pure chain-of-thought reasoning cannot access external facts and hallucinates, while action-only agents lack high-level planning.",
            "Prompts the LLM to alternate Thought, Action (e.g., Search/Lookup), and Observation steps in a closed loop until emitting a final Answer.",
            "Evaluated on HotpotQA, FEVER fact verification, ALFWorld, and WebShop interactive environments.",
            "Reduced hallucination rates on HotpotQA and outperformed imitation/reinforcement baselines on ALFWorld by 34%.",
            "Context length grows with each action-observation step and performance degrades when external search returns noisy results.",
        ),
    ),
    PaperRecord(
        id="2305.10601",
        title="Tree of Thoughts: Deliberate Problem Solving with Large Language Models",
        authors=["Shunyu Yao", "Dian Yu", "Jeffrey Zhao", "Izhak Shafran"],
        categories=["cs.AI", "cs.LG"],
        primary_category="cs.AI",
        year=2023,
        arxiv_url="https://arxiv.org/abs/2305.10601",
        abstract=(
            "Language models are increasingly being deployed for general problem solving, but are still "
            "confined to token-level, left-to-right decision-making processes during inference. We introduce "
            "Tree of Thoughts (ToT), which allows LMs to explore multiple reasoning paths with lookahead and backtracking."
        ),
        full_text=_build_full_text(
            "Tree of Thoughts: Deliberate Problem Solving with Large Language Models",
            "Tree of Thoughts frames LLM reasoning as heuristic search (BFS/DFS) over coherent intermediate thought steps with self-evaluation.",
            "Left-to-right autoregressive generation cannot backtrack or compare alternative plans on combinatorial search problems.",
            "Decomposes problem solving into thought generation, state evaluation via LLM prompting, and tree search (BFS/DFS) with pruning.",
            "Evaluated on Game of 24, Creative Writing, and 5x5 Mini Crosswords.",
            "Solved 74% of Game of 24 tasks with GPT-4 compared to only 4% with standard chain-of-thought prompting.",
            "Requires many LLM calls per problem, making it expensive and slow for real-time interactive applications.",
        ),
    ),
]


def parse_arxiv_atom(xml_text: str, requested_id: str) -> PaperRecord:
    """Parse an arXiv Atom API response into a PaperRecord."""
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(xml_text)
    entry = root.find("atom:entry", ns)
    if entry is None:
        raise ValueError(f"No arXiv entry found for '{requested_id}'")

    entry_id = entry.findtext("atom:id", default="", namespaces=ns)
    if "arxiv.org/api/errors" in entry_id:
        message = entry.findtext("atom:summary", default="Invalid identifier", namespaces=ns)
        raise ValueError(f"arXiv could not find this paper: {message.strip()}")

    title_el = entry.find("atom:title", ns)
    summary_el = entry.find("atom:summary", ns)
    published_el = entry.find("atom:published", ns)
    if title_el is None or summary_el is None or not (title_el.text or "").strip():
        raise ValueError(f"Incomplete arXiv metadata for '{requested_id}'")

    title = re.sub(r"\s+", " ", (title_el.text or "").strip())
    abstract = re.sub(r"\s+", " ", (summary_el.text or "").strip())
    authors = [
        (a.findtext("atom:name", default="", namespaces=ns) or "").strip()
        for a in entry.findall("atom:author", ns)
    ]
    authors = [a for a in authors if a]
    categories = [c.attrib.get("term", "") for c in entry.findall("atom:category", ns)]
    categories = [c for c in categories if c]
    primary_el = entry.find("arxiv:primary_category", ns)
    primary_category = (
        primary_el.attrib.get("term", "")
        if primary_el is not None
        else (categories[0] if categories else "cs.AI")
    )
    year = 2024
    if published_el is not None and published_el.text:
        m = re.match(r"(\d{4})", published_el.text.strip())
        if m:
            year = int(m.group(1))

    clean_id = requested_id.strip()
    full_text = f"# {title}\n\n## Abstract\n{abstract}\n"
    return PaperRecord(
        id=clean_id,
        title=title,
        authors=authors or ["Unknown"],
        categories=categories or [primary_category],
        primary_category=primary_category,
        year=year,
        abstract=abstract,
        full_text=full_text,
        arxiv_url=f"https://arxiv.org/abs/{clean_id}",
    )


def fetch_arxiv_paper(arxiv_id: str, timeout: float = 10.0) -> PaperRecord:
    """Fetch paper metadata and abstract from the public arXiv Atom API."""
    clean_id = arxiv_id.strip().replace("arXiv:", "").replace("arxiv:", "")
    # New-style IDs (e.g. 1706.03762, 2312.10997v2) and legacy archive IDs (e.g. hep-th/9901001).
    if len(clean_id) > 64 or not re.fullmatch(
        r"(?:\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?", clean_id
    ):
        raise ValueError(
            "Invalid arXiv ID. Use a new-style ID such as 1706.03762 or a legacy ID such as hep-th/9901001."
        )
    resp = httpx.get(ARXIV_API_URL, params={"id_list": clean_id}, timeout=timeout)
    resp.raise_for_status()
    return parse_arxiv_atom(resp.text, clean_id)


def _find_data_file(filename: str, extra_subdirs: tuple[str, ...] = ()) -> Path | None:
    here = Path(__file__).resolve()
    backend_dir = here.parents[1]
    repo_root = here.parents[2]
    candidates = [
        here.parent / "data" / filename,
        backend_dir / "data" / filename,
        *(repo_root / sub / filename for sub in extra_subdirs),
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_seed_papers() -> list[PaperRecord]:
    """Load the merged corpus: curated classics + recent JSON subset + metadata CSV subset.

    Deduplicates by arXiv ID while preserving the 15 classic papers first so their
    hand-curated 5-section summaries appear at the top of the library. Falls back
    gracefully to ``SAMPLE_PAPERS`` if the external dataset files are missing.
    """
    records: list[PaperRecord] = list(SAMPLE_PAPERS)
    seen: set[str] = {p.id for p in records}

    json_path = _find_data_file("arxiv_papers.json")
    if json_path is not None:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        for item in raw:
            paper_id = str(item.get("id", "")).strip()
            title = " ".join(str(item.get("title", "")).split())
            abstract = " ".join(str(item.get("abstract", "")).split())
            if not paper_id or not title or not abstract or paper_id in seen:
                continue
            seen.add(paper_id)
            primary_cat = str(item.get("primary_category", "cs.AI")).strip()
            categories = [str(c).strip() for c in item.get("categories", [primary_cat]) if str(c).strip()]
            authors = [str(a).strip() for a in item.get("authors", []) if str(a).strip()] or ["Unknown"]
            full_text = str(item.get("full_text", "")).strip() or f"# {title}\n\n## Abstract\n{abstract}\n"
            records.append(
                PaperRecord(
                    id=paper_id,
                    title=title,
                    authors=authors,
                    categories=categories or [primary_cat],
                    primary_category=primary_cat,
                    year=int(item.get("year", 2026)),
                    abstract=abstract,
                    full_text=full_text,
                    arxiv_url=str(item.get("arxiv_url") or f"https://arxiv.org/abs/{paper_id}"),
                )
            )

    csv_path = _find_data_file("arxiv_metadata_subset.csv", extra_subdirs=("dataset",))
    if csv_path is not None:
        with csv_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                paper_id = (row.get("id") or "").strip()
                title = " ".join((row.get("title") or "").split())
                abstract = " ".join((row.get("abstract") or "").split())
                primary_cat = (row.get("primary_category") or "").strip()
                if not paper_id or not title or not abstract or not primary_cat or paper_id in seen:
                    continue
                try:
                    year = int((row.get("year") or "").strip())
                except ValueError:
                    year = 2024
                seen.add(paper_id)
                authors = [a.strip() for a in (row.get("authors") or "").split(";") if a.strip()] or ["Unknown"]
                categories = (row.get("categories") or primary_cat).split()
                records.append(
                    PaperRecord(
                        id=paper_id,
                        title=title,
                        authors=authors,
                        categories=categories or [primary_cat],
                        primary_category=primary_cat,
                        year=year,
                        abstract=abstract,
                        full_text=f"# {title}\n\n## Abstract\n{abstract}\n",
                        arxiv_url=(row.get("arxiv_url") or "").strip() or f"https://arxiv.org/abs/{paper_id}",
                    )
                )

    return records
