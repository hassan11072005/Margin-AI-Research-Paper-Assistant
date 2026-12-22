"""Hand-built evaluation questions for the 15-paper full-text corpus.

Each item has a question, the arXiv ID of the gold paper, and `facts`: a list of
fact groups.  A group counts as found when any of its alternative strings appears
in the answer (case-insensitive).  Keeping alternatives makes the check robust to
legitimate wording differences ("WMT 2014" vs "WMT14", "MLM" vs "masked language
modeling").
"""

from __future__ import annotations

QA_PAIRS: list[dict[str, object]] = [
    {
        "id": "Q01",
        "paper_id": "1706.03762",
        "question": "Which translation benchmarks were used to evaluate the Transformer?",
        "facts": [["wmt 2014", "wmt14"], ["english-to-french", "en-fr"]],
    },
    {
        "id": "Q02",
        "paper_id": "1706.03762",
        "question": "What is a limitation of self-attention in the Transformer?",
        "facts": [["quadratic"]],
    },
    {
        "id": "Q03",
        "paper_id": "1810.04805",
        "question": "Which pre-training objectives does BERT use?",
        "facts": [["masked language modeling", "mlm"], ["next sentence prediction", "nsp"]],
    },
    {
        "id": "Q04",
        "paper_id": "1810.04805",
        "question": "What downstream benchmarks was BERT evaluated on?",
        "facts": [["glue"], ["squad"]],
    },
    {
        "id": "Q05",
        "paper_id": "2005.11401",
        "question": "What retriever and generator does RAG combine?",
        "facts": [["dense passage retriever", "dpr"], ["bart-large", "bart"]],
    },
    {
        "id": "Q06",
        "paper_id": "2005.11401",
        "question": "Which datasets was RAG evaluated on?",
        "facts": [["natural questions"], ["triviaqa"], ["fever"]],
    },
    {
        "id": "Q07",
        "paper_id": "2004.04906",
        "question": "How does DPR train its question and passage encoders?",
        "facts": [["bert"], ["contrastive"]],
    },
    {
        "id": "Q08",
        "paper_id": "2004.04906",
        "question": "By how much does DPR outperform BM25 on top-20 retrieval accuracy?",
        "facts": [["9%"], ["19%"]],
    },
    {
        "id": "Q09",
        "paper_id": "2004.12832",
        "question": "How does ColBERT compute query-document similarity?",
        "facts": [["maxsim", "maximum cosine similarities"]],
    },
    {
        "id": "Q10",
        "paper_id": "2004.12832",
        "question": "On which datasets was ColBERT evaluated?",
        "facts": [["ms marco"], ["trec car"]],
    },
    {
        "id": "Q11",
        "paper_id": "2212.10496",
        "question": "How does HyDE perform zero-shot dense retrieval?",
        "facts": [["hypothetical"], ["llm", "language model"]],
    },
    {
        "id": "Q12",
        "paper_id": "2212.10496",
        "question": "What is a limitation of HyDE?",
        "facts": [["latency"]],
    },
    {
        "id": "Q13",
        "paper_id": "1512.03385",
        "question": "How do ResNet skip connections address the degradation problem?",
        "facts": [["skip connections", "skip connection"]],
    },
    {
        "id": "Q14",
        "paper_id": "1512.03385",
        "question": "What top-5 error did the 152-layer ResNet achieve on ImageNet?",
        "facts": [["3.57%"]],
    },
    {
        "id": "Q15",
        "paper_id": "2010.11929",
        "question": "What patch size does the Vision Transformer use?",
        "facts": [["16x16", "16×16"]],
    },
    {
        "id": "Q16",
        "paper_id": "2010.11929",
        "question": "Why does ViT underperform ResNets when trained from scratch on ImageNet-1k?",
        "facts": [["inductive bias"]],
    },
    {
        "id": "Q17",
        "paper_id": "2103.00020",
        "question": "What contrastive objective does CLIP use to train its image and text encoders?",
        "facts": [["infonce", "contrastive"]],
    },
    {
        "id": "Q18",
        "paper_id": "2103.00020",
        "question": "What ImageNet accuracy did CLIP reach zero-shot?",
        "facts": [["76.2%", "76.2"]],
    },
    {
        "id": "Q19",
        "paper_id": "2106.09685",
        "question": "How does LoRA reduce trainable parameters during fine-tuning?",
        "facts": [["low-rank", "rank decomposition", "b*a"]],
    },
    {
        "id": "Q20",
        "paper_id": "2106.09685",
        "question": "What reduction in trainable parameters and GPU memory does LoRA achieve on GPT-3?",
        "facts": [["10,000x", "10000x", "10,000"], ["3x", "3×"]],
    },
    {
        "id": "Q21",
        "paper_id": "2302.13971",
        "question": "What training data was LLaMA trained on?",
        "facts": [["public corpora", "commoncrawl", "public"]],
    },
    {
        "id": "Q22",
        "paper_id": "2302.13971",
        "question": "How does LLaMA-13B compare with GPT-3 on reasoning benchmarks?",
        "facts": [["outperformed"]],
    },
    {
        "id": "Q23",
        "paper_id": "1802.03426",
        "question": "How does UMAP construct its low-dimensional embedding?",
        "facts": [["k-nearest neighbor", "nearest neighbor graph", "fuzzy set"]],
    },
    {
        "id": "Q24",
        "paper_id": "1802.03426",
        "question": "What datasets were used to evaluate UMAP?",
        "facts": [["mnist"], ["fashion-mnist", "coil-20", "rna-seq", "single-cell"]],
    },
    {
        "id": "Q25",
        "paper_id": "2203.11171",
        "question": "How are final answers aggregated in self-consistency decoding?",
        "facts": [["majority voting", "majority vote", "majority"]],
    },
    {
        "id": "Q26",
        "paper_id": "2203.11171",
        "question": "How much did self-consistency boost GSM8K accuracy over greedy decoding?",
        "facts": [["17.9%", "17.9"]],
    },
    {
        "id": "Q27",
        "paper_id": "2210.03629",
        "question": "What steps does ReAct interleave between thoughts and observations?",
        "facts": [["action"]],
    },
    {
        "id": "Q28",
        "paper_id": "2210.03629",
        "question": "On which benchmarks was ReAct evaluated?",
        "facts": [["hotpotqa"], ["fever"], ["alfworld", "webshop"]],
    },
    {
        "id": "Q29",
        "paper_id": "2305.10601",
        "question": "What problem does Tree of Thoughts solve compared with left-to-right generation?",
        "facts": [["backtrack", "backtracking"], ["alternative plans", "combinatorial"]],
    },
    {
        "id": "Q30",
        "paper_id": "2305.10601",
        "question": "What percentage of Game of 24 tasks did Tree of Thoughts solve with GPT-4?",
        "facts": [["74%"]],
    },
]
