# Margin — AI Research Paper Assistant

**Data Science Lab (CSL-487) · BS(CS)-6A · Fall 2026**
Hassan Abbas Kazmi (02-134251-076, Group Leader) · Preety Virumal (02-134241-091) · Zunair Sohail (02-134251-097)

Margin is a research-paper assistant for arXiv papers. It turns a small library of papers into
structured five-part notes, answers questions with citations that stay grounded in the retrieved
passage, recommends related papers, visualises a topic map of the collection, predicts a paper's
primary arXiv category, and lets you import more papers by arXiv ID or by uploading a file.

The interface is a custom "doodle/sketchbook" design system (cream paper, ink borders, tape,
sticky notes, self-hosted hand-lettered fonts). The backend is FastAPI; the frontend is Next.js
(App Router) with React 19.

| | |
|---|---|
| Backend | Python 3.10+ (tested on 3.11), FastAPI, scikit-learn, pypdf, httpx |
| Frontend | Next.js 16.5, React 19.3, TypeScript |
| Dataset | 600 real arXiv metadata records (`dataset/arxiv_metadata_subset.csv`) |
| Answering | OpenRouter free models (when a key is set) with a deterministic extractive fallback |
| Tests | 86 backend tests (pytest) · 2 frontend unit tests · typecheck · production build |
| Report | [`report.pdf`](report.pdf) (source: [`report.html`](report.html)) |

> **Deployment status.** The application runs and is verified locally. A public URL has **not**
> been deployed yet because no Render/Vercel account credentials were available in the project
> environment; see [Deployment](#deployment) for the one-time steps. Do not assume a live URL.

---

## Features

- **Library** — browse the 15-paper seed library, search by title, topic or author (title, abstract
  and author fields), filter by subject, and see KPI cards (papers, average abstract length,
  classifier accuracy, macro-F1).
- **Reader** — read a structured summary with five sections (Problem, Method, Dataset & Evaluation,
  Key Results, Limitations), a metadata header, and related papers ranked by TF-IDF similarity.
- **Grounded Q&A** — ask a question about the selected paper. Hybrid retrieval (vector + BM25 fused
  with reciprocal-rank fusion) selects passages; answers carry numbered citations and expandable
  source excerpts. With `OPENROUTER_API_KEY` set and `ANSWERER=auto`, OpenRouter free models write
  the answer from the retrieved passages; if the API is missing, rate-limited or fails, the
  deterministic extractive answerer produces a cited answer instead. The response `meta` field
  reports `provider`, `model`, `fallback` and `warning`.
- **Insights** — collection EDA (subject mix, papers per year, frequent terms), a TF-IDF + K-Means
  topic map drawn on SVG, and clustering silhouette.
- **Add Paper** — import by arXiv ID (fetches title, abstract and metadata from the arXiv Atom API and
  indexes the abstract) or upload `.pdf`, `.md`, `.html`, `.txt` files (parsed server-side and
  chunked section-aware).
- **Classify** — paste a title and abstract; a TF-IDF (1–2 grams) + balanced logistic-regression
  classifier trained on the 600-paper metadata subset predicts the primary arXiv category among
  `cs.AI`, `cs.CL`, `cs.CV`, `cs.IR`, `cs.LG` and shows the probability score for each class.
- **Accessibility & responsiveness** — semantic landmarks, skip link, visible focus rings, keyboard
  operation, ARIA labels/live regions, `prefers-reduced-motion` support, and verified layouts at
  1440 px and 375 px with no horizontal overflow.

## Repository structure

```
.
├── backend/                     FastAPI application
│   ├── app/
│   │   ├── main.py              API routes, validation, error envelope
│   │   ├── answer.py            OpenRouter answerer + extractive fallback
│   │   ├── dataset.py           loads the 600-record metadata CSV, trains classifier once
│   │   ├── classifier.py        TF-IDF + logistic regression, 5-fold CV
│   │   ├── analytics.py         EDA, clustering, summaries, related papers
│   │   ├── embeddings.py        deterministic 512-d hashing embedder
│   │   ├── store.py             in-memory vector store + BM25 + hybrid RRF search
│   │   ├── chunking.py          word/sentence/section-aware chunkers
│   │   ├── loaders.py           PDF/text/HTML/Markdown loaders
│   │   ├── papers_data.py       15 curated seed papers, arXiv Atom fetcher
│   │   ├── settings.py          environment configuration
│   │   └── logging_setup.py     request IDs and logging
│   ├── tests/                   86 pytest tests
│   ├── Dockerfile
│   ├── requirements.txt         runtime dependencies
│   ├── requirements-dev.txt     runtime + pytest + ruff
│   └── .env.example             configuration template (no key)
├── frontend/                    Next.js App Router UI
│   ├── app/page.tsx             Library, Reader, Insights, Add Paper, Classify
│   ├── app/globals.css          Margin design system
│   ├── app/layout.tsx           fonts, metadata, skip link
│   ├── app/components/          icons and doodles
│   ├── lib/api.ts               typed API client
│   ├── lib/categories.ts        category labels/colours
│   ├── DESIGN.md                design-system notes
│   └── Dockerfile
├── dataset/
│   ├── arxiv_metadata_subset.csv    600 real arXiv records, 15 columns
│   ├── arxiv_metadata_subset.meta.json  provenance + SHA-256
│   └── README.md               datasheet: source, sampling, columns, limitations
├── notebooks/
│   ├── 01_dataset_and_eda.ipynb            executed EDA
│   ├── 02_classification_and_clustering.ipynb  executed models + clustering
│   └── 03_rag_evaluation.ipynb             executed retrieval/QA/summary evaluation
├── scripts/
│   ├── collect_dataset.py       reproducible arXiv API collector
│   ├── evaluate_all.py          full evaluation pipeline → results/
│   ├── eval_qa.py               30 hand-built QA pairs with gold facts
│   └── evaluate_pipeline.py     original small smoke evaluation (superseded)
├── results/                     evaluation.json, CSVs, figures/
├── images/                      screenshots + copies of analysis figures
├── report.pdf / report.html     14-section final report
├── render.yaml                  Render blueprint for the backend
├── docker-compose.yml           local API + web containers
├── requirements.txt             root entry point → backend/requirements.txt
├── requirements-analysis.txt    analysis/notebook dependencies
├── RUNAPP.bat                   one-click Windows launcher (installs dependencies on first run)
└── LICENSE                      MIT (from the starter template)
```

The guidelines' suggested structure mentions `src/` and `models/`. Here the application code lives
in `backend/app/` and `frontend/`, there are no separately persisted model files (the classifier is
retrained in memory at API start-up), and data/notebooks/images follow the suggested names
(`dataset/`, `notebooks/`, `images/`). `scripts/` holds collection and evaluation code.

## Quick start (local)

Requirements: Python 3.10+ (3.11 tested), Node 22+ and npm, a modern browser.

### 1. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env      # optional: add OPENROUTER_API_KEY
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

The API is at `http://localhost:8000` (interactive docs at `/docs`). Without a `.env` file it uses
extractive answers and needs no network access. The 15 seed papers and the 600-record classifier
dataset are loaded automatically.

### 2. Frontend

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://localhost:3000`. The browser talks to `NEXT_PUBLIC_API_URL` (default
`http://localhost:8000`). On Windows, double-click `RUNAPP.bat` in the repository root: on the
first run it creates `backend/.venv`, installs the backend requirements (including the test tools)
with `pip`, installs the frontend dependencies with `npm ci`, and then opens both servers in
separate windows. Later runs
start immediately. On macOS/Linux, `bash scripts/setup-dev.sh` performs the same one-time install.

### 3. Docker (optional)

```powershell
docker compose up --build
```

The backend image bundles `dataset/arxiv_metadata_subset.csv`; the frontend build takes
`NEXT_PUBLIC_API_URL` as a build argument. Copy `.env.example` values into the environment / a
local `.env` if you want OpenRouter answers in Docker.

## Configuration

All settings are environment variables (or `backend/.env`). Never commit a real `.env`.

| Variable | Default | Purpose |
|---|---|---|
| `ANSWERER` | `auto` | `auto` (OpenRouter if key present, else extractive), `extractive`, or `openrouter` (require API) |
| `OPENROUTER_API_KEY` | empty | Free key from <https://openrouter.ai/keys> |
| `OPENROUTER_MODEL` | `google/gemma-4-31b-it:free` | Primary free model |
| `OPENROUTER_FALLBACK_MODELS` | `z-ai/glm-5.3:free,google/gemma-4-26b-a4b-it:free,nvidia/nemotron-3-ultra-550b-a55b:free` | Tried in order on 429/5xx/timeouts |
| `OPENROUTER_TIMEOUT` | `45` | Per-request timeout (seconds) |
| `CLASSIFIER_DATASET` | auto-detect | Optional path to another metadata CSV; falls back to indexed papers if missing |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated allowed origins |
| `EMBEDDER` | `hashing` | `hashing` (offline) or `voyage` when `VOYAGE_API_KEY` is set |
| `CHUNKER` | `words` | `words`, `sentences` or `sections`; sizes configurable (`CHUNK_SIZE`, `CHUNK_OVERLAP`) |

The app raises a clear error if `ANSWERER=openrouter` without a key. With `auto`, transient
OpenRouter failures never break Q&A: the extractive fallback answers with citations and `meta`
reports `fallback: true` and a warning. Free models are rate-limited; retries may take a few
seconds.

## Dataset

`dataset/arxiv_metadata_subset.csv` contains **600 genuine arXiv metadata records** (15 columns)
collected on 22 December 2026 from the public arXiv Atom API by `scripts/collect_dataset.py`:
5 primary categories (`cs.AI`, `cs.CL`, `cs.CV`, `cs.IR`, `cs.LG`) × 4 years (2019, 2021, 2023,
2025) × 30 papers, with 30 records per cell. Only papers whose primary category matched the queried
category were kept. SHA-256:
`083e0701f5cb2304120e54480a9f5d7b1e44d7507aa644cda32482b11f75c57b`.

- **Features:** title, abstract, authors, categories, primary category, dates, year, arXiv URL and
  optional comments/journal reference/DOI; derived word counts and abstract length stats.
- **Target:** `primary_category` (5 classes, balanced 120 each).
- **Quality:** no missing required fields, no duplicate IDs or duplicate titles; optional fields are
  sparse as expected (comments 256 missing, journal_ref 544, doi 516); mean abstract 173.6 words
  (range 40–297); 104,186 abstract words; 8,171 content-token vocabulary.
- **Reproduce:** `backend/.venv\Scripts\python.exe scripts/collect_dataset.py` (the collector
  waits 3.2 s between API calls; do not re-run repeatedly). See [`dataset/README.md`](dataset/README.md).

**Two corpora, on purpose.** The 600-record metadata subset trains/evaluates the classifier, EDA
and clustering. The RAG library is a separate **15-paper curated corpus** (`backend/app/papers_data.py`)
whose section texts were written for this project from the papers' abstracts/known content rather
than parsed from downloaded PDFs. Newly imported arXiv papers only index their fetched abstract;
uploaded PDFs are parsed at runtime. This distinction is stated again in the report.

## Methodology in brief

1. **Data collection & cleaning** — arXiv API queries per category-year window, primary-category
   filter, de-duplication, whitespace normalisation, length checks, provenance checksum.
2. **EDA** — class/year balance, abstract length distributions, vocabulary, top TF-IDF terms per
   category (notebook 01).
3. **Classification** — TF-IDF (1–2 grams, 5,000 features, English stop words) with logistic
   regression (deployed in the API), compared against Linear SVM, Multinomial NB, title-only
   TF-IDF and 512-d hashing-embedding logistic regression, all under stratified 5-fold CV with all
   preprocessing inside the folds (notebook 02, `scripts/evaluate_all.py`).
4. **Clustering** — TF-IDF (1,000 features) + K-Means (k = 5); silhouette, ARI, NMI (notebook 02).
5. **Retrieval + RAG** — 15-paper corpus chunked into 120-word passages with 20-word overlap,
   embedded with a deterministic 512-d hashing embedder, indexed with BM25 and hybrid RRF. Thirty
   hand-built QA pairs across all 15 papers evaluate retrieval (vector, keyword, hybrid in top-5)
   and extractive grounded QA (citation validity, key-fact coverage) (notebook 03).
6. **Summaries** — completeness of the five fields and ROUGE-1/ROUGE-L overlap with abstracts
   (a weak lexical sanity check, not a faithfulness metric).

## Results (genuine, from `results/evaluation.json`)

### Classification — 600 papers, stratified 5-fold CV (seed 42)

| Model | Accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|
| TF-IDF + Linear SVM | **0.7700** | **0.7710** | 0.7710 |
| TF-IDF + Multinomial NB | 0.7583 | 0.7575 | 0.7575 |
| TF-IDF + Logistic Regression (API model) | 0.7567 | 0.7591 | 0.7591 |
| Hashing embeddings (512-d) + Logistic Regression | 0.6167 | 0.6177 | 0.6177 |
| Title-only TF-IDF + Logistic Regression | 0.5967 | 0.5969 | 0.5969 |

Out-of-fold per-class F1 for Linear SVM: cs.CV 0.863, cs.IR 0.838, cs.LG 0.727, cs.AI 0.722,
cs.CL 0.705. 80/20 hold-out for the API's logistic regression: accuracy 0.725, macro-F1 0.725
(480 train / 120 test). Chance level is 20% due to the balanced design.

### Clustering — TF-IDF + K-Means (k = 5)

Silhouette 0.0112, ARI 0.1584, NMI 0.2332. Alignment with official categories is weak; the topic
map is an exploratory navigation aid, not a validated taxonomy.

### Retrieval ablation — 30 QA pairs, 15-paper corpus, top-5 unique papers

| Mode | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---:|---:|---:|---:|
| Keyword (BM25) | 0.9667 | 0.9667 | 1.0000 | 0.9750 |
| Hybrid (RRF) — used by "Ask the paper" | 0.8667 | 0.9667 | 0.9667 | 0.9056 |
| Vector (512-d hashing) | 0.8333 | 0.9000 | 0.9333 | 0.8733 |

### Extractive grounded QA — 30 questions

| Setting | Valid citations | Full key-fact match | Avg. fact coverage | Gold-paper-only citations |
|---|---:|---:|---:|---:|
| Scoped to asked paper (in-app `/ask` behaviour) | 30/30 (100%) | 28/30 (93.3%) | 0.9333 | 100% |
| Unscoped across all 15 papers | 30/30 (100%) | 25/30 (83.3%) | 0.8333 | 56.7% |

The two scoped misses are extractive-selection/wording issues (HyDE limitation not ranked; UMAP
answer says "fuzzy simplicial sets" instead of the expected phrase), not fabricated citations.

### Structured summaries — 15 papers

15/15 summaries have all five fields; average length 80.1 words (method 19.3, dataset 12.8,
problem 16.8, results 16.0, limitations 15.3). ROUGE-1 F1 vs abstract 0.1429, ROUGE-L F1 0.0911,
ROUGE-1 precision 0.1033 / recall 0.2371 — low because cards are rewritten facts, so this is only a
lexical check. No BERTScore, human faithfulness rubric or with-vs-without-retrieval LLM baseline
was completed; see the report.

### Not measured (honest gaps)

- Public deployment URL (not deployed yet).
- LLM (OpenRouter) answer quality metrics at scale: free models returned frequent HTTP 429 rate
  limits; the LLM path was verified working once (model `nvidia/nemotron-3-ultra-550b-a55b:free`
  answered a grounded, cited RAG question) and is covered by unit tests with mocked responses.
- BERTScore / human evaluation of summaries and answers.
- Phase-2 idea-discussion evidence and an exact per-member contribution split are not recorded in
  the repository.

## Reproduce the evaluation and notebooks

```powershell
# from the repository root, using the backend venv
backend\.venv\Scripts\python.exe -m pip install -r requirements-analysis.txt
backend\.venv\Scripts\python.exe scripts\evaluate_all.py   # ~40 s, writes results/
```

`evaluate_all.py` regenerates `results/evaluation.json`, the CSV tables and `results/figures/*.png`.
The notebooks are already executed and stored with outputs; to re-run:

```powershell
backend\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\01_dataset_and_eda.ipynb
backend\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\02_classification_and_clustering.ipynb
backend\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\03_rag_evaluation.ipynb
```

## API reference

Base URL `http://localhost:8000`. Errors use `{"error": {"code", "message"}}` with appropriate HTTP
status (404 unknown paper/document/route, 415 unsupported file type, 422 validation, 502 upstream
arXiv failure, 500 unexpected). Request IDs are returned in the `X-Request-ID` header.

| Method | Path | Description |
|---|---|---|
| GET | `/health` | `{status, chunks, documents}` |
| GET | `/papers` | Library papers, EDA, silhouette, `classifier_metrics`, `classifier_source` |
| POST | `/papers/upload` | Multipart: `file` (`.pdf/.md/.html/.txt`) or `arxiv_id`; optional title/category |
| GET | `/papers/{id}/summary` | Five-field structured summary |
| GET | `/papers/{id}/related?k=4` | Related papers by TF-IDF similarity |
| POST | `/papers/{id}/ask` | `{question, k?, mode?}` → grounded answer, citations, sources, `meta` |
| POST | `/predict-category` | `{title, abstract}` → predicted category, confidence, five scores |
| POST | `/ingest` | `{doc_id, text, title?}` for generic documents |
| POST | `/ingest/file` | Multipart upload for generic documents |
| POST | `/query` | `{question, k?, mode?, doc_ids?, title_contains?}` across the store |
| DELETE | `/documents/{doc_id}` | Remove an indexed document |

Example:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/predict-category `
  -ContentType "application/json" `
  -Body '{"title":"Tree of Thoughts for planning","abstract":"We explore multiple reasoning paths with lookahead and backtracking for language models."}'
```

Invalid input is rejected with 422: empty or whitespace-only questions/titles/abstracts, missing
fields, wrong types, invalid `mode`, `k` outside 1–20, unsupported file extensions, unreadable PDFs
and malformed arXiv IDs (now validated before any network call). Verified examples are in the
report.

## Testing and quality gates

```powershell
cd backend
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest -q          # 86 passed

cd ..\frontend
npm run typecheck
npm test                                               # 2 passed
npm run build                                          # production build passes
```

Frontend behaviour was additionally checked in headless Microsoft Edge (CDP) at 1440×1000 and
375×812 across all five views: no horizontal overflow (`scrollWidth == innerWidth`), no console or
page errors, and screenshots saved in `images/`. Backend tests force `ANSWERER=extractive` for
deterministic offline runs even if `backend/.env` contains a real key.

## Deployment

The repository is **ready** for deployment but not yet publicly deployed. Recommended split
(free tiers): backend on Render, frontend on Vercel.

1. **Backend → Render**
   - Push the repository to GitHub (make sure `backend/.env` is not committed; it is git-ignored).
   - In Render: *New → Blueprint*, pick the repository. `render.yaml` defines a Python web service
     (`margin-api`) with build `pip install -r backend/requirements.txt` and start
     `cd backend && uvicorn app.main:app --host 0.0.0.0 --port $PORT`, health check `/health`.
   - Set `OPENROUTER_API_KEY` (secret, `sync: false`) and `CORS_ORIGINS` to your Vercel URL (e.g.
     `https://margin.vercel.app`). `CLASSIFIER_DATASET` is auto-detected from the repo checkout.
   - Note the service URL, e.g. `https://margin-api.onrender.com`.
2. **Frontend → Vercel**
   - Import the same repository, set **Root Directory** to `frontend`.
   - Environment variable `NEXT_PUBLIC_API_URL` = the Render URL above (set for Production; it is
     baked in at build time).
   - Deploy and verify `/` loads the library and `/health` on the API returns `status: ok`.
3. **Final smoke test on the public URL** — open it in a private browser window, run the main
   workflow (search → open reader → ask question → insights → classify → add paper), and test one
   invalid input.
4. **Alternative** — any Docker host can run `docker compose up --build` with
   `NEXT_PUBLIC_API_URL`, `CORS_ORIGINS` and optional OpenRouter variables set.

Until those steps are done, the compliance report marks public deployment as **Not met (pending
credentials)** rather than claiming a URL.

## Limitations and honest deviations

- **Scale of the dataset:** 600 metadata records (guidelines target 500+; met) but below the
  proposal's 20,000-paper plan and far below full arXiv (~2.5M). The sample is balanced by design
  (120 per category, 150 per year across four years, five CS categories), so metrics are not
  estimates of production arXiv performance.
- **RAG corpus:** 15 curated papers with project-written section text, not PDF-extracted full text;
  imported arXiv papers index only abstracts. Only a 15-paper, 30-question internal evaluation
  exists; no external benchmark.
- **Retrieval:** deterministic hashing embeddings (not the proposal's sentence-transformers/pgvector
  stack); in-memory storage resets on restart. BM25 beat hybrid retrieval on this tiny corpus.
- **LLM answers:** OpenRouter free-tier rate limits prevented a stable large-scale LLM evaluation;
  no LLM-vs-no-retrieval quantitative baseline. Extractive fallback is measured instead.
- **Embeddings/LLM calls** require network only for arXiv import and optional OpenRouter answers;
  everything else runs offline.
- **Team/proposal items not verifiable from the repo:** Phase-2 idea discussion evidence and exact
  individual contribution split are group-maintained and not reconstructed here.
- **License:** `LICENSE` (MIT) comes from the original starter template; review before public
  distribution.

## Team

- **Hassan Abbas Kazmi** (02-134251-076) — Group Leader
- **Preety Virumal** (02-134241-091) — Member
- **Zunair Sohail** (02-134251-097) — Member

Course instructors: Miss Zahida Naz, Kubra Bashir · BS(CS)-6A · Fall 2026.
Exact individual contribution split is not recorded in the repository; the project is a shared
group submission.

## Acknowledgements & references

- arXiv API and the Cornell University arXiv metadata dataset (CC0).
- The 15 seed papers cited in `backend/app/papers_data.py` and in the report references.
- FastAPI, Next.js, React, scikit-learn, pandas, matplotlib and OpenRouter.
- Design system documented in [`frontend/DESIGN.md`](frontend/DESIGN.md).

Full discussion, literature review, compliance matrix and references: [`report.pdf`](report.pdf).
