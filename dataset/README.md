# Dataset — arXiv metadata subset

`arxiv_metadata_subset.csv` is the genuine dataset used for EDA, category classification and
topic clustering in this project. It contains **600 arXiv paper records** (one row per paper) and
**15 columns**, collected on **22 December 2026 (UTC)** from the public arXiv API.

| Item | Details |
|---|---|
| Source | arXiv public Atom API, `https://export.arxiv.org/api/query` |
| Underlying dataset | Cornell University arXiv metadata snapshot, published on Kaggle under CC0: <https://www.kaggle.com/datasets/Cornell-University/arxiv> |
| Records | 600 papers (balanced: 120 per primary category, 150 per year) |
| Categories | `cs.AI`, `cs.CL`, `cs.CV`, `cs.IR`, `cs.LG` (only papers whose **primary** category is the queried category) |
| Years | 2019, 2021, 2023, 2025 (30 records per category-year cell) |
| Collection script | [`scripts/collect_dataset.py`](../scripts/collect_dataset.py) |
| SHA-256 | `083e0701f5cb2304120e54480a9f5d7b1e44d7507aa644cda32482b11f75c57b` |
| License | Metadata is CC0 public domain (arXiv terms of use apply to the API; see arXiv API user manual) |

## Sampling method

For each of the 5 categories × 4 year windows, the collector queries
`cat:<category> AND submittedDate:[<year>01010000 TO <year>12312359]`, sorted by submission date
descending, and keeps the first 30 papers whose **primary** category equals the queried category.
Pages of 150 results are requested until 30 primary-category records are found, because listing
queries also return cross-listed papers. Requests are spaced 3.2 seconds apart to respect arXiv's
API usage policy. Records are de-duplicated by arXiv ID.

## Columns

| Column | Type | Description |
|---|---|---|
| `id` | string | arXiv identifier without version suffix (e.g. `1912.13490`) |
| `title` | string | Paper title (whitespace normalised) |
| `authors` | string | Semicolon-separated author names |
| `primary_category` | string | Primary arXiv category — **target variable** for classification |
| `categories` | string | Space-separated list of all arXiv categories on the paper |
| `published` | string | ISO-8601 first-submission timestamp |
| `updated` | string | ISO-8601 last-update timestamp |
| `year` | integer | Submission year (2019, 2021, 2023 or 2025) |
| `abstract` | string | Paper abstract (whitespace normalised) |
| `abstract_words` | integer | Derived: number of whitespace-separated words in the abstract |
| `title_words` | integer | Derived: number of whitespace-separated words in the title |
| `comments` | string | arXiv comments field when present (256 missing) |
| `journal_ref` | string | Journal reference when present (544 missing) |
| `doi` | string | DOI when present (516 missing) |
| `arxiv_url` | string | Abstract page URL, `https://arxiv.org/abs/<id>` |

`arxiv_metadata_subset.meta.json` stores the collection timestamp, counts, sampling rule and
SHA-256 digest produced by the collector.

## Quality summary (computed in `scripts/evaluate_all.py`)

- No missing values in any required field; optional fields `comments`, `journal_ref` and `doi`
  are missing for 256, 544 and 516 records respectively.
- No duplicate arXiv IDs and no duplicate titles.
- 360 of 600 papers carry more than one arXiv category (multi-label `categories`); the classifier
  target is the first / primary category.
- Abstract length: mean 173.6 words, median 173.5, range 40–297; 104,186 abstract words in total.
- Content vocabulary: 8,171 lower-cased tokens (≥ 3 letters, English stop words removed).
- Mean authors per paper: 4.96.

## Intended use and limitations

- Train/evaluate the primary-category classifier (`TF-IDF + classic ML`; logistic regression is
  used inside the API, Linear SVM is the best model in evaluation).
- Exploratory data analysis of category mix, abstract length, vocabulary and per-category terms.
- Clustering experiments (TF-IDF + K-Means; weak alignment with categories, reported honestly).

Limitations:

1. 600 records is a balanced classroom-scale subset, not the ~20,000-paper subset planned in the
   proposal and far smaller than the full arXiv snapshot (~2.5 million records).
2. The sample is balanced by category and restricted to four year windows and five computer-science
   categories, so class priors and yearly trends are not representative of arXiv as a whole.
3. Only metadata and abstracts are included. Full-text RAG in the app runs on a separate 15-paper
   curated corpus (`backend/app/papers_data.py`), and uploaded PDFs are parsed at runtime.
4. Author names are public bibliographic metadata only; no personal or confidential data is collected.
