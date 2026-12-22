"use client";

import { useEffect, useRef, useState, type CSSProperties } from "react";
import {
  askPaper,
  fetchPapers,
  fetchPaperSummary,
  fetchRelatedPapers,
  predictCategory,
  splitCitations,
  uploadArxivId,
  uploadPaperFile,
  type CategoryPredictionResponse,
  type PaperItem,
  type PapersResponse,
  type QueryResponse,
  type RelatedPaper,
  type StructuredSummary,
} from "@/lib/api";
import { formatAuthors, getCategoryMeta } from "@/lib/categories";
import { HeroDoodle } from "./components/doodles";
import { Icon, type IconName } from "./components/icons";

type Tab = "library" | "reader" | "insights" | "add" | "classify";
type AddMode = "arxiv" | "file";
type Notice = { kind: "info" | "success" | "error"; text: string } | null;

const NAV_ITEMS: Array<{ key: Tab; label: string; shortLabel: string; icon: IconName }> = [
  { key: "library", label: "Library", shortLabel: "Library", icon: "library" },
  { key: "reader", label: "Reader", shortLabel: "Reader", icon: "reader" },
  { key: "insights", label: "Insights", shortLabel: "Insights", icon: "insights" },
  { key: "add", label: "Add Paper", shortLabel: "Add", icon: "add" },
  { key: "classify", label: "Classify", shortLabel: "Classify", icon: "classify" },
];

const SUMMARY_SECTIONS: Array<{
  key: keyof Omit<StructuredSummary, "paper_id" | "title">;
  label: string;
  kicker: string;
  icon: IconName;
  tone: string;
}> = [
  { key: "problem", label: "Problem", kicker: "The gap", icon: "compass", tone: "coral" },
  { key: "method", label: "Method", kicker: "The approach", icon: "route", tone: "sky" },
  { key: "dataset", label: "Dataset & Evaluation", kicker: "The evidence", icon: "database", tone: "mint" },
  { key: "results", label: "Key Results", kicker: "The payoff", icon: "trend", tone: "yellow" },
  { key: "limitations", label: "Limitations", kicker: "The fine print", icon: "shield", tone: "lavender" },
];

const QUICK_QUESTIONS = [
  { label: "What problem does it solve?", prompt: "What problem does this paper solve?" },
  { label: "Which dataset was used?", prompt: "What dataset was used?" },
  { label: "What are the main results?", prompt: "What are the main results?" },
  { label: "What are the limitations?", prompt: "What are the limitations?" },
];

const CLASSIFY_PRESETS = [
  {
    label: "Vision example",
    title: "Self-Supervised Learning for Medical Image Segmentation",
    abstract:
      "We propose a convolutional and vision transformer encoder trained with contrastive masking on chest X-ray and MRI scans to improve tumor segmentation accuracy with limited labels.",
  },
  {
    label: "Search example",
    title: "Hybrid Sparse and Dense Passage Retrieval for Legal Search",
    abstract:
      "We combine BM25 lexical matching with dual-encoder dense embeddings and reciprocal rank fusion to improve recall and MRR@10 on long legal document collections.",
  },
  {
    label: "Reasoning example",
    title: "Planning with Tool-Augmented Language Model Agents",
    abstract:
      "We introduce an agent framework that interleaves step-by-step reasoning traces with external calculator and web lookup actions to reduce errors in multi-step tasks.",
  },
];

const UPLOAD_CATEGORIES = ["cs.AI", "cs.CL", "cs.CV", "cs.LG", "cs.IR"];
const PAGE_SIZE = 20;

function rot(deg: number): CSSProperties {
  return { "--rot": `${deg}deg` } as CSSProperties;
}

function stagger(index: number): CSSProperties {
  return { "--i": index } as CSSProperties;
}

function catVar(color: string): CSSProperties {
  return { "--cat-color": color } as CSSProperties;
}

function cleanExcerpt(text: string): string {
  return text
    .replace(/\*\*|__|`/g, "")
    .replace(/#{1,6}\s*/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function PageIntro({
  kicker,
  title,
  subtitle,
  note,
  noteIcon = "sparkle",
}: {
  kicker: string;
  title: string;
  subtitle: string;
  note?: string;
  noteIcon?: IconName;
}) {
  return (
    <header className="page-intro">
      <div className="page-intro-copy">
        <span className="eyebrow">{kicker}</span>
        <h1 className="page-title">{title}</h1>
        <p className="page-subtitle">{subtitle}</p>
      </div>
      {note && (
        <div className="page-note" aria-hidden="true">
          <span className="tape tape-small" />
          <Icon name={noteIcon} size={20} />
          <span>{note}</span>
        </div>
      )}
    </header>
  );
}

function Spinner({ light = false }: { light?: boolean }) {
  return <span className={`mini-spinner ${light ? "is-light" : ""}`} aria-hidden="true" />;
}

export default function Home() {
  const [tab, setTab] = useState<Tab>("library");
  const [data, setData] = useState<PapersResponse | null>(null);
  const [catalog, setCatalog] = useState<PaperItem[]>([]);
  const [subjectCounts, setSubjectCounts] = useState<Record<string, number>>({});
  const [search, setSearch] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("");
  const [yearFilter, setYearFilter] = useState("");
  const [page, setPage] = useState(1);

  const [selectedPaper, setSelectedPaper] = useState<PaperItem | null>(null);
  const [summary, setSummary] = useState<StructuredSummary | null>(null);
  const [related, setRelated] = useState<RelatedPaper[]>([]);
  const [relatedError, setRelatedError] = useState(false);
  const [loadingRelated, setLoadingRelated] = useState(false);
  const [question, setQuestion] = useState("");
  const [qaResult, setQaResult] = useState<QueryResponse | null>(null);
  const [sourcesOpen, setSourcesOpen] = useState(false);

  const [hoveredPaper, setHoveredPaper] = useState<PaperItem | null>(null);

  const [addMode, setAddMode] = useState<AddMode>("arxiv");
  const [arxivInput, setArxivInput] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadTitle, setUploadTitle] = useState("");
  const [uploadCategory, setUploadCategory] = useState("cs.AI");

  const [predTitle, setPredTitle] = useState("");
  const [predAbstract, setPredAbstract] = useState("");
  const [prediction, setPrediction] = useState<CategoryPredictionResponse | null>(null);

  const [notice, setNotice] = useState<Notice>(null);
  const [loadingList, setLoadingList] = useState(true);
  const [listError, setListError] = useState(false);
  const [loadingPaper, setLoadingPaper] = useState(false);
  const [asking, setAsking] = useState(false);
  const [importing, setImporting] = useState(false);
  const [predicting, setPredicting] = useState(false);
  const listRequest = useRef(0);
  const paperRequest = useRef(0);
  const askRequest = useRef(0);
  const predictionRequest = useRef(0);
  const importPending = useRef(false);
  const askPending = useRef(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const activeTab = useRef(tab);
  const currentFilters = useRef({ category: categoryFilter, query: search, year: yearFilter });
  activeTab.current = tab;
  currentFilters.current = { category: categoryFilter, query: search, year: yearFilter };

  function updateCatalog(collection: PaperItem[]) {
    setCatalog(collection);
    const counts: Record<string, number> = {};
    collection.forEach((paper) =>
      new Set([...paper.categories, paper.primary_category]).forEach((category) => {
        counts[category] = (counts[category] ?? 0) + 1;
      }),
    );
    setSubjectCounts(counts);
  }

  async function loadPapers(cat = categoryFilter, q = search, yr = yearFilter) {
    const request = ++listRequest.current;
    setLoadingList(true);
    setListError(false);
    setPage(1);
    try {
      const parsedYear = yr ? Number(yr) : undefined;
      const res = await fetchPapers({
        category: cat || undefined,
        q: q || undefined,
        year: parsedYear && Number.isFinite(parsedYear) ? parsedYear : undefined,
      });
      if (request !== listRequest.current) return null;
      setData(res);
      if (!cat && !q && !yr) {
        updateCatalog(res.papers);
      }
      if (activeTab.current === "library" || activeTab.current === "insights") setNotice(null);
      setSelectedPaper((previous) => previous ?? res.papers[0] ?? null);
      return res;
    } catch (err) {
      if (request !== listRequest.current) return null;
      setListError(true);
      const msg =
        err instanceof TypeError
          ? "The library is temporarily unavailable. Please try connecting again."
          : err instanceof Error
            ? err.message
            : "Failed to load papers.";
      if (activeTab.current === "library" || activeTab.current === "insights") {
        setNotice({ kind: "error", text: msg });
      }
      return null;
    } finally {
      if (request === listRequest.current) setLoadingList(false);
    }
  }

  useEffect(() => {
    void loadPapers("", "");
    return () => {
      listRequest.current++;
      paperRequest.current++;
      askRequest.current++;
      predictionRequest.current++;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function loadRelated(paperId: string, request = paperRequest.current) {
    setLoadingRelated(true);
    setRelatedError(false);
    try {
      const result = await fetchRelatedPapers(paperId, 4);
      if (request === paperRequest.current) setRelated(result.related);
    } catch {
      if (request === paperRequest.current) setRelatedError(true);
    } finally {
      if (request === paperRequest.current) setLoadingRelated(false);
    }
  }

  async function openPaper(paper: PaperItem) {
    const request = ++paperRequest.current;
    askRequest.current++;
    askPending.current = false;
    setAsking(false);
    setSelectedPaper(paper);
    setTab("reader");
    setSummary(null);
    setRelated([]);
    setQaResult(null);
    setSourcesOpen(false);
    setQuestion("");
    setLoadingPaper(true);
    setNotice(null);
    window.scrollTo({ top: 0, behavior: "auto" });
    void loadRelated(paper.id, request);
    try {
      const sumRes = await fetchPaperSummary(paper.id);
      if (request === paperRequest.current) setSummary(sumRes);
    } catch (err) {
      if (request !== paperRequest.current || activeTab.current !== "reader") return;
      setNotice({
        kind: "error",
        text: err instanceof Error ? err.message : "Could not load paper details.",
      });
    } finally {
      if (request === paperRequest.current) setLoadingPaper(false);
    }
  }

  function goToTab(key: Tab) {
    setNotice(null);
    if (key === "reader" && selectedPaper && !summary && !loadingPaper) {
      void openPaper(selectedPaper);
      return;
    }
    if (key === "insights" && (categoryFilter || search || yearFilter || listError || !data || loadingList)) {
      setCategoryFilter("");
      setSearch("");
      setYearFilter("");
      void loadPapers("", "", "");
      setTab(key);
    } else {
      setTab(key);
    }
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  async function openRelatedPaper(id: string) {
    const match = catalog.find((paper) => paper.id === id) ?? papers.find((paper) => paper.id === id);
    if (match) {
      void openPaper(match);
      return;
    }
    const request = paperRequest.current;
    try {
      const result = await fetchPapers();
      if (request !== paperRequest.current || activeTab.current !== "reader") return;
      updateCatalog(result.papers);
      const paper = result.papers.find((item) => item.id === id);
      if (!paper) throw new Error("This paper is no longer in the library.");
      void openPaper(paper);
    } catch (err) {
      if (request === paperRequest.current && activeTab.current === "reader") {
        setNotice({
          kind: "error",
          text: err instanceof Error ? err.message : "Could not open the related paper.",
        });
      }
    }
  }

  async function handleAsk(promptText: string) {
    if (!selectedPaper || !promptText.trim() || askPending.current) return;
    const request = ++askRequest.current;
    askPending.current = true;
    setQuestion(promptText);
    setQaResult(null);
    setSourcesOpen(false);
    setAsking(true);
    setNotice(null);
    try {
      const res = await askPaper(selectedPaper.id, promptText.trim(), "hybrid", 4);
      if (request !== askRequest.current) return;
      setQaResult(res);
      setSourcesOpen(false);
    } catch (err) {
      if (request === askRequest.current && activeTab.current === "reader") {
        setNotice({ kind: "error", text: err instanceof Error ? err.message : "Question failed." });
      }
    } finally {
      if (request === askRequest.current) {
        setAsking(false);
        askPending.current = false;
      }
    }
  }

  function clearPrediction() {
    predictionRequest.current++;
    setPrediction(null);
    setPredicting(false);
  }

  async function finishImport(result: { paper_id: string; title: string }, verb: string) {
    const filters = currentFilters.current;
    const refreshed = await loadPapers(filters.category, filters.query, filters.year);
    if (activeTab.current !== "add") return;
    if (!refreshed) {
      setNotice({
        kind: "info",
        text: `${verb} “${result.title}”, but the library could not be refreshed. Open Library and try again; do not upload it again.`,
      });
      return;
    }
    let added = refreshed.papers.find((paper) => paper.id === result.paper_id);
    if (!added) {
      try {
        const collection = await fetchPapers();
        updateCatalog(collection.papers);
        added = collection.papers.find((paper) => paper.id === result.paper_id);
      } catch {
        /* The upload succeeded; let the user retry the library refresh. */
      }
    }
    if (activeTab.current !== "add") return;
    if (added) void openPaper(added);
    setNotice({ kind: "success", text: `${verb} “${result.title}” to the library.` });
  }

  const papers = data?.papers ?? [];
  const eda = data?.eda;
  const maxCatCount = Math.max(1, ...(eda?.category_counts.map((c) => c.count) ?? [1]));
  const maxYearCount = Math.max(1, ...(eda?.year_counts.map((y) => y.count) ?? [1]));
  const maxKeywordCount = Math.max(1, ...(eda?.top_keywords.map((k) => k.count) ?? [1]));

  const xs = papers.map((p) => p.x);
  const ys = papers.map((p) => p.y);
  const minX = xs.length ? Math.min(...xs) : -1;
  const maxX = xs.length ? Math.max(...xs) : 1;
  const minY = ys.length ? Math.min(...ys) : -1;
  const maxY = ys.length ? Math.max(...ys) : 1;

  const activeCategories = Array.from(new Set(papers.map((p) => p.primary_category))).sort();
  const availableYears = (eda?.year_counts ?? []).map((item) => item.year).sort((a, b) => b - a);
  const totalPages = Math.max(1, Math.ceil(papers.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const pageStart = (safePage - 1) * PAGE_SIZE;
  const visiblePapers = papers.slice(pageStart, pageStart + PAGE_SIZE);
  const isDenseMap = papers.length > 100;
  const hasFilters = Boolean(search || categoryFilter || yearFilter);
  const noticeIcon: IconName = notice?.kind === "error" ? "alert" : notice?.kind === "success" ? "check" : "info";
  const hoveredMeta = hoveredPaper ? getCategoryMeta(hoveredPaper.primary_category) : null;

  const kpis = [
    {
      label: "Papers indexed",
      value: (eda?.total_papers ?? 0).toLocaleString("en-US"),
      note: "Ready on your shelf",
      icon: "library" as IconName,
      tone: "yellow",
      tape: "tape",
      rotation: -0.7,
    },
    {
      label: "Words per abstract",
      value: eda?.avg_abstract_words ?? 0,
      note: "Average length",
      icon: "message" as IconName,
      tone: "mint",
      tape: "tape tape-mint",
      rotation: 0.5,
    },
    {
      label: "Subject accuracy",
      value: data?.classifier_metrics ? `${Math.round(data.classifier_metrics.accuracy * 100)}%` : "—",
      note: "Cross-validated",
      icon: "check" as IconName,
      tone: "sky",
      tape: "tape tape-sky",
      rotation: -0.4,
    },
    {
      label: "Macro-F1 score",
      value: data?.classifier_metrics ? data.classifier_metrics.macro_f1.toFixed(2) : "—",
      note: "Balanced across topics",
      icon: "insights" as IconName,
      tone: "coral",
      tape: "tape tape-coral",
      rotation: 0.8,
    },
  ];

  return (
    <>
      <a className="skip-link" href="#main-content">
        Skip to content
      </a>

      <header className="site-header">
        <div className="header-inner">
          <button type="button" className="brand" onClick={() => goToTab("library")} aria-label="Margin — go to Library">
            <span className="brand-mark" aria-hidden="true">
              <Icon name="reader" size={25} />
            </span>
            <span className="brand-copy">
              <span className="brand-name">
                Margin<span className="brand-period">.</span>
              </span>
              <span className="brand-tag">AI research assistant</span>
            </span>
          </button>

          <nav className="top-nav" aria-label="Primary navigation">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.key}
                type="button"
                className={`nav-pill ${tab === item.key ? "is-active" : ""}`}
                aria-current={tab === item.key ? "page" : undefined}
                onClick={() => goToTab(item.key)}
              >
                <Icon name={item.icon} size={19} />
                <span>{item.label}</span>
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main
        id="main-content"
        tabIndex={-1}
        className={`container ${tab === "add" || tab === "classify" ? "container-narrow" : ""}`}
      >
        {notice && (
          <div role="status" aria-live="polite" className={`notice notice-${notice.kind}`}>
            <span className="notice-icon" aria-hidden="true">
              <Icon name={noticeIcon} size={19} />
            </span>
            <span className="notice-text">{notice.text}</span>
            <button
              type="button"
              className="notice-close"
              aria-label="Dismiss message"
              onClick={() => setNotice(null)}
            >
              <Icon name="close" size={18} />
            </button>
          </div>
        )}

        {/* ── LIBRARY ──────────────────────────────────────── */}
        {tab === "library" && (
          <>
            <section className="hero" aria-labelledby="hero-title">
              <div className="hero-copy">
                <span className="eyebrow">
                  <Icon name="sparkle" size={16} />
                  Your AI research assistant for arXiv
                </span>
                <h1 className="hero-title" id="hero-title">
                  Read less.
                  <br />
                  <span className="marker">Understand more.</span>
                </h1>
                <p className="hero-lede">
                  Dense papers, turned into clear notes. Search your shelf, skim the summary, then ask
                  questions that stay grounded in the text — citations included.
                </p>
                <ul className="hero-points">
                  <li>
                    <span className="point-check" aria-hidden="true">
                      <Icon name="check" size={14} strokeWidth={2.6} />
                    </span>
                    Grounded answers, cited to the passage
                  </li>
                  <li>
                    <span className="point-check" aria-hidden="true">
                      <Icon name="check" size={14} strokeWidth={2.6} />
                    </span>
                    Structured summaries in five sections
                  </li>
                  <li>
                    <span className="point-check" aria-hidden="true">
                      <Icon name="check" size={14} strokeWidth={2.6} />
                    </span>
                    Related papers and a visual topic map
                  </li>
                </ul>
              </div>
              <div className="hero-art">
                <HeroDoodle />
              </div>
            </section>

            <form
              className="search-deck"
              role="search"
              aria-label="Search the paper library"
              onSubmit={(e) => {
                e.preventDefault();
                void loadPapers(categoryFilter, search, yearFilter);
              }}
            >
              <div className="search-deck-head">
                <label className="search-label" htmlFor="paper-search">
                  <Icon name="search" size={18} />
                  Search the shelf
                </label>
                <span className="search-hint">Try a title, topic, or author</span>
              </div>
              <div className="search-controls">
                <div className="search-field">
                  <Icon name="search" size={21} className="search-field-icon" />
                  <input
                    id="paper-search"
                    className="input search-input"
                    type="search"
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="Search by title, topic, or author…"
                  />
                </div>
                <button className="btn btn-primary" type="submit" disabled={loadingList}>
                  {loadingList ? (
                    <>
                      <Spinner light /> Searching…
                    </>
                  ) : (
                    <>
                      Find papers <Icon name="arrowRight" size={18} />
                    </>
                  )}
                </button>
                {hasFilters && (
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => {
                      setSearch("");
                      setCategoryFilter("");
                      setYearFilter("");
                      void loadPapers("", "", "");
                    }}
                  >
                    Reset
                  </button>
                )}
              </div>
              <div className="filter-row" role="group" aria-label="Filter by subject and year">
                <button
                  type="button"
                  className={`filter-chip ${categoryFilter === "" ? "is-active" : ""}`}
                  aria-pressed={categoryFilter === ""}
                  onClick={() => {
                    setCategoryFilter("");
                    void loadPapers("", search, yearFilter);
                  }}
                >
                  All subjects
                </button>
                {eda?.category_counts.map((c) => {
                  const meta = getCategoryMeta(c.category);
                  return (
                    <button
                      key={c.category}
                      type="button"
                      className={`filter-chip ${categoryFilter === c.category ? "is-active" : ""}`}
                      aria-pressed={categoryFilter === c.category}
                      onClick={() => {
                        setCategoryFilter(c.category);
                        void loadPapers(c.category, search, yearFilter);
                      }}
                    >
                      <span className="cat-dot" style={{ background: meta.color }} />
                      {meta.short}
                      <span className="chip-count">{subjectCounts[c.category] ?? c.count}</span>
                    </button>
                  );
                })}
                {availableYears.length > 1 && (
                  <label className="year-filter">
                    <span className="sr-only">Filter by year</span>
                    <Icon name="calendar" size={14} />
                    <select
                      aria-label="Filter by publication year"
                      value={yearFilter}
                      onChange={(e) => {
                        const nextYear = e.target.value;
                        setYearFilter(nextYear);
                        void loadPapers(categoryFilter, search, nextYear);
                      }}
                    >
                      <option value="">All years</option>
                      {availableYears.map((yr) => (
                        <option key={yr} value={String(yr)}>
                          {yr}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                <span className="filter-count" role="status">
                  {loadingList
                    ? "Shuffling papers…"
                    : `${papers.length.toLocaleString("en-US")} paper${papers.length === 1 ? "" : "s"}`}
                </span>
              </div>
            </form>

            <div className="shelf-head">
              <div>
                <span className="section-kicker">On the shelf</span>
                <h2 className="section-title">Browse the library</h2>
              </div>
              <button className="btn btn-accent" type="button" onClick={() => goToTab("add")}>
                <Icon name="add" size={19} /> Add a paper
              </button>
            </div>

            {loadingList ? (
              <div className="paper-list" role="status" aria-label="Loading papers">
                <span className="sr-only">Loading papers</span>
                {[0, 1, 2].map((n) => (
                  <div className="paper-skeleton" key={n} aria-hidden="true">
                    <span className="skel-index" />
                    <div className="skel-body">
                      <span className="skel-meta" />
                      <span className="skel-title" />
                      <span className="skel-line" />
                      <span className="skel-line skel-line-short" />
                    </div>
                  </div>
                ))}
              </div>
            ) : listError ? (
              <div className="empty-state">
                <span className="empty-icon" aria-hidden="true">
                  <Icon name="library" size={34} />
                </span>
                <h3>Let’s reconnect your library</h3>
                <p>Your papers could not be loaded. Try again when the connection is available.</p>
                <button className="btn btn-primary" type="button" onClick={() => void loadPapers()}>
                  <Icon name="refresh" size={18} /> Try again
                </button>
              </div>
            ) : papers.length === 0 ? (
              <div className="empty-state">
                <span className="empty-icon" aria-hidden="true">
                  <Icon name="search" size={34} />
                </span>
                <h3>No matching papers</h3>
                <p>Try a broader keyword or clear your subject filter.</p>
                {hasFilters && (
                  <button
                    className="btn btn-secondary"
                    type="button"
                    onClick={() => {
                      setSearch("");
                      setCategoryFilter("");
                      setYearFilter("");
                      void loadPapers("", "", "");
                    }}
                  >
                    Clear filters
                  </button>
                )}
              </div>
            ) : (
              <>
                <div className="paper-list" role="feed" aria-label="Indexed papers">
                  {visiblePapers.map((paper, index) => {
                    const meta = getCategoryMeta(paper.primary_category);
                    const displayNum = pageStart + index + 1;
                    return (
                      <article key={paper.id} className="paper-item" style={stagger(Math.min(index, 6))}>
                        <span className="paper-index" aria-hidden="true">
                          {String(displayNum).padStart(2, "0")}
                        </span>
                        <div className="paper-body">
                          <div className="paper-meta">
                            <span className="cat-tag" style={catVar(meta.color)}>
                              <span className="cat-dot" style={{ background: meta.color }} />
                              {meta.label}
                            </span>
                            <span className="meta-sep" aria-hidden="true">
                              ·
                            </span>
                            <span className="meta-item">
                              <Icon name="calendar" size={14} />
                              {paper.year}
                            </span>
                            <span className="meta-sep" aria-hidden="true">
                              ·
                            </span>
                            <span className="mono paper-id">{paper.id}</span>
                          </div>
                          <h3 className="paper-title">
                            <button
                              type="button"
                              className="paper-title-btn"
                              onClick={() => void openPaper(paper)}
                            >
                              {paper.title}
                            </button>
                          </h3>
                          <p className="paper-authors">
                            <Icon name="users" size={15} />
                            {formatAuthors(paper.authors)}
                          </p>
                          <p className="paper-abstract">{paper.abstract}</p>
                        </div>
                        <div className="paper-side">
                          <button
                            type="button"
                            className="paper-read-btn"
                            onClick={() => void openPaper(paper)}
                            aria-label={`Read ${paper.title}`}
                          >
                            Read paper <Icon name="arrowRight" size={18} />
                          </button>
                        </div>
                      </article>
                    );
                  })}
                </div>
                {totalPages > 1 && (
                  <nav className="pagination" aria-label="Library pages">
                    <span className="pagination-meta">
                      Showing <strong>{pageStart + 1}</strong>–
                      <strong>{Math.min(pageStart + visiblePapers.length, papers.length)}</strong> of{" "}
                      <strong>{papers.length.toLocaleString("en-US")}</strong> papers
                    </span>
                    <div className="pagination-controls">
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={safePage <= 1}
                        onClick={() => {
                          setPage(1);
                          window.scrollTo({ top: 0, behavior: "auto" });
                        }}
                      >
                        First
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={safePage <= 1}
                        onClick={() => {
                          setPage((p) => Math.max(1, p - 1));
                          window.scrollTo({ top: 0, behavior: "auto" });
                        }}
                      >
                        <Icon name="arrowLeft" size={16} /> Prev
                      </button>
                      <span className="pagination-page mono">
                        Page {safePage} / {totalPages}
                      </span>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={safePage >= totalPages}
                        onClick={() => {
                          setPage((p) => Math.min(totalPages, p + 1));
                          window.scrollTo({ top: 0, behavior: "auto" });
                        }}
                      >
                        Next <Icon name="arrowRight" size={16} />
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        disabled={safePage >= totalPages}
                        onClick={() => {
                          setPage(totalPages);
                          window.scrollTo({ top: 0, behavior: "auto" });
                        }}
                      >
                        Last
                      </button>
                    </div>
                  </nav>
                )}
              </>
            )}
          </>
        )}

        {/* ── READER ───────────────────────────────────────── */}
        {tab === "reader" && (
          <>
            <div className="reader-topbar">
              <button type="button" className="back-link" onClick={() => goToTab("library")}>
                <Icon name="arrowLeft" size={18} /> Back to library
              </button>
              {selectedPaper && (
                <span className="reader-crumb">
                  Reader <span aria-hidden="true">/</span> <code>{selectedPaper.id}</code>
                </span>
              )}
            </div>

            {!selectedPaper ? (
              <div className="empty-state">
                <span className="empty-icon" aria-hidden="true">
                  <Icon name="reader" size={34} />
                </span>
                <h1 className="empty-title">No paper selected yet</h1>
                <p>Pick a paper from the Library to read its summary and ask questions.</p>
                <button type="button" className="btn btn-primary" onClick={() => goToTab("library")}>
                  <Icon name="library" size={18} /> Browse the library
                </button>
              </div>
            ) : (
              <>
                <article className="reader-hero">
                  <span className="tape tape-hero" aria-hidden="true" />
                  <div className="paper-meta">
                    <span
                      className="cat-tag"
                      style={catVar(getCategoryMeta(selectedPaper.primary_category).color)}
                    >
                      <span
                        className="cat-dot"
                        style={{ background: getCategoryMeta(selectedPaper.primary_category).color }}
                      />
                      {getCategoryMeta(selectedPaper.primary_category).label}
                    </span>
                    <span className="meta-sep" aria-hidden="true">
                      ·
                    </span>
                    <span className="meta-item">
                      <Icon name="calendar" size={14} />
                      {selectedPaper.year}
                    </span>
                    <span className="meta-sep" aria-hidden="true">
                      ·
                    </span>
                    <span className="mono paper-id">{selectedPaper.id}</span>
                    {selectedPaper.arxiv_url && (
                      <>
                        <span className="meta-sep" aria-hidden="true">
                          ·
                        </span>
                        <a
                          className="meta-link"
                          href={selectedPaper.arxiv_url}
                          target="_blank"
                          rel="noreferrer"
                        >
                          View on arXiv <Icon name="external" size={15} />
                        </a>
                      </>
                    )}
                  </div>
                  <h1 className="reader-title">{selectedPaper.title}</h1>
                  <p className="reader-authors">
                    <Icon name="users" size={17} />
                    {selectedPaper.authors.join(", ")}
                  </p>
                </article>

                <div className="reader-layout">
                  <section className="reader-notes" aria-labelledby="summary-heading">
                    <div className="section-head">
                      <div>
                        <span className="section-kicker">The paper at a glance</span>
                        <h2 className="section-title" id="summary-heading">
                          Structured summary
                        </h2>
                      </div>
                      {summary && (
                        <span className="hand-note" aria-hidden="true">
                          five things to know
                        </span>
                      )}
                    </div>

                    {loadingPaper ? (
                      <div className="summary-grid" role="status" aria-label="Loading summary">
                        <span className="sr-only">Loading summary…</span>
                        {[0, 1, 2, 3].map((n) => (
                          <div className="summary-skeleton" key={n} aria-hidden="true">
                            <span />
                            <span />
                            <span />
                          </div>
                        ))}
                      </div>
                    ) : !summary ? (
                      <div className="inline-error">
                        <span className="inline-error-icon" aria-hidden="true">
                          <Icon name="alert" size={24} />
                        </span>
                        <div>
                          <strong>The summary could not be loaded.</strong>
                          <p>Give it another go — your library connection may have blinked.</p>
                        </div>
                        <button
                          className="btn btn-secondary"
                          type="button"
                          onClick={() => void openPaper(selectedPaper)}
                        >
                          <Icon name="refresh" size={17} /> Try again
                        </button>
                      </div>
                    ) : (
                      <dl className="summary-grid">
                        {SUMMARY_SECTIONS.map(({ key, label, kicker, icon, tone }, index) => (
                          <div
                            key={key}
                            className={`summary-card tone-${tone}`}
                            style={rot(index % 2 === 0 ? -0.45 : 0.4)}
                          >
                            <dt>
                              <span className="summary-icon" aria-hidden="true">
                                <Icon name={icon} size={21} />
                              </span>
                              <span className="summary-dt-copy">
                                <span className="summary-kicker">{kicker}</span>
                                <span className="summary-label">{label}</span>
                              </span>
                            </dt>
                            <dd>{summary[key]}</dd>
                          </div>
                        ))}
                      </dl>
                    )}

                    {(loadingRelated || relatedError || related.length > 0) && (
                      <section className="related-section" aria-labelledby="related-heading">
                        <div className="section-head section-head-tight">
                          <div>
                            <span className="section-kicker">Keep reading</span>
                            <h2 className="section-title section-title-sm" id="related-heading">
                              Related papers
                            </h2>
                          </div>
                          {loadingRelated && (
                            <span className="inline-status" role="status">
                              <Spinner /> Finding neighbours…
                            </span>
                          )}
                        </div>

                        {relatedError && (
                          <div className="inline-error inline-error-compact">
                            <div>
                              <strong>Related papers could not be loaded.</strong>
                            </div>
                            <button
                              className="btn btn-secondary"
                              type="button"
                              onClick={() => void loadRelated(selectedPaper.id)}
                            >
                              <Icon name="refresh" size={17} /> Retry
                            </button>
                          </div>
                        )}

                        {related.length > 0 && (
                          <div className="related-list">
                            {related.map((rel) => {
                              const meta = getCategoryMeta(rel.primary_category);
                              return (
                                <button
                                  key={rel.id}
                                  type="button"
                                  className="related-item"
                                  onClick={() => void openRelatedPaper(rel.id)}
                                >
                                  <span className="related-arrow" aria-hidden="true">
                                    <Icon name="arrowRight" size={18} />
                                  </span>
                                  <span className="related-copy">
                                    <span className="related-title">{rel.title}</span>
                                    <span className="related-meta">
                                      <span className="cat-dot" style={{ background: meta.color }} />
                                      {meta.label} · {rel.year}
                                    </span>
                                  </span>
                                  <span className="match-badge">
                                    {Math.round(rel.score * 100)}%
                                    <small>match</small>
                                  </span>
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </section>
                    )}
                  </section>

                  <aside className="ask-panel" aria-labelledby="ask-heading">
                    <span className="tape tape-coral tape-ask" aria-hidden="true" />
                    <div className="ask-head">
                      <div>
                        <span className="section-kicker">Ask the paper</span>
                        <h2 id="ask-heading">Curious about a detail?</h2>
                      </div>
                      <span className="ai-tag">
                        <Icon name="sparkle" size={15} /> RAG
                      </span>
                    </div>
                    <p className="ask-sub">
                      Answers stay inside this paper. Every claim is tied to a retrieved passage with a
                      numbered footnote you can check.
                    </p>

                    <form
                      onSubmit={(e) => {
                        e.preventDefault();
                        void handleAsk(question);
                      }}
                    >
                      <label className="field-label" htmlFor="paper-question">
                        Your question
                      </label>
                      <textarea
                        id="paper-question"
                        className="textarea ask-textarea"
                        rows={3}
                        value={question}
                        disabled={asking}
                        maxLength={2000}
                        onChange={(e) => {
                          setQuestion(e.target.value);
                          setQaResult(null);
                          setSourcesOpen(false);
                        }}
                        placeholder="e.g. What dataset did they evaluate on?"
                        required
                      />
                      <div className="prompt-suggestions" role="group" aria-label="Suggested questions">
                        {QUICK_QUESTIONS.map((q) => (
                          <button
                            key={q.label}
                            type="button"
                            className="suggestion-chip"
                            title={q.prompt}
                            disabled={asking}
                            onClick={() => void handleAsk(q.prompt)}
                          >
                            {q.label}
                          </button>
                        ))}
                      </div>
                      <button
                        className="btn btn-primary ask-submit"
                        type="submit"
                        disabled={asking || !question.trim()}
                      >
                        {asking ? (
                          <>
                            <Spinner light /> Reading the passages…
                          </>
                        ) : (
                          <>
                            <Icon name="sparkle" size={18} /> Get a grounded answer
                            <Icon name="arrowRight" size={18} />
                          </>
                        )}
                      </button>
                    </form>

                    {asking && (
                      <div className="ask-loading" role="status">
                        <span className="ink-spinner" aria-hidden="true" />
                        <div>
                          <strong>Looking through the paper…</strong>
                          <span>Retrieving passages and drafting a cited answer.</span>
                        </div>
                      </div>
                    )}

                    {qaResult && (
                      <div className="answer-card" role="status" aria-live="polite">
                        <span className="tape tape-small tape-answer" aria-hidden="true" />
                        <div className="answer-head">
                          <h3>Answer</h3>
                          {qaResult.meta?.provider === "openrouter" ? (
                            <span className="model-badge">
                              <Icon name="sparkle" size={14} /> OpenRouter · free
                            </span>
                          ) : (
                            <span className="model-badge model-badge-muted">
                              <Icon name="quote" size={14} /> Extractive
                            </span>
                          )}
                        </div>
                        {qaResult.meta?.provider === "openrouter" && qaResult.meta.model && (
                          <p className="model-name">
                            <span>Model</span>
                            <code>{qaResult.meta.model}</code>
                          </p>
                        )}
                        <p className="answer-text">
                          {splitCitations(qaResult.answer).map((part, i) =>
                            "cite" in part ? (
                              <a
                                key={i}
                                href={`#source-${part.cite}`}
                                className="cite-link"
                                aria-label={`Jump to source ${part.cite}`}
                                onClick={(e) => {
                                  e.preventDefault();
                                  setSourcesOpen(true);
                                  requestAnimationFrame(() => {
                                    const source = document.getElementById(`source-${part.cite}`);
                                    source?.focus();
                                    source?.scrollIntoView({ block: "nearest" });
                                  });
                                }}
                              >
                                [{part.cite}]
                              </a>
                            ) : (
                              <span key={i}>{part.text}</span>
                            ),
                          )}
                        </p>
                        {qaResult.meta?.warning && (
                          <p className="answer-warning">
                            <Icon name="info" size={16} />
                            <span>{qaResult.meta.warning}</span>
                          </p>
                        )}
                        <button
                          type="button"
                          className="sources-toggle"
                          aria-expanded={sourcesOpen}
                          aria-controls="source-excerpts"
                          onClick={() => setSourcesOpen((prev) => !prev)}
                        >
                          <Icon name="quote" size={16} />
                          {sourcesOpen ? "Hide" : "Show"} source passages ({qaResult.sources.length})
                          <span className="toggle-mark" aria-hidden="true">
                            {sourcesOpen ? "−" : "+"}
                          </span>
                        </button>

                        {sourcesOpen && (
                          <ol className="sources-list" id="source-excerpts">
                            {qaResult.sources.map((src) => (
                              <li key={src.n} id={`source-${src.n}`} tabIndex={-1}>
                                <span className="source-number" aria-hidden="true">
                                  {src.n}
                                </span>
                                <div>
                                  <strong>{src.heading ?? `Passage ${src.chunk + 1}`}</strong>
                                  <blockquote className="source-quote">{cleanExcerpt(src.text)}</blockquote>
                                </div>
                              </li>
                            ))}
                          </ol>
                        )}
                      </div>
                    )}
                  </aside>
                </div>
              </>
            )}
          </>
        )}

        {/* ── INSIGHTS ─────────────────────────────────────── */}
        {tab === "insights" && (
          <>
            <PageIntro
              kicker="The big picture"
              title="Collection insights"
              subtitle="A bird’s-eye view of the indexed papers: subject mix, publication years, topic clusters, and the words that show up most."
              note="counts, clusters & keywords"
              noteIcon="insights"
            />

            {loadingList ? (
              <div className="insights-loading" role="status">
                <Spinner /> Loading collection insights…
              </div>
            ) : listError ? (
              <div className="empty-state">
                <span className="empty-icon" aria-hidden="true">
                  <Icon name="insights" size={34} />
                </span>
                <h2>Insights are unavailable</h2>
                <p>The collection could not be loaded.</p>
                <button className="btn btn-primary" type="button" onClick={() => void loadPapers("", "")}>
                  <Icon name="refresh" size={18} /> Try again
                </button>
              </div>
            ) : (
              <>
                <div className="kpi-grid">
                  {kpis.map((kpi) => (
                    <article
                      key={kpi.label}
                      className={`kpi-card kpi-${kpi.tone}`}
                      style={rot(kpi.rotation)}
                    >
                      <span className={`${kpi.tape} tape-kpi`} aria-hidden="true" />
                      <div className="kpi-top">
                        <span className="kpi-icon" aria-hidden="true">
                          <Icon name={kpi.icon} size={21} />
                        </span>
                        <span className="kpi-label">{kpi.label}</span>
                      </div>
                      <div className="kpi-num">{kpi.value}</div>
                      <div className="kpi-note">{kpi.note}</div>
                    </article>
                  ))}
                </div>

                <div className="grid-2">
                  <section className="panel chart-panel" aria-labelledby="subject-chart-heading">
                    <div className="panel-head">
                      <div>
                        <span className="section-kicker">By subject</span>
                        <h2 id="subject-chart-heading">Where the papers cluster</h2>
                      </div>
                      <span className="panel-icon" aria-hidden="true">
                        <Icon name="library" size={24} />
                      </span>
                    </div>
                    <p className="panel-desc">Distribution across primary arXiv categories.</p>
                    <div className="bars">
                      {eda?.category_counts.map((item) => {
                        const meta = getCategoryMeta(item.category);
                        return (
                          <div key={item.category} className="bar-row">
                            <span className="bar-name" title={item.category}>
                              {meta.label}
                            </span>
                            <div className="bar-track" aria-hidden="true">
                              <div
                                className="bar-fill"
                                style={{
                                  width: `${(item.count / maxCatCount) * 100}%`,
                                  background: meta.color,
                                }}
                              />
                            </div>
                            <span className="bar-num">{item.count}</span>
                          </div>
                        );
                      })}
                    </div>
                  </section>

                  <section className="panel chart-panel" aria-labelledby="year-chart-heading">
                    <div className="panel-head">
                      <div>
                        <span className="section-kicker">Over time</span>
                        <h2 id="year-chart-heading">Papers by year</h2>
                      </div>
                      <span className="panel-icon" aria-hidden="true">
                        <Icon name="calendar" size={24} />
                      </span>
                    </div>
                    <p className="panel-desc">Publication timeline of the current collection.</p>
                    <div className="bars">
                      {eda?.year_counts.map((item) => (
                        <div key={item.year} className="bar-row bar-row-compact">
                          <span className="bar-name mono">{item.year}</span>
                          <div className="bar-track" aria-hidden="true">
                            <div
                              className="bar-fill bar-fill-year"
                              style={{ width: `${(item.count / maxYearCount) * 100}%` }}
                            />
                          </div>
                          <span className="bar-num">{item.count}</span>
                        </div>
                      ))}
                    </div>
                  </section>
                </div>

                <section className="panel map-panel" aria-labelledby="map-heading">
                  <div className="panel-head">
                    <div>
                      <span className="section-kicker">Topic map</span>
                      <h2 id="map-heading">The shape of the collection</h2>
                    </div>
                    <span className="panel-icon" aria-hidden="true">
                      <Icon name="compass" size={24} />
                    </span>
                  </div>
                  <p className="panel-desc">
                    All {papers.length.toLocaleString("en-US")} papers placed by TF-IDF text similarity — close neighbours share a topic. Hover or click any dot to inspect and open it in the Reader.
                    {typeof data?.silhouette_score === "number" && (
                      <span className="silhouette-pill mono">
                        Silhouette: {data.silhouette_score.toFixed(4)}
                      </span>
                    )}
                  </p>
                  <div className="map-wrap">
                    <svg
                      viewBox="0 0 680 300"
                      className="scatter"
                      role="group"
                      aria-label="Scatter plot of papers grouped by text similarity. Use Tab to move through papers and Enter to open one."
                    >
                      <defs>
                        <pattern id="map-grid" width="22" height="22" patternUnits="userSpaceOnUse">
                          <path
                            d="M22 0H0V22"
                            fill="none"
                            stroke="#1F2D36"
                            strokeOpacity=".09"
                            strokeWidth="1"
                          />
                        </pattern>
                      </defs>
                      <rect x="1" y="1" width="678" height="298" rx="16" fill="url(#map-grid)" />
                      <path
                        d="M34 150C200 147 440 152 646 149"
                        fill="none"
                        stroke="#1F2D36"
                        strokeWidth="1.6"
                        strokeDasharray="6 8"
                        opacity=".28"
                      />
                      <path
                        d="M340 22C337 100 342 200 340 280"
                        fill="none"
                        stroke="#1F2D36"
                        strokeWidth="1.6"
                        strokeDasharray="6 8"
                        opacity=".28"
                      />
                      {papers.map((p) => {
                        const cx = 48 + ((p.x - minX) / (maxX - minX || 1)) * 584;
                        const cy = 246 - ((p.y - minY) / (maxY - minY || 1)) * 212;
                        const meta = getCategoryMeta(p.primary_category);
                        const isHovered = hoveredPaper?.id === p.id;
                        return (
                          <g
                            key={p.id}
                            className={`map-point ${isHovered ? "is-active" : ""}`}
                            role="button"
                            tabIndex={0}
                            aria-label={`Read ${p.title} (${meta.label}, ${p.year})`}
                            opacity={hoveredPaper && !isHovered ? 0.42 : 1}
                            onFocus={() => setHoveredPaper(p)}
                            onBlur={() => setHoveredPaper(null)}
                            onKeyDown={(e) => {
                              if (e.key === "Enter" || e.key === " ") {
                                e.preventDefault();
                                void openPaper(p);
                              }
                            }}
                            onMouseEnter={() => setHoveredPaper(p)}
                            onMouseLeave={() => setHoveredPaper(null)}
                            onClick={() => void openPaper(p)}
                          >
                            <circle
                              className="map-hit"
                              cx={cx}
                              cy={cy}
                              r={isDenseMap ? 8 : 19}
                              fill="transparent"
                            />
                            {isHovered && (
                              <circle
                                className="map-ring"
                                cx={cx}
                                cy={cy}
                                r={isDenseMap ? 11 : 15}
                                fill="none"
                                stroke="#1F2D36"
                                strokeWidth="1.8"
                                strokeDasharray="3 4"
                              />
                            )}
                            <circle
                              className="map-dot"
                              cx={cx}
                              cy={cy}
                              r={isHovered ? (isDenseMap ? 7 : 9.5) : isDenseMap ? 3.8 : 7.5}
                              fill={meta.color}
                              fillOpacity={isHovered ? 1 : isDenseMap ? 0.78 : 1}
                              stroke="#1F2D36"
                              strokeWidth={isHovered ? 2.2 : isDenseMap ? 0.9 : 2.2}
                            />
                          </g>
                        );
                      })}
                    </svg>
                    {hoveredPaper && hoveredMeta && (
                      <div className="map-tip" role="status">
                        <span className="map-tip-cat">
                          <span className="cat-dot" style={{ background: hoveredMeta.color }} />
                          {hoveredMeta.label} · {hoveredPaper.year}
                        </span>
                        <strong>{hoveredPaper.title}</strong>
                        <span className="map-tip-hint">Click to open in the Reader</span>
                      </div>
                    )}
                  </div>
                  <div className="legend" aria-label="Subject legend">
                    {activeCategories.map((cat) => {
                      const meta = getCategoryMeta(cat);
                      return (
                        <span key={cat} className="legend-item">
                          <span className="cat-dot" style={{ background: meta.color }} />
                          {meta.label}
                        </span>
                      );
                    })}
                  </div>
                </section>

                <section className="panel terms-panel" aria-labelledby="terms-heading">
                  <div className="panel-head">
                    <div>
                      <span className="section-kicker">Word on the shelf</span>
                      <h2 id="terms-heading">Frequent terms</h2>
                    </div>
                    <span className="panel-icon" aria-hidden="true">
                      <Icon name="quote" size={24} />
                    </span>
                  </div>
                  <p className="panel-desc">Most common words appearing across titles and abstracts.</p>
                  <div className="keyword-cloud">
                    {eda?.top_keywords.map((kw, index) => {
                      const weight = kw.count / maxKeywordCount;
                      const size = weight > 0.8 ? "xl" : weight > 0.6 ? "lg" : weight > 0.4 ? "md" : "sm";
                      const tilt = [-2.2, 1.4, -0.9, 2.1, -1.6, 0.8][index % 6];
                      return (
                        <span
                          key={kw.term}
                          className={`keyword-tag kw-${index % 4} kw-${size}`}
                          style={rot(tilt)}
                        >
                          {kw.term}
                          <span className="kw-count">{kw.count}</span>
                        </span>
                      );
                    })}
                  </div>
                </section>
              </>
            )}
          </>
        )}

        {/* ── ADD PAPER ────────────────────────────────────── */}
        {tab === "add" && (
          <>
            <PageIntro
              kicker="Grow your shelf"
              title="Bring a new paper into the notebook"
              subtitle="Import a paper straight from arXiv or upload a local file. It gets parsed, indexed, summarized, and made ready for questions."
              note="PDFs, arXiv IDs & more"
              noteIcon="bookmark"
            />

            <div className="add-layout">
              <section className="add-card" aria-label="Import a paper">
                <div className="folder-tabs" role="group" aria-label="Import method">
                  <button
                    type="button"
                    aria-pressed={addMode === "arxiv"}
                    className={`folder-tab ${addMode === "arxiv" ? "is-active" : ""}`}
                    onClick={() => setAddMode("arxiv")}
                    disabled={importing}
                  >
                    <Icon name="file" size={18} /> By arXiv ID
                  </button>
                  <button
                    type="button"
                    aria-pressed={addMode === "file"}
                    className={`folder-tab ${addMode === "file" ? "is-active" : ""}`}
                    onClick={() => setAddMode("file")}
                    disabled={importing}
                  >
                    <Icon name="upload" size={18} /> Upload a file
                  </button>
                </div>

                <div className="folder-body">
                  {addMode === "arxiv" ? (
                    <form
                      className="stack-form"
                      onSubmit={async (e) => {
                        e.preventDefault();
                        if (importPending.current || !arxivInput.trim()) return;
                        importPending.current = true;
                        setImporting(true);
                        setNotice(null);
                        try {
                          const res = await uploadArxivId(arxivInput.trim());
                          setArxivInput("");
                          await finishImport(res, "Added");
                        } catch (err) {
                          if (activeTab.current === "add") {
                            setNotice({
                              kind: "error",
                              text: err instanceof Error ? err.message : "Could not fetch arXiv paper.",
                            });
                          }
                        } finally {
                          setImporting(false);
                          importPending.current = false;
                        }
                      }}
                    >
                      <div className="form-note">
                        <span className="form-note-icon" aria-hidden="true">
                          <Icon name="sparkle" size={18} />
                        </span>
                        <p>
                          Paste an arXiv identifier and we’ll fetch the metadata, build the index, and
                          open it in your Reader.
                        </p>
                      </div>
                      <div className="field">
                        <label className="field-label" htmlFor="arxiv-id">
                          arXiv identifier
                        </label>
                        <input
                          id="arxiv-id"
                          className="input mono"
                          value={arxivInput}
                          disabled={importing}
                          maxLength={64}
                          onChange={(e) => setArxivInput(e.target.value)}
                          placeholder="2312.10997"
                          aria-describedby="arxiv-hint"
                          required
                        />
                        <span className="field-hint" id="arxiv-hint">
                          Copy the ID from any arXiv URL — for example, <code>2312.10997</code> or{" "}
                          <code>1706.03762</code>.
                        </span>
                      </div>
                      <button className="btn btn-primary" type="submit" disabled={importing || !arxivInput.trim()}>
                        {importing ? (
                          <>
                            <Spinner light /> Indexing paper…
                          </>
                        ) : (
                          <>
                            Import &amp; index paper <Icon name="arrowRight" size={18} />
                          </>
                        )}
                      </button>
                    </form>
                  ) : (
                    <form
                      className="stack-form"
                      onSubmit={async (e) => {
                        e.preventDefault();
                        if (!uploadFile || importPending.current) return;
                        importPending.current = true;
                        setImporting(true);
                        setNotice(null);
                        try {
                          const res = await uploadPaperFile(
                            uploadFile,
                            uploadTitle.trim() || undefined,
                            uploadCategory,
                          );
                          setUploadFile(null);
                          if (fileInput.current) fileInput.current.value = "";
                          setUploadTitle("");
                          await finishImport(res, "Uploaded");
                        } catch (err) {
                          if (activeTab.current === "add") {
                            setNotice({
                              kind: "error",
                              text: err instanceof Error ? err.message : "Upload failed.",
                            });
                          }
                        } finally {
                          setImporting(false);
                          importPending.current = false;
                        }
                      }}
                    >
                      <div className="field">
                        <span className="field-label">Paper file</span>
                        <label className="file-drop">
                          <input
                            type="file"
                            ref={fileInput}
                            disabled={importing}
                            accept=".pdf,.txt,.md,.html"
                            onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                          />
                          <span className="file-drop-icon" aria-hidden="true">
                            <Icon name={uploadFile ? "check" : "upload"} size={28} />
                          </span>
                          <span className="file-drop-title">
                            {uploadFile ? uploadFile.name : "Drop in a paper, or click to browse"}
                          </span>
                          <span className="file-drop-sub">
                            {uploadFile
                              ? `${Math.max(1, Math.round(uploadFile.size / 1024))} KB · click to choose a different file`
                              : "PDF, Markdown, HTML, or plain text"}
                          </span>
                        </label>
                      </div>

                      <div className="field">
                        <label className="field-label" htmlFor="upload-title">
                          Title <span className="label-optional">(optional)</span>
                        </label>
                        <input
                          id="upload-title"
                          className="input"
                          value={uploadTitle}
                          disabled={importing}
                          onChange={(e) => setUploadTitle(e.target.value)}
                          placeholder="Leave blank to detect it automatically"
                        />
                      </div>

                      <div className="field">
                        <label className="field-label" htmlFor="upload-category">
                          Subject area
                        </label>
                        <div className="select-wrap">
                          <select
                            id="upload-category"
                            className="select"
                            value={uploadCategory}
                            disabled={importing}
                            onChange={(e) => setUploadCategory(e.target.value)}
                          >
                            {UPLOAD_CATEGORIES.map((code) => (
                              <option key={code} value={code}>
                                {getCategoryMeta(code).label} ({code})
                              </option>
                            ))}
                          </select>
                          <Icon name="chevronDown" size={18} className="select-caret" />
                        </div>
                      </div>

                      <button className="btn btn-primary" type="submit" disabled={importing || !uploadFile}>
                        {importing ? (
                          <>
                            <Spinner light /> Uploading &amp; indexing…
                          </>
                        ) : (
                          <>
                            Upload &amp; index paper <Icon name="arrowRight" size={18} />
                          </>
                        )}
                      </button>
                    </form>
                  )}
                </div>
              </section>

              <aside className="steps-note" aria-labelledby="steps-heading">
                <span className="tape tape-small" aria-hidden="true" />
                <span className="section-kicker">From file to footnote</span>
                <h2 id="steps-heading">What happens next?</h2>
                <ol className="steps-list">
                  <li>
                    <span className="step-num" aria-hidden="true">
                      1
                    </span>
                    <div>
                      <strong>Read &amp; clean</strong>
                      <p>Text is pulled from the paper and split into section-aware passages.</p>
                    </div>
                  </li>
                  <li>
                    <span className="step-num" aria-hidden="true">
                      2
                    </span>
                    <div>
                      <strong>Index &amp; summarize</strong>
                      <p>Embeddings, a structured summary, and related work are prepared.</p>
                    </div>
                  </li>
                  <li>
                    <span className="step-num" aria-hidden="true">
                      3
                    </span>
                    <div>
                      <strong>Ready to question</strong>
                      <p>Ask anything about it — answers cite the retrieved passages.</p>
                    </div>
                  </li>
                </ol>
                <p className="steps-foot">The new paper lands on your shelf right away.</p>
              </aside>
            </div>
          </>
        )}

        {/* ── CLASSIFY ─────────────────────────────────────── */}
        {tab === "classify" && (
          <>
            <PageIntro
              kicker="Shelf sorter"
              title="Which shelf does this paper belong on?"
              subtitle={`Paste a title and abstract. A TF-IDF classifier trained on ${data?.classifier_source ?? "the indexed library"} predicts the primary arXiv subject and shows its confidence.`}
              note="TF-IDF + classic ML"
              noteIcon="classify"
            />

            <div className="classify-layout">
              <section className="panel classify-panel" aria-label="Classify a paper">
                <form
                  className="stack-form"
                  onSubmit={async (e) => {
                    e.preventDefault();
                    if (predicting || !predTitle.trim() || !predAbstract.trim()) return;
                    const request = ++predictionRequest.current;
                    setPredicting(true);
                    setPrediction(null);
                    setNotice(null);
                    try {
                      const res = await predictCategory(predTitle.trim(), predAbstract.trim());
                      if (request === predictionRequest.current) setPrediction(res);
                    } catch (err) {
                      if (request === predictionRequest.current && activeTab.current === "classify") {
                        setNotice({
                          kind: "error",
                          text: err instanceof Error ? err.message : "Prediction failed.",
                        });
                      }
                    } finally {
                      if (request === predictionRequest.current) setPredicting(false);
                    }
                  }}
                >
                  <div className="field">
                    <label className="field-label" htmlFor="pred-title">
                      Paper title
                    </label>
                    <input
                      id="pred-title"
                      className="input"
                      value={predTitle}
                      onChange={(e) => {
                        setPredTitle(e.target.value);
                        clearPrediction();
                      }}
                      maxLength={500}
                      placeholder="Enter the paper title"
                      required
                    />
                  </div>

                  <div className="field">
                    <label className="field-label" htmlFor="pred-abstract">
                      Abstract
                    </label>
                    <textarea
                      id="pred-abstract"
                      className="textarea"
                      rows={6}
                      value={predAbstract}
                      onChange={(e) => {
                        setPredAbstract(e.target.value);
                        clearPrediction();
                      }}
                      maxLength={10000}
                      placeholder="Paste the paper abstract"
                      required
                    />
                    <span className="field-hint">
                      More detail gives the classifier more to work with.
                    </span>
                  </div>

                  <button
                    className="btn btn-primary"
                    type="submit"
                    disabled={predicting || !predTitle.trim() || !predAbstract.trim()}
                  >
                    {predicting ? (
                      <>
                        <Spinner light /> Comparing with training papers…
                      </>
                    ) : (
                      <>
                        <Icon name="classify" size={18} /> Predict subject
                      </>
                    )}
                  </button>
                </form>

                {prediction && (
                  <div className="prediction-card" role="status" aria-live="polite">
                    <div className="prediction-result-head">
                      <div>
                        <span className="section-kicker">Best match</span>
                        <h3 className="prediction-cat">
                          <span
                            className="cat-dot"
                            style={{ background: getCategoryMeta(prediction.predicted_category).color }}
                          />
                          {getCategoryMeta(prediction.predicted_category).label}
                        </h3>
                        <p className="prediction-code">
                          <code>{prediction.predicted_category}</code> · predicted primary subject
                        </p>
                      </div>
                      <div
                        className="confidence-stamp"
                        aria-label={`${Math.round(prediction.confidence * 100)} percent confidence`}
                      >
                        <span className="confidence-num">{Math.round(prediction.confidence * 100)}%</span>
                        <span className="confidence-word">confident</span>
                      </div>
                    </div>

                    <div className="bars prediction-bars">
                      {prediction.scores.map((s) => {
                        const meta = getCategoryMeta(s.category);
                        return (
                          <div key={s.category} className="bar-row">
                            <span className="bar-name">{meta.label}</span>
                            <div className="bar-track" aria-hidden="true">
                              <div
                                className="bar-fill"
                                style={{
                                  width: `${s.probability * 100}%`,
                                  background: meta.color,
                                }}
                              />
                            </div>
                            <span className="bar-num">{Math.round(s.probability * 100)}%</span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </section>

              <aside className="examples-note" aria-labelledby="examples-heading">
                <span className="tape tape-small tape-mint" aria-hidden="true" />
                <span className="section-kicker">No abstract handy?</span>
                <h2 id="examples-heading">Try a sample</h2>
                <p>Load an example into the form and watch how the classifier reads it.</p>
                <div className="preset-list">
                  {CLASSIFY_PRESETS.map((preset) => {
                    const isLoaded = predTitle === preset.title && predAbstract === preset.abstract;
                    return (
                      <button
                        key={preset.label}
                        type="button"
                        className={`preset-card ${isLoaded ? "is-loaded" : ""}`}
                        onClick={() => {
                          setPredTitle(preset.title);
                          setPredAbstract(preset.abstract);
                          clearPrediction();
                          setNotice(null);
                        }}
                      >
                        <span className="preset-tag">{preset.label}</span>
                        <span className="preset-title">{preset.title}</span>
                        <span className="preset-go">
                          {isLoaded ? "Loaded in the form" : "Use this example"}
                          <Icon name={isLoaded ? "check" : "arrowRight"} size={16} />
                        </span>
                      </button>
                    );
                  })}
                </div>
                {data?.classifier_metrics?.model_comparison && (
                  <div className="model-comp-card">
                    <span className="section-kicker">Cross-validation benchmark</span>
                    <h3>{data.classifier_metrics.n_splits}-fold model comparison</h3>
                    <div className="model-comp-list">
                      {Object.entries(data.classifier_metrics.model_comparison)
                        .sort(([, a], [, b]) => b.macro_f1 - a.macro_f1)
                        .map(([name, scores]) => {
                          const isWinner = name === data.classifier_metrics?.best_model;
                          return (
                            <div
                              key={name}
                              className={`model-comp-row ${isWinner ? "is-winner" : ""}`}
                            >
                              <span className="model-comp-name">
                                {name}
                                {isWinner && <span className="winner-badge">Best</span>}
                              </span>
                              <span className="model-comp-score mono">
                                F1 {(scores.macro_f1 * 100).toFixed(1)}% · Acc {(scores.accuracy * 100).toFixed(1)}%
                              </span>
                            </div>
                          );
                        })}
                    </div>
                  </div>
                )}
              </aside>
            </div>
          </>
        )}
      </main>

      <footer className="site-footer">
        <div className="footer-inner">
          <div className="footer-brand">
            <span className="footer-mark" aria-hidden="true">
              <Icon name="reader" size={18} />
            </span>
            <span>
              <strong>Margin.</strong>
              <small>AI Research Paper Assistant</small>
            </span>
          </div>
          <p className="footer-note">
            Retrieve. Ground. Cite.
            <span> A little clarity for your next big idea.</span>
          </p>
          <span className="footer-tags" aria-hidden="true">
            FastAPI · Next.js · OpenRouter free models
          </span>
        </div>
      </footer>

      <nav className="mobile-nav" aria-label="Primary navigation">
        {NAV_ITEMS.map((item) => (
          <button
            key={item.key}
            type="button"
            className={`mobile-nav-item ${tab === item.key ? "is-active" : ""}`}
            aria-current={tab === item.key ? "page" : undefined}
            onClick={() => goToTab(item.key)}
          >
            <span className="mobile-nav-icon" aria-hidden="true">
              <Icon name={item.icon} size={21} />
            </span>
            <span>{item.shortLabel}</span>
          </button>
        ))}
      </nav>
    </>
  );
}
