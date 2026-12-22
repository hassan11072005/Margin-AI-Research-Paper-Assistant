export interface Source {
  n: number;
  doc_id: string;
  title: string | null;
  chunk: number;
  score: number;
  text: string;
  start: number;
  end: number;
  heading: string | null;
}

export interface AnswerMeta {
  provider: "openrouter" | "extractive";
  model: string | null;
  fallback: boolean;
  warning: string | null;
}

export interface QueryResponse {
  answer: string;
  citations: number[];
  sources: Source[];
  meta?: AnswerMeta;
}

export interface PaperItem {
  id: string;
  title: string;
  authors: string[];
  categories: string[];
  primary_category: string;
  year: number;
  abstract: string;
  arxiv_url: string;
  cluster_id: number;
  x: number;
  y: number;
}

export interface EdaStats {
  total_papers: number;
  avg_abstract_words: number;
  category_counts: Array<{ category: string; count: number }>;
  year_counts: Array<{ year: number; count: number }>;
  top_keywords: Array<{ term: string; count: number }>;
}

export interface PapersResponse {
  papers: PaperItem[];
  eda: EdaStats;
  silhouette_score: number | null;
  classifier_source?: string | null;
  classifier_metrics: {
    accuracy: number;
    macro_f1: number;
    best_model?: string;
    model_comparison?: Record<string, { accuracy: number; macro_f1: number }>;
    n_splits: number;
    n_papers: number;
    classes: string[];
  } | null;
}

export interface StructuredSummary {
  paper_id: string;
  title: string;
  problem: string;
  method: string;
  dataset: string;
  results: string;
  limitations: string;
}

export interface CategoryPredictionResponse {
  predicted_category: string;
  confidence: number;
  scores: Array<{ category: string; probability: number }>;
}

export interface RelatedPaper {
  id: string;
  title: string;
  primary_category: string;
  year: number;
  score: number;
}

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function parseError(res: Response): Promise<never> {
  let detail = `Request failed with ${res.status}`;
  try {
    const data = (await res.json()) as { error?: { message?: unknown }; detail?: unknown };
    if (typeof data.error?.message === "string") detail = data.error.message;
    else if (typeof data.detail === "string") detail = data.detail;
  } catch {
    /* non-JSON error */
  }
  throw new Error(detail);
}

async function get<T>(path: string, base = API_URL, fetchImpl: typeof fetch = fetch): Promise<T> {
  const res = await fetchImpl(`${base}${path}`);
  if (!res.ok) return parseError(res);
  return (await res.json()) as T;
}

async function post<T>(path: string, body: unknown, base = API_URL, fetchImpl: typeof fetch = fetch): Promise<T> {
  const res = await fetchImpl(`${base}${path}`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) return parseError(res);
  return (await res.json()) as T;
}

export function ingest(docId: string, text: string, title?: string, base?: string, fetchImpl?: typeof fetch) {
  return post<{ doc_id: string; chunks: number }>("/ingest", { doc_id: docId, text, title }, base, fetchImpl);
}

export function query(question: string, k = 4, base?: string, fetchImpl?: typeof fetch) {
  return post<QueryResponse>("/query", { question, k }, base, fetchImpl);
}

export function fetchPapers(
  params?: { category?: string; q?: string; year?: number },
  base?: string,
  fetchImpl?: typeof fetch,
) {
  const qs = new URLSearchParams();
  if (params?.category) qs.set("category", params.category);
  if (params?.q) qs.set("q", params.q);
  if (params?.year) qs.set("year", String(params.year));
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return get<PapersResponse>(`/papers${suffix}`, base, fetchImpl);
}

export async function uploadArxivId(arxivId: string, base = API_URL) {
  const form = new FormData();
  form.append("arxiv_id", arxivId);
  const res = await fetch(`${base}/papers/upload`, { method: "POST", body: form });
  if (!res.ok) return parseError(res);
  return (await res.json()) as { paper_id: string; title: string; chunks: number };
}

export async function uploadPaperFile(file: File, title?: string, primaryCategory = "cs.AI", base = API_URL) {
  const form = new FormData();
  form.append("file", file);
  if (title) form.append("title", title);
  form.append("primary_category", primaryCategory);
  const res = await fetch(`${base}/papers/upload`, { method: "POST", body: form });
  if (!res.ok) return parseError(res);
  return (await res.json()) as { paper_id: string; title: string; chunks: number };
}

export function fetchPaperSummary(paperId: string, base?: string, fetchImpl?: typeof fetch) {
  return get<StructuredSummary>(`/papers/${encodeURIComponent(paperId)}/summary`, base, fetchImpl);
}

export function askPaper(
  paperId: string,
  question: string,
  mode: "vector" | "keyword" | "hybrid" = "hybrid",
  k = 4,
  base?: string,
  fetchImpl?: typeof fetch,
) {
  return post<QueryResponse>(
    `/papers/${encodeURIComponent(paperId)}/ask`,
    { question, mode, k },
    base,
    fetchImpl,
  );
}

export function predictCategory(title: string, abstract: string, base?: string, fetchImpl?: typeof fetch) {
  return post<CategoryPredictionResponse>("/predict-category", { title, abstract }, base, fetchImpl);
}

export function fetchRelatedPapers(paperId: string, k = 4, base?: string, fetchImpl?: typeof fetch) {
  return get<{ paper_id: string; related: RelatedPaper[] }>(
    `/papers/${encodeURIComponent(paperId)}/related?k=${k}`,
    base,
    fetchImpl,
  );
}

/** Split an answer like "Foo [1] bar [2]" into text and citation parts for rendering. */
export function splitCitations(answer: string): Array<{ text: string } | { cite: number }> {
  const parts: Array<{ text: string } | { cite: number }> = [];
  const re = /\[(\d+)\]/g;
  let last = 0;
  for (const m of answer.matchAll(re)) {
    const i = m.index ?? 0;
    if (i > last) parts.push({ text: answer.slice(last, i) });
    parts.push({ cite: Number(m[1]) });
    last = i + m[0].length;
  }
  if (last < answer.length) parts.push({ text: answer.slice(last) });
  return parts;
}
