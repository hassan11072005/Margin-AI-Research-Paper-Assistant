export interface CategoryMeta {
  label: string;
  short: string;
  color: string;
}

const CATEGORY_MAP: Record<string, CategoryMeta> = {
  "cs.AI": { label: "AI & Reasoning", short: "AI", color: "#C84B2B" },
  "cs.CL": { label: "Language (NLP)", short: "NLP", color: "#1D7A78" },
  "cs.CV": { label: "Computer Vision", short: "Vision", color: "#4C7A36" },
  "cs.LG": { label: "Machine Learning", short: "ML", color: "#9A6A1B" },
  "cs.IR": { label: "Search & Retrieval", short: "Search", color: "#5851A3" },
  "stat.ML": { label: "Statistical ML", short: "Stat ML", color: "#586471" },
};

const FALLBACK_COLORS = ["#1D7A78", "#C84B2B", "#4C7A36", "#9A6A1B", "#5851A3"];

export function getCategoryMeta(code: string): CategoryMeta {
  const known = CATEGORY_MAP[code];
  if (known) return known;
  return {
    label: code,
    short: code,
    color: FALLBACK_COLORS[code.length % FALLBACK_COLORS.length],
  };
}

export function formatAuthors(authors: string[], max = 3): string {
  if (authors.length <= max) return authors.join(", ");
  return `${authors.slice(0, max).join(", ")} et al.`;
}
