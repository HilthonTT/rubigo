/** One section of a documentation page: the text under a heading (or before the first one). */
export type SearchEntry = { page: string; heading: string; href: string; text: string };
export type SearchResult = SearchEntry & { excerpt: string };

/**
 * Sections containing every word of the query. Matches in titles rank above those in text, and
 * the words side by side ("class weight", also as `class_weight`) above the words apart.
 */
export function search(entries: SearchEntry[], query: string, limit = 10): SearchResult[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];
  const phrase = words.join(" ");
  const found: { entry: SearchEntry; score: number }[] = [];
  for (const entry of entries) {
    const page = entry.page.toLowerCase();
    const heading = entry.heading.toLowerCase();
    const text = entry.text.toLowerCase();
    let score = 0;
    for (const word of words) {
      const here =
        (page.includes(word) ? (heading ? 2 : 8) : 0) +
        (heading.includes(word) ? 6 : 0) +
        (text.includes(word) ? 1 : 0);
      if (here === 0) {
        score = 0;
        break;
      }
      score += here;
    }
    if (score > 0 && words.length > 1 && text.replaceAll("_", " ").includes(phrase)) score += 4;
    if (score > 0) found.push({ entry, score });
  }
  return found
    .sort((a, b) => b.score - a.score)
    .slice(0, limit)
    .map(({ entry }) => ({ ...entry, excerpt: excerpt(entry.text, [phrase, ...words]) }));
}

/** The text around the first of the terms that occurs in it. */
function excerpt(text: string, terms: string[]): string {
  const lower = text.toLowerCase().replaceAll("_", " ");
  const at = terms.map((term) => lower.indexOf(term)).find((i) => i >= 0) ?? 0;
  const start = at > 30 ? text.indexOf(" ", at - 30) + 1 : 0;
  return (start > 0 ? "…" : "") + text.slice(start, start + 160);
}
