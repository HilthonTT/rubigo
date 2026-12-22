import { readFile } from "node:fs/promises";
import { join } from "node:path";
import GithubSlugger from "github-slugger";
import { allPages } from "@/lib/docs";
import type { SearchEntry } from "@/lib/search";

// The search index, written to out/search.json at build time.
export const dynamic = "force-static";

export async function GET() {
  const pages = await Promise.all(
    allPages.map(async ({ title, href }) => {
      const source = await readFile(join(process.cwd(), "app", href, "page.mdx"), "utf8");
      return sections(title, href, source);
    }),
  );
  return Response.json(pages.flat());
}

/** Splits an MDX page at its headings, with the same ids as rehype-slug gives them. */
function sections(page: string, href: string, source: string): SearchEntry[] {
  const slugger = new GithubSlugger();
  const entries: SearchEntry[] = [{ page, heading: "", href, text: "" }];
  let fenced = false;
  for (const line of source.replace(/^export const metadata = \{[\s\S]*?\};?$/m, "").split("\n")) {
    if (line.trimStart().startsWith("```")) {
      fenced = !fenced;
      continue;
    }
    const heading = fenced ? null : /^(#{1,6})\s+(.*)$/.exec(line);
    if (heading) {
      const text = plain(heading[2]);
      const id = slugger.slug(text);
      if (heading[1].length > 1) entries.push({ page, heading: text, href: `${href}#${id}`, text: "" });
    } else {
      entries[entries.length - 1].text += ` ${fenced ? line : plain(line)}`;
    }
  }
  return entries.map((entry) => ({ ...entry, text: entry.text.replace(/\s+/g, " ").trim() }));
}

/** Markdown without its links, emphasis, code marks and table rules. */
function plain(line: string): string {
  if (/^\s*\|[\s|:-]+\|\s*$/.test(line)) return "";
  return line
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\*\*|`/g, "")
    .replace(/(^|\s)\*(\S[^*]*)\*/g, "$1$2")
    .replace(/^\s*\||\|\s*$/g, "")
    .replace(/\s\|\s/g, " · ")
    .trim();
}
