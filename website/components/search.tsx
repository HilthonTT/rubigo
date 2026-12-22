"use client";

import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Search as SearchIcon } from "lucide-react";
import { asset } from "@/lib/docs";
import { search, type SearchEntry } from "@/lib/search";

/** Full-text search over the documentation, opened with the button, Ctrl+K or "/". */
export function Search() {
  const router = useRouter();
  const dialog = useRef<HTMLDialogElement>(null);
  const [entries, setEntries] = useState<SearchEntry[]>();
  const [failed, setFailed] = useState(false);
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState(0);
  const results = search(entries ?? [], query);

  async function open() {
    if (dialog.current?.open) return;
    dialog.current?.showModal();
    if (entries) return;
    try {
      const response = await fetch(asset("/search.json"));
      if (!response.ok) throw new Error(response.statusText);
      setEntries(await response.json());
      setFailed(false);
    } catch {
      setFailed(true);
    }
  }

  function close() {
    dialog.current?.close();
  }

  useEffect(() => {
    function onKey(event: globalThis.KeyboardEvent) {
      const typing = (event.target as HTMLElement).closest?.("input, textarea, select, [contenteditable]");
      const shortcut = (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k";
      if (shortcut || (event.key === "/" && !typing)) {
        event.preventDefault();
        void open();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  function onInputKey(event: KeyboardEvent) {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (results.length === 0) return;
      const next = (selected + (event.key === "ArrowDown" ? 1 : -1) + results.length) % results.length;
      setSelected(next);
      document.getElementById(`search-${next}`)?.scrollIntoView({ block: "nearest" });
    } else if (event.key === "Enter" && results[selected]) {
      event.preventDefault();
      router.push(results[selected].href);
      close();
    }
  }

  let status = "";
  if (failed) status = "The search index could not be loaded.";
  else if (query.trim() && !entries) status = "Loading…";
  else if (query.trim() && results.length === 0) status = `No results for “${query.trim()}”.`;
  else if (!query.trim()) status = "Search every documentation page, including the code samples.";

  return (
    <>
      <button
        type="button"
        onClick={open}
        aria-label="Search the documentation"
        className="flex h-9 items-center gap-2 rounded-lg px-2.5 text-sm text-muted transition hover:text-ink sm:border sm:border-line sm:bg-card sm:hover:border-edge"
      >
        <SearchIcon className="size-4" />
        <span className="hidden sm:inline">Search</span>
        <kbd className="ml-3 hidden rounded border border-line px-1.5 font-mono text-xs md:inline">Ctrl K</kbd>
      </button>
      <dialog
        ref={dialog}
        aria-label="Search the documentation"
        onClick={(event) => event.target === event.currentTarget && close()}
        onClose={() => {
          setQuery("");
          setSelected(0);
        }}
        className="mx-auto mt-[12vh] w-[min(40rem,calc(100vw-2rem))] overflow-hidden rounded-2xl border border-line bg-card text-ink shadow-window backdrop:bg-black/50"
      >
        <div className="flex items-center gap-3 border-b border-line px-4">
          <SearchIcon className="size-4 shrink-0 text-muted" />
          <input
            autoFocus
            type="text"
            role="combobox"
            aria-label="Search"
            aria-expanded={results.length > 0}
            aria-controls="search-results"
            aria-activedescendant={results[selected] ? `search-${selected}` : undefined}
            autoComplete="off"
            spellCheck={false}
            placeholder="Search the docs"
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setSelected(0);
            }}
            onKeyDown={onInputKey}
            className="h-13 w-full bg-transparent outline-none placeholder:text-muted"
          />
          <button type="button" onClick={close} className="rounded border border-line px-1.5 font-mono text-xs text-muted">
            Esc
          </button>
        </div>
        <ul id="search-results" role="listbox" aria-label="Results" className="max-h-[55vh] overflow-y-auto p-2 empty:hidden">
          {results.map((result, i) => (
            <li key={result.href} id={`search-${i}`} role="option" aria-selected={i === selected}>
              <Link
                href={result.href}
                tabIndex={-1}
                onClick={close}
                onMouseMove={() => setSelected(i)}
                className={`block rounded-lg px-3 py-2 ${i === selected ? "bg-chip" : ""}`}
              >
                <span className="block text-sm font-semibold">
                  {result.page}
                  {result.heading && <span className="font-normal text-soft"> › {result.heading}</span>}
                </span>
                <span className="block truncate text-xs text-muted">{result.excerpt}</span>
              </Link>
            </li>
          ))}
        </ul>
        <p role="status" className="px-5 py-4 text-sm text-muted empty:hidden">
          {status}
        </p>
      </dialog>
    </>
  );
}
