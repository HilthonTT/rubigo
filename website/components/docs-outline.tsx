"use client";

import { useEffect, useState } from "react";
import { usePathname } from "next/navigation";

type Heading = { id: string; text: string; nested: boolean };

/** "On this page": the headings of the current article, with the one being read marked. */
export function DocsOutline() {
  const pathname = usePathname();
  const [headings, setHeadings] = useState<Heading[]>([]);
  const [active, setActive] = useState("");

  useEffect(() => {
    const nodes = [...document.querySelectorAll<HTMLElement>("article :is(h2, h3)[id]")];
    setHeadings(
      nodes.map((node) => ({
        id: node.id,
        text: node.textContent ?? "",
        nested: node.tagName === "H3",
      })),
    );

    function mark() {
      // The last heading above this line is the one being read.
      const read = nodes.filter((node) => node.getBoundingClientRect().top < 120);
      const page = document.documentElement;
      const atEnd = window.scrollY > 0 && window.scrollY + window.innerHeight >= page.scrollHeight - 2;
      setActive((atEnd ? nodes.at(-1) : read.at(-1))?.id ?? "");
    }
    mark();
    window.addEventListener("scroll", mark, { passive: true });
    return () => window.removeEventListener("scroll", mark);
  }, [pathname]);

  if (headings.length < 2) return null;
  return (
    <nav aria-label="On this page" className="border-l border-line pl-4 text-sm">
      <p className="mb-2 font-semibold">On this page</p>
      <ul className="space-y-1.5">
        {headings.map((heading) => (
          <li key={heading.id} className={heading.nested ? "pl-3" : undefined}>
            <a
              href={`#${heading.id}`}
              aria-current={heading.id === active ? "location" : undefined}
              className={heading.id === active ? "font-medium" : "text-muted transition hover:text-ink"}
            >
              {heading.text}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}
