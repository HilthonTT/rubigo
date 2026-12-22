"use client";

import { useRef } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { docs } from "@/lib/docs";

/** Normalises a pathname to the trailing-slash form used in lib/docs.ts. */
function normalise(path: string): string {
  return path.endsWith("/") ? path : `${path}/`;
}

export function DocsNav({ onNavigate }: { onNavigate?: () => void }) {
  const pathname = normalise(usePathname());
  return (
    <nav aria-label="Documentation" className="space-y-6 text-sm">
      {docs.map((section) => (
        <div key={section.title}>
          <p className="mb-1.5 px-2.5 text-xs font-semibold uppercase tracking-wider text-muted">
            {section.title}
          </p>
          <ul className="space-y-0.5">
            {section.pages.map((page) => {
              const active = pathname === page.href;
              return (
                <li key={page.href}>
                  <Link
                    href={page.href}
                    onClick={onNavigate}
                    aria-current={active ? "page" : undefined}
                    className={
                      active
                        ? "block rounded-lg bg-chip px-2.5 py-1.5 font-semibold"
                        : "block rounded-lg px-2.5 py-1.5 text-soft transition hover:bg-chip/60 hover:text-ink"
                    }
                  >
                    {page.title}
                  </Link>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </nav>
  );
}

/** The sidebar, folded into a disclosure on small screens. */
export function MobileDocsNav() {
  const details = useRef<HTMLDetailsElement>(null);
  return (
    <details ref={details} className="panel group mb-8 lg:hidden">
      <summary className="cursor-pointer list-none px-4 py-3 font-semibold">
        <span className="mr-2 inline-block transition group-open:rotate-90">›</span>
        Documentation menu
      </summary>
      <div className="border-t border-line p-4">
        {/* The layout outlives a navigation, so the menu has to be closed by hand. */}
        <DocsNav onNavigate={() => details.current?.removeAttribute("open")} />
      </div>
    </details>
  );
}
