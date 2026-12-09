"use client";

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
          <p className="mb-2 font-mono text-xs font-bold uppercase tracking-wider text-muted">
            {section.title}
          </p>
          <ul className="space-y-0.5 border-l-2 border-line">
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
                        ? "-ml-0.5 block border-l-2 border-rust py-1 pl-3.5 font-semibold text-rust-dark"
                        : "-ml-0.5 block border-l-2 border-transparent py-1 pl-3.5 hover:border-ink"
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
  return (
    <details className="group mb-8 rounded-lg border-2 border-ink bg-card shadow-block lg:hidden">
      <summary className="cursor-pointer list-none px-4 py-3 font-semibold">
        <span className="mr-2 inline-block transition group-open:rotate-90">›</span>
        Documentation menu
      </summary>
      <div className="border-t-2 border-ink p-4">
        <DocsNav />
      </div>
    </details>
  );
}
