"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { ArrowLeft, ArrowRight } from "lucide-react";
import { allPages, site } from "@/lib/docs";

export function DocsPager() {
  const raw = usePathname();
  const pathname = raw.endsWith("/") ? raw : `${raw}/`;
  const index = allPages.findIndex((page) => page.href === pathname);
  const previous = index > 0 ? allPages[index - 1] : undefined;
  const next = index >= 0 && index < allPages.length - 1 ? allPages[index + 1] : undefined;
  const source = pathname === "/docs/" ? "page.mdx" : `${pathname.slice("/docs/".length)}page.mdx`;

  return (
    <div className="mt-16 space-y-6">
      <div className="grid gap-4 sm:grid-cols-2">
        {previous ? (
          <Link
            href={previous.href}
            className="panel p-4"
          >
            <span className="flex items-center gap-1 text-xs text-muted">
              <ArrowLeft className="size-3.5" /> Previous
            </span>
            <span className="font-semibold">{previous.title}</span>
          </Link>
        ) : (
          <span />
        )}
        {next && (
          <Link
            href={next.href}
            className="panel p-4 text-right"
          >
            <span className="flex items-center justify-end gap-1 text-xs text-muted">
              Next <ArrowRight className="size-3.5" />
            </span>
            <span className="font-semibold">{next.title}</span>
          </Link>
        )}
      </div>
      <p className="text-sm text-muted">
        Found a mistake?{" "}
        <a
          href={`${site.repo}/edit/main/website/app/docs/${source}`}
          className="underline underline-offset-2 hover:text-ink"
        >
          Edit this page on GitHub
        </a>
        .
      </p>
    </div>
  );
}
