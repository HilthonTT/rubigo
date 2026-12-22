import Link from "next/link";
import { site } from "@/lib/docs";

export function SiteFooter() {
  return (
    <footer className="border-t border-line">
      <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-8 text-sm sm:flex-row sm:items-center sm:px-6">
        <p>
          <span className="font-bold">{site.name}</span>
          <span className="text-muted"> · MIT licensed · machine learning in pure Rust</span>
        </p>
        <nav className="flex gap-5 sm:ml-auto">
          <Link href="/docs/" className="text-soft transition hover:text-ink">
            Docs
          </Link>
          <a href={`${site.repo}/blob/main/CHANGELOG.md`} className="text-soft transition hover:text-ink">
            Changelog
          </a>
          <a href={site.repo} className="text-soft transition hover:text-ink">
            GitHub
          </a>
        </nav>
      </div>
    </footer>
  );
}
