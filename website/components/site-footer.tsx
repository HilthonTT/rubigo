import Link from "next/link";
import { site } from "@/lib/docs";

export function SiteFooter() {
  return (
    <footer className="border-t-2 border-ink bg-sand">
      <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-8 text-sm sm:flex-row sm:items-center sm:px-6">
        <p>
          <span className="font-mono font-bold">{site.name}</span>
          <span className="text-muted"> · MIT licensed · machine learning in pure Rust</span>
        </p>
        <nav className="flex gap-5 sm:ml-auto">
          <Link href="/docs/" className="hover:text-rust-dark">
            Docs
          </Link>
          <a href={`${site.repo}/blob/main/CHANGELOG.md`} className="hover:text-rust-dark">
            Changelog
          </a>
          <a href={site.repo} className="hover:text-rust-dark">
            GitHub
          </a>
        </nav>
      </div>
    </footer>
  );
}
