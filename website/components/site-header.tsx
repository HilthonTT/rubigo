import Link from "next/link";
import { asset, site } from "@/lib/docs";
import { GitHubIcon } from "./icons";

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-40 border-b-2 border-ink bg-paper/90 backdrop-blur">
      <div className="mx-auto flex h-16 max-w-7xl items-center gap-6 px-4 sm:px-6">
        <Link href="/" className="flex items-center gap-2.5 font-mono text-lg font-bold tracking-tight">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={asset("/media/logo.svg")} alt="" width={32} height={32} className="size-8" />
          {site.name}
        </Link>
        <nav className="ml-auto flex items-center gap-1 text-sm font-medium sm:gap-2">
          <Link href="/#features" className="hidden rounded-md px-3 py-2 hover:bg-sand sm:block">
            Features
          </Link>
          <Link href="/#code" className="hidden rounded-md px-3 py-2 hover:bg-sand sm:block">
            Code
          </Link>
          <Link href="/docs/" className="rounded-md px-3 py-2 hover:bg-sand">
            Docs
          </Link>
          <Link href="/docs/cli/" className="rounded-md px-3 py-2 hover:bg-sand">
            CLI
          </Link>
          <a
            href={site.repo}
            className="ml-1 inline-flex items-center gap-2 rounded-md border-2 border-ink bg-card px-3 py-1.5 shadow-block transition hover:-translate-y-px"
          >
            <GitHubIcon className="size-4" />
            <span className="hidden sm:inline">GitHub</span>
          </a>
        </nav>
      </div>
    </header>
  );
}
