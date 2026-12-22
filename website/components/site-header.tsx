import Link from "next/link";
import { asset, site } from "@/lib/docs";
import { GitHubIcon } from "./icons";
import { Search } from "./search";
import { ThemeToggle } from "./theme";

const links = [
  { href: "/#features", label: "Features", wide: true },
  { href: "/#code", label: "Code", wide: true },
  { href: "/docs/", label: "Docs", wide: false },
  { href: "/docs/cli/", label: "CLI", wide: true },
];

export function SiteHeader() {
  return (
    <header className="sticky top-0 z-40 border-b border-line bg-page/85 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-7xl items-center gap-3 px-4 sm:gap-6 sm:px-6">
        <Link href="/" className="flex items-center gap-2.5 text-lg font-bold tracking-tight">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={asset("/media/logo.svg")} alt="" width={32} height={32} className="size-8" />
          {site.name}
        </Link>
        <Search />
        <nav aria-label="Main" className="ml-auto flex items-center gap-1 text-sm font-medium">
          {links.map((link) => (
            <Link
              key={link.href}
              href={link.href}
              className={`rounded-lg px-3 py-2 text-soft transition hover:text-ink ${link.wide ? "hidden md:block" : ""}`}
            >
              {link.label}
            </Link>
          ))}
          <span className="mx-1 hidden h-5 border-l border-line sm:block" />
          <ThemeToggle />
          <a href={site.repo} aria-label="Rubigo on GitHub" className="icon-btn">
            <GitHubIcon className="size-[1.15rem]" />
          </a>
        </nav>
      </div>
    </header>
  );
}
