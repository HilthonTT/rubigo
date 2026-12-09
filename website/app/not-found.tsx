import Link from "next/link";

export default function NotFound() {
  return (
    <main className="mx-auto max-w-xl px-6 py-24 text-center">
      <p className="font-mono text-sm text-rust-dark">404</p>
      <h1 className="mt-2 text-4xl font-extrabold tracking-tight">This page rusted away.</h1>
      <p className="mt-4 text-muted">The page you were looking for does not exist.</p>
      <Link
        href="/docs/"
        className="mt-8 inline-block rounded-md border-2 border-ink bg-rust px-5 py-2.5 font-semibold text-paper shadow-block"
      >
        Read the docs
      </Link>
    </main>
  );
}
