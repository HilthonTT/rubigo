import type { MDXComponents } from "mdx/types";
import type { ComponentPropsWithoutRef } from "react";
import Link from "next/link";
import { CodeBlock } from "@/components/code-block";
import { asset } from "@/lib/docs";

// Internal links go through next/link so they pick up the base path (/rubigo on GitHub
// Pages); images under /media get it prepended by hand.
function Anchor({ href = "", ...props }: ComponentPropsWithoutRef<"a">) {
  if (href.startsWith("/")) {
    return <Link href={href} {...props} />;
  }
  return <a href={href} {...props} />;
}

function Image({ src, alt = "", ...props }: ComponentPropsWithoutRef<"img">) {
  const resolved = typeof src === "string" && src.startsWith("/") ? asset(src) : src;
  // eslint-disable-next-line @next/next/no-img-element
  return <img src={resolved} alt={alt} loading="lazy" className="rounded-xl border border-line" {...props} />;
}

const components: MDXComponents = {
  a: Anchor,
  img: Image,
  pre: CodeBlock,
};

export function useMDXComponents(): MDXComponents {
  return components;
}
