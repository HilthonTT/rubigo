"use client";

import { useRef, type ComponentPropsWithoutRef } from "react";
import { CopyButton } from "./copy-button";

/** A highlighted code block with a copy button; replaces `pre` in MDX. */
export function CodeBlock(props: ComponentPropsWithoutRef<"pre">) {
  const pre = useRef<HTMLPreElement>(null);
  return (
    <div className="code-block">
      <pre ref={pre} {...props} />
      <CopyButton text={() => pre.current?.textContent ?? ""} label="Copy code" className="copy-code" />
    </div>
  );
}
