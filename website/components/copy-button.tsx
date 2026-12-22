"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";

/** Copies what `text` returns, and shows a tick for a moment. */
export function CopyButton({
  text,
  label,
  className = "",
}: {
  text: () => string;
  label: string;
  className?: string;
}) {
  const [copied, setCopied] = useState(false);

  async function copy() {
    try {
      await navigator.clipboard.writeText(text());
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard access can be refused (insecure context); the text stays selectable.
    }
  }

  return (
    <button
      type="button"
      onClick={copy}
      aria-label={copied ? "Copied" : label}
      className={`icon-btn ${className}`}
    >
      {copied ? <Check className="size-4" /> : <Copy className="size-4" />}
    </button>
  );
}
