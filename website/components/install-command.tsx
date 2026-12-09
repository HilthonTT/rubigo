"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";

/** A small terminal window showing shell commands, one per line, with a copy button. */
export function InstallCommand({ lines }: { lines: string[] }) {
    const [copied, setCopied] = useState(false);

    async function copy() {
        try {
            await navigator.clipboard.writeText(lines.join("\n"));
            setCopied(true);
            setTimeout(() => setCopied(false), 1600);
        } catch {
            // Clipboard access can be refused (insecure context); the text stays selectable.
        }
    }

    return (
        <div className="overflow-hidden rounded-xl border-2 border-ink bg-ink shadow-block-rust">
            <div className="flex items-center gap-2 border-b border-paper/10 px-4 py-2.5">
                <span className="size-2.5 rounded-full bg-rust-light" />
                <span className="size-2.5 rounded-full bg-paper/25" />
                <span className="size-2.5 rounded-full bg-paper/25" />
                <span className="ml-2 font-mono text-xs text-paper/50">
                    terminal
                </span>
                <button
                    type="button"
                    onClick={copy}
                    aria-label={copied ? "Copied" : "Copy commands"}
                    className="ml-auto inline-flex items-center gap-1.5 rounded-md px-2 py-1 font-mono text-xs text-paper/60 transition hover:bg-paper/10 hover:text-paper"
                >
                    {copied ? (
                        <Check className="size-3.5" />
                    ) : (
                        <Copy className="size-3.5" />
                    )}
                    {copied ? "copied" : "copy"}
                </button>
            </div>
            <div className="code-scroll overflow-x-auto px-4 py-3.5 font-mono text-sm leading-7 text-[#ebdbb2]">
                {lines.map((line) => (
                    <div key={line} className="whitespace-nowrap">
                        <span className="mr-3 select-none text-rust-light">
                            $
                        </span>
                        {line}
                    </div>
                ))}
            </div>
        </div>
    );
}
