"use client";

import { CopyButton } from "./copy-button";

/** A small terminal window showing shell commands, one per line, with a copy button. */
export function InstallCommand({ lines }: { lines: string[] }) {
    return (
        <div className="overflow-hidden rounded-xl border border-line bg-card shadow-window">
            <div className="flex items-center gap-2 border-b border-line bg-alt py-1 pl-4 pr-2">
                <span className="size-2.5 rounded-full bg-edge" />
                <span className="size-2.5 rounded-full bg-edge" />
                <span className="size-2.5 rounded-full bg-edge" />
                <span className="ml-2 font-mono text-xs text-muted">
                    terminal
                </span>
                <CopyButton
                    text={() => lines.join("\n")}
                    label="Copy commands"
                    className="ml-auto"
                />
            </div>
            <div className="overflow-x-auto px-4 py-3.5 font-mono text-sm leading-7">
                {lines.map((line) => (
                    <div key={line} className="whitespace-nowrap">
                        <span className="mr-3 select-none text-muted">$</span>
                        {line}
                    </div>
                ))}
            </div>
        </div>
    );
}
