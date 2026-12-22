"use client";

import { useState, type ReactNode } from "react";

/** Tabs over pre-rendered code panels (the panels are MDX, highlighted at build time). */
export function CodeTabs({ tabs }: { tabs: { label: string; content: ReactNode }[] }) {
  const [active, setActive] = useState(0);
  return (
    <div>
      <div role="tablist" className="mx-auto flex w-fit max-w-full gap-1 overflow-x-auto rounded-full border border-line bg-card p-1">
        {tabs.map((tab, i) => (
          <button
            key={tab.label}
            role="tab"
            type="button"
            aria-selected={i === active}
            onClick={() => setActive(i)}
            className={
              i === active
                ? "shrink-0 rounded-full bg-ink px-4 py-1.5 text-sm font-medium text-page"
                : "shrink-0 rounded-full px-4 py-1.5 text-sm font-medium text-soft transition hover:text-ink"
            }
          >
            {tab.label}
          </button>
        ))}
      </div>
      {tabs.map((tab, i) => (
        <div key={tab.label} role="tabpanel" hidden={i !== active}>
          {tab.content}
        </div>
      ))}
    </div>
  );
}
