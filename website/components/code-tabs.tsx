"use client";

import { useState, type ReactNode } from "react";

/** Tabs over pre-rendered code panels (the panels are MDX, highlighted at build time). */
export function CodeTabs({ tabs }: { tabs: { label: string; content: ReactNode }[] }) {
  const [active, setActive] = useState(0);
  return (
    <div>
      <div role="tablist" className="flex flex-wrap gap-2">
        {tabs.map((tab, i) => (
          <button
            key={tab.label}
            role="tab"
            type="button"
            aria-selected={i === active}
            onClick={() => setActive(i)}
            className={
              i === active
                ? "rounded-md border-2 border-ink bg-ink px-3 py-1.5 font-mono text-sm text-paper"
                : "rounded-md border-2 border-ink bg-card px-3 py-1.5 font-mono text-sm hover:bg-sand"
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
