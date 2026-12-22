"use client";

import { Moon, Sun } from "lucide-react";

const init = `(function(){var t;try{t=localStorage.getItem("theme")}catch(e){}
if(t!=="light"&&t!=="dark")t=matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";
document.documentElement.dataset.theme=t})()`;

/** Sets the theme before the first paint: the saved choice, or else the system's. */
export function ThemeScript() {
  return (
    <script
      // React warns about runnable scripts it renders in the browser; there it has already run.
      type={typeof window === "undefined" ? "text/javascript" : "text/plain"}
      suppressHydrationWarning
      dangerouslySetInnerHTML={{ __html: init }}
    />
  );
}

export function ThemeToggle() {
  function toggle() {
    const root = document.documentElement;
    const theme = root.dataset.theme === "dark" ? "light" : "dark";
    root.dataset.theme = theme;
    try {
      localStorage.setItem("theme", theme);
    } catch {
      // Storage can be blocked; the choice then lasts until the next page load.
    }
  }

  return (
    <button type="button" onClick={toggle} aria-label="Switch between light and dark" className="icon-btn">
      <Sun className="hidden size-[1.15rem] dark:block" />
      <Moon className="size-[1.15rem] dark:hidden" />
    </button>
  );
}
