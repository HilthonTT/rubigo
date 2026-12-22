# Rubigo website

The documentation site published at <https://hilthontt.github.io/rubigo/>: a Next.js app
(App Router, static export) with MDX pages, Tailwind CSS v4 and syntax highlighting by Shiki.

```bash
npm install
npm run dev      # http://localhost:3000
npm run lint     # type-check
npm run build    # static site in out/
```

- Documentation pages are MDX files at `app/docs/<page>/page.mdx` (the introduction is
  `app/docs/page.mdx`). The sidebar order and titles live in `lib/docs.ts`; add new pages
  there too.
- Link to other pages with absolute paths (`/docs/svm/`): the MDX components add the
  `/rubigo` base path on GitHub Pages.
- The logo, banner and figures are copied from `../assets/` into `public/media/` before every
  `dev` and `build` (`scripts/copy-assets.mjs`); reference them as `/media/<file>`.
- The landing page is `app/page.tsx`; its code samples are MDX snippets in `content/snippets/`.
- The colours of the light and dark themes are the variables at the top of `app/globals.css`.
- Search (Ctrl+K) runs in the browser on `search.json`, which `app/search.json/route.ts` builds
  from the MDX pages. It covers every page listed in `lib/docs.ts`.

## Deployment

`.github/workflows/website.yml` builds the site on every pull request that touches `website/`,
and deploys it to GitHub Pages on every push to `main`. In the repository settings, under
**Pages**, set the source to **GitHub Actions** once.
