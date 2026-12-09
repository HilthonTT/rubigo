// The documentation sidebar, in reading order. Each page lives at app/docs/<slug>/page.mdx
// (the introduction at app/docs/page.mdx). Adding a page means adding it here too.

export type DocPage = { title: string; href: string };
export type DocSection = { title: string; pages: DocPage[] };

export const docs: DocSection[] = [
  {
    title: "Getting started",
    pages: [
      { title: "Introduction", href: "/docs/" },
      { title: "Installation", href: "/docs/installation/" },
      { title: "Quick start", href: "/docs/quick-start/" },
    ],
  },
  {
    title: "Concepts",
    pages: [
      { title: "Data & datasets", href: "/docs/data/" },
      { title: "Params → fit → model", href: "/docs/fit-predict/" },
      { title: "Pipelines", href: "/docs/pipelines/" },
      { title: "Model selection", href: "/docs/model-selection/" },
      { title: "Metrics", href: "/docs/metrics/" },
    ],
  },
  {
    title: "Algorithms",
    pages: [
      { title: "Linear models", href: "/docs/linear/" },
      { title: "Trees & ensembles", href: "/docs/trees/" },
      { title: "Naive Bayes", href: "/docs/bayes/" },
      { title: "Nearest neighbours", href: "/docs/neighbors/" },
      { title: "Support vector machines", href: "/docs/svm/" },
      { title: "Clustering", href: "/docs/clustering/" },
      { title: "Dimensionality reduction", href: "/docs/reduction/" },
      { title: "Preprocessing", href: "/docs/preprocessing/" },
    ],
  },
  {
    title: "Deep learning",
    pages: [
      { title: "Autograd", href: "/docs/autograd/" },
      { title: "CNN layers", href: "/docs/nn/" },
    ],
  },
  {
    title: "Command line",
    pages: [{ title: "The rubigo command", href: "/docs/cli/" }],
  },
  {
    title: "Vision",
    pages: [
      { title: "Animal classifier", href: "/docs/vision/" },
      { title: "Training", href: "/docs/vision-training/" },
      { title: "Dataset & models", href: "/docs/dataset/" },
      { title: "Model file format", href: "/docs/model-format/" },
    ],
  },
  {
    title: "Contributing",
    pages: [
      { title: "Architecture", href: "/docs/architecture/" },
      { title: "Development", href: "/docs/development/" },
    ],
  },
];

export const allPages: DocPage[] = docs.flatMap((section) => section.pages);

export const site = {
  name: "rubigo",
  repo: "https://github.com/HilthonTT/rubigo",
  version: "0.3.0",
  rust: "1.85",
};

/** Prefixes a public file path (`/media/logo.svg`) with the deployment's base path. */
export function asset(path: string): string {
  return `${process.env.NEXT_PUBLIC_BASE_PATH ?? ""}${path}`;
}
