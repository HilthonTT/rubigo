import createMDX from "@next/mdx";

// Served from https://hilthontt.github.io/rubigo/ in CI; empty for local development.
const basePath = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "export",
  basePath,
  trailingSlash: true,
  images: { unoptimized: true },
  pageExtensions: ["ts", "tsx", "md", "mdx"],
};

// Plugins are given by name so the options stay serialisable (required by Turbopack).
const withMDX = createMDX({
  options: {
    remarkPlugins: ["remark-gfm"],
    rehypePlugins: [
      "rehype-slug",
      ["rehype-pretty-code", { theme: "gruvbox-dark-medium", keepBackground: false }],
    ],
  },
});

export default withMDX(nextConfig);
