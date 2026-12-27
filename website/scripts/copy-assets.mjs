// Copies the logo, banner and figures from the repository's assets/ folder into
// public/media/, so the website never keeps a second, drifting copy of them.
import { cpSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const website = join(dirname(fileURLToPath(import.meta.url)), "..");
const source = join(website, "..", "assets");
const target = join(website, "public", "media");

mkdirSync(target, { recursive: true });
for (const file of ["logo.svg", "banner.svg", "architecture.svg", "heatmaps.png"]) {
  cpSync(join(source, file), join(target, file));
}
