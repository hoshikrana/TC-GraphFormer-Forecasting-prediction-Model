import fs from "node:fs";
import path from "node:path";

const distDir = path.resolve(process.cwd(), "node_modules", "maplibre-gl", "dist");
const outDir = path.resolve(process.cwd(), "public", "maplibre");

fs.mkdirSync(outDir, { recursive: true });
for (const file of ["maplibre-gl-worker.mjs", "maplibre-gl-shared.mjs"]) {
  fs.copyFileSync(path.join(distDir, file), path.join(outDir, file));
}

