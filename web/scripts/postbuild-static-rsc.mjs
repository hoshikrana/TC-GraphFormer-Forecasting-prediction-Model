import fs from "node:fs";
import path from "node:path";

/**
 * Next.js 16 static export (`output: 'export'` + `trailingSlash: true`) emits
 * nested RSC segment files at `out/<route>/__next.<route>/__PAGE__.txt`, while
 * client-side <Link> prefetch requests `/<route>/__next.<route>.__PAGE__.txt`.
 * Mirroring those small text files guarantees zero 404s on Cloudflare Pages
 * and local static HTTP servers.
 */
const outDir = path.resolve(process.cwd(), "out");

function walk(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name.startsWith("__next.")) {
        const pageTxt = path.join(full, "__PAGE__.txt");
        if (fs.existsSync(pageTxt)) {
          const flatTarget = path.join(dir, `${entry.name}.__PAGE__.txt`);
          fs.copyFileSync(pageTxt, flatTarget);
        }
      } else if (entry.name !== "_next" && entry.name !== "data" && entry.name !== "maplibre") {
        walk(full);
      }
    }
  }
}

if (fs.existsSync(outDir)) {
  walk(outDir);
}

