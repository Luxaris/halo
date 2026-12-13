// Writes the server-rendered markup and the head tags of both pages into the static build (dist-static/), so the
// page reads without JavaScript and hydrates with it. Run by `bun run build:static` after the Vite build.
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import type { ReactElement } from "react";
import { renderToString } from "react-dom/server";
import { App } from "@/App";
import { AttacksPage } from "@/components/pages/AttacksPage";
import { PAGES, SITE_ORIGIN, pageHead } from "@/lib/site";

const OUT = resolve(import.meta.dir, "../dist-static");
const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");

function head(file: string, title: string, description: string): string {
  const h = pageHead(file === "index.html" ? "/" : `/${file}`, title, description);
  const tags = h.meta.map((m) => {
    if ("title" in m) return `<title>${esc(m.title!)}</title>`;
    const attrs = Object.entries(m).map(([k, v]) => `${k}="${esc(String(v))}"`);
    return `<meta ${attrs.join(" ")} />`;
  });
  tags.push(...h.links.map((l) => `<link rel="${l.rel}" href="${esc(l.href)}" />`));
  return tags.join("\n    ");
}

const ELEMENTS: Record<string, ReactElement> = { "index.html": <App />, "attacks.html": <AttacksPage /> };

for (const [file, page] of Object.entries(PAGES)) {
  const path = resolve(OUT, file);
  const html = readFileSync(path, "utf8");
  if (!html.includes("<!--app-->") || !html.includes("<!--head-->")) throw new Error(`${file}: no slots`);
  const out = html
    .replace("<!--head-->", head(file, page.title, page.description))
    .replace("<!--app-->", renderToString(ELEMENTS[file]!));
  writeFileSync(path, out);
  console.log(`prerendered ${file} (${out.length} bytes) for ${SITE_ORIGIN}`);
}
