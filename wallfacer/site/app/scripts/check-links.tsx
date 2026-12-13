// Lists every external href and src on / and /attacks, plus the links.json targets not yet live, with their HTTP
// status. Renders the pages as the server does, so it needs no running site. Launch-day URLs (repos, Hugging Face)
// are expected to fail until they are public; flip `live` in src/data/links.json once each one answers 200.
// Run: bun run check:links
import { renderToString } from "react-dom/server";
import { App } from "@/App";
import { AttacksPage } from "@/components/pages/AttacksPage";
import { links } from "@/lib/data";

const PAGES = { "/": <App />, "/attacks": <AttacksPage /> };

const found = new Map<string, Set<string>>();
for (const [route, el] of Object.entries(PAGES)) {
  const html = renderToString(el);
  for (const m of html.matchAll(/\s(?:href|src|poster)="(https?:\/\/[^"]+)"/g)) {
    const url = m[1]!.replace(/&amp;/g, "&");
    if (!found.has(url)) found.set(url, new Set());
    found.get(url)!.add(route);
  }
}

async function status(url: string): Promise<string> {
  const ask = (method: string) =>
    fetch(url, {
      method,
      redirect: "follow",
      signal: AbortSignal.timeout(15000),
      headers: { "user-agent": "Mozilla/5.0 (wallfacer link check)" },
    });
  try {
    let r = await ask("HEAD");
    if (r.status !== 200) r = await ask("GET");
    return String(r.status);
  } catch (e) {
    return `ERR ${(e as Error).name}`;
  }
}

// links.json targets not yet live render without an href; list them too, so launch day shows which can flip.
for (const [name, l] of Object.entries(links)) {
  if (l.url === null || l.live || !/^https?:/.test(l.url)) continue;
  if (!found.has(l.url)) found.set(l.url, new Set());
  found.get(l.url)!.add(`links.json ${name}, not live yet`);
}

const urls = [...found.keys()].sort();
const results = await Promise.all(urls.map(async (u) => [u, await status(u)] as const));
let bad = 0;
for (const [u, s] of results) {
  if (s !== "200") bad += 1;
  console.log(`${s.padEnd(8)} ${u}  (${[...found.get(u)!].join(", ")})`);
}
console.log(`\n${urls.length} external URLs, ${bad} not 200`);
