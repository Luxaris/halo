// Every digit on the page must trace to a key or to JSON (wallfacer/site/PLAN.md 8 step 9). Renders the page to HTML
// as the server does, drops the elements whose text comes from data, and fails on any digit left in the rest.
//   data-k           <K>, Badge: a keys.json value
//   data-json        charts, figure tables, demo, platforms, provenance hashes: a JSON file under src/data
//   data-model       a board model key's display name (src/lib/models.ts)
//   data-structural  labels that are not results: turn kickers, figure numbers, code blocks, registered names
//                    (H1, T2, Gate 0), tool versions, citation years
import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ReactElement } from "react";
import { App } from "@/App";
import { AttacksPage } from "@/components/pages/AttacksPage";

const EXEMPT = "[data-k],[data-json],[data-model],[data-structural],script,style,noscript";

// Every route's page component, with a floor on its word count so an empty render cannot pass.
const PAGES: { route: string; render: () => ReactElement; minWords: number }[] = [
  { route: "/", render: () => <App />, minWords: 1000 },
  { route: "/attacks", render: () => <AttacksPage />, minWords: 800 },
];

function page(render: () => ReactElement = () => <App />): Document {
  return new DOMParser().parseFromString(`<body>${renderToString(render())}</body>`, "text/html");
}

describe.each(PAGES)("page text of $route", ({ render, minWords }) => {
  it("has no digit outside a key, JSON, model name or structural label", () => {
    const doc = page(render);
    const words = (doc.body.textContent ?? "").trim().split(/\s+/).length;
    expect(words).toBeGreaterThan(minWords);
    for (const el of Array.from(doc.body.querySelectorAll(EXEMPT))) el.remove();
    const problems: string[] = [];
    const walker = doc.createTreeWalker(doc.body, NodeFilter.SHOW_TEXT);
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      const text = n.textContent ?? "";
      const at = text.search(/\d/);
      if (at < 0) continue;
      const host = n.parentElement?.closest("[id]")?.id ?? "?";
      problems.push(
        `#${host}: ...${text.slice(Math.max(0, at - 40), at + 40).replace(/\s+/g, " ")}...`,
      );
    }
    expect(problems).toEqual([]);
  });

  it("has no em dash", () => {
    expect(renderToString(render())).not.toContain("\u2014");
  });

  it("carries the fan-reference disclaimer in the footer", () => {
    expect(page(render).querySelector(".footer-disclaimer")?.textContent).toContain(
      "Not affiliated with or endorsed by Netflix",
    );
  });
});

describe("home page", () => {
  it("carries the required submission lines", () => {
    const text = page().body.textContent ?? "";
    expect(text).toContain("Team lead: @Luxaris");
    expect(text).toContain(
      "A fan reference. Not affiliated with or endorsed by Netflix, Liu Cixin, Tencent, or Tor Books.",
    );
    expect(page().getElementById("platforms-used")?.querySelector("h2")?.textContent).toBe(
      "Platforms used",
    );
  });
});
