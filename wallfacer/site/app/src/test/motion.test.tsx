import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ExplainerStage, Explainer } from "@/components/motion/Explainer";
import { OrbitHero } from "@/components/motion/OrbitHero";
import { CAPTIONS, STORYBOARD } from "@/components/motion/explainer/script";

const EXEMPT = "[data-k],[data-json],[data-model],[data-structural],script,style,noscript";
function bad(html: string): string[] {
  const doc = new DOMParser().parseFromString(`<body>${html}</body>`, "text/html");
  for (const el of Array.from(doc.body.querySelectorAll(EXEMPT))) el.remove();
  const out: string[] = [];
  const w = doc.createTreeWalker(doc.body, NodeFilter.SHOW_TEXT);
  for (let n = w.nextNode(); n; n = w.nextNode())
    if (/\d/.test(n.textContent ?? "")) out.push(n.textContent!);
  return out;
}
describe("motion components", () => {
  it("tag every digit and avoid em dashes", () => {
    const html = [
      renderToString(<OrbitHero />),
      renderToString(<Explainer />),
      ...[...STORYBOARD, ...CAPTIONS.map((c) => c.start + 0.6)].map((t) =>
        renderToString(<ExplainerStage time={t} />),
      ),
    ].join("");
    expect(bad(html)).toEqual([]);
    expect(html).not.toContain("\u2014");
  });
});
