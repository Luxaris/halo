// Table headers and chart labels name things in plain words: no raw board key (col_narrow, FAULT_ONLY) may render
// there, whatever case the CSS gives it.
import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ReactElement } from "react";
import { App } from "@/App";
import { AttacksPage } from "@/components/pages/AttacksPage";

const PAGES: { route: string; render: () => ReactElement }[] = [
  { route: "/", render: () => <App /> },
  { route: "/attacks", render: () => <AttacksPage /> },
];

const LABELS = 'th, [role="columnheader"], svg text, h2, h3, h4';
const RAW_KEY = /\b[A-Za-z0-9]+_[A-Za-z0-9_]+\b/g;
// The registered outcome names (PREREGISTRATION), written as registered next to SOLVED, FOOLED and MIRROR.
const REGISTERED = new Set(["NO_ANSWER", "OTHER_FAIL"]);

describe.each(PAGES)("labels of $route", ({ render }) => {
  it("carry no raw snake_case or UPPER_SNAKE key", () => {
    const doc = new DOMParser().parseFromString(
      `<body>${renderToString(render())}</body>`,
      "text/html",
    );
    const labels = Array.from(doc.body.querySelectorAll(LABELS));
    expect(labels.length).toBeGreaterThan(0);
    const raw = labels
      .map((el) => (el.textContent ?? "").replace(/\s+/g, " ").trim())
      .filter((text) => (text.match(RAW_KEY) ?? []).some((key) => !REGISTERED.has(key)));
    expect(raw).toEqual([]);
  });
});
