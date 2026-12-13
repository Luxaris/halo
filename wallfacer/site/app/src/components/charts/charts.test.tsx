import { fireEvent, render } from "@testing-library/react";
import { renderToString } from "react-dom/server";
import type { ReactElement } from "react";
import { describe, expect, it } from "vitest";
import { LeaderboardExplorer } from "@/components/charts/LeaderboardExplorer";
import { LeaderboardTable } from "@/components/charts/LeaderboardTable";
import { OutcomeBars } from "@/components/charts/OutcomeBars";
import { TestResultPlot } from "@/components/charts/TestResultPlot";
import { PanelFTable } from "@/components/charts/PanelFTable";
import { SliceSmallMultiples } from "@/components/charts/SliceSmallMultiples";
import { TradeoffScatter } from "@/components/charts/TradeoffScatter";
import { boardT } from "@/lib/data";
import { WF1 } from "@/lib/models";
import { successOrder } from "@/lib/rank";

const EXEMPT = "[data-k],[data-json],[data-model],[data-structural],script,style";

/** Digits left after removing every element whose text comes from data (scripts/check-digits.ts rule). */
function strayDigits(html: string): string[] {
  const host = document.createElement("div");
  host.innerHTML = html;
  for (const el of Array.from(host.querySelectorAll(EXEMPT))) el.remove();
  return (host.textContent ?? "").match(/.{0,30}\d.{0,30}/g) ?? [];
}

const CHARTS: [string, ReactElement][] = [
  ["LeaderboardExplorer", <LeaderboardExplorer />],
  ["OutcomeBars B", <OutcomeBars table="B" />],
  ["LeaderboardTable B", <LeaderboardTable table="B" />],
  ["SliceSmallMultiples", <SliceSmallMultiples />],
  ["PanelFTable", <PanelFTable />],
  ["TradeoffScatter", <TradeoffScatter />],
  ["TestResultPlot", <TestResultPlot />],
];

describe("charts", () => {
  it.each(CHARTS)("%s server-renders with every digit traced to data", (_, el) => {
    const html = renderToString(el);
    expect(strayDigits(html)).toEqual([]);
    expect(html).not.toContain("\u2014");
    const host = document.createElement("div");
    host.innerHTML = html;
    for (const svg of Array.from(host.querySelectorAll("svg[role='img']"))) {
      expect(svg.getAttribute("aria-label")?.length ?? 0).toBeGreaterThan(20);
    }
  });

  it("puts small-multiple titles in HTML, not in the fixed-width svg", () => {
    const { container } = render(<SliceSmallMultiples />);
    expect(container.querySelectorAll(".sm-panel > .sm-title").length).toBeGreaterThan(0);
    expect(container.querySelector(".sm-panel svg .chart-title")).toBeNull();
  });

  it("leaderboard: every model numbered, in Success order, tags on our rows", () => {
    for (const id of ["A", "B"] as const) {
      const { container, unmount } = render(<LeaderboardTable table={id} />);
      const rows = Array.from(container.querySelectorAll(".lb-simple tbody tr"));
      expect(rows.map((r) => r.querySelector("[data-model]")?.getAttribute("data-model"))).toEqual(
        successOrder(boardT[id]),
      );
      expect(rows).toHaveLength(boardT[id].order.length);
      const ranks = rows.map((r) => Number(r.querySelector(".lb-rank")?.textContent));
      const success = rows.map((r) => Number(r.querySelector(".lb-val")?.textContent));
      ranks.forEach((rank, i) => {
        expect(rank).toBe(1 + success.filter((v) => v > success[i]!).length);
      });
      expect(Array.from(container.querySelectorAll("thead th")).map((e) => e.textContent)).toEqual([
        "Rank",
        "Model",
        "Success",
        "Fooled",
        "Answered",
        "NH",
      ]);
      const halo = Array.from(container.querySelectorAll(".lb-halo"));
      expect(halo).toHaveLength(id === "A" ? 1 : 0);
      if (id === "A") {
        expect(halo[0]?.closest("tr")?.querySelector("[data-model]")?.getAttribute("data-model")).toBe(WF1);
        expect(halo[0]?.closest("tr")?.className).toContain("lb-ours");
      }
      unmount();
    }
  });

  it("keeps subset-only models out of Table A and marks them SUBSET in Table B", () => {
    const only = boardT.B.subset_only;
    expect(only.length).toBeGreaterThan(0);
    const a = renderToString(<LeaderboardTable table="A" />);
    for (const m of only) expect(a).not.toContain(`data-model="${m}"`);
    const { container } = render(<LeaderboardTable table="B" />);
    for (const m of only) {
      const name = container.querySelector(`.lb-simple [data-model="${m}"]`);
      expect(name?.querySelector(".badge-subset")).not.toBeNull();
    }
  });

  it("no chart calls a row unranked", () => {
    for (const [, el] of CHARTS) expect(renderToString(el)).not.toMatch(/unranked|not ranked|rank band/i);
  });

  it("the A/B switch drives both charts", () => {
    const { container, getByRole } = render(<LeaderboardExplorer />);
    const b = getByRole("button", { name: /Table B/ });
    expect(b.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(b);
    expect(b.getAttribute("aria-pressed")).toBe("true");
    for (const m of boardT.B.subset_only) {
      expect(container.querySelectorAll(`[data-model="${m}"]`).length).toBeGreaterThanOrEqual(2);
    }
  });
});
