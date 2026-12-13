import { fireEvent, render } from "@testing-library/react";
import { renderToString } from "react-dom/server";
import type { ReactElement } from "react";
import { describe, expect, it } from "vitest";
import { LeaderboardExplorer } from "@/components/charts/LeaderboardExplorer";
import { LeaderboardTable } from "@/components/charts/LeaderboardTable";
import { NHForestPlot } from "@/components/charts/NHForestPlot";
import { OutcomeBars } from "@/components/charts/OutcomeBars";
import { TestResultPlot } from "@/components/charts/TestResultPlot";
import { PanelFTable } from "@/components/charts/PanelFTable";
import { SliceSmallMultiples } from "@/components/charts/SliceSmallMultiples";
import { TradeoffScatter } from "@/components/charts/TradeoffScatter";
import { boardT } from "@/lib/data";
import { WF1 } from "@/lib/models";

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
  ["NHForestPlot B", <NHForestPlot table="B" />],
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

  it("draws the leaderboard's zero line but no margin band (the law margin is not an NH margin)", () => {
    const html = renderToString(<NHForestPlot table="A" />);
    expect(html).toContain("--zero");
    expect(html).not.toContain("margin");
  });

  it("leaderboard card: one row per model, ranked first, Halo tag on WF-1 only", () => {
    const { container } = render(<NHForestPlot table="A" />);
    const card = container.querySelector(".lb-card[role='table']");
    expect(card?.getAttribute("aria-label")?.length ?? 0).toBeGreaterThan(20);
    const names = Array.from(
      card?.querySelectorAll(".lb-row:not(.lb-cols) [data-model]") ?? [],
    ).map((e) => e.getAttribute("data-model"));
    expect(names).toEqual(boardT.A.order);
    const halo = Array.from(card?.querySelectorAll(".lb-halo") ?? []);
    expect(halo).toHaveLength(1);
    expect(
      halo[0]?.closest(".lb-name")?.querySelector("[data-model]")?.getAttribute("data-model"),
    ).toBe(WF1);
    expect(card?.querySelectorAll(".lb-dim").length).toBe(
      boardT.A.order.filter((m) => boardT.A.models[m]?.rank === null && !boardT.A.ours.includes(m))
        .length,
    );
  });

  it("puts small-multiple titles in HTML, not in the fixed-width svg", () => {
    const { container } = render(<SliceSmallMultiples />);
    expect(container.querySelectorAll(".sm-panel > .sm-title").length).toBeGreaterThan(0);
    expect(container.querySelector(".sm-panel svg .chart-title")).toBeNull();
  });

  it("keeps Opus out of Table A and marks it SUBSET in Table B", () => {
    const opus = boardT.B.subset_only;
    expect(opus.length).toBeGreaterThan(0);
    const a = renderToString(<LeaderboardTable table="A" />);
    for (const m of opus) expect(a).not.toContain(`data-model="${m}"`);
    const { container } = render(<LeaderboardTable table="B" />);
    for (const m of opus) {
      const name = container.querySelector(`.tbl-board [data-model="${m}"]`);
      expect(name?.querySelector(".badge-subset")).not.toBeNull();
    }
  });

  it("rows follow board order", () => {
    const { container } = render(<LeaderboardTable table="A" />);
    const names = Array.from(container.querySelectorAll(".tbl-board tbody [data-model]")).map((e) =>
      e.getAttribute("data-model"),
    );
    expect(names).toEqual(boardT.A.order);
  });

  it("the A/B switch drives all three charts", () => {
    const { container, getByRole } = render(<LeaderboardExplorer />);
    const b = getByRole("button", { name: /Table B/ });
    expect(b.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(b);
    expect(b.getAttribute("aria-pressed")).toBe("true");
    for (const m of boardT.B.subset_only) {
      expect(container.querySelectorAll(`[data-model="${m}"]`).length).toBeGreaterThanOrEqual(3);
    }
  });
});
