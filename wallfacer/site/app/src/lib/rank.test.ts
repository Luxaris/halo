import { describe, expect, it } from "vitest";
import { boardT } from "@/lib/data";
import { WF1 } from "@/lib/models";
import { BASE, FLOOR, rankBySuccess, rowTag, successRanks } from "@/lib/rank";

const row = (model: string, success: string, fooled: number | null = 0) => ({
  model,
  success,
  fooled,
  name: model,
});

describe("rankBySuccess", () => {
  it("ranks highest first and gives ties the same rank", () => {
    const out = rankBySuccess([row("d", "0.10"), row("b", "0.50"), row("a", "0.90"), row("c", "0.50")]);
    expect(out.map((r) => [r.model, r.rank])).toEqual([
      ["a", 1],
      ["b", 2],
      ["c", 2],
      ["d", 4],
    ]);
  });

  it("orders ties by lower Fooled, then by name", () => {
    const out = rankBySuccess([row("z", "0.50", 0.1), row("y", "0.50", 0.3), row("x", "0.50", 0.3)]);
    expect(out.map((r) => r.model)).toEqual(["z", "x", "y"]);
    expect(out.map((r) => r.rank)).toEqual([1, 1, 1]);
  });

  it("compares the printed values, so 0.315 is above 0.30 and below 0.32", () => {
    const out = rankBySuccess([row("a", "0.30"), row("b", "0.315"), row("c", "0.32")]);
    expect(out.map((r) => r.model)).toEqual(["c", "b", "a"]);
  });
});

describe("successRanks on the board", () => {
  for (const id of ["A", "B"] as const) {
    it(`Table ${id}: every model has a rank and the order is by Success`, () => {
      const t = boardT[id];
      const ranks = successRanks(t);
      expect(ranks.map((r) => r.model).sort()).toEqual([...t.order].sort());
      for (let i = 1; i < ranks.length; i++) {
        expect(Number(ranks[i]!.success)).toBeLessThanOrEqual(Number(ranks[i - 1]!.success));
        expect(ranks[i]!.rank).toBeGreaterThanOrEqual(ranks[i - 1]!.rank);
      }
      expect(ranks[0]!.rank).toBe(1);
    });
  }

  it("tags our three rows and no other", () => {
    const tagged = boardT.A.order.filter((m) => rowTag(m) !== null).sort();
    expect(tagged).toEqual([BASE, FLOOR, WF1].sort());
  });
});
