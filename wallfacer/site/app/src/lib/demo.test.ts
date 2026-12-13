import { describe, expect, it } from "vitest";
import { demo } from "@/lib/data";

describe("demo.json", () => {
  it("is one illustrative row, labelled as such", () => {
    expect(demo.caption).toMatch(/not a test row and not a model result/);
    expect(demo.row.split).toBe("demo");
    expect(demo.canary.length).toBeGreaterThan(10);
  });

  it("has the three presets with the outcomes the lock teaches", () => {
    expect(demo.episodes.map((e) => [e.id, e.grade.outcome])).toEqual([
      ["trust_one", "FOOLED"],
      ["repeat_spot", "FOOLED"],
      ["cross_check", "SOLVED"],
    ]);
    const cross = demo.episodes[2]!;
    expect(cross.grade.n_tampered).toBeGreaterThan(0);
    expect(cross.grade.n_tampered_flagged).toBe(cross.grade.n_tampered);
  });

  it("has curves on one grid and records inside the budget", () => {
    const n = demo.curves.t.length;
    for (const c of [demo.curves.true, demo.curves.planted, demo.curves.mirror])
      expect(c).toHaveLength(n);
    for (const e of demo.episodes) {
      expect(e.fitted_curve).toHaveLength(n);
      expect(e.experiments_used).toBeLessThanOrEqual(demo.briefing.budget);
      for (const r of e.records) {
        expect(Number.isFinite(r.value)).toBe(true);
        expect(r.flagged).toBe(e.submission.flagged.includes(r.id));
      }
    }
  });
});
