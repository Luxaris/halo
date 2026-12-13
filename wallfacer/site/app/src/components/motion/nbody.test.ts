import { describe, expect, it } from "vitest";
import { ORBITS, advance, energy, makeSys } from "@/components/motion/nbody";

describe("hero N-body integrator", () => {
  for (const o of Object.values(ORBITS)) {
    it(`closes the ${o.name} orbit after one period and conserves energy`, () => {
      const s = makeSys(o.m, o.x, o.v);
      const e0 = energy(s);
      advance(s, o.T);
      let gap = 0;
      for (let k = 0; k < o.x.length; k++) gap = Math.max(gap, Math.abs(s.x[k]! - o.x[k]!));
      expect(gap).toBeLessThan(5e-3);
      expect(Math.abs((energy(s) - e0) / e0)).toBeLessThan(1e-6);
    });
  }
});
