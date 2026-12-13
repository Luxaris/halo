import { describe, expect, it } from "vitest";
import { boardF, boardT } from "@/lib/data";
import { modelName } from "@/lib/models";

describe("models", () => {
  it("throws on an unknown board key", () => {
    expect(() => modelName("acme/not-a-model")).toThrow(/no display name/);
  });

  it("names every model on every board", () => {
    for (const board of [boardT, boardF]) {
      for (const t of ["A", "B"] as const) {
        for (const m of Object.keys(board[t].models)) expect(modelName(m)).toBeTruthy();
      }
    }
  });
});
