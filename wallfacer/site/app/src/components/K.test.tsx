import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { K } from "@/components/K";
import { keys } from "@/lib/data";
import { keyValue } from "@/lib/keys";

describe("K", () => {
  it("throws on an unknown key", () => {
    expect(() => keyValue("no.such.key")).toThrow(/unknown key/);
    expect(() => render(<K k="no.such.key" />)).toThrow(/unknown key/);
  });

  it("renders a known key verbatim with data-k", () => {
    const { container } = render(<K k="board.n_models_A" />);
    const el = container.querySelector("[data-k='board.n_models_A']");
    expect(el?.textContent).toBe(keys["board.n_models_A"]);
  });
});
