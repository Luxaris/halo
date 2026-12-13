import { keyValue } from "@/lib/keys";

/**
 * A value from keys.json (PLAN.md 6.4), e.g. <K k="board.n_models_A" />. Throws on an unknown key. Every K carries
 * data-k, which the digit check (scripts/check-digits.ts) relies on.
 */
export function K({ k }: { k: string }) {
  return (
    <span data-k={k} className="k">
      {keyValue(k)}
    </span>
  );
}
