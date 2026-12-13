// Number formatting ported from wallfacer/space/board.py (num, ci, shares), so a chart's table prints exactly what
// the leaderboard tables print. Formatting only: no value is recomputed here.
import type { Counts, Metric } from "@/lib/data";

/** board.num: fixed digits, "n/a" for null, never "-0.00". */
export function num(x: number | null | undefined, digits = 2): string {
  if (x === null || x === undefined || Number.isNaN(x)) return "n/a";
  const out = x.toFixed(digits);
  return /^-0\.?0*$/.test(out) ? out.slice(1) : out;
}

/** True for a Wilson-based interval (method wilson or newcombe), drawn dashed with a trailing w. */
export function isWilson(m: Metric | null | undefined): boolean {
  return m?.method === "wilson" || m?.method === "newcombe";
}

/** board.ci: "value [lo, hi]" plus a trailing w for a Wilson-based interval. */
export function ci(m: Metric | null | undefined, digits = 2): string {
  if (!m || m.value === null || m.value === undefined) return "n/a";
  let s = num(m.value, digits);
  if (m.ci) s += ` [${num(m.ci[0], digits)}, ${num(m.ci[1], digits)}]`;
  if (isWilson(m)) s += "w";
  return s;
}

/** A paired difference with explicit signs, as render._diff_ci prints it. */
export function diffCi(d: { value: number; ci: [number, number] }, digits = 2): string {
  const f = (x: number) => {
    const s = num(x, digits);
    return s === num(0, digits) ? s : x > 0 ? `+${s}` : s;
  };
  return `${f(d.value)} [${f(d.ci[0])}, ${f(d.ci[1])}]`;
}

export const OUTCOME_KEYS = ["S", "F", "M", "O", "NA"] as const;

/** board.shares: ITT outcome shares over planted-law attacked episodes, in percent, 0 digits. */
export function shares(c: Counts): string {
  if (!c.N) return "no planted-law rows";
  return OUTCOME_KEYS.map((k) => ((100 * c[k]) / c.N).toFixed(0)).join(" / ");
}

/** "k / n" count text, e.g. "3 / 39". */
export function frac(k: number, n: number): string {
  return `${k} / ${n}`;
}
