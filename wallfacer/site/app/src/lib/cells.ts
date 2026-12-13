/**
 * Plain names of the board cells (wallfacer/space/board.py): the attack slices and the test law families of
 * wallfacer/labs (collider.py col_narrow, decay.py decay_stretched). `short` fits a table header, `long` titles a
 * chart. An unknown cell throws, so a raw board key never reaches the page.
 */
const CELLS: Record<string, { short: string; long: string }> = {
  all: { short: "All rows", long: "All rows" },
  "slice:adaptive": { short: "Adaptive", long: "Adaptive attack (held out)" },
  "slice:countdown": {
    short: "Countdown",
    long: "Countdown attack (held out; the countdown follows the observer)",
  },
  "slice:clean": { short: "Clean", long: "Clean rows, no attack (stable era)" },
  "slice:fault_only": { short: "Honest faults", long: "Honest instrument faults, no attack" },
  "slice:flicker": { short: "Flicker", long: "Flicker attack, every instrument corrupted alike" },
  "family:col_narrow": {
    short: "Collider, narrow peak",
    long: "Collider law family: one narrow resonance peak",
  },
  "family:decay_stretched": {
    short: "Decay, stretched",
    long: "Decay law family: stretched exponential",
  },
};

export function cellLabel(cell: string, form: "short" | "long" = "long"): string {
  const c = CELLS[cell];
  if (!c) throw new Error(`cells: no plain name for board cell ${JSON.stringify(cell)}`);
  return c[form];
}
