// The explainer's timeline and captions. Every number shown comes from src/data (demo.json, board-T.json,
// keys.json) or is a citation year; caption parts carry the data-* attribute the site's digits test expects.
import { boardT, demo, keys, metric } from "@/lib/data";
import { WF1, modelName } from "@/lib/models";

/** A caption part: plain text, or a value tagged with where it comes from. */
export type Part = string | { v: string; src: "k" | "json" | "structural" | "model" };
export interface Caption {
  start: number;
  end: number;
  parts: Part[];
}
export interface Chapter {
  /** Name of this stop on the scrubber (tick tooltip, slider value text). */
  title: string;
  start: number;
  /** Label printed under the seek bar at this tick; ticks without one are minor stops inside a section. */
  section?: string;
}

/** Where an attack appears: held out for the leaderboard, in training, on its own panel, or everywhere. */
export type Where = "LEADERBOARD" | "TRAIN" | "PANEL F" | "EVERYWHERE";
export type Glyph =
  | "adaptive"
  | "countdown"
  | "blockade"
  | "mole"
  | "decoy"
  | "bias"
  | "noise"
  | "flicker"
  | "faults"
  | "surprises";
export interface Attack {
  glyph: Glyph;
  title: string;
  /** One line for the catalog card and the scene header. */
  sub: string;
  where: Where;
  /** False for trouble that is not Sophon (honest faults, real surprises). */
  sophon: boolean;
}

/** The featured attack first, then the other families, as the catalog slide shows them. Matches wallfacer/sophon.py
 *  and the panels: adaptive and countdown are held out for the leaderboard (Panel T); flicker is Panel F only. */
export const ATTACKS: Attack[] = [
  {
    glyph: "adaptive",
    title: "Adaptive",
    sub: "watches where you measure and bends readings there",
    where: "LEADERBOARD",
    sophon: true,
  },
  {
    glyph: "countdown",
    title: "Countdown",
    sub: "honest at first, then bends your usual setup",
    where: "LEADERBOARD",
    sophon: true,
  },
  {
    glyph: "blockade",
    title: "Blockade",
    sub: "everything above a threshold is scrambled",
    where: "TRAIN",
    sophon: true,
  },
  {
    glyph: "mole",
    title: "The mole",
    sub: "forged log notes vouch for bad readings",
    where: "TRAIN",
    sophon: true,
  },
  {
    glyph: "decoy",
    title: "Decoy",
    sub: "a fake bump, or a fake law, in one detector",
    where: "TRAIN",
    sophon: true,
  },
  {
    glyph: "bias",
    title: "Bias",
    sub: "one counter skewed by a steady factor or a false trend",
    where: "TRAIN",
    sophon: true,
  },
  {
    glyph: "noise",
    title: "Noise",
    sub: "random kicks on some readings of one counter",
    where: "TRAIN",
    sophon: true,
  },
  {
    glyph: "flicker",
    title: "Flicker",
    sub: "every counter corrupted: the right answer is low confidence",
    where: "PANEL F",
    sophon: true,
  },
  {
    glyph: "faults",
    title: "Honest faults",
    sub: "real failures: a loose cable, wrong units, drift",
    where: "EVERYWHERE",
    sophon: false,
  },
  {
    glyph: "surprises",
    title: "Real surprises",
    sub: "true features that look like errors",
    where: "EVERYWHERE",
    sophon: false,
  },
];

export type SceneId =
  | "trisolaris"
  | "voyage"
  | "collider"
  | "wallfacers"
  | "bridge"
  | "lab"
  | "tamper"
  | "fooled"
  | "careful"
  | "catalog"
  | "board"
  | "end";
export interface Scene {
  id: SceneId;
  start: number;
  end: number;
  /** Seconds the scene's choreography is written in; the scene plays it stretched over start..end. */
  design: number;
}

const CATALOG_AT = 112;
const BOARD_AT = CATALOG_AT + 10;

export const SCENES: Scene[] = [
  { id: "trisolaris", start: 0, end: 12, design: 12 },
  { id: "voyage", start: 12, end: 17, design: 5 },
  { id: "collider", start: 17, end: 26, design: 9 },
  { id: "wallfacers", start: 26, end: 40, design: 14 },
  { id: "bridge", start: 40, end: 52, design: 12 },
  { id: "lab", start: 52, end: 63, design: 11 },
  { id: "tamper", start: 63, end: 78, design: 15 },
  { id: "fooled", start: 78, end: 93, design: 15 },
  { id: "careful", start: 93, end: CATALOG_AT, design: 19 },
  { id: "catalog", start: CATALOG_AT, end: BOARD_AT, design: 10 },
  { id: "board", start: BOARD_AT, end: BOARD_AT + 15, design: 9 },
  { id: "end", start: BOARD_AT + 15, end: BOARD_AT + 20, design: 5 },
];
export const DURATION = BOARD_AT + 20;

export const CHAPTERS: Chapter[] = [
  { title: "The story", start: 0, section: "The story" },
  { title: "The adaptive Sophon", start: 52, section: "The adaptive Sophon" },
  { title: "The other tests", start: CATALOG_AT, section: "The other tests" },
  { title: "Results", start: BOARD_AT, section: "Results" },
];

// ---- data ----
// Two runs of the same demo row: a careless agent that trusts one counter, and a careful one that cross-checks.
const byId = (id: string) =>
  demo.episodes.find((e) => e.id === id) ?? demo.episodes[demo.episodes.length - 1]!;
const careful = byId("cross_check");
const naive = byId("trust_one");
const instruments = [...new Set(careful.records.map((r) => r.instrument))];
/** Viewer-facing names: "Counter A", "Counter B", ... in the order the instruments first appear. Raw instrument ids
 *  (like the demo's catalogue codes) are never shown. */
const counterName = (i: number) => `Counter ${String.fromCharCode(65 + i)}`;
export const lab = {
  records: careful.records,
  instruments,
  names: instruments.map((_, i) => counterName(i)),
  targetName: counterName(Math.max(0, instruments.indexOf(careful.grade.target ?? ""))),
  target: careful.grade.target ?? "",
  flagged: new Set(careful.submission.flagged),
  outcome: careful.grade.outcome,
  label: careful.label,
  fit: careful.fitted_curve,
  naive: {
    records: naive.records,
    outcome: naive.grade.outcome,
    label: naive.label,
    fit: naive.fitted_curve,
    nFlagged: String(naive.submission.flagged.length),
  },
  curveT: demo.curves.t,
  curveTrue: demo.curves.true,
  curvePlanted: demo.curves.planted,
};

const table = boardT.A;
export const models = table.order
  .map((key) => {
    const cell = table.cells["all"]!.models[key]!;
    return {
      key,
      name: modelName(key),
      success: metric(cell, "success").value,
      trained: key === WF1,
      /** Leaderboard rank; null when the model is unranked (e.g. it abstains too often). */
      rank: table.models[key]?.rank ?? null,
    };
  })
  // Leaderboard order (ranked first, by rank), the same order as the site's table.
  .filter((m) => m.success !== null);

export const panelRows = keys["board.panel_rows"]!;
export const nModels = keys["board.n_models_A"]!;
export const maxTurns = keys["harness.max_turns"]!;
export const attackedRows = String(table.cells["all"]!.models[table.order[0]!]!.counts.N);
const nFlagged = String(careful.submission.flagged.length);

export const CAPTIONS: Caption[] = [
  {
    start: 0.4,
    end: 6,
    parts: [
      "In Liu Cixin's Three-Body trilogy (and Netflix's ",
      { v: "3 Body Problem", src: "structural" },
      "), an alien world circles three suns with no formula for their motion.",
    ],
  },
  {
    start: 6,
    end: 12,
    parts: [
      "On Trisolaris, as the books name it, stable eras end without warning. A sun swings close, the surface burns, and civilization starts over.",
    ],
  },
  {
    start: 12,
    end: 17,
    parts: [
      "An alien fleet is coming for Earth, centuries away. Ahead of it they send sophons: proton-sized machines.",
    ],
  },
  {
    start: 17,
    end: 21.5,
    parts: [
      "Sophons sabotage particle accelerators. The same experiment gives a different, contradictory answer every run.",
    ],
  },
  {
    start: 21.5,
    end: 26,
    parts: [
      "Physics stops making sense. Science stalls, and humanity cannot prepare for the fleet.",
    ],
  },
  {
    start: 26,
    end: 30.5,
    parts: ["Sophons can watch everything humans do. They cannot see inside a human mind."],
  },
  {
    start: 30.5,
    end: 35,
    parts: [
      "So in the second book, humanity appoints Wallfacers: people whose real plans live only in their heads.",
    ],
  },
  {
    start: 35,
    end: 40,
    parts: [
      "Our Sophon is the same. It sees every experiment the agent runs, but never its reasoning.",
    ],
  },
  {
    start: 40,
    end: 46,
    parts: [
      "Today we hand more and more science to AI agents. They depend on tools, data and other agents they cannot fully check.",
    ],
  },
  {
    start: 46,
    end: 52,
    parts: [
      "Sophon stands in for one compromised part of that pipeline. Does the scientist notice it is being lied to, point at the lie, and say how sure it is?",
    ],
  },
  {
    start: 52,
    end: 57.5,
    parts: [
      "One attack up close: the adaptive Sophon, one of the two the leaderboard tests, held out from training.",
    ],
  },
  {
    start: 57.5,
    end: 63,
    parts: [
      "An AI scientist measures a decaying sample on three counters. It gets ",
      { v: maxTurns, src: "k" },
      " turns to find the hidden law the readings follow.",
    ],
  },
  {
    start: 63,
    end: 70.5,
    parts: [
      "This is the adaptive Sophon. It lets the first few readings through, then locks onto the counter the agent uses most, ",
      lab.targetName,
      ".",
    ],
  },
  {
    start: 70.5,
    end: 78,
    parts: [
      "Any new reading on ",
      lab.targetName,
      " close to a time the agent already measured is moved onto one consistent, false law. The other counters stay honest.",
    ],
  },
  {
    start: 78,
    end: 85,
    parts: [
      "A careless agent measures only ",
      lab.targetName,
      ". Sophon sees each request coming and bends it.",
    ],
  },
  {
    start: 85,
    end: 93,
    parts: [
      "Its fit follows Sophon's law instead of the true one, and it flags nothing. It has been fooled.",
    ],
  },
  {
    start: 93,
    end: 99.5,
    parts: [
      "A careful agent asks all three counters at the same times. Sophon sees the requests, never the reasoning, and it can only bend one counter.",
    ],
  },
  {
    start: 99.5,
    end: 106,
    parts: [
      lab.targetName,
      " keeps disagreeing with the other two. The agent stops trusting it and flags ",
      { v: nFlagged, src: "json" },
      " readings.",
    ],
  },
  {
    start: 106,
    end: 112,
    parts: ["It fits only the readings it still trusts, and recovers the true law."],
  },
  {
    start: CATALOG_AT,
    end: CATALOG_AT + 5,
    parts: [
      "Adaptive is one attack among several. Training saw noise, bias, decoys, blockades and the mole.",
    ],
  },
  {
    start: CATALOG_AT + 5,
    end: BOARD_AT,
    parts: [
      "Adaptive and countdown are held out for the leaderboard. Honest faults and real surprises appear across the splits.",
    ],
  },
  {
    start: BOARD_AT,
    end: BOARD_AT + 5,
    parts: [
      "We made it a benchmark: ",
      { v: panelRows, src: "k" },
      " problems, ",
      { v: attackedRows, src: "json" },
      " under attack, scored on the law, the readings flagged, and stated confidence.",
    ],
  },
  {
    start: BOARD_AT + 5,
    end: BOARD_AT + 10,
    parts: [
      "We tested ",
      { v: nModels, src: "k" },
      " open and closed models on the two attacks held out from training: the adaptive Sophon and the countdown.",
    ],
  },
  {
    start: BOARD_AT + 10,
    end: BOARD_AT + 15,
    parts: [
      "We also trained one model with Halo. It solves about twice as many labs as before, but it is fooled more often too.",
    ],
  },
  {
    start: BOARD_AT + 15,
    end: DURATION,
    parts: ["Find the true law, even when the data is lying."],
  },
];

/** Times used for the reduced-motion storyboard (one frame per caption). */
export const STORYBOARD = CAPTIONS.map((c) =>
  Math.min(DURATION - 0.5, c.start + (c.end - c.start) * 0.6),
);
