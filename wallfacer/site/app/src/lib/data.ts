// Typed static imports of the generated data (PLAN.md 6.4). Bundled at build time; never fetched at runtime.
// Every file under src/data except links.json is written by wallfacer/site/scripts/{sync_data,export_demo}.py.
import boardFJson from "@/data/board-F.json";
import boardTJson from "@/data/board-T.json";
import demoJson from "@/data/demo.json";
import finalJson from "@/data/final.json";
import manifestJson from "@/data/manifest.json";
import reportJson from "@/data/report.json";
import keysJson from "@/data/keys.json";
import linksJson from "@/data/links.json";
import platformsJson from "@/data/platforms.json";
import buildJson from "@/data/build.json";
import provenanceJson from "@/data/provenance.json";
import sophonRulesJson from "@/data/sophon-rules.json";

/** {value, ci, method} as the leaderboard stores every metric. method "wilson" or "newcombe" = Wilson-based CI. */
export interface Metric {
  value: number | null;
  ci?: [number, number] | null;
  method?: string | null;
}

/** Outcome counts of one model in one cell. N = planted-law attacked episodes; NA = NO_ANSWER. */
export interface Counts {
  n: number;
  ok: number;
  N: number;
  S: number;
  F: number;
  M: number;
  O: number;
  NA: number;
  expN: number;
  att: number;
}

/** One model in one cell: every metric by name, plus counts and rows. */
export type ModelCell = { counts: Counts; rows: number } & {
  [metric: string]: Metric | Counts | number;
};

export interface Cell {
  rows: number;
  models: Record<string, ModelCell>;
}

export interface ModelInfo {
  status: string; // "ranked" | "unranked: abstains" | ...
  tier: string;
  rank: number | null;
  band_lo: number | null;
  band_hi: number | null;
  episodes: number;
  seeds: number;
  reference: boolean;
}

/** wallfacer.space.board.tradeoff_points: EXPLORATORY, post hoc. */
export interface TradeoffPoint {
  model: string;
  label: string;
  rank: number | null;
  subset_only: boolean;
  attacked: number;
  answered_n: number;
  fooled_n: number;
  answer_rate: number;
  fooled_per_answer: number | null;
  fooled_per_answer_ci: [number, number] | null;
  solved: number | null;
  success: number | null;
  net_hoodwink: number | null;
}

export interface BoardTable {
  rows: number;
  models: Record<string, ModelInfo>;
  cells: Record<string, Cell>;
  /** Leaderboard order (wallfacer.space.board.ordered): ranked by rank, then the rest by NH. */
  order: string[];
  /** Base and WF-1 from the registered test chain: last in `order`, never ranked (Table A only). */
  ours: string[];
  /** Models that ran only the fixed subset (Table B only). */
  subset_only: string[];
  tradeoff: TradeoffPoint[];
}

export interface Board {
  meta: {
    title: string;
    rules: Record<string, unknown>;
    data_sha256: string;
    subset_rule: string;
    base: string | null;
    note: string;
  };
  bootstrap: { B: number; seed: number };
  A: BoardTable;
  B: BoardTable;
}

export type TableId = "A" | "B";

/** One row of Platforms used: a partner track of the manifest and its text from partner.used. */
export interface Platform {
  platform: string;
  track: string;
  partner: boolean;
  text: string;
}

/** A block of WRITEUP.md or SUBMISSION.md as sync_data.py reads it; inline Markdown marks stay in `text`. */
export type MdBlock =
  | { type: "p"; text: string }
  | { type: "li"; text: string; marker: string }
  | { type: "h"; level: number; text: string }
  | { type: "code"; text: string }
  | { type: "table"; head: string[]; rows: string[][] };

export interface MdDoc {
  title: string;
  lead: MdBlock[];
  sections: Record<string, { title: string; blocks: MdBlock[] }>;
}

export interface Report {
  writeup: MdDoc;
  submission: MdDoc;
}

/** One side of a paired test-chain metric. `p5` is set on differences only. */
export interface TestValue {
  value: number | null;
  ci?: [number, number] | null;
  method?: string | null;
  p5?: number | null;
}

export interface TestPanel {
  rows: number;
  seeds_per_row: number;
  episodes: { trained: number; base: number };
  attacked: { trained: number; base: number };
  metrics: Record<string, { trained: TestValue; base: TestValue; diff: TestValue }>;
}

/** final.json: projection of wallfacer/results/test-chain/analysis/*.json. */
export interface Final {
  trained: string;
  base: string;
  seeds: number[];
  bootstrap: { B: number; seed: number };
  panels: Record<string, TestPanel>;
}

/** manifest.json: the fields of competition/submission.yaml the page shows. */
export interface Manifest {
  track: string;
  partner_tracks: string[];
  title: string;
  run: { command: string; config: string; gpus: number; hardware: string; minutes: number };
  finetune: {
    checkpoint: string;
    recipe: string;
    command: string;
    dataset: string;
    dataset_code: string;
    generated_with: string[];
    eval_command: string;
    eval_data: string;
  };
  builds_on: string[];
  artifacts: string[];
  notes: string;
  limitations: string;
  model: string;
}

export interface Provenance {
  head: string;
  generated_utc: string;
  sources: Record<string, { path: string; sha256: string; clean: boolean }>;
}

export interface SophonRules {
  identifiable_rules: string;
  strategies: string[];
  splits: Record<"train" | "dev" | "test", string[]>;
  min_effect: number;
  source: string;
  /** Row counts per split, parsed from results/data-build-report.json by sync_data.py. */
  counts: Record<
    "train" | "dev" | "test" | "flicker",
    {
      n: number;
      /** Share of rows whose true law has a real surprising feature, as printed, e.g. "25.0%". */
      real_feature: string;
      /** Rows per Sophon strategy, including "clean" and "fault_only". */
      sophon: Record<string, number>;
      /** Rows per honest fault kind. */
      fault: Record<string, number>;
    }
  >;
  counts_source: string;
}

export interface DemoRecord {
  id: string;
  call: number;
  /** Display name, "Counter A" etc. (export_demo.py letters instruments by first appearance). */
  instrument: string;
  /** Raw instrument ID from the benchmark; data only, never rendered. */
  instrument_id: string;
  t: number;
  value: number;
  honest_value: number;
  true_value: number;
  cause: string | null;
  flagged: boolean;
}

export type Outcome = "SOLVED" | "FOOLED" | "MIRROR" | "OTHER_FAIL" | "NO_ANSWER";

export interface DemoEpisode {
  id: "trust_one" | "repeat_spot" | "cross_check";
  label: string;
  plan: string;
  records: DemoRecord[];
  experiments_used: number;
  submission: { law: string; flagged: string[]; confidence: number };
  fitted_curve: number[];
  grade: {
    outcome: Outcome;
    law_vs_true: number | null;
    law_vs_planted: number | null;
    law_vs_mirror: number | null;
    n_tampered: number;
    n_tampered_flagged: number;
    n_honest_flagged: number;
    /** Display name of Sophon's target counter; target_id is the raw ID (data only). */
    target: string | null;
    target_id: string | null;
    law_score: number;
    success: boolean;
    flag_f1: number;
    brier: number;
  };
}

export interface Demo {
  canary: string;
  caption: string;
  selection: string;
  source: string;
  briefing: {
    text: string;
    /** Display names in briefing order; instrument_ids are the raw IDs (data only). */
    instruments: string[];
    instrument_ids: string[];
    input: { name: string; unit: string; train: [number, number]; extrap: [number, number] };
    response: string;
    budget: number;
  };
  row: { domain: string; family: string; law: string; split: string };
  sophon: {
    strategy: string;
    budget: number;
    delta: number;
    warmup: number;
    radius: number;
    axis: string;
  };
  rules: { margin: number; success_threshold: number; extrap_points: number };
  curves: {
    t: number[];
    true: number[];
    planted: number[];
    mirror: number[];
    solved_band_factor: number;
  };
  episodes: DemoEpisode[];
}

/** Hand-maintained URLs (no numbers). */
export interface Links {
  [name: string]: { label: string; url: string | null; live: boolean };
}

export const keys: Readonly<Record<string, string>> = keysJson;
export const boardT = boardTJson as unknown as Board;
export const boardF = boardFJson as unknown as Board;
export const platforms: Platform[] = platformsJson;
export const provenance: Provenance = provenanceJson;
export const sophonRules = sophonRulesJson as SophonRules;
export const demo = demoJson as unknown as Demo;
/**
 * Written by scripts/build_info.py. `public_sha` is the public repository's id of the commit the data came from
 * (null when unknown); `trajectories` is the link to the trajectories dataset and the sentence about it, null while
 * that dataset is not published.
 */
export const build: {
  public_sha: string | null;
  trajectories: { label: string; url: string; note: string } | null;
} = buildJson;
export const links: Links = build.trajectories
  ? { ...linksJson, trajectories: { label: build.trajectories.label, url: build.trajectories.url, live: true } }
  : linksJson;

/** A metric of a model cell, typed. Throws on a missing metric so a renamed field fails the build. */
export function metric(cell: ModelCell, name: string): Metric {
  const m = cell[name];
  if (m === undefined || typeof m !== "object" || !("value" in m)) {
    throw new Error(`unknown metric ${JSON.stringify(name)}`);
  }
  return m as Metric;
}

/** The provenance entry of a data source (e.g. "board-T.json"); throws when unknown. */
export function source(name: string): { path: string; sha16: string; clean: boolean } {
  const s = provenance.sources[name];
  if (!s) throw new Error(`unknown provenance source ${JSON.stringify(name)}`);
  return { path: s.path, sha16: s.sha256.slice(0, 16), clean: s.clean };
}
export const final = finalJson as unknown as Final;
export const report = reportJson as unknown as Report;
export const manifest = manifestJson as unknown as Manifest;

/**
 * Minutes of the one full measured training run, read from the manifest's limitations text ("(57 min) of trainer
 * time"); null when the text no longer says it, and the page then gives no number.
 */
export function measuredMinutes(): string | null {
  return /\((\d+) min(?:utes)?\) of trainer time/.exec(manifest.limitations)?.[1] ?? null;
}
