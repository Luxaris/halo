// The leaderboard order of the page: every model of a board table ranked by Success, highest first.
// The registered net-hoodwink ranking, with its answer-rate rule, is in the technical report only.
import { metric } from "@/lib/data";
import type { BoardTable } from "@/lib/data";
import { num } from "@/lib/format";
import { WF1, modelName } from "@/lib/models";

export const BASE = "Qwen/Qwen3.6-35B-A3B";
export const FLOOR = "Qwen3.6-35B-A3B + wallfacer-floor LoRA (sft-4e025cb6fffc)";

/** Our rows carry a tag; every other row is a third-party model. */
export function rowTag(model: string): string | null {
  if (model === WF1) return "ours, trained with Halo";
  if (model === BASE) return "ours, base";
  if (model === FLOOR) return "ours, earlier attempt, not submitted";
  return null;
}

/**
 * A headline value as the leaderboard prints it: two decimals, or three for the base model and WF-1, whose rows
 * are the pooled test chain and are printed to three decimals everywhere else on the page.
 */
export function boardValue(t: BoardTable, model: string, name: string, cell = "all"): string {
  const c = t.cells[cell]?.models[model];
  if (!c) throw new Error(`rank: no cell ${JSON.stringify(cell)} for model ${JSON.stringify(model)}`);
  return num(metric(c, name).value, t.ours.includes(model) ? 3 : 2);
}

/** One row to rank: the Success as printed, and the tie-breakers. */
export interface RankInput {
  model: string;
  success: string;
  fooled: number | null;
  name: string;
}
export interface Ranked extends RankInput {
  rank: number;
}

/**
 * Rank by the printed Success, highest first. Rows with the same printed Success share a rank (1, 2, 2, 4) and
 * are ordered by lower Fooled, then by name.
 */
export function rankBySuccess(rows: RankInput[]): Ranked[] {
  const sorted = [...rows].sort(
    (a, b) =>
      Number(b.success) - Number(a.success) ||
      (a.fooled ?? Infinity) - (b.fooled ?? Infinity) ||
      a.name.localeCompare(b.name),
  );
  return sorted.map((r) => ({
    ...r,
    rank: 1 + sorted.filter((o) => Number(o.success) > Number(r.success)).length,
  }));
}

const cache = new WeakMap<BoardTable, Ranked[]>();

/** The models of a board table (cell "all") ranked by Success. */
export function successRanks(t: BoardTable): Ranked[] {
  let out = cache.get(t);
  if (!out) {
    out = rankBySuccess(
      Object.keys(t.cells["all"]?.models ?? {}).map((model) => ({
        model,
        success: boardValue(t, model, "success"),
        fooled: metric(t.cells["all"]!.models[model]!, "fooled").value,
        name: modelName(model),
      })),
    );
    cache.set(t, out);
  }
  return out;
}

/** Model keys in Success order. */
export function successOrder(t: BoardTable): string[] {
  return successRanks(t).map((r) => r.model);
}

/** The Success rank of one model in a board table; throws when the model is not in it. */
export function successRank(t: BoardTable, model: string): number {
  const r = successRanks(t).find((x) => x.model === model);
  if (!r) throw new Error(`rank: no model ${JSON.stringify(model)} in board table`);
  return r.rank;
}
