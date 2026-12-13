import { useState } from "react";
import { K } from "@/components/K";
import type { TableId } from "@/lib/data";
import { LeaderboardTable } from "@/components/charts/LeaderboardTable";
import { NHForestPlot } from "@/components/charts/NHForestPlot";
import { OutcomeBars } from "@/components/charts/OutcomeBars";

const TABLES: Record<TableId, { label: string; detail: string }> = {
  A: { label: "Table A: full panel", detail: "every model on the full Panel T" },
  B: {
    label: "Table B: fixed subset",
    detail: "every model on the same fixed subset, plus subset-only models",
  },
};
const IDS: readonly TableId[] = ["A", "B"];

/** The Ch08 figure group: one Table A / Table B switch shared by the forest plot, outcome bars and full table. */
export function LeaderboardExplorer() {
  const [table, setTable] = useState<TableId>("A");
  const current = TABLES[table];
  return (
    <div className="lb-explorer fig-wide">
      <div className="lb-switch">
        <div className="seg" role="group" aria-label="Leaderboard table">
          {IDS.map((id) => (
            <button key={id} type="button" aria-pressed={table === id} onClick={() => setTable(id)}>
              {TABLES[id].label}
            </button>
          ))}
        </div>
        <p className="lb-switch-note" aria-live="polite">
          Showing {current.detail} (
          <K k={table === "A" ? "board.n_models_A" : "board.n_models_B"} /> models,{" "}
          <K k={table === "A" ? "board.panel_rows" : "board.subset_rows"} /> rows each). Tables A
          and B are ranked separately.
        </p>
      </div>
      <NHForestPlot table={table} />
      <OutcomeBars table={table} />
      <LeaderboardTable table={table} />
    </div>
  );
}
