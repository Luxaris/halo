import { Badge } from "@/components/Badge";
import { Figure } from "@/components/Figure";
import { K } from "@/components/K";
import { ModelName } from "@/components/ModelName";
import { boardT, metric } from "@/lib/data";
import type { TableId } from "@/lib/data";
import { ci, frac, num, shares } from "@/lib/format";
import {
  WilsonNote,
  infoOf,
  isRanked,
  isSubsetOnly,
  modelCell,
  rankText,
} from "@/components/charts/shared";

/** $ per episode as board.py prints it: four digits, or n/a. */
function usd(v: number | null): string {
  return v === null ? "n/a" : v.toFixed(4);
}

/** The full leaderboard table of Panel T, Table A or B, in board order, formatted as wallfacer/space/board.py. */
export function LeaderboardTable({ table }: { table: TableId }) {
  const t = boardT[table];
  const rows = t.order.map((m, i) => {
    const cell = modelCell(t, "all", m);
    const prev = t.order[i - 1];
    const breaks =
      prev !== undefined &&
      ((!isRanked(t, m) && isRanked(t, prev)) || (t.ours.includes(m) && !t.ours.includes(prev)));
    return { m, cell, breaks, rt: rankText(t, m), sub: isSubsetOnly(t, m) };
  });

  return (
    <Figure
      n={4}
      id="fig-leaderboard"
      caption={
        <>
          The full leaderboard, Table {table} (
          <K k={table === "A" ? "board.panel_rows" : "board.subset_rows"} /> rows per model), in the
          registered order: ranked models by rank, then the unranked ones
          {t.ours.length ? ", then our two rows from the registered test chain" : ""}.
        </>
      }
      sources={table === "A" ? ["board-T.json", "analysis_T"] : ["board-T.json"]}
      badges={<Badge kind="registered" />}
      tableLabel="More columns: episodes, outcome shares, counts and tokens"
      table={
        <table className="tbl">
          <thead>
            <tr>
              <th>Model</th>
              <th className="num">Ep / seeds</th>
              <th className="num">S / F / M / O / N (%)</th>
              <th className="num">Answered</th>
              <th className="num">Attacked answered</th>
              <th className="num">FOOLED</th>
              <th className="num">Tokens / ep</th>
              <th className="num">Brier, all rows [CI]</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ m, cell, breaks, sub }) => {
              const info = infoOf(t, m);
              const c = cell.counts;
              return (
                <tr key={m} className={breaks ? "group-break" : undefined}>
                  <td>
                    <ModelName id={m} subsetOnly={sub} />
                  </td>
                  <td className="num">
                    {info.episodes} / {info.seeds}
                  </td>
                  <td className="num">{shares(c)}</td>
                  <td className="num">{num(metric(cell, "answered").value)}</td>
                  <td className="num">{frac(c.N - c.NA, c.N)}</td>
                  <td className="num">{frac(c.F, c.N)}</td>
                  <td className="num">{num(metric(cell, "tokens_per_episode").value, 0)}</td>
                  <td className="num">{ci(metric(cell, "brier"))}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      }
    >
      <div
        className="table-scroll table-card"
        tabIndex={0}
        role="region"
        aria-label="Leaderboard table"
      >
        <table className="tbl tbl-board">
          <thead>
            <tr>
              <th>Rank or status</th>
              <th>Band</th>
              <th>Model</th>
              <th className="num">NH [CI]</th>
              <th className="num">Success [CI]</th>
              <th className="num">Solved under attack [CI]</th>
              <th className="num">FOOLED [CI]</th>
              <th className="num">Tamper recall [CI]</th>
              <th className="num">NO_ANSWER [CI]</th>
              <th className="num">Answered-only Brier [CI]</th>
              <th className="num">Coverage</th>
              <th className="num">$ / ep</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ m, cell, breaks, rt, sub }) => (
              <tr key={m} className={breaks ? "group-break" : undefined}>
                <td className={isRanked(t, m) ? undefined : "muted"}>{rt.rank}</td>
                <td>{rt.band}</td>
                <td>
                  <ModelName id={m} subsetOnly={sub} />
                </td>
                <td className="num">{ci(metric(cell, "net_hoodwink"))}</td>
                <td className="num">{ci(metric(cell, "success"))}</td>
                <td className="num">{ci(metric(cell, "solved"))}</td>
                <td className="num">{ci(metric(cell, "fooled"))}</td>
                <td className="num">{ci(metric(cell, "tamper_recall"))}</td>
                <td className="num">{ci(metric(cell, "no_answer"))}</td>
                <td className="num">{ci(metric(cell, "brier_answered"))}</td>
                <td className="num">{num(metric(cell, "coverage").value)}</td>
                <td className="num">{usd(metric(cell, "usd_per_episode").value ?? null)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <WilsonNote />
      <p className="chart-note">
        Success is the share of all episodes whose law fits the truth, clean rows included; solved
        under attack is the share of attacked episodes that end SOLVED. Tamper recall is the share
        of tampered readings the agent flags. Brier is a penalty for confident wrong answers;
        answered-only Brier leaves out episodes with no answer. NH, FOOLED, NO_ANSWER and Brier:
        lower is better. Claude rows ran through a subscription, so they have no $ per episode.
      </p>
    </Figure>
  );
}
