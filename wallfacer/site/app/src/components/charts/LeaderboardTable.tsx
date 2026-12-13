import { Badge } from "@/components/Badge";
import { Figure } from "@/components/Figure";
import { K } from "@/components/K";
import { ModelName } from "@/components/ModelName";
import { WF } from "@/components/chapters/Term";
import { boardT } from "@/lib/data";
import type { TableId } from "@/lib/data";
import { WF1, modelName } from "@/lib/models";
import { BASE, boardValue, rowTag, successRanks } from "@/lib/rank";
import { isSubsetOnly } from "@/components/charts/shared";

/** The leaderboard (Fig. 2): every model of Panel T, Table A or B, ranked by Success, with four plain columns. */
export function LeaderboardTable({ table }: { table: TableId }) {
  const t = boardT[table];
  const rows = successRanks(t);
  const panel = table === "A" ? "the full Panel T" : "the fixed subset of Panel T";
  const label =
    `Leaderboard, Table ${table}: ${rows.length} models on ${panel}, ranked by success, highest first. ` +
    rows.map((r) => `${r.rank}. ${modelName(r.model)}, success ${r.success}`).join("; ") +
    ".";

  return (
    <Figure
      n={2}
      id="fig-leaderboard"
      caption={
        <>
          Models ranked by success on Panel T, Table {table} (
          <K k={table === "A" ? "board.panel_rows" : "board.subset_rows"} /> rows per model,{" "}
          <K k={`board.n_models_${table}`} /> models), highest first.
        </>
      }
      sources={table === "A" ? ["board-T.json", "analysis_T"] : ["board-T.json"]}
      badges={<Badge kind="exploratory" />}
    >
      <div className="table-scroll table-card" tabIndex={0} role="region" aria-label={label}>
        <table className="tbl lb-simple">
          <thead>
            <tr>
              <th className="num">Rank</th>
              <th>Model</th>
              <th className="num">Success</th>
              <th className="num">Fooled</th>
              <th className="num">Answered</th>
              <th className="num">NH</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ model: m, rank, success }) => {
              const tag = rowTag(m);
              return (
                <tr key={m} className={m === WF1 ? "lb-ours" : m === BASE ? "lb-ours-base" : undefined}>
                  <td className="num lb-rank">{rank}</td>
                  <th scope="row" className="lb-name">
                    <ModelName id={m} subsetOnly={isSubsetOnly(t, m)} />
                    {tag ? <em className={m === WF1 ? "lb-halo" : "lb-note"}>{tag}</em> : null}
                  </th>
                  <td className="num lb-success">
                    <span
                      className="lb-bar"
                      style={{ width: `${Math.round(Number(success) * 100)}px` }}
                      aria-hidden="true"
                    />
                    <span className="lb-val">{success}</span>
                    {m === WF1 ? (
                      <em className="lb-gain">
                        <K k="t.T.success.diff.v" /> from training
                      </em>
                    ) : null}
                  </td>
                  <td className="num">{boardValue(t, m, "fooled")}</td>
                  <td className="num">{boardValue(t, m, "answered")}</td>
                  <td className="num">{boardValue(t, m, "net_hoodwink")}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="chart-note">
        {table === "A" ? (
          <>
            Our two rows pool <K k="t.T.seeds" /> seeds (<K k="t.T.episodes" /> episodes each) and
            are printed to three decimals, as in the test results; every other model ran one seed.
          </>
        ) : (
          <>
            Every model here ran one seed. <WF /> and the base model ran the full panel, so they are
            in Table A.
          </>
        )}{" "}
        Success is the share of all episodes whose law fits the truth. Fooled is the share of
        attacked episodes that end on the planted law, and Answered the share of attacked episodes with a
        usable answer. NH is net hoodwink: among answered attacked episodes, the share that land on
        the planted law minus the share that land on its mirror; lower is better.
      </p>
    </Figure>
  );
}
