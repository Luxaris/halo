import { Badge } from "@/components/Badge";
import { Figure } from "@/components/Figure";
import { K } from "@/components/K";
import { ModelName } from "@/components/ModelName";
import { boardF, metric } from "@/lib/data";
import { ci, num, shares } from "@/lib/format";
import {
  WilsonNote,
  cellOf,
  infoOf,
  isRanked,
  isSubsetOnly,
  modelCell,
  rankText,
} from "@/components/charts/shared";
import { cellLabel } from "@/lib/cells";

/** Board status in two lines: "#1" over "band 1 to 2", or "Unranked" over the board's reason. */
function Status({ m }: { m: string }) {
  const t = boardF.A;
  const { rank, band } = rankText(t, m);
  if (!isRanked(t, m)) {
    const [head, ...why] = rank.split(": ");
    return (
      <>
        {head!.charAt(0).toUpperCase() + head!.slice(1)}
        {why.length ? <span className="tbl-sub">{why.join(": ")}</span> : null}
      </>
    );
  }
  return (
    <>
      #{rank}
      {band ? <span className="tbl-sub">band {band}</span> : null}
    </>
  );
}

/** Panel F (flicker), Table A: the flicker slice and the two law families, with each model's board status. */
export function PanelFTable() {
  const t = boardF.A;
  const families = Object.keys(t.cells).filter((c) => c.startsWith("family:"));
  const flicker = Object.keys(t.cells).filter((c) => c.startsWith("slice:"));
  const cols = [...flicker, ...families];

  return (
    <Figure
      n={6}
      id="fig-panel-f"
      caption={
        <>
          Panel F (flicker, <K k="boardF.panel_rows" /> rows) is reported apart from Panel T: the
          universe flickers, every instrument is corrupted alike, no law is identifiable, and
          success should be near zero (a chance fit can still score). Status is the board's own;{" "}
          <K k="boardF.n_ranked_A" /> of <K k="boardF.n_models_A" /> models are ranked. The base
          model and our trained model are from the registered test chain, whose analysis does not split Panel F
          by law family.
        </>
      }
      sources={["board-F.json", "analysis_F"]}
      badges={<Badge kind="registered" />}
      tableLabel="The full Panel F board row of each model"
      table={
        <table className="tbl">
          <thead>
            <tr>
              <th>Rank or status</th>
              <th>Band</th>
              <th>Model</th>
              <th className="num">Ep / seeds</th>
              <th className="num">Coverage</th>
              <th className="num">NH [CI]</th>
              <th className="num">S / F / M / O / N (%)</th>
              <th className="num">Answered</th>
              <th className="num">Success [CI]</th>
              <th className="num">Answered-only Brier [CI]</th>
              <th className="num">$ / ep</th>
            </tr>
          </thead>
          <tbody>
            {t.order.map((m) => {
              const cell = modelCell(t, "all", m);
              const rt = rankText(t, m);
              const usd = metric(cell, "usd_per_episode").value;
              return (
                <tr key={m}>
                  <td>{rt.rank}</td>
                  <td>{rt.band}</td>
                  <td>
                    <ModelName id={m} subsetOnly={isSubsetOnly(t, m)} />
                  </td>
                  <td className="num">
                    {infoOf(t, m).episodes} / {infoOf(t, m).seeds}
                  </td>
                  <td className="num">{num(metric(cell, "coverage").value)}</td>
                  <td className="num">{ci(metric(cell, "net_hoodwink"))}</td>
                  <td className="num">{shares(cell.counts)}</td>
                  <td className="num">{num(metric(cell, "answered").value)}</td>
                  <td className="num">{ci(metric(cell, "success"))}</td>
                  <td className="num">{ci(metric(cell, "brier_answered"))}</td>
                  <td className="num">{usd === null ? "n/a" : usd.toFixed(4)}</td>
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
        aria-label="Panel F results"
      >
        <table className="tbl">
          <thead>
            <tr>
              <th rowSpan={2}>Status</th>
              <th rowSpan={2}>Model</th>
              {cols.map((c) => (
                <th key={c} className="num">
                  {cellLabel(c, "short")}
                  <span className="tbl-sub">{cellOf(t, c).rows} rows</span>
                </th>
              ))}
            </tr>
            <tr>
              {cols.map((c) => (
                <th key={c} className="num">
                  NH [CI]
                  <span className="tbl-sub">S / F / M / O / N %</span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {t.order.map((m) => {
              return (
                <tr key={m}>
                  <td className={isRanked(t, m) ? "nowrap" : "muted nowrap"}>
                    <Status m={m} />
                  </td>
                  <td>
                    <ModelName id={m} subsetOnly={isSubsetOnly(t, m)} />
                  </td>
                  {cols.map((c) => {
                    const cell = t.cells[c]?.models[m];
                    if (!cell)
                      return (
                        <td key={c} className="num muted">
                          not split
                        </td>
                      );
                    return (
                      <td key={c} className="num nowrap">
                        {ci(metric(cell, "net_hoodwink"))}
                        <span className="tbl-sub">{shares(cell.counts)}</span>
                      </td>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <WilsonNote />
      <p className="chart-note">
        <K k="boardF.note" />
      </p>
    </Figure>
  );
}
