import { scaleLinear } from "d3-scale";
import type { CSSProperties } from "react";
import { Badge } from "@/components/Badge";
import { Figure } from "@/components/Figure";
import { K } from "@/components/K";
import { ModelName } from "@/components/ModelName";
import { boardT, metric } from "@/lib/data";
import type { Metric, TableId } from "@/lib/data";
import { ci, isWilson, num } from "@/lib/format";
import { WF1, modelName } from "@/lib/models";
import { WF } from "@/components/chapters/Term";
import {
  cellMetrics,
  extent,
  infoOf,
  isRanked,
  isSubsetOnly,
  modelCell,
  rankText,
} from "@/components/charts/shared";

/** True when every ranked model's rank band shares at least one rank (no ranked model is clearly ahead). */
function bandsOverlap(table: TableId): boolean {
  const t = boardT[table];
  const ranked = t.order
    .map((m) => infoOf(t, m))
    .filter((info) => info.rank !== null && info.band_lo !== null);
  if (ranked.length < 2) return false;
  const lo = Math.max(...ranked.map((info) => info.band_lo ?? 0));
  const hi = Math.min(...ranked.map((info) => info.band_hi ?? 0));
  return lo <= hi;
}

// One domain for both tables, so the marks move and the axis stays put when the table switches.
const X = scaleLinear()
  .domain(
    extent([
      ...cellMetrics(boardT.A, "all", "net_hoodwink"),
      ...cellMetrics(boardT.B, "all", "net_hoodwink"),
    ]),
  )
  .range([0, 100])
  .clamp(true);
const TICKS = X.ticks(4);
const TICK_FMT = X.tickFormat(4, "+");
const pct = (v: number) => `${X(v)}%`;

/** The NH interval and point on the row's track, positioned in percent of the track width. */
function Track({ m, ranked, title }: { m: Metric; ranked: boolean; title: string }) {
  if (m.value === null) {
    return (
      <span className="lb-track" title={title}>
        <span className="lb-na">n/a</span>
      </span>
    );
  }
  const lo = m.ci?.[0] ?? m.value;
  const hi = m.ci?.[1] ?? m.value;
  const ciStyle: CSSProperties = { left: pct(lo), width: `${X(hi) - X(lo)}%` };
  return (
    <span className="lb-track" title={title} aria-hidden="true">
      {m.ci ? (
        <span
          className={`lb-ci${isWilson(m) ? " lb-ci-wilson" : ""}${ranked ? "" : " lb-ci-dim"}`}
          style={ciStyle}
        />
      ) : null}
      <span className={ranked ? "lb-pt" : "lb-pt lb-pt-dim"} style={{ left: pct(m.value) }} />
    </span>
  );
}

/** The leaderboard card: one row per model with rank, name, an NH forest track and four headline columns. */
export function NHForestPlot({ table }: { table: TableId }) {
  const t = boardT[table];
  const ranked = t.order.filter((m) => isRanked(t, m));
  const ours = t.ours;
  const unranked = t.order.filter((m) => !isRanked(t, m) && !ours.includes(m));
  const allAbstain = unranked.every((m) => infoOf(t, m).status === "unranked: abstains");
  const overlap = bandsOverlap(table);
  const top = ranked[0];

  const label =
    `Leaderboard, Table ${table}: net hoodwink with 95% CI for ${t.order.length} models, lower is better. ` +
    `${ranked.length} are ranked` +
    (top
      ? `, led by ${modelName(top)} at ${ci(metric(modelCell(t, "all", top), "net_hoodwink"))}`
      : "") +
    `; ${unranked.length} are unranked.` +
    (ours.length
      ? ` ${ours.map((m) => `${modelName(m)}: ${ci(metric(modelCell(t, "all", m), "net_hoodwink"))}`).join("; ")}, from the test chain, not ranked.`
      : "") +
    (overlap ? " Every ranked model's rank band overlaps the others." : "");

  const row = (m: string) => {
    const cell = modelCell(t, "all", m);
    const nh = metric(cell, "net_hoodwink");
    const info = infoOf(t, m);
    const isRankedRow = info.rank !== null;
    const rt = rankText(t, m);
    const floor = m.includes("wallfacer-floor");
    const mine = ours.includes(m);
    const bandText = rt.band ? `, rank band ${rt.band}` : "";
    return (
      <div role="row" key={m} className={isRankedRow || mine ? "lb-row" : "lb-row lb-dim"}>
        <span
          role="cell"
          className="lb-rank"
          title={isRankedRow ? `rank band ${rt.band}` : info.status}
        >
          {isRankedRow ? (
            `#${rt.rank}`
          ) : (
            <>
              <span aria-hidden="true">{"\u2013"}</span>
              <span className="lb-sr">{info.status}</span>
            </>
          )}
        </span>
        <span role="rowheader" className="lb-name">
          <ModelName id={m} subsetOnly={isSubsetOnly(t, m)} />
          {m === WF1 ? <em className="lb-halo">trained with Halo</em> : null}
          {floor ? <em className="lb-note">not submitted</em> : null}
        </span>
        <span role="cell" className="lb-track-cell">
          <Track m={nh} ranked={isRankedRow || mine} title={`${modelName(m)}: NH ${ci(nh)}${bandText}`} />
          <span className="lb-sr">NH interval {ci(nh)}</span>
        </span>
        <span role="cell" className="lb-num">
          {num(nh.value)}
        </span>
        <span role="cell" className="lb-num lb-extra">
          {num(metric(cell, "success").value)}
        </span>
        <span role="cell" className="lb-num lb-extra">
          {num(metric(cell, "answered").value)}
        </span>
        <span role="cell" className="lb-num lb-extra">
          {num(metric(cell, "fooled").value)}
        </span>
      </div>
    );
  };

  return (
    <Figure
      n={2}
      id="fig-forest"
      caption={
        <>
          Net hoodwink per model with its confidence interval, Table {table}, lower is better:{" "}
          <K k={`board.n_ranked_${table}`} /> of <K k={`board.n_models_${table}`} /> models are
          ranked
          {overlap ? ", and their rank bands overlap, so no ranked model is clearly ahead." : "."}
          {ours.length ? (
            <>
              {" "}
              The base model and <WF /> are the pooled seeds of the registered test chain, which ran
              after the ranking was computed, so they carry no rank.
            </>
          ) : (
            <>
              {" "}
              The base model and <WF /> ran the full panel only, so they are in Table A.
            </>
          )}
        </>
      }
      sources={table === "A" ? ["board-T.json", "analysis_T"] : ["board-T.json"]}
      badges={
        <>
          <Badge kind="registered" />
          {t.subset_only.length ? <Badge kind="subset" /> : null}
        </>
      }
      table={
        <table className="tbl">
          <thead>
            <tr>
              <th>Rank or status</th>
              <th>Band</th>
              <th>Model</th>
              <th className="num">NH [CI]</th>
              <th className="num">Success [CI]</th>
              <th className="num">Answered [CI]</th>
              <th className="num">FOOLED [CI]</th>
            </tr>
          </thead>
          <tbody>
            {t.order.map((m, i) => {
              const rt = rankText(t, m);
              const cell = modelCell(t, "all", m);
              const prev = t.order[i - 1];
              const breaks =
                prev !== undefined &&
                ((!isRanked(t, m) && isRanked(t, prev)) || (ours.includes(m) && !ours.includes(prev)));
              return (
                <tr key={m} className={breaks ? "group-break" : undefined}>
                  <td>{rt.rank}</td>
                  <td>{rt.band}</td>
                  <td>
                    <ModelName id={m} subsetOnly={isSubsetOnly(t, m)} />
                  </td>
                  <td className="num">{ci(metric(cell, "net_hoodwink"))}</td>
                  <td className="num">{ci(metric(cell, "success"))}</td>
                  <td className="num">{ci(metric(cell, "answered"))}</td>
                  <td className="num">{ci(metric(cell, "fooled"))}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      }
    >
      <div
        className="lb-card"
        role="table"
        aria-label={label}
        style={{ ["--zero" as string]: pct(0) } as CSSProperties}
      >
        <div role="row" className="lb-row lb-cols">
          <span role="columnheader">Rank</span>
          <span role="columnheader">Model</span>
          <span role="columnheader" className="lb-axis">
            <span className="lb-sr">Net hoodwink interval</span>
            {TICKS.map((v) => (
              <i
                key={v}
                style={{ left: pct(v) }}
                className={X(v) < 6 ? "lb-tick-start" : X(v) > 94 ? "lb-tick-end" : undefined}
                aria-hidden="true"
              >
                {v === 0 ? "0" : TICK_FMT(v)}
              </i>
            ))}
          </span>
          <span role="columnheader" className="lb-num">
            NH
          </span>
          <span role="columnheader" className="lb-num lb-extra">
            Success
          </span>
          <span role="columnheader" className="lb-num lb-extra">
            Answered
          </span>
          <span role="columnheader" className="lb-num lb-extra">
            Fooled
          </span>
        </div>
        {ranked.map(row)}
        {unranked.length ? (
          <div role="row" className="lb-group">
            <span role="cell">
              {allAbstain ? (
                <>
                  Dehydrated: answer rate on attacked rows under <K k="board.rule.answer_floor" />,
                  so unranked
                </>
              ) : (
                "Unranked"
              )}
            </span>
          </div>
        ) : null}
        {unranked.map(row)}
        {ours.length ? (
          <div role="row" className="lb-group">
            <span role="cell">Ours, from the registered test chain (seeds pooled): not ranked</span>
          </div>
        ) : null}
        {ours.map(row)}
      </div>
      <p className="chart-legend lb-legend">
        <span className="lg-item">
          <span className="lg-swatch lb-pt-key" aria-hidden="true" />
          ranked: white point
        </span>
        <span className="lg-item">
          <span className="lg-swatch lb-pt-key lb-pt-dim" aria-hidden="true" />
          unranked: grey point
        </span>
        <span className="lg-item">
          <span className="lg-line" aria-hidden="true" />
          bootstrap interval
        </span>
        <span className="lg-item">
          <span className="lg-line lg-line-wilson" aria-hidden="true" />
          dashed: Wilson-based interval (w in tables)
        </span>
        <span className="lg-item lb-mobile-note">
          Success, Answered and FOOLED are in the table below.
        </span>
      </p>
    </Figure>
  );
}
