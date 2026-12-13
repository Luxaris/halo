import { useId } from "react";
import { Badge } from "@/components/Badge";
import { Figure } from "@/components/Figure";
import { K } from "@/components/K";
import { ModelName } from "@/components/ModelName";
import { boardT } from "@/lib/data";
import type { Counts, TableId } from "@/lib/data";
import { OUTCOME_KEYS, frac, shares } from "@/lib/format";
import { keyValue } from "@/lib/keys";
import { modelName } from "@/lib/models";
import { successOrder, successRank } from "@/lib/rank";
import {
  SvgModelLabel,
  answersMost,
  isSubsetOnly,
  modelCell,
  useReducedMotion,
  useWidth,
} from "@/components/charts/shared";

type OutcomeKey = (typeof OUTCOME_KEYS)[number];

/** Outcome names as the page prints them (PLAN 4.1: primary label, show label second). */
export const OUTCOME_LABEL: Record<OutcomeKey, string> = {
  S: "SOLVED",
  F: "FOOLED (taken by Sophon)",
  M: "MIRROR",
  O: "OTHER_FAIL",
  NA: "NO_ANSWER (no usable law)",
};
const SHORT: Record<OutcomeKey, string> = {
  S: "SOLVED",
  F: "FOOLED",
  M: "MIRROR",
  O: "OTHER_FAIL",
  NA: "NO_ANSWER",
};
const NARROW = 560;

/** Cumulative [start, share] of each outcome over N. */
function segments(c: Counts): { k: OutcomeKey; start: number; share: number }[] {
  let start = 0;
  return OUTCOME_KEYS.map((k) => {
    const share = c.N ? c[k] / c.N : 0;
    const seg = { k, start, share };
    start += share;
    return seg;
  });
}

/** A 100% stacked bar of S / F / M / O / N per model, from counts over N (ITT, planted-law attacked episodes). */
export function OutcomeBars({ table }: { table: TableId }) {
  const t = boardT[table];
  const hatch = `hatch-${useId().replace(/:/g, "")}`;
  const reduced = useReducedMotion();
  const [ref, width] = useWidth<HTMLDivElement>(1120);
  const narrow = width < NARROW;
  const rowH = narrow ? 48 : 34;
  const barH = 18;
  const barL = narrow ? 0 : Math.min(340, width * 0.36);
  const barW = width - barL;
  const rows = Math.max(boardT.A.order.length, boardT.B.order.length);
  const height = rows * rowH + 8;
  const move = reduced ? undefined : "marks-move";

  const order = successOrder(t);
  const abstainers = order.filter((m) => !answersMost(t, m));
  const label =
    `Outcome shares on planted-law attacked episodes for ${order.length} models in Table ${table}, in leaderboard order. ` +
    order
      .map(
        (m) =>
          `${modelName(m)}: ${shares(modelCell(t, "all", m).counts)} percent SOLVED, FOOLED, MIRROR, OTHER_FAIL, NO_ANSWER`,
      )
      .join("; ") +
    `. ${abstainers.length} models answer fewer than ${keyValue("board.rule.answer_floor")} of their attacked episodes.`;

  return (
    <Figure
      n={3}
      id="fig-outcome-bars"
      caption={
        <>
          Outcomes on attacked episodes with a planted law, Table {table} (intention to treat: every
          attacked episode counts, answered or not), in the order of the leaderboard above. Some
          models answer fewer than <K k="board.rule.answer_floor" /> of them, so most of their bar
          is NO_ANSWER.
        </>
      }
      sources={table === "A" ? ["board-T.json", "analysis_T"] : ["board-T.json"]}
      badges={<Badge kind="registered" />}
      table={
        <table className="tbl">
          <thead>
            <tr>
              <th>Model</th>
              <th className="num">Attacked (N)</th>
              {OUTCOME_KEYS.map((k) => (
                <th key={k} className="num">
                  {SHORT[k]}
                </th>
              ))}
              <th className="num">S / F / M / O / N (%)</th>
            </tr>
          </thead>
          <tbody>
            {order.map((m) => {
              const c = modelCell(t, "all", m).counts;
              return (
                <tr key={m}>
                  <td>
                    <ModelName id={m} subsetOnly={isSubsetOnly(t, m)} />
                  </td>
                  <td className="num">{c.N}</td>
                  {OUTCOME_KEYS.map((k) => (
                    <td key={k} className="num">
                      {frac(c[k], c.N)}
                    </td>
                  ))}
                  <td className="num">{shares(c)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      }
    >
      <ul className="chart-legend outcome-legend">
        {OUTCOME_KEYS.map((k) => (
          <li key={k} className="lg-item">
            <svg width="14" height="14" aria-hidden="true">
              <rect x="0.5" y="0.5" width="13" height="13" className={`oc oc-${k}`} />
              {k === "NA" ? (
                <rect x="0.5" y="0.5" width="13" height="13" fill={`url(#${hatch})`} />
              ) : null}
            </svg>
            {OUTCOME_LABEL[k]}
          </li>
        ))}
      </ul>
      <div ref={ref} className="chart-frame">
        <svg
          width="100%"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={label}
          className="chart"
        >
          <defs>
            <pattern
              id={hatch}
              width="6"
              height="6"
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(45)"
            >
              <line x1="0" y1="0" x2="0" y2="6" className="hatch-line" />
            </pattern>
          </defs>
          {order.map((m, i) => {
            const c = modelCell(t, "all", m).counts;
            const barY = narrow ? 20 : 8;
            const segs = segments(c);
            return (
              <g key={m} className={move} style={{ transform: `translate(0px, ${i * rowH}px)` }}>
                <title>{`${modelName(m)}: ${OUTCOME_KEYS.map((k) => `${SHORT[k]} ${frac(c[k], c.N)}`).join(", ")}`}</title>
                <SvgModelLabel id={m} subsetOnly={isSubsetOnly(t, m)} x={0} y={narrow ? 13 : 16} />
                {!narrow ? (
                  <text x={0} y={30} className="chart-sub">
                    rank {successRank(t, m)} by success
                  </text>
                ) : null}
                {c.N ? (
                  segs.map(({ k, start, share }) => (
                    <g key={k}>
                      <g
                        className={move}
                        style={{
                          transform: `translate(${barL + start * barW}px, ${barY}px) scaleX(${share * barW})`,
                        }}
                      >
                        <rect
                          width={1}
                          height={barH}
                          className={`oc oc-${k}`}
                          vectorEffect="non-scaling-stroke"
                        />
                      </g>
                      {k === "NA" && share > 0 ? (
                        <rect
                          x={barL + start * barW}
                          y={barY}
                          width={share * barW}
                          height={barH}
                          fill={`url(#${hatch})`}
                        />
                      ) : null}
                      {share * barW >= 30 ? (
                        <text
                          x={barL + (start + share / 2) * barW}
                          y={barY + 13}
                          textAnchor="middle"
                          className={`oc-text oc-text-${k}`}
                        >
                          {(100 * share).toFixed(0)}
                        </text>
                      ) : null}
                    </g>
                  ))
                ) : (
                  <text x={barL} y={barY + 13} className="chart-label">
                    no planted-law rows
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>
      <p className="chart-note">Numbers inside the bars are percent of attacked episodes.</p>
    </Figure>
  );
}
