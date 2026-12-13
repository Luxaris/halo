import { scaleLinear, scaleSqrt } from "d3-scale";
import { Badge } from "@/components/Badge";
import { Figure } from "@/components/Figure";
import { K } from "@/components/K";
import { ModelName } from "@/components/ModelName";
import { boardT } from "@/lib/data";
import type { TradeoffPoint } from "@/lib/data";
import { frac, num } from "@/lib/format";
import { keyValue } from "@/lib/keys";
import { modelName } from "@/lib/models";
import { SvgModelLabel, XAxis, useWidth } from "@/components/charts/shared";

const NARROW = 620;
const LABEL_GAP = 14;

/** board.tradeoff_rows: "v [lo, hi]w (k / n)" for FOOLED per answer. */
function fpaText(p: TradeoffPoint): string {
  const lohi = p.fooled_per_answer_ci;
  const v =
    lohi === null ? "n/a" : `${num(p.fooled_per_answer)} [${num(lohi[0])}, ${num(lohi[1])}]w`;
  return `${v} (${frac(p.fooled_n, p.answered_n)})`;
}

/** Label y positions pushed apart so no two labels on the same side overlap. */
function spread(items: { key: string; y: number }[], minY: number): Map<string, number> {
  const out = new Map<string, number>();
  let last = -Infinity;
  for (const it of [...items].sort((a, b) => a.y - b.y)) {
    const y = Math.max(it.y, last + LABEL_GAP, minY);
    out.set(it.key, y);
    last = y;
  }
  return out;
}

/** True when the model answers at least the answer-rate floor of its attacked episodes. */
function answers(p: TradeoffPoint): boolean {
  return p.answer_rate >= Number(keyValue("board.rule.answer_floor"));
}

/** One model of the caption's example, with its numbers. */
function desc(p: TradeoffPoint): string {
  return (
    `${modelName(p.model)}: answers ${num(p.answer_rate)} of attacked episodes, NH ${num(p.net_hoodwink)}, ` +
    `success ${num(p.success)}${p.subset_only ? `, ${keyValue("board.subset_rows")}-row subset only` : ""}`
  );
}

/**
 * The caption's example: the lowest-NH model that abstains on at least a tenth of its attacked episodes, against the
 * model with the highest success that answers at least nine in ten. Null when the data does not show the contrast.
 */
function contrast(pts: TradeoffPoint[]): [TradeoffPoint, TradeoffPoint] | null {
  const nh = (p: TradeoffPoint) => p.net_hoodwink ?? Infinity;
  const abstainer = pts.filter((p) => p.answer_rate < 0.9).sort((a, b) => nh(a) - nh(b))[0];
  const answerer = pts
    .filter((p) => p.answer_rate >= 0.9 && (p.success ?? 0) >= 0.5)
    .sort((a, b) => (b.success ?? 0) - (a.success ?? 0))[0];
  if (!abstainer || !answerer || nh(abstainer) >= nh(answerer)) return null;
  return [abstainer, answerer];
}

/** EXPLORATORY, post hoc: Table B answer rate against FOOLED per answer (Wilson CI); dot area = solved under attack. */
export function TradeoffScatter() {
  const t = boardT.B;
  const pts = t.tradeoff;
  const pair = contrast(pts);
  const [ref, width] = useWidth<HTMLDivElement>(1120);
  const narrow = width < NARROW;
  const height = narrow ? 340 : 420;
  const padL = 44;
  const padR = narrow ? 16 : 24;
  const top = 16;
  const bottom = height - 48;
  const yMax = Math.max(...pts.map((p) => p.fooled_per_answer_ci?.[1] ?? p.fooled_per_answer ?? 0));
  const x = scaleLinear()
    .domain([0, 1])
    .range([padL, width - padR]);
  const y = scaleLinear().domain([0, yMax]).nice().range([bottom, top]);
  const r = scaleSqrt()
    .domain([0, 1])
    .range([2, narrow ? 12 : 16]);

  // Direct labels on wide screens: points right of the middle are labelled on their left, the rest on their right.
  const left = spread(
    pts
      .filter((p) => p.answer_rate > 0.5)
      .map((p) => ({ key: p.model, y: y(p.fooled_per_answer ?? 0) + 4 })),
    top + 8,
  );
  const right = spread(
    pts
      .filter((p) => p.answer_rate <= 0.5)
      .map((p) => ({ key: p.model, y: y(p.fooled_per_answer ?? 0) + 4 })),
    top + 8,
  );

  const label =
    "Exploratory, post hoc. Table B, answer rate on attacked rows against FOOLED per answered attacked episode, " +
    "with Wilson 95% CI; dot area is solved under attack. " +
    pts
      .map(
        (p) =>
          `${modelName(p.model)}${p.subset_only ? " (subset only)" : ""}: answers ${num(p.answer_rate)}, ` +
          `FOOLED per answer ${num(p.fooled_per_answer)}, solved ${num(p.solved)}, ` +
          (answers(p) ? "answers most attacked episodes" : "mostly abstains"),
      )
      .join("; ") +
    ".";

  return (
    <Figure
      n={6}
      id="fig-tradeoff"
      caption={
        <>
          Answer rate against FOOLED per answer on Table B, third-party models and our earlier SFT
          floor (the base model and our submitted model did not run this subset on their own). NH
          counts only answered episodes
          {pair ? (
            <span data-json="board-T.json">
              , so a model that abstains often ({desc(pair[0])}) can show a lower NH than one that
              answers almost everything and is mostly right ({desc(pair[1])}).
            </span>
          ) : (
            ", so abstaining can lower it."
          )}
        </>
      }
      sources={["board-T.json"]}
      badges={<Badge kind="exploratory" />}
      table={
        <table className="tbl">
          <thead>
            <tr>
              <th>Model</th>
              <th className="num">Answer rate, attacked</th>
              <th className="num">FOOLED per answer [CI]</th>
              <th className="num">Solved under attack (ITT)</th>
              <th className="num">Success</th>
              <th className="num">NH</th>
            </tr>
          </thead>
          <tbody>
            {pts.map((p) => (
              <tr key={p.model}>
                <td>
                  <ModelName id={p.model} subsetOnly={p.subset_only} />
                </td>
                <td className="num">
                  {num(p.answer_rate)} ({frac(p.answered_n, p.attacked)})
                </td>
                <td className="num">{fpaText(p)}</td>
                <td className="num">{num(p.solved)}</td>
                <td className="num">{num(p.success)}</td>
                <td className="num">{num(p.net_hoodwink)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      }
    >
      <div ref={ref} className="chart-frame">
        <svg
          width="100%"
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label={label}
          className="chart"
        >
          <XAxis
            x={x}
            width={width}
            y={bottom}
            ticks={narrow ? 5 : 10}
            label="Answer rate on attacked rows"
          />
          <g className="axis" aria-hidden="true">
            <line x1={padL} x2={padL} y1={top} y2={bottom} />
            {y.ticks(5).map((v) => (
              <g key={v} transform={`translate(${padL},${y(v)})`}>
                <line x2={-4} />
                <text x={-8} y={4} textAnchor="end">
                  {num(v, 1)}
                </text>
              </g>
            ))}
            <text transform={`translate(12,${(top + bottom) / 2}) rotate(-90)`} textAnchor="middle">
              FOOLED per answer
            </text>
          </g>
          {pts.map((p, i) => {
            const cx = x(p.answer_rate);
            const v = p.fooled_per_answer;
            const tone = answers(p) ? "answers" : "abstains";
            const lohi = p.fooled_per_answer_ci;
            const onLeft = p.answer_rate > 0.5;
            const ly = (onLeft ? left : right).get(p.model) ?? 0;
            const rad = r(p.solved ?? 0);
            return (
              <g key={p.model} className={`mk mk-${tone}`}>
                <title>{`${modelName(p.model)}: answer rate ${num(p.answer_rate)} (${frac(p.answered_n, p.attacked)}), FOOLED per answer ${fpaText(p)}, solved ${num(p.solved)}`}</title>
                {lohi ? (
                  <line
                    x1={cx}
                    x2={cx}
                    y1={y(lohi[0])}
                    y2={y(lohi[1])}
                    className="mark-ci mark-ci-wilson"
                  />
                ) : null}
                {v !== null ? (
                  <circle
                    cx={cx}
                    cy={y(v)}
                    r={rad}
                    className={p.subset_only ? "mk-dot mk-hollow" : "mk-dot mk-area"}
                  />
                ) : null}
                {narrow ? (
                  <text
                    x={onLeft ? cx - rad - 3 : cx + rad + 3}
                    y={y(v ?? 0) - rad - 2}
                    textAnchor={onLeft ? "end" : "start"}
                    className="chart-index"
                  >
                    {i + 1}
                  </text>
                ) : (
                  <SvgModelLabel
                    id={p.model}
                    subsetOnly={p.subset_only}
                    x={onLeft ? cx - rad - 6 : cx + rad + 6}
                    y={ly}
                    anchor={onLeft ? "end" : "start"}
                    className="chart-model-sm"
                  />
                )}
              </g>
            );
          })}
        </svg>
      </div>
      {narrow ? (
        <ol className="chart-key">
          {pts.map((p) => (
            <li key={p.model}>
              <ModelName id={p.model} subsetOnly={p.subset_only} />
            </li>
          ))}
        </ol>
      ) : null}
      <p className="chart-legend">
        <span className="lg-item">dot area: solved under attack (ITT)</span>
        <span className="lg-item">dashed line: Wilson 95% CI</span>
        <span className="lg-item">hollow: ran the fixed subset only</span>
        <span className="lg-item">
          white: answers at least <K k="board.rule.answer_floor" /> of its attacked episodes; grey:
          mostly abstains
        </span>
      </p>
    </Figure>
  );
}
