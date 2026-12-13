import { scaleLinear } from "d3-scale";
import { Badge } from "@/components/Badge";
import { Figure } from "@/components/Figure";
import { final } from "@/lib/data";
import type { TestValue } from "@/lib/data";

/** The measures plotted: the registered tests first, then Panel T success and the trade-offs the report states. */
const ROWS: { panel: string; metric: string; label: string; note: string }[] = [
  { panel: "T2", metric: "solved", label: "T2: solved under attack", note: "registered test C1" },
  { panel: "T2", metric: "success", label: "T2: success, all episodes", note: "registered test C3" },
  { panel: "T", metric: "success", label: "Panel T: success", note: "seeds pooled" },
  { panel: "T", metric: "no_submission", label: "Panel T: no submission", note: "lower is better" },
  { panel: "T", metric: "fooled", label: "Panel T: fooled share", note: "lower is better" },
  { panel: "T2", metric: "notice_answered", label: "T2: notice when answering", note: "higher is better" },
  { panel: "F", metric: "fooled", label: "Panel F: fooled share", note: "lower is better" },
];

const W = 760;
const LEFT = 250;
const RIGHT = 24;
const ROW = 44;
const TOP = 14;
const f3 = (v: number | null | undefined, signed = false) =>
  v === null || v === undefined ? "n/a" : `${signed && v >= 0 ? "+" : ""}${v.toFixed(3)}`;
const withCi = (m: TestValue, signed = false) =>
  m.ci ? `${f3(m.value, signed)} [${f3(m.ci[0], signed)}, ${f3(m.ci[1], signed)}]` : f3(m.value, signed);

/** Base against WF-1 on the registered test chain: one row per measure, each side a point with its 95% interval. */
export function TestResultPlot() {
  const x = scaleLinear().domain([0, 1]).range([LEFT, W - RIGHT]);
  const rows = ROWS.map((r) => ({ ...r, m: final.panels[r.panel]!.metrics[r.metric]! }));
  const height = TOP + rows.length * ROW + 36;
  const label =
    "Base model against WF-1 on the registered test chain, value with 95% interval. " +
    rows.map((r) => `${r.label}: base ${withCi(r.m.base)}, WF-1 ${withCi(r.m.trained)}`).join("; ") +
    ".";
  const mark = (m: TestValue, y: number, cls: string) =>
    m.value === null ? null : (
      <g className={cls}>
        {m.ci ? <line x1={x(m.ci[0])} x2={x(m.ci[1])} y1={y} y2={y} className="tr-ci" /> : null}
        <circle cx={x(m.value)} cy={y} r={5} className="tr-dot" />
      </g>
    );
  return (
    <Figure
      n={7}
      id="fig-test"
      caption={
        <>
          The registered test chain, base model against the submitted adapter. Training moves the model from not
          submitting to submitting: success and solved under attack about double, and the fooled
          share rises with them.
        </>
      }
      sources={["analysis_T", "analysis_T2", "analysis_F"]}
      badges={<Badge kind="registered" />}
      table={
        <table className="tbl">
          <thead>
            <tr>
              <th>Measure</th>
              <th className="num">Base [95% CI]</th>
              <th className="num">WF-1 [95% CI]</th>
              <th className="num">WF-1 minus base [95% CI]</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.label}>
                <td>
                  {r.label} ({r.note})
                </td>
                <td className="num">{withCi(r.m.base)}</td>
                <td className="num">{withCi(r.m.trained)}</td>
                <td className="num">{withCi(r.m.diff, true)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      }
    >
      <svg width="100%" viewBox={`0 0 ${W} ${height}`} role="img" aria-label={label} className="chart tr-chart">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t} aria-hidden="true">
            <line x1={x(t)} x2={x(t)} y1={TOP - 6} y2={height - 30} className="tr-grid" />
            <text x={x(t)} y={height - 12} textAnchor="middle" className="chart-label">
              {t}
            </text>
          </g>
        ))}
        {rows.map((r, i) => {
          const y = TOP + i * ROW + ROW / 2;
          return (
            <g key={r.label}>
              <text x={0} y={y - 3} className="tr-name">
                {r.label}
              </text>
              <text x={0} y={y + 13} className="chart-label">
                {r.note}
              </text>
              {mark(r.m.base, y - 7, "tr-base")}
              {mark(r.m.trained, y + 7, "tr-wf")}
              <text x={x(r.m.base.ci?.[1] ?? r.m.base.value ?? 0) + 10} y={y - 3} className="chart-label">
                {f3(r.m.base.value)}
              </text>
              <text
                x={x(r.m.trained.ci?.[1] ?? r.m.trained.value ?? 0) + 10}
                y={y + 11}
                className="tr-val"
              >
                {f3(r.m.trained.value)}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="chart-legend">
        <span className="lg-item">
          <span className="lg-swatch tr-key-base" aria-hidden="true" />
          base model
        </span>
        <span className="lg-item">
          <span className="lg-swatch tr-key-wf" aria-hidden="true" />
          WF-1, the submitted adapter
        </span>
        <span className="lg-item">
          <span className="lg-line" aria-hidden="true" />
          95% interval (row-cluster bootstrap)
        </span>
      </p>
    </Figure>
  );
}
