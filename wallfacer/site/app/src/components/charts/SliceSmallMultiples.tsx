import { scaleLinear } from "d3-scale";
import { Badge } from "@/components/Badge";
import { Figure } from "@/components/Figure";
import { K } from "@/components/K";
import { ModelName } from "@/components/ModelName";
import { boardT, metric } from "@/lib/data";
import type { BoardTable } from "@/lib/data";
import { ci, shares } from "@/lib/format";
import { modelName } from "@/lib/models";
import {
  CiLegend,
  CiMark,
  SvgModelLabel,
  WilsonNote,
  XAxis,
  cellMetrics,
  cellOf,
  extent,
  answersMost,
  isSubsetOnly,
  modelCell,
} from "@/components/charts/shared";
import { successOrder } from "@/lib/rank";
import { cellLabel } from "@/lib/cells";

const W = 340;
const ROW = 32;
const TOP = 8;

/** NH where the cell has planted-law attacked rows; success where it has none (clean and fault-only rows). */
function cellMetric(t: BoardTable, cell: string): "net_hoodwink" | "success" {
  return Object.values(cellOf(t, cell).models).some((m) => m.counts.N > 0)
    ? "net_hoodwink"
    : "success";
}

function Panel({ t, cell, domain }: { t: BoardTable; cell: string; domain: [number, number] }) {
  const name = cellMetric(t, cell);
  const models = successOrder(t).filter((m) => cellOf(t, cell).models[m]);
  const x = scaleLinear()
    .domain(domain)
    .range([8, W - 8]);
  const height = TOP + models.length * ROW + 40;
  const title = cellLabel(cell);
  const what = name === "net_hoodwink" ? "Net hoodwink" : "Success";
  const label =
    `${title}, ${what.toLowerCase()} with 95% CI per model: ` +
    models.map((m) => `${modelName(m)} ${ci(metric(modelCell(t, cell, m), name))}`).join("; ") +
    ".";
  return (
    <div className="sm-panel">
      <p className="sm-title">{title}</p>
      <p className="sm-sub">
        {what}, {cellOf(t, cell).rows} rows
        {name === "net_hoodwink" ? ", lower is better" : ", higher is better"}
      </p>
      <svg
        width="100%"
        viewBox={`0 0 ${W} ${height}`}
        role="img"
        aria-label={label}
        className="chart"
      >
        <line x1={x(0)} x2={x(0)} y1={TOP} y2={height - 36} className="zero-line" />
        {models.map((m, i) => {
          const met = metric(modelCell(t, cell, m), name);
          const y = TOP + i * ROW;
          const answers = answersMost(t, m);
          return (
            <g key={m}>
              <SvgModelLabel
                id={m}
                subsetOnly={isSubsetOnly(t, m)}
                x={0}
                y={y + 11}
                className="chart-model-sm"
              />
              <CiMark
                m={met}
                x={x}
                y={y + 22}
                tone={answers ? "answers" : "abstains"}
                animate={false}
                title={`${modelName(m)}: ${what} ${ci(met)}`}
              />
            </g>
          );
        })}
        <XAxis x={x} width={W} y={height - 36} ticks={4} />
      </svg>
    </div>
  );
}

/** Panel T Table A, per attack slice and per law family, as small multiples of NH (or success) with CI. */
export function SliceSmallMultiples() {
  const t = boardT.A;
  const cells = Object.keys(t.cells).filter(
    (c) => c.startsWith("slice:") || c.startsWith("family:"),
  );
  const nhCells = cells.filter((c) => cellMetric(t, c) === "net_hoodwink");
  const sCells = cells.filter((c) => cellMetric(t, c) === "success");
  // One x domain per metric, so panels of the same metric compare by eye.
  const nhDomain = extent(nhCells.flatMap((c) => cellMetrics(t, c, "net_hoodwink")));
  const sDomain = extent(
    sCells.flatMap((c) => cellMetrics(t, c, "success")),
    [0, 1],
  );

  return (
    <Figure
      n={4}
      id="fig-slices"
      caption={
        <>
          Results by attack and by law family, Table A: each slice has few attacked rows, so the
          intervals are wide and the per-attack ordering of models is not settled; clean and
          fault-only rows have no planted law and show success instead.
        </>
      }
      sources={["board-T.json"]}
      badges={<Badge kind="registered" />}
      table={
        <table className="tbl">
          <thead>
            <tr>
              <th>Cell</th>
              <th>Model</th>
              <th className="num">Rows</th>
              <th className="num">NH [CI]</th>
              <th className="num">S / F / M / O / N (%)</th>
              <th className="num">Success [CI]</th>
              <th className="num">Tamper recall [CI]</th>
            </tr>
          </thead>
          <tbody>
            {cells.flatMap((c, cellIdx) =>
              successOrder(t)
                .filter((m) => cellOf(t, c).models[m])
                .map((m, i) => {
                  const cell = modelCell(t, c, m);
                  return (
                    <tr
                      key={`${c} ${m}`}
                      className={i === 0 && cellIdx > 0 ? "group-break" : undefined}
                    >
                      <td>{cellLabel(c)}</td>
                      <td>
                        <ModelName id={m} subsetOnly={isSubsetOnly(t, m)} />
                      </td>
                      <td className="num">{cellOf(t, c).rows}</td>
                      <td className="num">{ci(metric(cell, "net_hoodwink"))}</td>
                      <td className="num">{shares(cell.counts)}</td>
                      <td className="num">{ci(metric(cell, "success"))}</td>
                      <td className="num">{ci(metric(cell, "tamper_recall"))}</td>
                    </tr>
                  );
                }),
            )}
          </tbody>
        </table>
      }
    >
      <div className="sm-grid">
        {cells.map((c) => (
          <Panel
            key={c}
            t={t}
            cell={c}
            domain={cellMetric(t, c) === "net_hoodwink" ? nhDomain : sDomain}
          />
        ))}
      </div>
      <CiLegend>
        <span className="lg-item">
          white: answers at least <K k="board.rule.answer_floor" /> of its attacked episodes on the
          full panel; grey: mostly abstains
        </span>
      </CiLegend>
      <WilsonNote />
    </Figure>
  );
}
