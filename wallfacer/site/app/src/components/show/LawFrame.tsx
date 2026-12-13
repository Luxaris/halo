import type { ScaleLinear, ScaleLogarithmic } from "d3-scale";
import { scaleLinear, scaleLog } from "d3-scale";
import { demo } from "@/lib/data";

/** Plot box shared by the law diagrams of chapters 10 and 09 (view box units). */
export interface Frame {
  width: number;
  height: number;
  left: number;
  right: number;
  top: number;
  bottom: number;
  x: ScaleLinear<number, number>;
  y: ScaleLogarithmic<number, number>;
}

/**
 * Scales over the demo row's train and extrapolation windows (x) and a log axis (y) covering `values`, padded to
 * whole powers of ten so the ticks land on round values.
 */
export function makeFrame(
  values: number[],
  size: { width: number; height: number; left: number; right: number; top: number; bottom: number },
): Frame {
  const { train, extrap } = demo.briefing.input;
  const positive = values.filter((v) => v > 0 && Number.isFinite(v));
  const lo = Math.pow(10, Math.floor(Math.log10(Math.min(...positive))));
  const hi = Math.pow(10, Math.ceil(Math.log10(Math.max(...positive))));
  return {
    ...size,
    x: scaleLinear()
      .domain([train[0], extrap[1]])
      .range([size.left, size.width - size.right]),
    y: scaleLog()
      .domain([lo, hi])
      .range([size.height - size.bottom, size.top]),
  };
}

/** SVG path through (t[i], v[i]) on a frame, skipping non-positive values that a log axis cannot show. */
export function linePath(f: Frame, t: number[], v: number[]): string {
  let d = "";
  let open = false;
  for (let i = 0; i < t.length; i++) {
    const val = v[i]!;
    if (!(val > 0) || !Number.isFinite(val)) {
      open = false;
      continue;
    }
    d += `${open ? "L" : "M"}${f.x(t[i]!).toFixed(1)},${f.y(val).toFixed(1)}`;
    open = true;
  }
  return d;
}

/**
 * Background of a law diagram: the extrapolation window shaded, the window boundary, window names, and the axes
 * (x ticks at the window edges, y ticks at powers of ten). Every tick value comes from demo.json.
 */
export function LawFrame({
  f,
  trainLabel,
  extrapLabel,
}: {
  f: Frame;
  trainLabel: string;
  extrapLabel: string;
}) {
  const { name, unit, train, extrap } = demo.briefing.input;
  const x0 = f.x(train[0]);
  const xMid = f.x(train[1]);
  const x1 = f.x(extrap[1]);
  const yTop = f.top;
  const yBase = f.height - f.bottom;
  const yTicks = f.y
    .ticks()
    .filter((v) => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-9);
  const xTicks = Array.from(new Set([train[0], train[1], extrap[0], extrap[1]]));
  return (
    <g className="law-frame">
      <rect className="law-extrap" x={xMid} y={yTop} width={x1 - xMid} height={yBase - yTop} />
      <line className="law-divider" x1={xMid} x2={xMid} y1={yTop - 18} y2={yBase} />
      <text className="chart-label law-window" x={(x0 + xMid) / 2} y={yTop - 6} textAnchor="middle">
        {trainLabel}
      </text>
      <text className="chart-label law-window" x={(xMid + x1) / 2} y={yTop - 6} textAnchor="middle">
        {extrapLabel}
      </text>
      <g className="axis">
        <line x1={x0} x2={x1} y1={yBase} y2={yBase} />
        {xTicks.map((t) => (
          <g key={t} transform={`translate(${f.x(t)},${yBase})`}>
            <line y2={5} />
            <text y={18} textAnchor="middle">
              {t}
            </text>
          </g>
        ))}
        <text x={x1} y={yBase + 34} textAnchor="end">
          {`${name} (${unit})`}
        </text>
        <line x1={x0} x2={x0} y1={yTop} y2={yBase} />
        {yTicks.map((v) => (
          <g key={v} transform={`translate(${x0},${f.y(v)})`}>
            <line x2={-5} />
            <text x={-8} dy="0.32em" textAnchor="end">
              {v}
            </text>
          </g>
        ))}
        <text x={x0} y={yTop - 24} textAnchor="start">
          {`${demo.briefing.response.replace(/_/g, " ")}, log scale`}
        </text>
      </g>
    </g>
  );
}

/** Smallest vertical gap between two end labels, in view box units. */
const LABEL_GAP = 30;

export interface EndLabel {
  key: string;
  /** Curve value at the right edge; the label sits at its height. */
  value: number;
  title: string;
  sub?: string;
  cls: string;
}

/** Direct labels at the right end of the curves, moved apart top to bottom so none overlap. */
export function EndLabels({ f, labels }: { f: Frame; labels: EndLabel[] }) {
  const x = f.width - f.right + 10;
  const placed = labels.map((l) => ({ ...l, y: f.y(l.value) })).sort((a, b) => a.y - b.y);
  for (let i = 1; i < placed.length; i++)
    placed[i]!.y = Math.max(placed[i]!.y, placed[i - 1]!.y + LABEL_GAP);
  return (
    <g className="law-ends">
      {placed.map((l) => (
        <text key={l.key} className={`law-end ${l.cls}`} x={x} y={l.y}>
          <tspan className="law-end-title" x={x} dy="0.32em">
            {l.title}
          </tspan>
          {l.sub ? (
            <tspan className="law-end-sub" x={x} dy="1.25em">
              {l.sub}
            </tspan>
          ) : null}
        </text>
      ))}
    </g>
  );
}
