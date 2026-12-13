// Shared pieces of the chart components: board lookups, the width and reduced-motion hooks, and the CI mark.
// Every number drawn here comes from the board JSON and sits inside a Figure body (data-json).
import { useEffect, useRef, useState } from "react";
import type { ReactNode, RefObject } from "react";
import { metric } from "@/lib/data";
import type { Board, BoardTable, Cell, Metric, ModelCell, ModelInfo } from "@/lib/data";
import { keyValue } from "@/lib/keys";
import { isWilson, num } from "@/lib/format";
import { modelName } from "@/lib/models";

/** A cell of a board table by name; throws when missing. */
export function cellOf(t: BoardTable, cell: string): Cell {
  const c = t.cells[cell];
  if (!c) throw new Error(`charts: no cell ${JSON.stringify(cell)}`);
  return c;
}

/** The board info (status, rank, band) of a model; throws when missing. */
export function infoOf(t: BoardTable, model: string): ModelInfo {
  const info = t.models[model];
  if (!info) throw new Error(`charts: no model ${JSON.stringify(model)} in board table`);
  return info;
}

/** True for a ranked model (rank set by the board). */
export function isRanked(t: BoardTable, model: string): boolean {
  return infoOf(t, model).rank !== null;
}

/** The model cell of one model in one cell of a board table; throws when missing. */
export function modelCell(t: BoardTable, cell: string, model: string): ModelCell {
  const c = cellOf(t, cell).models[model];
  if (!c)
    throw new Error(`charts: no cell ${JSON.stringify(cell)} for model ${JSON.stringify(model)}`);
  return c;
}

export function isSubsetOnly(t: BoardTable, model: string): boolean {
  return t.subset_only.includes(model);
}

/** board.rank_text: the rank (with its band) or the status, exactly as the board says. */
export function rankText(t: BoardTable, model: string): { rank: string; band: string } {
  const info = infoOf(t, model);
  if (info.rank === null) return { rank: info.status, band: "" };
  const band = info.band_lo !== null ? `${info.band_lo} to ${info.band_hi}` : "";
  return { rank: String(info.rank), band };
}

/** One-line status for chart labels: "rank 1, band 1 to 4" or the status. */
export function statusLine(t: BoardTable, model: string): string {
  const { rank, band } = rankText(t, model);
  if (!isRanked(t, model)) return rank;
  return band ? `rank ${rank}, band ${band}` : `rank ${rank}`;
}

/** Extent of the CIs (and values) of some metrics, always including zero, padded a little. */
export function extent(ms: Metric[], include: number[] = [0]): [number, number] {
  let lo = Math.min(...include);
  let hi = Math.max(...include);
  for (const m of ms) {
    if (m.value === null) continue;
    lo = Math.min(lo, m.value, m.ci?.[0] ?? m.value);
    hi = Math.max(hi, m.value, m.ci?.[1] ?? m.value);
  }
  const pad = (hi - lo) * 0.04;
  return [lo - pad, hi + pad];
}

/** NH of every model in a cell of a table, for domains. */
export function cellMetrics(t: BoardTable, cell: string, name: string): Metric[] {
  return Object.values(t.cells[cell]?.models ?? {}).map((m) => metric(m, name));
}

/** Width of a container in px, measured after mount; `fallback` on the server and in the first client render. */
export function useWidth<T extends HTMLElement>(fallback: number): [RefObject<T | null>, number] {
  const ref = useRef<T | null>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const measure = () => {
      // Content width: the chart frame is a padded card, and the svg fills only its content box.
      const cs = getComputedStyle(el);
      const inset =
        parseFloat(cs.paddingLeft) +
        parseFloat(cs.paddingRight) +
        parseFloat(cs.borderLeftWidth) +
        parseFloat(cs.borderRightWidth);
      const w = Math.round(el.getBoundingClientRect().width - (Number.isFinite(inset) ? inset : 0));
      if (w > 0) setWidth(w);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

/** True when the reader asked for reduced motion; false on the server and in the first client render. */
export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    if (typeof window === "undefined" || !window.matchMedia) return;
    const q = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReduced(q.matches);
    const on = (e: MediaQueryListEvent) => setReduced(e.matches);
    q.addEventListener("change", on);
    return () => q.removeEventListener("change", on);
  }, []);
  return reduced;
}

/** The SUBSET badge as SVG text (the HTML Badge cannot sit inside an SVG). */
export function SvgSubset() {
  return (
    <tspan className="svg-subset">
      {" "}
      SUBSET <tspan data-k="board.subset_rows">{keyValue("board.subset_rows")}</tspan> ROWS
    </tspan>
  );
}

/** A model label as SVG text, with SUBSET for subset-only models. */
export function SvgModelLabel({
  id,
  subsetOnly,
  x,
  y,
  anchor = "start",
  className = "chart-model",
}: {
  id: string;
  subsetOnly: boolean;
  x: number;
  y: number;
  anchor?: "start" | "end" | "middle";
  className?: string;
}) {
  return (
    <text x={x} y={y} textAnchor={anchor} className={className} data-model={id}>
      {modelName(id)}
      {subsetOnly ? <SvgSubset /> : null}
    </text>
  );
}

/**
 * A point estimate with its 95% CI on a horizontal axis. Positions move through CSS transforms so a table switch
 * animates (.marks-move); the line is one unit long and scaled, with a non-scaling stroke so dashes keep their size.
 */
export function CiMark({
  m,
  x,
  y,
  tone,
  hollow = false,
  animate,
  title,
}: {
  m: Metric;
  x: (v: number) => number;
  y: number;
  tone: "ranked" | "unranked" | "solved" | "fooled";
  hollow?: boolean;
  animate: boolean;
  title: string;
}) {
  const move = animate ? "marks-move" : undefined;
  if (m.value === null) {
    return (
      <text x={x(0) + 6} y={y + 4} className="chart-label">
        n/a
      </text>
    );
  }
  const lo = x(m.ci?.[0] ?? m.value);
  const hi = x(m.ci?.[1] ?? m.value);
  return (
    <g className={`mk mk-${tone}`}>
      <title>{title}</title>
      {m.ci ? (
        <g
          className={move}
          style={{ transform: `translate(${lo}px, ${y}px) scaleX(${Math.max(hi - lo, 0.001)})` }}
        >
          <line
            x1={0}
            x2={1}
            y1={0}
            y2={0}
            className={isWilson(m) ? "mark-ci mark-ci-wilson" : "mark-ci"}
            vectorEffect="non-scaling-stroke"
          />
        </g>
      ) : null}
      <g className={move} style={{ transform: `translate(${x(m.value)}px, ${y}px)` }}>
        <circle r={4} className={hollow ? "mk-dot mk-hollow" : "mk-dot"} />
      </g>
    </g>
  );
}

/**
 * Text anchor that keeps a label of about `half` px on each side of `px` inside [lo, hi]:
 * start-anchored near the left edge, end-anchored near the right edge, centred otherwise.
 */
export function edgeAnchor(
  px: number,
  lo: number,
  hi: number,
  half: number,
): "start" | "middle" | "end" {
  if (px - half < lo) return "start";
  if (px + half > hi) return "end";
  return "middle";
}

/** Axis ticks along the bottom of a plot; tick labels near the svg edges turn inward so they stay inside it. */
export function XAxis({
  x,
  width,
  y,
  ticks,
  digits = 1,
  label,
}: {
  x: { (v: number): number; ticks(n?: number): number[] };
  /** Width of the svg viewBox. */
  width: number;
  y: number;
  ticks: number;
  digits?: number;
  label?: string;
}) {
  const ts = x.ticks(ticks);
  const r = [x(ts[0] ?? 0), x(ts[ts.length - 1] ?? 0)] as const;
  return (
    <g className="axis" aria-hidden="true">
      <line x1={r[0]} x2={r[1]} y1={y} y2={y} />
      {ts.map((t) => (
        <g key={t} transform={`translate(${x(t)},${y})`}>
          <line y2={4} />
          <text y={16} textAnchor={edgeAnchor(x(t), 0, width, 16)}>
            {num(t, digits)}
          </text>
        </g>
      ))}
      {label ? (
        <text x={(r[0] + r[1]) / 2} y={y + 32} textAnchor="middle">
          {label}
        </text>
      ) : null}
    </g>
  );
}

/** The CI legend shared by the dot-and-line charts. */
export function CiLegend({ children }: { children?: ReactNode }) {
  return (
    <p className="chart-legend">
      <span className="lg-item">
        <svg width="28" height="10" aria-hidden="true">
          <line x1="2" x2="26" y1="5" y2="5" className="mark-ci lg-ink" />
          <circle cx="14" cy="5" r="3.5" className="lg-ink-fill" />
        </svg>
        95% bootstrap CI
      </span>
      <span className="lg-item">
        <svg width="28" height="10" aria-hidden="true">
          <line x1="2" x2="26" y1="5" y2="5" className="mark-ci mark-ci-wilson lg-ink" />
          <circle cx="14" cy="5" r="3.5" className="lg-ink-fill" />
        </svg>
        Wilson-based CI (marked w in tables)
      </span>
      {children}
    </p>
  );
}

/** "w" footnote line for tables. */
export function WilsonNote() {
  return (
    <p className="chart-note">
      Intervals ending in w are Wilson-based; the charts draw them dashed.
    </p>
  );
}
