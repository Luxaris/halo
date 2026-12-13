import type { ReactNode } from "react";
import { source } from "@/lib/data";

export interface FigureProps {
  /** Figure number, "Fig. N." */
  n: number;
  /** Id for links, e.g. "fig-leaderboard". */
  id: string;
  /** One sentence that states the finding (plain text or with <K/>). */
  caption: ReactNode;
  /** provenance.json source names, e.g. ["board-T.json"]; rendered as path plus sha256 prefix. */
  sources: string[];
  /** Badges shown above the graphic (e.g. EXPLORATORY). */
  badges?: ReactNode;
  /** The HTML table with every plotted number, inside a <details> block; omitted when the figure is a table. */
  table?: ReactNode;
  /** Summary text of the <details> block. */
  tableLabel?: string;
  /** Use the wide 1120px column. */
  wide?: boolean;
  /** The graphic (SVG or canvas); its numbers come from JSON. */
  children: ReactNode;
}

/** Figure convention (PLAN.md 5.3): number, finding caption, source line with sha prefix, <details> table. */
export function Figure({
  n,
  id,
  caption,
  sources,
  badges,
  table,
  tableLabel,
  wide = true,
  children,
}: FigureProps) {
  return (
    <figure className={wide ? "fig fig-wide" : "fig"} id={id}>
      {badges ? <div className="fig-badges">{badges}</div> : null}
      <div className="fig-body" data-json="figure">
        {children}
      </div>
      <figcaption className="caption">
        <span className="fig-n" data-structural="figure-number">
          Fig. {n}.
        </span>{" "}
        {caption}
      </figcaption>
      <p className="src-line">
        Source:{" "}
        {sources.map((s, i) => {
          const src = source(s);
          return (
            <span key={s} data-json="provenance">
              {i > 0 ? "; " : ""}
              <code>{src.path}</code> sha256 <code>{src.sha16}</code>
            </span>
          );
        })}
      </p>
      {table ? (
      <details className="fig-details">
        <summary>{tableLabel ?? "Every number in this figure"}</summary>
        <div
          className="table-scroll"
          data-json="figure-table"
          tabIndex={0}
          role="region"
          aria-label="Figure data table"
        >
          {table}
        </div>
      </details>
      ) : null}
    </figure>
  );
}
