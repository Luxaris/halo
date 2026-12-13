import type { ReactNode } from "react";

export interface ChapterProps {
  /** Turn number of the countdown kicker, 12 down to 0 (PLAN.md 3). null: no kicker (chapter 01). */
  turn: number | null;
  /** Show title of the kicker, uppercase, e.g. "WALLFACERS". Ignored when turn is null. */
  show?: string;
  /** Plain h2, e.g. "Leaderboard". */
  title: string;
  /** Anchor id, e.g. "leaderboard". */
  id: string;
  children: ReactNode;
}

/** One chapter: mono kicker "TURN 08 · WALLFACERS", a plain h2, then prose and at most one figure. */
export function Chapter({ turn, show, title, id, children }: ChapterProps) {
  return (
    <section className="chapter" id={id} aria-labelledby={`${id}-h`}>
      {turn !== null && show ? (
        <p className="kicker" data-structural="turn">
          TURN {String(turn).padStart(2, "0")} · {show}
        </p>
      ) : null}
      <h2 id={`${id}-h`}>{title}</h2>
      {children}
    </section>
  );
}
