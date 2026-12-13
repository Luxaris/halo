import { keyValue } from "@/lib/keys";

export type BadgeKind = "registered" | "exploratory" | "subset";

/**
 * REGISTERED (ink outline), EXPLORATORY, post hoc (muted text, dashed outline; text from key board.post_hoc),
 * SUBSET <n> ROWS (mono; n from key board.subset_rows). PLAN.md 5.3.
 */
export function Badge({ kind }: { kind: BadgeKind }) {
  switch (kind) {
    case "registered":
      return <span className="badge badge-registered">REGISTERED</span>;
    case "exploratory":
      return (
        <span className="badge badge-exploratory" data-k="board.post_hoc">
          {keyValue("board.post_hoc")}
        </span>
      );
    case "subset":
      return (
        <span className="badge badge-subset">
          SUBSET <span data-k="board.subset_rows">{keyValue("board.subset_rows")}</span> ROWS
        </span>
      );
  }
}
