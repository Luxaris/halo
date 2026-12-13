import type { ReactNode } from "react";
import { CodeBlock } from "@/components/CodeBlock";
import { links } from "@/lib/data";
import type { MdBlock } from "@/lib/data";

const INLINE = /(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)]+\))/g;

/** Inline Markdown of the report text: `code`, **bold** and [text](url). Everything else is plain text. */
export function MdInline({ text }: { text: string }): ReactNode {
  return text.split(INLINE).map((part, i) => {
    if (part.startsWith("`")) return <code key={i}>{part.slice(1, -1)}</code>;
    if (part.startsWith("**"))
      return (
        <strong key={i}>
          <MdInline text={part.slice(2, -2)} />
        </strong>
      );
    const link = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(part);
    if (link) {
      return (
        <a key={i} href={link[2]}>
          <MdInline text={link[1]!} />
        </a>
      );
    }
    return part;
  });
}

function MdTable({ head, rows }: { head: string[]; rows: string[][] }) {
  return (
    <div
      className="table-scroll wide md-table"
      data-json="report"
      tabIndex={0}
      role="region"
      aria-label="Table from the report"
    >
      <table className="tbl">
        <thead>
          <tr>
            {head.map((h, i) => (
              <th key={i} scope="col">
                <MdInline text={h} />
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((c, j) =>
                j === 0 ? (
                  <th key={j} scope="row">
                    <MdInline text={c} />
                  </th>
                ) : (
                  <td key={j}>
                    <MdInline text={c} />
                  </td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/**
 * Blocks of WRITEUP.md or SUBMISSION.md, rendered as they are written there (report.json, made by sync_data.py).
 * The text and every number in it are the report's own, so each block is marked as data. Blocks are direct
 * children of the chapter, so they take its prose and wide-column styles.
 */
export function MdBlocks({ blocks, codeLabel = "Command" }: { blocks: MdBlock[]; codeLabel?: string }) {
  const out: ReactNode[] = [];
  let i = 0;
  while (i < blocks.length) {
    const b = blocks[i]!;
    if (b.type === "li") {
      const ordered = b.marker !== "-";
      const items: string[] = [];
      const start = ordered ? parseInt(b.marker, 10) : 1;
      while (i < blocks.length) {
        const item = blocks[i]!;
        if (item.type !== "li" || (item.marker !== "-") !== ordered) break;
        items.push(item.text);
        i += 1;
      }
      const lis = items.map((t, j) => (
        <li key={j}>
          <MdInline text={t} />
        </li>
      ));
      out.push(
        ordered ? (
          <ol key={out.length} start={start} className="md" data-json="report">
            {lis}
          </ol>
        ) : (
          <ul key={out.length} className="md" data-json="report">
            {lis}
          </ul>
        ),
      );
      continue;
    }
    if (b.type === "p")
      out.push(
        <p key={out.length} className="md" data-json="report">
          <MdInline text={b.text} />
        </p>,
      );
    else if (b.type === "h")
      out.push(
        <p key={out.length} className="md md-h" data-json="report">
          <MdInline text={b.text} />
        </p>,
      );
    else if (b.type === "code")
      out.push(<CodeBlock key={out.length} code={b.text} label={codeLabel} />);
    else out.push(<MdTable key={out.length} head={b.head} rows={b.rows} />);
    i += 1;
  }
  return <>{out}</>;
}

/** The line under a group of report text: where it comes from and where the whole report is. */
export function FromReport({ section }: { section: string }) {
  const r = links["report"]!;
  return (
    <p className="src-line" data-structural="report-section">
      Text and numbers from the <a href={r.url ?? undefined}>full technical report</a>, {section}. Section numbers in
      this text are the report&rsquo;s.
    </p>
  );
}
