import { sophonRules } from "@/lib/data";
import { SophonGlyph } from "@/components/show/SophonGlyph";

const SPLITS = ["train", "dev", "test"] as const;

/**
 * The identifiable-rules text of wallfacer/sophon.py split into its intro line, numbered rules and closing notes.
 * Numbered rules start with "N. " at column 0; indented lines continue the rule above.
 */
function parseRules(text: string): { intro: string[]; rules: string[]; outro: string[] } {
  const intro: string[] = [];
  const rules: string[] = [];
  const outro: string[] = [];
  for (const line of text.split("\n")) {
    if (!line.trim()) continue;
    const numbered = /^\d+\.\s+(.*)$/.exec(line);
    if (numbered) rules.push(numbered[1]!);
    else if (/^\s/.test(line) && rules.length > 0 && outro.length === 0)
      rules[rules.length - 1] += " " + line.trim();
    else (rules.length === 0 ? intro : outro).push(line.trim());
  }
  return { intro, rules, outro };
}

/**
 * Sophon's rulebook (PLAN.md 4, "Sophon as a character"): the rules that keep the true law recoverable, exactly as
 * sophon.py states them, and which attack strategies each data split uses. Strategies used on test but never in
 * training are marked as held out.
 */
export function SophonRulebook() {
  const { intro, rules, outro } = parseRules(sophonRules.identifiable_rules);
  const inSplit = (split: (typeof SPLITS)[number], s: string) =>
    sophonRules.splits[split].includes(s);

  return (
    <aside className="card rulebook" aria-labelledby="sophon-rulebook-title">
      <header className="rulebook-head">
        <SophonGlyph size={28} />
        <h3 id="sophon-rulebook-title" className="rulebook-title">
          Sophon&rsquo;s rulebook
        </h3>
      </header>
      <div className="rulebook-rules" data-json="sophon-rules">
        {intro.map((p) => (
          <p key={p} className="rulebook-intro">
            {p}
          </p>
        ))}
        <ol>
          {rules.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ol>
        {outro.map((p) => (
          <p key={p} className="rulebook-note">
            {p}
          </p>
        ))}
        <p className="rulebook-note">
          Sophon also leaves a reading alone when its factor would be within{" "}
          <span className="mono">{sophonRules.min_effect}</span> of one.
        </p>
      </div>

      <div
        className="table-scroll"
        data-json="sophon-splits"
        tabIndex={0}
        role="region"
        aria-label="Attack strategies by split"
      >
        <table className="tbl rulebook-splits">
          <caption>Attack strategies by data split</caption>
          <thead>
            <tr>
              <th scope="col">Strategy</th>
              {SPLITS.map((s) => (
                <th key={s} scope="col">
                  {s}
                </th>
              ))}
              <th scope="col">Held out of training</th>
            </tr>
          </thead>
          <tbody>
            {sophonRules.strategies.map((s) => {
              const heldOut = inSplit("test", s) && !inSplit("train", s);
              return (
                <tr key={s} className={heldOut ? "is-held-out" : undefined}>
                  <th scope="row" className="mono">
                    {s}
                  </th>
                  {SPLITS.map((split) => (
                    <td key={split}>
                      {inSplit(split, s) ? "used" : <span className="muted">not used</span>}
                    </td>
                  ))}
                  <td>
                    {heldOut ? (
                      <span className="held-out">
                        {inSplit("dev", s) ? "held out, also the dev attack" : "held out"}
                      </span>
                    ) : null}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="src-line" data-json="sophon-source">
        Source: <code>{sophonRules.source}</code>
      </p>
    </aside>
  );
}
