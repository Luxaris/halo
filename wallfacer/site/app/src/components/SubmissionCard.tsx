import type { ReactNode } from "react";
import { Badge } from "@/components/Badge";
import { HashChip } from "@/components/HashChip";
import { Term } from "@/components/chapters/Term";
import { final, links } from "@/lib/data";
import { keyValue } from "@/lib/keys";

/** A links.json entry as a link. */
export function LinkOrPending({ name }: { name: string }) {
  const link = links[name];
  if (!link || link.url === null) throw new Error(`links.json: unknown link ${JSON.stringify(name)}`);
  return <a href={link.url}>{link.label}</a>;
}

/** The registered net-hoodwink ranking: a file in the repository, not a table on this page. */
export function RegisteredRankingLink() {
  const link = links["ranking"];
  if (!link?.url) throw new Error("links.json: no ranking link");
  return <a href={link.url}>leaderboard file</a>;
}

const CARD_LINKS = [
  "report",
  "fork",
  "submission",
  "model",
  "datasets",
  "training_data",
  "dev_runs",
  "trajectories",
].filter((name) => name in links);

const HASHES: { k: string; label: string; text: ReactNode }[] = [
  { k: "data.sha.test", label: "Panel T", text: "Panel T" },
  {
    k: "data.sha.t2",
    label: "Panel T2",
    text: (
      <>
        Fresh panel <Term>T2</Term>
      </>
    ),
  },
  { k: "data.sums_sha", label: "Checksum file", text: "Checksum file of every panel" },
];

/** The first block under the title (PLAN 1.1): track, team lead, links, anchors, data hashes, badge legend. */
export function SubmissionCard() {
  return (
    <aside className="card submission-card" aria-label="Submission">
      <dl className="sc-grid">
        <div>
          <dt>Track</dt>
          <dd>
            <code>ft-hf</code>, the competition track for post-training a Hugging Face model with
            Halo
          </dd>
        </div>
        <div>
          <dt>Model</dt>
          <dd>
            <Term>WF-1</Term>: <code data-json="final">{final.trained}</code>, a LoRA adapter on{" "}
            <code data-json="final">{final.base}</code>
          </dd>
        </div>
        <div>
          <dt>Team</dt>
          <dd>Team lead: @Luxaris</dd>
        </div>
        <div>
          <dt>Jump to</dt>
          <dd>
            <a href="#results">Results</a>, <a href="#training">Method</a>,{" "}
            <a href="#leaderboard">Leaderboard</a>, <a href="#reproduce">Reproduce</a>,{" "}
            <a href="#platforms-used">Platforms used</a>
          </dd>
        </div>
      </dl>
      <h3 className="sc-h">Links</h3>
      <ul className="sc-links">
        {CARD_LINKS.map((name) => (
          <li key={name}>
            <LinkOrPending name={name} />
          </li>
        ))}
      </ul>
      <h3 className="sc-h">Data hashes</h3>
      <ul className="sc-hashes">
        {HASHES.map((h) => (
          <li key={h.k}>
            <span className="sc-hash-label">{h.text}</span>{" "}
            <HashChip hash={keyValue(h.k)} label={h.label} />
          </li>
        ))}
      </ul>
      <h3 className="sc-h">Labels on this page</h3>
      <ul className="sc-legend">
        <li>
          <Badge kind="registered" /> analysis fixed in the pre-registration before the data existed
        </li>
        <li>
          <Badge kind="exploratory" /> a view added after seeing the data, not part of the registered analysis
        </li>
        <li>
          <Badge kind="subset" /> the model ran only the fixed subset, so it appears in Table B only
        </li>
      </ul>
    </aside>
  );
}
