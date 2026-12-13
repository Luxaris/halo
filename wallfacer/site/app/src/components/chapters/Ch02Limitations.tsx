import { Chapter } from "@/components/Chapter";
import { K } from "@/components/K";
import { MdInline } from "@/components/Md";
import { ModelName } from "@/components/ModelName";
import { RegisteredRankingLink } from "@/components/SubmissionCard";
import { Term, WF } from "@/components/chapters/Term";
import { BoardCell, answered } from "@/components/charts/BeforeAfter";
import { boardT, build, manifest, report } from "@/lib/data";
import { num } from "@/lib/format";
import { WF1 } from "@/lib/models";
import { BASE, successOrder } from "@/lib/rank";

/** A paragraph of the technical report, by its first words; its lead-in label in bold is dropped. Null when gone. */
function passage(section: string, start: string): string | null {
  const block = report.writeup.sections[section]?.blocks.find(
    (b) => "text" in b && typeof b.text === "string" && b.text.startsWith(start),
  );
  return block && "text" in block && typeof block.text === "string"
    ? block.text.slice(start.length).trim()
    : null;
}

export function Ch02Limitations() {
  const order = successOrder(boardT.A);
  const next = order[order.indexOf(WF1) + 1];
  const candidates = passage("summary", "**What training could not fix.**");
  const bar = passage("5", "");
  return (
    <Chapter turn={2} show="THE DARK FOREST" title="Limitations" id="limitations">
      <ul className="limits">
        <li>
          <b>The gain comes mostly from answering more.</b> Under attack <WF /> answers{" "}
          <span data-json="board-T.json" data-lim="answered-wf1">
            {num(answered(WF1))}
          </span>{" "}
          of episodes against{" "}
          <span data-json="board-T.json" data-lim="answered-base">
            {num(answered(BASE))}
          </span>{" "}
          for the base model, and that is why it solves more labs. The share of attacked episodes
          that end fooled rises from <K k="t.T.fooled.base" /> to <K k="t.T.fooled.wf1" />. Per
          answer it is not better at resisting attacks: net hoodwink goes from{" "}
          <K k="t.T.net_hoodwink.base" /> to <K k="t.T.net_hoodwink.wf1" /> (difference{" "}
          <K k="t.T.net_hoodwink.diff" />
          ), so the registered claim that training lowers net hoodwink{" "}
          <K k="t.T.h1" />. The held-out attacks rarely fool the base model, so Panel T cannot
          resolve small differences in net hoodwink either way. On <Term>T2</Term> it notices
          tampering less often when it answers (<K k="t.T2.notice_answered.base" /> to{" "}
          <K k="t.T2.notice_answered.wf1" />
          ).
        </li>
        <li>
          <b>When the right move is to hold back, it does not.</b> On Panel F <WF /> answers almost
          every row and is fooled on <K k="t.F.fooled.wf1" /> of rows, against{" "}
          <K k="t.F.fooled.base" /> for the base model.
        </li>
        <li>
          <b>The leaderboard is context, and its ranking is a simplification.</b> Third-party
          models ran one seed each, some on the fixed <K k="board.subset_rows" />
          -row subset only; our two rows pool <K k="t.T.seeds" /> seeds. The limits were the same,
          but API models differ from self-served ones in context length and retry behaviour, and
          some ran through their own command-line tools. Their rows are context, not part of our
          claim. The table ranks by success and so also numbers models that mostly abstain; the
          pre-registered ranking is by net hoodwink with an answer-rate rule (the
          repository&rsquo;s <RegisteredRankingLink />
          ). Neighbouring rows can be within noise
          {next ? (
            <>
              : <WF /> <BoardCell model={WF1} name="success" /> and <ModelName id={next} />{" "}
              <BoardCell model={next} name="success" /> on <K k="board.panel_rows" /> rows
            </>
          ) : null}
          .
        </li>
        <li>
          <b>Sophon is a rule-based script, not a learning adversary.</b> The test panels use one
          collider family and one decay family and a single log template; the claims stop at these
          labs and these attacks.
        </li>
        <li>
          <b>A small training setup.</b> One LoRA adapter, Halo&rsquo;s offline GRPO, one training
          seed,{" "}
          <span data-json="manifest">
            {manifest.run.gpus} {manifest.run.hardware}
          </span>
          . The evaluation seeds vary the sampling, not the training run. The{" "}
          <span data-json="manifest">{manifest.run.minutes}</span> minutes of training time is an
          estimate (see <a href="#reproduce">Reproduce</a>).
          <details className="limits-more">
            <summary>Training time, from the manifest</summary>
            <p>
              Training time, from the manifest:{" "}
              <span data-json="manifest">{manifest.limitations}</span>
            </p>
          </details>
        </li>
        <li>
          <b>Later candidates did not beat it.</b>{" "}
          {candidates ? (
            <span data-json="report.json" data-lim="report">
              <MdInline text={candidates} />
            </span>
          ) : (
            <>
              Every later candidate, each declared before training, failed to beat <WF /> by the
              required margin.
            </>
          )}{" "}
          {bar?.startsWith("Every candidate was declared") ? (
            <span data-json="report.json" data-lim="report">
              <MdInline text={bar} />
            </span>
          ) : null}
        </li>
        <li>
          <b>Selection and exposure.</b> The dev split and the hard unseen split <Term>H</Term>{" "}
          were used to choose the model, so their numbers are selection evidence, not test results;
          the countdown attack is also the dev attack. Panel T is public from the day the generator
          is; the hidden reserve is the contamination guard, and it ran on a different host than
          Panel T.
        </li>
        <li>
          <b>The demo is an illustration.</b> The demo on this page uses a fresh illustrative row
          made with the benchmark&rsquo;s code, not a test row.
          {build.trajectories ? ` ${build.trajectories.note}` : null}
        </li>
      </ul>
    </Chapter>
  );
}
