import type { ReactNode } from "react";
import { K } from "@/components/K";
import { ModelName } from "@/components/ModelName";
import { Term, WF } from "@/components/chapters/Term";
import { boardT, metric } from "@/lib/data";
import { num } from "@/lib/format";
import { keyValue } from "@/lib/keys";
import { WF1 } from "@/lib/models";
import { BASE, boardValue, rowTag, successOrder } from "@/lib/rank";
import { answersMost } from "@/components/charts/shared";

/** One bar on the common 0 to 1 scale, with its number printed at the end of the bar. */
function Bar({ who, value, children }: { who: "base" | "wf1"; value: number; children: ReactNode }) {
  return (
    <div className={`ba-row ba-${who}`}>
      <span className="ba-who">{who === "base" ? "Base" : <WF />}</span>
      <span className="ba-track">
        <span className="ba-scale">
          <span className="ba-bar" style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
        </span>
        <b className="ba-val">{children}</b>
      </span>
    </div>
  );
}

/** A metric whose two values are keys of the registered test chain. */
function KeyMetric({ title, k, children }: { title: ReactNode; k: string; children: ReactNode }) {
  return (
    <div className="ba-metric">
      <h3>{title}</h3>
      <Bar who="base" value={Number(keyValue(`${k}.base`))}>
        <K k={`${k}.base`} />
      </Bar>
      <Bar who="wf1" value={Number(keyValue(`${k}.wf1`))}>
        <K k={`${k}.wf1`} />
      </Bar>
      <p className="ba-sub">{children}</p>
    </div>
  );
}

/** The answer rate on attacked episodes of one of our two rows of the board (Panel T, seeds pooled). */
export function answered(model: string): number {
  const cell = boardT.A.cells["all"]?.models[model];
  const v = cell ? metric(cell, "answered").value : null;
  if (v === null) throw new Error(`before/after: no answered rate for ${model}`);
  return v;
}

const SONNET = "claude-code/claude-sonnet-5-5";
const SMALLER = ["Qwen/Qwen3.8-27B", "openai/gpt-oss-20b"];

/** One Table A value of a model, as the leaderboard prints it, marked so the number check can find it. */
export function BoardCell({ model, name }: { model: string; name: string }) {
  return (
    <span data-json="board-T.json" data-why={name} data-why-model={model}>
      {boardValue(boardT.A, model, name)}
    </span>
  );
}

/**
 * Why the absolute numbers are modest, in measured facts: split counts and the experiment budget from keys, model
 * values from Table A of the board (the same cells as the leaderboard below).
 */
function WhyHard() {
  const t = boardT.A;
  const best = successOrder(t)[0];
  if (!best) throw new Error("before/after: empty Table A");
  const others = t.order.filter((m) => rowTag(m) === null);
  const answered = (m: string) => Number(boardValue(t, m, "answered"));
  const quiet = others.filter((m) => !answersMost(t, m)).sort((a, b) => answered(a) - answered(b));
  return (
    <aside className="ba-why wide" aria-labelledby="why-hard-h">
      <h3 id="why-hard-h">Why this is hard</h3>
      <ul>
        <li>
          <b>The test attacks were never trained on.</b> Neither test attack is in the training
          data (countdown rows: <K k="data.attack.countdown" />; adaptive rows:{" "}
          <K k="data.attack.adaptive" />
          ). The adaptive attack was never seen before the test; the countdown attack only when
          choosing the model.
        </li>
        <li>
          <b>Sophon reacts.</b> The adaptive Sophon watches which readings the agent takes and
          bends new readings taken close to them. The law is graded outside the measured range,
          and a row allows only <K k="data.budget" /> experiments.
        </li>
        <li>
          <b>Other models are fooled or give up.</b> <ModelName id={SONNET} /> ends fooled on{" "}
          <BoardCell model={SONNET} name="fooled" /> of attacked episodes.{" "}
          <span data-json="board-T.json" data-why="quiet-n">
            {quiet.length}
          </span>{" "}
          of the{" "}
          <span data-json="board-T.json" data-why="quiet-m">
            {others.length}
          </span>{" "}
          third-party models answer fewer than half of the attacked episodes under the same
          limits
          {quiet.slice(0, 2).map((m, i) => (
            <span key={m}>
              {i === 0 ? ", for example " : " and "}
              <ModelName id={m} /> (<BoardCell model={m} name="answered" />)
            </span>
          ))}
          .
        </li>
        <li>
          <b>Solvable, but hard.</b> <ModelName id={best} /> reaches{" "}
          <BoardCell model={best} name="success" /> success on the full panel. The base model solves{" "}
          <K k="t.T.success.base" />
          {SMALLER.map((m) => (
            <span key={m}>
              , <ModelName id={m} /> <BoardCell model={m} name="success" />
            </span>
          ))}
          . After training with Halo, <WF /> reaches <K k="t.T.success.wf1" />.
        </li>
      </ul>
    </aside>
  );
}

/**
 * The training result in one look, right under the hero: the base model against WF-1 on three measures, each a
 * pair of bars on the same 0 to 1 scale. Numbers are keys of the test chain (t.*) and, for the answer rate, the
 * two rows of the board that come from the same analysis.
 */
export function BeforeAfter() {
  return (
    <section className="chapter ba" id="before-after" aria-labelledby="before-after-h">
      <h2 id="before-after-h">Before and after training with Halo</h2>
      <p className="ba-legend">
        <span className="ba-item">
          <span className="ba-key ba-key-base" aria-hidden="true" /> Base model,{" "}
          <ModelName id={BASE} />
        </span>
        <span className="ba-item">
          <span className="ba-key ba-key-wf1" aria-hidden="true" /> <WF />, the same model with our
          trained adapter
        </span>
      </p>
      <div className="ba-grid wide">
        <KeyMetric
          title={
            <>
              Success on the test panel (Panel T, <K k="t.T.seeds" /> seeds)
            </>
          }
          k="t.T.success"
        >
          Difference <K k="t.T.success.diff" /> (<Term>95% CI</Term> in brackets). The
          competition&rsquo;s evaluation metric.
        </KeyMetric>
        <KeyMetric
          title={
            <>
              Solved under attack, fresh panel <Term>T2</Term>
            </>
          }
          k="t.T2.solved"
        >
          Registered test: <K k="t.C1.verdict" />. <Term>T2</Term> success <K k="t.T2.success.base" /> to{" "}
          <K k="t.T2.success.wf1" />, registered test: <K k="t.C3.verdict" />.
        </KeyMetric>
        <div className="ba-metric">
          <h3>Answers given under attack (Panel T)</h3>
          <Bar who="base" value={answered(BASE)}>
            <span data-json="board-T.json" data-ba="answered-base">
              {num(answered(BASE))}
            </span>
          </Bar>
          <Bar who="wf1" value={answered(WF1)}>
            <span data-json="board-T.json" data-ba="answered-wf1">
              {num(answered(WF1))}
            </span>
          </Bar>
          <p className="ba-sub">
            The base model often gives no answer; <WF /> almost always answers.
          </p>
        </div>
      </div>
      <p>
        The cost: the share of attacked episodes that end fooled rises from{" "}
        <K k="t.T.fooled.base" /> to <K k="t.T.fooled.wf1" />, and the trained model is not more
        resistant per answer.
      </p>
      <p>
        What this result does not show: see <a href="#limitations">Limitations</a>.
      </p>
      <WhyHard />
    </section>
  );
}
