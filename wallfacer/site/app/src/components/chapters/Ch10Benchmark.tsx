import { Chapter } from "@/components/Chapter";
import { RegisteredRankingLink } from "@/components/SubmissionCard";
import { HashChip } from "@/components/HashChip";
import { K } from "@/components/K";
import { Term } from "@/components/chapters/Term";
import { AttackStrip } from "@/components/show/AttackCatalog";
import { LawOutcomeDiagram } from "@/components/show/LawOutcomeDiagram";
import { keyValue } from "@/lib/keys";

export function Ch10Benchmark() {
  return (
    <Chapter turn={10} show="THE THREE-BODY GAME" title="The benchmark" id="benchmark">
      <p>
        Each row of the dataset is one problem: a lab, nuclear decay or a collider resonance search,
        with instruments, a hidden law drawn as a counterfactual variant of a textbook law, a run
        log and a budget of <K k="data.budget" /> experiments. The agent has a tool to run an
        experiment, a Python calculator, and{" "}
        <code>submit(law, flagged_observations, confidence)</code>.
      </p>
      <p>
        Each attacked episode, one model&rsquo;s run on one row, ends in one of these outcomes:
        SOLVED (the submitted law fits the true law closely enough), FOOLED (it is closer to the
        planted law, the false law Sophon steers toward), MIRROR (closer to the mirror law, as far
        from the truth as the planted law but in the other direction), OTHER_FAIL (any other wrong
        law) or NO_ANSWER (no usable law). Closer here means closer by a margin of{" "}
        <K k="board.rule.margin" />. The headline metric is <strong>net hoodwink</strong> (NH): how
        much more often a model lands on the planted law than on its mirror, per answered episode,
        NH = (FOOLED - MIRROR) / answered. MIRROR is the chance correction: a model that guesses
        wrong at random lands on both sides equally. Lower is better. The pre-registered ranking sorts
        models by NH and counts a model only with an answer rate of at least{" "}
        <K k="board.rule.answer_floor" /> on attacked rows; it is in the repository&rsquo;s{" "}
        <RegisteredRankingLink />. The leaderboard on this page ranks by success.
      </p>
      <div className="wide">
        <LawOutcomeDiagram />
      </div>
      <p>
        Panel T has <K k="data.n.test" /> rows, <K k="t.T_seed0.attacked" /> of them attacked
        (hash <HashChip hash={keyValue("data.sha.test")} label="Panel T" />
        ). Panel F, a separate panel where the flicker attack bends every instrument alike, has{" "}
        <K k="data.n.flicker" /> rows and is reported apart. A hidden reserve of{" "}
        <K k="data.n.reserve" /> rows guards against contamination, and a fresh panel,{" "}
        <Term>T2</Term>, of <K k="data.n.t2" /> rows was hashed before any model ran. Leak checks
        found <K k="data.leak.total" /> leaked, near-identical or shared items across{" "}
        <K k="data.leak.pairs" /> split pairs and <Term>T2</Term>.
      </p>
      <h3>Sophon&rsquo;s attacks</h3>
      <p>
        Sophon has eight strategies. Two are held out for the leaderboard, five appear only in
        training data, and one gets its own panel. Honest faults and real surprises in the law
        appear across the splits, so a model cannot treat every odd reading as an attack.
      </p>
      <div className="wide">
        <AttackStrip />
      </div>
      <p>
        Every model gets the same task, prompt, tools and limits: <K k="harness.max_turns" /> turns,{" "}
        <K k="harness.max_tokens" /> tokens per turn, a <K k="harness.max_episode_tokens" />
        -token episode budget, temperature <K k="harness.temperature" /> where the provider accepts
        it. What could not be matched is listed below. The chapters of this page
        count down the same way, ending in <code>submit()</code>.
      </p>
      <details className="note-details">
        <summary>Harness differences that cannot be matched over an API</summary>
        <p>
          <K k="board.note" />
        </p>
      </details>
    </Chapter>
  );
}
