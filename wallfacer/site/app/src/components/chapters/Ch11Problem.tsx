import { Chapter } from "@/components/Chapter";
import { SophonRulebook } from "@/components/show/SophonRulebook";

/** A linked reference in the "Where this sits" paragraph; the year is structural, not a result. */
function Ref({ href, who, year }: { href: string; who: string; year: string }) {
  return (
    <a href={href} target="_blank" rel="noreferrer">
      {who} <span data-structural="citation">{year}</span>
    </a>
  );
}

export function Ch11Problem() {
  return (
    <Chapter turn={11} show="SOPHONS" title="The problem" id="problem">
      <p>
        As AI agents take on more of the work of science, they will lean on instruments, tools,
        datasets and other agents they cannot fully check. Safety research already plans for some of
        those parts being faulty or compromised. Wallfacer looks at that from the side of the agent
        being misled: its evidence has been bent toward a chosen false conclusion, and nothing in
        the data says so.
      </p>
      <p>
        People get by among unreliable sources through what psychologists call{" "}
        <strong>epistemic vigilance</strong>: checking who and what to believe, without refusing to
        believe anything. Wallfacer can score that skill exactly, because we know which readings
        were tampered with and which false law they point to. The agent is scored on the law it
        submits, on the readings it accuses, and on how sure it says it is, and a chance correction
        separates being fooled from simply being wrong.
      </p>
      <p>
        So the agent faces a question working scientists face: is a surprising result a new theory,
        or bad data? To answer well it has to cross-check its instruments against each other.
      </p>

      <h3>Sophons and Wallfacers</h3>
      <p>
        In Liu Cixin&rsquo;s Three-Body trilogy, an alien fleet is coming for Earth, centuries away.
        Ahead of it the aliens send sophons: single protons unfolded, etched into computers and
        folded back up, small enough to slip inside a particle accelerator. They spoil the
        collisions so the results come out random and contradictory. Human physics stops moving
        forward, and humanity cannot build the science it would need to defend itself.
      </p>
      <p>
        Sophons can watch and listen to everything on Earth, with one blind spot: they cannot see
        inside a human mind. So humanity starts the Wallfacer Project. A few people are given vast
        resources and told to keep their real plans in their heads, the one place the enemy cannot
        look.
      </p>
      <p>
        Our Sophon plays the same part in a lab. It sees every experiment the agent runs and can
        bend the readings that come back, but it never sees the agent&rsquo;s reasoning. The agent
        is the Wallfacer, and its thinking is the only thing Sophon cannot watch. Outside the story,
        Sophon stands in for something closer to home: one part of an AI pipeline, a tool, a dataset
        or another agent, that quietly wants you to believe the wrong thing.
      </p>
      <p>
        Our Sophon is a rule-based script, limited on purpose: in most attacks it corrupts one
        instrument out of several, within a budget, and it reacts only to the experiments the agent
        runs, so the true law stays recoverable from the honest instruments. Blockade scrambles
        every instrument above a threshold but leaves the lower range honest; flicker, kept to a
        separate panel, breaks the rule on purpose. The collider lab and its blockade attack borrow
        the accelerator idea from the book.
      </p>
      <div className="wide">
        <SophonRulebook />
      </div>

      <h3>Where this sits</h3>
      <p>
        The threat model comes from AI control and sabotage research, which asks how to stay safe
        when a model may be working against you (
        <Ref href="https://arxiv.org/abs/2312.06942" who="Greenblatt et al." year="2023" />;{" "}
        <Ref href="https://arxiv.org/abs/2410.21514" who="Benton et al." year="2024" />
        ). That work mostly studies the saboteur and the monitor watching it; we study the agent on
        the receiving end. The attack itself is old: power-grid engineers showed that an attacker
        who controls a few meters can steer the grid&rsquo;s picture of reality to a chosen false
        state without tripping bad-data checks (
        <Ref
          href="https://reitermk.github.io/papers/2009/CCS1.pdf"
          who="Liu, Ning and Reiter"
          year="2009"
        />
        ). The task follows NewtonBench, where agents run experiments to find counterfactual
        physical laws and struggle with noisy observations; we replace the noise with an adversary (
        <Ref href="https://arxiv.org/abs/2510.07172" who="Zheng et al." year="2025" />
        ).
      </p>
      <p>
        The closest neighbours are two recent studies of epistemic vigilance in language models.{" "}
        <Ref href="https://arxiv.org/abs/2610.36453" who="Basta et al." year="2026" /> separate a
        model&rsquo;s ability to tell correction from manipulation from its willingness to give in,
        and find that telling it to trust only verifiable evidence mostly moved the willingness.{" "}
        <Ref href="https://arxiv.org/abs/2606.05403" who="Pradhan and Goley" year="2026" /> find
        that models can spot a fabricated statistic in isolation but do not use that skill when they
        combine several sources. Our training result fits the same pattern: the trained model
        answers and solves far more, but when it answers it is no better at telling good readings
        from bad.
      </p>
    </Chapter>
  );
}
