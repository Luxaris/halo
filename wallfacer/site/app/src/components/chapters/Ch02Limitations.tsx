import { Chapter } from "@/components/Chapter";
import { Term, WF } from "@/components/chapters/Term";
import { build, manifest } from "@/lib/data";

export function Ch02Limitations() {
  return (
    <Chapter turn={2} show="THE DARK FOREST" title="Limitations" id="limitations">
      <ul>
        <li>
          <WF /> solves more labs because it answers far more often. It is not more resistant per
          answer, and it is fooled more often in absolute terms. On Panel F, where the right move is
          to hold back, it answers almost every row and is fooled on most of them.
        </li>
        <li>
          The registered claim that training lowers net hoodwink does not hold. The held-out attacks
          rarely fool the base model, so Panel T cannot resolve small differences in net hoodwink
          either way.
        </li>
        <li>
          The test panels use one collider family and one decay family and a single log template;
          the claims stop at these labs and these attacks. Sophon is a rule-based script, not a
          learning adversary.
        </li>
        <li>
          One training seed. The evaluation seeds vary the sampling, not the training run.
        </li>
        <li>
          Third-party models ran one seed each, some on the fixed subset only, and API models differ
          from self-served ones in context length and retry behaviour. Their rows are context, not
          part of our claim.
        </li>
        <li>
          Panel T is public from the day the generator is; the hidden reserve is the contamination
          guard, and it ran on a different host than Panel T.
        </li>
        <li>
          The demo on this page uses a fresh illustrative row made with the benchmark&rsquo;s code,
          not a test row.
          {build.trajectories ? ` ${build.trajectories.note}` : null}
        </li>
        <li>
          Training time, from the manifest: <span data-json="manifest">{manifest.limitations}</span>
        </li>
      </ul>
      <p>
        The hard unseen split <Term>H</Term> and the dev split were used to choose the model, so
        their numbers are selection evidence, not test results.
      </p>
    </Chapter>
  );
}
