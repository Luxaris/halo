import { Badge } from "@/components/Badge";
import { Chapter } from "@/components/Chapter";
import { K } from "@/components/K";
import { FromReport, MdBlocks } from "@/components/Md";
import { Term, WF } from "@/components/chapters/Term";
import { manifest, measuredMinutes, report } from "@/lib/data";

/** The White Circle paragraph of section 5 is shown in its own chapter (turn 3), not twice. */
const isWhiteCircle = (text: string) => text.startsWith("**White Circle");

export function Ch05Training() {
  const s = report.writeup.sections;
  const tried = s["5"]!.blocks.filter((b) => !("text" in b && isWhiteCircle(b.text)));
  return (
    <Chapter turn={5} show="STAIRCASE" title="Training with Halo" id="training">
      <p>
        The submitted model, <WF />, is a LoRA adapter on{" "}
        <code data-json="manifest">{manifest.model}</code>, trained with Halo&rsquo;s offline GRPO
        trainer on whole episodes: the base model&rsquo;s own attempts at training labs, scored by
        the benchmark&rsquo;s outcome, plus a small set of solved episodes from a stronger model.
        One training run is estimated at <span data-json="manifest">{manifest.run.minutes}</span>{" "}
        minutes on{" "}
        <span data-json="manifest">
          {manifest.run.gpus} {manifest.run.hardware}
        </span>{" "}
        in Halo&rsquo;s stock image (
        {(() => {
          const measured = measuredMinutes();
          return measured ? (
            <>
              <span data-json="manifest">{measured}</span> minutes measured on Modal
            </>
          ) : (
            <>the measured run on Modal was shorter, details under Limitations</>
          );
        })()}
        ). It was chosen on the dev split and on a hard unseen split before any test panel was
        opened, and every later attempt to beat it failed its own pre-declared bar.
      </p>
      <h3>Method</h3>
      <MdBlocks blocks={s["2"]!.blocks} />
      <FromReport section="section 2, Method" />

      <h3>Dev results: base against the trained model</h3>
      <MdBlocks blocks={s["3"]!.blocks} />
      <FromReport section="section 3" />

      <h3>
        Hard unseen labs (<Term>H</Term>)
      </h3>
      <MdBlocks blocks={s["4"]!.blocks} />
      <FromReport section="section 4" />

      <h3>What we tried, in order</h3>
      <p>
        <Badge kind="registered" /> Each candidate was declared before it was trained. None
        replaced <WF />. On the test panels the shipped model then scored{" "}
        <K k="t.T.success.wf1" /> against <K k="t.T.success.base" /> for the base model (the
        chapter above).
      </p>
      <MdBlocks blocks={tried} />
      <FromReport section="section 5, Training: what we tried" />
    </Chapter>
  );
}
