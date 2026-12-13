import { Chapter } from "@/components/Chapter";
import { FromReport, MdBlocks } from "@/components/Md";
import { platforms, report } from "@/lib/data";

export function Ch03WhiteCircle() {
  const audit = report.writeup.sections["5"]!.blocks.filter(
    (b) => "text" in b && b.text.startsWith("**White Circle"),
  );
  const row = platforms.find((p) => p.track === "white-circle");
  return (
    <Chapter turn={3} show="THE JUDGE" title="White Circle as a grader of the process" id="white-circle">
      <p>
        The benchmark scores the law an agent submits. We also asked whether an outside judge could
        score how the agent worked, by reading its trajectory, and whether that score could serve as
        a training reward. We tested it before using it, with a bar set in advance, and it did not
        clear the bar, so no training run used it.
      </p>
      <MdBlocks blocks={audit} />
      <FromReport section="section 5" />
      {row ? (
        <p>
          In the submission manifest: <span data-json="manifest">{row.text}</span>
        </p>
      ) : null}
    </Chapter>
  );
}
