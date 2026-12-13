import { Badge } from "@/components/Badge";
import { Chapter } from "@/components/Chapter";
import { K } from "@/components/K";
import { FromReport, MdBlocks } from "@/components/Md";
import { TestResultPlot } from "@/components/charts/TestResultPlot";
import { Term, WF } from "@/components/chapters/Term";
import { report } from "@/lib/data";

export function Ch06Test() {
  const blocks = report.writeup.sections["8"]!.blocks;
  return (
    <Chapter turn={6} show="THE REGISTERED TEST" title="Test results: before and after training" id="results">
      <p>
        <Badge kind="registered" /> The test panels were opened once, after the model and the
        analysis were fixed. The base model and <WF /> ran the same rows on the same server. Panel T
        success, the number the evaluation command prints, goes from <K k="t.T.success.base" /> to{" "}
        <K k="t.T.success.wf1" /> over <K k="t.T.seeds" /> seeds, a difference of{" "}
        <K k="t.T.success.diff" />. Both registered tests on the fresh panel <Term>T2</Term> pass:
        solved under attack <K k="t.T2.solved.base" /> to <K k="t.T2.solved.wf1" /> (
        <K k="t.C1.verdict" />
        ), and success <K k="t.T2.success.base" /> to <K k="t.T2.success.wf1" /> (
        <K k="t.C3.verdict" />
        ).
      </p>
      <p>
        The gain has a cost, and the registered claim about resistance does not hold. Net hoodwink
        on Panel T is <K k="t.T.net_hoodwink.wf1" /> against <K k="t.T.net_hoodwink.base" /> (
        <K k="t.T.net_hoodwink.diff" />, <K k="t.T.h1" />
        ). The share of attacked episodes that end fooled rises from <K k="t.T.fooled.base" /> to{" "}
        <K k="t.T.fooled.wf1" />, and on <Term>T2</Term> the model notices tampering less often when
        it answers (<K k="t.T2.notice_answered.base" /> to <K k="t.T2.notice_answered.wf1" />
        ).
      </p>
      <div className="wide">
        <TestResultPlot />
      </div>
      <h3>The full account</h3>
      <MdBlocks blocks={blocks} />
      <FromReport section="section 8, Test results" />
    </Chapter>
  );
}
