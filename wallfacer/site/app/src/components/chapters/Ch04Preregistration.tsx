import { Chapter } from "@/components/Chapter";
import { HashChip } from "@/components/HashChip";
import { FromReport, MdBlocks } from "@/components/Md";
import { Term } from "@/components/chapters/Term";
import { keyValue } from "@/lib/keys";

import { report } from "@/lib/data";

export function Ch04Preregistration() {
  return (
    <Chapter turn={4} show="THE WALLFACER PROJECT" title="Process and pre-registration" id="process">
      <p>
        The rules for every test were written down and committed before the data they apply to
        existed: which panels, which measures, which comparisons count as claims, and what would
        count as failure. Changes after that are dated amendments in the same file. The panels are
        fixed by hash: Panel T <HashChip hash={keyValue("data.sha.test")} label="Panel T" />, fresh
        panel <Term>T2</Term> <HashChip hash={keyValue("data.sha.t2")} label="Panel T2" />.
      </p>
      <MdBlocks blocks={report.writeup.sections["7"]!.blocks} />
      <FromReport section="section 7, Process" />
    </Chapter>
  );
}
