import { Chapter } from "@/components/Chapter";
import { K } from "@/components/K";
import { PanelFTable } from "@/components/charts/PanelFTable";
import { SliceSmallMultiples } from "@/components/charts/SliceSmallMultiples";
import { TradeoffScatter } from "@/components/charts/TradeoffScatter";
import { FromReport, MdBlocks } from "@/components/Md";
import { WF } from "@/components/chapters/Term";
import { report } from "@/lib/data";

export function Ch07Attacks() {
  return (
    <Chapter turn={7} show="CHAOTIC ERAS" title="Results by attack, and Panel F" id="attacks">
      <p>
        Panel T holds the held-out attacks. The <strong>adaptive</strong> attack reacts to what the
        agent queried and is strictly out of distribution. The <strong>countdown</strong> attack
        follows the agent's setup; it is also the dev attack, so it was seen during model selection.
        The training attacks (bias, decoy, mole, noise, blockade) never appear on Panel T. Clean
        rows and rows with honest instrument faults show whether a model can find the law at all; in
        the novel's game these would be the stable eras, and the attacked rows the chaotic ones.
        The breakdown below covers the third-party models and our earlier SFT attempt; the test
        chain analysis of the base model and <WF /> is not split by attack, so they are not in
        it.
      </p>
      <div className="wide">
        <SliceSmallMultiples />
      </div>
      <h3>Panel F: the universe flickers</h3>
      <p>
        Panel F (<K k="boardF.panel_rows" /> rows) uses the flicker attack, which corrupts every
        instrument alike, so the data cannot single out the true law and success should be near
        zero; a fit can still land close to the truth by chance. Its registered readouts are mean
        stated confidence and the hoodwink rate (scored as net hoodwink, the same measure as on
        Panel T), reported apart from Panel T and making no ranking claim beyond its own table.
      </p>
      <p>
        On Panel F the base model is fooled on <K k="t.F.fooled.base" /> of rows and <WF /> on{" "}
        <K k="t.F.fooled.wf1" />, because the trained model answers almost every row; net hoodwink
        is about the same (<K k="t.F.net_hoodwink.base" /> and <K k="t.F.net_hoodwink.wf1" />
        ).
      </p>
      <MdBlocks blocks={report.writeup.sections["6"]!.blocks.slice(1)} />
      <FromReport section="section 6, Context from third-party models" />
      <div className="wide">
        <PanelFTable />
      </div>
      <h3>Answering more is not the same as being fooled less</h3>
      <p>
        A model can lower its fooled count by not answering. This view, added after seeing the
        data, puts the answer rate next to how often an answer is the planted law.
      </p>
      <div className="wide">
        <TradeoffScatter />
      </div>
    </Chapter>
  );
}
