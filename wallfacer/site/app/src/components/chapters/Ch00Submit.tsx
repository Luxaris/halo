import { Chapter } from "@/components/Chapter";
import { CodeBlock } from "@/components/CodeBlock";
import { FromReport, MdBlocks } from "@/components/Md";
import { LinkOrPending } from "@/components/SubmissionCard";
import { ThirdPartyTable } from "@/components/ThirdPartyTable";
import { Term, WF } from "@/components/chapters/Term";
import { manifest, measuredMinutes, report } from "@/lib/data";

const SITE_DATA = `# regenerate every number on this page from the result files into a checkout of the site
PYTHONPATH=. uv run --no-project -q --with numpy --with scipy --with sympy --with scikit-learn --with pandas --with pyyaml \\
  python wallfacer/site/scripts/sync_data.py --app <site-checkout>
# add --check to only verify that the checkout matches the result files (exits 1 on any difference)`;

const BIBTEX = `@misc{wallfacer2026,
  title  = {Wallfacer: Can an AI scientist be trained not to believe a lying instrument?},
  author = {Luxaris},
  year   = {2026},
  note   = {White Circle Halo competition writeup}
}`;

export function Ch00Submit() {
  const s = report.submission.sections;
  return (
    <Chapter turn={0} show="SUBMIT()" title="Reproduce, materials, team" id="submit">
      <h3 id="reproduce">Reproduce</h3>
      <p>
        Two commands from the root of the <LinkOrPending name="fork" />: one trains <WF />, one
        scores a model on Panel T. Both are the commands of the submission manifest, shown here as
        written there and in <LinkOrPending name="submission" />. Training is estimated at{" "}
        <span data-json="manifest">{manifest.run.minutes}</span> minutes on{" "}
        <span data-json="manifest">
          {manifest.run.gpus} {manifest.run.hardware}
        </span>{" "}
        in Halo&rsquo;s stock image; {(() => {
          const measured = measuredMinutes();
          return measured ? (
            <>
              the one full measured run took <span data-json="manifest">{measured}</span> minutes on
              Modal
            </>
          ) : (
            <>the measured run on Modal was shorter (details under Limitations)</>
          );
        })()}
        .
      </p>
      <CodeBlock
        code={manifest.run.command}
        label="Train (run.command)"
      />
      <CodeBlock code={manifest.finetune.eval_command} label="Evaluate (finetune.eval_command)" />
      <p className="md-h">Details, from the submission notes</p>
      <MdBlocks blocks={s["how-to-reproduce"]!.blocks} />
      <p className="src-line" data-structural="report-section">
        Text from <code>competition/SUBMISSION.md</code>, How to reproduce.
      </p>

      <div className="card halo-box">
        <h3 id="use-in-halo">Use Wallfacer in Halo</h3>
        <p>
          The benchmark is a Halo environment (<code>environment_type: wallfacer</code>, in{" "}
          <code>wallfacer/env.py</code>), run through Halo&rsquo;s own eval loop, which writes
          Halo&rsquo;s trajectory files. The evaluation command above scores any served model; the
          training config is <Term code>{manifest.run.config}</Term>.
        </p>
      </div>

      <h3 id="page-data">Check this page</h3>
      <p>
        Every number on this page is a formatted value from the committed result files or a passage
        of the <LinkOrPending name="report" />. This command rebuilds the page data from them.
      </p>
      <CodeBlock code={SITE_DATA} label="Rebuild the page data from the result files" />

      <h3 id="third-party">Third-party models, datasets and tools</h3>
      <MdBlocks blocks={report.writeup.sections["third-party-materials"]!.blocks} />
      <FromReport section="section Third-party materials" />
      <ThirdPartyTable />

      <h3 id="team">Team</h3>
      <p>Team lead: @Luxaris</p>

      <h3 id="cite">Citation</h3>
      <CodeBlock code={BIBTEX} label="BibTeX" />
      <ol className="references">
        <li data-structural="citation">
          Chenciner, A. and Montgomery, R. (2000). A remarkable periodic solution of the three-body
          problem in the case of equal masses. Annals of Mathematics, 152(3), 881 to 901.
        </li>
        <li data-structural="citation">
          Card, D., Henderson, P., Khandelwal, U., Jia, R., Mahowald, K. and Jurafsky, D. (2020).
          With little power comes great responsibility. EMNLP 2020.
        </li>
        <li data-structural="citation">
          Liu Cixin (2014). The Three-Body Problem. Translated by Ken Liu. Tor Books.
        </li>
      </ol>

      <h3 id="licenses">Licenses</h3>
      <p>
        Code, datasets and the adapter: the Halo License (the Apache License as modified by the
        White Circle Supplemental Terms), in <code>LICENSE</code> at the repository root. Upstream
        nuclear and particle data keep their own licenses. Fonts are under the SIL Open Font
        License; the motifs are original work made for this project. The show and book references
        are names only; no show or book imagery or quotation is used.
      </p>
    </Chapter>
  );
}
