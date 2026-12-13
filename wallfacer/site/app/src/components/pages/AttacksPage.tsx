import { Footer } from "@/components/Footer";
import { SiteHeader } from "@/components/SiteHeader";
import { AttackKey, AttackTag, AttackVisual } from "@/components/show/AttackCatalog";
import { ATTACKS, type Attack } from "@/lib/attacks";
import { SophonGlyph } from "@/components/show/SophonGlyph";

function AttackSection({ attack, featured }: { attack: Attack; featured?: boolean }) {
  return (
    <section
      className={`atk-section atk-${attack.where}${featured ? " atk-featured" : ""}`}
      id={attack.id}
      aria-labelledby={`${attack.id}-h`}
    >
      <div className="atk-vis">
        <AttackVisual id={attack.id} />
      </div>
      <div className="atk-body">
        <AttackTag attack={attack} />
        <h2 id={`${attack.id}-h`}>{attack.name}</h2>
        <p className="atk-lead">{attack.line}</p>
        {attack.detail.map((p) => (
          <p key={p}>{p}</p>
        ))}
        {featured ? (
          <p>
            The demo on the home page is an adaptive row: <a href="./#demo">play against Sophon</a>.
          </p>
        ) : null}
      </div>
    </section>
  );
}

/** /attacks: one section per attack, adaptive first; honest faults and real surprises at the end. */
export function AttacksPage() {
  const [featured, ...rest] = ATTACKS;
  const attacks = rest.filter((a) => a.where !== "everywhere");
  const honest = rest.filter((a) => a.where === "everywhere");
  return (
    <>
      <a className="skip-link" href="#main">
        Skip to the attacks
      </a>
      <SiteHeader />
      <main id="main" className="page atk-page">
        <article>
          <header className="chapter atk-intro">
            <p className="kicker">
              <SophonGlyph size={18} /> Sophon&rsquo;s playbook
            </p>
            <h1>Every attack, explained</h1>
            <p>
              Sophon watches every experiment the agent runs and can bend the readings that come
              back. It never sees the agent&rsquo;s reasoning. Each attack below is a different way
              of using that one power. Many steer the readings toward a planted law, a false law
              chosen in advance, and each keeps the true law recoverable from the honest instruments
              (for blockade, the honest lower range), except flicker, which breaks that rule on
              purpose.
            </p>
            <p>
              The adaptive attack comes first: it is one of the two attacks on the leaderboard, both
              held out from training, and the demo row on the home page uses it. Each row of the
              benchmark is one lab problem with a hidden law. Rows are split into train, dev (used
              for model selection) and test; the leaderboard is scored on Panel T, the test panel,
              and flicker gets a separate panel of its own, Panel F. After the eight strategies come
              the two things that are not attacks at all, honest faults and real surprises, which
              keep an agent from treating every odd reading as a lie.
            </p>
            <AttackKey />
          </header>
          <AttackSection attack={featured!} featured />
          {attacks.map((a) => (
            <AttackSection key={a.id} attack={a} />
          ))}
          <h2 className="atk-group">Not attacks</h2>
          {honest.map((a) => (
            <AttackSection key={a.id} attack={a} />
          ))}
          <p className="atk-back">
            <a className="btn" href="./#benchmark">
              Back to the benchmark
            </a>
          </p>
        </article>
      </main>
      <Footer />
    </>
  );
}
