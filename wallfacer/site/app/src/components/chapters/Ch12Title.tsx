import { K } from "@/components/K";
import { HeroSky } from "@/components/show/HeroSky";
import { keyValue } from "@/lib/keys";

/** Turn countdown in the hero, 12 down to 00; the current turn (12) is lit. */
function Countdown() {
  const n = Number(keyValue("harness.max_turns"));
  const turns = Array.from({ length: n + 1 }, (_, i) => n - i);
  return (
    <p className="hero-count" data-structural="turn countdown" aria-hidden="true">
      {turns.map((t) => (
        <span key={t} className={t === n ? "on" : undefined}>
          {String(t).padStart(2, "0")}
        </span>
      ))}
    </p>
  );
}

/** Headline numbers of the registered test chain (keys t.*, from the analysis files); nothing is typed by hand. */
function Stats() {
  return (
    <ul className="hero-stats" aria-label="Headline numbers">
      <li>
        <b>
          <K k="t.T.success.wf1" />
        </b>
        Panel T success after training with Halo; base model <K k="t.T.success.base" />
      </li>
      <li>
        <b>
          <K k="t.T2.solved.wf1" />
        </b>
        solved under attack on fresh rows; base <K k="t.T2.solved.base" />, registered test{" "}
        <K k="t.C1.verdict" />
      </li>
      <li>
        <b>
          <K k="t.T.fooled.wf1" />
        </b>
        of attacked episodes end fooled, up from <K k="t.T.fooled.base" />: the cost
      </li>
      <li>
        <b>
          <K k="board.n_models_A" />
        </b>
        models on the full <K k="board.panel_rows" />
        -row test panel
      </li>
    </ul>
  );
}

/**
 * Turn 12, the hero: a full-bleed night sky with the live three-body system, the headline, and the headline stats.
 * It renders its own section (not <Chapter>) so the page title is the one h1.
 */
export function Ch12Title() {
  return (
    <section className="hero" id="top" aria-labelledby="top-h">
      <HeroSky />
      <div className="hero-copy">
        <Countdown />
        <h1 id="top-h">
          Someone is lying <br />
          to the instruments.
        </h1>
        <p className="hero-lede">
          An AI scientist runs experiments to find a hidden physical law. One of its instruments has
          been secretly tampered with to make a false law look true, a stand-in for a compromised
          tool, dataset or agent in an AI pipeline. Can the scientist tell a false theory from
          falsified evidence, point at the readings it distrusts, and say how sure it is? And can
          training make it more wary?
        </p>
        <div className="hero-cta">
          <a className="btn btn-primary" href="#results">
            See the results
          </a>
          <a className="btn" href="#leaderboard">
            Leaderboard
          </a>
          <a className="btn" href="#demo">
            Play against Sophon
          </a>
        </div>
      </div>
      <Stats />
    </section>
  );
}
