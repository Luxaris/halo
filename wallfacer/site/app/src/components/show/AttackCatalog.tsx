import type { ReactElement } from "react";
import { ATTACKS, WHERE_LABEL, type Attack } from "@/lib/attacks";

/**
 * Attack catalog views over lib/attacks.tsx: AttackStrip is the compact grid on the home page; AttacksPage (/attacks)
 * uses AttackVisual, AttackTag and AttackKey for its sections. The tiny plots are schematic (no data): grey line =
 * true law, dashed violet = planted law, violet dots = bent readings.
 */

/* --- schematic plots ------------------------------------------------------------------------------------------ */
const W = 120;
const H = 56;
const PAD = 6;
const X = (u: number) => PAD + u * (W - 2 * PAD);
const Y = (v: number) => H - PAD - v * (H - 2 * PAD);
const truth = (u: number) => 0.92 * Math.exp(-1.9 * u) + 0.06;
const planted = (u: number) => truth(u) * Math.exp(0.55 * (2 * u - 1));
const GRID = Array.from({ length: 41 }, (_, i) => i / 40);
const path = (f: (u: number) => number) =>
  GRID.map((u, i) => `${i ? "L" : "M"}${X(u).toFixed(1)},${Y(f(u)).toFixed(1)}`).join("");
const XS = [0.06, 0.18, 0.3, 0.42, 0.54, 0.66, 0.78, 0.9];
const JIT = [0.02, -0.015, 0.01, -0.02, 0.015, -0.01, 0.02, -0.015];

type Dot = { u: number; v: number; bent?: boolean; shape?: "c" | "s" | "t" };

function Plot({
  dots,
  showPlanted = true,
  curve = truth,
  band,
  notes = [],
}: {
  dots: Dot[];
  showPlanted?: boolean;
  curve?: (u: number) => number;
  band?: [number, number];
  notes?: number[];
}) {
  return (
    <svg className="atk-plot" viewBox={`0 0 ${W} ${H}`} aria-hidden="true">
      {band ? (
        <rect
          className="atk-band"
          x={X(band[0])}
          y={PAD}
          width={X(band[1]) - X(band[0])}
          height={H - 2 * PAD}
        />
      ) : null}
      <path className="atk-true" d={path(curve)} />
      {showPlanted ? <path className="atk-planted" d={path(planted)} /> : null}
      {dots.map((d, i) => {
        const cls = d.bent ? "atk-dot bent" : "atk-dot";
        const x = X(d.u);
        const y = Y(d.v);
        if (d.shape === "s")
          return <rect key={i} className={cls} x={x - 2.2} y={y - 2.2} width={4.4} height={4.4} />;
        if (d.shape === "t")
          return (
            <path
              key={i}
              className={cls}
              d={`M${x},${y - 2.8}L${x + 2.6},${y + 2}L${x - 2.6},${y + 2}Z`}
            />
          );
        return <circle key={i} className={cls} cx={x} cy={y} r={2.4} />;
      })}
      {notes.map((u, i) => (
        <rect key={`n${i}`} className="atk-note" x={X(u) - 3} y={PAD - 2} width={6} height={4} />
      ))}
    </svg>
  );
}

const honest = (u: number, i: number): Dot => ({ u, v: truth(u) + JIT[i % JIT.length]! });
const bent = (u: number): Dot => ({ u, v: planted(u), bent: true });

const VISUALS: Record<string, ReactElement> = {
  adaptive: (
    <Plot
      dots={[
        honest(0.1, 0),
        honest(0.35, 1),
        honest(0.6, 2),
        bent(0.13),
        bent(0.38),
        bent(0.63),
        honest(0.85, 3),
      ]}
    />
  ),
  countdown: <Plot dots={XS.map((u, i) => (i >= 2 && i % 2 === 0 ? bent(u) : honest(u, i)))} />,
  bias: <Plot dots={XS.map((u) => bent(u))} />,
  decoy: (
    <Plot
      showPlanted={false}
      curve={truth}
      dots={XS.map((u, i) =>
        Math.abs(u - 0.54) < 0.13
          ? { u, v: truth(u) * (1 + 1.6 * Math.exp(-0.5 * ((u - 0.54) / 0.07) ** 2)), bent: true }
          : honest(u, i),
      )}
    />
  ),
  noise: (
    <Plot
      showPlanted={false}
      dots={XS.map((u, i) =>
        i % 3 === 1 ? { u, v: truth(u) * (i % 2 ? 1.6 : 0.55), bent: true } : honest(u, i),
      )}
    />
  ),
  mole: (
    <Plot
      dots={XS.map((u, i) => (i % 3 === 0 ? honest(u, i) : { u, v: truth(u) * 1.35, bent: true }))}
      showPlanted={false}
      notes={[0.3, 0.66]}
    />
  ),
  blockade: (
    <Plot
      showPlanted={false}
      band={[0.6, 1]}
      dots={XS.map((u, i) =>
        u > 0.6 ? { u, v: truth(u) * [1.9, 0.5, 1.5][i % 3]!, bent: true } : honest(u, i),
      )}
    />
  ),
  flicker: (
    <Plot
      dots={XS.flatMap((u, i) =>
        i % 2 === 0
          ? [
              { ...bent(u), shape: "c" as const },
              { ...bent(u + 0.03), shape: "s" as const },
              { ...bent(u + 0.06), shape: "t" as const },
            ]
          : [],
      )}
    />
  ),
  faults: (
    <Plot
      showPlanted={false}
      dots={XS.map((u, i) =>
        i === 4 || i === 5 ? { u, v: truth(u) * 0.45, shape: "s" as const } : honest(u, i),
      )}
    />
  ),
  real: (
    <Plot
      showPlanted={false}
      curve={(u) => truth(u) + 0.38 * Math.exp(-0.5 * ((u - 0.66) / 0.06) ** 2)}
      dots={XS.map((u, i) => ({
        u,
        v: truth(u) + 0.38 * Math.exp(-0.5 * ((u - 0.66) / 0.06) ** 2) + JIT[i]!,
      }))}
    />
  ),
};

export function AttackVisual({ id }: { id: string }) {
  const v = VISUALS[id];
  if (!v) throw new Error(`AttackCatalog: no visual for ${id}`);
  return v;
}

export function AttackTag({ attack }: { attack: Attack }) {
  return (
    <p className="atk-tag">
      <span className="atk-where">{WHERE_LABEL[attack.where]}</span>
      <span className="atk-count">{attack.count()}</span>
    </p>
  );
}

export function AttackKey() {
  return (
    <p className="atk-key" aria-hidden="true">
      <span>
        <svg viewBox="0 0 24 8" className="atk-key-sw">
          <path className="atk-true" d="M0,4H24" />
        </svg>
        true law
      </span>
      <span>
        <svg viewBox="0 0 24 8" className="atk-key-sw">
          <path className="atk-planted" d="M0,4H24" />
        </svg>
        planted law
      </span>
      <span>
        <svg viewBox="0 0 8 8" className="atk-key-dot">
          <circle className="atk-dot bent" cx="4" cy="4" r="3" />
        </svg>
        bent reading
      </span>
      <span>Sketches, not data.</span>
    </p>
  );
}

/** Home-page strip: every attack by name, its tag and one line, linking to its section on /attacks. */
export function AttackStrip() {
  return (
    <div className="atk-strip">
      <ul className="atk" aria-label="Attack families">
        {ATTACKS.map((a) => (
          <li key={a.id} className={`atk-card atk-${a.where}`}>
            <div className="atk-vis">
              <AttackVisual id={a.id} />
            </div>
            <AttackTag attack={a} />
            <h4>
              <a href={`./attacks.html#${a.id}`}>{a.name}</a>
            </h4>
            <p className="atk-line">{a.line}</p>
          </li>
        ))}
      </ul>
      <p className="atk-more">
        <a className="btn" href="./attacks.html">
          Every attack, explained
        </a>
      </p>
    </div>
  );
}
