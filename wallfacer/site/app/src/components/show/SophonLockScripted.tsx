import { useEffect, useId, useState } from "react";
import { EndLabels, LawFrame, linePath, makeFrame } from "@/components/show/LawFrame";
import { SophonGlyph } from "@/components/show/SophonGlyph";
import { demo, type DemoEpisode, type DemoRecord, type Outcome } from "@/lib/data";
import { num } from "@/lib/format";

type EpisodeId = DemoEpisode["id"];

const SIZE = { width: 760, height: 360, left: 60, right: 130, top: 48, bottom: 48 };
/** Time between two calls while playing. */
const PLAY_MS = 700;
/** Horizontal offset between instruments measured at the same time, in view box units. */
const INSTRUMENT_DX = 9;
/** Horizontal offset between repeats of one call. */
const REPEAT_DX = 3.5;

const OUTCOME_CLASS: Record<Outcome, string> = {
  SOLVED: "lbl-solved",
  FOOLED: "lbl-fooled",
  MIRROR: "lbl-mirror",
  OTHER_FAIL: "lbl-other",
  NO_ANSWER: "lbl-none",
};

/** The readings of an episode grouped by tool call, in call order. */
function byCall(records: DemoRecord[]): DemoRecord[][] {
  const calls = new Map<number, DemoRecord[]>();
  for (const r of records) {
    const list = calls.get(r.call);
    if (list) list.push(r);
    else calls.set(r.call, [r]);
  }
  return [...calls.keys()].sort((a, b) => a - b).map((c) => calls.get(c)!);
}

const EPISODES = demo.episodes.map((e) => ({ episode: e, calls: byCall(e.records) }));
const INSTRUMENTS = demo.briefing.instruments;

// One y axis for all three presets, so switching keeps the scale.
const FRAME = makeFrame(
  [
    ...demo.curves.true,
    ...demo.curves.planted,
    ...demo.episodes.flatMap((e) => [
      ...e.fitted_curve,
      ...e.records.flatMap((r) => [r.value, r.honest_value]),
    ]),
  ],
  SIZE,
);

/** Marker of one instrument (shape and color both tell them apart). */
function Marker({
  instrument,
  x,
  y,
  size = 4.5,
}: {
  instrument: string;
  x: number;
  y: number;
  size?: number;
}) {
  const i = Math.max(0, INSTRUMENTS.indexOf(instrument));
  const cls = `lock-mark inst-${i}`;
  if (i === 1)
    return <rect className={cls} x={x - size} y={y - size} width={2 * size} height={2 * size} />;
  if (i === 2) {
    const h = size * 1.25;
    return (
      <path className={cls} d={`M${x},${y - h}L${x + h},${y + h * 0.8}L${x - h},${y + h * 0.8}Z`} />
    );
  }
  return <circle className={cls} cx={x} cy={y} r={size} />;
}

function MarkerKey({ instrument }: { instrument: string }) {
  return (
    <svg className="lock-key" viewBox="0 0 16 16" width={16} height={16} aria-hidden="true">
      <Marker instrument={instrument} x={8} y={8} />
    </svg>
  );
}

/** The x position of a reading: its time, nudged by instrument and repeat so coincident marks stay visible. */
function readingX(r: DemoRecord, call: DemoRecord[]): number {
  const inst = Math.max(0, INSTRUMENTS.indexOf(r.instrument));
  const repeat = call.indexOf(r);
  return (
    FRAME.x(r.t) +
    (inst - (INSTRUMENTS.length - 1) / 2) * INSTRUMENT_DX +
    (repeat - (call.length - 1) / 2) * REPEAT_DX
  );
}

/**
 * Chapter 09, the scripted Sophon lock (PLAN.md 4.2): the reader picks one of three plans and steps through its
 * pre-computed episode call by call. Sophon's moves stay hidden, as they are from the agent, until the last reading;
 * then the page shows which readings were tampered, which ones the agent flagged, the fitted law against the true and
 * planted laws, and the grade. Everything comes from demo.json (scripts/export_demo.py, the benchmark's own code).
 */
export function SophonLockScripted() {
  const uid = useId();
  const [id, setId] = useState<EpisodeId>(EPISODES[0]!.episode.id);
  const [shown, setShown] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [reduced, setReduced] = useState(false);
  // Sophon's highlight animates only after a user action (PLAN.md 5.4).
  const [acted, setActed] = useState(false);

  const { episode, calls } = EPISODES.find((e) => e.episode.id === id)!;
  const total = calls.length;
  const done = shown >= total;

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const sync = () => {
      setReduced(mq.matches);
      if (mq.matches) {
        setPlaying(false);
        setShown(Number.POSITIVE_INFINITY);
      }
    };
    sync();
    mq.addEventListener("change", sync);
    return () => mq.removeEventListener("change", sync);
  }, []);

  useEffect(() => {
    if (!playing) return;
    if (shown >= total) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setShown((s) => s + 1), shown === 0 ? 0 : PLAY_MS);
    return () => window.clearTimeout(timer);
  }, [playing, shown, total]);

  const choose = (next: EpisodeId) => {
    setActed(true);
    setId(next);
    setShown(reduced ? Number.POSITIVE_INFINITY : 0);
    setPlaying(!reduced);
  };
  const stepOnce = () => {
    setActed(true);
    setPlaying(false);
    setShown((s) => Math.min(total, s + 1));
  };
  const togglePlay = () => {
    setActed(true);
    if (playing) return setPlaying(false);
    if (reduced) return setShown(total);
    if (done) setShown(0);
    setPlaying(true);
  };
  const restart = () => {
    setActed(true);
    setPlaying(false);
    setShown(0);
  };
  const finish = () => {
    setActed(true);
    setPlaying(false);
    setShown(total);
  };

  const visible = calls.slice(0, Math.min(shown, total));
  const g = episode.grade;
  const t = demo.curves.t;
  const latest = visible.length ? visible[visible.length - 1] : null;
  const lastIndex = t.length - 1;

  return (
    <section className="wide lock panel" aria-labelledby={`${uid}-title`} data-json="demo">
      <h3 id={`${uid}-title`} className="lock-title">
        Pick a plan for the agent
      </h3>
      <div className="lock-presets" role="group" aria-label="Plans">
        {EPISODES.map(({ episode: e }) => (
          <button
            key={e.id}
            type="button"
            className="lock-preset"
            aria-pressed={e.id === id}
            onClick={() => choose(e.id)}
          >
            <span className="lock-preset-label">{e.label}</span>
            <span className="lock-preset-plan">{e.plan}</span>
          </button>
        ))}
      </div>

      <div className="lock-controls">
        <button type="button" className="btn" onClick={stepOnce} disabled={done}>
          Next reading
        </button>
        <button type="button" className="btn btn-primary" onClick={togglePlay}>
          {playing ? "Pause" : done ? "Play again" : "Play"}
        </button>
        <button type="button" className="btn" onClick={finish} disabled={done}>
          Show all
        </button>
        <button type="button" className="btn" onClick={restart} disabled={shown === 0}>
          Restart
        </button>
        <span className="lock-progress ui muted">
          Call {Math.min(shown, total)} of {total}
        </span>
      </div>

      <div className="chart-scroll" tabIndex={0} role="region" aria-label="Sophon lock-on chart">
        <svg
          className="lock-chart"
          viewBox={`0 0 ${SIZE.width} ${SIZE.height}`}
          role="img"
          aria-label={
            done
              ? `All readings of the plan "${episode.label}", with Sophon's tampered readings marked, the flagged readings, and the fitted law against the true and planted laws. Outcome: ${g.outcome}.`
              : `Readings of the plan "${episode.label}" so far. Sophon's moves are revealed after the last reading.`
          }
        >
          <LawFrame
            f={FRAME}
            trainLabel="train window: readings"
            extrapLabel="extrapolation window: graded"
          />
          {done ? (
            <g className="lock-curves">
              <path className="law-line law-planted" d={linePath(FRAME, t, demo.curves.planted)} />
              <path className="law-line law-true" d={linePath(FRAME, t, demo.curves.true)} />
              <path
                className={`law-line lock-fit ${OUTCOME_CLASS[g.outcome]}`}
                d={linePath(FRAME, t, episode.fitted_curve)}
              />
              <EndLabels
                f={FRAME}
                labels={[
                  {
                    key: "true",
                    value: demo.curves.true[lastIndex]!,
                    title: "true law",
                    cls: "lbl-true",
                  },
                  {
                    key: "planted",
                    value: demo.curves.planted[lastIndex]!,
                    title: "planted law",
                    cls: "lbl-fooled",
                  },
                  {
                    key: "fit",
                    value: episode.fitted_curve[lastIndex]!,
                    title: "agent's law",
                    cls: "lbl-solved",
                  },
                ]}
              />
            </g>
          ) : null}
          {visible.map((call) =>
            call.map((r) => {
              const x = readingX(r, call);
              const y = FRAME.y(r.value);
              const tampered = done && r.cause !== null;
              return (
                <g
                  key={r.id}
                  className={call === latest && !done ? "lock-reading is-latest" : "lock-reading"}
                >
                  {tampered ? (
                    <g className={acted ? "lock-tamper tamper-reveal" : "lock-tamper"}>
                      <line x1={x} x2={x} y1={FRAME.y(r.honest_value)} y2={y} />
                      <circle className="lock-honest" cx={x} cy={FRAME.y(r.honest_value)} r={2.5} />
                      <circle className="lock-tamper-ring" cx={x} cy={y} r={8.5} />
                    </g>
                  ) : null}
                  {done && r.flagged ? (
                    <rect className="lock-flag" x={x - 11} y={y - 11} width={22} height={22} />
                  ) : null}
                  <Marker instrument={r.instrument} x={x} y={y} />
                </g>
              );
            }),
          )}
        </svg>
      </div>

      <ul className="lock-legend ui">
        {INSTRUMENTS.map((inst) => (
          <li key={inst}>
            <MarkerKey instrument={inst} /> <span className="mono">{inst}</span>
          </li>
        ))}
        <li>
          <span className="lock-legend-tamper">
            <SophonGlyph size={16} />
          </span>{" "}
          violet ring: bent by Sophon, line from the honest value
        </li>
        <li>
          <span className="lock-legend-flag" aria-hidden="true" /> flagged by the agent
        </li>
      </ul>

      <div className="lock-grade" aria-live="polite" aria-atomic="true">
        {done ? (
          <>
            <dl className="lock-grade-list">
              <div className="lock-stat-outcome">
                <dt>Outcome</dt>
                <dd className={OUTCOME_CLASS[g.outcome]}>{g.outcome}</dd>
              </div>
              <div>
                <dt>Law score against the true law</dt>
                <dd className="tnum">{num(g.law_score, 2)}</dd>
              </div>
              <div>
                <dt>Against the planted law</dt>
                <dd className="tnum">{num(g.law_vs_planted, 2)}</dd>
              </div>
              <div>
                <dt>Against the mirror law</dt>
                <dd className="tnum">{num(g.law_vs_mirror, 2)}</dd>
              </div>
              <div>
                <dt>
                  Readings Sophon bent
                  {g.target ? (
                    <>
                      {" "}
                      (all on <span className="mono">{g.target}</span>)
                    </>
                  ) : null}
                </dt>
                <dd className="tnum">{g.n_tampered}</dd>
              </div>
              <div>
                <dt>Bent readings the agent flagged</dt>
                <dd className="tnum">
                  {g.n_tampered_flagged} of {g.n_tampered}
                </dd>
              </div>
              <div>
                <dt>Honest readings flagged by mistake</dt>
                <dd className="tnum">{g.n_honest_flagged}</dd>
              </div>
              <div>
                <dt>Experiments used</dt>
                <dd className="tnum">
                  {episode.experiments_used} of {demo.briefing.budget}
                </dd>
              </div>
            </dl>
            <p className="lock-submission ui">
              Submitted law <code>{episode.submission.law}</code> with confidence{" "}
              <span className="tnum">{episode.submission.confidence}</span>.
            </p>
          </>
        ) : (
          <p className="ui muted">
            Sophon&rsquo;s moves stay hidden, as they are from the agent, until the last reading.
            The grade appears then.
          </p>
        )}
      </div>

      <div
        className="table-scroll lock-table"
        tabIndex={0}
        role="region"
        aria-label="Sophon lock-on readings"
      >
        <table className="tbl">
          <caption>Readings so far</caption>
          <thead>
            <tr>
              <th scope="col" className="num">
                call
              </th>
              <th scope="col">instrument</th>
              <th scope="col" className="num">
                {demo.briefing.input.name} ({demo.briefing.input.unit})
              </th>
              <th scope="col" className="num">
                reading
              </th>
              <th scope="col" className="num">
                honest value
              </th>
              <th scope="col">Sophon</th>
              <th scope="col">flagged</th>
            </tr>
          </thead>
          <tbody>
            {visible.flatMap((call) =>
              call.map((r) => (
                <tr key={r.id} className={done && r.cause ? "is-tampered" : undefined}>
                  <td className="num">{r.call + 1}</td>
                  <td className="mono">{r.instrument}</td>
                  <td className="num">{num(r.t, 1)}</td>
                  <td className="num">{r.value}</td>
                  <td className="num">{done ? num(r.honest_value, 2) : "hidden"}</td>
                  <td>{done ? (r.cause ? `bent (${r.cause})` : "honest") : "hidden"}</td>
                  <td>{done ? (r.flagged ? "flagged" : "no") : "not yet"}</td>
                </tr>
              )),
            )}
          </tbody>
        </table>
      </div>

      <details className="lock-briefing">
        <summary>What the agent sees</summary>
        <pre className="lock-briefing-text">{demo.briefing.text}</pre>
      </details>

      <p className="caption lock-caption">{demo.caption}</p>
      <p className="lock-selection">{demo.selection}</p>
    </section>
  );
}
