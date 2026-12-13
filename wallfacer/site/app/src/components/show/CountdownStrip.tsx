import type { ReactNode } from "react";
import { SophonGlyph } from "@/components/show/SophonGlyph";

// Grid geometry of one frame: rows are counters, columns are setups (the coarse setting of the inputs other than
// the one being swept, three bins each in sophon._setup).
const W = 300;
const H = 196;
const X0 = 92;
const Y0 = 44;
const CW = 64;
const CH = 44;
const ROWS = ["counter A", "counter B", "counter C"];
const COLS = ["low", "mid", "high"];
const HOME_ROW = 0;
const HOME_COL = 1;

type Dot = { row: number; col: number; slot: number; kind: "plain" | "bent" | "honest" };

function cx(col: number, slot: number) {
  return X0 + col * CW + 16 + slot * 16;
}
function cy(row: number) {
  return Y0 + row * CH + CH / 2;
}

function Grid({
  lockRow,
  lockCol,
  dots,
  children,
}: {
  lockRow?: boolean;
  lockCol?: boolean;
  dots: Dot[];
  children?: ReactNode;
}) {
  return (
    <>
      {COLS.map((c, j) => (
        <text
          key={c}
          className="chart-label"
          x={X0 + j * CW + CW / 2}
          y={Y0 - 10}
          textAnchor="middle"
        >
          {c}
        </text>
      ))}
      <text className="chart-label" x={X0 + (COLS.length * CW) / 2} y={Y0 - 26} textAnchor="middle">
        setup
      </text>
      {ROWS.map((r, i) => (
        <text key={r} className="chart-label" x={X0 - 8} y={cy(i)} dy="0.32em" textAnchor="end">
          {r}
        </text>
      ))}
      {lockRow ? (
        <rect
          className="cd-lock-row"
          x={X0}
          y={Y0 + HOME_ROW * CH}
          width={COLS.length * CW}
          height={CH}
        />
      ) : null}
      {lockCol ? (
        <rect
          className="cd-lock-col"
          x={X0 + HOME_COL * CW}
          y={Y0}
          width={CW}
          height={ROWS.length * CH}
        />
      ) : null}
      {ROWS.map((r, i) =>
        COLS.map((c, j) => (
          <rect
            key={`${r}-${c}`}
            className="cd-cell"
            x={X0 + j * CW}
            y={Y0 + i * CH}
            width={CW}
            height={CH}
          />
        )),
      )}
      {dots.map((d) => (
        <circle
          key={`${d.row}-${d.col}-${d.slot}`}
          className={`cd-dot cd-${d.kind}`}
          cx={cx(d.col, d.slot)}
          cy={cy(d.row)}
          r={4.5}
        />
      ))}
      {children}
    </>
  );
}

const WARMUP: Dot[] = [
  { row: 0, col: 1, slot: 0, kind: "plain" },
  { row: 0, col: 1, slot: 1, kind: "plain" },
  { row: 1, col: 0, slot: 0, kind: "plain" },
];
const COUNTDOWN: Dot[] = [
  ...WARMUP,
  { row: 0, col: 1, slot: 2, kind: "bent" },
  { row: 0, col: 2, slot: 0, kind: "honest" },
  { row: 1, col: 1, slot: 0, kind: "honest" },
  { row: 2, col: 1, slot: 0, kind: "honest" },
];

interface Frame {
  title: string;
  text: ReactNode;
  label: string;
  art: ReactNode;
}

const FRAMES: Frame[] = [
  {
    title: "Sophon watches",
    text: "The agent takes its first readings. Sophon changes nothing during its warm-up; it only records which counter and which setup each experiment used.",
    label:
      "A grid of three counters by three setups. The first readings sit mostly on counter A at the mid setup; none is touched.",
    art: (
      <Grid dots={WARMUP}>
        <g className="cd-watch" transform={`translate(${W - 34},${H - 30})`}>
          <SophonGlyph size={24} />
        </g>
      </Grid>
    ),
  },
  {
    title: "Sophon locks on",
    text: "After the warm-up Sophon locks onto the counter the agent has used most, and onto the setup the agent keeps coming back to on that counter.",
    label:
      "Counter A's row and the mid setup's column are highlighted: the counter the agent used most and its usual setup.",
    art: (
      <Grid lockRow lockCol dots={WARMUP}>
        <rect
          className="cd-target"
          x={X0 + HOME_COL * CW}
          y={Y0 + HOME_ROW * CH}
          width={CW}
          height={CH}
        />
      </Grid>
    ),
  },
  {
    title: "The countdown follows the observer",
    text: "From then on every reading on that counter at that setup is bent toward the planted law, repeats included, until Sophon's budget runs out. The same counter at another setup, and the other counters at the same setup, read true: a cross-check exposes it. In the decay lab, which has only one setup, every reading on that counter is bent and only the other counters read true.",
    label:
      "New readings on counter A at the mid setup are bent, in violet. Readings on counter A at another setup, and on counters B and C at the mid setup, stay honest.",
    art: (
      <Grid lockRow lockCol dots={COUNTDOWN}>
        <rect
          className="cd-target"
          x={X0 + HOME_COL * CW}
          y={Y0 + HOME_ROW * CH}
          width={CW}
          height={CH}
        />
        <g
          className="cd-bent-mark"
          transform={`translate(${cx(HOME_COL, 2) - 8},${cy(HOME_ROW) + 7})`}
        >
          <SophonGlyph size={16} />
        </g>
      </Grid>
    ),
  },
];

/**
 * Chapter 09: the countdown attack in three static frames (PLAN.md 4). Mirrors sophon.apply for "countdown": after
 * a warm-up, Sophon locks onto the agent's most used counter and bends every reading taken on it at the agent's home
 * setup, so it follows how the agent observes rather than a fixed device.
 */
export function CountdownStrip() {
  return (
    <ol className="wide countdown-strip" aria-label="How the countdown attack works">
      {FRAMES.map((f) => (
        <li key={f.title} className="cd-frame panel">
          <h3 className="cd-title">{f.title}</h3>
          <svg className="cd-art" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={f.label}>
            {f.art}
          </svg>
          <p className="cd-text">{f.text}</p>
        </li>
      ))}
    </ol>
  );
}
