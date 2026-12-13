// Silent animated explainer: the three-body problem, the book and show, then Wallfacer. Plays once when it scrolls
// into view; play/pause, a seek bar (click or drag, keyboard, a tick per stop), replay, skip and fullscreen; a static
// storyboard under prefers-reduced-motion.
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { drawFrame, precompute, type Pre } from "./explainer/draw";
import { globeReady } from "./explainer/globe";
import { CAPTIONS, CHAPTERS, DURATION, STORYBOARD, type Part } from "./explainer/script";
import { FS_ICON, useFullscreen } from "./useFullscreen";

let PRE: Pre | null = null;
const getPre = () => (PRE ??= precompute());

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

function PartSpan({ p }: { p: Part }) {
  if (typeof p === "string") return <>{p}</>;
  const attr =
    p.src === "k"
      ? { "data-k": "" }
      : p.src === "json"
        ? { "data-json": "" }
        : p.src === "model"
          ? { "data-model": "" }
          : { "data-structural": "" };
  return <span {...attr}>{p.v}</span>;
}

/** m:ss */
const clock = (s: number) => {
  const v = Math.floor(s);
  return `${Math.floor(v / 60)}:${String(v % 60).padStart(2, "0")}`;
};

const chapterAt = (t: number) => CHAPTERS.reduce((k, c, i) => (t >= c.start ? i : k), 0);
/** The labelled sections (chapters with a `section`), in order. */
const SECTIONS = CHAPTERS.filter((c) => c.section);
const sectionAt = (t: number) => SECTIONS.reduce((k, c, i) => (t >= c.start ? i : k), 0);

export interface ExplainerStageProps {
  /** Seconds into the explainer. */
  time: number;
  className?: string;
  /** Called after each paint; the video export waits on it. */
  onPaint?: () => void;
  /** Storyboard card: caption sits below the picture instead of over it. */
  card?: boolean;
}

/** One frame of the explainer: canvas scene, act label and caption. Fully controlled by `time`. */
export function ExplainerStage({ time, className, onPaint, card = false }: ExplainerStageProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState<[number, number]>([0, 0]);
  // The planet textures load once, when the stage first scrolls into view (they are
  // large and their maps take a while to build); repaint when they arrive (until then a plain disc shows).
  const [texReady, setTexReady] = useState(false);
  useEffect(() => {
    let live = true;
    const io = new IntersectionObserver(
      ([e]) => {
        if (!e?.isIntersecting) return;
        io.disconnect();
        globeReady().then(
          () => live && setTexReady(true),
          () => {},
        );
      },
      { threshold: 0.01 },
    );
    io.observe(ref.current!);
    return () => {
      live = false;
      io.disconnect();
    };
  }, []);

  useEffect(() => {
    const c = ref.current!;
    const ro = new ResizeObserver(() =>
      setSize((s) =>
        s[0] === c.clientWidth && s[1] === c.clientHeight ? s : [c.clientWidth, c.clientHeight],
      ),
    );
    ro.observe(c);
    return () => ro.disconnect();
  }, []);

  // Layout effect: a resize clears the canvas, so the repaint must land before the browser paints (else Firefox
  // shows a blank frame).
  useLayoutEffect(() => {
    const c = ref.current!;
    const [w, h] = size;
    if (!w || !h) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
    }
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawFrame(ctx, w, h, time, getPre(), !card);
    onPaint?.();
  }, [time, size, onPaint, card, texReady]);

  const cap =
    CAPTIONS.find((c) => time >= c.start && time < c.end) ??
    (time >= DURATION ? CAPTIONS[CAPTIONS.length - 1] : undefined);
  const capOpacity = cap
    ? smooth(cap.start, cap.start + 0.45, time) *
      (cap.end >= DURATION ? 1 : 1 - smooth(cap.end - 0.35, cap.end, time))
    : 0;
  const sec = sectionAt(time);
  return (
    <div className={`wfm-x-stage ${card ? "wfm-x-card" : ""} ${className ?? ""}`}>
      <div className="wfm-x-pic">
        <canvas ref={ref} className="wfm-x-canvas" aria-hidden="true" />
      </div>
      <p className="wfm-x-act">
        <span data-structural>{String(sec + 1).padStart(2, "0")}</span> · {SECTIONS[sec]!.section}
      </p>
      <p className="wfm-x-cap" style={{ opacity: capOpacity }}>
        {cap?.parts.map((p, i) => (
          <PartSpan key={i} p={p} />
        ))}
      </p>
    </div>
  );
}

export interface ExplainerProps {
  className?: string;
  /** Heading above the player; pass null for none. */
  heading?: ReactNode;
  /** Called when the reader presses Skip (e.g. scroll to the leaderboard). */
  onSkip?: () => void;
}

const Icon = {
  play: (
    <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
      <path d="M4 2.5v11l9.5-5.5z" fill="currentColor" />
    </svg>
  ),
  pause: (
    <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
      <path d="M4 2.5h3v11H4zM9 2.5h3v11H9z" fill="currentColor" />
    </svg>
  ),
  replay: (
    <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
      <path
        d="M8 3a5 5 0 1 1-4.6 3"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      <path
        d="M2.6 2.4 3.4 6l3.5-1"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  ),
  full: (on: boolean) => (
    <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
      <path
        d={on ? FS_ICON.exit : FS_ICON.enter}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  ),
};

export function Explainer({
  className,
  heading = (
    <>
      <p className="wfm-x-kicker">Explainer · silent</p>
      <h2 className="wfm-x-title">The idea, from three suns to a benchmark</h2>
    </>
  ),
  onSkip,
}: ExplainerProps) {
  const root = useRef<HTMLElement>(null);
  const player = useRef<HTMLDivElement>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [reduced, setReduced] = useState(false);
  const [hover, setHover] = useState<number | null>(null);
  const started = useRef(false);
  const autoPaused = useRef(false);
  const playingRef = useRef(false);
  playingRef.current = playing;
  const tRef = useRef(0);
  tRef.current = t;
  const fs = useFullscreen(player);
  const fullRef = useRef(false);
  fullRef.current = fs.full;

  useEffect(() => {
    setReduced(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }, []);

  // Clock.
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let last = performance.now();
    const frame = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const next = Math.min(DURATION, tRef.current + dt);
      setT(next);
      if (next >= DURATION) setPlaying(false);
      else raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [playing]);

  // Autoplay once in view; pause offscreen and resume on return (never while fullscreen).
  useEffect(() => {
    if (reduced) return;
    const el = root.current!;
    const io = new IntersectionObserver(
      ([e]) => {
        if (!e || fullRef.current) return;
        if (e.isIntersecting) {
          if (!started.current || autoPaused.current) {
            started.current = true;
            autoPaused.current = false;
            if (tRef.current < DURATION) setPlaying(true);
          }
        } else if (playingRef.current) {
          autoPaused.current = true;
          setPlaying(false);
        }
      },
      { threshold: 0.55 },
    );
    io.observe(el.querySelector(".wfm-x-stage")!);
    return () => io.disconnect();
  }, [reduced]);

  const toggle = useCallback(() => {
    started.current = true;
    autoPaused.current = false;
    if (tRef.current >= DURATION) setT(0);
    setPlaying((p) => !p);
  }, []);
  const seek = (s: number) => {
    started.current = true;
    autoPaused.current = false;
    setT(s);
    setPlaying(true);
  };
  const skip = () => {
    started.current = true;
    setPlaying(false);
    setT(DURATION);
    fs.exit();
    onSkip?.();
  };

  // Scrubber: jump or drag anywhere; the frame renders live at the dragged time. Playback pauses while dragging and
  // resumes on release if it was playing. A press within a few pixels of a tick snaps to that stop.
  const rail = useRef<HTMLDivElement>(null);
  const drag = useRef<{ id: number; resume: boolean } | null>(null);
  const jump = useCallback((s: number) => {
    started.current = true;
    autoPaused.current = false;
    setT(Math.min(DURATION, Math.max(0, s)));
  }, []);
  const timeAtX = (clientX: number, snapPx = 0) => {
    const r = rail.current!.getBoundingClientRect();
    const s = Math.min(1, Math.max(0, (clientX - r.left) / r.width)) * DURATION;
    if (snapPx) {
      const tol = (snapPx / r.width) * DURATION;
      const near = CHAPTERS.find((c) => Math.abs(c.start - s) <= tol);
      if (near) return near.start;
    }
    return s;
  };
  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.focus();
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { id: e.pointerId, resume: playingRef.current };
    setPlaying(false);
    jump(timeAtX(e.clientX, e.pointerType === "touch" ? 10 : 6));
  };
  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (drag.current?.id === e.pointerId) {
      const s = timeAtX(e.clientX);
      jump(s);
      setHover(s);
    } else if (e.pointerType === "mouse") setHover(timeAtX(e.clientX, 6));
  };
  const onPointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (drag.current?.id !== e.pointerId) return;
    const resume = drag.current.resume;
    drag.current = null;
    if (e.pointerType !== "mouse") setHover(null);
    if (resume && tRef.current < DURATION) setPlaying(true);
  };
  /** Player keys; returns false when the key is not ours. */
  const handleKey = useCallback(
    (k: string) => {
      const cur = tRef.current;
      if (k === "ArrowLeft" || k === "ArrowDown") jump(cur - 5);
      else if (k === "ArrowRight" || k === "ArrowUp") jump(cur + 5);
      else if (k === "Home") jump(0);
      else if (k === "End") jump(DURATION);
      else if (k === "PageUp")
        jump(CHAPTERS[Math.min(CHAPTERS.length - 1, chapterAt(cur) + 1)]!.start);
      else if (k === "PageDown") {
        const i = chapterAt(cur);
        jump(
          cur - CHAPTERS[i]!.start > 1.5 || i === 0 ? CHAPTERS[i]!.start : CHAPTERS[i - 1]!.start,
        );
      } else if (k === " " || k === "Spacebar" || k === "k") toggle();
      else return false;
      return true;
    },
    [jump, toggle],
  );
  const onKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (handleKey(e.key)) {
      e.preventDefault();
      e.stopPropagation();
    }
  };

  // F toggles fullscreen while the player has focus, is hovered, or is fullscreen; in fullscreen the playback keys
  // work without focusing the seek bar first.
  const hovered = useRef(false);
  useEffect(() => {
    if (reduced) return;
    const key = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented) return;
      const tgt = e.target as HTMLElement | null;
      if (tgt?.closest("input, textarea, select, [contenteditable=true]")) return;
      const el = player.current;
      if (!el) return;
      const ours = fullRef.current || hovered.current || el.contains(document.activeElement);
      if (!ours) return;
      if (e.key === "f" || e.key === "F") {
        e.preventDefault();
        fs.toggle();
      } else if (fullRef.current && !tgt?.closest("button") && handleKey(e.key)) e.preventDefault();
    };
    document.addEventListener("keydown", key);
    return () => document.removeEventListener("keydown", key);
  }, [reduced, fs, handleKey]);

  const ended = t >= DURATION;
  const ch = chapterAt(t);
  const sec = sectionAt(t);

  if (reduced) {
    return (
      <section ref={root} className={`wfm-x ${className ?? ""}`} aria-label="Explainer storyboard">
        {heading}
        <ol className="wfm-x-board">
          {STORYBOARD.map((s, i) => (
            <li key={i}>
              <ExplainerStage time={s} card />
            </li>
          ))}
        </ol>
      </section>
    );
  }

  const pct = (s: number) => `${(s / DURATION) * 100}%`;
  return (
    <section ref={root} className={`wfm-x ${className ?? ""}`} aria-label="Explainer animation">
      {heading}
      <div
        ref={player}
        className={`wfm-x-player ${fs.full ? "is-full" : ""} ${fs.pseudo ? "wfm-x-full" : ""}`}
        onPointerEnter={() => (hovered.current = true)}
        onPointerLeave={() => (hovered.current = false)}
        onDoubleClick={(e) => {
          if (!(e.target as HTMLElement).closest(".wfm-x-bar")) fs.toggle();
        }}
      >
        <ExplainerStage time={t} />
        {fs.pseudo && (
          <p className="wfm-x-rotate">Turn your phone sideways for a bigger picture.</p>
        )}
        <div className="wfm-x-bar">
          <button
            type="button"
            className="wfm-x-btn"
            onClick={ended ? () => seek(0) : toggle}
            aria-label={ended ? "Replay" : playing ? "Pause" : "Play"}
          >
            {ended ? Icon.replay : playing ? Icon.pause : Icon.play}
          </button>
          <div className="wfm-x-seekwrap">
            <div
              className="wfm-x-seek"
              role="slider"
              tabIndex={0}
              aria-label="Seek"
              aria-valuemin={0}
              aria-valuemax={DURATION}
              aria-valuenow={Math.round(t)}
              aria-valuetext={`${clock(t)} of ${clock(DURATION)}, ${CHAPTERS[ch]!.title}`}
              onPointerDown={onPointerDown}
              onPointerMove={onPointerMove}
              onPointerUp={onPointerUp}
              onPointerCancel={onPointerUp}
              onPointerLeave={() => !drag.current && setHover(null)}
              onKeyDown={onKeyDown}
            >
              <div className="wfm-x-rail" ref={rail}>
                <span className="wfm-x-fill" style={{ transform: `scaleX(${t / DURATION})` }} />
                {CHAPTERS.slice(1).map((c) => (
                  <span
                    key={c.title}
                    className={`wfm-x-tick ${c.section ? "major" : ""}`}
                    style={{ left: pct(c.start) }}
                  />
                ))}
                <span className="wfm-x-thumb" style={{ left: pct(t) }} />
              </div>
              {hover !== null && (
                <span
                  className="wfm-x-tip"
                  style={{ left: `clamp(60px, ${pct(hover)}, calc(100% - 60px))` }}
                  aria-hidden="true"
                >
                  <span data-structural="">{clock(hover)}</span> ·{" "}
                  {CHAPTERS[chapterAt(hover)]!.title}
                </span>
              )}
            </div>
            <ol className="wfm-x-chapters">
              {SECTIONS.map((c, i) => (
                <li
                  key={c.title}
                  style={i === SECTIONS.length - 1 ? { right: 0 } : { left: pct(c.start) }}
                >
                  <button
                    type="button"
                    className={`wfm-x-ch ${i === sec ? "on" : ""}`}
                    onClick={() => seek(c.start)}
                    aria-label={`Chapter: ${c.section}`}
                    aria-current={i === sec ? "step" : undefined}
                  >
                    {c.section}
                  </button>
                </li>
              ))}
            </ol>
          </div>
          <span className="wfm-x-time" aria-hidden="true">
            <span data-structural="">{clock(t)}</span> /{" "}
            <span data-structural="">{clock(DURATION)}</span>
          </span>
          <button
            type="button"
            className="wfm-x-btn"
            onClick={() => seek(0)}
            aria-label="Replay from the start"
          >
            {Icon.replay}
          </button>
          <button
            type="button"
            className="wfm-x-btn"
            onClick={fs.toggle}
            aria-label={fs.full ? "Exit full screen" : "Full screen"}
            aria-pressed={fs.full}
          >
            {Icon.full(fs.full)}
          </button>
          <button type="button" className="wfm-x-skip" onClick={skip}>
            Skip
          </button>
        </div>
      </div>
    </section>
  );
}
