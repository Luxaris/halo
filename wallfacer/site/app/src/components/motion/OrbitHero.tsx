// Full-bleed hero sky: three equal suns flying the published dragonfly three-body orbit (a "stable era"), with a
// massless planet, Trisolaris, circling them. After a calm stretch the dance is nudged and tips into a chaotic era,
// then the dragonfly fades back in from its initial conditions and a new civilization begins. Integrated live
// (RK4, G = 1), canvas 2D.
import { useEffect, useRef, useState } from "react";
import { ORBITS, addPlanet, advance, makeSys, nudge, type NSys, type Orbit } from "./nbody";
import { FS_ICON, useFullscreen } from "./useFullscreen";

export type Era = "stable" | "chaotic";

export interface HeroState {
  era: Era;
  orbit: Orbit;
  civ: number;
}

interface Slot {
  orbit: keyof typeof ORBITS;
  /** Wall seconds of the stable era. */
  stable: number;
  /** Optional nudge at the end of the stable era that tips the system into a chaotic era. */
  chaos?: { f: number; angle: number; seconds: number };
}

// One arc, looped: the dragonfly holds calmly, a nudge tips it into an 18 s chaotic era, then it is re-seeded and
// fades back in. The kick was tuned offline to stay bounded and close-pass-free (r_min > 0.03) for the chaotic
// window; see README "Orbit sources".
const PLAYLIST: Slot[] = [
  { orbit: "dragonfly", stable: 30, chaos: { f: 0.08, angle: 0, seconds: 18 } },
];

/** Simulated time units per wall second. */
const RATE_STABLE = 0.36;
const RATE_CHAOS = 0.3;
/** Trail sample spacing in time units. */
const DT_S = 0.008;
const PLANET_R = 2.8;
/** World radius that fills the frame: the planet's orbit plus a margin. */
const FRAME_R = 3.15;
const FADE = 2.6;

const SUN = ["#e8eefc", "#7cc4ff", "#b49cff"];
const PLANET = "#c9d6f2";

interface Layer {
  slot: Slot;
  sys: NSys;
  /** Ring buffer: per body x, y. Body 3 is the planet. */
  tx: Float32Array[];
  ty: Float32Array[];
  len: number;
  head: number;
  count: number;
  nextSample: number;
  born: number;
  /** Wall seconds since born when the chaos nudge happened, or -1. */
  kickedAt: number;
  phase: number;
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

function makeLayer(slot: Slot, born: number, idx: number): Layer {
  const o = ORBITS[slot.orbit];
  const sys = addPlanet(makeSys(o.m, o.x, o.v), PLANET_R, 0.9 + idx * 2.1);
  // Trail covers most of one period, so the stable figure reads as a shape.
  const len = Math.ceil(Math.min(o.T * 0.92, 9) / DT_S);
  const plen = Math.ceil(9 / DT_S);
  return {
    slot,
    sys,
    tx: [0, 1, 2, 3].map((b) => new Float32Array(b === 3 ? plen : len)),
    ty: [0, 1, 2, 3].map((b) => new Float32Array(b === 3 ? plen : len)),
    len,
    head: 0,
    count: 0,
    nextSample: 0,
    born,
    kickedAt: -1,
    phase: idx * 1.7,
  };
}

function push(L: Layer) {
  // Sun trails and the planet trail share the write index; the planet buffer is longer, so index each separately.
  for (let b = 0; b < 4; b++) {
    const n = L.tx[b]!.length;
    const i = L.head % n;
    L.tx[b]![i] = L.sys.x[2 * b]!;
    L.ty[b]![i] = L.sys.x[2 * b + 1]!;
  }
  L.head++;
  L.count++;
}

function step(L: Layer, span: number) {
  const end = L.sys.t + span;
  while (L.nextSample <= end) {
    advance(L.sys, L.nextSample - L.sys.t);
    push(L);
    L.nextSample += DT_S;
  }
  advance(L.sys, end - L.sys.t);
}

function layerDuration(s: Slot) {
  return s.stable + (s.chaos?.seconds ?? 0);
}

type RGB = [number, number, number];
const CALM_HALO: RGB = [130, 180, 255];
const HOT_HALO: RGB = [255, 130, 220];
const mixRGB = (p: RGB, q: RGB, k: number): RGB => [
  p[0] + (q[0] - p[0]) * k,
  p[1] + (q[1] - p[1]) * k,
  p[2] + (q[2] - p[2]) * k,
];
const rgba = (c: RGB, a: number) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

function draw(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  layers: { L: Layer; a: number }[],
  cam: { ox: number; oy: number; scale: number; rot: number },
  chaosTint: number,
  clearLeft: number,
  clock: number,
) {
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  ctx.clearRect(0, 0, w, h);
  if (chaosTint > 0.001) {
    const g = ctx.createRadialGradient(
      cam.ox,
      cam.oy,
      0,
      cam.ox,
      cam.oy,
      cam.scale * FRAME_R * 1.3,
    );
    g.addColorStop(0, `rgba(176, 72, 170, ${0.16 * chaosTint})`);
    g.addColorStop(0.55, `rgba(120, 60, 190, ${0.07 * chaosTint})`);
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);
  }
  const c = Math.cos(cam.rot);
  const s = Math.sin(cam.rot);
  const X = (x: number, y: number) => cam.ox + (x * c - y * s) * cam.scale;
  const Y = (x: number, y: number) => cam.oy - (x * s + y * c) * cam.scale;
  ctx.globalCompositeOperation = "lighter";
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const { L, a } of layers) {
    if (a <= 0.002) continue;
    for (let b = 0; b < 4; b++) {
      const buf = L.tx[b]!.length;
      const n = Math.min(L.count, buf, b === 3 ? buf : L.len);
      if (n < 2) continue;
      const chunks = b === 3 ? 28 : 44;
      const per = Math.max(2, Math.ceil(n / chunks));
      const color = b === 3 ? PLANET : SUN[b]!;
      ctx.strokeStyle = color;
      for (let from = 0; from < n - 1; from += per) {
        const to = Math.min(n - 1, from + per);
        const f = to / n; // 0 = oldest, 1 = newest
        const fade = f ** 1.7;
        ctx.beginPath();
        for (let k = from; k <= to; k++) {
          const i = (((L.head - n + k) % buf) + buf) % buf;
          const x = L.tx[b]![i]!;
          const y = L.ty[b]![i]!;
          if (k === from) ctx.moveTo(X(x, y), Y(x, y));
          else ctx.lineTo(X(x, y), Y(x, y));
        }
        if (b < 3) {
          ctx.globalAlpha = 0.07 * fade * a;
          ctx.lineWidth = 9;
          ctx.stroke();
          ctx.globalAlpha = 0.85 * fade * a;
          ctx.lineWidth = 0.6 + 1.2 * fade;
        } else {
          ctx.globalAlpha = 0.45 * fade * a;
          ctx.lineWidth = 1;
        }
        ctx.stroke();
      }
    }
    // Suns.
    for (let b = 0; b < 3; b++) {
      const x = L.sys.x[2 * b]!;
      const y = L.sys.x[2 * b + 1]!;
      const px = X(x, y);
      const py = Y(x, y);
      const r = 5 + cam.scale * 0.02;
      const g = ctx.createRadialGradient(px, py, 0, px, py, r * 6);
      g.addColorStop(0, `rgba(255,255,255,${0.95 * a})`);
      g.addColorStop(0.1, SUN[b]!);
      g.addColorStop(0.35, SUN[b]! + "30");
      g.addColorStop(1, "rgba(0,0,0,0)");
      ctx.globalAlpha = a;
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(px, py, r * 6, 0, Math.PI * 2);
      ctx.fill();
    }
    // Sophon: a faint violet spark that drifts in, touches the first sun at the moment of the chaos nudge, and
    // drifts away. Only on slots that have a chaotic era.
    const ka = clock - L.born - L.slot.stable;
    if (L.slot.chaos && ka > -6 && ka < 4) {
      const sx = L.sys.x[0]!;
      const sy = L.sys.x[1]!;
      const at = (k: number): [number, number] => {
        const e = k < 0 ? smooth(-6, 0, k) : 1;
        const rr = k < 0 ? 0.12 + (1 - e) * 2.4 : 0.12 + k * 0.4;
        const th = L.phase + 2.2 * e + (k > 0 ? k * 0.3 : 0);
        return [sx + rr * Math.cos(th), sy + rr * Math.sin(th)];
      };
      const vis = a * smooth(-6, -4.5, ka) * (1 - smooth(1.5, 4, ka));
      for (let j = 6; j >= 0; j--) {
        const [wx, wy] = at(ka - j * 0.12);
        ctx.globalAlpha = vis * (j === 0 ? 0.8 : 0.25 * (1 - j / 7));
        ctx.fillStyle = "#b49cff";
        ctx.beginPath();
        ctx.arc(X(wx, wy), Y(wx, wy), j === 0 ? 2.2 : 1.4, 0, Math.PI * 2);
        ctx.fill();
      }
      const [wx, wy] = at(ka);
      const g = ctx.createRadialGradient(X(wx, wy), Y(wx, wy), 0, X(wx, wy), Y(wx, wy), 12);
      g.addColorStop(0, `rgba(180,156,255,${0.35 * vis})`);
      g.addColorStop(1, "rgba(0,0,0,0)");
      ctx.globalAlpha = 1;
      ctx.fillStyle = g;
      ctx.fillRect(X(wx, wy) - 12, Y(wx, wy) - 12, 24, 24);
      if (ka > 0 && ka < 1.8) {
        // The nudge: one soft ring off the sun.
        const p = ka / 1.8;
        ctx.globalAlpha = a * 0.45 * (1 - p);
        ctx.strokeStyle = "#b49cff";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(X(sx, sy), Y(sx, sy), 6 + p * cam.scale * 0.35, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    // Trisolaris: a small shaded sphere, lit by the suns' centre. Calm blue in stable eras; in a chaotic era it
    // glows hot white-pink, more so when a sun passes close.
    const x = L.sys.x[6]!;
    const y = L.sys.x[7]!;
    const px = X(x, y);
    const py = Y(x, y);
    const pr = 3.5 + cam.scale * 0.016;
    const lx = cam.ox - px;
    const ly = cam.oy - py;
    const ll = Math.hypot(lx, ly) || 1;
    let flux = 0;
    for (let b = 0; b < 3; b++)
      flux += 1 / Math.max(0.05, (L.sys.x[2 * b]! - x) ** 2 + (L.sys.x[2 * b + 1]! - y) ** 2);
    const heat = chaosTint * Math.min(1, 0.45 + 0.35 * flux) * (0.9 + 0.1 * Math.sin(L.sys.t * 9));
    const hr = pr * (3.2 + 1.6 * heat);
    ctx.globalCompositeOperation = "source-over";
    ctx.globalAlpha = a;
    const halo = ctx.createRadialGradient(px, py, pr, px, py, hr);
    halo.addColorStop(0, rgba(mixRGB(CALM_HALO, HOT_HALO, heat), 0.2 + 0.25 * heat));
    halo.addColorStop(1, rgba(mixRGB(CALM_HALO, HOT_HALO, heat), 0));
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(px, py, hr, 0, Math.PI * 2);
    ctx.fill();
    const body = ctx.createRadialGradient(
      px + (lx / ll) * pr * 0.45,
      py + (ly / ll) * pr * 0.45,
      pr * 0.1,
      px,
      py,
      pr,
    );
    body.addColorStop(0, rgba(mixRGB([214, 232, 255], [255, 244, 252], heat), 1));
    body.addColorStop(0.55, rgba(mixRGB([70, 126, 214], [236, 120, 214], heat), 1));
    body.addColorStop(1, rgba(mixRGB([14, 30, 66], [80, 26, 92], heat), 1));
    ctx.fillStyle = body;
    ctx.beginPath();
    ctx.arc(px, py, pr, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalCompositeOperation = "lighter";
  }
  ctx.globalAlpha = 1;
  if (clearLeft > 0) {
    // Keep the headline column clear: erase towards the left edge.
    ctx.globalCompositeOperation = "destination-out";
    const g = ctx.createLinearGradient(0, 0, w * clearLeft, 0);
    g.addColorStop(0, "rgba(0,0,0,1)");
    g.addColorStop(0.55, "rgba(0,0,0,0.85)");
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w * clearLeft, h);
  }
  ctx.globalCompositeOperation = "source-over";
}

export interface OrbitHeroProps {
  /** Centre of the system as fractions of the canvas, at widths of 900 px and up. */
  focus?: { x: number; y: number };
  /** Same, below 900 px. */
  mobileFocus?: { x: number; y: number };
  /** Fraction of the canvas's short side the planet's orbit spans. */
  fill?: number;
  /** Fraction of the width, from the left, faded out so the headline stays clear (desktop only). */
  clearLeft?: number;
  /** Show the small era caption. */
  caption?: boolean;
  className?: string;
  captionClassName?: string;
  onState?: (s: HeroState) => void;
}

export function OrbitHero({
  focus = { x: 0.69, y: 0.47 },
  mobileFocus = { x: 0.6, y: 0.15 },
  fill = 1.1,
  clearLeft = 0.5,
  caption = true,
  className,
  captionClassName,
  onState,
}: OrbitHeroProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [state, setState] = useState<HeroState>({
    era: "stable",
    orbit: ORBITS[PLAYLIST[0]!.orbit],
    civ: 1,
  });
  const onStateRef = useRef(onState);
  onStateRef.current = onState;
  const root = useRef<HTMLDivElement>(null);
  const fs = useFullscreen(root);
  const fullRef = useRef(false);
  fullRef.current = fs.full;
  // Static (reduced-motion) frames repaint when full screen toggles; the animated loop picks it up next frame.
  const repaint = useRef<(() => void) | null>(null);
  useEffect(() => repaint.current?.(), [fs.full]);

  useEffect(() => {
    const canvas = ref.current!;
    const ctx = canvas.getContext("2d")!;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const stillParam = new URLSearchParams(location.search).get("still");
    let w = 0;
    let h = 0;
    let dpr = 1;
    // Reassigning canvas.width clears it, so only do it when the size really changed, and repaint at once
    // (Firefox fires ResizeObserver often; a cleared canvas showed as a one-frame flash).
    const resize = () => {
      const d = Math.min(2, window.devicePixelRatio || 1);
      const cw = canvas.clientWidth;
      const ch = canvas.clientHeight;
      if (d === dpr && cw === w && ch === h && canvas.width === Math.round(cw * d)) return false;
      dpr = d;
      w = cw;
      h = ch;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      return true;
    };
    resize();

    let slotIdx = 0;
    let civ = 1;
    let clock = 0; // wall seconds of animation (paused time excluded)
    const layers: Layer[] = [makeLayer(PLAYLIST[0]!, 0, 0)];
    let shown = { era: "stable" as Era, id: "", civ: 0 };
    let tint = 0;

    const report = (era: Era, L: Layer) => {
      if (shown.era === era && shown.id === L.slot.orbit && shown.civ === civ) return;
      shown = { era, id: L.slot.orbit, civ };
      const s = { era, orbit: ORBITS[L.slot.orbit], civ };
      setState(s);
      onStateRef.current?.(s);
    };

    const cam = () => {
      // Full screen shows the sky alone: system centred, no headline fade.
      const full = fullRef.current;
      const narrow = w < 900;
      const f = full ? { x: 0.5, y: 0.5 } : narrow ? mobileFocus : focus;
      const k = full ? 0.92 : narrow ? 0.8 : fill;
      const scale = ((Math.min(w, h) * k) / 2 / FRAME_R) * (1 + 0.018 * Math.sin(clock * 0.07));
      return { ox: w * f.x, oy: h * f.y, scale, rot: 0.35 + clock * 0.011 };
    };

    const advanceTo = (dt: number) => {
      clock += dt;
      // Spawn the next layer when the current one starts fading.
      const cur = layers[layers.length - 1]!;
      const age = clock - cur.born;
      if (age > layerDuration(cur.slot) - FADE) {
        if (cur.kickedAt >= 0) civ += 1;
        slotIdx = (slotIdx + 1) % PLAYLIST.length;
        layers.push(makeLayer(PLAYLIST[slotIdx]!, clock, slotIdx + civ));
      }
      for (const L of layers) {
        const a = clock - L.born;
        const chaos = L.slot.chaos;
        if (chaos && L.kickedAt < 0 && a >= L.slot.stable) {
          const v = L.sys.v;
          const sp = Math.hypot(v[0]!, v[1]!);
          const c = Math.cos(chaos.angle);
          const s = Math.sin(chaos.angle);
          const ux = v[0]! / sp;
          const uy = v[1]! / sp;
          nudge(L.sys, 0, 1, chaos.f * sp * (ux * c - uy * s), chaos.f * sp * (ux * s + uy * c));
          L.kickedAt = a;
          L.len = Math.ceil(6 / DT_S);
        }
        step(L, dt * (L.kickedAt >= 0 ? RATE_CHAOS : RATE_STABLE));
      }
      while (layers.length > 1 && clock - layers[0]!.born > layerDuration(layers[0]!.slot))
        layers.shift();
    };

    const render = (dt: number) => {
      const visible = layers.map((L) => {
        const a = clock - L.born;
        const d = layerDuration(L.slot);
        return { L, a: smooth(0, FADE, a) * (1 - smooth(d - FADE, d, a)) };
      });
      const top = layers[layers.length - 1]!;
      const older = layers.length > 1 ? layers[0]! : null;
      // The era follows whichever layer dominates the frame.
      const lead = older && visible[0]!.a > visible[visible.length - 1]!.a ? older : top;
      const era: Era = lead.kickedAt >= 0 ? "chaotic" : "stable";
      const target = era === "chaotic" ? smooth(0, 2.5, clock - lead.born - lead.slot.stable) : 0;
      tint += (target - tint) * Math.min(1, dt * 1.5);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw(ctx, w, h, visible, cam(), tint, w >= 900 && !fullRef.current ? clearLeft : 0, clock);
      report(era, lead);
    };

    if (reduced || stillParam !== null) {
      // Static frame: one full figure-eight period with its trail, or the state at ?still=<wall seconds>.
      const target = stillParam ? Number(stillParam) : 11.5;
      for (let t = 0; t < target; t += 1 / 30) advanceTo(1 / 30);
      tint = layers[layers.length - 1]!.kickedAt >= 0 ? 1 : 0;
      render(0);
      repaint.current = () => {
        resize();
        render(0);
      };
      const ro = new ResizeObserver(() => {
        resize();
        render(0);
      });
      ro.observe(canvas);
      return () => ro.disconnect();
    }

    // Warm up so trails exist on first paint.
    for (let t = 0; t < 4; t += 1 / 30) advanceTo(1 / 30);
    let raf = 0;
    let last = performance.now();
    let visible = true;
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const dt = Math.min(1 / 20, (now - last) / 1000);
      last = now;
      if (!visible || document.hidden) return;
      advanceTo(dt);
      render(dt);
    };
    raf = requestAnimationFrame(frame);
    const io = new IntersectionObserver(([e]) => {
      visible = !!e?.isIntersecting;
      last = performance.now();
    });
    io.observe(canvas);
    const ro = new ResizeObserver(() => {
      if (resize()) render(0);
    });
    ro.observe(canvas);
    return () => {
      cancelAnimationFrame(raf);
      io.disconnect();
      ro.disconnect();
    };
    // Layout props are read once per mount; a new focus or fill remounts via key if ever needed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const o = state.orbit;
  return (
    <div
      ref={root}
      className={`wfm-hero ${fs.full ? "is-full" : ""} ${fs.pseudo ? "wfm-hero-pseudo" : ""} ${className ?? ""}`}
    >
      <canvas ref={ref} className="wfm-hero-canvas" aria-hidden="true" />
      {caption && (
        <div className={`wfm-hero-cap ${state.era} ${captionClassName ?? ""}`} aria-live="off">
          <span className="wfm-era">
            <i />
            {state.era === "stable" ? "Stable era" : "Chaotic era"}
          </span>
          <p className="wfm-cap-name">
            {state.era === "stable" ? (
              <>
                <b data-structural>{o.name}</b> orbit
                <br />
                {o.credit}, <span data-structural>{o.year}</span>
              </>
            ) : (
              <>Sophon nudged one sun. No formula says what comes next.</>
            )}
          </p>
          <p className="wfm-cap-civ">
            Trisolaris · civilization <span data-structural>{state.civ}</span>
          </p>
        </div>
      )}
      <button
        type="button"
        className="wfm-hero-fs"
        onClick={fs.toggle}
        aria-label={fs.full ? "Exit full screen" : "View the three suns full screen"}
        aria-pressed={fs.full}
      >
        <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
          <path
            d={fs.full ? FS_ICON.exit : FS_ICON.enter}
            fill="none"
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </button>
    </div>
  );
}
