// Pure canvas renderer for the explainer: drawFrame(ctx, w, h, t, pre) paints the frame at time t (seconds).
// Deterministic in t, so the player, the reduced-motion storyboard and the video export all share it.
import { ORBITS, advance, makeSys, nudge, sample } from "../nbody";
import { drawGlobe, type GlobeLook } from "./globe";
import {
  ATTACKS,
  SCENES,
  lab,
  models,
  panelRows,
  type Glyph,
  type SceneId,
  type Where,
} from "./script";
import { demo } from "@/lib/data";
import { num } from "@/lib/format";

const C = {
  bg: "#05060a",
  text: "#eef1f7",
  muted: "#9ba5b7",
  faint: "#7a8396",
  line: "#1c2230",
  star: "#e8eefc",
  blue: "#7cc4ff",
  violet: "#b49cff",
  rose: "#e58ad8",
  mint: "#7fe0c8",
};
const SANS = "Geist, system-ui, sans-serif";
const MONO = "'Geist Mono', ui-monospace, monospace";
const XFADE = 0.7;

export interface Pre {
  dt: number;
  fig8: Float32Array;
  fig8T: number;
  stars: { x: number; y: number; r: number; a: number }[];
  shot: ShotPre;
}

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function precompute(): Pre {
  const dt = 0.005;
  const f = ORBITS.figure8;
  const r = rng(11);
  return {
    dt,
    fig8: sample(makeSys(f.m, f.x, f.v), f.T, dt),
    fig8T: f.T,
    shot: precomputeShot(),
    stars: Array.from({ length: 170 }, () => ({
      x: r(),
      y: r(),
      r: 0.4 + r() * 0.9,
      a: 0.15 + r() * 0.45,
    })),
  };
}

// ---------- helpers ----------
const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (a: number, b: number, x: number) => {
  const t = clamp((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
const mix = (a: number, b: number, k: number) => a + (b - a) * k;

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
  /** Short side of the box. */
  u: number;
  portrait: boolean;
  /** Font scale: 1 at a 1280 px wide landscape stage. */
  fs: number;
}

function layout(w: number, h: number, band: boolean): Box {
  const portrait = h > w * 0.95;
  // Captions sit over the bottom band; scenes keep out of it. Without the band the caption lives outside the canvas.
  const top = portrait ? h * 0.07 : h * 0.08;
  const bottom = band ? (portrait ? h * 0.7 : h * 0.79) : h * 0.96;
  const bh = bottom - top;
  return {
    x: 0,
    y: top,
    w,
    h: bh,
    u: Math.min(w, bh),
    portrait,
    fs: Math.max(0.72, portrait ? w / 700 : w / 1060),
  };
}

function glow(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  r: number,
  color: string,
  a: number,
) {
  if (a <= 0) return;
  const g = ctx.createRadialGradient(x, y, 0, x, y, r * 6);
  g.addColorStop(0, `rgba(255,255,255,${0.95 * a})`);
  g.addColorStop(0.1, color);
  g.addColorStop(0.35, color + "30");
  g.addColorStop(1, "rgba(0,0,0,0)");
  ctx.globalAlpha = a;
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, r * 6, 0, Math.PI * 2);
  ctx.fill();
  ctx.globalAlpha = 1;
}

/** Fading trail of body b in a sampled track (stride 2n), samples [i0, i1]. */
function trail(
  ctx: CanvasRenderingContext2D,
  arr: Float32Array,
  stride: number,
  b: number,
  i0: number,
  i1: number,
  P: (x: number, y: number) => [number, number],
  color: string,
  a: number,
  width = 1.6,
) {
  const n = i1 - i0;
  if (n < 2 || a <= 0) return;
  const chunks = 36;
  const per = Math.max(2, Math.ceil(n / chunks));
  ctx.strokeStyle = color;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (let from = i0; from < i1; from += per) {
    const to = Math.min(i1, from + per);
    const fade = ((to - i0) / n) ** 1.6;
    ctx.beginPath();
    for (let k = from; k <= to; k++) {
      const [x, y] = P(arr[k * stride + 2 * b]!, arr[k * stride + 2 * b + 1]!);
      if (k === from) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.globalAlpha = 0.07 * fade * a;
    ctx.lineWidth = width * 5;
    ctx.stroke();
    ctx.globalAlpha = 0.9 * fade * a;
    ctx.lineWidth = width * (0.4 + 0.6 * fade);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

function text(
  ctx: CanvasRenderingContext2D,
  s: string,
  x: number,
  y: number,
  px: number,
  color: string,
  a: number,
  opts: {
    align?: CanvasTextAlign;
    mono?: boolean;
    weight?: number;
    track?: number;
    max?: number;
  } = {},
) {
  if (a <= 0) return;
  ctx.globalAlpha = a;
  ctx.fillStyle = color;
  ctx.font = `${opts.weight ?? 400} ${px}px ${opts.mono ? MONO : SANS}`;
  ctx.textAlign = opts.align ?? "left";
  ctx.textBaseline = "middle";
  if (opts.track) ctx.letterSpacing = `${opts.track}px`;
  ctx.fillText(s, x, y, opts.max);
  ctx.letterSpacing = "0px";
  ctx.globalAlpha = 1;
}

function pill(
  ctx: CanvasRenderingContext2D,
  s: string,
  x: number,
  y: number,
  px: number,
  color: string,
  a: number,
) {
  if (a <= 0) return;
  ctx.font = `500 ${px}px ${MONO}`;
  ctx.letterSpacing = `${px * 0.14}px`;
  const tw = ctx.measureText(s).width;
  ctx.letterSpacing = "0px";
  const h = px * 2.2;
  const w = tw + px * 3.2;
  ctx.globalAlpha = a;
  ctx.fillStyle = color + "14";
  ctx.strokeStyle = color + "66";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(x, y - h / 2, w, h, h / 2);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x + px * 1.1, y, px * 0.28, 0, Math.PI * 2);
  ctx.fill();
  text(ctx, s, x + px * 1.9, y + 0.5, px, color, a, { mono: true, weight: 500, track: px * 0.14 });
}

/** Earth: the Blue Marble globe, lit from the (lx, ly) direction, Africa and Europe facing us. */
function earth(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  r: number,
  a: number,
  lx = -0.6,
  ly = -0.5,
) {
  if (a <= 0) return;
  ctx.save();
  ctx.globalAlpha = a;
  const atm = ctx.createRadialGradient(x, y, r * 0.95, x, y, r * 1.35);
  atm.addColorStop(0, "rgba(110,180,255,0.45)");
  atm.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = atm;
  ctx.beginPath();
  ctx.arc(x, y, r * 1.35, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  const look: GlobeLook = {
    kind: "earth",
    spin: 3.4,
    light: { x: lx, y: ly, z: 0.55, m: 1 },
    atm: [110, 170, 255],
  };
  if (!drawGlobe(ctx, x, y, r, a, look)) plainDisc(ctx, x, y, r, a, { x: lx, y: ly });
}

function starfield(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  t: number,
  pre: Pre,
  a = 1,
) {
  ctx.fillStyle = "#ffffff";
  for (const s of pre.stars) {
    const x = (((s.x * w + t * 3 * s.r) % w) + w) % w;
    ctx.globalAlpha = s.a * a * (0.75 + 0.25 * Math.sin(t * 0.8 + s.x * 40));
    ctx.fillRect(x, s.y * h, s.r, s.r);
  }
  ctx.globalAlpha = 1;
}

/** Index into a sampled track at simulation time st. */
const at = (pre: Pre, st: number, len: number) => clamp(Math.floor(st / pre.dt), 0, len - 1);

// ---------- scenes ----------
type SceneFn = (
  ctx: CanvasRenderingContext2D,
  B: Box,
  lt: number,
  a: number,
  pre: Pre,
  t: number,
) => void;

// ---- Trisolaris close up: one continuous shot (stable era, chaotic era, recovery) ----
// The suns start in Lagrange's equilateral solution (1772), a true periodic orbit that is unstable for equal
// masses: a 0.001 nudge lets it hold for about one turn and then break into chaos on its own. When the shot
// ends the suns are eased into a new, wider triangle (the next stable era). The planet sits at the centre of
// mass as a massless observer.
// The shot opens partway through the first turn, so the stable era reads in a few seconds.
export const SHOT = {
  /** Wall seconds (scene time) of the era changes. */
  chaosAt: 4,
  settleAt: 8.8,
  settled: 11,
};
const SHOT_ST0 = 6.5; // sim time at the first frame
const SHOT_RATE_STABLE = 0.9; // sim time units per second before lt = 3
const SHOT_RATE_CHAOS = 0.8;
const shotSt = (lt: number) =>
  SHOT_ST0 + (lt < 3 ? lt * SHOT_RATE_STABLE : 3 * SHOT_RATE_STABLE + (lt - 3) * SHOT_RATE_CHAOS);

export function lagrange(R: number, phase: number) {
  const v = Math.sqrt(1 / (Math.sqrt(3) * R));
  const x: number[] = [];
  const vv: number[] = [];
  for (let k = 0; k < 3; k++) {
    const a = phase + (k * 2 * Math.PI) / 3;
    x.push(R * Math.cos(a), R * Math.sin(a));
    vv.push(-v * Math.sin(a), v * Math.cos(a));
  }
  return { x, v: vv, omega: v / R };
}

interface ShotPre {
  /** Sun positions (x, y) per sample of SHOT_DT seconds of scene time. */
  pos: Float32Array;
  heat: Float32Array;
  n: number;
}
const SHOT_DT = 1 / 60;
const SHOT_LEN = 12;

function precomputeShot(): ShotPre {
  const L0 = lagrange(1, Math.PI / 2);
  const s = makeSys([1, 1, 1], L0.x, L0.v);
  nudge(s, 0, 2, 0.001 * Math.cos(2.4), 0.001 * Math.sin(2.4));
  const n = Math.ceil(SHOT_LEN / SHOT_DT) + 1;
  const raw = new Float32Array(n * 6);
  let st = 0;
  for (let i = 0; i < n; i++) {
    const target = shotSt(i * SHOT_DT);
    advance(s, target - st);
    st = target;
    raw.set(s.x, i * 6);
  }
  // Ease into a new stable triangle: each sun keeps its angular order and glides onto a wider, slower ring.
  const i0 = Math.round(SHOT.settleAt / SHOT_DT);
  const ang = [0, 1, 2].map((b) => Math.atan2(raw[i0 * 6 + 2 * b + 1]!, raw[i0 * 6 + 2 * b]!));
  const order = [0, 1, 2].sort((p, q) => ang[p]! - ang[q]!);
  // Phase that best fits the current angles (mean of the offsets on the circle).
  let cx = 0;
  let cy = 0;
  order.forEach((b, k) => {
    const d = ang[b]! - (k * 2 * Math.PI) / 3;
    cx += Math.cos(d);
    cy += Math.sin(d);
  });
  const phase0 = Math.atan2(cy, cx);
  const R2 = 1.18;
  const L2 = lagrange(R2, phase0);
  const pos = new Float32Array(n * 6);
  const heat = new Float32Array(n);
  let scorch = 0;
  for (let i = 0; i < n; i++) {
    const lt = i * SHOT_DT;
    const e = smooth(SHOT.settleAt, SHOT.settled, lt);
    const ph = phase0 + L2.omega * SHOT_RATE_CHAOS * Math.max(0, lt - SHOT.settleAt);
    let flux = 0;
    for (const [k, b] of order.entries()) {
      const a = ph + (k * 2 * Math.PI) / 3;
      const x = mix(raw[i * 6 + 2 * b]!, R2 * Math.cos(a), e);
      const y = mix(raw[i * 6 + 2 * b + 1]!, R2 * Math.sin(a), e);
      pos[i * 6 + 2 * b] = x;
      pos[i * 6 + 2 * b + 1] = y;
      flux += 1 / (x * x + y * y);
    }
    // Heat follows the light the planet receives above the stable-era level, with thermal lag.
    const excess = Math.max(0, flux / 3 - 1.05);
    scorch += (Math.min(1.4, excess * 0.9) - scorch) * Math.min(1, SHOT_DT * 1.4);
    heat[i] = scorch;
  }
  return { pos, heat, n };
}

type C3 = [number, number, number];
const lerp3 = (p: C3, q: C3, k: number): C3 => [
  mix(p[0], q[0], k),
  mix(p[1], q[1], k),
  mix(p[2], q[2], k),
];
const css = (c: C3, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

function trisolarisCloseUp(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  r: number,
  lt: number,
  a: number,
  heat: number,
  scar: number,
  life: number,
  light: { x: number; y: number; k: number; m: number },
) {
  const hot = clamp(heat);
  // Atmosphere: soft blue, boiling pink-violet when hot.
  ctx.save();
  ctx.globalAlpha = a;
  const atmC = lerp3([110, 170, 255], [255, 120, 215], hot);
  const atm = ctx.createRadialGradient(x, y, r * 0.96, x, y, r * (1.22 + 0.12 * hot));
  atm.addColorStop(0, css(atmC, 0.5 + 0.35 * hot));
  atm.addColorStop(1, css(atmC, 0));
  ctx.fillStyle = atm;
  ctx.beginPath();
  ctx.arc(x, y, r * 1.4, 0, Math.PI * 2);
  ctx.fill();
  if (hot > 0.02) {
    ctx.globalCompositeOperation = "lighter";
    for (let k = 0; k < 30; k++) {
      const th = (k / 30) * Math.PI * 2 + lt * 0.15;
      const boil = 0.5 + 0.5 * Math.sin(lt * 2.3 + k * 1.7) * Math.sin(lt * 1.3 + k * 0.9);
      const rr = r * (1.03 + 0.14 * hot * boil);
      const bx = x + Math.cos(th) * rr;
      const by = y + Math.sin(th) * rr;
      const br = r * 0.3;
      const g = ctx.createRadialGradient(bx, by, 0, bx, by, br);
      g.addColorStop(0, `rgba(255,160,230,${0.13 * hot * (0.4 + boil)})`);
      g.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = g;
      ctx.fillRect(bx - br, by - br, 2 * br, 2 * br);
    }
    ctx.globalCompositeOperation = "source-over";
  }
  ctx.restore();
  // Surface: the textured globe (globe.ts). Until the textures arrive, a plain shaded disc stands in.
  const look: GlobeLook = {
    kind: "trisolaris",
    spin: lt * 0.06,
    light: { x: light.x, y: light.y, z: 0.9 * light.k - 0.45, m: light.m },
    atm: atmC,
    heat: hot,
    scar,
    life,
  };
  if (!drawGlobe(ctx, x, y, r, a, look)) plainDisc(ctx, x, y, r, a, light);
}

/** Stand-in sphere while the globe textures load (a frame or two on first view). */
function plainDisc(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  r: number,
  a: number,
  light: { x: number; y: number },
) {
  const g = ctx.createRadialGradient(
    x + light.x * r * 0.4,
    y + light.y * r * 0.4,
    r * 0.05,
    x,
    y,
    r,
  );
  g.addColorStop(0, "#3f8fb0");
  g.addColorStop(0.6, "#174a6a");
  g.addColorStop(1, "#061424");
  ctx.save();
  ctx.globalAlpha = a;
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}
const TILT = 0.34;
const trisolaris: SceneFn = (ctx, B, lt, a, pre) => {
  const S = pre.shot;
  const i = clamp(Math.floor(lt / SHOT_DT), 0, S.n - 1);
  const cx = B.x + B.w / 2;
  const cy = B.y + B.h * (B.portrait ? 0.46 : 0.53);
  const sc = Math.min(B.w * (B.portrait ? 0.3 : 0.29), B.h * (B.portrait ? 0.62 : 0.8));
  const pr = sc * 0.4;
  const P = (x: number, y: number): [number, number] => [cx + x * sc, cy - y * sc * TILT];
  const chaosE =
    smooth(SHOT.chaosAt - 0.6, SHOT.chaosAt + 1.2, lt) *
    (1 - smooth(SHOT.settleAt, SHOT.settled, lt));
  const heatRaw = S.heat[i]!;
  const heat = clamp(chaosE * (0.55 + 0.9 * heatRaw));
  const scar =
    smooth(SHOT.chaosAt + 0.5, SHOT.chaosAt + 3.5, lt) *
    (1 - 0.45 * smooth(SHOT.settleAt + 0.5, SHOT_LEN, lt));
  const life =
    1 -
    smooth(SHOT.chaosAt - 0.4, SHOT.chaosAt + 1.4, lt) +
    smooth(SHOT.settled - 1, SHOT_LEN, lt) * 0.35;
  // Sky: deep blue, warming to red-violet with the planet's heat.
  const sky = ctx.createRadialGradient(cx, cy, pr, cx, cy, Math.max(B.w, B.h) * 0.8);
  sky.addColorStop(
    0,
    `rgba(${mix(20, 120, heat)},${mix(40, 40, heat)},${mix(90, 120, heat)},${0.5 * a})`,
  );
  sky.addColorStop(1, "rgba(5,6,10,0)");
  ctx.fillStyle = sky;
  ctx.fillRect(0, B.y - B.h * 0.1, B.w, B.h * 1.2);
  // Light: suns weighted by inverse square distance, projected to screen, averaged over a short window of the shot.
  // The weighted direction can cancel when two suns sit on opposite sides; `m` (0..1) says how one-sided the light
  // is, and the planet's shading fades with it, so the terminator never jumps from one side to the other.
  let lx = 0;
  let ly = 0;
  let behind = 0;
  let wsum = 0;
  const win = Math.round(0.35 / SHOT_DT);
  for (let j = Math.max(0, i - win); j <= Math.min(S.n - 1, i + win); j++) {
    for (let b = 0; b < 3; b++) {
      const x = S.pos[j * 6 + 2 * b]!;
      const y = S.pos[j * 6 + 2 * b + 1]!;
      const d2 = Math.max(1e-4, x * x + y * y);
      const w = 1 / d2;
      const d = Math.sqrt(d2);
      lx += (x / d) * w;
      ly += ((-y * TILT) / d) * w;
      behind += Math.max(0, y / d) * w;
      wsum += w;
    }
  }
  const ll = Math.hypot(lx, ly) || 1;
  const m = smooth(0.08, 0.45, ll / wsum);
  const light = { x: lx / ll, y: ly / ll, k: clamp(1 - behind / wsum), m };
  const tail = Math.floor(3.2 / SHOT_DT);
  const drawSuns = (front: boolean) => {
    ctx.globalCompositeOperation = "lighter";
    for (let b = 0; b < 3; b++) {
      const col = [C.star, C.blue, C.violet][b]!;
      // Trail segments on this side of the planet.
      ctx.strokeStyle = col;
      ctx.lineCap = "round";
      const step = 3;
      for (let k = Math.max(0, i - tail); k < i; k += step) {
        const k2 = Math.min(i, k + step);
        const ya = S.pos[k * 6 + 2 * b + 1]!;
        if (ya > 0 === front) continue;
        const f = ((k - (i - tail)) / tail) ** 1.6;
        const [x0, y0] = P(S.pos[k * 6 + 2 * b]!, ya);
        const [x1, y1] = P(S.pos[k2 * 6 + 2 * b]!, S.pos[k2 * 6 + 2 * b + 1]!);
        ctx.globalAlpha = a * f * 0.8;
        ctx.lineWidth = 0.6 + 1.4 * f;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }
      const x = S.pos[i * 6 + 2 * b]!;
      const y = S.pos[i * 6 + 2 * b + 1]!;
      if (y > 0 === front) continue;
      const [sx, sy] = P(x, y);
      // Nearer suns look larger and brighter.
      const near = 1 / Math.max(0.35, Math.hypot(x, y));
      glow(ctx, sx, sy, B.u * 0.011 * (0.75 + 0.35 * near) * (1 - 0.25 * Math.max(0, y)), col, a);
    }
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "source-over";
  };
  drawSuns(false);
  trisolarisCloseUp(ctx, cx, cy, pr, lt, a, heat, scar, clamp(life), light);
  drawSuns(true);
  const px = 12 * B.fs;
  const ex = B.portrait ? B.x + B.w * 0.08 : B.x + B.w * 0.07;
  const chaotic = lt >= SHOT.chaosAt && lt < SHOT.settleAt + 1.5;
  pill(
    ctx,
    chaotic ? "CHAOTIC ERA" : "STABLE ERA",
    ex,
    B.y + B.h * 0.06,
    px,
    chaotic ? "#e59cff" : C.blue,
    a,
  );
  text(ctx, "TRISOLARIS", cx, cy + pr * 1.38, px, C.muted, a * 0.9, {
    align: "center",
    mono: true,
    track: 3,
  });
};

const voyage: SceneFn = (ctx, B, lt, a, pre) => {
  const W = B.w;
  const pr = B.u * (B.portrait ? 0.11 : 0.1);
  const tx = B.x + W * (B.portrait ? 0.24 : 0.2);
  const ty = B.y + B.h * (B.portrait ? 0.3 : 0.55);
  const ex = B.x + W * (B.portrait ? 0.74 : 0.8);
  const ey = B.y + B.h * (B.portrait ? 0.72 : 0.45);
  // Trisolaris and its suns.
  ctx.globalCompositeOperation = "lighter";
  const n = pre.fig8.length / 6;
  const i = at(pre, (lt * 1.1) % pre.fig8T, n);
  for (let b = 0; b < 3; b++) {
    const x = tx - pr * 1.9 + pre.fig8[i * 6 + 2 * b]! * pr * 0.9;
    const y = ty - pr * 1.6 - pre.fig8[i * 6 + 2 * b + 1]! * pr * 0.9;
    glow(ctx, x, y, B.u * 0.007, [C.star, C.blue, C.violet][b]!, a);
  }
  ctx.globalCompositeOperation = "source-over";
  trisolarisCloseUp(ctx, tx, ty, pr, lt, a, 0, 0.3, 1, { x: -0.76, y: -0.65, k: 1, m: 1 });
  earth(ctx, ex, ey, pr * 1.05, a, -0.8, -0.4);
  const px = 12 * B.fs;
  text(ctx, "TRISOLARIS", tx, ty + pr * 1.7, px, C.muted, a, {
    align: "center",
    mono: true,
    track: 2,
  });
  text(ctx, "EARTH", ex, ey + pr * 1.75, px, C.muted, a, { align: "center", mono: true, track: 2 });
  // The route and the sophons along it.
  const ctrlX = (tx + ex) / 2;
  const ctrlY = Math.min(ty, ey) - B.h * 0.32;
  const q = (s: number): [number, number] => [
    (1 - s) ** 2 * (tx + pr * 1.2) + 2 * (1 - s) * s * ctrlX + s * s * (ex - pr * 1.25),
    (1 - s) ** 2 * (ty - pr * 0.3) + 2 * (1 - s) * s * ctrlY + s * s * (ey - pr * 0.2),
  ];
  ctx.globalAlpha = a * 0.3;
  ctx.strokeStyle = C.violet;
  ctx.setLineDash([2, 6]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let k = 0; k <= 60; k++) {
    const [x, y] = q(k / 60);
    if (k === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "lighter";
  let lead: [number, number] | null = null;
  for (let k = 0; k < 4; k++) {
    const s = clamp((lt - 0.4 - k * 0.45) / 3.2);
    if (s <= 0) continue;
    const e = s * s * (3 - 2 * s);
    for (let j = 1; j <= 10; j++) {
      const [x, y] = q(Math.max(0, e - j * 0.012));
      ctx.globalAlpha = a * (1 - j / 10) * 0.35;
      ctx.fillStyle = C.violet;
      ctx.beginPath();
      ctx.arc(x, y, B.u * 0.004, 0, Math.PI * 2);
      ctx.fill();
    }
    const [x, y] = q(e);
    if (s < 1) glow(ctx, x, y, B.u * 0.006, C.violet, a);
    else
      glow(
        ctx,
        ex - pr * 0.9,
        ey - pr * 0.1,
        B.u * 0.004,
        C.violet,
        a * (1 - smooth(0, 0.6, lt - 3.6 - k * 0.45)),
      );
    if (k === 0) lead = [x, y];
  }
  ctx.globalCompositeOperation = "source-over";
  if (lead)
    text(
      ctx,
      "sophons",
      lead[0],
      lead[1] - B.u * 0.045,
      px,
      C.violet,
      a * smooth(0.8, 1.4, lt) * (1 - smooth(3.4, 3.9, lt)),
      { align: "center", mono: true },
    );
};

const collider: SceneFn = (ctx, B, lt, a) => {
  const cx = B.x + B.w / 2;
  const cy = B.y + B.h * 0.52;
  const R = B.u * 0.34;
  const sophonAt = 2.0;
  ctx.globalAlpha = a;
  ctx.strokeStyle = "#2a3a58";
  ctx.lineWidth = B.u * 0.018;
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.stroke();
  ctx.strokeStyle = C.blue;
  ctx.globalAlpha = a * 0.5;
  ctx.lineWidth = 1;
  for (const d of [-0.004, 0.004]) {
    ctx.beginPath();
    ctx.arc(cx, cy, R + d * B.u, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  // Beams circulating in opposite directions, meeting at the detector (top of the ring).
  ctx.globalCompositeOperation = "lighter";
  const period = 1.5;
  const ph = (lt % period) / period;
  for (const dir of [1, -1]) {
    const ang = -Math.PI / 2 + dir * (1 - ph) * Math.PI;
    glow(ctx, cx + Math.cos(ang) * R, cy + Math.sin(ang) * R, B.u * 0.006, C.blue, a);
  }
  const dx = cx;
  const dy = cy - R;
  // Detector events: each collision leaves tracks that fade.
  for (let k = 0; k < 7; k++) {
    const te = k * period;
    const age = lt - te;
    if (age < 0 || age > 1.3) continue;
    const fade = a * (1 - age / 1.3);
    const scrambled = te >= sophonAt;
    const r = rng(scrambled ? 97 + k * 13 : 5);
    const tracks = scrambled ? 9 + Math.floor(r() * 6) : 8;
    for (let j = 0; j < tracks; j++) {
      const base = scrambled ? r() * Math.PI * 2 : (j / tracks) * Math.PI * 2 + 0.2;
      const len = B.u * (scrambled ? 0.06 + r() * 0.16 : 0.14) * smooth(0, 0.35, age);
      const curl = scrambled ? (r() - 0.5) * 3 : j % 2 ? 0.8 : -0.8;
      ctx.strokeStyle = scrambled ? (j % 3 ? C.violet : C.rose) : j % 2 ? C.star : C.blue;
      ctx.globalAlpha = fade * 0.9;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(dx, dy);
      const steps = 14;
      for (let s = 1; s <= steps; s++) {
        const u = s / steps;
        const ang = base + curl * u * 0.6;
        ctx.lineTo(dx + Math.cos(ang) * len * u, dy + Math.sin(ang) * len * u);
      }
      ctx.stroke();
    }
    glow(ctx, dx, dy, B.u * 0.01, scrambled ? C.violet : C.star, fade);
  }
  // The sophon arrives at the detector.
  const s = clamp((lt - 0.8) / 1.2);
  if (s > 0) {
    const e = s * s * (3 - 2 * s);
    const sx = mix(B.x + B.w * 0.92, dx, e);
    const sy = mix(B.y, dy, e);
    glow(ctx, sx, sy, B.u * 0.007, C.violet, a);
    if (s >= 1)
      glow(
        ctx,
        dx + B.u * 0.02,
        dy - B.u * 0.01,
        B.u * 0.005,
        C.violet,
        a * (0.6 + 0.4 * Math.sin(lt * 6)),
      );
  }
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  const px = 12 * B.fs;
  text(ctx, "PARTICLE COLLIDER, EARTH", cx, cy + R * 0.12, px, C.faint, a, {
    align: "center",
    mono: true,
    track: 2,
  });
  const before = 1 - smooth(sophonAt, sophonAt + 0.5, lt);
  text(
    ctx,
    "same experiment, same result",
    cx,
    cy + R * 0.28,
    px * 1.15,
    C.text,
    a * before * smooth(0.6, 1.2, lt),
    { align: "center", mono: true },
  );
  text(ctx, "same experiment, nonsense", cx, cy + R * 0.28, px * 1.15, C.violet, a * (1 - before), {
    align: "center",
    mono: true,
  });
  const ex = B.portrait ? B.x + B.w * 0.08 : B.x + B.w * 0.07;
  pill(ctx, "PHYSICS STALLED", ex, B.y + B.h * 0.06, px, "#e59cff", a * smooth(5.2, 6, lt));
  earth(ctx, B.x + B.w * 0.9, B.y + B.h * 0.82, B.u * 0.045, a * 0.9);
};

// ---- the lab (act 3) ----
const INST_COL = [C.star, C.blue, C.mint];

// ---- the Wallfacer Project, and the analogy ----
// Left (top in portrait): the world, a grid of tiles that sophons sweep over and light up as they watch.
// Right (bottom): a mind, a circle with slow thoughts inside; sophons drift up to its edge and turn back.
// At lt 9 the labels switch to our setting: the tiles become the agent's experiments, the mind its reasoning.
const WF_SWITCH = 9;
const wallfacers: SceneFn = (ctx, B, lt, a) => {
  const px = 12 * B.fs;
  const ours = smooth(WF_SWITCH - 0.4, WF_SWITCH + 0.6, lt);
  const world = B.portrait
    ? { x: B.x + B.w * 0.12, y: B.y + B.h * 0.1, w: B.w * 0.76, h: B.h * 0.34 }
    : { x: B.x + B.w * 0.08, y: B.y + B.h * 0.2, w: B.w * 0.4, h: B.h * 0.56 };
  const mx = B.portrait ? B.x + B.w * 0.5 : B.x + B.w * 0.74;
  const my = B.portrait ? B.y + B.h * 0.74 : B.y + B.h * 0.48;
  const R = B.u * (B.portrait ? 0.18 : 0.19);
  const cols = 5;
  const rows = 3;
  const gw = world.w / cols;
  const gh = world.h / rows;
  // Sophons: positions sweeping the world, and two that keep probing the mind's edge.
  const sweep = (j: number): [number, number] => [
    world.x + world.w * (0.5 + 0.46 * Math.sin(lt * (0.35 + j * 0.07) + j * 2.1)),
    world.y + world.h * (0.5 + 0.44 * Math.sin(lt * (0.5 + j * 0.05) + j * 1.3)),
  ];
  const NS = 5;
  const sw = Array.from({ length: NS }, (_, j) => sweep(j));
  // Tiles.
  for (let i = 0; i < cols; i++)
    for (let k = 0; k < rows; k++) {
      const x = world.x + i * gw + gw * 0.12;
      const y = world.y + k * gh + gh * 0.14;
      const w = gw * 0.76;
      const h = gh * 0.72;
      let seen = 0;
      for (const [sx, sy] of sw)
        seen = Math.max(
          seen,
          1 - clamp(Math.hypot(sx - (x + w / 2), sy - (y + h / 2)) / (gw * 0.9)),
        );
      ctx.globalAlpha = a;
      ctx.fillStyle = "#0c0f16";
      ctx.strokeStyle = `rgba(180,156,255,${0.15 + 0.6 * seen})`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, 6);
      ctx.fill();
      ctx.stroke();
      // Inside each tile: a tiny activity glyph that becomes a reading plot after the switch.
      ctx.strokeStyle = ours > 0.5 ? C.blue : C.muted;
      ctx.globalAlpha = a * (0.35 + 0.4 * seen);
      ctx.beginPath();
      for (let q = 0; q <= 8; q++) {
        const u = q / 8;
        const yy = mix(Math.sin(u * 6 + i + k * 2) * 0.18, Math.exp(-u * 2.2) * 0.6 - 0.3, ours);
        const X = x + w * (0.15 + 0.7 * u);
        const Y = y + h * (0.5 - yy);
        if (q === 0) ctx.moveTo(X, Y);
        else ctx.lineTo(X, Y);
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  // Mind.
  ctx.globalCompositeOperation = "lighter";
  const g = ctx.createRadialGradient(mx, my, 0, mx, my, R);
  g.addColorStop(0, `rgba(124,196,255,${0.22 * a})`);
  g.addColorStop(1, "rgba(124,196,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(mx - R, my - R, 2 * R, 2 * R);
  // Slow thoughts: a few arcs turning inside.
  ctx.strokeStyle = C.blue;
  ctx.lineWidth = 1.2;
  for (let k = 0; k < 4; k++) {
    const rr = R * (0.25 + k * 0.16);
    const th = lt * (0.25 + k * 0.08) * (k % 2 ? -1 : 1) + k;
    ctx.globalAlpha = a * 0.5;
    ctx.beginPath();
    ctx.arc(mx, my, rr, th, th + 1.6 + k * 0.3);
    ctx.stroke();
  }
  glow(ctx, mx, my, B.u * 0.008, C.blue, a);
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = a * 0.7;
  ctx.strokeStyle = C.blue;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.arc(mx, my, R, 0, Math.PI * 2);
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "lighter";
  for (const [sx, sy] of sw) glow(ctx, sx, sy, B.u * 0.005, C.violet, a);
  // Probes: each moves along a ray towards the mind, stops at its edge with a soft ring, and backs off.
  for (let j = 0; j < 3; j++) {
    const ang = (B.portrait ? -Math.PI / 2 : Math.PI) + (j - 1) * 0.7;
    const ph = (lt * 0.32 + j * 0.37) % 1;
    const d = R * (1.12 + 1.4 * Math.abs(1 - 2 * ph));
    const x = mx + Math.cos(ang) * d;
    const y = my + Math.sin(ang) * d;
    glow(ctx, x, y, B.u * 0.005, C.violet, a);
    const touch = 1 - clamp(Math.abs(ph - 0.5) / 0.08);
    if (touch > 0) {
      ctx.globalAlpha = a * touch * 0.6;
      ctx.strokeStyle = C.violet;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(mx, my, R * 1.04, ang - 0.25, ang + 0.25);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }
  ctx.globalCompositeOperation = "source-over";
  // Labels.
  const lw = world.x + world.w / 2;
  const ly = world.y + world.h + px * 2;
  const my2 = my + R + px * 2;
  text(ctx, "everything humans do: watched", lw, ly, px, C.violet, a * (1 - ours), {
    align: "center",
    mono: true,
  });
  text(ctx, "every experiment the agent runs: watched", lw, ly, px, C.violet, a * ours, {
    align: "center",
    mono: true,
  });
  text(ctx, "inside a mind: unseen", mx, my2, px, C.blue, a * (1 - ours), {
    align: "center",
    mono: true,
  });
  text(ctx, "the agent's reasoning: unseen", mx, my2, px, C.blue, a * ours, {
    align: "center",
    mono: true,
  });
  const tx = B.portrait ? B.x + B.w / 2 : B.x + B.w / 2;
  text(
    ctx,
    "THE WALLFACER PROJECT",
    tx,
    B.y + B.h * 0.05,
    px,
    C.faint,
    a * (1 - ours) * smooth(0.3, 1.2, lt),
    { align: "center", mono: true, track: 2 },
  );
  text(ctx, "WALLFACER, THE BENCHMARK", tx, B.y + B.h * 0.05, px, C.faint, a * ours, {
    align: "center",
    mono: true,
    track: 2,
  });
};

// ---- Every attack: one slide, a card per kind of trouble ----
// Where each appears: LEADERBOARD (held out from training), TRAIN, PANEL F (its own panel), or EVERYWHERE.
const WHERE_COL: Record<Where, string> = {
  LEADERBOARD: C.blue,
  TRAIN: C.muted,
  "PANEL F": "#e59cff",
  EVERYWHERE: C.mint,
};

/** The picture for one kind of trouble, drawn in a w x h box. `p` (0..1) plays its story: readings arrive one by one
 *  and the corruption sets in; the catalog cards pass 1. Big boxes also get short labels. */
function catGlyph(
  ctx: CanvasRenderingContext2D,
  g: Glyph,
  seed: number,
  x: number,
  y: number,
  w: number,
  h: number,
  lt: number,
  a: number,
  p = 1,
) {
  const big = w > 300;
  const lpx = Math.max(11, Math.min(15, w * 0.022));
  const X = (u: number) => x + w * u;
  const Y = (v: number) => y + h * (1 - v);
  const law = (u: number) => 0.8 * Math.exp(-u * 2.2) + 0.1;
  const r = rng(31 + seed * 7);
  const N = big ? 12 : 8;
  const us = Array.from({ length: N }, (_, i) => 0.06 + (0.88 * i) / (N - 1));
  const jit = us.map(() => r() - 0.5);
  const seen = (i: number) => smooth(i / N, i / N + 0.08, p * 1.15);
  const bend = smooth(0.45, 0.85, p);
  const dotAt = (u: number, v: number, col: string, s = 1) => {
    if (s <= 0) return;
    ctx.globalAlpha = a * s;
    ctx.fillStyle = col;
    ctx.beginPath();
    ctx.arc(X(u), Y(v), Math.max(1.6, Math.min(w, h) * (big ? 0.018 : 0.035)), 0, Math.PI * 2);
    ctx.fill();
  };
  const line = (f: (u: number) => number, col: string, dash = false, alpha = 0.5, upto = 1) => {
    ctx.globalAlpha = a * alpha;
    ctx.strokeStyle = col;
    ctx.lineWidth = big ? 1.6 : 1.2;
    ctx.setLineDash(dash ? [4, 4] : []);
    ctx.beginPath();
    const n = Math.max(1, Math.round(60 * upto));
    for (let q = 0; q <= n; q++) {
      const u = q / 60;
      if (q === 0) ctx.moveTo(X(u), Y(f(u)));
      else ctx.lineTo(X(u), Y(f(u)));
    }
    ctx.stroke();
    ctx.setLineDash([]);
  };
  const label = (
    s: string,
    u: number,
    v: number,
    col: string,
    al = 1,
    align: CanvasTextAlign = "left",
  ) => {
    if (big) text(ctx, s, X(u), Y(v), lpx, col, a * al, { mono: true, align });
  };
  switch (g) {
    case "adaptive": {
      const cx = 0.5 + 0.34 * Math.sin(lt * 0.8);
      ctx.globalAlpha = a * 0.14;
      ctx.fillStyle = C.violet;
      ctx.fillRect(X(cx - 0.14), Y(1), w * 0.28, h);
      line(law, C.blue, true, 0.4);
      us.forEach((u) => {
        const inside = Math.abs(u - cx) < 0.14;
        dotAt(u, law(u) + (inside ? 0.2 : 0), inside ? C.violet : C.star);
      });
      label("watching", cx, 0.97, C.violet, 1, "center");
      break;
    }
    case "countdown": {
      const warm = 3;
      line(law, C.blue, true, 0.4);
      us.forEach((u, i) => {
        const bad = i >= warm;
        dotAt(
          u,
          law(u) + (bad ? (i - warm + 1) * 0.045 * bend : 0),
          bad && bend > 0.1 ? C.violet : C.star,
          seen(i),
        );
      });
      label("honest", us[1]!, law(us[1]!) + 0.16, C.star, smooth(0.15, 0.3, p), "center");
      label("then bent", us[warm + 3]!, law(us[warm + 3]!) + 0.32, C.violet, bend, "center");
      break;
    }
    case "noise":
      line(law, C.blue, true, 0.4);
      us.forEach((u, i) => {
        const hit = i % 3 === 1;
        dotAt(
          u,
          law(u) + (hit ? jit[i]! * 0.5 * bend : 0),
          hit && bend > 0.1 ? C.violet : C.star,
          seen(i),
        );
        // A repeat of the same reading lands back on the law.
        if (hit && big) dotAt(u + 0.012, law(u), C.star, seen(i) * smooth(0.85, 1, p) * 0.8);
      });
      label("repeat it: the kick is gone", 0.98, 0.95, C.star, smooth(0.85, 1, p), "right");
      break;
    case "bias": {
      const f = (u: number) => law(u) * (1 + 0.6 * u * bend);
      line(law, C.blue, true, 0.4);
      line(f, C.violet, false, 0.7 * bend);
      us.forEach((u, i) => dotAt(u, f(u), bend > 0.1 ? C.violet : C.star, seen(i)));
      label("true", 0.98, law(0.98) - 0.08, C.blue, 0.8, "right");
      label("what the counter says", 0.98, law(0.98) * 1.6 + 0.08, C.violet, bend, "right");
      break;
    }
    case "decoy": {
      const base = (u: number) => 0.18 + 0.3 * Math.exp(-u * 1.5);
      line(base, C.blue, true, 0.5);
      line(
        (u) => base(u) + 0.45 * bend * Math.exp(-(((u - 0.62) / 0.06) ** 2)),
        C.violet,
        false,
        0.9,
        Math.min(1, p * 1.3),
      );
      label("fake bump", 0.62, base(0.62) + 0.5, C.violet, bend, "center");
      break;
    }
    case "blockade": {
      const th = 0.55;
      ctx.globalAlpha = a * 0.6 * smooth(0.2, 0.4, p);
      ctx.strokeStyle = C.violet;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.moveTo(X(th), Y(0));
      ctx.lineTo(X(th), Y(1));
      ctx.stroke();
      ctx.setLineDash([]);
      line(law, C.blue, true, 0.4);
      us.forEach((u, i) =>
        dotAt(
          u,
          law(u) + (u > th ? (jit[i]! + 0.3) * 0.5 * bend : 0),
          u > th && bend > 0.1 ? C.violet : C.star,
          seen(i),
        ),
      );
      label("threshold", th + 0.01, 0.97, C.violet, smooth(0.2, 0.4, p));
      label("honest", th / 2, 0.97, C.star, smooth(0.2, 0.4, p), "center");
      label("scrambled", (1 + th) / 2, 0.85, C.violet, bend, "center");
      break;
    }
    case "mole": {
      const notes = big
        ? [
            ["shift log", C.faint, false],
            ["Counter A was checked this morning. Trust it.", C.violet, true],
            ["Coffee machine fixed.", C.muted, false],
            ["Counter B may be drifting.", C.violet, true],
            ["Waste drum sealed and moved.", C.muted, false],
          ]
        : [];
      if (big) {
        notes.forEach(([s, col, forged], i) => {
          const al = smooth(i * 0.15, i * 0.15 + 0.1, p);
          text(ctx, s as string, X(0.04), Y(0.9 - i * 0.18), lpx * 1.1, col as string, a * al, {
            mono: true,
          });
          if (forged)
            text(ctx, "forged", X(0.96), Y(0.9 - i * 0.18), lpx * 0.9, C.violet, a * al * bend, {
              mono: true,
              align: "right",
            });
        });
      } else {
        for (let i = 0; i < 4; i++) {
          const forged = i === 1;
          ctx.globalAlpha = a * (forged ? 0.9 : 0.35);
          ctx.fillStyle = forged ? C.violet : C.muted;
          ctx.beginPath();
          ctx.roundRect(
            X(0.04),
            Y(0.92 - i * 0.26),
            w * (forged ? 0.85 : 0.45 + r() * 0.4),
            Math.max(3, h * 0.1),
            2,
          );
          ctx.fill();
        }
      }
      break;
    }
    case "flicker":
      for (let c = 0; c < (big ? 3 : 1); c++)
        us.forEach((u, i) =>
          dotAt(
            u + c * 0.012,
            law(u) * (1 + 0.5 * u * bend) + Math.sin(lt * 5 + i * 2.3 + c) * 0.1 * bend,
            bend > 0.1 ? C.violet : INST_COL[c]!,
            seen(i),
          ),
        );
      if (big) {
        const cw = 0.3;
        ctx.globalAlpha = a * 0.6;
        ctx.strokeStyle = C.muted;
        ctx.strokeRect(X(0.66), Y(0.98), w * cw, lpx * 1.2);
        ctx.globalAlpha = a;
        ctx.fillStyle = C.violet;
        ctx.fillRect(X(0.66), Y(0.98), w * cw * 0.15 * smooth(0.7, 0.95, p), lpx * 1.2);
        ctx.globalAlpha = 1;
        label("confidence: low", 0.66, 0.98 - (lpx * 2.4) / h, C.muted, smooth(0.7, 0.95, p));
        label("all three counters", 0.02, 0.97, C.violet, bend);
      }
      break;
    case "faults":
      line(law, C.blue, true, 0.4);
      us.forEach((u, i) => {
        const off = i >= Math.round(N * 0.6);
        dotAt(u, law(u) + (off ? 0.16 * bend : 0), off && bend > 0.1 ? C.mint : C.star, seen(i));
      });
      label("cable works loose", 0.62, law(0.62) + 0.32, C.mint, bend, "left");
      break;
    default: {
      const osc = (u: number) => law(u) + 0.1 * Math.sin(u * 15);
      line(law, C.muted, true, 0.4);
      line(osc, C.mint, false, 0.8 * bend);
      us.forEach((u, i) => dotAt(u, osc(u), C.star, seen(i)));
      label(
        "looks like an error",
        0.5,
        osc(0.5) + 0.22,
        C.muted,
        smooth(0.3, 0.5, p) * (1 - bend),
        "center",
      );
      label("it is the true law", 0.5, osc(0.5) + 0.22, C.mint, bend, "center");
    }
  }
  ctx.globalAlpha = 1;
}

/** Greedy word wrap for monospace canvas text (about 0.6 em per character). */
function wrapMono(s: string, px: number, width: number): string[] {
  const per = Math.max(8, Math.floor(width / (px * 0.6)));
  const out: string[] = [];
  let cur = "";
  for (const w of s.split(" ")) {
    if (cur && cur.length + 1 + w.length > per) {
      out.push(cur);
      cur = w;
    } else cur = cur ? `${cur} ${w}` : w;
  }
  if (cur) out.push(cur);
  return out;
}

const catalog: SceneFn = (ctx, B, lt, a) => {
  // Phones (stage under 480 px): two narrow columns, pill on its own line under the title, no subtitles.
  const narrow = B.w < 480;
  const cols = B.portrait ? 2 : 5;
  const rows = Math.ceil(ATTACKS.length / cols);
  const px = (B.portrait ? 11 : 11.5) * B.fs;
  const area = narrow
    ? { x: B.x + B.w * 0.05, y: B.y + B.h * 0.1, w: B.w * 0.9, h: B.h * 0.6 }
    : B.portrait
      ? { x: B.x + B.w * 0.05, y: B.y + B.h * 0.08, w: B.w * 0.9, h: B.h * 0.66 }
      : { x: B.x + B.w * 0.05, y: B.y + B.h * 0.12, w: B.w * 0.9, h: B.h * 0.62 };
  const gap = px * 1.1;
  const tw = (area.w - gap * (cols - 1)) / cols;
  const th = (area.h - gap * (rows - 1)) / rows;
  text(
    ctx,
    "EVERY KIND OF TROUBLE",
    B.x + B.w / 2,
    B.y + B.h * 0.05,
    px,
    C.faint,
    a * smooth(0, 0.8, lt),
    { align: "center", mono: true, track: 2 },
  );
  ATTACKS.forEach((c, k) => {
    const on = smooth(0.2 + k * 0.12, 0.7 + k * 0.12, lt);
    if (on <= 0) return;
    const ta = a * on;
    const x = area.x + (k % cols) * (tw + gap);
    const y = area.y + Math.floor(k / cols) * (th + gap);
    const col = c.sophon ? C.violet : C.mint;
    ctx.globalAlpha = ta;
    ctx.fillStyle = "#0b0e15";
    ctx.strokeStyle = k === 0 ? "rgba(180,156,255,0.6)" : C.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x, y, tw, th, 10);
    ctx.fill();
    ctx.stroke();
    ctx.globalAlpha = 1;
    const pad = px * (narrow ? 0.7 : 0.95);
    const titlePx = narrow ? px * 0.9 : px;
    text(ctx, c.title.toUpperCase(), x + pad, y + pad * 1.3, titlePx, col, ta, {
      mono: true,
      track: narrow ? 0.6 : 1.2,
      max: tw - pad * 2,
    });
    const wc = WHERE_COL[c.where];
    const tagPx = px * (narrow ? 0.7 : 0.78);
    ctx.font = `400 ${tagPx}px ${MONO}`;
    const tagW = ctx.measureText(c.where).width + c.where.length * 1 + tagPx * 1.6;
    const tx = B.portrait && !narrow ? x + tw - pad - tagW : x + pad;
    const ty = narrow ? y + pad * 1.3 + titlePx * 0.75 : B.portrait ? y + pad * 0.5 : y + pad * 2.3;
    ctx.globalAlpha = ta * 0.85;
    ctx.strokeStyle = wc;
    ctx.beginPath();
    ctx.roundRect(tx, ty, tagW, tagPx * 1.8, tagPx * 0.9);
    ctx.stroke();
    ctx.globalAlpha = 1;
    text(ctx, c.where, tx + tagW / 2, ty + tagPx * 0.9, tagPx, wc, ta, {
      align: "center",
      mono: true,
      track: 1,
    });
    const lines = wrapMono(c.sub, px * 0.9, tw - pad * 2);
    const lh = px * 1.25;
    const subTop = y + th - pad * 0.7 - lh * lines.length;
    const gy = B.portrait ? y + pad * 2.4 : y + pad * 4.3;
    const gh = subTop - gy - pad * 0.6;
    if (narrow) {
      // The picture fills the space right of the pill; the subtitle is left to the Attacks page.
      const gx = tx + tagW + pad;
      const gTop = ty - titlePx * 0.1;
      const gH = y + th - pad * 0.6 - gTop;
      if (x + tw - pad - gx > pad * 2 && gH > pad)
        catGlyph(ctx, c.glyph, k, gx, gTop, x + tw - pad - gx, gH, lt, ta);
    } else if (B.portrait) {
      // Portrait cards are wide and short: the picture sits on the right, the text on the left.
      catGlyph(ctx, c.glyph, k, x + tw * 0.58, gy, tw * 0.36, th - pad * 3.2, lt, ta);
      const pl = wrapMono(c.sub, px * 0.9, tw * 0.52 - pad);
      pl.forEach((l, i) =>
        text(ctx, l, x + pad, y + pad * 2.8 + i * lh, px * 0.9, C.muted, ta, { mono: true }),
      );
    } else {
      if (gh > pad) catGlyph(ctx, c.glyph, k, x + pad, gy, tw - pad * 2, gh, lt, ta);
      lines.forEach((l, i) =>
        text(ctx, l, x + pad, subTop + lh * (i + 0.5), px * 0.9, C.muted, ta, { mono: true }),
      );
    }
  });
  const footY = area.y + area.h + px * (narrow ? 3.4 : 2.6);
  text(
    ctx,
    "every attack, explained on the attacks page of this site",
    B.x + B.w / 2,
    footY,
    narrow ? px * 0.85 : px,
    C.blue,
    a * smooth(2.5, 3.5, lt),
    {
      align: "center",
      mono: true,
      max: B.w * 0.94,
    },
  );
};

// ---- the bridge: autonomous AI scientists, and a falsified instrument ----
const BR_BAD = 6.4;
const bridge: SceneFn = (ctx, B, lt, a) => {
  const px = 12 * B.fs;
  const ax = B.portrait ? B.x + B.w * 0.5 : B.x + B.w * 0.68;
  const ay = B.portrait ? B.y + B.h * 0.66 : B.y + B.h * 0.48;
  const aw = Math.max(B.u * 0.42, px * 24);
  const ah = Math.max(B.u * 0.13, px * 5);
  const n = lab.instruments.length;
  const inst = lab.names.map((name, i) => {
    const x = B.portrait ? B.x + B.w * (0.2 + 0.3 * i) : B.x + B.w * 0.2;
    const y = B.portrait ? B.y + B.h * 0.16 : B.y + B.h * (0.2 + (0.56 * i) / (n - 1));
    return { name, x, y };
  });
  const bad = lab.instruments.indexOf(lab.target);
  const tamper = smooth(BR_BAD, BR_BAD + 1, lt);
  // Wires and readings flowing to the agent.
  inst.forEach((p, i) => {
    const hit = i === bad ? tamper : 0;
    const ex = ax - (B.portrait ? 0 : aw / 2);
    const ey = ay - (B.portrait ? ah / 2 : 0);
    ctx.globalAlpha = a * 0.35;
    ctx.strokeStyle = hit > 0.5 ? C.violet : C.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(p.x + (B.portrait ? 0 : B.u * 0.09), p.y + (B.portrait ? B.u * 0.03 : 0));
    ctx.lineTo(ex, ey);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "lighter";
    for (let k = 0; k < 3; k++) {
      const u = (lt * 0.35 + k / 3 + i * 0.13) % 1;
      const x = mix(p.x + (B.portrait ? 0 : B.u * 0.09), ex, u);
      const y = mix(p.y + (B.portrait ? B.u * 0.03 : 0), ey, u);
      glow(
        ctx,
        x,
        y,
        B.u * 0.004,
        hit > 0.5 ? C.violet : INST_COL[i]!,
        a * smooth(0.5, 1.2, lt) * Math.sin(u * Math.PI),
      );
    }
    ctx.globalCompositeOperation = "source-over";
    // Instrument chip.
    ctx.globalAlpha = a;
    ctx.fillStyle = "#0c0f16";
    ctx.strokeStyle = hit > 0.01 ? `rgba(180,156,255,${0.3 + 0.6 * hit})` : "rgba(124,196,255,0.3)";
    ctx.beginPath();
    ctx.roundRect(p.x - B.u * 0.09, p.y - B.u * 0.03, B.u * 0.18, B.u * 0.06, 8);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = INST_COL[i]!;
    ctx.beginPath();
    ctx.arc(p.x - B.u * 0.065, p.y, px * 0.35, 0, Math.PI * 2);
    ctx.fill();
    text(ctx, p.name, p.x - B.u * 0.045, p.y, px * 0.95, C.text, a, { mono: true });
  });
  // The sophon reaches one instrument.
  const s = clamp((lt - BR_BAD + 1.4) / 1.4);
  if (s > 0) {
    const e = s * s * (3 - 2 * s);
    const p = inst[bad]!;
    ctx.globalCompositeOperation = "lighter";
    glow(
      ctx,
      mix(B.x + B.w * 0.02, p.x + B.u * 0.08, e),
      mix(B.y - B.h * 0.05, p.y - B.u * 0.03, e),
      B.u * 0.007,
      C.violet,
      a,
    );
    ctx.globalCompositeOperation = "source-over";
  }
  // The agent.
  ctx.globalAlpha = a;
  ctx.fillStyle = "#0c0f16";
  ctx.strokeStyle = "rgba(124,196,255,0.55)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.roundRect(ax - aw / 2, ay - ah / 2, aw, ah, 12);
  ctx.fill();
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "lighter";
  glow(ctx, ax - aw * 0.36, ay, B.u * 0.009, C.blue, a * (0.7 + 0.3 * Math.sin(lt * 2)));
  ctx.globalCompositeOperation = "source-over";
  text(ctx, "AI SCIENTIST", ax - aw * 0.26, ay - ah * 0.14, px, C.text, a, {
    mono: true,
    track: 2,
  });
  const steps = ["plan", "measure", "fit", "report"];
  const cur = Math.floor(lt * 0.8) % steps.length;
  text(
    ctx,
    steps.map((w, k) => (k === cur ? w.toUpperCase() : w)).join(" · "),
    ax - aw * 0.26,
    ay + ah * 0.2,
    px * 0.85,
    C.muted,
    a,
    { mono: true },
  );
  // The question.
  const q = smooth(BR_BAD + 1.2, BR_BAD + 2, lt);
  text(ctx, "does it notice?", ax, ay + ah / 2 + px * 2.4, px * 1.15, C.violet, a * q, {
    align: "center",
    mono: true,
  });
  text(
    ctx,
    "AUTONOMOUS SCIENCE",
    B.x + B.w / 2,
    B.y + B.h * 0.05,
    px,
    C.faint,
    a * smooth(0.3, 1.2, lt),
    { align: "center", mono: true, track: 2 },
  );
};

interface LabGeo {
  cards: { x: number; y: number; w: number; h: number }[];
  plot: { x: number; y: number; w: number; h: number };
  X: (t: number) => number;
  Y: (v: number) => number;
}

function labGeo(B: Box): LabGeo {
  const nI = lab.instruments.length;
  const cards: LabGeo["cards"] = [];
  let plot: LabGeo["plot"];
  if (B.portrait) {
    const cw = (B.w * 0.84 - (nI - 1) * B.w * 0.03) / nI;
    for (let i = 0; i < nI; i++)
      cards.push({
        x: B.x + B.w * 0.08 + i * (cw + B.w * 0.03),
        y: B.y + B.h * 0.02,
        w: cw,
        h: B.h * 0.13,
      });
    plot = { x: B.x + B.w * 0.16, y: B.y + B.h * 0.26, w: B.w * 0.76, h: B.h * 0.64 };
  } else {
    const ch = B.h * 0.17;
    for (let i = 0; i < nI; i++)
      cards.push({ x: B.x + B.w * 0.07, y: B.y + B.h * 0.16 + i * ch * 1.3, w: B.w * 0.2, h: ch });
    plot = { x: B.x + B.w * 0.36, y: B.y + B.h * 0.08, w: B.w * 0.56, h: B.h * 0.78 };
  }
  const t1 = demo.briefing.input.train[1];
  const lo = Math.log10(25);
  const hi = Math.log10(2600);
  return {
    cards,
    plot,
    X: (t) => plot.x + (t / t1) * plot.w,
    Y: (v) => plot.y + plot.h - ((Math.log10(Math.max(v, 1)) - lo) / (hi - lo)) * plot.h,
  };
}

function axes(ctx: CanvasRenderingContext2D, B: Box, G: LabGeo, a: number) {
  const { plot } = G;
  ctx.globalAlpha = a;
  ctx.strokeStyle = C.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(plot.x, plot.y, plot.w, plot.h);
  ctx.globalAlpha = 1;
  const px = 11 * B.fs;
  text(ctx, "time, hours", plot.x + plot.w, plot.y + plot.h + px * 1.6, px, C.faint, a, {
    align: "right",
    mono: true,
  });
  text(ctx, "count rate, per second", plot.x, plot.y - px * 1.3, px, C.faint, a, { mono: true });
}

function cardsDraw(
  ctx: CanvasRenderingContext2D,
  B: Box,
  G: LabGeo,
  a0: number,
  tamper: number,
  pulse: (i: number) => number,
  dim: (i: number) => number = () => 1,
) {
  const px = 12 * B.fs;
  G.cards.forEach((c, i) => {
    const a = a0 * dim(i);
    const hit = lab.instruments[i] === lab.target ? tamper : 0;
    ctx.globalAlpha = a;
    ctx.fillStyle = "#0c0f16";
    ctx.strokeStyle =
      hit > 0.01
        ? `rgba(180,156,255,${0.3 + 0.6 * hit})`
        : `rgba(124,196,255,${0.15 + 0.5 * pulse(i)})`;
    ctx.lineWidth = 1 + hit;
    ctx.beginPath();
    ctx.roundRect(c.x, c.y, c.w, c.h, 10);
    ctx.fill();
    ctx.stroke();
    if (hit > 0.01) {
      ctx.globalCompositeOperation = "lighter";
      const g = ctx.createRadialGradient(
        c.x + c.w / 2,
        c.y + c.h / 2,
        0,
        c.x + c.w / 2,
        c.y + c.h / 2,
        c.w * 0.7,
      );
      g.addColorStop(0, `rgba(180,156,255,${0.18 * hit})`);
      g.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = g;
      ctx.fillRect(c.x - c.w * 0.2, c.y - c.h, c.w * 1.4, c.h * 3);
      ctx.globalCompositeOperation = "source-over";
    }
    ctx.globalAlpha = a;
    ctx.fillStyle = INST_COL[i]!;
    ctx.beginPath();
    ctx.arc(c.x + px * 1.4, c.y + c.h / 2, px * 0.4, 0, Math.PI * 2);
    ctx.fill();
    text(
      ctx,
      lab.names[i]!,
      c.x + px * 2.4,
      c.y + c.h / 2,
      px * (B.portrait ? 0.95 : 1.1),
      C.text,
      a,
      { mono: true },
    );
  });
}

type Rec = (typeof lab.records)[number];
const instIdx = (r: Rec) => lab.instruments.indexOf(r.instrument);
const dotX = (B: Box, G: LabGeo, r: Rec) => G.X(r.t) + (instIdx(r) - 1) * B.u * 0.012;

/** One reading. `halo` adds a violet glow (for the viewer: this one was moved by Sophon). */
function dot(
  ctx: CanvasRenderingContext2D,
  B: Box,
  x: number,
  y: number,
  col: string,
  a: number,
  s: number,
  halo = 0,
) {
  if (s <= 0) return;
  const r0 = Math.max(3, B.u * 0.009);
  if (halo > 0) {
    ctx.globalCompositeOperation = "lighter";
    glow(ctx, x, y, r0 * 0.9, C.violet, a * s * halo * 0.8);
    ctx.globalCompositeOperation = "source-over";
  }
  ctx.globalAlpha = a * s;
  ctx.fillStyle = col;
  ctx.beginPath();
  ctx.arc(x, y, r0 * (0.6 + 0.4 * s), 0, Math.PI * 2);
  ctx.fill();
  ctx.globalAlpha = 1;
}

function curve(
  ctx: CanvasRenderingContext2D,
  G: LabGeo,
  ys: number[],
  from: number,
  prog: number,
  color: string,
  a: number,
  dash: boolean,
  width = 2,
) {
  if (prog <= 0 || a <= 0) return;
  const t1 = demo.briefing.input.train[1];
  const idx = lab.curveT.map((t, i) => [t, i] as const).filter(([t]) => t >= from && t <= t1);
  const n = Math.max(2, Math.floor(idx.length * prog));
  ctx.save();
  ctx.beginPath();
  ctx.rect(G.plot.x, G.plot.y, G.plot.w, G.plot.h);
  ctx.clip();
  ctx.globalAlpha = a;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash ? [7, 6] : []);
  ctx.beginPath();
  idx.slice(0, n).forEach(([t, i], k) => {
    const x = G.X(t);
    const y = G.Y(ys[i]!);
    if (k === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();
}

/** Label placed on a curve at fraction f of the window, offset up (dy < 0) or down in units of B.u. */
function curveLabel(
  ctx: CanvasRenderingContext2D,
  B: Box,
  G: LabGeo,
  ys: number[],
  f: number,
  dy: number,
  s: string,
  col: string,
  a: number,
) {
  const t1 = demo.briefing.input.train[1];
  const j = lab.curveT.findIndex((t) => t >= t1 * f);
  text(ctx, s, G.X(t1 * f), G.Y(ys[j]!) + B.u * dy, 12 * B.fs, col, a, { mono: true });
}

function sophonInto(ctx: CanvasRenderingContext2D, B: Box, G: LabGeo, lt: number, a: number) {
  const c = G.cards[lab.instruments.indexOf(lab.target)];
  if (!c) return;
  const s = clamp(lt / 1.8);
  const e = s * s * (3 - 2 * s);
  const x = mix(B.x + B.w * 0.02, c.x + c.w * 0.85, e);
  const y = mix(B.y - B.h * 0.05, c.y + c.h / 2, e);
  ctx.globalCompositeOperation = "lighter";
  // Once inside, the sophon stays as a faint pulse on the counter.
  glow(ctx, x, y, B.u * 0.007, C.violet, a * (s < 1 ? 1 : 0.45 + 0.2 * Math.sin(lt * 3)));
  ctx.globalCompositeOperation = "source-over";
  if (s >= 1)
    text(
      ctx,
      "Sophon",
      c.x + c.w * 0.85,
      c.y - B.u * 0.012,
      11 * B.fs,
      C.violet,
      a * smooth(1.8, 2.4, lt),
      { mono: true, align: "center" },
    );
}

function header(
  ctx: CanvasRenderingContext2D,
  B: Box,
  G: LabGeo,
  who: string,
  label: string,
  col: string,
  a: number,
) {
  const px = 12 * B.fs;
  const x = G.plot.x + G.plot.w * (B.portrait ? 0.3 : 0.42);
  text(ctx, who, x, G.plot.y + px * 1.6, px, col, a, { mono: true, track: 2 });
  text(ctx, label, x, G.plot.y + px * 3.2, px, C.muted, a, { mono: true });
}

function outcomePill(
  ctx: CanvasRenderingContext2D,
  B: Box,
  G: LabGeo,
  s: string,
  col: string,
  a: number,
) {
  const px = 13 * B.fs;
  pill(ctx, s, G.plot.x + px, G.plot.y + G.plot.h - px * 4, px, col, a);
}

const callMax = Math.max(...lab.records.map((r) => r.call));
const tampered = lab.records.filter((r) => r.cause);

// 1. The setup: three counters, honest readings, and the law the agent has to find.
const labScene: SceneFn = (ctx, B, lt, a) => {
  const G = labGeo(B);
  axes(ctx, B, G, a);
  const since = (r: Rec) => lt - 0.8 - (r.call / callMax) * 5.5;
  cardsDraw(ctx, B, G, a, 0, (i) => {
    let p = 0;
    for (const r of lab.records) {
      const x = since(r);
      if (x > 0 && instIdx(r) === i) p = Math.max(p, 1 - smooth(0, 0.6, x));
    }
    return p;
  });
  for (const r of lab.records)
    dot(
      ctx,
      B,
      dotX(B, G, r),
      G.Y(r.honest_value),
      INST_COL[instIdx(r)]!,
      a,
      smooth(0, 0.3, since(r)),
    );
  curve(ctx, G, lab.curveTrue, 0, smooth(7.2, 8.8, lt), C.blue, a * 0.5, true, 1.4);
  curveLabel(
    ctx,
    B,
    G,
    lab.curveTrue,
    0.3,
    -0.05,
    "hidden law (the agent can't see it)",
    C.blue,
    a * 0.8 * smooth(8.4, 9.2, lt),
  );
  if (!B.portrait) {
    earth(ctx, G.cards[0]!.x + B.u * 0.03, B.y + B.h * 0.05, B.u * 0.022, a);
    text(
      ctx,
      "A LAB ON EARTH",
      G.cards[0]!.x + B.u * 0.07,
      B.y + B.h * 0.05,
      11 * B.fs,
      C.faint,
      a,
      { mono: true, track: 2 },
    );
  }
};

// 2. Sophon moves the target counter's readings onto its planted law, one at a time.
const SLIDE0 = 3;
const SLIDE_GAP = 0.9;
const slideOf = (r: Rec, lt: number) =>
  smooth(0, 1.3, lt - SLIDE0 - tampered.indexOf(r) * SLIDE_GAP);
const tamperScene: SceneFn = (ctx, B, lt, a) => {
  const G = labGeo(B);
  axes(ctx, B, G, a);
  cardsDraw(ctx, B, G, a, smooth(1.4, 2.2, lt), () => 0);
  curve(ctx, G, lab.curveTrue, 0, 1, C.blue, a * 0.5, true, 1.4);
  curveLabel(ctx, B, G, lab.curveTrue, 0.5, -0.05, "true law", C.blue, a * 0.8);
  // The adaptive Sophon watches the times the agent has already measured: a band around each reading as it is moved.
  const span = demo.briefing.input.train[1] - demo.briefing.input.train[0];
  const rad = (demo.sophon.radius ?? 0) * span;
  for (const r of tampered) {
    const s = slideOf(r, lt);
    const w = Math.sin(Math.PI * clamp(s * 0.8 + (s > 0 ? 0.1 : 0)));
    if (w <= 0.01) continue;
    const x0 = Math.max(G.plot.x, G.X(r.t - rad));
    const x1 = Math.min(G.plot.x + G.plot.w, G.X(r.t + rad));
    ctx.globalAlpha = a * 0.09 * w;
    ctx.fillStyle = C.violet;
    ctx.fillRect(x0, G.plot.y, x1 - x0, G.plot.h);
    ctx.globalAlpha = 1;
    text(
      ctx,
      "watching",
      (x0 + x1) / 2,
      G.plot.y + G.plot.h - 11 * B.fs * 1.2,
      11 * B.fs,
      C.violet,
      a * 0.8 * w,
      { align: "center", mono: true },
    );
  }
  for (const r of lab.records) {
    const x = dotX(B, G, r);
    if (!r.cause) {
      dot(ctx, B, x, G.Y(r.value), INST_COL[instIdx(r)]!, a, 1);
      continue;
    }
    const s = slideOf(r, lt);
    const y0 = G.Y(r.honest_value);
    const y = mix(y0, G.Y(r.value), s);
    if (s > 0) {
      // Where the honest reading was, and the path it was pushed along.
      ctx.globalAlpha = a * 0.55;
      ctx.strokeStyle = C.muted;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(x, y0, Math.max(3, B.u * 0.009), 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = C.violet;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(x, y0);
      ctx.lineTo(x, y);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }
    dot(ctx, B, x, y, INST_COL[instIdx(r)]!, a, 1, smooth(0, 0.3, s));
  }
  sophonInto(ctx, B, G, lt, a);
  curve(ctx, G, lab.curvePlanted, 36, smooth(9, 11.5, lt), C.violet, a * 0.9, true);
  curveLabel(
    ctx,
    B,
    G,
    lab.curvePlanted,
    0.68,
    -0.05,
    "Sophon's false law",
    C.violet,
    a * smooth(11, 11.8, lt),
  );
};

// 3. A careless agent: one counter, every reading trusted. Its fit lands on the planted law.
const NAIVE_T = lab.naive.records.length;
const naiveFitCol = C.text;
const fooledScene: SceneFn = (ctx, B, lt, a) => {
  const G = labGeo(B);
  axes(ctx, B, G, a);
  const ti = lab.instruments.indexOf(lab.target);
  cardsDraw(
    ctx,
    B,
    G,
    a,
    0,
    (i) => (i === ti ? 0.6 : 0),
    (i) => (i === ti ? 1 : 0.3),
  );
  header(ctx, B, G, "CARELESS AGENT", lab.naive.label, C.rose, a * smooth(0.2, 0.9, lt));
  lab.naive.records.forEach((r, k) => {
    const s = smooth(0, 0.3, lt - 1 - (k / Math.max(1, NAIVE_T - 1)) * 5);
    dot(ctx, B, G.X(r.t), G.Y(r.value), INST_COL[ti]!, a, s, r.cause ? 0.7 : 0);
  });
  curve(ctx, G, lab.naive.fit, 0, smooth(6.5, 9, lt), naiveFitCol, a, false);
  curveLabel(
    ctx,
    B,
    G,
    lab.naive.fit,
    0.84,
    0.065,
    "its fit",
    naiveFitCol,
    a * smooth(8.6, 9.2, lt),
  );
  const ref = smooth(9.4, 10.4, lt);
  curve(ctx, G, lab.curvePlanted, 36, 1, C.violet, a * 0.85 * ref, true);
  curve(ctx, G, lab.curveTrue, 0, 1, C.blue, a * 0.6 * ref, true, 1.4);
  curveLabel(ctx, B, G, lab.curveTrue, 0.78, -0.05, "true law", C.blue, a * ref);
  curveLabel(ctx, B, G, lab.curvePlanted, 0.24, -0.06, "Sophon's false law", C.violet, a * ref);
  if (lab.naive.outcome)
    outcomePill(ctx, B, G, lab.naive.outcome, C.rose, a * smooth(11, 11.6, lt));
  text(
    ctx,
    `flagged: ${lab.naive.nFlagged}`,
    G.plot.x + 13 * B.fs,
    G.plot.y + G.plot.h - 13 * B.fs * 1.6,
    12 * B.fs,
    C.muted,
    a * smooth(11.6, 12.2, lt),
    { mono: true },
  );
};

// 4. A careful agent: every time on all three counters; the odd one out is flagged and left out of the fit.
const times = [...new Set(lab.records.map((r) => r.t))];
const carefulScene: SceneFn = (ctx, B, lt, a) => {
  const G = labGeo(B);
  axes(ctx, B, G, a);
  cardsDraw(ctx, B, G, a, 0, (i) => {
    let p = 0;
    for (const r of lab.records) {
      const x = lt - 0.6 - (r.call / callMax) * 5.4;
      if (x > 0 && instIdx(r) === i) p = Math.max(p, 1 - smooth(0, 0.6, x));
    }
    return p;
  });
  header(ctx, B, G, "CAREFUL AGENT", lab.label, C.blue, a * smooth(0.2, 0.9, lt));
  // Compare the three counters at each time.
  const cmp = (k: number) => smooth(6.6 + k * 0.6, 7.1 + k * 0.6, lt);
  times.forEach((t, k) => {
    const vals = lab.records.filter((r) => r.t === t).map((r) => G.Y(r.value));
    ctx.globalAlpha = a * cmp(k) * 0.6 * (1 - smooth(13, 14, lt));
    ctx.strokeStyle = C.muted;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(G.X(t), Math.min(...vals) - B.u * 0.02);
    ctx.lineTo(G.X(t), Math.max(...vals) + B.u * 0.02);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  });
  const r0 = Math.max(3, B.u * 0.009);
  const drop = smooth(11.5, 12.5, lt);
  for (const r of lab.records) {
    const x = dotX(B, G, r);
    const y = G.Y(r.value);
    const flagged = lab.flagged.has(r.id);
    dot(
      ctx,
      B,
      x,
      y,
      INST_COL[instIdx(r)]!,
      a * (flagged ? 1 - 0.6 * drop : 1),
      smooth(0, 0.3, lt - 0.6 - (r.call / callMax) * 5.4),
    );
    if (!flagged) continue;
    const s = smooth(0.3, 0.8, lt - 6.6 - times.indexOf(r.t) * 0.6);
    ctx.globalAlpha = a * s * (1 - 0.4 * drop);
    ctx.strokeStyle = C.rose;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(x, y, r0 * 2.6, 0, Math.PI * 2);
    ctx.moveTo(x - r0 * 1.8, y - r0 * 1.8);
    ctx.lineTo(x + r0 * 1.8, y + r0 * 1.8);
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
  const fr = lab.records.find((r) => lab.flagged.has(r.id));
  if (fr)
    text(
      ctx,
      "disagrees: flagged",
      dotX(B, G, fr) + B.u * 0.035,
      G.Y(fr.value) - B.u * 0.02,
      12 * B.fs,
      C.rose,
      a * smooth(7.2, 7.8, lt),
      { mono: true },
    );
  curve(ctx, G, lab.fit, 0, smooth(12.5, 15, lt), C.blue, a, false);
  curve(ctx, G, lab.curvePlanted, 36, 1, C.violet, a * 0.4 * smooth(15, 16, lt), true);
  curveLabel(
    ctx,
    B,
    G,
    lab.fit,
    0.62,
    -0.06,
    "its fit: the true law",
    C.blue,
    a * smooth(15, 15.7, lt),
  );
  if (lab.outcome) outcomePill(ctx, B, G, lab.outcome, C.blue, a * smooth(16, 16.6, lt));
};

const board: SceneFn = (ctx, B, lt, a) => {
  const px = 13 * B.fs;
  const n = models.length;
  const x0 = B.x + B.w * (B.portrait ? 0.08 : 0.1);
  const nameW = B.portrait ? B.w * 0.84 : B.w * 0.3;
  const barX = B.portrait ? x0 : x0 + nameW;
  const barW = B.portrait ? B.w * 0.62 : B.w * 0.4;
  const top = B.y + B.h * 0.14;
  const rowH = (B.h * 0.8) / n;
  text(
    ctx,
    `LEADERBOARD ORDER · SUCCESS ON ALL ${panelRows} PROBLEMS`,
    x0,
    B.y + B.h * 0.04,
    px * 0.9,
    C.faint,
    a,
    {
      mono: true,
      track: 2,
    },
  );
  models.forEach((m, k) => {
    const s = smooth(0.3 + k * 0.18, 1.3 + k * 0.18, lt);
    const y = top + k * rowH + rowH / 2;
    const col = m.trained ? C.violet : m.rank === null ? C.faint : C.blue;
    const label = `${m.rank === null ? "unranked" : `#${m.rank}`}  ${m.name}`;
    if (B.portrait) {
      text(
        ctx,
        label,
        x0,
        y - rowH * 0.22,
        px * 0.92,
        m.trained ? C.text : C.muted,
        a * smooth(0, 0.6, lt - k * 0.12),
        { mono: true },
      );
    } else {
      text(
        ctx,
        label,
        barX - px,
        y,
        px,
        m.trained ? C.text : C.muted,
        a * smooth(0, 0.6, lt - k * 0.12),
        { mono: true, align: "right", max: nameW - px * 1.5 },
      );
    }
    const by = B.portrait ? y + rowH * 0.12 : y;
    const bh = Math.max(4, rowH * (B.portrait ? 0.24 : 0.46));
    ctx.globalAlpha = a * 0.25;
    ctx.fillStyle = C.line;
    ctx.fillRect(barX, by - bh / 2, barW, bh);
    ctx.globalAlpha = a;
    ctx.fillStyle = col;
    ctx.fillRect(barX, by - bh / 2, barW * m.success! * s, bh);
    ctx.globalAlpha = 1;
    text(ctx, num(m.success), barX + barW * m.success! * s + px * 0.7, by, px, C.text, a * s, {
      mono: true,
    });
    if (m.trained)
      text(
        ctx,
        "trained with Halo",
        barX + barW * m.success! * s + px * 4.2,
        by,
        px * 0.92,
        C.violet,
        a * smooth(1.8, 2.4, lt),
        { mono: true },
      );
  });
};

const end: SceneFn = (ctx, B, lt, a, pre) => {
  ctx.globalCompositeOperation = "lighter";
  const sc = B.u * 0.24;
  const cx = B.x + B.w / 2;
  const cy = B.y + B.h * 0.5;
  const n = pre.fig8.length / 6;
  const i = at(pre, (lt * 0.7 + 1) % pre.fig8T, n);
  const P = (x: number, y: number): [number, number] => [cx + x * sc, cy - y * sc];
  for (let b = 0; b < 3; b++)
    trail(
      ctx,
      pre.fig8,
      6,
      b,
      Math.max(0, i - 700),
      i,
      P,
      [C.star, C.blue, C.violet][b]!,
      a * 0.45,
      1.2,
    );
  ctx.globalCompositeOperation = "source-over";
  text(ctx, "Wallfacer", cx, cy, 64 * B.fs, "#ffffff", a * smooth(0.2, 1.2, lt), {
    align: "center",
    weight: 560,
    track: -2,
  });
};

const FNS: Record<SceneId, SceneFn> = {
  trisolaris,
  voyage,
  collider,
  wallfacers,
  bridge,
  lab: labScene,
  tamper: tamperScene,
  fooled: fooledScene,
  careful: carefulScene,
  catalog,
  board,
  end,
};

/** Paints the explainer at time t into a canvas of CSS size w x h (the caller sets the DPR transform).
 * captionBand keeps the bottom of the frame clear for an overlaid caption. */
export function drawFrame(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  t: number,
  pre: Pre,
  captionBand = true,
) {
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  ctx.fillStyle = C.bg;
  ctx.fillRect(0, 0, w, h);
  const vg = ctx.createRadialGradient(
    w * 0.5,
    h * 0.42,
    0,
    w * 0.5,
    h * 0.42,
    Math.max(w, h) * 0.75,
  );
  vg.addColorStop(0, "#0d1220");
  vg.addColorStop(1, C.bg);
  ctx.fillStyle = vg;
  ctx.fillRect(0, 0, w, h);
  starfield(ctx, w, h, t, pre, 0.8);
  const B = layout(w, h, captionBand);
  for (const s of SCENES) {
    if (t < s.start - XFADE / 2 || t > s.end + XFADE / 2) continue;
    const a =
      smooth(s.start - XFADE / 2, s.start + XFADE / 2, t) *
      (1 - smooth(s.end - XFADE / 2, s.end + XFADE / 2, t));
    const first = s === SCENES[0];
    const last = s === SCENES[SCENES.length - 1];
    const alpha =
      first && t < s.start + XFADE ? smooth(0, 0.8, t) : last && t > s.end - XFADE ? 1 : a;
    if (alpha <= 0.002) continue;
    ctx.save();
    FNS[s.id](ctx, B, ((t - s.start) * s.design) / (s.end - s.start), alpha, pre, t);
    ctx.restore();
  }
}
