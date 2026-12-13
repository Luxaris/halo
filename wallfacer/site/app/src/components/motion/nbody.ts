// Planar Newtonian three-body integration (G = 1) and a catalogue of published periodic orbits.
// Used live by OrbitHero and precomputed by the explainer. No dependencies, no allocation per step.

export interface NSys {
  /** Masses; massless bodies (planets) feel the suns but pull on nothing. */
  m: number[];
  n: number;
  /** x0, y0, x1, y1, ... */
  x: Float64Array;
  v: Float64Array;
  t: number;
  /** RK4 scratch, kept on the system so steps never allocate. */
  k: Float64Array;
}

export function makeSys(m: readonly number[], x: readonly number[], v: readonly number[]): NSys {
  const n = m.length;
  return {
    m: [...m],
    n,
    x: Float64Array.from(x),
    v: Float64Array.from(v),
    t: 0,
    k: new Float64Array(2 * n * 9),
  };
}

export function cloneSys(s: NSys): NSys {
  return {
    m: [...s.m],
    n: s.n,
    x: s.x.slice(),
    v: s.v.slice(),
    t: s.t,
    k: new Float64Array(s.k.length),
  };
}

/** Adds a massless planet on a circular orbit of radius r around the suns' centre of mass. */
export function addPlanet(s: NSys, r: number, phase: number, sense = 1): NSys {
  let M = 0;
  let cx = 0;
  let cy = 0;
  let vx = 0;
  let vy = 0;
  for (let i = 0; i < s.n; i++) {
    const mi = s.m[i]!;
    M += mi;
    cx += mi * s.x[2 * i]!;
    cy += mi * s.x[2 * i + 1]!;
    vx += mi * s.v[2 * i]!;
    vy += mi * s.v[2 * i + 1]!;
  }
  cx /= M;
  cy /= M;
  vx /= M;
  vy /= M;
  const sp = Math.sqrt(M / r) * sense;
  const c = Math.cos(phase);
  const sn = Math.sin(phase);
  return makeSys(
    [...s.m, 0],
    [...s.x, cx + r * c, cy + r * sn],
    [...s.v, vx - sp * sn, vy + sp * c],
  );
}

function accel(s: NSys, x: Float64Array, xo: number, a: Float64Array, ao: number) {
  const { m, n } = s;
  for (let i = 0; i < 2 * n; i++) a[ao + i] = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (m[i] === 0 && m[j] === 0) continue;
      const dx = x[xo + 2 * j]! - x[xo + 2 * i]!;
      const dy = x[xo + 2 * j + 1]! - x[xo + 2 * i + 1]!;
      const r2 = dx * dx + dy * dy + (m[i] === 0 || m[j] === 0 ? 1e-4 : 0);
      const inv = 1 / (r2 * Math.sqrt(r2));
      a[ao + 2 * i] = a[ao + 2 * i]! + m[j]! * dx * inv;
      a[ao + 2 * i + 1] = a[ao + 2 * i + 1]! + m[j]! * dy * inv;
      a[ao + 2 * j] = a[ao + 2 * j]! - m[i]! * dx * inv;
      a[ao + 2 * j + 1] = a[ao + 2 * j + 1]! - m[i]! * dy * inv;
    }
  }
}

/** Smallest distance between two massive bodies, or between a planet and a massive body. */
export function rmin(s: NSys): number {
  let r = Infinity;
  for (let i = 0; i < s.n; i++)
    for (let j = i + 1; j < s.n; j++) {
      if (s.m[i] === 0 && s.m[j] === 0) continue;
      r = Math.min(r, Math.hypot(s.x[2 * j]! - s.x[2 * i]!, s.x[2 * j + 1]! - s.x[2 * i + 1]!));
    }
  return r;
}

// Scratch layout in s.k, blocks of d = 2n: a1 v1 a2 v2 a3 v3 a4 v4 xt
function rk4(s: NSys, h: number) {
  const { x, v, k } = s;
  const d = 2 * s.n;
  const [A1, V1, A2, V2, A3, V3, A4, V4, XT] = [
    0,
    d,
    2 * d,
    3 * d,
    4 * d,
    5 * d,
    6 * d,
    7 * d,
    8 * d,
  ];
  accel(s, x, 0, k, A1);
  for (let i = 0; i < d; i++) k[V1 + i] = v[i]!;
  for (let i = 0; i < d; i++) k[XT + i] = x[i]! + 0.5 * h * k[V1 + i]!;
  accel(s, k, XT, k, A2);
  for (let i = 0; i < d; i++) k[V2 + i] = v[i]! + 0.5 * h * k[A1 + i]!;
  for (let i = 0; i < d; i++) k[XT + i] = x[i]! + 0.5 * h * k[V2 + i]!;
  accel(s, k, XT, k, A3);
  for (let i = 0; i < d; i++) k[V3 + i] = v[i]! + 0.5 * h * k[A2 + i]!;
  for (let i = 0; i < d; i++) k[XT + i] = x[i]! + h * k[V3 + i]!;
  accel(s, k, XT, k, A4);
  for (let i = 0; i < d; i++) k[V4 + i] = v[i]! + h * k[A3 + i]!;
  for (let i = 0; i < d; i++) {
    x[i] = x[i]! + (h / 6) * (k[V1 + i]! + 2 * k[V2 + i]! + 2 * k[V3 + i]! + k[V4 + i]!);
    v[i] = v[i]! + (h / 6) * (k[A1 + i]! + 2 * k[A2 + i]! + 2 * k[A3 + i]! + k[A4 + i]!);
  }
  s.t += h;
}

/** Integrates `span` time units with RK4, the step shrinking as r_min^1.5 near close passes. */
export function advance(s: NSys, span: number, hmax = 2e-3) {
  const end = s.t + span;
  for (let n = 0; s.t < end - 1e-12 && n < 200000; n++) {
    const r = rmin(s);
    rk4(s, Math.min(end - s.t, hmax, 0.004 * r * Math.sqrt(r)));
  }
}

/** Energy of the massive bodies. */
export function energy(s: NSys): number {
  let e = 0;
  for (let i = 0; i < s.n; i++) e += 0.5 * s.m[i]! * (s.v[2 * i]! ** 2 + s.v[2 * i + 1]! ** 2);
  for (let i = 0; i < s.n; i++)
    for (let j = i + 1; j < s.n; j++)
      if (s.m[i] && s.m[j])
        e -=
          (s.m[i]! * s.m[j]!) /
          Math.hypot(s.x[2 * j]! - s.x[2 * i]!, s.x[2 * j + 1]! - s.x[2 * i + 1]!);
  return e;
}

/** Momentum-preserving nudge: pushes body a by (dvx, dvy) and body b by the opposite, scaled by mass. */
export function nudge(s: NSys, a: number, b: number, dvx: number, dvy: number) {
  const r = s.m[a]! / s.m[b]!;
  s.v[2 * a] = s.v[2 * a]! + dvx;
  s.v[2 * a + 1] = s.v[2 * a + 1]! + dvy;
  s.v[2 * b] = s.v[2 * b]! - dvx * r;
  s.v[2 * b + 1] = s.v[2 * b + 1]! - dvy * r;
}

/** Samples positions every `dt` for `span` time units: Float32Array of 2n floats per sample. */
export function sample(s: NSys, span: number, dt: number): Float32Array {
  const d = 2 * s.n;
  const count = Math.floor(span / dt + 1e-9) + 1;
  const out = new Float32Array(count * d);
  for (let i = 0; i < count; i++) {
    if (i > 0) advance(s, dt);
    for (let c = 0; c < d; c++) out[i * d + c] = s.x[c]!;
  }
  return out;
}

export interface Orbit {
  id: string;
  name: string;
  /** Who found it, for the caption. */
  credit: string;
  year: number;
  /** Where the initial conditions below were taken from. */
  source: string;
  url: string;
  m: readonly number[];
  x: readonly number[];
  v: readonly number[];
  /** Period in time units (G = 1). */
  T: number;
}

const EQ = [1, 1, 1] as const;

/** Šuvakov and Dmitrašinović, PRL 110, 114301 (2013), Table 1: x1 = (-1, 0), x2 = (1, 0), x3 = (0, 0),
 *  v1 = v2 = (p1, p2), v3 = -2 (p1, p2). */
function sd(id: string, name: string, p1: number, p2: number, T: number): Orbit {
  return {
    id,
    name,
    credit: "Šuvakov & Dmitrašinović",
    year: 2013,
    source: "Šuvakov & Dmitrašinović, Phys. Rev. Lett. 110, 114301 (2013), Table 1",
    url: "https://arxiv.org/abs/1303.0181",
    m: EQ,
    x: [-1, 0, 1, 0, 0, 0],
    v: [p1, p2, p1, p2, -2 * p1, -2 * p2],
    T,
  };
}

/** Broucke, Celest. Mech. 12, 439 (1975), initial conditions as listed in the Belgrade three-body gallery. */
function broucke(
  id: string,
  name: string,
  x: number[],
  vy: number[],
  T: number,
  galleryId: number,
): Orbit {
  return {
    id,
    name,
    credit: "Broucke",
    year: 1975,
    source: "Broucke, Celest. Mech. 12, 439 (1975); values from the Belgrade three-body gallery",
    url: `http://three-body.ipb.ac.rs/bsol.php?id=${galleryId}`,
    m: EQ,
    x: [x[0]!, 0, x[1]!, 0, x[2]!, 0],
    v: [0, vy[0]!, 0, vy[1]!, 0, vy[2]!],
    T,
  };
}

export const ORBITS = {
  figure8: {
    id: "figure8",
    name: "Figure-eight",
    credit: "Moore",
    year: 1993,
    source:
      "Moore, PRL 70, 3675 (1993); Chenciner & Montgomery, Ann. Math. 152, 881 (2000); values after Simó",
    url: "https://arxiv.org/abs/math/0011268",
    m: EQ,
    x: [-0.97000436, 0.24308753, 0.97000436, -0.24308753, 0, 0],
    v: [0.46620368, 0.43236573, 0.46620368, 0.43236573, -0.93240737, -0.86473146],
    T: 6.32591398,
  },
  butterfly1: sd("butterfly1", "Butterfly I", 0.30689, 0.12551, 6.2356),
  moth1: sd("moth1", "Moth I", 0.46444, 0.39606, 14.8939),
  yinyang1: sd("yinyang1", "Yin-yang I", 0.51394, 0.30474, 17.3284),
  goggles: sd("goggles", "Goggles", 0.0833, 0.12789, 10.4668),
  dragonfly: sd("dragonfly", "Dragonfly", 0.08058, 0.58884, 21.271),
  brouckeA7: broucke(
    "brouckeA7",
    "Broucke A7",
    [-0.1095519101, 1.6613533905, -1.5518014804],
    [0.9913358338, -0.1569959746, -0.8343398592],
    12.055859,
    6,
  ),
  brouckeR3: broucke(
    "brouckeR3",
    "Broucke R3",
    [0.8920281421, -0.6628498947, -0.2291782474],
    [0.9957939373, -1.6191613336, 0.6233673964],
    5.560814,
    18,
  ),
} satisfies Record<string, Orbit>;
