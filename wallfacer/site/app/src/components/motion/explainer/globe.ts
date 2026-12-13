// Textured, lit planets for the explainer. Earth uses NASA's Blue Marble land map and cloud map (public domain,
// NASA Visible Earth, see README); Trisolaris uses the same renderer with an alien surface generated here from
// seeded noise (no Earth continents) and an emissive fault-line map that glows when the planet burns.
//
// Each frame the sphere is shaded per pixel into a small offscreen canvas (at most 512 px across) and drawn
// scaled into the scene: equirectangular texture lookup, a soft terminator from the light, specular glint on
// oceans, a rotating cloud layer and an atmosphere rim. Everything is deterministic in (time, size), so frames
// never flicker and the video export matches the page.

/** Where the texture files live (served from the app's public/ folder). */
// Stored at the 1024 x 512 the renderer samples (TW x TH below), as WebP.
export const GLOBE_TEXTURES = {
  earth: "./textures/earth-day.webp",
  clouds: "./textures/clouds.webp",
};

const TW = 1024;
const TH = 512;

interface Maps {
  /** RGBA; alpha holds the ocean mask (255 = water). */
  earth: Uint8ClampedArray;
  alien: Uint8ClampedArray;
  /** Cloud cover 0..255. */
  clouds: Uint8Array;
  /** Fault-line glow 0..1 and Trisolaris city lights 0..1. */
  cracks: Float32Array;
  cities: Float32Array;
}
let MAPS: Maps | null = null;
let LOADING: Promise<void> | null = null;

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

function pixels(img: HTMLImageElement) {
  const c = document.createElement("canvas");
  c.width = TW;
  c.height = TH;
  const g = c.getContext("2d", { willReadFrequently: true })!;
  g.drawImage(img, 0, 0, TW, TH);
  return g.getImageData(0, 0, TW, TH).data;
}

function loadImage(src: string) {
  return new Promise<HTMLImageElement>((res, rej) => {
    const im = new Image();
    im.decoding = "async";
    im.onload = () => res(im);
    im.onerror = () => rej(new Error(`texture ${src} failed to load`));
    im.src = src;
  });
}

// 3D value noise sampled on the unit sphere, so the alien map has no seam or pole pinch.
function makeNoise(seed: number) {
  const r = rng(seed);
  const P = new Uint8Array(512);
  const perm = Array.from({ length: 256 }, (_, i) => i);
  for (let i = 255; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [perm[i], perm[j]] = [perm[j]!, perm[i]!];
  }
  for (let i = 0; i < 512; i++) P[i] = perm[i & 255]!;
  const V = Float32Array.from({ length: 256 }, () => r());
  const h = (x: number, y: number, z: number) => V[P[P[P[x & 255]! + (y & 255)]! + (z & 255)]!]!;
  const f = (t: number) => t * t * (3 - 2 * t);
  return (x: number, y: number, z: number) => {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    const zi = Math.floor(z);
    const u = f(x - xi);
    const v = f(y - yi);
    const w = f(z - zi);
    const l = (a: number, b: number, t: number) => a + (b - a) * t;
    return l(
      l(l(h(xi, yi, zi), h(xi + 1, yi, zi), u), l(h(xi, yi + 1, zi), h(xi + 1, yi + 1, zi), u), v),
      l(
        l(h(xi, yi, zi + 1), h(xi + 1, yi, zi + 1), u),
        l(h(xi, yi + 1, zi + 1), h(xi + 1, yi + 1, zi + 1), u),
        v,
      ),
      w,
    );
  };
}

/** Trisolaris: violet-slate highlands, slate-teal lowlands, teal seas; plus seeded city lights and fault lines. */
function makeAlien() {
  const n = makeNoise(7);
  const alien = new Uint8ClampedArray(TW * TH * 4);
  const cities = new Float32Array(TW * TH);
  const cr = rng(19);
  for (let y = 0; y < TH; y++) {
    const lat = (0.5 - (y + 0.5) / TH) * Math.PI;
    for (let x = 0; x < TW; x++) {
      const lon = ((x + 0.5) / TW) * Math.PI * 2;
      const px = Math.cos(lat) * Math.sin(lon);
      const py = Math.sin(lat);
      const pz = Math.cos(lat) * Math.cos(lon);
      let e = 0;
      let amp = 0.5;
      let fr = 1.6;
      for (let o = 0; o < 5; o++) {
        e += amp * n(px * fr + 11, py * fr + 3, pz * fr + 7);
        amp *= 0.5;
        fr *= 2.1;
      }
      const detail = n(px * 24, py * 24, pz * 24);
      const i = y * TW + x;
      const land = e > 0.5;
      const polar = Math.abs(lat) > 1.25 + 0.1 * (detail - 0.5);
      let R: number, G: number, B: number;
      if (polar) {
        R = 214;
        G = 222;
        B = 236;
      } else if (land) {
        const k = Math.min(1, (e - 0.5) * 4);
        // Lowlands slate-teal, highlands violet-slate; blue always leads red so no tone reads warm.
        R = 64 + 62 * k + 14 * detail;
        G = 100 + 14 * k + 16 * detail;
        B = 116 + 60 * k + 18 * detail;
      } else {
        const k = Math.min(1, (0.5 - e) * 5);
        R = 18 + 20 * (1 - k);
        G = 70 + 50 * (1 - k);
        B = 104 + 40 * (1 - k);
      }
      alien[i * 4] = R;
      alien[i * 4 + 1] = G;
      alien[i * 4 + 2] = B;
      alien[i * 4 + 3] = land || polar ? 0 : 255;
      if (land && !polar && e < 0.62 && cr() < 0.012) cities[i] = 0.5 + 0.5 * cr();
    }
  }
  return { alien, cities };
}

/** Fault lines: seeded random walks in (lon, lat), rendered once into an equirectangular glow map. */
function makeCracks() {
  const c = document.createElement("canvas");
  c.width = TW;
  c.height = TH;
  const g = c.getContext("2d", { willReadFrequently: true })!;
  const r = rng(23);
  g.lineCap = "round";
  g.lineJoin = "round";
  const walks: [number, number][][] = [];
  for (let k = 0; k < 46; k++) {
    let x = r() * TW;
    let y = TH * (0.18 + 0.64 * r());
    let dir = r() * Math.PI * 2;
    const pts: [number, number][] = [[x, y]];
    const steps = 10 + Math.floor(r() * 14);
    for (let s = 0; s < steps; s++) {
      dir += (r() - 0.5) * 1.1;
      x += Math.cos(dir) * 9;
      y += Math.sin(dir) * 6;
      pts.push([x, y]);
    }
    walks.push(pts);
  }
  for (const [w, al] of [
    [5, 0.1],
    [2.4, 0.28],
    [1, 1],
  ] as const) {
    g.strokeStyle = `rgba(255,255,255,${al})`;
    g.lineWidth = w;
    for (const pts of walks)
      for (const off of [-TW, 0, TW]) {
        g.beginPath();
        pts.forEach(([x, y], i) => (i ? g.lineTo(x + off, y) : g.moveTo(x + off, y)));
        g.stroke();
      }
  }
  const d = g.getImageData(0, 0, TW, TH).data;
  const out = new Float32Array(TW * TH);
  for (let i = 0; i < out.length; i++) out[i] = d[i * 4]! / 255;
  return out;
}

/** Loads the textures once; resolves when the globes can be drawn. Safe to call repeatedly. */
export function globeReady(): Promise<void> {
  if (typeof window === "undefined") return Promise.resolve();
  LOADING ??= Promise.all([loadImage(GLOBE_TEXTURES.earth), loadImage(GLOBE_TEXTURES.clouds)]).then(
    ([e, c]) => {
      const earth = pixels(e);
      // Ocean mask from colour: Blue Marble water is dark and blue-dominant.
      for (let i = 0; i < TW * TH; i++) {
        const R = earth[i * 4]!;
        const G = earth[i * 4 + 1]!;
        const B = earth[i * 4 + 2]!;
        earth[i * 4 + 3] = B > R + 18 && B > G + 8 && R + G + B < 330 ? 255 : 0;
      }
      const cd = pixels(c);
      const clouds = new Uint8Array(TW * TH);
      for (let i = 0; i < clouds.length; i++) clouds[i] = cd[i * 4]!;
      const { alien, cities } = makeAlien();
      MAPS = { earth, alien, clouds, cracks: makeCracks(), cities };
    },
  );
  return LOADING;
}

interface Geo {
  n: number;
  idx: Int32Array;
  nx: Float32Array;
  ny: Float32Array;
  nz: Float32Array;
  u0: Float32Array;
  row: Int32Array;
  edge: Float32Array;
}
const GEO = new Map<string, Geo>();
/** Per-pixel sphere geometry for an n x n disc, with the pole tipped `tilt` radians towards the viewer. */
function geo(n: number, tilt: number): Geo {
  const key = `${n}:${tilt}`;
  const hit = GEO.get(key);
  if (hit) return hit;
  const ids: number[] = [];
  const nx: number[] = [];
  const ny: number[] = [];
  const nz: number[] = [];
  const u0: number[] = [];
  const row: number[] = [];
  const edge: number[] = [];
  const R = n / 2;
  const c = Math.cos(tilt);
  const s = Math.sin(tilt);
  for (let py = 0; py < n; py++)
    for (let px = 0; px < n; px++) {
      const x = (px + 0.5 - R) / R;
      const y = (py + 0.5 - R) / R;
      const d2 = x * x + y * y;
      if (d2 > 1 + 2 / R) continue;
      const z = Math.sqrt(Math.max(0, 1 - d2));
      // Screen normal (x right, y down, z to viewer) back to globe coordinates: undo the tilt about the x axis.
      const wy = -y * c + z * s;
      const wz = y * s + z * c;
      const lat = Math.asin(Math.max(-1, Math.min(1, wy)));
      const lon = Math.atan2(x, wz);
      ids.push(py * n + px);
      nx.push(x);
      ny.push(y);
      nz.push(z);
      u0.push(lon / (Math.PI * 2));
      row.push(Math.min(TH - 1, Math.max(0, Math.floor((0.5 - lat / Math.PI) * TH))) * TW);
      edge.push(Math.max(0, Math.min(1, (1 - Math.sqrt(d2)) * R + 0.5)));
    }
  const g = {
    n,
    idx: Int32Array.from(ids),
    nx: Float32Array.from(nx),
    ny: Float32Array.from(ny),
    nz: Float32Array.from(nz),
    u0: Float32Array.from(u0),
    row: Int32Array.from(row),
    edge: Float32Array.from(edge),
  };
  GEO.set(key, g);
  return g;
}

let OFF: HTMLCanvasElement | null = null;
let OFFG: CanvasRenderingContext2D | null = null;
let BUF: ImageData | null = null;

export interface GlobeLook {
  kind: "earth" | "trisolaris";
  /** Rotation in radians. */
  spin: number;
  /** Screen-space light direction (x right, y down) and how one-sided the light is (m, 0..1). */
  light: { x: number; y: number; z: number; m: number };
  /** Rim colour, 0..255 each. */
  atm: [number, number, number];
  heat?: number;
  scar?: number;
  life?: number;
}

/** Draws a lit, textured globe of radius r at (x, y). Returns false (and draws nothing) until the textures load. */
export function drawGlobe(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  r: number,
  a: number,
  o: GlobeLook,
) {
  if (!MAPS || a <= 0 || r < 1) return false;
  const scale = Math.hypot(ctx.getTransform().a, ctx.getTransform().b) || 1;
  const n = Math.max(16, Math.min(512, Math.ceil(2 * r * scale)));
  const G = geo(n, 0.32);
  if (!OFF) {
    OFF = document.createElement("canvas");
    OFFG = OFF.getContext("2d")!;
  }
  if (OFF.width < n || OFF.height < n) {
    OFF.width = Math.max(OFF.width, n);
    OFF.height = Math.max(OFF.height, n);
    BUF = null;
  }
  if (!BUF || BUF.width !== n) BUF = new ImageData(n, n);
  const out = BUF.data;
  out.fill(0);
  const M = MAPS;
  const tex = o.kind === "earth" ? M.earth : M.alien;
  const hot = Math.max(0, Math.min(1, o.heat ?? 0));
  const scar = (o.scar ?? 0) * (1 - hot);
  const life = o.life ?? 0;
  const L = o.light;
  const ll = Math.hypot(L.x, L.y, L.z) || 1;
  const lx = L.x / ll;
  const ly = L.y / ll;
  const lz = L.z / ll;
  // Half vector for the glint (viewer along +z).
  let hx = lx;
  let hy = ly;
  let hz = lz + 1;
  const hl = Math.hypot(hx, hy, hz) || 1;
  hx /= hl;
  hy /= hl;
  hz /= hl;
  const m = L.m;
  const uSpin = o.spin / (Math.PI * 2);
  const uCloud = (o.spin * 1.35) / (Math.PI * 2) + 0.21;
  const [ar, ag, ab] = o.atm;
  for (let k = 0; k < G.idx.length; k++) {
    const nx = G.nx[k]!;
    const ny = G.ny[k]!;
    const nz = G.nz[k]!;
    let u = G.u0[k]! + uSpin;
    u -= Math.floor(u);
    const ti = G.row[k]! + ((u * TW) | 0);
    let uc = G.u0[k]! + uCloud;
    uc -= Math.floor(uc);
    const ci = G.row[k]! + ((uc * TW) | 0);
    let R = tex[ti * 4]!;
    let Gc = tex[ti * 4 + 1]!;
    let B = tex[ti * 4 + 2]!;
    const ocean = tex[ti * 4 + 3]! / 255;
    // Soft terminator; with balanced light (m low) the disc is lit evenly instead.
    const d = nx * lx + ny * ly + nz * lz;
    const t0 = Math.max(0, Math.min(1, (d + 0.12) / 0.42));
    const lit = (0.55 + 0.45 * m) * (m * t0 * t0 * (3 - 2 * t0) + (1 - m) * 0.85) + 0.035;
    // Heat scorches the surface dark red-violet.
    if (hot > 0) {
      R = R + (60 - R) * hot * 0.8;
      Gc = Gc + (18 - Gc) * hot * 0.85;
      B = B + (48 - B) * hot * 0.8;
    }
    let cR = R * lit;
    let cG = Gc * lit;
    let cB = B * lit;
    // Ocean glint.
    const sp = nx * hx + ny * hy + nz * hz;
    if (sp > 0 && ocean > 0) {
      const g = Math.pow(sp, 60) * ocean * m * 210 * (1 - hot);
      cR += g;
      cG += g;
      cB += g * 0.95;
    }
    // Clouds, lit like the ground; thinned by heat.
    const cl =
      (M.clouds[ci]! / 255) * (o.kind === "earth" ? 1 : 0.75) * (1 - 0.85 * hot) * (1 - 0.4 * scar);
    if (cl > 0.02) {
      const ca = Math.min(1, cl * 1.15);
      const cw = 235 * lit;
      cR += (cw - cR) * ca;
      cG += (cw * 1.01 - cG) * ca;
      cB += (cw * 1.04 - cB) * ca;
    }
    if (o.kind === "trisolaris") {
      const e = M.cracks[ti]!;
      if (hot > 0 && e > 0) {
        const g = e * e * hot * 0.85;
        cR += g * 255;
        cG += g * (e > 0.85 ? 220 : 105);
        cB += g * 220;
      }
      if (scar > 0 && e > 0.5) {
        const g = (e - 0.5) * 2 * scar;
        cR += g * 40;
        cG += g * 30;
        cB += g * 70;
      }
      const city = M.cities[ti]!;
      if (city > 0 && life > 0) {
        const dark = Math.max(0, Math.min(1, (0.05 - d) * 4)) * m;
        const v = city * dark * life * 230;
        cR += v * 0.85;
        cG += v * 0.9;
        cB += v;
      }
      // The face turned to the suns glows when the planet burns.
      if (hot > 0) {
        const f = Math.max(0, d) ** 2 * hot;
        cR += 230 * f;
        cG += 95 * f;
        cB += 190 * f;
      }
    }
    // Atmosphere rim, brighter on the day side.
    const rim = (1 - nz) ** 3;
    const rl = rim * (0.25 + 0.75 * Math.max(0, d + 0.3)) * 0.9;
    cR += ar * rl;
    cG += ag * rl;
    cB += ab * rl;
    const p = G.idx[k]! * 4;
    out[p] = cR;
    out[p + 1] = cG;
    out[p + 2] = cB;
    out[p + 3] = 255 * G.edge[k]!;
  }
  // Clear the whole scratch canvas: a larger earlier globe would otherwise bleed in at the edges when scaled.
  OFFG!.clearRect(0, 0, OFF.width, OFF.height);
  OFFG!.putImageData(BUF, 0, 0);
  ctx.save();
  ctx.globalAlpha = a;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(OFF, 0, 0, n, n, x - r, y - r, 2 * r, 2 * r);
  ctx.restore();
  return true;
}
