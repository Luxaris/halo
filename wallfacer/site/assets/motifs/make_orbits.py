"""Regenerate figure-eight-orbit.svg, chaotic-era-pythagorean.svg and starfield.svg (original motifs).

The orbits are real numerical integrations (scipy DOP853, rtol 1e-11) of Newtonian three-body problems, G = 1:
the figure-eight choreography (Chenciner and Montgomery 2000, initial conditions from Simo) and the Pythagorean
problem (Burrau 1913, masses 3, 4, 5 at rest). Run: python make_orbits.py
"""
import numpy as np
from scipy.integrate import solve_ivp
OUT = str(__import__("pathlib").Path(__file__).resolve().parent)

def rhs(m):
    m = np.asarray(m, float)
    def f(t, y):
        p = y[:6].reshape(3, 2); v = y[6:].reshape(3, 2); a = np.zeros_like(p)
        for i in range(3):
            for j in range(3):
                if i != j:
                    d = p[j] - p[i]; a[i] += m[j] * d / np.linalg.norm(d) ** 3
        return np.concatenate([v.ravel(), a.ravel()])
    return f

def run(m, p0, v0, T, n):
    y0 = np.concatenate([np.ravel(p0), np.ravel(v0)])
    s = solve_ivp(rhs(m), (0, T), y0, method="DOP853", rtol=1e-11, atol=1e-11, t_eval=np.linspace(0, T, n))
    return s.y[:6].T.reshape(-1, 3, 2)

def path(pts, sx, sy, ox, oy):
    return "M" + " L".join(f"{ox + sx * x:.1f},{oy - sy * y:.1f}" for x, y in pts)

# Figure-eight choreography (Chenciner and Montgomery 2000; initial conditions from Simo), G = m = 1, period 6.3259
p1 = np.array([0.97000436, -0.24308753]); v3 = np.array([-0.93240737, -0.86473146])
fe = run([1, 1, 1], [p1, -p1, [0, 0]], [-v3 / 2, -v3 / 2, v3], 6.3259, 600)
# Pythagorean (Burrau) problem: masses 3, 4, 5 at rest on a 3-4-5 triangle; chaotic, first 12 time units
py = run([3, 4, 5], [[1, 3], [-2, -1], [1, -1]], np.zeros((3, 2)), 12.0, 2400)

W, H = 640, 320
d = path(fe[:, 0], 280, 280, W / 2, H / 2)
dots = "".join(f'<circle cx="{W/2 + 280*x:.1f}" cy="{H/2 - 280*y:.1f}" r="{r}" fill="currentColor"/>'
               for (x, y), r in zip(fe[0], (7, 7, 7)))
open(f"{OUT}/figure-eight-orbit.svg", "w").write(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" fill="none" stroke="currentColor">'
    f'<title>Figure-eight three-body orbit (Chenciner and Montgomery), integrated numerically</title>'
    f'<path d="{d} Z" stroke-width="1" stroke-opacity="0.55"/>{dots}</svg>\n')

W2, H2 = 640, 640
cols = ("#C8553D", "#D9A441", "#5B7DB1")
paths = "".join(f'<path d="{path(py[:, k], 100, 100, W2/2, H2/2)}" stroke="{c}" stroke-width="0.9" stroke-opacity="0.8"/>'
                for k, c in enumerate(cols))
ends = "".join(f'<circle cx="{W2/2 + 100*x:.1f}" cy="{H2/2 - 100*y:.1f}" r="{r}" fill="{c}"/>'
               for (x, y), r, c in zip(py[-1], (4.2, 4.8, 5.4), cols))
open(f"{OUT}/chaotic-era-pythagorean.svg", "w").write(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W2} {H2}" fill="none">'
    f'<title>Pythagorean three-body problem (Burrau 1913), masses 3, 4, 5, first 12 time units, integrated numerically</title>'
    f'{paths}{ends}</svg>\n')

# Star field: seeded, original
rng = np.random.default_rng(20261210)
n = 260; xs = rng.uniform(0, 1600, n); ys = rng.uniform(0, 900, n)
rs = np.round(rng.choice([0.5, 0.7, 0.9, 1.2, 1.6], n, p=[.4, .3, .17, .1, .03]), 1); op = rng.uniform(.25, .9, n)
stars = "".join(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="{r}" fill-opacity="{o:.2f}"/>' for x, y, r, o in zip(xs, ys, rs, op))
open(f"{OUT}/starfield.svg", "w").write(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice">'
    f'<title>Star field (procedural, seed 20261210)</title><rect width="1600" height="900" fill="#0E1116"/>'
    f'<g fill="#E9E4D8">{stars}</g></svg>\n')
print("figure-eight closure error", np.abs(fe[-1] - fe[0]).max())
