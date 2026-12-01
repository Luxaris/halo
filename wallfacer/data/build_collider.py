"""Offline builder for the collider lab's data table, wallfacer/data/collider_tables.json.

Not imported at runtime. Reproduce with (from the repo root):

    uv run --no-project --with pythia8mc==8.318.3 --with particle==1.1.1 --with scipy --with numpy \
        python wallfacer/data/build_collider.py

Tools and sources:
- QCD dijet background: Pythia 8 (pip package `pythia8mc`, version recorded in the table), HardQCD:all,
  parton level (no ISR/FSR/hadronisation, so the dijet mass is the hard-process mass), default PDF set
  (NNPDF2.3 QCD+QED LO), ATLAS dijet selection |y*| < 0.6 (ATLAS, arXiv:1703.09127). Generated in mHat
  slices at several beam energies, then fitted with the standard dijet function
  dsigma/dm = p0 (1 - x)^p1 / x^(p2 + p3 ln x), x = m/sqrt_s (CMS arXiv:1611.03568, ATLAS arXiv:1703.09127),
  once per beam energy and once globally with an extra (13 TeV/sqrt_s)^q factor.
- Resonance shapes: PDG masses and widths from the scikit-hep `particle` package (PDG data shipped with the
  package). The lab uses their width/mass ratios for counterfactual heavy resonances.
- Detector resolution: hadronic calorimeter resolution formulas of the Delphes default cards
  (cards/delphes_card_ATLAS.tcl, cards/delphes_card_CMS.tcl, github.com/delphes/delphes, master), copied below.
"""

from __future__ import annotations

import importlib.metadata as md
import json
from pathlib import Path

import numpy as np
import pythia8mc
from particle import Particle
from scipy.optimize import least_squares

OUT = Path(__file__).with_name("collider_tables.json")
SQRT_S_TEV = (5.0, 7.0, 9.0, 11.0, 13.0, 16.0, 20.0, 25.0, 30.0)
M_MIN_TEV = 0.4
X_MAX = 0.7
N_SLICES = 28
EVENTS_PER_SLICE = 20000
N_BINS = 60
YSTAR_MAX = 0.6  # ATLAS dijet selection, arXiv:1703.09127
MB_TO_FB = 1e12

# Delphes default cards, HCal ResolutionFormula, sigma(E) in GeV with E in GeV: sqrt(c^2 E^2 + s^2 E + n^2).
DELPHES = {
    "atlas_central": {
        "card": "delphes_card_ATLAS.tcl, HCal, abs(eta) <= 1.7",
        "constant": 0.0302,
        "stochastic": 0.5205,
        "noise": 1.59,
    },
    "cms_central": {
        "card": "delphes_card_CMS.tcl, HCal, abs(eta) <= 3.0",
        "constant": 0.050,
        "stochastic": 1.50,
        "noise": 0.0,
    },
    "atlas_endcap": {
        "card": "delphes_card_ATLAS.tcl, HCal, 1.7 < abs(eta) <= 3.2",
        "constant": 0.0500,
        "stochastic": 0.706,
        "noise": 0.0,
    },
}

PDG_NAMES = (
    "Z0",
    "W+",
    "K*(892)0",
    "rho(770)0",
    "f(2)(1270)",
    "a(2)(1320)+",
    "f(0)(980)",
    "K(2)*(1430)0",
    "Delta(1232)++",
    "omega(782)",
    "phi(1020)",
    "f(2)'(1525)",
    "rho(3)(1690)0",
    "K*(1410)0",
    "N(1440)+",
    "Lambda(1520)",
)


def generate(sqrt_s: float, seed: int) -> dict:
    py = pythia8mc.Pythia("", False)
    for line in (
        f"Beams:eCM = {sqrt_s * 1000:.1f}",
        "HardQCD:all = on",
        "PartonLevel:all = off",
        "HadronLevel:all = off",
        "Next:numberCount = 0",
        "Random:setSeed = on",
        f"Random:seed = {seed}",
    ):
        py.readString(line)
    edges_slice = np.geomspace(M_MIN_TEV, X_MAX * sqrt_s, N_SLICES + 1)
    edges = np.geomspace(M_MIN_TEV, X_MAX * sqrt_s, N_BINS + 1)
    total = np.zeros(N_BINS)
    var = np.zeros(N_BINS)
    for lo, hi in zip(edges_slice[:-1], edges_slice[1:], strict=True):
        for line in (
            f"PhaseSpace:mHatMin = {lo * 1000:.3f}",
            f"PhaseSpace:mHatMax = {hi * 1000:.3f}",
            f"PhaseSpace:pTHatMin = {0.4 * lo * 1000:.3f}",
        ):
            py.readString(line)
        py.init()
        masses = []
        for _ in range(EVENTS_PER_SLICE):
            if not py.next():
                continue
            a, b = py.process[5], py.process[6]
            if abs(a.y() - b.y()) / 2 < YSTAR_MAX:
                masses.append(py.infoPython().mHat() / 1000)
        sigma_fb = py.infoPython().sigmaGen() * MB_TO_FB
        w = sigma_fb / max(py.infoPython().nAccepted(), 1)
        h, _ = np.histogram(masses, edges)
        total += h * w
        var += h * w * w
    width = np.diff(edges)
    return {
        "sqrt_s": sqrt_s,
        "edges": edges.tolist(),
        "dsigma_dm": (total / width).tolist(),
        "err": (np.sqrt(var) / width).tolist(),
    }


def dijet(params, m, s, fix_p3: bool = False):
    """params = (ln p0, p1, p2, p3[, q]), or (ln p0, p1, p2, q) with p3 = 0 when fix_p3."""
    if fix_p3:
        p0, p1, p2, q = params
        p3 = 0.0
    else:
        p0, p1, p2, p3 = params[:4]
        q = params[4] if len(params) > 4 else 0.0
    x = m / s
    return np.exp(p0) * (13.0 / s) ** q * (1 - x) ** p1 / x ** (p2 + p3 * np.log(x))


def fit(tables, global_fit: bool, fix_p3: bool = False):
    m, s, y, e = [], [], [], []
    for t in tables:
        edges = np.array(t["edges"])
        c = np.sqrt(edges[:-1] * edges[1:])
        ok = np.array(t["err"]) > 0
        m.append(c[ok])
        s.append(np.full(ok.sum(), t["sqrt_s"]))
        y.append(np.array(t["dsigma_dm"])[ok])
        e.append(np.array(t["err"])[ok])
    m, s, y, e = (np.concatenate(v) for v in (m, s, y, e))
    rel = np.sqrt((e / y) ** 2 + 0.02**2)  # 2% floor for the finite slice statistics

    def resid(p):
        return (np.log(dijet(p, m, s, fix_p3)) - np.log(y)) / rel

    p_start = [0.0, 10.0, 4.0, 2.0] if fix_p3 else [0.0, 10.0, 4.0, 0.0] + ([2.0] if global_fit else [])
    r = least_squares(resid, p_start)
    chi2 = float(np.sum(r.fun**2))
    max_dev = float(np.max(np.abs(np.log(dijet(r.x, m, s, fix_p3)) - np.log(y))))
    return r.x.tolist(), chi2 / max(len(m) - len(p_start), 1), max_dev


def pdg_table():
    rows = []
    for name in PDG_NAMES:
        p = Particle.from_name(name)
        if p.mass and p.width:
            rows.append(
                {
                    "name": name,
                    "pdgid": int(p.pdgid),
                    "mass_MeV": float(p.mass),
                    "width_MeV": float(p.width),
                    "width_over_mass": float(p.width / p.mass),
                }
            )
    return rows


def main() -> None:
    tables = [generate(s, seed=1000 + i) for i, s in enumerate(SQRT_S_TEV)]
    per_energy = []
    for t in tables:
        params, chi2, dev = fit([t], global_fit=False)
        per_energy.append(
            {"sqrt_s": t["sqrt_s"], "params_lnp0_p1_p2_p3": params, "chi2_ndf": chi2, "max_log_dev": dev}
        )
    g_params, g_chi2, g_dev = fit(tables, global_fit=True)
    g3_params, g3_chi2, g3_dev = fit(tables, global_fit=True, fix_p3=True)
    out = {
        "meta": {
            "builder": "wallfacer/data/build_collider.py",
            "pythia8mc": md.version("pythia8mc"),
            "particle": md.version("particle"),
            "units": "sqrt_s and m in TeV, dsigma_dm in fb/TeV",
            "selection": f"parton-level HardQCD:all, |y*| < {YSTAR_MAX}",
            "events_per_slice": EVENTS_PER_SLICE,
            "dijet_form": "exp(lnp0) * (13/sqrt_s)**q * (1 - x)**p1 / x**(p2 + p3*log(x)), x = m/sqrt_s",
        },
        "qcd_dijet": tables,
        "fit_per_energy": per_energy,
        "fit_global": {"params_lnp0_p1_p2_p3_q": g_params, "chi2_ndf": g_chi2, "max_log_dev": g_dev},
        # The lab's closed-form law uses this one (p3 = 0): one fewer exponent for the agent to recover.
        "fit_global_p3_zero": {"params_lnp0_p1_p2_q": g3_params, "chi2_ndf": g3_chi2, "max_log_dev": g3_dev},
        "pdg_resonances": pdg_table(),
        "delphes_resolution": DELPHES,
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")  # noqa: T201
    print(json.dumps({k: out[k] for k in ("fit_global", "fit_global_p3_zero")}, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
