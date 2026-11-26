"""Fast vs full SLD simulation on the same generator-level events (the held-out ntuple test sample).

    python -m sld_edm4hep.fastsim.validate --model MODEL_DIR --ntuple sld_mc_v3_test.root -o OUT_DIR [-n 2000]

Runs the exported model (sampling.Model, onnxruntime) on the truth particles of the ntuple events and compares with
their full-simulation reconstructed particles (pflow_*; d0, z0, sigma_d0 from pflow_d0/z0/sd0). Writes
OUT_DIR/summary.json and OUT_DIR/fig_*.png:
  multiplicity (all, charged, neutral) and reco HT; charged and neutral pt, eta;
  charged d0, z0, sigma_d0, |d0|/sigma_d0 by primary-quark flavour (uds, c, b);
  per-event number of tracks with |d0| < 3 mm and |d0|/sigma_d0 >= 3, and the rate of events with >= 3 of them, by
  flavour (the input of an SLD-style hemisphere b tag, here unsigned and per event)."""
import argparse
import json
from pathlib import Path

import numpy as np

from .sampling import Model

FL = {"uds": (1, 2, 3), "c": (4,), "b": (5,)}
D0_MAX = 3.0     # mm
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C_FULL, C_FAST = INK, "#2a78d6"


def load(path, n):
    import uproot
    t = uproot.open(path)["evt_tree"]
    keys = ["flav"] + ["truth_" + k for k in ("pt", "eta", "phi", "vx", "vy", "vz", "class", "charge")] + \
           ["pflow_" + k for k in ("pt", "eta", "phi", "class", "d0", "z0", "sd0")]
    a = t.arrays(keys, entry_stop=n or None)
    events = [{k: np.asarray(a["truth_" + k][i]) for k in ("pt", "eta", "phi", "vx", "vy", "vz", "class", "charge")}
              for i in range(len(a))]
    full = [{k: np.asarray(a["pflow_" + k][i]) for k in ("pt", "eta", "phi", "class", "d0", "z0", "sd0")}
            for i in range(len(a))]
    return events, full, np.asarray(a["flav"])


def flat(evs, key, sel=None):
    out = [e[key][sel(e)] if sel else e[key] for e in evs]
    return np.concatenate(out) if out else np.zeros(0)


def summary(evs, flav):
    ch = lambda e: e["class"] <= 2  # noqa: E731
    nu = lambda e: e["class"] > 2   # noqa: E731
    # SLD-style b-tag input: |d0| < 3 mm (removes V0 daughters and interactions) and |d0|/sigma >= 3
    n3 = np.array([np.sum((np.abs(e["d0"][ch(e)]) < D0_MAX) &
                          (np.abs(e["d0"][ch(e)]) / np.maximum(e["sd0"][ch(e)], 1e-9) >= 3)) for e in evs])
    out = dict(n_all=float(np.mean([len(e["pt"]) for e in evs])), n_charged=float(np.mean([ch(e).sum() for e in evs])),
               n_neutral=float(np.mean([nu(e).sum() for e in evs])), ht=float(np.mean([e["pt"].sum() for e in evs])),
               median_abs_d0_um=float(np.median(np.abs(flat(evs, "d0", ch))) * 1e3),
               median_sigma_d0_um=float(np.median(flat(evs, "sd0", ch)) * 1e3))
    for name, codes in FL.items():
        m = np.isin(flav, codes)
        out[f"n_sig3_mean_{name}"] = float(n3[m].mean())
        out[f"tag_rate_ge3_{name}"] = float((n3[m] >= 3).mean())
    return out, n3


def style(ax, xl, yl):
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.set_xlabel(xl, color=INK, fontsize=9)
    ax.set_ylabel(yl, color=INK, fontsize=9)


def figures(full, fast, flav, n3_full, n3_fast, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ch = lambda e: e["class"] <= 2  # noqa: E731
    nu = lambda e: e["class"] > 2   # noqa: E731
    panels = [
        ("charged multiplicity", lambda evs: np.array([ch(e).sum() for e in evs]), np.arange(-0.5, 45.5, 1), False),
        ("neutral multiplicity", lambda evs: np.array([nu(e).sum() for e in evs]), np.arange(-0.5, 120.5, 2), False),
        ("reco HT [GeV]", lambda evs: np.array([e["pt"].sum() for e in evs]), np.linspace(0, 120, 49), False),
        ("charged pt [GeV]", lambda evs: flat(evs, "pt", ch), np.linspace(0, 20, 41), True),
        ("neutral pt [GeV]", lambda evs: flat(evs, "pt", nu), np.linspace(0, 10, 41), True),
        ("charged eta", lambda evs: flat(evs, "eta", ch), np.linspace(-2.7, 2.7, 37), False),
        ("asinh(d0 / 20 um)", lambda evs: np.arcsinh(flat(evs, "d0", ch) / 0.02), np.linspace(-12, 12, 61), True),
        ("asinh(z0 / 20 um)", lambda evs: np.arcsinh(flat(evs, "z0", ch) / 0.02), np.linspace(-12, 12, 61), True),
        ("log10(sigma_d0 / mm)", lambda evs: np.log10(np.maximum(flat(evs, "sd0", ch), 1e-6)), np.linspace(-2.5, 1, 36), True),
    ]
    fig, axs = plt.subplots(3, 3, figsize=(13, 10), facecolor=SURF)
    for ax, (lab, f, bins, logy) in zip(axs.ravel(), panels):
        for evs, name, col, kw in ((full, "full sim", C_FULL, dict(histtype="step", lw=1.6)),
                                   (fast, "fast sim", C_FAST, dict(histtype="step", lw=1.6, ls="--"))):
            ax.hist(f(evs), bins=bins, density=True, color=col, label=name, **kw)
        if logy:
            ax.set_yscale("log")
        style(ax, lab, "density")
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_kinematics.png", dpi=130)
    plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURF)
    for name, codes in FL.items():
        m = np.isin(flav, codes)
        for n3, ls, tag in ((n3_full, "-", "full"), (n3_fast, "--", "fast")):
            h = np.bincount(np.minimum(n3[m], 10), minlength=11) / m.sum()
            axs[0].plot(np.arange(11), h, ls=ls, marker="o", ms=3, lw=1.4,
                        color={"uds": "#1baf7a", "c": "#eb6834", "b": "#2a78d6"}[name], label=f"{name} {tag}")
    style(axs[0], "tracks per event with |d0| < 3 mm, |d0|/sigma_d0 >= 3 (10 = 10+)", "fraction of events")
    axs[0].legend(frameon=False, fontsize=7, ncol=3)
    sig = lambda evs, codes: np.concatenate([np.abs(e["d0"][ch(e)]) / np.maximum(e["sd0"][ch(e)], 1e-9)  # noqa: E731
                                              for e, f in zip(evs, flav) if f in codes])
    for name, codes in (("uds", FL["uds"]), ("b", FL["b"])):
        col = {"uds": "#1baf7a", "b": "#2a78d6"}[name]
        axs[1].hist(np.log10(sig(full, codes) + 1e-3), bins=np.linspace(-3, 3, 61), density=True, histtype="step", color=col, lw=1.6, label=f"{name} full")
        axs[1].hist(np.log10(sig(fast, codes) + 1e-3), bins=np.linspace(-3, 3, 61), density=True, histtype="step", color=col, lw=1.6, ls="--", label=f"{name} fast")
    style(axs[1], "log10(|d0| / sigma_d0)", "density")
    axs[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_impact.png", dpi=130)
    plt.close(fig)


def solver(a):
    return dict(method=a.solver, rtol=a.rtol, atol=a.atol, steps=a.steps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ntuple", type=Path, required=True)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("-n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--solver", default="RK45", help="scipy solve_ivp method (RK45, DOP853, RK23) or heun")
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--atol", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=25, help="steps for --solver heun")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    events, full, flav = load(a.ntuple, a.n)
    model, rng = Model(a.model, threads=a.threads), np.random.default_rng(a.seed)
    fast = []
    for i in range(0, len(events), a.batch):
        parts, info = model.simulate(events[i:i + a.batch], rng, solver(a), solver(a))
        fast += [dict(pt=p["pt"], eta=p["eta"], phi=p["phi"], d0=p["d0"], z0=p["z0"], sd0=p["sigma_d0"], **{"class": p["class"]})
                 for p in parts]
        print(f"{len(fast)} / {len(events)}", flush=True)
    s_full, n3_full = summary(full, flav)
    s_fast, n3_fast = summary(fast, flav)
    res = dict(n_events=len(events), solver=solver(a), nfe_last_batch=dict(event=info["nfe_event"], particle=info["nfe_particle"]),
               model=str(a.model), full=s_full, fast=s_fast)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1))
    figures(full, fast, flav, n3_full, n3_fast, a.out)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
