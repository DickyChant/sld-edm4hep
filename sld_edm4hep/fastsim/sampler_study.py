"""ODE-solver convergence for an exported model: each solver against a tight DOP853 reference, same events and noise.

    python -m sld_edm4hep.fastsim.sampler_study --model MODEL_DIR --ntuple NTUPLE.root [-n 64] [-o study.json]

For each solver setting: network evaluations (event, particle), wall time, and the error against the reference:
  event stage     max |dx| of the 4 scaled outputs; fraction of events whose reco multiplicity changes
  particle stage  on events with the same multiplicity, RMS and max |dx| of the scaled particle features"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .features import particle_global, truth_inputs
from .sampling import Model, integrate

SETTINGS = [("DOP853", dict(method="DOP853", rtol=1e-6, atol=1e-6))] + \
           [(f"RK45 rtol={r:g}", dict(method="RK45", rtol=r, atol=r / 10)) for r in (1e-2, 1e-3, 1e-4)] + \
           [(f"DOP853 rtol={r:g}", dict(method="DOP853", rtol=r, atol=r / 10)) for r in (1e-3,)] + \
           [(f"heun {n}", dict(method="heun", steps=n)) for n in (8, 16, 32)]


def run(model, events, seed, s):
    rng = np.random.default_rng(seed)
    truth, mask, g16, aux = truth_inputs(events, model.cfg)
    B, L = mask.shape
    tb = lambda t: np.full(B, t, np.float32)  # noqa: E731
    v_evt = lambda x, t: model.evt.run(None, {"x": x, "truth": aux["truth_evt"], "mask": mask.astype(np.float32),  # noqa: E731
                                              "t": tb(t), "glob": g16})[0]
    t0 = time.time()
    x, nfe_e = integrate(v_evt, rng.standard_normal((B, 4)).astype(np.float32), 0.0, 1.0, **s)
    g20, n_pf, _ = particle_global(g16, x, model.cfg)
    pmask = np.zeros((B, L, 2), bool)
    pmask[..., 0] = mask
    for i, k in enumerate(n_pf):
        pmask[i, :k, 1] = True
    live = pmask[..., 1:2].astype(np.float32)
    v_part = lambda f, t: model.part.run(None, {"fs": f, "truth": truth, "mask": pmask, "t": tb(t), "glob": g20})[0] * live  # noqa: E731
    fs, nfe_p = integrate(v_part, rng.standard_normal((B, L, 12)).astype(np.float32), 1.0, 0.0, **s)
    return dict(x=x, n_pf=n_pf, fs=fs, pmask=pmask, nfe_e=nfe_e, nfe_p=nfe_p, sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ntuple", type=Path, required=True)
    ap.add_argument("-n", type=int, default=64)
    ap.add_argument("--threads", type=int)
    ap.add_argument("-o", "--out", type=Path)
    a = ap.parse_args()
    import uproot
    arr = uproot.open(a.ntuple)["evt_tree"].arrays(["truth_" + k for k in ("pt", "eta", "phi", "vx", "vy", "vz", "class")],
                                                   entry_stop=a.n)
    events = [{k: np.asarray(arr["truth_" + k][i]) for k in ("pt", "eta", "phi", "vx", "vy", "vz", "class")}
              for i in range(len(arr))]
    model = Model(a.model, threads=a.threads)
    ref = None
    rows = []
    for name, s in SETTINGS:
        r = run(model, events, 7, s)
        if ref is None:
            ref = r
        same = r["n_pf"] == ref["n_pf"]
        live = r["pmask"][same][..., 1]
        d = np.abs(r["fs"][same] - ref["fs"][same])[live] if live.any() else np.zeros(1)
        rows.append(dict(solver=name, nfe_event=r["nfe_e"], nfe_particle=r["nfe_p"], seconds=round(r["sec"], 2),
                         event_max_dx=float(np.abs(r["x"] - ref["x"]).max()),
                         frac_multiplicity_changed=float((~same).mean()),
                         particle_rms_dx=float(np.sqrt((d ** 2).mean())), particle_max_dx=float(d.max())))
        print(json.dumps(rows[-1]), flush=True)
    if a.out:
        a.out.write_text(json.dumps(dict(model=str(a.model), n_events=len(events), reference="DOP853 rtol=atol=1e-6",
                                         rows=rows), indent=1))


if __name__ == "__main__":
    main()
