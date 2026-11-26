"""Check features.truth_inputs against cms-flow-evt's FastSimDataset (mode "eval") on ntuple events.

    python -m sld_edm4hep.fastsim.check_features --code CHECKOUT -c CONFIG NTUPLE.root [-n 500]

Needs torch + the cms-flow-evt checkout (development check only; the toolkit itself does not)."""
import argparse
from pathlib import Path

import numpy as np
import uproot
import yaml

from .features import truth_inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ntuple", type=Path)
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument("-n", type=int, default=500)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    from .upstream import apply
    apply(a.code)                           # the training-time patches, incl. the per-event std floor
    from utils.datasetloader import FastSimDataset
    ds = FastSimDataset(str(a.ntuple), cfg, reduce_ds=a.n, entry_start=0, mode="eval")
    ref = [ds[i] for i in range(len(ds))]
    r_truth = np.stack([np.asarray(x[0]) for x in ref])
    r_mask = np.stack([np.asarray(x[1]) for x in ref]).astype(bool)
    r_glob = np.stack([np.asarray(x[2]) for x in ref])
    r_truth = np.concatenate([r_truth[..., :2], np.sin(r_truth[..., 2:3] * np.float32(1.814)),
                              np.cos(r_truth[..., 2:3] * np.float32(1.814)), r_truth[..., 3:]], -1)

    arr = uproot.open(a.ntuple)["evt_tree"].arrays(
        ["truth_" + k for k in ("pt", "eta", "phi", "vx", "vy", "vz", "class")], entry_stop=a.n)
    events = [{k: np.asarray(arr["truth_" + k][i]) for k in ("pt", "eta", "phi", "vx", "vy", "vz", "class")}
              for i in range(len(arr))]
    events = [e for e in events if len(e["pt"]) < int(cfg["max_particles"])]   # FastSimDataset drops the rest
    truth, mask, glob, _ = truth_inputs(events, cfg)
    print(f"events: ours {len(events)}, FastSimDataset {len(ref)}")
    print("mask identical:", bool((mask == r_mask).all()))
    names = ["ptrel", "eta", "sin", "cos", "vx", "vy", "vz"] + [f"class{i}" for i in range(5)]
    for j, nm in enumerate(names):
        d = np.abs(truth[..., j] - r_truth[..., j])[mask]
        print(f"  {nm:7s} max|diff| {d.max():.2e}")
    gd = np.abs(glob - r_glob).max(0)
    print("  global (16) max|diff| per column:", " ".join(f"{x:.1e}" for x in gd))
    worst = max(np.abs(truth - r_truth)[mask].max(), gd.max())
    print("PASS" if worst < 1e-4 and (mask == r_mask).all() else f"FAIL (worst {worst:.2e})")


if __name__ == "__main__":
    main()
