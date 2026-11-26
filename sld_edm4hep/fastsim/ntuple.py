"""SLD simulation in EDM4hep -> Parnassus training ntuple (`evt_tree`, the format read by cms-flow-evt).

build   one ntuple per input file:
            python -m sld_edm4hep.fastsim.ntuple build IN.edm4hep.root [...] -o OUT.root
merge   concatenate, shuffle with a fixed seed, split off a test sample:
            python -m sld_edm4hep.fastsim.ntuple merge PART.root [...] --train TRAIN.root --test TEST.root --n-test N

Truth   MCParticles with generatorStatus 1 (generator final state: K0S, Lambda, Sigma, Xi are final, as in
        Parnassus' c*tau > 10 mm convention), neutrinos removed, |eta| <= 2.7.
        Vertex: the production vertex in mm (--truth-vertex production, default) or 0 (--truth-vertex zero,
        as in arXiv:2609.25061, which had only the MCPART termination points).
        Frame (--vertex-frame ip, default): all vertices relative to the generated interaction point (event
        parameter mc_ip_mm; SLC luminous region at z = -5.3 +- 0.7 mm). Prompt particles (83 %) then sit at exactly
        (0, 0, 0), as in generator-level input (MadGraph/Pythia put the interaction at the origin), and the model does
        not learn the SLC beam-spot position. --vertex-frame detector keeps the SLD detector coordinates.
        Class (cms-flow-evt convention): 1 e, 2 mu, 4 photon, else 0 if charged, 3 if neutral.
Reco    ReconstructedParticles with |eta| <= 2.7. Class: 0 if charged, 3 if neutral (the two SLD classes of
        arXiv:2609.25061). Vertex slots of charged particles (--reco-vertex impact, default; see encoding.py):
        encoded (d0, z0, sigma_d0) of the linked track, helix extrapolated to the generated interaction point; the raw
        values in mm are stored as pflow_d0, pflow_z0, pflow_sd0. --reco-vertex refpoint: the track's referencePoint
        (closest approach to the beam spot) in the --vertex-frame instead (v2). Neutral particles: 0.
Events  all events except those with reco HT >= 200 GeV (mis-measured tracks; same cut as the paper).
Extra   truth_charge, truth_pdg, pflow_charge, flav (|primary quark PDG|), ip_x/y/z (mm), src_file, src_entry. The trainer
        reads only the variables named in its config, so these are free; the charges allow a charge-aware
        class scheme later without rebuilding.

Lengths in mm, momenta in GeV (EDM4hep units). Needs uproot, awkward, numpy."""
import argparse
import hashlib
import json
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

from .encoding import encode_reco, helix_impact

ETA_MAX, HT_MAX = 2.7, 200.0
MC, RP = "MCParticles/MCParticles.", "ReconstructedParticles/ReconstructedParticles."
MC_BR = [MC + b for b in ("PDG", "generatorStatus", "charge", "momentum.x", "momentum.y",
                          "momentum.z", "vertex.x", "vertex.y", "vertex.z")]
RP_BR = [RP + b for b in ("charge", "momentum.x", "momentum.y", "momentum.z",
                          "referencePoint.x", "referencePoint.y", "referencePoint.z")]
EV_BR = ["EventHeader/EventHeader.eventNumber", "GPIntKeys", "GPIntValues", "GPDoubleKeys", "GPDoubleValues"]
TS = "_ChargedTracks_trackStates/_ChargedTracks_trackStates."
TRK_BR = [RP + "tracks_begin", RP + "tracks_end", "_ReconstructedParticles_tracks/_ReconstructedParticles_tracks.index",
          "ChargedTracks/ChargedTracks.trackStates_begin"] + \
         [TS + b for b in ("phi", "omega", "tanLambda", "referencePoint.x", "referencePoint.y", "referencePoint.z",
                           "covMatrix.values[21]")]
PFLOW_EXTRA = ("d0", "z0", "sd0")
FIELDS = ("pt", "eta", "phi", "vx", "vy", "vz", "class", "charge")


def kinematics(px, py, pz):
    pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)


def int_param(keys, values, name):
    """One integer event parameter per event from the podio GP{Int}Keys/Values columns (0 if absent)."""
    out = np.zeros(len(keys), np.int64)
    for i, (k, v) in enumerate(zip(keys, values)):
        k = list(k)
        if name in k and len(v[k.index(name)]):
            out[i] = v[k.index(name)][0]
    return out


def ip_of(a):
    """(n, 3) generated interaction point in mm (event parameter mc_ip_mm)."""
    out = np.zeros((len(a), 3))
    for i, (k, v) in enumerate(zip(a["GPDoubleKeys"], a["GPDoubleValues"])):
        k = list(k)
        if "mc_ip_mm" in k:
            out[i] = np.asarray(v[k.index("mc_ip_mm")])[:3]
    return out


def truth_record(a, vertex, ip):
    pdg, q = a[MC + "PDG"], a[MC + "charge"]
    pt, eta, phi = kinematics(a[MC + "momentum.x"], a[MC + "momentum.y"], a[MC + "momentum.z"])
    apdg = abs(pdg)
    keep = ((a[MC + "generatorStatus"] == 1) & (apdg != 12) & (apdg != 14) & (apdg != 16)
            & (pt > 0) & (abs(eta) <= ETA_MAX))
    cls = ak.where(q != 0, 0, 3)
    cls = ak.where(apdg == 11, 1, ak.where(apdg == 13, 2, ak.where(pdg == 22, 4, cls)))
    v = {c: a[MC + f"vertex.{c[1]}"] - ip[:, i] for i, c in enumerate(("vx", "vy", "vz"))}
    if vertex == "zero":
        v = {c: x * 0 for c, x in v.items()}
    rec = dict(pt=pt, eta=eta, phi=phi, **v, **{"class": cls, "charge": q, "pdg": pdg})
    if MC + "mass" in a.fields:                      # read by the fast-sim reader for its MCParticles output only
        rec["mass"] = a[MC + "mass"]
    return {k: x[keep] for k, x in rec.items()}


def _offsets(jagged):
    n = ak.to_numpy(ak.num(jagged))
    return np.concatenate([[0], np.cumsum(n)[:-1]]).astype(np.int64), n


def reco_track_impact(a, ip):
    """Per reconstructed particle: (d0, z0, sigma_d0) in mm of its linked track relative to ip (n, 3), and whether it
    has a track. Follows RP.tracks -> _ReconstructedParticles_tracks.index -> ChargedTracks.trackStates_begin -> the
    track state, with global (flattened) indices so that it is vectorised over the chunk."""
    off_rel, _ = _offsets(a["_ReconstructedParticles_tracks/_ReconstructedParticles_tracks.index"])
    off_trk, _ = _offsets(a["ChargedTracks/ChargedTracks.trackStates_begin"])
    off_ts, _ = _offsets(a[TS + "phi"])
    _, nrp = _offsets(a[RP + "tracks_begin"])
    ev = np.repeat(np.arange(len(a)), nrp)
    tb = ak.to_numpy(ak.flatten(a[RP + "tracks_begin"])).astype(np.int64)
    has = ak.to_numpy(ak.flatten(a[RP + "tracks_end"])).astype(np.int64) > tb
    rel = ak.to_numpy(ak.flatten(a["_ReconstructedParticles_tracks/_ReconstructedParticles_tracks.index"])).astype(np.int64)
    sb = ak.to_numpy(ak.flatten(a["ChargedTracks/ChargedTracks.trackStates_begin"])).astype(np.int64)
    d0 = np.full(len(ev), np.nan)
    z0 = np.full(len(ev), np.nan)
    sd0 = np.full(len(ev), np.nan)
    if has.any():
        g_rel = off_rel[ev[has]] + tb[has]
        g_trk = off_trk[ev[has]] + rel[g_rel]
        g_ts = off_ts[ev[has]] + sb[g_trk]
        f = {k: ak.to_numpy(ak.flatten(a[TS + k])) for k in ("phi", "omega", "tanLambda", "referencePoint.x",
                                                              "referencePoint.y", "referencePoint.z")}
        cov0 = ak.to_numpy(ak.flatten(a[TS + "covMatrix.values[21]"]))[:, 0]
        e = ev[has]
        d0[has], z0[has] = helix_impact(f["referencePoint.x"][g_ts], f["referencePoint.y"][g_ts],
                                        f["referencePoint.z"][g_ts], f["phi"][g_ts], f["omega"][g_ts],
                                        f["tanLambda"][g_ts], ip[e, 0], ip[e, 1], ip[e, 2])
        sd0[has] = np.sqrt(cov0[g_ts])
    un = lambda x: ak.unflatten(x, nrp)  # noqa: E731
    return un(d0), un(z0), un(sd0), un(has)


def reco_record(a, ip, mode, ip_true):
    q = a[RP + "charge"]
    pt, eta, phi = kinematics(a[RP + "momentum.x"], a[RP + "momentum.y"], a[RP + "momentum.z"])
    keep = (pt > 0) & (abs(eta) <= ETA_MAX)
    ch = q != 0
    d0, z0, sd0, has = reco_track_impact(a, ip_true)
    if mode == "impact":
        ok = ch & has & (sd0 > 0)
        ex, ey, ez = encode_reco(ak.where(ok, d0, 0.0), ak.where(ok, z0, 0.0), ak.where(ok, sd0, 1.0))
        v = {"vx": ak.where(ok, ex, 0.0), "vy": ak.where(ok, ey, 0.0), "vz": ak.where(ok, ez, 0.0)}
    else:
        v = {c: ak.where(ch, a[RP + f"referencePoint.{c[1]}"] - ip[:, i], 0.0) for i, c in enumerate(("vx", "vy", "vz"))}
    rec = dict(pt=pt, eta=eta, phi=phi, **v, **{"class": ak.where(ch, 0, 3), "charge": q},
               d0=ak.where(ch & has, d0, 0.0), z0=ak.where(ch & has, z0, 0.0), sd0=ak.where(ch & has, sd0, 0.0))
    n_bad = int(ak.sum(ch & keep & ~(has & (sd0 > 0))))
    return {k: x[keep] for k, x in rec.items()}, n_bad


def to_tree(truth, reco, extra):
    """float32 columns; class as int64 (the trainer one-hot encodes it, which needs a LongTensor), pdg int32."""
    typ = {"class": np.int64, "pdg": np.int32}
    cast = lambda k, x: ak.values_astype(x, typ.get(k, np.float32))  # noqa: E731
    return dict(**extra,
                truth=ak.zip({k: cast(k, truth[k]) for k in FIELDS + ("pdg",)}),
                pflow=ak.zip({k: cast(k, reco[k]) for k in FIELDS + PFLOW_EXTRA}))


def write(out, tree, first):
    """TTree (not RNTuple, the uproot >= 5.7 default) with flat names: truth_pt ... and counters ntruth, npflow."""
    if first:
        out.mktree("evt_tree", tree, field_name=lambda outer, inner: f"{outer}_{inner}",
                   counter_name=lambda counted: f"n{counted}")
    else:
        out["evt_tree"].extend(tree)


def build(args):
    out = uproot.recreate(args.output)
    meta = dict(inputs=[], truth_vertex=args.truth_vertex, vertex_frame=args.vertex_frame, reco_vertex=args.reco_vertex,
                eta_max=ETA_MAX, ht_max=HT_MAX, n_read=0, n_written=0, n_ht_cut=0, n_charged_without_track=0)
    first = True
    for fi, path in enumerate(args.inputs):
        meta["inputs"].append(dict(path=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest()))
        start = 0
        for a in uproot.iterate(f"{path}:events", MC_BR + RP_BR + EV_BR + TRK_BR, step_size=args.step):
            n = len(a)
            ip = ip_of(a)
            ip_frame = ip if args.vertex_frame == "ip" else np.zeros_like(ip)
            truth = truth_record(a, args.truth_vertex, ip_frame)
            reco, n_bad = reco_record(a, ip_frame, args.reco_vertex, ip)
            meta["n_charged_without_track"] += n_bad
            ok = ak.to_numpy(ak.sum(reco["pt"], axis=1)) < HT_MAX
            extra = dict(eventNumber=fi * 10_000_000 + start + np.arange(n),
                         src_file=np.full(n, fi, np.int32), src_entry=start + np.arange(n, dtype=np.int64),
                         flav=abs(int_param(a["GPIntKeys"], a["GPIntValues"], "mc_primary_quark_pdg")),
                         ip_x=ip[:, 0].astype(np.float32), ip_y=ip[:, 1].astype(np.float32),
                         ip_z=ip[:, 2].astype(np.float32))
            tree = to_tree({k: v[ok] for k, v in truth.items()}, {k: v[ok] for k, v in reco.items()},
                           {k: v[ok] for k, v in extra.items()})
            write(out, tree, first)
            first = False
            meta["n_read"] += n
            meta["n_written"] += int(ok.sum())
            meta["n_ht_cut"] += int((~ok).sum())
            start += n
        print(f"{path}: {start} events", flush=True)
    Path(str(args.output) + ".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "inputs"}))


def merge(args):
    parts = [uproot.open(p)["evt_tree"].arrays() for p in args.parts]
    allev = ak.concatenate(parts)
    perm = np.random.default_rng(args.seed).permutation(len(allev))
    test, train = allev[perm[: args.n_test]], allev[perm[args.n_test:]]
    for path, arr in ((args.test, test), (args.train, train)):
        with uproot.recreate(path) as f:
            for i0 in range(0, len(arr), 20_000):
                c = arr[i0:i0 + 20_000]
                write(f, {"eventNumber": c["eventNumber"], "src_file": c["src_file"],
                          "src_entry": c["src_entry"], "flav": c["flav"],
                          "ip_x": c["ip_x"], "ip_y": c["ip_y"], "ip_z": c["ip_z"],
                          "truth": ak.zip({k[6:]: c[k] for k in c.fields if k.startswith("truth_")}),
                          "pflow": ak.zip({k[6:]: c[k] for k in c.fields if k.startswith("pflow_")})},
                      i0 == 0)
    meta = dict(parts=[str(p) for p in args.parts], seed=args.seed, n_train=len(train), n_test=len(test))
    Path(str(args.train) + ".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("inputs", nargs="+", type=Path)
    b.add_argument("-o", "--output", type=Path, required=True)
    b.add_argument("--truth-vertex", choices=("production", "zero"), default="production")
    b.add_argument("--vertex-frame", choices=("ip", "detector"), default="ip")
    b.add_argument("--reco-vertex", choices=("impact", "refpoint"), default="impact")
    b.add_argument("--step", type=int, default=5000, help="events per chunk")
    m = sub.add_parser("merge")
    m.add_argument("parts", nargs="+", type=Path)
    m.add_argument("--train", type=Path, required=True)
    m.add_argument("--test", type=Path, required=True)
    m.add_argument("--n-test", type=int, default=10_000)
    m.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    build(a) if a.cmd == "build" else merge(a)


if __name__ == "__main__":
    main()
