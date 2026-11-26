"""Network inputs and outputs of the Parnassus SLD models, in numpy (no torch, no cms-flow-evt code).

Reproduces the evaluation-time preprocessing of cms-flow-evt's FastSimDataset (mode "eval") and the decoding of
its eval.py, checked against FastSimDataset on the SLD test events (sld_edm4hep.fastsim.check_features).

Truth particle features, per event, sorted by pt/HT descending and zero-padded to max_particles:
    [ptrel, eta, sin(phi'), cos(phi'), vx, vy, vz, one-hot class (5)]
    each variable standardised with the fixed (mean, std) of the model config; eta clamped to +-3, phi wrapped
    to (-pi, pi]; phi' = (phi - mean_phi), so sin/cos act on the raw angle up to the 0.002 mean; padded rows are 0
    except cos = 1 (sin/cos are taken after padding, as in training).
Event-network global vector (16): per-event (mean, std) of the raw ptrel, eta, phi, vx, vy, vz (unbiased std; 1, or
    0.1 for eta/phi, when undefined), then the standardised truth met_x, met_y, multiplicity, HT.
Particle-network global vector (20): the 12 per-event statistics, truth met_x, met_y, reco met_x, met_y (from the event
    network), truth multiplicity, truth HT, reco multiplicity, reco HT (the last two from the event network).
"met" is the vector sum of the particle pT (no minus sign), as in the training code."""
import numpy as np

from .upstream import STD_FLOOR

VARS = ("ptrel", "eta", "phi", "vx", "vy", "vz")
PT_MIN = 1e-3    # GeV: floor for decoded pt (flagged as pt_floored)
N_CLASS = 5


class Transform:
    def __init__(self, var_transform):
        self.p = {k: (float(v["mean"]), float(v["std"])) for k, v in var_transform.items()}

    def fwd(self, name, x):
        m, s = self.p[name]
        return ((np.asarray(x, np.float32) - np.float32(m)) / np.float32(s)).astype(np.float32)

    def inv(self, name, x):
        m, s = self.p[name]
        return (np.asarray(x, np.float32) * np.float32(s) + np.float32(m)).astype(np.float32)


def pad(events, max_particles):
    """events: list of dicts of 1-D arrays (pt, eta, phi, vx, vy, vz, class). Returns padded (N, L) arrays + mask.
    Events with >= max_particles particles keep their max_particles - 1 hardest (training drops them instead)."""
    n = len(events)
    out = {k: np.zeros((n, max_particles), np.float32) for k in ("pt", "eta", "phi", "vx", "vy", "vz")}
    out["class"] = np.zeros((n, max_particles), np.int64)
    mask = np.zeros((n, max_particles), bool)
    for i, ev in enumerate(events):
        pt = np.asarray(ev["pt"], np.float32)
        order = np.argsort(-pt, kind="stable")[: max_particles - 1]
        k = len(order)
        for key in out:
            out[key][i, :k] = np.asarray(ev[key])[order]
        mask[i, :k] = True
    return out, mask


def truth_inputs(events, cfg):
    """-> truth (N, L, 12) float32 (particle network), mask (N, L) bool, global_evt (N, 16) float32, aux dict:
    raw truth HT, multiplicity, met, and truth_evt (N, L, 11), the event-network version (phi not expanded)."""
    T = Transform(cfg["var_transform"])
    L = int(cfg["max_particles"])
    raw, mask = pad(events, L)
    m = mask.astype(np.float32)
    n = mask.sum(1)
    pt, phi_raw = raw["pt"], raw["phi"]
    ht = (pt * m).sum(1, dtype=np.float32)
    met_x = (pt * np.cos(phi_raw) * m).sum(1, dtype=np.float32)
    met_y = (pt * np.sin(phi_raw) * m).sum(1, dtype=np.float32)
    v = {"ptrel": pt / np.where(ht > 0, ht, 1)[:, None],
         "eta": np.clip(raw["eta"], -3, 3),
         "phi": np.arctan2(np.sin(phi_raw), np.cos(phi_raw)),
         "vx": raw["vx"], "vy": raw["vy"], "vz": raw["vz"]}
    stats = []
    m64 = m.astype(np.float64)
    for name in VARS:
        # float64 so that identical values (e.g. one common vertex) give exactly 0; the fallback rule with the
        # STD_FLOOR is the one the training applies (fastsim/upstream.py, patch 3)
        x = v[name].astype(np.float64)
        mean = (x * m64).sum(1) / np.maximum(n, 1)
        var = (((x - mean[:, None]) ** 2) * m64).sum(1) / np.maximum(n - 1, 1)
        mean, std = mean.astype(np.float32), np.sqrt(var).astype(np.float32)
        fallback = np.float32(0.1 if name in ("eta", "phi") else 1.0)
        std = np.where((n < 2) | (std < STD_FLOOR), fallback, std)
        stats += [mean, std]
    feats = [T.fwd(name, v[name]) * m for name in VARS]
    phi_s = feats[2]
    sin, cos = np.sin(phi_s * np.float32(1.814)), np.cos(phi_s * np.float32(1.814))   # after padding: cos(0) = 1
    onehot = np.eye(N_CLASS, dtype=np.float32)[raw["class"]] * m[..., None]
    truth = np.concatenate([feats[0][..., None], feats[1][..., None], sin[..., None], cos[..., None],
                            *(f[..., None] for f in feats[3:]), onehot], -1).astype(np.float32)
    g = np.stack(stats + [T.fwd("met_x", met_x), T.fwd("met_y", met_y), T.fwd("npart", n.astype(np.float32)),
                          T.fwd("ht", ht)], -1).astype(np.float32)
    # event network: same features with phi as one scaled column (no sin/cos), 11 columns, padded rows exactly 0
    truth_evt = np.concatenate([truth[..., :2], phi_s[..., None], truth[..., 4:]], -1).astype(np.float32)
    return truth, mask, g, dict(ht=ht, n=n, met_x=met_x, met_y=met_y, truth_evt=truth_evt)


def particle_global(g_evt, evt_out, cfg):
    """Event-network output (N, 4) = scaled [reco HT, reco multiplicity, reco met_x, met_y] -> (N, 20) global vector
    for the particle network, plus the decoded reco multiplicity and HT (same clean-up as eval.py)."""
    T = Transform(cfg["var_transform"])
    ht_s, npf, mx, my = (evt_out[:, i] for i in range(4))
    n_pf = np.rint(T.inv("npart", npf)).astype(np.int64)
    n_tr = np.rint(T.inv("npart", g_evt[:, 14])).astype(np.int64)
    bad_ht = ht_s < -T.p["ht"][0] / T.p["ht"][1]                     # negative HT
    ht_s = np.where(bad_ht, g_evt[:, 15], ht_s)                         # fall back to the truth HT
    n_pf = np.where((n_pf < 1) | (n_pf >= int(cfg["max_particles"])), n_tr, n_pf)
    g = np.concatenate([g_evt[:, :12], g_evt[:, 12:14], mx[:, None], my[:, None], g_evt[:, 14:16],
                        T.fwd("npart", n_pf.astype(np.float32))[:, None], ht_s[:, None]], -1).astype(np.float32)
    return g, n_pf, T.inv("ht", ht_s)


def decode_particles(fs, n_pf, pf_ht, cfg):
    """Particle-network output (N, L, 12) -> list of per-event dicts (pt, eta, phi, class, d0, z0, sigma_d0,
    pt_floored: pt < PT_MIN set to PT_MIN).
    The three vertex slots carry the encoded impact parameters of charged particles (encoding.py, model v3);
    for neutral particles (class > 2) d0, z0 and sigma_d0 are set to 0."""
    from .encoding import check_config, decode_reco
    check_config(cfg["var_transform"])
    T = Transform(cfg["var_transform"])
    phi = np.arctan2(fs[..., 2], fs[..., 3]) + np.float32(T.p["phi"][0])
    phi = np.arctan2(np.sin(phi), np.cos(phi))
    cls = fs[..., 7:7 + N_CLASS].argmax(-1)
    d0, z0, sd0 = decode_reco(T.inv("vx", fs[..., 4]), T.inv("vy", fs[..., 5]), T.inv("vz", fs[..., 6]))
    charged = cls <= 2
    pt = T.inv("ptrel", fs[..., 0]) * pf_ht[:, None]
    floored = pt < PT_MIN               # the flow's pt/HT is unconstrained; soft particles can come out <= 0
    cols = {"pt": np.where(floored, np.float32(PT_MIN), pt), "eta": T.inv("eta", fs[..., 1]), "phi": phi,
            "class": cls, "d0": np.where(charged, d0, 0), "z0": np.where(charged, z0, 0),
            "sigma_d0": np.where(charged, sd0, 0), "pt_floored": floored}
    return [{k: c[i, : n_pf[i]] for k, c in cols.items()} for i in range(len(n_pf))]
