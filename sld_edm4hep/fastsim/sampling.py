"""Run an exported SLD Parnassus model (model directory from export.py) with onnxruntime and numpy only.

    model = Model(MODEL_DIR)
    particles, info = model.simulate(events, rng)       # events: list of dicts of generator-level final-state
                                                        # particles (pt, eta, phi, vx, vy, vz, class), vertices
                                                        # in mm relative to the interaction point

Two flows, each an ODE dx/dt = v(x, t) given by the exported network:
  event network     fm,   t 0 (noise) -> 1 (data): reco HT, multiplicity, met_x, met_y (scaled)
  particle network  rcfm, t 1 (noise) -> 0 (data): per reco particle (ptrel, eta, sin phi, cos phi, 3 slots, 5 classes)
Integrated with scipy.integrate.solve_ivp (default RK45, adaptive with error control over the whole batch; DOP853 for
reference solutions), or with a fixed-step Heun for comparison (method "heun", steps N). Padded reco slots get zero
velocity: the network's masks keep them from influencing real particles, and this keeps them out of the error control.
The training code samples with a DPM solver (event: PNDM) from its unlicensed sources, so solver settings are chosen
by convergence against a tight DOP853 reference (sld_edm4hep.fastsim.sampler_study) and validated against full sim."""
from pathlib import Path

import numpy as np
import yaml

from .features import decode_particles, particle_global, truth_inputs


DEFAULT = dict(method="RK45", rtol=1e-3, atol=1e-4, steps=None)


def integrate(v, x0, t0, t1, method="RK45", rtol=1e-3, atol=1e-4, steps=None):
    """x(t1) for dx/dt = v(x, t), x(t0) = x0, and the number of network evaluations."""
    if method == "heun":
        return heun(v, x0, t0, t1, steps), 2 * steps
    from scipy.integrate import solve_ivp
    shape = x0.shape

    def f(t, y):
        return v(y.reshape(shape).astype(np.float32), np.float32(t)).astype(np.float64).ravel()
    sol = solve_ivp(f, (t0, t1), x0.astype(np.float64).ravel(), method=method, rtol=rtol, atol=atol, t_eval=[t1])
    if not sol.success:
        raise RuntimeError(f"solve_ivp ({method}) failed: {sol.message}")
    return sol.y[:, -1].reshape(shape).astype(np.float32), int(sol.nfev)


def heun(v, x, t0, t1, steps):
    ts = np.linspace(t0, t1, steps + 1, dtype=np.float32)
    for a, b in zip(ts[:-1], ts[1:]):
        h = np.float32(b - a)
        d1 = v(x, a)
        d2 = v(x + h * d1, b)
        x = x + np.float32(0.5) * h * (d1 + d2)
    return x


class Model:
    def __init__(self, model_dir, threads=None, providers=("CPUExecutionProvider",)):
        import onnxruntime as ort
        self.dir = Path(model_dir)
        self.meta = yaml.safe_load((self.dir / "model.yaml").read_text())
        self.cfg = dict(var_transform=self.meta["var_transform"], max_particles=self.meta["max_particles"])
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.part = ort.InferenceSession(str(self.dir / self.meta["particle"]["onnx"]), so, providers=list(providers))
        self.evt = ort.InferenceSession(str(self.dir / self.meta["event"]["onnx"]), so, providers=list(providers))

    def simulate(self, events, rng, solver_event=None, solver_particle=None):
        """solver_*: dict(method, rtol, atol, steps) for integrate(); default RK45, rtol 1e-3, atol 1e-4."""
        se = {**DEFAULT, **(solver_event or {})}
        sp = {**DEFAULT, **(solver_particle or {})}
        truth, mask, g16, aux = truth_inputs(events, self.cfg)
        B, L = mask.shape
        tmask = mask.astype(np.float32)
        tb = lambda t: np.full(B, t, np.float32)  # noqa: E731

        def v_evt(x, t):
            return self.evt.run(None, {"x": x, "truth": aux["truth_evt"], "mask": tmask, "t": tb(t), "glob": g16})[0]
        x, nfe_e = integrate(v_evt, rng.standard_normal((B, 4)).astype(np.float32), 0.0, 1.0, **se)
        g20, n_pf, pf_ht = particle_global(g16, x, self.cfg)

        pmask = np.zeros((B, L, 2), bool)
        pmask[..., 0] = mask
        for i, k in enumerate(n_pf):
            pmask[i, :k, 1] = True

        live = pmask[..., 1:2].astype(np.float32)

        def v_part(fs, t):
            return self.part.run(None, {"fs": fs, "truth": truth, "mask": pmask, "t": tb(t), "glob": g20})[0] * live
        fs, nfe_p = integrate(v_part, rng.standard_normal((B, L, 12)).astype(np.float32), 1.0, 0.0, **sp)
        return decode_particles(fs, n_pf, pf_ht, self.cfg), dict(n_reco=n_pf, reco_ht=pf_ht, truth_ht=aux["ht"],
                                                                 solver_event=se, solver_particle=sp,
                                                                 nfe_event=nfe_e, nfe_particle=nfe_p)
