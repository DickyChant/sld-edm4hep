"""SLD fast simulation: generator-level events -> exported Parnassus SLD model -> SLD-like EDM4hep.

    scripts/run_key4hep.sh python -m sld_edm4hep.fastsim.simulate --model MODEL_DIR -i INPUT -o OUT.edm4hep.root \\
        [-n N] [--batch 128] [--solver RK45 --rtol 1e-3 --atol 1e-4] [--seed 1] [--threads 8] [--pol P] [--ecm E]

Runs in the Key4hep stack (podio, edm4hep, onnxruntime, pyhepmc, uproot); torch is not needed.

Input   EDM4hep (*.root): MCParticles with generatorStatus 1; interaction point from the event parameter mc_ip_mm if
        present (SLD simulation), else the origin. HepMC3 (*.hepmc, *.hepmc3): particles with status 1, interaction
        point = position of the first vertex. Stable-particle convention: the model was trained with SLD's generator
        final state, in which K0S, Lambda, Sigma, Xi, Omega are final (Pythia: ParticleDecays:limitTau0 = on,
        tau0Max = 10). Model input: no neutrinos, |eta| <= 2.7, vertices relative to the interaction point.
Output  per event (collection names as in the SLD data conversion):
        MCParticles                   the model's generator-level input (absolute vertices)
        ReconstructedParticles        simulated particles: momentum from (pt, eta, phi), energy = |p|, mass 0 (SLD
                                      convention), charge (see below), referencePoint = point of closest approach
        ChargedTracks                 one Track per charged particle, TrackState AtIP: D0 = d0, Z0 = z0, phi, omega,
                                      tanLambda, referencePoint = interaction point, covMatrix[0] = sigma_d0^2
        ChargedTracksImpact2D         |d0| in mm (float UserData, the corrected sld-edm4hep >= 0.1.2 meaning)
        ChargedTracksImpact2DSignificance  |d0| / sigma_d0
        ReconstructedParticlesFastSimClass  model class (0 charged, 3 neutral)
        parameters: ecm, pol, mc_ip_mm, mc_primary_quark_pdg (if the input has it), fastsim_reco_ht,
        fastsim_n_pt_floored (particles whose sampled pt was < 1 MeV and was set to 1 MeV)
        and a "metadata" frame with the model provenance, sampler settings, seed and input file.
Charge  the v3 model has no charge sign: each charged particle takes the charge of the nearest (eta-phi) charged
        generator-level particle (random sign if there is none). A charge-aware model is planned."""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from .ntuple import MC, int_param, ip_of, truth_record
from .sampling import Model

B_FIELD = 0.6                     # T, SLD
OMEGA_PER_INVPT = 2.99792458e-4 * B_FIELD
MC_READ = [MC + b for b in ("PDG", "generatorStatus", "charge", "mass", "momentum.x", "momentum.y", "momentum.z",
                            "vertex.x", "vertex.y", "vertex.z")] + ["GPIntKeys", "GPIntValues", "GPDoubleKeys",
                                                                    "GPDoubleValues"]


def double_param(keys, values, name, default=np.nan):
    out = np.full(len(keys), default, float)
    for i, (k, v) in enumerate(zip(keys, values)):
        k = list(k)
        if name in k and len(v[k.index(name)]):
            out[i] = v[k.index(name)][0]
    return out


def read_edm4hep(path, n_max, chunk):
    import uproot
    done = 0
    for a in uproot.iterate(f"{path}:events", MC_READ, step_size=chunk):
        has_ip = any("mc_ip_mm" in list(k) for k in a["GPDoubleKeys"])
        ip = ip_of(a) if has_ip else np.zeros((len(a), 3))
        tr = truth_record(a, "production", ip)
        flav = np.abs(int_param(a["GPIntKeys"], a["GPIntValues"], "mc_primary_quark_pdg"))
        pol = double_param(a["GPDoubleKeys"], a["GPDoubleValues"], "pol")
        out = []
        for i in range(len(a)):
            ev = {k: np.asarray(tr[k][i]) for k in tr}
            ev.update(ip=ip[i], flav=int(flav[i]), pol=float(pol[i]))
            out.append(ev)
            done += 1
            if n_max and done >= n_max:
                yield out
                return
        yield out


def read_hepmc(path, n_max, chunk):
    import pyhepmc
    import ROOT
    db = ROOT.TDatabasePDG.Instance()
    charge = {}

    def q(pid):
        if pid not in charge:
            p = db.GetParticle(int(pid))
            charge[pid] = p.Charge() / 3.0 if p else 0.0
        return charge[pid]
    out, done = [], 0
    with pyhepmc.open(str(path)) as f:
        for ev in f:
            to_mm = 10.0 if ev.length_unit == pyhepmc.Units.CM else 1.0
            to_gev = 1e-3 if ev.momentum_unit == pyhepmc.Units.MEV else 1.0
            ip = np.array([ev.vertices[0].position.x, ev.vertices[0].position.y, ev.vertices[0].position.z]) * to_mm \
                if len(ev.vertices) else np.zeros(3)
            rows = []
            for p in ev.particles:
                if p.status != 1 or abs(p.pid) in (12, 14, 16):
                    continue
                m = p.momentum
                px, py, pz = m.px * to_gev, m.py * to_gev, m.pz * to_gev
                pt = np.hypot(px, py)
                if pt <= 0:
                    continue
                eta = np.arcsinh(pz / pt)
                if abs(eta) > 2.7:
                    continue
                v = p.production_vertex.position if p.production_vertex else None
                vv = np.array([v.x, v.y, v.z]) * to_mm - ip if v is not None else np.zeros(3)
                c = q(p.pid)
                cls = 1 if abs(p.pid) == 11 else 2 if abs(p.pid) == 13 else 4 if p.pid == 22 else (0 if c else 3)
                rows.append((pt, eta, np.arctan2(py, px), *vv, cls, c, p.pid, p.generated_mass * to_gev))
            r = np.array(rows, float).reshape(-1, 10)
            out.append(dict(pt=r[:, 0], eta=r[:, 1], phi=r[:, 2], vx=r[:, 3], vy=r[:, 4], vz=r[:, 5],
                            **{"class": r[:, 6].astype(int)}, charge=r[:, 7], pdg=r[:, 8].astype(int),
                            mass=r[:, 9], ip=ip, flav=0, pol=np.nan))
            done += 1
            if len(out) == chunk:
                yield out
                out = []
            if n_max and done >= n_max:
                break
    if out:
        yield out


def assign_charge(reco, truth, rng):
    """Charge of the nearest (eta-phi) charged generator-level particle, for each charged reco particle."""
    q = np.zeros(len(reco["pt"]))
    ch = reco["class"] <= 2
    tq = truth["charge"] != 0
    if ch.any():
        if tq.any():
            de = reco["eta"][ch, None] - truth["eta"][None, tq]
            dp = np.angle(np.exp(1j * (reco["phi"][ch, None] - truth["phi"][None, tq])))
            q[ch] = np.sign(truth["charge"][tq][np.argmin(de ** 2 + dp ** 2, axis=1)])
        else:
            q[ch] = rng.choice([-1.0, 1.0], size=ch.sum())
    return q


class Writer:
    def __init__(self, path):
        import edm4hep
        import podio
        import ROOT
        from podio import root_io
        self.edm4hep, self.podio, self.ROOT = edm4hep, podio, ROOT
        self.UD_F = ROOT.podio.UserDataCollection["float"]
        self.UD_I = ROOT.podio.UserDataCollection["int32_t"]
        self.w = root_io.Writer(str(path))
        self.n = 0

    def event(self, ev, reco, info, args):
        e4, podio = self.edm4hep, self.podio
        frame = podio.Frame()
        hdr = e4.EventHeaderCollection()
        h = hdr.create()
        h.setEventNumber(self.n)
        ip = np.asarray(ev["ip"], float)
        mcs = e4.MCParticleCollection()
        for i in range(len(ev["pt"])):
            p = mcs.create()
            pt, eta, phi = float(ev["pt"][i]), float(ev["eta"][i]), float(ev["phi"][i])
            p.setPDG(int(ev["pdg"][i]))
            p.setGeneratorStatus(1)
            p.setCharge(float(ev["charge"][i]))
            p.setMass(float(ev["mass"][i]) if "mass" in ev else 0.0)
            p.setMomentum(e4.Vector3d(pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)))
            p.setVertex(e4.Vector3d(*(ip + np.array([ev["vx"][i], ev["vy"][i], ev["vz"][i]]))))
        recos, tracks = e4.ReconstructedParticleCollection(), e4.TrackCollection()
        imp, sig, cls_ud = self.UD_F(), self.UD_F(), self.UD_I()
        for i in range(len(reco["pt"])):
            pt, eta, phi, q = float(reco["pt"][i]), float(reco["eta"][i]), float(reco["phi"][i]), float(reco["q"][i])
            rp = recos.create()
            rp.setMomentum(e4.Vector3f(pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)))
            rp.setEnergy(pt * np.cosh(eta))
            rp.setMass(0.0)
            rp.setCharge(q)
            cls_ud.push_back(int(reco["class"][i]))
            if q != 0:
                d0, z0, sd0 = float(reco["d0"][i]), float(reco["z0"][i]), float(reco["sigma_d0"][i])
                rp.setReferencePoint(e4.Vector3f(ip[0] - d0 * np.sin(phi), ip[1] + d0 * np.cos(phi), ip[2] + z0))
                t = tracks.create()
                st = e4.TrackState()
                st.location = e4.TrackState.AtIP
                st.D0, st.Z0, st.phi = d0, z0, phi
                st.omega = q * OMEGA_PER_INVPT / pt
                st.tanLambda = float(np.sinh(eta))
                st.referencePoint = e4.Vector3f(*ip)
                cov = e4.CovMatrix6f()
                cov.values[0] = sd0 * sd0
                st.covMatrix = cov
                t.addToTrackStates(st)
                rp.addToTracks(t)
                imp.push_back(abs(d0))
                sig.push_back(abs(d0) / sd0 if sd0 > 0 else 0.0)
            else:
                rp.setReferencePoint(e4.Vector3f(*ip))
        frame.put(hdr, "EventHeader")
        frame.put(mcs, "MCParticles")
        frame.put(recos, "ReconstructedParticles")
        frame.put(tracks, "ChargedTracks")
        frame.put(imp, "ChargedTracksImpact2D")
        frame.put(sig, "ChargedTracksImpact2DSignificance")
        frame.put(cls_ud, "ReconstructedParticlesFastSimClass")
        pol = ev.get("pol", np.nan) if args.pol is None else args.pol
        frame.put_parameter("ecm", float(args.ecm))
        frame.put_parameter("pol", float(pol) if np.isfinite(pol) else 0.0)
        frame.put_parameter("mc_ip_mm", [float(x) for x in ip])
        if ev.get("flav"):
            frame.put_parameter("mc_primary_quark_pdg", int(ev["flav"]))
        frame.put_parameter("fastsim_reco_ht", float(info))
        frame.put_parameter("fastsim_n_pt_floored", int(np.sum(reco["pt_floored"])))
        self.w.write_frame(frame, "events")
        self.n += 1

    def finish(self, meta):
        m = self.podio.Frame()
        for k, v in meta.items():
            m.put_parameter(k, v)
        self.w.write_frame(m, "metadata")
        if hasattr(self.w, "close"):
            self.w.close()
        else:                                   # podio's python Writer finishes the file when it is deleted
            del self.w


def solver(a):
    return dict(method=a.solver, rtol=a.rtol, atol=a.atol, steps=a.steps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("-i", "--input", type=Path, required=True)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("-n", type=int, default=0, help="number of events (0 = all)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--solver", default="RK45", help="scipy solve_ivp method (RK45, DOP853, RK23) or heun")
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--atol", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=25, help="steps for --solver heun")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--pol", type=float, help="electron-beam polarization written to the output (default: the input's)")
    ap.add_argument("--ecm", type=float, default=91.28)
    a = ap.parse_args()
    model = Model(a.model, threads=a.threads)
    rng = np.random.default_rng(a.seed)
    reader = read_hepmc if a.input.suffix in (".hepmc", ".hepmc3") else read_edm4hep
    w = Writer(a.output)
    t0, n = time.time(), 0
    for events in reader(a.input, a.n, a.batch):
        particles, info = model.simulate(events, rng, solver(a), solver(a))
        for ev, reco, ht in zip(events, particles, info["reco_ht"]):
            reco["q"] = assign_charge(reco, ev, rng)
            w.event(ev, reco, ht, a)
        n += len(events)
        print(f"{n:8d} events  {time.time() - t0:8.1f} s", flush=True)
    m = model.meta
    w.finish({"fastsim_tool": "sld_edm4hep.fastsim.simulate", "model_dir": str(a.model.resolve()),
              "model_particle_checkpoint_sha256": m["particle"]["checkpoint_sha256"],
              "model_event_checkpoint_sha256": m["event"]["checkpoint_sha256"],
              "model_encoding": m["encoding"]["reco_slots"],
              "ode_solver": f"scipy.integrate.solve_ivp {a.solver}" if a.solver != "heun" else f"heun {a.steps} steps",
              "ode_rtol": float(a.rtol), "ode_atol": float(a.atol),
              "seed": int(a.seed), "input_file": str(a.input), "input_sha256": hashlib.sha256(a.input.read_bytes()).hexdigest(),
              "charge_assignment": "nearest charged generator-level particle in eta-phi (model v3 has no charge sign)",
              "length_unit": "mm", "energy_unit": "GeV", "b_field_tesla": B_FIELD})
    print(f"wrote {n} events to {a.output}")


if __name__ == "__main__":
    main()
