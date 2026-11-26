"""Tests of the SLD fast-simulation toolkit (sld_edm4hep.fastsim).

Unit tests need numpy (+ yaml). The end-to-end test needs the Key4hep stack (podio, edm4hep, onnx, onnxruntime,
scipy, pyhepmc) and runs there in CI:  scripts/run_key4hep.sh python -m pytest -v tests/test_fastsim.py
It uses a stand-in model with the real input/output signature (built with onnx in a subprocess: importing onnx and
onnxruntime in one process aborts in the Key4hep 2026 stack), not trained weights."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from sld_edm4hep.fastsim.encoding import S_IP, S_SIG, decode_reco, encode_reco, helix_impact
from sld_edm4hep.fastsim.features import decode_particles, truth_inputs

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "sld_edm4hep" / "fastsim" / "configs" / "sld_part_v3.yaml"
HAVE_STACK = all(importlib.util.find_spec(m) for m in ("podio", "edm4hep", "onnx", "onnxruntime", "scipy", "pyhepmc"))


def cfg():
    return yaml.safe_load(CONFIG.read_text())


# ---------------------------------------------------------------- geometry and encoding
@pytest.mark.parametrize("omega", [2e-4, -2e-4, 5e-3, -5e-3])
@pytest.mark.parametrize("d0", [-0.3, -0.01, 0.0, 0.02, 5.0])
def test_helix_impact_recovers_d0_z0(omega, d0):
    """Build a helix with known (d0, z0) at its closest approach to an IP, move the reference point along it, and
    recover (d0, z0) with helix_impact (LCIO conventions)."""
    ip = np.array([0.004, -0.003, -5.3])
    phi0, z0, tanl = 0.7, 0.12, 0.4
    pca = ip[:2] + d0 * np.array([-np.sin(phi0), np.cos(phi0)])
    R = 1.0 / omega
    centre = pca + R * np.array([-np.sin(phi0), np.cos(phi0)])
    for s in (0.0, 3.0, 40.0, 250.0):                       # transverse arc length from the PCA to the reference point
        phi = phi0 + omega * s
        ref = centre - R * np.array([-np.sin(phi), np.cos(phi)])
        zr = ip[2] + z0 + tanl * s
        got_d0, got_z0 = helix_impact(ref[0], ref[1], zr, phi, omega, tanl, *ip)
        assert got_d0 == pytest.approx(d0, abs=1e-6)
        assert got_z0 == pytest.approx(z0, abs=1e-6)


def test_encoding_round_trip():
    rng = np.random.default_rng(1)
    d0 = rng.normal(0, 1, 1000) * 10 ** rng.uniform(-3, 2.5, 1000)
    z0 = rng.normal(0, 1, 1000) * 10 ** rng.uniform(-3, 3, 1000)
    sd0 = 10 ** rng.uniform(-2.2, 0.8, 1000)
    back = decode_reco(*encode_reco(d0, z0, sd0))
    for a, b in zip(back, (d0, z0, sd0)):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
    assert S_IP > 0 and S_SIG > 0


def events(n=4, seed=3):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        k = 10 + 5 * i
        ev = dict(pt=rng.exponential(2, k) + 0.1, eta=rng.uniform(-2, 2, k), phi=rng.uniform(-np.pi, np.pi, k),
                  vx=np.zeros(k), vy=np.zeros(k), vz=np.zeros(k), **{"class": rng.choice([0, 3, 4], k)})
        if i % 2:                                            # a displaced decay in odd events
            ev["vx"][:3], ev["vy"][:3], ev["vz"][:3] = 0.5, -0.2, 1.1
        out.append(ev)
    return out


def test_truth_inputs_shapes_and_std_rule():
    c = cfg()
    truth, mask, g16, aux = truth_inputs(events(), c)
    L = c["max_particles"]
    assert truth.shape == (4, L, 12) and aux["truth_evt"].shape == (4, L, 11) and g16.shape == (4, 16)
    assert mask.sum(1).tolist() == [10, 15, 20, 25]
    assert np.allclose(truth[~mask][:, 3], 1.0) and np.allclose(np.delete(truth[~mask], 3, axis=1), 0.0)
    # even events: every vertex identical (0) -> std below the floor -> fallback 1 (columns 7, 9, 11 = vx, vy, vz std)
    assert np.allclose(g16[0, [7, 9, 11]], 1.0) and np.allclose(g16[2, [7, 9, 11]], 1.0)
    assert np.all(g16[1, [7, 9, 11]] < 1.0)


def test_decode_particles_neutral_has_no_track_parameters():
    c = cfg()
    fs = np.zeros((2, c["max_particles"], 12), np.float32)
    fs[..., 7 + 3] = 1.0                                     # all neutral
    fs[0, :2, 7 + 3], fs[0, :2, 7] = 0.0, 1.0                # first two particles of event 0 charged
    parts = decode_particles(fs, np.array([5, 3]), np.array([40.0, 50.0], np.float32), c)
    assert [len(p["pt"]) for p in parts] == [5, 3]
    assert parts[0]["class"][:2].tolist() == [0, 0]
    assert np.all(parts[0]["sigma_d0"][:2] > 0) and np.all(parts[0]["d0"][2:] == 0) and np.all(parts[1]["sigma_d0"] == 0)


# ---------------------------------------------------------------- end to end (Key4hep stack)
MOCK = r'''
import sys, onnx
from onnx import helper as h, TensorProto as T
out = sys.argv[1]
def model(name, x, shapes, file):
    ins = [h.make_tensor_value_info(n, t, s) for n, t, s in shapes]
    node = h.make_node("Neg", [x], ["v"])                    # v = -x: a contracting flow, any input is fine
    outv = h.make_tensor_value_info("v", T.FLOAT, shapes[0][2])
    g = h.make_graph([node], name, ins, [outv])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, f"{out}/{file}")
L = 128
model("particle", "fs", [("fs", T.FLOAT, ["B", L, 12]), ("truth", T.FLOAT, ["B", L, 12]), ("mask", T.BOOL, ["B", L, 2]),
                         ("t", T.FLOAT, ["B"]), ("glob", T.FLOAT, ["B", 20])], "particle.onnx")
model("event", "x", [("x", T.FLOAT, ["B", 4]), ("truth", T.FLOAT, ["B", L, 11]), ("mask", T.FLOAT, ["B", L]),
                     ("t", T.FLOAT, ["B"]), ("glob", T.FLOAT, ["B", 16])], "event.onnx")
'''


def write_hepmc(path, n_events, rng):
    import pyhepmc
    pdgs = [211, -211, 321, -321, 2212, 22, 22, 310, 130, 2112, 11, 13, 12]
    masses = {211: 0.1396, 321: 0.4937, 2212: 0.9383, 22: 0.0, 310: 0.4976, 130: 0.4976, 2112: 0.9396, 11: 0.000511,
              13: 0.1057, 12: 0.0}
    with pyhepmc.open(str(path), "w") as f:
        for i in range(n_events):
            ev = pyhepmc.GenEvent(pyhepmc.Units.GEV, pyhepmc.Units.MM)
            ev.event_number = i
            vtx = pyhepmc.GenVertex((0.0, 0.0, 0.0, 0.0))
            for pid, pz in ((11, 45.6), (-11, -45.6)):     # incoming beams (status 4); HepMC3 needs them
                vtx.add_particle_in(pyhepmc.GenParticle((0.0, 0.0, pz, 45.6), pid, 4))
            ev.add_vertex(vtx)
            for k in range(rng.integers(15, 40)):
                pid = int(rng.choice(pdgs))
                m = masses[abs(pid)]
                p = rng.normal(0, 3, 3)
                e = float(np.sqrt(p @ p + m * m))
                vtx.add_particle_out(pyhepmc.GenParticle((*p, e), pid, 1))
            f.write(ev)


@pytest.mark.skipif(not HAVE_STACK, reason="needs the Key4hep stack (podio, edm4hep, onnx, onnxruntime, pyhepmc)")
def test_end_to_end_hepmc_to_edm4hep(tmp_path):
    c = cfg()
    mdir = tmp_path / "model"
    mdir.mkdir()
    subprocess.run([sys.executable, "-c", MOCK, str(mdir)], check=True)
    meta = dict(format="sld-edm4hep fastsim model", version=1, max_particles=c["max_particles"], n_class=5,
                var_transform=c["var_transform"],
                particle=dict(onnx="particle.onnx", sampler_default=dict(method="RK45"), checkpoint_sha256="mock"),
                event=dict(onnx="event.onnx", sampler_default=dict(method="RK45"), checkpoint_sha256="mock"),
                encoding=dict(reco_slots="encoding.py v3 (d0, z0, sigma_d0)"))
    (mdir / "model.yaml").write_text(yaml.safe_dump(meta))
    rng = np.random.default_rng(5)
    hep, out = tmp_path / "in.hepmc", tmp_path / "out.edm4hep.root"
    write_hepmc(hep, 6, rng)
    subprocess.run([sys.executable, "-m", "sld_edm4hep.fastsim.simulate", "--model", str(mdir), "-i", str(hep),
                    "-o", str(out), "--batch", "4", "--pol", "-0.74", "--threads", "2"], check=True, cwd=REPO)

    import pyhepmc
    from podio.root_io import Reader
    expected = []
    with pyhepmc.open(str(hep)) as f:
        for ev in f:
            n = 0
            for p in ev.particles:
                pt = np.hypot(p.momentum.px, p.momentum.py)
                if abs(p.pid) != 12 and pt > 0 and abs(np.arcsinh(p.momentum.pz / pt)) <= 2.7:
                    n += 1
            expected.append(n)
    r = Reader(str(out))
    assert set(r.categories) >= {"events", "metadata"}
    frames = r.get("events")
    assert len(frames) == 6
    for i, fr in enumerate(frames):
        cols = set(fr.getAvailableCollections())
        assert cols >= {"EventHeader", "MCParticles", "ReconstructedParticles", "ChargedTracks", "ChargedTracksImpact2D",
                        "ChargedTracksImpact2DSignificance", "ReconstructedParticlesFastSimClass"}
        assert fr.get_parameter("pol") == pytest.approx(-0.74)
        assert fr.get_parameter("fastsim_n_pt_floored") >= 0
        assert len(fr.get("MCParticles")) == expected[i]
        reco, tracks = fr.get("ReconstructedParticles"), fr.get("ChargedTracks")
        assert len(reco) > 0
        n_charged = 0
        for p in reco:
            mom = p.getMomentum()
            assert p.getEnergy() > 0
            assert p.getEnergy() == pytest.approx(np.sqrt(mom.x ** 2 + mom.y ** 2 + mom.z ** 2), rel=1e-5)
            if p.getCharge() != 0:
                n_charged += 1
                trk = p.getTracks()
                assert len(trk) == 1
                st = trk[0].getTrackStates()[0]
                assert np.isfinite(st.D0) and np.isfinite(st.Z0) and st.covMatrix.values[0] > 0
            else:
                assert len(p.getTracks()) == 0
        assert len(tracks) == n_charged == len(fr.get("ChargedTracksImpact2D"))
    m = r.get("metadata")[0]
    assert m.get_parameter("charge_assignment").startswith("nearest charged")
    assert "solve_ivp" in m.get_parameter("ode_solver")
    print(json.dumps(dict(events=len(frames), mc_per_event=expected)))
