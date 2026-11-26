"""Export trained Parnassus SLD networks (cms-flow-evt checkpoints) to a standalone model directory.

    python -m sld_edm4hep.fastsim.export --code CHECKOUT \\
        --particle-config CFG.yaml --particle-ckpt PART.ckpt --event-config CFG.yaml --event-ckpt EVT.ckpt \\
        -o MODEL_DIR [--check NTUPLE.root]

MODEL_DIR/particle.onnx   velocity network v(fs, truth, mask, t, glob) of the particle model, LoRA merged, plain
                          (torch-math) attention; inputs (B,L,12) f32, (B,L,12) f32, (B,L,2) bool, (B,) f32, (B,20) f32
MODEL_DIR/event.onnx      velocity network v(x, truth, mask, t, glob) of the event model; (B,4), (B,L,11), (B,L) f32,
                          (B,) f32, (B,16) f32
MODEL_DIR/model.yaml      everything the toolkit needs at inference: var_transform, max_particles, flow conventions,
                          encodings, provenance (checkpoint SHA-256, cms-flow-evt commit)
Only export needs torch and the checkout; running the model needs onnxruntime and numpy (sld_edm4hep.fastsim.sampling).
--check runs both ONNX files and the torch modules on real ntuple events and prints the largest difference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

OPSET = 17
CMS_FLOW_EVT_COMMIT = "3547543"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_nets(a):
    from .upstream import apply
    apply(a.code)
    import torch
    from fs_lightning import FlowLightning
    from fs_npf_lightning import FlowNumPFLightning
    from .lora import add_lora, merge_lora

    pcfg = yaml.safe_load(Path(a.particle_config).read_text())
    ecfg = yaml.safe_load(Path(a.event_config).read_text())
    pcfg.setdefault("mha_config", {})["attn_type"] = "torch-math"       # exportable attention, same weights
    part = FlowLightning(pcfg)
    sd = torch.load(a.particle_ckpt, map_location="cpu", weights_only=False)["state_dict"]
    lora = [k for k in sd if ".lora_A" in k]
    if lora:                                                             # LoRA run: rebuild the adapters, load, merge
        rank = sd[lora[0]].shape[0]
        add_lora(part.net, rank, a.lora_alpha or 2 * rank)
    part.load_state_dict(sd, strict=True)
    if lora:
        merge_lora(part.net)
    evt = FlowNumPFLightning(ecfg)
    evt.load_state_dict(torch.load(a.event_ckpt, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    part.eval()
    evt.eval()
    return part.net, evt.net, pcfg, ecfg, bool(lora)


def wrappers(pnet, enet):
    import torch

    class Particle(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, fs, truth, mask, t, glob):
            return self.net(fs, truth, mask, t, glob)

    class Event(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x, truth, mask, t, glob):
            return self.net(x, truth, mask, timestep=t, global_data=glob)

    return Particle(pnet).eval(), Event(enet).eval()


def inputs_from_ntuple(path, pcfg, n):
    """Real network inputs for n test events: our numpy preprocessing (features.py) + random noise/time."""
    import uproot
    from .features import truth_inputs
    arr = uproot.open(path)["evt_tree"].arrays(["truth_" + k for k in ("pt", "eta", "phi", "vx", "vy", "vz", "class")],
                                               entry_stop=n)
    events = [{k: np.asarray(arr["truth_" + k][i]) for k in ("pt", "eta", "phi", "vx", "vy", "vz", "class")}
              for i in range(len(arr))]
    truth, mask, g16, aux = truth_inputs(events, pcfg)
    rng = np.random.default_rng(0)
    B, L = mask.shape
    pmask = np.stack([mask, np.zeros_like(mask)], -1)
    for i, k in enumerate(np.minimum(aux["n"] + 20, L)):                  # some reco slots on, as at inference
        pmask[i, :k, 1] = True
    g20 = np.concatenate([g16[:, :14], rng.normal(size=(B, 2)), g16[:, 14:16], rng.normal(size=(B, 2))], -1)
    t = rng.uniform(size=B).astype(np.float32)
    part = (rng.normal(size=(B, L, 12)).astype(np.float32), truth, pmask, t, g20.astype(np.float32))
    evt = (rng.normal(size=(B, 4)).astype(np.float32), aux["truth_evt"], mask.astype(np.float32), t, g16)
    return part, evt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--particle-config", type=Path, required=True)
    ap.add_argument("--particle-ckpt", type=Path, required=True)
    ap.add_argument("--event-config", type=Path, required=True)
    ap.add_argument("--event-ckpt", type=Path, required=True)
    ap.add_argument("--lora-alpha", type=float, help="only for LoRA checkpoints trained with a non-default alpha")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--check", type=Path, help="ntuple for the torch vs onnxruntime comparison")
    ap.add_argument("--n-check", type=int, default=64)
    a = ap.parse_args()
    import torch
    pnet, enet, pcfg, ecfg, was_lora = load_nets(a)
    P, E = wrappers(pnet, enet)
    a.out.mkdir(parents=True, exist_ok=True)
    L = int(pcfg["max_particles"])
    ex_p = (torch.randn(2, L, 12), torch.randn(2, L, 12), torch.ones(2, L, 2, dtype=torch.bool), torch.rand(2),
            torch.randn(2, 20))
    ex_e = (torch.randn(2, 4), torch.randn(2, L, 11), torch.ones(2, L), torch.rand(2), torch.randn(2, 16))
    dyn = lambda names: {n: {0: "batch"} for n in names}  # noqa: E731
    pin, ein = ["fs", "truth", "mask", "t", "glob"], ["x", "truth", "mask", "t", "glob"]
    with torch.no_grad():
        torch.onnx.export(P, ex_p, a.out / "particle.onnx", input_names=pin, output_names=["v"], opset_version=OPSET,
                          dynamic_axes={**dyn(pin), "v": {0: "batch"}}, dynamo=False)
        torch.onnx.export(E, ex_e, a.out / "event.onnx", input_names=ein, output_names=["v"], opset_version=OPSET,
                          dynamic_axes={**dyn(ein), "v": {0: "batch"}}, dynamo=False)
    meta = dict(
        format="sld-edm4hep fastsim model", version=1,
        max_particles=L, n_class=5, var_transform=pcfg["var_transform"],
        particle=dict(onnx="particle.onnx", flow="rcfm: x_t = (1-t) data + t noise, v = noise - data; sample t 1 -> 0",
                      inputs=pin, sampler_default=dict(method="heun", steps=25), lora_merged=was_lora,
                      config=pcfg.get("name"), checkpoint=str(a.particle_ckpt), checkpoint_sha256=sha256(a.particle_ckpt)),
        event=dict(onnx="event.onnx", flow="fm (sigma 1e-4): x_t = t data + (1-t) noise; sample t 0 -> 1",
                   inputs=ein, sampler_default=dict(method="heun", steps=50), config=ecfg.get("name"),
                   checkpoint=str(a.event_ckpt), checkpoint_sha256=sha256(a.event_ckpt)),
        encoding=dict(truth_vertex="production vertex - generated IP, mm", reco_slots="encoding.py v3 (d0, z0, sigma_d0)",
                      classes="truth 0 h+-, 1 e, 2 mu, 3 neutral hadron, 4 photon; reco 0 charged, 3 neutral"),
        upstream=dict(code="cms-flow-evt", commit=CMS_FLOW_EVT_COMMIT, patches="fastsim/upstream.py"),
        opset=OPSET)
    (a.out / "model.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    print(f"wrote {a.out}/particle.onnx, event.onnx, model.yaml (LoRA merged: {was_lora})")
    if a.check:
        import onnxruntime as ort
        part_in, evt_in = inputs_from_ntuple(a.check, pcfg, a.n_check)
        out = {}
        for name, mod, names, xs in (("particle", P, pin, part_in), ("event", E, ein, evt_in)):
            sess = ort.InferenceSession(str(a.out / f"{name}.onnx"), providers=["CPUExecutionProvider"])
            y_onnx = sess.run(None, dict(zip(names, xs)))[0]
            with torch.no_grad():
                y_t = mod(*[torch.from_numpy(np.ascontiguousarray(x)) for x in xs]).numpy()
            if name == "particle":                                       # compare only the live reco slots
                live = xs[2][..., 1]
                d = np.abs(y_onnx - y_t)[live]
                scale = np.abs(y_t[live]).max()
            else:
                d, scale = np.abs(y_onnx - y_t), np.abs(y_t).max()
            out[name] = dict(max_abs_diff=float(d.max()), max_abs_output=float(scale))
        print(json.dumps(out, indent=1))
        (a.out / "export_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
