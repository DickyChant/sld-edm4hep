"""Runtime patches to cms-flow-evt (master 3547543), applied after its modules are importable. The checkout is not
modified. Used by finetune.py (training) and check_features.py (the inference preprocessing check).

1. FastSimDataset returns the particle mask as float32, but FlowNet.forward inverts it with `~` (bool only, on
   every attention backend): cast it to bool on the way in.
2. The non-flex attention path reads Attention.do_v_norm, which __init__ never sets (the flex path ignores it); no
   checkpoint has v-norm weights, so False is exact.
3. VarTransform.calculate (per-event mean/std of each truth variable, fed to the networks): its "std == 0 ->
   fallback (1, or 0.1 for eta/phi)" rule is decided by float32 rounding when all values are equal but non-zero.
   With true production vertices, 60 % of SLD events (all u, d, s) have one common truth vertex; torch's float32
   std then returns either exactly 0 (fallback 1) or ~1e-10, about 40/60 at random. Treat std < STD_FLOOR as 0, so
   the fallback is deterministic and features.truth_inputs reproduces it exactly. Physical spreads are >= 1e-3
   (vertex spreads in mm in heavy-flavour events; ptrel, eta, phi spreads are far larger)."""
STD_FLOOR = 1e-5   # float32 rounding noise of identical values reaches ~3e-7 for |vz| ~ 5 mm


def apply(code_dir):
    import sys
    from pathlib import Path
    code_dir = Path(code_dir).resolve()
    for p in (str(code_dir / "models"), str(code_dir)):     # models/ imports torch_utils as a top-level module
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    import models.attention as attention
    import models.flow_model as flow_model
    from utils import datasetloader

    if not getattr(flow_model.FlowNet.forward, "_sld_patched", False):
        _forward = flow_model.FlowNet.forward

        def forward(self, fs_data, truth_data, mask, timestep, global_data=None):
            return _forward(self, fs_data, truth_data, mask.bool(), timestep, global_data=global_data)
        forward._sld_patched = True
        flow_model.FlowNet.forward = forward

    if not hasattr(attention.Attention, "do_v_norm"):
        attention.Attention.do_v_norm = False

    VT = datasetloader.VarTransform
    if not getattr(VT.calculate, "_sld_patched", False):
        _calculate = VT.calculate

        def calculate(self, x):
            out = _calculate(self, x)
            if self.type == "std" and len(x) >= 2 and float(out[1]) < STD_FLOOR:
                out = (out[0], torch.tensor(0.1 if self.name in ("eta", "phi") else 1.0).float())
            return out
        calculate._sld_patched = True
        VT.calculate = calculate
