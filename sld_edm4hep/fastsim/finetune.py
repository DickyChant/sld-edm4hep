"""Fine-tune a Parnassus network of cms-flow-evt on the SLD ntuples.

cms-flow-evt (github.com/omphalos-mc/cms-flow-evt) has no licence, so it is not part of this package. Pass the
path of a checkout with --code; its modules are imported from there.

    python -m sld_edm4hep.fastsim.finetune --code CHECKOUT -c sld_edm4hep/fastsim/configs/sld_part_v1.yaml \\
        --init CHECKOUT/trained_models/aleph_noptcut/cms_part_best_ep176.ckpt --out RUN_DIR [--gpus 1]

--init   load the network weights of a trained checkpoint (its state_dict only). Optimizer, LR schedule, epoch
         count and SWA state start fresh, as in arXiv:2609.25061 (particle network from ALEPH, event network
         trained from scratch on SLD). Missing and unexpected keys are printed and saved.
--attn   override the attention backend: torch-flex compiles Triton kernels that need compute capability >= 7.0;
         use torch-meff or torch-math on a Pascal GPU (same weights).
--lora-rank  PEFT: LoRA adapters on the transformer-block Linears (base weights frozen), plus full training of
         the small detector-facing parts (--train-full). Use --no-swa when a run is split into resumed chunks.
Benchmark: --max-epochs 1 --limit-train-batches N --limit-val-batches M; step timing goes to RUN_DIR/timing.json.
Run with the cms-flow-evt environment (torch 2.6, lightning 2.5, uproot 5.3)."""
import argparse
import json
import os
import time
from pathlib import Path

import yaml


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", type=Path, required=True, help="cms-flow-evt checkout")
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument("--init", type=Path, help="checkpoint whose weights initialise the network")
    ap.add_argument("--out", type=Path, required=True, help="run directory (checkpoints, CSV log, timing)")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--attn", choices=("torch-flex", "torch-meff", "torch-math", "torch-flash"))
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--limit-train-batches", type=float, default=1.0)
    ap.add_argument("--limit-val-batches", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--reduce-train", type=int, help="load only this many training events (tests)")
    ap.add_argument("--reduce-valid", type=int, help="load only this many validation events (tests)")
    ap.add_argument("--resume", type=Path, help="resume this run from its own checkpoint (full trainer state)")
    ap.add_argument("--lora-rank", type=int, default=0, help="LoRA rank on the transformer-block Linears (fastsim/lora.py); 0 = full fine-tune")
    ap.add_argument("--lora-alpha", type=float, help="LoRA scaling numerator (default 2 * rank)")
    ap.add_argument("--train-full", default=r"^(truth_init|fs_init|global_embedding|final_layer)\.|norm",
                    help="regex on net parameter names trained in full next to the LoRA adapters")
    ap.add_argument("--no-swa", action="store_true", help="disable stochastic weight averaging (needed for chunked runs)")
    ap.add_argument("--data-dir", type=Path, help="directory holding the ntuples named in the config (other hosts)")
    ap.add_argument("--min-epochs", type=int, default=0, help="no early stop before this many epochs")
    ap.add_argument("--patience", type=int, default=0, help="early stopping on val_loss_avg after N epochs; 0 = off")
    return ap.parse_args()


def main():
    a = parse()
    a.out = a.out.resolve()
    from .upstream import apply as apply_upstream_patches
    apply_upstream_patches(a.code)          # see fastsim/upstream.py: mask dtype, do_v_norm, per-event std floor
    import torch
    from pytorch_lightning import Callback, Trainer
    from pytorch_lightning.callbacks import (EarlyStopping, ModelCheckpoint, StochasticWeightAveraging,
                                             TQDMProgressBar)
    from pytorch_lightning.loggers import CSVLogger
    from fs_lightning import FlowLightning
    from fs_npf_lightning import FlowNumPFLightning

    config = yaml.safe_load(a.config.read_text())
    if a.attn and "mha_config" in config:
        config["mha_config"]["attn_type"] = a.attn
    if a.num_workers is not None:
        config["num_workers"] = a.num_workers
    if a.reduce_train:
        config["reduce_ds_train"] = a.reduce_train
    if a.reduce_valid:
        config["reduce_ds_valid"] = a.reduce_valid
    if a.data_dir:
        for k in ("truth_path_train", "truth_path_valid", "truth_path_test"):
            config[k] = str(a.data_dir.resolve() / Path(config[k]).name)
        config["eval_dir"] = str(a.out / "evals")
    if a.max_epochs is not None:
        config["num_epochs"] = a.max_epochs
    config.update(accelerator="gpu" if a.gpus else "cpu", num_gpus=a.gpus or None, num_nodes=1,
                  run_name=config["name"])
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    cls = FlowNumPFLightning if config.get("train_type", "particle") == "evt" else FlowLightning
    model = cls(config)
    info = dict(config=str(a.config), init=str(a.init) if a.init else None,
                trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if a.init:
        sd = torch.load(a.init, map_location="cpu", weights_only=False)["state_dict"]
        res = model.load_state_dict(sd, strict=False)
        info.update(missing_keys=list(res.missing_keys), unexpected_keys=list(res.unexpected_keys),
                    loaded_keys=len(sd) - len(res.unexpected_keys))
        print(f"init from {a.init}: {info['loaded_keys']} tensors loaded, {len(res.missing_keys)} missing, "
              f"{len(res.unexpected_keys)} unexpected", flush=True)
    if a.lora_rank:
        from .lora import add_lora
        n = add_lora(model.net, a.lora_rank, a.lora_alpha, a.train_full)
        info.update(lora=dict(rank=a.lora_rank, alpha=a.lora_alpha or 2 * a.lora_rank, targets=n, train_full=a.train_full),
                    trainable_params_peft=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    total_params_peft=sum(p.numel() for p in model.parameters()))
        print(f"LoRA r={a.lora_rank} on {n} Linear layers: {info['trainable_params_peft']} of "
              f"{info['total_params_peft']} parameters trainable", flush=True)
    (a.out / ("resume.json" if a.resume else "init.json")).write_text(json.dumps(info, indent=1))

    class Timing(Callback):
        """Wall time per training step and per validation pass (for the benchmark)."""
        def __init__(self):
            self.t, self.steps, self.val = None, [], []

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            self.t = time.perf_counter()

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            self.steps.append(time.perf_counter() - self.t)

        def on_validation_epoch_start(self, trainer, pl_module):
            self.v = time.perf_counter()

        def on_validation_epoch_end(self, trainer, pl_module):
            self.val.append(dict(seconds=time.perf_counter() - self.v,
                                 batches=int(sum(trainer.num_val_batches))))
            self.dump(trainer)

        def on_train_epoch_end(self, trainer, pl_module):
            self.dump(trainer)

        def dump(self, trainer):
            s = self.steps[5:] or self.steps          # skip warm-up steps
            json.dump(dict(train_steps=len(self.steps), median_step_s=sorted(s)[len(s) // 2] if s else None,
                           steps_per_epoch=trainer.num_training_batches, val=self.val,
                           gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
                      open(a.out / "timing.json", "w"), indent=1)

    callbacks = [TQDMProgressBar(refresh_rate=50), Timing(),
                 ModelCheckpoint(monitor="val_loss_avg", dirpath=a.out / "ckpts",
                                 filename=config["name"] + "-{epoch:03d}-{val_loss_avg:.4f}",
                                 save_top_k=3, save_last=True)]
    if a.patience:
        callbacks.append(EarlyStopping(monitor="val_loss_avg", patience=a.patience, mode="min"))
    if config.get("use_swa") and not a.no_swa:
        callbacks.append(StochasticWeightAveraging(swa_lrs=float(config["learningrate"])))
    trainer = Trainer(max_epochs=config["num_epochs"], accelerator=config["accelerator"],
                      devices=a.gpus or "auto", logger=CSVLogger(a.out, name="log"), log_every_n_steps=50,
                      callbacks=callbacks, check_val_every_n_epoch=config.get("check_val_every_n_epoch", 1),
                      gradient_clip_val=config.get("gradient_clip_val"),
                      limit_train_batches=a.limit_train_batches, limit_val_batches=a.limit_val_batches,
                      precision=config.get("precision", "32-true"), min_epochs=a.min_epochs or None)
    os.chdir(a.out)          # anything the modules write with relative paths lands in the run directory
    trainer.fit(model, ckpt_path=str(a.resume) if a.resume else None)
    es = trainer.early_stopping_callback
    if es is not None and es.stopped_epoch > 0:
        (a.out / "STOPPED_EARLY").write_text(f"{es.stopped_epoch}\n")


if __name__ == "__main__":
    main()
