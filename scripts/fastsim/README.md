# Fast-simulation training and operations scripts

See `docs/FASTSIM.md` for the method and the status. These scripts drive the training runs; paths point at the
author's EOS area and data disk and need adapting elsewhere.

| file | where it runs | what it does |
|---|---|---|
| `run_train.sh` | lxbatch GPU worker | copies `$CODE` (code tarball) and `$DATA` ntuples from EOS, runs `sld_edm4hep.fastsim.finetune`, uploads checkpoints, metrics and logs to EOS every 30 min and at the end |
| `part_full_v3.sub`, `evt.sub` | lxplus (`condor_submit -name bigbird15.cern.ch -spool`) | particle network v3 (full fine-tune from the ALEPH teacher), event network (from scratch) |
| `widen_gpu.sh JOBID [--dry-run]` | lxplus | if the job is idle, adds H200 and V100 to its GPU regexp (edits `PreVerRequirements`, where the CERN schedd puts it) |
| `run_interactive.sh` | lxplus-gpu (T4) | same as `run_train.sh` on an interactive node; lxplus kills processes (tmux too) at logout, so keep the ssh session open; resumes from EOS `last.ckpt` |

The code tarball holds a cms-flow-evt checkout (github.com/omphalos-mc/cms-flow-evt, commit 3547543, no licence, so
it is not part of this repository) and `sld_edm4hep/`:

```
tar czf code_vN.tgz --exclude=.git --exclude='trained_models/aleph/*' --exclude='trained_models/cms/*' \
    --exclude='trained_models/aleph_noptcut/cms_evt_best_ep353.ckpt' -C REFS cms-flow-evt \
    -C REPO_PARENT --exclude='__pycache__' sld-edm4hep/sld_edm4hep sld-edm4hep/pyproject.toml
```
