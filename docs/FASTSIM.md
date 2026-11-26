# SLD fast simulation with Parnassus (in progress)

Goal: generator-level events (HepMC3, a Pythia card, or EDM4hep `MCParticles`) → SLD-like
EDM4hep, written in the same layout as the converted SLD data, so one set of tools reads the
data, the full simulation and the fast simulation.

## Status (2026-11-26, branch `fastsim-parnassus`)

| step | state |
|---|---|
| training ntuples from the SLD simulation (`sld_edm4hep/fastsim/ntuple.py`) | done |
| fine-tune configs (`fastsim/configs/sld_{part,evt}_v1.yaml`) + wrapper (`fastsim/finetune.py`) | done, benchmarked on the 1080 Ti |
| v2 training sample: vertices relative to the generated interaction point (`--vertex-frame ip`) | done, all 9 inputs hash-verified |
| event net `sld_evt_v2`: from scratch on lxbatch (H100), early-stopped at epoch 116 (best 76) | done, converged; valid for v3 (identical truth and reco kinematics) |
| particle net `sld_part_full_v2` (reco reference point as vertex) | superseded: loss dominated by far reference points, early stop on noise |
| v3 sample: charged reco slots = encoded (d0, z0, σ_d0) (`fastsim/encoding.py`) | done, all 9 inputs hash-verified |
| particle net `sld_part_full_v3`: full fine-tune from ALEPH on lxbatch, `part_full_v3.sub` | submitted (cluster 17106870, 2026-11-26) |
| inference preprocessing in numpy (`fastsim/features.py`), checked against FastSimDataset | done: PASS on the 10k test events (max diff 1.4e-6) |
| export (`fastsim/export.py`): ONNX (opset 17) + `model.yaml`; LoRA merged; checked against torch on test events (event 3e-7, particle 5e-6 relative) | done |
| `fastsim/sampling.py` (Heun ODE, onnxruntime + numpy) and `fastsim/simulate.py` (EDM4hep or HepMC3 → EDM4hep, runs in the Key4hep stack) | done, tested end to end with a development model |
| `fastsim/validate.py`: fast vs full simulation on the 10k test events | done (plumbing); waiting for the v3 particle model |
| ODE integration with scipy.integrate.solve_ivp (RK45 default, DOP853 reference); `fastsim/sampler_study.py` | done; defaults to be fixed on the v3 model |
| tests (`tests/test_fastsim.py`: helix geometry, encoding, features, HepMC3 → EDM4hep end to end with a stand-in model) + CI workflow `.github/workflows/fastsim.yml` (Key4hep container on CVMFS) | done, 24 tests pass locally |
| MadGraph + Pythia with polarized beams as input | to do |
| validation: fast vs full simulation on the 10k test events | to do |

## Inputs and code

- **Reference:** arXiv:2609.25061 (Lo, Cheng, Nachman, "Cross-Detector Transfer Learning with
  Parnassus: From ALEPH to SLD"). It released no SLD weights (checked on GitHub, all branches,
  2026-11-26).
- **Training code:** `github.com/omphalos-mc/cms-flow-evt` (formerly `parnassus-hep`).
  - It has **no license**, so it is not copied here. The training scripts will take the path of
    a checkout.
  - Teacher: `trained_models/aleph_noptcut/` (particle + event networks). Its config describes it
    as the uncut teacher "for a future plain-SLD finetune".
- **Inference package:** `github.com/omphalos-mc/parnassus` (MIT). It reads HepMC3, ROOT or
  Pythia cards and writes a flat ROOT tree (`Parnassus`). It has no EDM4hep input or output.
- **Local copies:** shallow clones of both are in `/media/sqian/WD_RED/sld_parnassus/refs/`.

## Training sample (`sld_mc_v2`; v1 had detector-frame vertices and was not used for a finished run)

`/media/sqian/WD_RED/sld_parnassus/ntuples/`, built from the 9 converted simulation files:

- 260,948 events read, the paper's count exactly. The cut on reco HT ≥ 200 GeV removes 682
  (the paper: 654).
- 250,266 events for training and validation (`sld_mc_v2_train.root`) and 10,000 test events
  (`sld_mc_v2_test.root`), shuffled with seed 1. Copies on `/eos/user/s/sqian/sld_parnassus/data/`
  (md5 checked).
- Per event: 40.9 truth particles (generatorStatus 1, no neutrinos, |η| ≤ 2.7) and 64 reco
  particles (19.5 charged, 44 neutral clusters). 0.24 % of events have ≥ 128 reco particles; the
  loader drops them (`max_particles` 128, as in the teacher).
- **Truth vertex:** the production vertex. The paper set it to 0 because it only had the MCPART
  termination points; our MCParticles carry the parent's endpoint.
- **Vertex frame (design):** truth vertices and charged reco reference points (the point of
  closest approach to the beam spot) are relative to the generated interaction point. The
  interaction point is stored as `ip_x/y/z`; in the SLD MC it is at z = −5.31 ± 0.70 mm with
  x, y = 0 ± 6 µm.
  - **Generator input:** prompt truth particles (84 %) sit at exactly (0, 0, 0), as in MadGraph
    or Pythia input, so the model never learns the SLC beam-spot position.
  - **Teacher:** this matches the ALEPH teacher, whose vertices are centred near 0.
  - **Training-code artefact:** u, d, s events (60 %) have all truth vertices exactly 0, so the
    per-event-std fallback is deterministic; patch 3 is now only a guard.
  - **Fast-sim output:** add an interaction point back if detector coordinates are wanted.
- **Integrity:** every build records the SHA-256 of each input it read, and each new set of parts
  is checked against the previous build's records (hashes and event counts) before merging.
- **Reco classes:** 0 charged, 3 neutral (the paper's two SLD classes). `truth_charge`,
  `pflow_charge`, `truth_pdg` and `flav` are stored too.

## Fine-tune wrapper and benchmark (2026-11-26)

`python -m sld_edm4hep.fastsim.finetune --code CHECKOUT -c CONFIG [--init TEACHER.ckpt] --out RUN_DIR`

- **Environment:** `/media/sqian/WD_RED/sld_parnassus/venv` (Python 3.11, torch 2.6.0+cu126,
  lightning 2.5.0.post0, uproot 5.3.12: the repo's pins).
- **Teacher weights:** the ALEPH `aleph_noptcut` particle weights load into the SLD model exactly
  (225 tensors, 4.86M parameters, none missing or unexpected).
- **Runtime patches** (`fastsim/upstream.py`, applied by the wrapper and by the feature check; the
  checkout is not edited). Patch 3 changes the training input; it was applied before the v1 runs:
  3. *Per-event std of truth variables.* The training code computes the per-event mean and std of
     each truth variable in float32 and replaces std == 0 by 1 (0.1 for η, φ). With real production
     vertices, 60 % of SLD events (all u, d, s) have one common truth vertex. torch then returns
     either exactly 0 (fallback 1) or about 1e-10, decided by rounding: about 40 % / 60 %, so the
     networks would see a random flag. Fix: std < 1e-5 counts as 0. Physical spreads are ≥ 1e-3.
  Patches 1 and 2 fix two bugs in cms-flow-evt `master` (3547543):
  1. `FastSimDataset` returns the mask as float32, but `FlowNet.forward` applies `~` to it. This
     fails on every attention backend, so the authors must run unpushed changes. The wrapper
     casts the mask to bool.
  2. The non-flex attention path reads `Attention.do_v_norm`, which is never set. The wrapper sets
     it to False; no checkpoint has v-norm weights.

  The mask conventions were checked: the torch path and the flex path both stop padded
  particles from sending information.
- **Attention on the 1080 Ti:** `torch-flex` needs Triton, which needs compute capability ≥ 7.0.
  On the 1080 Ti use `--attn torch-meff`; it is the same model with a different kernel.
- **Benchmark on a GTX 1080 Ti** (20k events, 150 steps):

  | network | median step (128 events) | epoch of 212.5k events | validation |
  |---|---|---|---|
  | particle (4.86M parameters) | 0.21 s | ≈ 6 min | ≈ 6 s per 1k events (it samples), ≈ 4 min for the full 37.8k |
  | event (0.47M parameters) | 0.009 s | ≈ 15 s | cheap |

  100 epochs of the particle network would take about 16 h of compute on this card. The runs
  used lxbatch H100s instead: 0.054 s per particle step, 0.007 s per event step.

- **PEFT** (`fastsim/lora.py`, own LoRA with no peft dependency, so it runs in the LCG view):
  rank 16 on the 105 Linears of the transformer blocks, plus full training of the input
  embeddings, global embedding, output head and norms. That is 836k of 5.58M parameters.
  `merge_lora` folds the adapters back into plain Linears for export; tested: identity at init,
  merged = unmerged to 1.5e-5, names restored.
  - **Speed:** per step it is not cheaper on the 1080 Ti (0.256 s vs 0.207 s for the full
    fine-tune). It saves cost only if it needs fewer epochs.
- **lxbatch:**
  - **Software:** LCG_110a_cuda has torch 2.11, pytorch_lightning 2.5.1, uproot 5.7 and
    onnxruntime, but no triton (so `--attn torch-meff`) and no peft.
  - **Inputs:** on `/eos/user/s/sqian/sld_parnassus/{code,data}`.
  - **Outputs:** go to `runs/<run>/` there every 30 min.
  - **Submission:** from `~/sld_parnassus_condor` on lxplus.

## Reco tracks as impact parameters (v3)

- **Problem in v2:** the charged reco slots held the track's reference point. 19 % of charged
  tracks have it more than 5 mm from the IP; 89 % of those have no vertex-detector hits (V0
  daughters, conversions, interactions). In the teacher's units (vertex std 0.69 mm) 14 % of tracks
  were more than 10σ out (99th percentile about 300σ) and carried about 100 % of the squared vertex
  loss. The training loss was noise (3.0–4.4); sampling metrics still improved when early stopping
  fired at epoch 28.
- **v3 slots:** asinh(d0 / 20 µm)/3, asinh(z0 / 20 µm)/3, ln(σ_d0 / 30 µm)/3, after the
  teacher's standardisation, which is unchanged. The truth side and the event network are
  unchanged.
  - d0 and z0: the exact helix (circle in r-φ, line in s-z) of the linked track state,
    extrapolated to the generated IP.
  - σ_d0: from the track covariance.
  - Standardised values now peak at 4–5, and 99 % lie below 2–4.
- **Checks:**
  - **d0 vs SLD:** |d0| = SLD's impact word, median ratio 1.0001. The absolute difference is
    4–5 µm at all d0, from SLD's beam-spot reference vs the generated IP; that is 0.01–0.18 σ_d0.
  - **σ_d0 vs SLD:** |d0|/σ_d0 = SLD's bnorm, median ratio 1.002.
  - **Encoding:** encode → decode round trip at 2e-6.
  - **Tracks:** every charged particle has a track, except one with a negative σ_d0² in 2.6M,
    treated as untracked.
- **Output:** `features.decode_particles` returns d0, z0 and σ_d0 for charged particles. The
  fast sim gives the 2D impact significance directly (the input of an impact-parameter b tag).

## Running the fast simulation

```
python -m sld_edm4hep.fastsim.export --code CHECKOUT --particle-config sld_edm4hep/fastsim/configs/sld_part_v3.yaml \
    --particle-ckpt PART.ckpt --event-config sld_edm4hep/fastsim/configs/sld_evt_v2.yaml --event-ckpt EVT.ckpt \
    -o MODEL_DIR --check NTUPLE.root                     # torch env, once per trained model
scripts/run_key4hep.sh python -m sld_edm4hep.fastsim.simulate --model MODEL_DIR -i IN.(edm4hep.root|hepmc) \
    -o OUT.edm4hep.root [--pol P] [--steps-particle 25]  # Key4hep stack, no torch
python -m sld_edm4hep.fastsim.validate --model MODEL_DIR --ntuple sld_mc_v3_test.root -o OUT_DIR -n 2000
```

- **Output layout:**
  - `MCParticles` (the model input), `ReconstructedParticles` (energy = |p|, mass 0, as in the
    SLD conversion).
  - `ChargedTracks`: one per charged particle, an `AtIP` state with D0, Z0 and
    covMatrix[0] = σ_d0².
  - `ChargedTracksImpact2D` (|d0| in mm) and `...Significance`, with the corrected (0.1.2)
    meanings; `ReconstructedParticlesFastSimClass`.
  - Event parameters `ecm`, `pol`, `mc_ip_mm`, `mc_primary_quark_pdg`, and a `metadata` frame
    with provenance.
- **ODE solver:** `--solver RK45 --rtol 1e-3 --atol 1e-4` by default (scipy, adaptive, error
  control over the batch); `DOP853` for reference runs; `heun --steps N` only for comparison.
  - **Study on the development v2 model**, 32 events against DOP853 at 1e-6:
    - **Event network:** converged at RK45 1e-3, with 56 evaluations and no multiplicity change.
    - **Particle network:** fixed-step Heun stays far off even at 32 steps (RMS 9 in scaled
      units); RK45 1e-4 reaches RMS 0.45. That model's raw vertex slots make its ODE hard, so the
      study is to be repeated on v3.
- **pt floor:** the sampled pt/HT is unconstrained, so a decoded pt below 1 MeV is set to 1 MeV.
  Floored particles are flagged (`pt_floored`) and counted per event (`fastsim_n_pt_floored`).
- **Key4hep 2026 stack:** importing `onnx` and `onnxruntime` in the same process aborts (native
  library clash). The toolkit imports only `onnxruntime`; the test builds its stand-in model in a
  subprocess.
- **Charge (v3 model):** charged particles take the charge of the nearest charged generator-level
  particle in η-φ; recorded in the metadata.
- **`pol`:** taken from the input's `pol` parameter unless `--pol` is given. SLD MC's `pol` word is
  not a polarization, so pass `--pol` for anything physical.
- **Stable particles:** the generator must match SLD's generator final state (Pythia
  `ParticleDecays:limitTau0 = on`, `tau0Max = 10`): K0S, Λ, Σ, Ξ, Ω stable.

## Open design points

1. **Charge sign.** Parnassus classes carry no charge sign, for truth or reco. A model trained
   like the paper's cannot produce jet charge. A charge-aware variant needs classes split by
   sign on both sides, and therefore a new input embedding for the class one-hot.
2. **Impact-parameter errors.** Parnassus generates the reco vertex (so d0 and z0) but not
   their errors. A b tag based on impact significance needs an error model (parametric, or an
   extra network like the `cms_2011` impact model).
3. **Compute.** Settled: lxbatch H100s, about 1 h per network.
4. **Weights.** Where we publish them once validated (release asset or Zenodo), and whether to ask
   the authors for theirs first.
