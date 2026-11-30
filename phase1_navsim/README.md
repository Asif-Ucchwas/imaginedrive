# Phase 1: NAVSIM pipeline and TransFuser reproduction

Goal: prove the data, training and evaluation pipeline on a published
baseline before adding anything new. Benchmark: NAVSIM v1.1, navtest split,
PDM Score (PDMS).

## Results

| Agent | PDMS (mine) | PDMS (published) |
|---|---|---|
| Constant velocity | 20.6 | 20.6 |
| TransFuser, seed 0 | 83.1 | 84.0 (mean of 3 seeds) |

Full table with subscores: [results/SUMMARY.md](results/SUMMARY.md).
Per-scene scores for all 12,146 navtest scenes are in `results/*.csv`.

The constant-velocity baseline matches exactly, which rules out the data,
maps, metric cache and scorer as sources of error. TransFuser lands 0.9 below
the published three-seed mean: fewer collisions (NC 97.9 vs 97.7) and safer
gaps (TTC 93.6 vs 92.8), but more off-road plans (DAC 91.8 vs 92.8) and less
progress (EP 77.7 vs 79.2). A second seed is training to separate seed
variance from any systematic difference.

## Hardware

Lab server, 4x NVIDIA A100 PCIe 40 GB, 2x Xeon Gold 5220R (96 threads),
372 GB RAM. See [../SERVER.md](../SERVER.md). Versions used:
[results/VERSIONS.txt](results/VERSIONS.txt).

## Reproduce

All scripts assume `source phase1_navsim/scripts/env.sh` first and NAVSIM
checked out at branch `v1.1` in `$NAVSIM_DEVKIT_ROOT`.

| Step | Script | Time on 4x A100 |
|---|---|---|
| Download + layout (680 GB) | `00_download_navsim.sh` | ~4.5 h at ~104 MB/s |
| Metric cache, navtest | `01_metric_cache.sh` | ~15 min |
| Constant-velocity check | `02_eval_constant_velocity.sh` | ~3 min |
| Feature cache, navtrain (94 GB) | `03_dataset_cache_transfuser.sh` | ~15 min |
| Train TransFuser, 100 epochs | `04_train_transfuser.sh [SEED]` | ~5 h |
| Score on navtest | `05_eval_transfuser.sh <ckpt>` | ~1.5 h |

Training: DDP over 4 GPUs, batch 64 per GPU (256 total), 333 steps per epoch,
about 2.5 steps/s, 16-bit mixed precision, lr 1e-4. Final losses: train 6.54,
validation 16.1, with no overfitting
([results/transfuser_seed0_losses.csv](results/transfuser_seed0_losses.csv)).

Why v1.1 and not NAVSIM's main branch: main is NAVSIM v2, scored with EPDMS,
while the published navtest numbers are v1 PDMS.

Not in this repository: the dataset (download it from the source under its
license), caches and checkpoints.
