# Phase 1 results: TransFuser on NAVSIM (navtest, PDMS)

All scores below were computed on the RICS lab server (4x A100 40 GB) with NAVSIM v1.1,
`phase1_navsim/scripts/05_eval_transfuser.sh`, on all 12,146 navtest scenarios (0 failed).

## Scores

| Model | Trained by | Batch per step | Steps (100 epochs) | PDMS |
|---|---|---|---|---|
| Constant velocity (baseline) | n/a | n/a | n/a | 20.65 |
| TransFuser seed 0 | us | 256 (4 GPUs x 64) | 33,300 | 83.14 |
| TransFuser seed 1 | us | 256 (4 GPUs x 64) | 33,300 | 82.12 |
| TransFuser seed 0, batch 128 | us | 128 (4 GPUs x 32) | 66,500 | 82.32 |
| **Our mean (3 runs)** | | | | **82.53** |
| TransFuser seed 0 | NAVSIM authors | about 96-128 | 88,700 | 83.39 |
| TransFuser seed 1 | NAVSIM authors | | | 83.94 |
| TransFuser seed 2 | NAVSIM authors | | | 84.29 |
| **Official mean on our server** | | | | **83.87** |
| Published (paper, 3 seeds) | | | | 84.0 |

Subscores, our seed 1: NC 97.29, DAC 91.49, TTC 91.86, EP 77.31, C 99.98.
Subscores, our batch-128 run: NC 97.58, DAC 91.43, TTC 91.92, EP 77.45, C 100.00.

## What this shows

1. **The evaluation reproduces.** The authors' own checkpoints score 83.87 here against 84.0
   published (0.13 apart), so the data, metric cache and scorer are correct.
2. **Our training lands about 1.3 PDMS below the official models** (82.53 vs 83.87), consistently:
   every run of ours is lower on drivable-area compliance and ego progress.
3. **Batch size is not the cause.** The official checkpoint holds 88,700 steps, about 2.7x ours, so
   we retrained with half the batch (twice the updates). It scored 82.32, no better.
4. **Seed noise is about +/-0.5 PDMS** (official seeds span 83.39 to 84.29), so single-seed
   comparisons under 1 point mean little.

Open question: the remaining gap. Candidates not yet tested: library versions, data loading and
augmentation, and the training split the official models used.

## Files

- Per-scene CSVs: `~/runs/navsim/<experiment>/<timestamp>/*.csv` on the server
- Training config: `phase1_navsim/scripts/04_train_transfuser.sh` (batch 128 run: add `dataloader.params.batch_size=32`)
- Software versions: `VERSIONS.txt`
- Multi-GPU resume test: `RESUME_TEST.md` (7 of 7, bitwise identical after a crash)
- Dataset check: `DATA_REPORT.md` (17 of 17)
