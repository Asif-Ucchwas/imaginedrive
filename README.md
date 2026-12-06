# ImagineDrive

Research code for a learning-based driving planner: a policy proposes
trajectories, a driving world model imagines their outcomes, and an
uncertainty gate rejects plans it does not trust. Planned evaluation on NAVSIM
and Bench2Drive. Work in progress.

<!-- headline:start -->
**Phase 1 result:** reproduced TransFuser on the NAVSIM benchmark on 4x A100. The official checkpoints score
**83.87 PDMS** on this setup vs **84.0 published**; my own three training runs reach **82.53**.

<img src="phase1_navsim/report/chart_pdms_all_models.png" width="680">

[Read the 5-page findings report (PDF)](phase1_navsim/report/ImagineDrive_Stage1_Findings.pdf) ·
[All scores](phase1_navsim/results/SUMMARY.md) ·
[Resume test](phase1_navsim/results/RESUME_TEST.md) ·
[Dataset check](phase1_navsim/results/DATA_REPORT.md)
<!-- headline:end -->

## Progress

| Stage | Status | Result |
|---|---|---|
| stage1/ | done | training fundamentals: loop, precision, data loading, DDP with restart |
| phase1_navsim/ | done | NAVSIM pipeline on 4x A100; official TransFuser checkpoints score 83.87 here (published 84.0); our 3 training runs 82.53; multi-GPU resume test 7/7; Hazelwood gallery below |

## Environment

    python3 -m venv ~/venvs/imagine
    source ~/venvs/imagine/bin/activate
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    pip install tensorboard

PyTorch built for CUDA 12.8 or newer is required for RTX 50-series GPUs.

## stage1/

Training fundamentals, built and measured before any driving model.

- toy_linear.py: minimal training loop on a noisy line
- toy_mlp.py: Dataset, DataLoader, nn.Module, train/validation split
- bench_precision.py: float32 vs bfloat16 autocast, speed and peak memory
- bench_loader.py: DataLoader num_workers scaling
- ddp_logged.py: two-process DistributedDataParallel (gloo, CPU) with
  atomic checkpoints, restart from checkpoint, TensorBoard logging and a
  per-run config.json

Run the DDP example:

    torchrun --nproc_per_node=2 stage1/ddp_logged.py --epochs 6 --run-dir runs/exp1

<!-- teaser:start -->
## Phase 1 in pictures: TransFuser driving in Hazelwood, Pittsburgh

Each row is one real 7-second moment from the navtest set, recorded in Pittsburgh's hilly Hazelwood neighborhood. **Left:** top-down view; the human driver's actual path and TransFuser's planned path for the next 4 seconds. **Right:** all 8 car cameras over the clip, with the top-down map in the middle.

| Plan: human vs TransFuser | 8 cameras |
|---|---|
| <img src="phase1_navsim/media/01_a479822714c6558b_plan.png" width="320"><br>`a479822714c6558b` | <img src="phase1_navsim/media/01_a479822714c6558b_cameras.gif" width="420"> |
| <img src="phase1_navsim/media/02_45c4158a235e514a_plan.png" width="320"><br>`45c4158a235e514a` | <img src="phase1_navsim/media/02_45c4158a235e514a_cameras.gif" width="420"> |
| <img src="phase1_navsim/media/03_c5fb72e3a0855c1b_plan.png" width="320"><br>`c5fb72e3a0855c1b` | <img src="phase1_navsim/media/03_c5fb72e3a0855c1b_cameras.gif" width="420"> |
| <img src="phase1_navsim/media/04_8e511022e0e95a13_plan.png" width="320"><br>`8e511022e0e95a13` | <img src="phase1_navsim/media/04_8e511022e0e95a13_cameras.gif" width="420"> |

All scenarios at a glance:

<img src="phase1_navsim/media/00_all_plans.png" width="100%">

<sub>Data: NAVSIM / OpenScene, built on nuPlan by Motional, used under CC BY-NC-SA 4.0 (non-commercial). Model: TransFuser trained by me on the RICS lab server. Made with `scripts/show_hazelwood.py`; gallery by `scripts/make_gallery.py`.</sub>
<!-- teaser:end -->
