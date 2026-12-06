# ImagineDrive

Research code for a learning-based driving planner: a policy proposes
trajectories, a driving world model imagines their outcomes, and an
uncertainty gate rejects plans it does not trust. Planned evaluation on NAVSIM
and Bench2Drive. Work in progress.

## Progress

| Stage | Status | Result |
|---|---|---|
| stage1/ | done | training fundamentals: loop, precision, data loading, DDP with restart |
| phase1_navsim/ | in progress | NAVSIM pipeline on 4x A100; constant velocity 20.6 (= published); TransFuser seed 0 PDMS 83.1 (published 84.0) |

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
## Phase 1 in pictures

<img src="phase1_navsim/media/01_a479822714c6558b_plan.png" width="300"> <img src="phase1_navsim/media/01_a479822714c6558b_cameras.gif" width="420">

TransFuser's plan vs the human driver, Hazelwood, Pittsburgh. More in [phase1_navsim/README.md](phase1_navsim/README.md#seeing-it-drive-pittsburgh-hazelwood).

<sub>Data: NAVSIM / OpenScene, built on nuPlan by Motional, used under CC BY-NC-SA 4.0 (non-commercial). Model: TransFuser trained by me on the RICS lab server.</sub>
<!-- teaser:end -->
