# Dev log

## 2026-11-27 to 2026-11-29: Phase 1 on the lab server

- Server access over the Lamar VPN; conda (Miniforge) in $HOME because there
  is no sudo. 4-GPU smoke test passed.
- NAVSIM download, 680 GB. NAVSIM's script stalled after chunk 1: `rm -r` on
  read-only files asked a yes/no question that went into the log file, so the
  job waited forever. Fix: `rm -rf` and `< /dev/null`
  (`phase1_navsim/scripts/00_download_navsim.sh`). Network ran at ~104 MB/s,
  but unpacking and copying one chunk at a time gave ~38 MB/s overall.
- Tools from conda `base` (git, tmux) are invisible inside other envs:
  installed git into the navsim env, linked tmux/git/htop into ~/.local/bin.
- Switched NAVSIM from main (v2, EPDMS) to branch v1.1 (PDMS), because the
  published navtest numbers are v1 PDMS.
- Constant velocity: PDMS 20.6, exactly the published value.
- TransFuser feature cache: 103,288 samples in ~15 min (94 GB).
- TransFuser training: 100 epochs on 4x A100, ~5 h.
- Scoring problems: Hydra cannot parse `=` in the checkpoint file name (fixed
  with a symlink); the default thread pool started ~96 workers that each loaded
  the model onto GPU 0 and ran out of memory (fixed with `worker.max_workers=16`).
- TransFuser seed 0: PDMS 83.1 vs published 84.0 (3-seed mean). Seed 1 training.
