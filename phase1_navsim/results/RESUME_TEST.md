# Multi-GPU resume test

Run 2026-12-05 14:12: DDP on 4 processes (nccl; NVIDIA A100-PCIE-40GB), 20 epochs, hard exit after epoch 9, relaunch, compared with an uninterrupted run and a deliberately broken resume.
Result: **7 of 7 checks passed.**

| Check | Result | Detail |
|---|---|---|
| Crashed run stopped after its checkpoint (non-zero exit) | pass | exit code 1 |
| Relaunch resumed at epoch 10, not epoch 0 | pass |  |
| Every epoch logged exactly once across both launches | pass | 20 of 20 epochs |
| Learning-rate schedule matches | pass | max difference 0 |
| Loss after resume matches the uninterrupted run | pass | resume 0; clean-launch noise 0; broken resume 0.0165 |
| Final weights after resume match the uninterrupted run | pass | resume 0; clean-launch noise 0; broken resume 0.177 (bitwise identical) |
| Test catches a broken resume (optimizer state dropped) | pass | loss difference 0.0165 |

| Epoch | Loss, run A | Loss, run B (clean) | Loss, crashed + resumed | Loss, broken resume |
|---|---|---|---|---|
| 0 | 0.0485025 | 0.0485025 | 0.0485025 | 0.0485025 |
| 1 | 0.0113726 | 0.0113726 | 0.0113726 | 0.0113726 |
| 2 | 0.0110719 | 0.0110719 | 0.0110719 | 0.0110719 |
| 3 | 0.0109231 | 0.0109231 | 0.0109231 | 0.0109231 |
| 4 | 0.0107415 | 0.0107415 | 0.0107415 | 0.0107415 |
| 5 | 0.0105937 | 0.0105937 | 0.0105937 | 0.0105937 |
| 6 | 0.0107223 | 0.0107223 | 0.0107223 | 0.0107223 |
| 7 | 0.0105953 | 0.0105953 | 0.0105953 | 0.0105953 |
| 8 | 0.0104880 | 0.0104880 | 0.0104880 | 0.0104880 |
| 9 | 0.0104766 | 0.0104766 | 0.0104766 | 0.0104766 |
| 10 | 0.0103518 | 0.0103518 | 0.0103518 | 0.0268546 |
| 11 | 0.0103013 | 0.0103013 | 0.0103013 | 0.0101729 |
| 12 | 0.0102736 | 0.0102736 | 0.0102736 | 0.0101375 |
| 13 | 0.0102293 | 0.0102293 | 0.0102293 | 0.0101226 |
| 14 | 0.0101329 | 0.0101329 | 0.0101329 | 0.0101192 |
| 15 | 0.0101055 | 0.0101055 | 0.0101055 | 0.0101204 |
| 16 | 0.0100959 | 0.0100959 | 0.0100959 | 0.0100864 |
| 17 | 0.0100599 | 0.0100599 | 0.0100599 | 0.0100711 |
| 18 | 0.0100402 | 0.0100402 | 0.0100402 | 0.0100516 |
| 19 | 0.0100325 | 0.0100325 | 0.0100325 | 0.0100419 |

Script: `phase1_navsim/scripts/resume_test_ddp.py`, runner `resume_test.sh`. Checkpoints are written to a temporary file and renamed, so a crash never leaves a half-written checkpoint. A warm-up backward pass (no optimizer step) at every launch fixes DDP's gradient-bucket order, so a resumed run sums gradients in the same order as an uninterrupted one. Exact equality is the target; the broken-resume control shows how large a real resume bug looks.
