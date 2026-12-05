#!/usr/bin/env bash
# Phase 1 gate: a 4-GPU DDP job resumes cleanly from a checkpoint.
# Two uninterrupted runs (to measure launch-to-launch noise), a crashed run (hard exit after
# epoch 9), its relaunch, then a comparison: resuming must add no more difference than simply
# launching the same job twice. NCCL is pinned to one algorithm so reductions repeat exactly.
# Negative control: the same crash resumed WITHOUT optimizer state must be caught as different.
# Usage: bash resume_test.sh [NGPU] [OUT_DIR]      (defaults: 4, ~/runs/resume_test)
set -o pipefail
NGPU=${1:-4}
OUT=${2:-$HOME/runs/resume_test}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$HERE/resume_test_ddp.py
REPORT=$HERE/../results/RESUME_TEST.md
EPOCHS=20; CRASH=9

source ~/miniforge3/etc/profile.d/conda.sh
conda activate smoke
rm -rf "$OUT"; mkdir -p "$OUT"
export NCCL_ALGO=Ring NCCL_PROTO=Simple   # same all-reduce algorithm every launch

run() { torchrun --standalone --nproc_per_node=$NGPU "$PY" --epochs $EPOCHS "$@"; }

echo "== 1/5 reference run (uninterrupted)"
run --run-dir "$OUT/reference" 2>&1 | tee "$OUT/reference.log"
echo "== 2/5 second uninterrupted run (launch-to-launch noise)"
run --run-dir "$OUT/reference2" 2>&1 | tee "$OUT/reference2.log"
echo "== 3/5 crashed run (hard exit after epoch $CRASH)"
run --run-dir "$OUT/interrupted" --crash-at-epoch $CRASH 2>&1 | tee "$OUT/crash.log"
CRASH_RC=$?
echo "   torchrun exit code: $CRASH_RC (non-zero expected)"
cp -r "$OUT/interrupted" "$OUT/broken_resume"
echo "== 4/5 relaunch on the same folder"
run --run-dir "$OUT/interrupted" 2>&1 | tee "$OUT/resume.log"
echo "== 5/5 negative control: relaunch the same crash but drop the optimizer state"
run --run-dir "$OUT/broken_resume" --reset-optimizer 2>&1 | tee "$OUT/broken.log"

python - "$OUT" "$REPORT" "$NGPU" "$CRASH" "$CRASH_RC" << 'EOF'
import csv, sys, torch, datetime, json
out, report, ngpu, crash, rc = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
def rows(p): return {int(r["epoch"]): r for r in csv.DictReader(open(p))}
cfg = json.load(open(f"{out}/reference/config.json"))
ref, ref2, res, bad = (rows(f"{out}/{d}/metrics.csv") for d in ("reference", "reference2", "interrupted", "broken_resume"))
resumed = "RESUMED from checkpoint of epoch %d" % crash in open(f"{out}/resume.log").read()
crashed = "SIMULATED CRASH" in open(f"{out}/crash.log").read() and rc != 0
epochs_ok = sorted(res) == sorted(ref)
def loss_diff(x, y): return max(abs(float(x[e]["mean_loss"]) - float(y[e]["mean_loss"])) for e in x)
lr_diff = max(abs(float(ref[e]["lr"]) - float(res[e]["lr"])) for e in ref)
W = {d: torch.load(f"{out}/{d}/final_model.pt") for d in ("reference", "reference2", "interrupted", "broken_resume")}
def w_diff(a, b): return max((W[a][k] - W[b][k]).abs().max().item() for k in W[a])
noise_l, resume_l = loss_diff(ref, ref2), loss_diff(ref, res)
noise_w, resume_w = w_diff("reference", "reference2"), w_diff("reference", "interrupted")
bad_l, bad_w = loss_diff(ref, bad), w_diff("reference", "broken_resume")
exact = resume_l == 0.0 and resume_w == 0.0
# Pass if resuming adds nothing beyond launch noise, or (if GPU sums still differ in the last bits)
# stays under 1% of the error a genuinely broken resume causes.
ok_l = resume_l <= noise_l or resume_l < 0.01 * bad_l
ok_w = resume_w <= noise_w or resume_w < 0.01 * bad_w
checks = [
    ("Crashed run stopped after its checkpoint (non-zero exit)", crashed, f"exit code {rc}"),
    (f"Relaunch resumed at epoch {crash + 1}, not epoch 0", resumed, ""),
    ("Every epoch logged exactly once across both launches", epochs_ok, f"{len(res)} of {len(ref)} epochs"),
    ("Learning-rate schedule matches", lr_diff == 0.0, f"max difference {lr_diff:.3g}"),
    ("Loss after resume matches the uninterrupted run", ok_l,
     f"resume {resume_l:.3g}; clean-launch noise {noise_l:.3g}; broken resume {bad_l:.3g}"),
    ("Final weights after resume match the uninterrupted run", ok_w,
     f"resume {resume_w:.3g}; clean-launch noise {noise_w:.3g}; broken resume {bad_w:.3g}" + (" (bitwise identical)" if exact else "")),
    ("Test catches a broken resume (optimizer state dropped)", bad_l > 10 * max(resume_l, noise_l, 1e-12),
     f"loss difference {bad_l:.3g}"),
]
n_ok = sum(ok for _, ok, _ in checks)
lines = ["# Multi-GPU resume test", "",
         f"Run {datetime.datetime.now():%Y-%m-%d %H:%M}: DDP on {ngpu} processes ({cfg['backend']}; {', '.join(sorted(set(cfg['gpus']))) or 'CPU'}), 20 epochs, "
         f"hard exit after epoch {crash}, relaunch, compared with an uninterrupted run and a deliberately broken resume.",
         f"Result: **{n_ok} of {len(checks)} checks passed.**", "",
         "| Check | Result | Detail |", "|---|---|---|"]
lines += [f"| {c} | {'pass' if ok else 'FAIL'} | {d} |" for c, ok, d in checks]
lines += ["", "| Epoch | Loss, run A | Loss, run B (clean) | Loss, crashed + resumed | Loss, broken resume |", "|---|---|---|---|---|"]
lines += [f"| {e} | {float(ref[e]['mean_loss']):.7f} | {float(ref2[e]['mean_loss']):.7f} | {float(res[e]['mean_loss']):.7f} | {float(bad[e]['mean_loss']):.7f} |" for e in sorted(ref)]
lines += ["", "Script: `phase1_navsim/scripts/resume_test_ddp.py`, runner `resume_test.sh`. "
          "Checkpoints are written to a temporary file and renamed, so a crash never leaves a half-written checkpoint. "
          "A warm-up backward pass (no optimizer step) at every launch fixes DDP's gradient-bucket order, "
          "so a resumed run sums gradients in the same order as an uninterrupted one. "
          "Exact equality is the target; the broken-resume control shows how large a real resume bug looks."]
open(report, "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:4 + len(checks) + 3]))
EOF
