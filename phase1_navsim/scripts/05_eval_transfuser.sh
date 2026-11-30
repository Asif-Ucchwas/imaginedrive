#!/usr/bin/env bash
# Score a TransFuser checkpoint on navtest. ~1.5 h.
# Usage: bash 05_eval_transfuser.sh /path/to/epoch=99-step=33300.ckpt [NAME]
# Hydra cannot parse '=' in a path, so the checkpoint is linked to a plain name.
# max_workers=16: each worker loads its own model on GPU 0; the default
# (one per CPU thread, ~96) runs out of GPU memory.
CKPT=$1
NAME=${2:-transfuser_agent_eval}
LINK=$NAVSIM_EXP_ROOT/${NAME}.ckpt
ln -sf "$CKPT" "$LINK"
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
  train_test_split=navtest \
  agent=transfuser_agent \
  worker=single_machine_thread_pool \
  worker.max_workers=16 \
  agent.checkpoint_path="$LINK" \
  experiment_name=$NAME
