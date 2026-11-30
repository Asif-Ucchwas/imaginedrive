#!/usr/bin/env bash
# TransFuser on 4x A100 with DDP: batch 64/GPU (256 total), 100 epochs,
# 16-bit mixed precision, lr 1e-4 (NAVSIM defaults). ~5 h.
# Usage: bash 04_train_transfuser.sh [SEED]   (default 0)
SEED=${1:-0}
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py \
  agent=transfuser_agent \
  experiment_name=training_transfuser_seed${SEED} \
  train_test_split=navtrain \
  use_cache_without_dataset=true \
  force_cache_computation=false \
  dataloader.params.num_workers=16 \
  seed=${SEED}
