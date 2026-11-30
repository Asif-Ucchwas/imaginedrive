#!/usr/bin/env bash
# Precompute TransFuser features/targets for navtrain once (103,288 samples,
# ~15 min, 94 GB) so training never decodes raw sensors.
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_dataset_caching.py \
  agent=transfuser_agent \
  experiment_name=training_transfuser_agent \
  train_test_split=navtrain
