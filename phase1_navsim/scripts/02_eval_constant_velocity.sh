#!/usr/bin/env bash
# Sanity check of the whole pipeline. Expected PDMS: 20.6 (published).
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
  train_test_split=navtest \
  experiment_name=cv_agent
