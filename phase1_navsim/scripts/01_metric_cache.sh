#!/usr/bin/env bash
# PDMS metric cache for navtest (12,146 scenes). ~15 min with Ray on 96 threads.
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py \
  train_test_split=navtest \
  cache.cache_path=$NAVSIM_EXP_ROOT/metric_cache
