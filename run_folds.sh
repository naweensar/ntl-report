#!/bin/bash
# usage: run_folds.sh TAG [extra env assignments...]
# Stage 1 runs in attempts of S1_TIMEOUT seconds that resume from {tag}_stage1_ckpt.pt; then one process per fold
# (FOLD_TIMEOUT each, 3 tries); then assembles run.json; then (if FULL=1) the all-data model.
TAG=$1; shift
cd ~/ntl
COMMON=(PYTORCH_HIP_ALLOC_CONF=expandable_segments:False HIP_VISIBLE_DEVICES=${GPU:-1} NTL_TAG=$TAG)
for try in $(seq 1 ${S1_TRIES:-12}); do
  [ -f runs/$TAG/${TAG}_stage1.pt ] && break
  echo "=== stage1 attempt $try $(date)"
  timeout ${S1_TIMEOUT:-14400} env "$@" "${COMMON[@]}" NTL_FOLDS=none .venv/bin/python -u ntl_lora.py
done
[ -f runs/$TAG/${TAG}_stage1.pt ] || { echo "=== stage1 failed $(date)"; exit 1; }
for k in 0 1 2 3 4; do
  for try in 1 2 3; do
    [ -f runs/$TAG/${TAG}_oofpart$k.npy ] && break
    echo "=== fold $k try $try $(date)"
    timeout ${FOLD_TIMEOUT:-5400} env "$@" "${COMMON[@]}" NTL_FOLDS=$k .venv/bin/python -u ntl_lora.py
  done
done
echo "=== assemble $(date)"
env "$@" "${COMMON[@]}" NTL_FOLDS=none .venv/bin/python -u ntl_lora.py
if [ "${FULL:-0}" = 1 ]; then
  for try in 1 2 3; do
    [ -f runs/$TAG/${TAG}_full.pt ] && break
    echo "=== full-data model try $try $(date)"
    timeout ${FOLD_TIMEOUT:-5400} env "$@" "${COMMON[@]}" NTL_FOLDS=full .venv/bin/python -u ntl_lora.py
  done
fi
echo "=== finished $(date)"
