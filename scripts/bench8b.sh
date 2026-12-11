#!/bin/bash
cd ~/ntl
for cfg in "0 2048" "0 3072" "1 8192" "1 16384"; do set -- $cfg; rm -rf runs/bench8b
  HIP_VISIBLE_DEVICES=1 NTL_TAG=bench8b NTL_MODEL=$HOME/ntl/models/Qwen3-Embedding-8B NTL_HINT=8b NTL_CKPT=$1 NTL_TOKBUDGET=$2 NTL_S1_MAX=100000 NTL_S1_MIN=5 NTL_LOGEVERY=40 NTL_FOLDS=none timeout 420 .venv/bin/python -u ntl_lora.py 2>&1 | grep -E "step (80|160|240)|out of memory|OutOfMemory" | tail -1 | sed "s/^/ckpt=$1 tok=$2 /"
done; rm -rf runs/bench8b
