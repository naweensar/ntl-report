#!/bin/bash
cd ~/ntl
for cfg in "0 1536" "0 2048" "1 6144"; do set -- $cfg; rm -rf runs/bench14b
  PYTORCH_HIP_ALLOC_CONF=expandable_segments:False HIP_VISIBLE_DEVICES=1 NTL_TAG=bench14b NTL_MODEL=$HOME/ntl/models/Qwen3-14B-Base NTL_HINT=14b NTL_CKPT=$1 NTL_TOKBUDGET=$2 NTL_S1_MAX=100000 NTL_S1_MIN=5 NTL_LOGEVERY=40 NTL_FOLDS=none timeout 480 .venv/bin/python -u ntl_lora.py 2>&1 | grep -E "stage1 step|Traceback|Error" | tail -1 | sed "s/^/ckpt=$1 tok=$2 /"
done; rm -rf runs/bench14b
