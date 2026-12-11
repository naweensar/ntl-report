#!/bin/bash
cd ~/ntl
for a in "lora14b int8 2" "lora8b none 2" "lora14b none 1"; do set -- $a
  PYTORCH_HIP_ALLOC_CONF=expandable_segments:False HIP_VISIBLE_DEVICES=1 timeout 1200 .venv/bin/python -u scripts/quant_test.py $1 $2 $3 2>&1 | grep -vE "^\(null\)|warn|Warn" | tail -3
done
echo DONE
