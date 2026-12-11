#!/bin/bash
cd ~/ntl
while pgrep -f "run_folds.sh lora4b " >/dev/null || pgrep -f "after_pid.sh" >/dev/null; do sleep 60; done
cp -n runs/lora4b/lora4b_stage1.pt runs/lora4b_mix/lora4b_mix_stage1.pt
cp -n runs/lora4b/lora4b_pool_only_probs.npy runs/lora4b_mix/lora4b_mix_pool_only_probs.npy
./run_folds.sh lora4b_mix NTL_CKPT=0 NTL_TOKBUDGET=4096 NTL_S1_MAX=150000 NTL_S1_MIN=240 NTL_MIX=1.0
