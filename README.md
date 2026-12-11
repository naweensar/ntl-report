# Naming the Author Model: code

Code behind the course report "Naming the Author Model" (Kaggle *Name That LLM*).

Kaggle submission notebook: https://www.kaggle.com/code/naweensarwari/name-that-llm-prompt-aware-stylometry
(The 0.6B runs A–H are public on Kaggle and are not included here.)

Scripts expect the project layout `~/ntl/{data,models,runs,lib}`; the trainer paths can be overridden with `NTL_*` environment variables.
Weights, data and checkpoints are not in this repo.

## Script → report item

| Script | Produces / supports |
|---|---|
| `ntl_lora.py` | LoRA fine-tuning (rank 16, all linear layers, bf16) of Qwen3-Embedding-4B / 8B and Qwen3-14B-Base. Stage 1 on the Open Pool + extra passages, stage 2 on train.csv folds (optionally mixed 1:1 with pool data via `NTL_MIX`), GroupKFold OOF predictions |
| `run_folds.sh` | Driver: stage 1 with resume, 5 folds, assembly, optional all-data model (`FULL=1`) |
| `scripts/queue1.sh` | The `lora4b_mix` run (stage 2 mixed 1:1 with pool) |
| `scripts/bench8b.sh`, `scripts/bench14b.sh` | Batch/checkpointing throughput benchmarks used to size 8B/14B training |
| `scripts/build_extra.py` | The 5,583 extra passages (dedup against train/pool) |
| `lib/textnorm.py` | Text normalisation applied to pool, train and test |
| `lib/typo_stats.py` | Typography rates before/after normalisation |
| `lib/lora_infer.py` | Inference loader: fp16 / 8-bit (int8) weights, split across 1–2 GPUs |
| `scripts/quant_test.py`, `scripts/quant_runs.sh` | 8-bit vs fp16 agreement check (e.g. 14B int8, 98.7% argmax agreement), load/inference timing |
| `scripts/fp16_probe.py` | Locates fp16 overflow in the 14B model (last-layer `down_proj`) |
| `scripts/t4_sim.py` | Simulated Kaggle T4 inference timing |

## Not yet in this repo (report items without code)

- Nested-CV blend of 4B/8B/14B (0.645 / 0.644): numbers exist, script does not
- Prompt-recovery evaluation under thinning (ARI, pairwise precision/recall, Table IV)
- Stylometry ablation (Table V) and thinning study (Fig. 2)
- Single-passage merge simulation (29% merged at tau = 0.85)
- Per-model statistics of train.csv (Table I)
- Figure scripts: thinning plot, confusion matrix, per-model recall plot
