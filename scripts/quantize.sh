#!/bin/bash
# Quantize one model with the paper's settings (identical for every model and variant in the paper; only the model,
# the number of codebooks and the loss/rotation flags change).
#
# Usage: bash scripts/quantize.sh <model> <num_codebooks> <save_dir> [extra main.py flags]
#   <model>          Hugging Face ID or local path, e.g. Qwen/Qwen2.5-7B-Instruct
#   <num_codebooks>  M (8-bit codebooks, group size 8 -> M bits per weight at full precision)
#   extra flags      --alpha <preset|list>   Drop-by-Drop loss (35W, uni, 345W, 34W, 24W, 234W); omit = AQLM (Ind.)
#                    --no_hadamard           disable the block-Hadamard rotation
#
# Examples (see scripts/paper/ for every configuration in the paper):
#   DbyD (Had.+35W), 3/4/5 bits:  bash scripts/quantize.sh Qwen/Qwen2.5-7B-Instruct 5 ckpt/q7-35W --alpha 35W
#   DbyD (Had.+24W), 2/3/4 bits:  bash scripts/quantize.sh Qwen/Qwen2.5-7B-Instruct 4 ckpt/q7-24W --alpha 24W
#   AQLM (Ind.) 3x8, no rotation: bash scripts/quantize.sh Qwen/Qwen2.5-7B-Instruct 3 ckpt/q7-aqlm3 --no_hadamard
#
# Uses every visible GPU (CUDA_VISIBLE_DEVICES). The paper used 4x L40S (48 GB) for 7B+ models and 1-2 for the
# small ones; the number of GPUs only splits the work. --resume continues an interrupted run from the saved blocks.
set -euo pipefail
MODEL=$1; NCB=$2; SAVE=$3; shift 3
cd "$(dirname "$0")/.."
python main.py "$MODEL" wikitext2 \
  --nsamples=1024 --val_size=32 --model_seqlen=4096 \
  --num_codebooks="$NCB" --nbits_per_codebook=8 --in_group_size=8 --out_group_size=1 \
  --relative_mse_tolerance=0.01 --lr=1e-4 --steps_per_epoch=100 --init_max_iter=100 --beam_size=1 \
  --finetune_batch_size=32 --finetune_max_epochs=10 --finetune_early_stop=3 --finetune_keep_best --finetune_lr=1e-5 \
  --local_batch_size=1 --offload_activations --seed=0 \
  --resume --save "$SAVE" "$@"
