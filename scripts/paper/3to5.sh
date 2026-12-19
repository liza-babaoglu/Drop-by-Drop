#!/bin/bash
# 3/4/5-bit regime (main paper, Tables 1 and 7-9, Figures 5-6): every variant for one model.
# Usage: bash scripts/paper/3to5.sh <model short name> <variant> [out_root]
#   model:   qwen2.5-0.5b qwen2.5-3b qwen2.5-7b qwen2.5-14b qwen2.5-32b gemma-2b mistral-7b llama-3.1-8b qwen3-0.6b qwen3-4b
#   variant: aqlm3 aqlm4 aqlm5   AQLM (Ind.) at 3x8 / 4x8 / 5x8, no rotation.  AQLM (Drop) = aqlm5 evaluated at 3/4 codebooks
#            aqlm-had3 aqlm-had4 aqlm-had5   the same with block-Hadamard rotation
#            uni     DbyD (Uni.), 5x8, no rotation
#            35W     DbyD (35W), 5x8, no rotation
#            had-35W DbyD (Had.+35W), 5x8 -- the main DbyD model; one checkpoint serves 3, 4 and 5 bits
#            345W    ablation (Appendix G.2), 5x8, no rotation
#            34W     ablation (Appendix G.3), 4x8, no rotation
#            234W    ablation (Appendix G.3), 4x8, no rotation (the rotated 234W model is in 2to4.sh)
#            3W      ablation (Appendix G.2), 5x8, no rotation
# All runs calibrate on 1024 sequences. For a smaller calibration set call scripts/quantize.sh with --nsamples=128.
# Evaluate the result at k codebooks with:  bash scripts/eval_ppl.sh <model> <out_dir> <k>
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/paper/models.sh
NAME=$1; VARIANT=$2; OUT_ROOT=${3:-checkpoints}
MODEL=$(model_path "$NAME")
OUT=$OUT_ROOT/$NAME-$VARIANT
case $VARIANT in
  aqlm3|aqlm4|aqlm5)              bash scripts/quantize.sh "$MODEL" "${VARIANT#aqlm}" "$OUT" --no_hadamard ;;
  aqlm-had3|aqlm-had4|aqlm-had5)  bash scripts/quantize.sh "$MODEL" "${VARIANT#aqlm-had}" "$OUT" ;;
  uni)      bash scripts/quantize.sh "$MODEL" 5 "$OUT" --alpha uni --no_hadamard ;;
  35W)      bash scripts/quantize.sh "$MODEL" 5 "$OUT" --alpha 35W --no_hadamard ;;
  had-35W)  bash scripts/quantize.sh "$MODEL" 5 "$OUT" --alpha 35W ;;
  345W)     bash scripts/quantize.sh "$MODEL" 5 "$OUT" --alpha 345W --no_hadamard ;;
  34W)      bash scripts/quantize.sh "$MODEL" 4 "$OUT" --alpha 34W --no_hadamard ;;
  234W)     bash scripts/quantize.sh "$MODEL" 4 "$OUT" --alpha 0,0.333,0.333,0.333 --no_hadamard ;;
  3W)       bash scripts/quantize.sh "$MODEL" 5 "$OUT" --alpha 0,0,1,0,0 --no_hadamard ;;
  *) echo "unknown variant $VARIANT"; exit 1 ;;
esac
