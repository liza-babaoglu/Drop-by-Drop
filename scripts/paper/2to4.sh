#!/bin/bash
# 2/3/4-bit regime: one 4x8 checkpoint with block-Hadamard rotation serving 2, 3 and 4 bits.
# Usage: bash scripts/paper/2to4.sh <model short name> <variant> [out_root]
#   model:   qwen2.5-0.5b qwen2.5-3b qwen2.5-7b qwen2.5-14b qwen2.5-32b gemma-2b mistral-7b llama-3.1-8b qwen3-0.6b qwen3-4b
#   variant: 24W   DbyD (Had.+24W):  alpha = (0, 1/2, 0, 1/2)
#            234W  DbyD (Had.+234W): alpha = (0, 1/3, 1/3, 1/3)
# The "+ M-FT" rows then add Matryoshka KL fine-tuning on top of this checkpoint (see finetune/).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/paper/models.sh
NAME=$1; VARIANT=$2; OUT_ROOT=${3:-checkpoints}
case $VARIANT in
  24W|234W) bash scripts/quantize.sh "$(model_path "$NAME")" 4 "$OUT_ROOT/$NAME-$VARIANT-4x8" --alpha "$VARIANT" ;;
  *) echo "unknown variant $VARIANT"; exit 1 ;;
esac
