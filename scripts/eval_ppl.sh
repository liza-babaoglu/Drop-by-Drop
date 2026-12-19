#!/bin/bash
# WikiText-2 and C4 perplexity of a quantized checkpoint using only its first k codebooks (context 4096).
# Usage: bash scripts/eval_ppl.sh <model> <checkpoint_dir> [k]     (k omitted = all codebooks)
set -euo pipefail
MODEL=$1; CKPT=$2; K=${3:-}
cd "$(dirname "$0")/.."
python main.py "$MODEL" wikitext2 --model_seqlen=4096 --load "$CKPT" --offload_activations \
  ${K:+--eval_num_codebooks "$K"}
