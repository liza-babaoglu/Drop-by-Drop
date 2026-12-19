"""Write a quantized model at k codebooks as a plain dense HF model (fp16 safetensors + tokenizer), e.g. to run any
lm-eval version or task on it directly. Same dense weights as the in-memory evaluation (evaluation.dense.load_dense).
Note: the dense copy has the size of the FP16 model; it is for evaluation, not for deployment.

Usage (from the repository root):
  python -m evaluation.export_dense --base_model <hf> --ckpt <raw dir | HF dir | repo id> --bits 2 3 4 --out_root <dir>
  -> <out_root>/<k>bit
"""
import argparse
import os

import torch
from transformers import AutoTokenizer

from evaluation.dense import load_dense


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--bits", type=int, nargs="+", required=True)
    p.add_argument("--out_root", required=True)
    a = p.parse_args()
    for k in a.bits:
        model = load_dense(a.base_model, a.ckpt, k, dtype="float16")
        out = os.path.join(a.out_root, f"{k}bit")
        model.config.use_cache = True
        model.save_pretrained(out, safe_serialization=True)
        AutoTokenizer.from_pretrained(a.base_model).save_pretrained(out)
        print(f"[export] {a.ckpt} k={k} -> {out}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
