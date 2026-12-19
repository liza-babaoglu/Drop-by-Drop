"""Save the perplexity test sets as token files, so every model and method is scored on identical tokens
(main.py --eval_tokens name=file, hf/eval_hf.py --eval_tokens, greedy/eval.py --eval_tokens).

The token streams are exactly what main.py builds itself (src.datautils.get_loaders, seed 0, eval_mode):
  WikiText-2: test split joined with "\\n\\n";  C4: the AQLM validation subset (256 x seqlen tokens).
Output: <out_dir>/<name>_wikitext2.pt and <name>_c4.pt, each a LongTensor [1, N].
wikitext2_validation (held-out, for choices that must not see the test set, e.g. evaluation/mixed_precision.py): the
WikiText-2 validation split, built the same way as the test split.

--bos_every_window: the first token of every seqlen window is replaced by the BOS token (it is never a target, so the
labels are unchanged). Used for Gemma, which is trained with a leading BOS (its perplexity without one is far worse).

Usage (from the repository root):
  python -m evaluation.make_tokens --model_path <hf> --name qwen05 --out_dir tokens [--seqlen 4096] [--bos_every_window]
"""
import argparse
import os

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from src.datautils import get_loaders


def wikitext2_validation(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)  # as src.datautils.get_loaders
    data = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    return tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--name", required=True, help="file prefix, e.g. the model's short name")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--seqlen", type=int, default=4096)
    p.add_argument("--datasets", nargs="+", default=["wikitext2", "c4"], help="wikitext2, c4, wikitext2_validation")
    p.add_argument("--bos_every_window", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    bos = AutoTokenizer.from_pretrained(a.model_path).bos_token_id if a.bos_every_window else None
    assert not a.bos_every_window or bos is not None, "tokenizer has no BOS token"
    for ds in a.datasets:
        if ds == "wikitext2_validation":
            ids = wikitext2_validation(a.model_path)
        else:
            ids = get_loaders(ds, seed=0, model_path=a.model_path, seqlen=a.seqlen, eval_mode=True)
        ids = getattr(ids, "input_ids", ids).clone()
        if bos is not None:
            ids[0, :: a.seqlen] = bos
        path = os.path.join(a.out_dir, f"{a.name}_{ds}.pt")
        torch.save(ids, path)
        print(f"{ds}: {ids.numel()} tokens, {ids.numel() // a.seqlen} windows of {a.seqlen} -> {path}")


if __name__ == "__main__":
    main()
