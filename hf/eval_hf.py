"""Perplexity of a DbyD model loaded directly from its HF dir (hf.dbyd_hf.load_dbyd) with main.py's perplexity loop,
so the numbers match main.py --load on the raw checkpoint. The model is loaded once; each setting is applied with
model.set_bits (no reload).

Usage (from the repository root):
  python -m hf.eval_hf <hf_dir or repo id> --model_path <base model> --bits 3 4 5 \
      [--mixed '{"default": 3, "model.layers.0": 4}'] [--seqlen 4096] [--eval_tokens wikitext2=<tokens.pt> c4=<tokens.pt>]
--model_path is only used to build the WikiText-2 / C4 test sets (tokenizer) when --eval_tokens is not given.
"""
import argparse
import json

import torch

from hf.dbyd_hf import load_dbyd
from main import perplexity_eval
from src.datautils import get_loaders


def main():
    p = argparse.ArgumentParser()
    p.add_argument("hf_dir")
    p.add_argument("--model_path", default=None, help="base model (tokenizer), needed without --eval_tokens")
    p.add_argument("--seqlen", type=int, default=4096)
    p.add_argument("--bits", type=int, nargs="*", default=[])
    p.add_argument("--mixed", action="append", default=[], help="JSON dict for per-module bits")
    p.add_argument("--max_bits", type=int, default=None)
    p.add_argument("--eval_tokens", nargs="+", default=None, help="name=path of a saved [1, N] LongTensor of token ids")
    a = p.parse_args()
    assert a.bits or a.mixed, "give --bits and/or --mixed"
    assert a.eval_tokens or a.model_path, "give --eval_tokens or --model_path"

    torch.set_num_threads(min(16, torch.get_num_threads()))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    args = argparse.Namespace(
        model_seqlen=a.seqlen,
        devices=[torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())],
        offload_activations=True,
        wandb=False,
        dataset_name=None,
    )

    settings = [(str(k), k) for k in a.bits] + [(m, json.loads(m)) for m in a.mixed]
    need = max(list(a.bits) + [max(json.loads(m).values()) for m in a.mixed])
    model = load_dbyd(a.hf_dir, bits=settings[0][1], max_bits=a.max_bits or need)
    if model.config.model_type == "qwen3":  # perplexity_eval calls the layers one at a time (see src/qwen3_compat.py)
        from src.qwen3_compat import patch_qwen3_layers

        patch_qwen3_layers()
    print(f"loaded {a.hf_dir}: dtype {next(model.parameters()).dtype}, codebook levels read = {a.max_bits or need}")

    if a.eval_tokens is not None:
        eval_sets = [(name, torch.load(path)) for name, path in (item.split("=", 1) for item in a.eval_tokens)]
    else:
        eval_sets = [
            (name, get_loaders(name, seed=0, model_path=a.model_path, seqlen=a.seqlen, eval_mode=True))
            for name in ("wikitext2", "c4")
        ]
    for label, b in settings:
        model.set_bits(b)
        avg = model.bits_per_weight_summary()["avg_bits_codes_only"]
        print(f"bits={label}  (average {avg:.4f} bits per weight, codes only)")
        for name, testenc in eval_sets:
            args.dataset_name = name
            perplexity_eval(model, getattr(testenc, "input_ids", testenc), args)


if __name__ == "__main__":
    main()
