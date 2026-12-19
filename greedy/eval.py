"""Perplexity of a greedy-stacking checkpoint (greedy/stack.py output) with the first k codebooks of every layer, using
the same evaluation loop as main.py (main.perplexity_eval).

Usage (from the repository root):
  python -m greedy.eval --model_path <hf> --ckpt <greedy dir> --codebooks 3 4 5 [--seqlen 4096]
      [--eval_tokens wikitext2=<tokens.pt> c4=<tokens.pt>]
k = the base's number of codebooks evaluates the frozen base alone; each extra k adds one residual codebook.
Without --eval_tokens, WikiText-2 and C4 test sets are built with src.datautils.get_loaders, as main.py does.
"""
import argparse
import os

import torch

from greedy.modules import GreedyLinear, set_num_codebooks_greedy
from main import perplexity_eval
from src.datautils import get_loaders
from src.modelutils import get_layers, get_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--codebooks", type=int, nargs="+", required=True)
    p.add_argument("--seqlen", type=int, default=4096)
    p.add_argument("--eval_tokens", nargs="+", default=None, help="name=path of a saved [1, N] LongTensor of token ids")
    cli = p.parse_args()

    torch.set_num_threads(min(16, torch.get_num_threads()))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    args = argparse.Namespace(
        model_seqlen=cli.seqlen,
        devices=[torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())],
        offload_activations=True,
        wandb=False,
        dataset_name=None,
    )

    model = get_model(cli.model_path, None, "auto").train(False)
    layers = get_layers(model)
    for i in range(len(layers)):
        layers[i] = torch.load(os.path.join(cli.ckpt, f"{i}.pth"), map_location="cpu", weights_only=False)
    greedy = [m for m in model.modules() if isinstance(m, GreedyLinear)]
    assert greedy, f"no GreedyLinear layers in {cli.ckpt}"
    print(
        f"loaded {len(layers)} blocks, {len(greedy)} GreedyLinear layers, base codebooks "
        f"{sorted({m.base_num_codebooks for m in greedy})}, residuals {sorted({len(m.residuals) for m in greedy})}"
    )

    if cli.eval_tokens is not None:
        eval_sets = [item.split("=", 1) for item in cli.eval_tokens]
    else:
        eval_sets = [("wikitext2", None), ("c4", None)]
    for k in cli.codebooks:
        set_num_codebooks_greedy(model, k)
        print(f"evaluating with the first {k} codebooks of every layer")
        for name, token_file in eval_sets:
            if token_file is not None:
                testenc = torch.load(token_file)
            else:
                testenc = get_loaders(name, seed=0, model_path=cli.model_path, seqlen=cli.seqlen, eval_mode=True)
            args.dataset_name = name
            perplexity_eval(model, testenc, args)


if __name__ == "__main__":
    main()
