"""Per-block bit-width selection with ONE DbyD checkpoint, at load time, no retraining.

Every quantized layer can use the first k of its codebooks, so each transformer block can get its own k
(src.aq.set_num_codebooks(block, k)). This script:
  1. sensitivity, on HELD-OUT data (WikiText-2 validation; evaluation/make_tokens.py --datasets wikitext2_validation):
     all blocks at k_low; for each block i alone at k_high, gain_i = ppl(all k_low) - ppl(block i at k_high)
  2. allocation: for a budget of m blocks at k_high (the rest at k_low; equal-size blocks, so the average is
     k_low + m/L codebooks), take the m blocks with the largest gain ("sensitivity")
  3. test perplexity (--eval_tokens) against the same budget with randomly chosen blocks (several seeds) and the uniform
     k_low / k_high models. The selection never sees test data.
Perplexity = exp(mean over windows of the window's mean next-token cross-entropy), 4096-token windows.

Usage (from the repository root):
  python -m evaluation.mixed_precision --model_path <hf> --ckpt <dir> --heldout_tokens <name>_wikitext2_validation.pt \
      --eval_tokens wikitext2=<file> c4=<file> --out results.json [--k_low 3 --k_high 4] [--budgets 9 18 27]
--ckpt is a raw checkpoint directory; convert a Hugging Face model or Hub repo id with hf.from_hf first.
"""
import argparse
import json
import math
import random
import time

import torch
import torch.nn.functional as F

from src.aq import set_num_codebooks
from src.modelutils import get_model

SEQ = 4096


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--heldout_tokens", required=True, help="token file used for the sensitivities")
    p.add_argument("--eval_tokens", nargs="+", required=True, help="name=path test token files")
    p.add_argument("--sens_windows", type=int, default=16, help="held-out windows used per sensitivity")
    p.add_argument("--budgets", type=int, nargs="+", default=None, help="blocks at k_high (default L/4, L/2, 3L/4)")
    p.add_argument("--random_seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--max_test_windows", type=int, default=None, help="for quick tests only")
    p.add_argument("--k_low", type=int, default=3)
    p.add_argument("--k_high", type=int, default=4)
    args = p.parse_args()
    KL, KH = args.k_low, args.k_high

    t0 = time.time()
    model = get_model(args.model_path, args.ckpt, "auto").train(False).cuda()
    layers = model.model.layers
    L = len(layers)
    print(f"loaded {L} blocks in {time.time() - t0:.0f}s", flush=True)

    def set_ks(ks):
        for layer, k in zip(layers, ks):
            set_num_codebooks(layer, k)

    def load(path):
        t = torch.load(path)
        return getattr(t, "input_ids", t).view(-1)

    @torch.no_grad()
    def ppl(ids, n=None):
        nw = ids.numel() // SEQ
        if n:
            nw = min(n, nw)
        nll = 0.0
        for w in range(nw):
            x = ids[w * SEQ : (w + 1) * SEQ].unsqueeze(0).cuda()
            logits = model(x).logits[:, :-1].float()
            nll += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1)).item()
        return math.exp(nll / nw)

    res = {"model": args.model_path, "ckpt": args.ckpt, "blocks": L, "sens_windows": args.sens_windows,
           "k_low": KL, "k_high": KH}

    # 1. sensitivity on held-out data
    held = load(args.heldout_tokens)
    set_ks([KL] * L)
    base = ppl(held, args.sens_windows)
    gains = []
    for i in range(L):
        ks = [KL] * L
        ks[i] = KH
        set_ks(ks)
        gains.append(base - ppl(held, args.sens_windows))
        print(f"sensitivity block {i:2d}: gain {gains[-1]:.4f}", flush=True)
    res.update(heldout_base_ppl=base, gains=gains)
    order = sorted(range(L), key=lambda i: -gains[i])

    # 2./3. allocation and test evaluation
    test = {name: load(path) for name, path in (item.split("=", 1) for item in args.eval_tokens)}

    def evaluate(name, ks):
        set_ks(ks)
        r = {ds: ppl(ids, args.max_test_windows) for ds, ids in test.items()}
        r.update(avg_codebooks=sum(ks) / L, blocks_at_high=[i for i, k in enumerate(ks) if k == KH])
        res.setdefault("test", {})[name] = r
        print(f"TEST {name:24s} avg_cb={r['avg_codebooks']:.3f}  "
              + "  ".join(f"{ds} {r[ds]:.4f}" for ds in test), flush=True)
        json.dump(res, open(args.out, "w"), indent=1)

    evaluate(f"uniform_{KL}", [KL] * L)
    evaluate(f"uniform_{KH}", [KH] * L)
    for m in args.budgets or [L // 4, L // 2, 3 * L // 4]:
        top = set(order[:m])
        evaluate(f"sensitivity_m{m}", [KH if i in top else KL for i in range(L)])
        for s in args.random_seeds:
            rnd = set(random.Random(s).sample(range(L), m))
            evaluate(f"random{s}_m{m}", [KH if i in rnd else KL for i in range(L)])
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
