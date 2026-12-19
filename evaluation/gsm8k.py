"""GSM8K: generation + scoring with lm-eval 0.4.9.1's `gsm8k` rules.

  prompts    : 5-shot prompts built by evaluation/build_prompts.py --task gsm8k (plain for base models; --chat for
               Instruct models), three few-shot seeds (1234, 42, 7) in the paper
  generation : greedy, stop at "Question:", "</s>", "<|im_end|>" + eos; --max_new_tokens 256 (paper: base models) or
               1024 (Instruct models with the chat template, whose step-by-step answers are longer)
  scoring    : strict-match ("#### N") and flexible-extract (last number), exact match with lm-eval's normalisation
Usage (from the repository root):
  python -m evaluation.gsm8k --base_model <hf> [--ckpt <dir> --bits k] --samples <prompts.jsonl> --out <json>
"""
import argparse
import json
import re

from evaluation.generation import add_model_args, generate_all, greedy_config, load_model, load_prompts, setup_tokenizer

UNTIL = ["Question:", "</s>", "<|im_end|>"]
STRICT = re.compile(r"#### (\-?[0-9\.\,]+)")
FLEX = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
IGNORE = [",", r"\$", r"(?s).*#### ", r"\.$"]


def _first_group(m):
    return next((g for g in m if g), "") if isinstance(m, tuple) else m


def extract(resp):
    st = STRICT.findall(resp)
    strict = _first_group(st[0]) if st else "[invalid]"
    fl = FLEX.findall(resp)
    flex = _first_group(fl[-1]) if fl else "[invalid]"
    return strict, flex


def norm(s):
    for r in IGNORE:
        s = re.sub(r, "", s)
    return s.lower()


def main():
    p = argparse.ArgumentParser()
    add_model_args(p)
    p.add_argument("--max_new_tokens", type=int, default=256)
    a = p.parse_args()

    tokenizer = setup_tokenizer(a.base_model)
    gen_config = greedy_config(a.base_model, a.max_new_tokens)
    docs = load_prompts(a.samples, a.limit)
    model, device = load_model(a)
    print(f"ckpt={a.ckpt} bits={a.bits} n={len(docs)} gen_config={gen_config.to_diff_dict()}", flush=True)
    resps = generate_all(model, tokenizer, gen_config, [d[1] for d in docs], UNTIL, a.batch_size, device)

    recs, n_s, n_f = [], 0, 0
    for (doc_id, prompt, target), r in zip(docs, resps):
        s, f = extract(r)
        ok_s, ok_f = norm(s) == norm(target), norm(f) == norm(target)
        n_s += ok_s
        n_f += ok_f
        recs.append(dict(doc_id=doc_id, resp=r, strict=s, flex=f, target=target, strict_ok=ok_s, flex_ok=ok_f))
    res = dict(ckpt=a.ckpt, bits=a.bits, base_model=a.base_model, n=len(docs), max_new_tokens=a.max_new_tokens,
               strict_match=n_s / len(docs), flexible_extract=n_f / len(docs))
    json.dump(dict(result=res, samples=recs), open(a.out, "w"), indent=1)
    print(f"RESULT\tgsm8k\tbits={a.bits}\tn={len(docs)}\tstrict={100 * res['strict_match']:.2f}"
          f"\tflexible={100 * res['flexible_extract']:.2f}", flush=True)


if __name__ == "__main__":
    main()
