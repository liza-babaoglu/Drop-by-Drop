"""IFEval generation (scoring: evaluation/score_ifeval.py, in the lm-eval 0.4.9.1 environment). Instruct models only.

  prompts    : lm-eval 0.4.9.1 task `ifeval` (v4.0, 0-shot) with the model's chat template
               (evaluation/build_prompts.py --task ifeval --chat)
  generation : greedy, stop at eos only (the task's `until` is empty), 1280 new tokens (the task's max_gen_toks)
Usage (from the repository root):
  python -m evaluation.ifeval --base_model <hf> [--ckpt <dir> --bits k] --samples <prompts.jsonl> --out <json>
"""
import argparse
import json

from evaluation.generation import (
    STATE, add_model_args, generate_all, greedy_config, load_model, load_prompts, setup_tokenizer,
)

MAX_NEW = 1280  # lm-eval ifeval max_gen_toks


def main():
    p = argparse.ArgumentParser()
    add_model_args(p)
    a = p.parse_args()

    tokenizer = setup_tokenizer(a.base_model)
    STATE["add_special_tokens"] = False  # the chat-template prompts already carry their special tokens
    gen_config = greedy_config(a.base_model, MAX_NEW)
    docs = load_prompts(a.samples, a.limit)
    model, device = load_model(a)
    print(f"ckpt={a.ckpt} bits={a.bits} n={len(docs)} gen_config={gen_config.to_diff_dict()}", flush=True)
    resps = generate_all(model, tokenizer, gen_config, [d[1] for d in docs], [], a.batch_size, device)

    recs = [dict(doc_id=doc_id, resp=r) for (doc_id, _, _), r in zip(docs, resps)]
    res = dict(ckpt=a.ckpt, bits=a.bits, base_model=a.base_model, n=len(docs), max_new_tokens=MAX_NEW)
    json.dump(dict(result=res, samples=recs), open(a.out, "w"), indent=1)
    print(f"DONE\tifeval\tbits={a.bits}\tn={len(docs)} -> {a.out} (score with evaluation/score_ifeval.py)", flush=True)


if __name__ == "__main__":
    main()
