"""BBH generation (scoring: evaluation/score_bbh.py, in the lm-eval 0.4.9.1 environment).

  prompts    : lm-eval 0.4.9.1 group `bbh_cot_fewshot` (27 subtasks, fixed 3-shot chain-of-thought exemplars), built by
               evaluation/build_prompts.py --task bbh_cot_fewshot (plain prompts: with a chat template the Instruct
               models open with a blank line and BBH's "\\n\\n" stop string ends the answer)
  generation : greedy, the task's stop list ["</s>", "Q", "\\n\\n"] + eos, 1024 new tokens (the task's max_gen_toks)
Alternative: evaluation/export_dense.py writes the k-bit model as a plain dense HF model, which lm-eval can run
directly (`lm_eval --model hf --model_args pretrained=<dir>,dtype=float16 --tasks bbh_cot_fewshot`).
Usage (from the repository root):
  python -m evaluation.bbh --base_model <hf> [--ckpt <dir> --bits k] --samples <prompts.jsonl> [--limit N] --out <json>
  (--limit N: the first N prompts of EACH subtask)
"""
import argparse
import json

from evaluation.generation import add_model_args, generate_all, greedy_config, load_model, setup_tokenizer


def main():
    p = argparse.ArgumentParser()
    add_model_args(p)
    a = p.parse_args()

    rows = [json.loads(line) for line in open(a.samples)]
    if a.limit:
        seen = {}
        rows = [r for r in rows if seen.setdefault(r["task"], []).append(1) or len(seen[r["task"]]) <= a.limit]
    kw = rows[0]["arguments"]["gen_args_0"]["arg_1"]
    assert all(r["arguments"]["gen_args_0"]["arg_1"] == kw for r in rows), "subtasks with different generation settings"

    tokenizer = setup_tokenizer(a.base_model)
    gen_config = greedy_config(a.base_model, kw["max_gen_toks"])
    model, device = load_model(a)
    print(f"ckpt={a.ckpt} bits={a.bits} n={len(rows)} until={kw['until']} gen_config={gen_config.to_diff_dict()}",
          flush=True)
    resps = generate_all(model, tokenizer, gen_config, [r["arguments"]["gen_args_0"]["arg_0"] for r in rows],
                         kw["until"], a.batch_size, device)

    recs = [dict(task=r["task"], doc_id=r["doc_id"], target=r["target"], resp=s) for r, s in zip(rows, resps)]
    res = dict(ckpt=a.ckpt, bits=a.bits, base_model=a.base_model, n=len(rows), max_new_tokens=kw["max_gen_toks"])
    json.dump(dict(result=res, samples=recs), open(a.out, "w"), indent=1)
    print(f"DONE\tbbh\tbits={a.bits}\tn={len(rows)} -> {a.out} (score with evaluation/score_bbh.py)", flush=True)


if __name__ == "__main__":
    main()
