"""Shared generation code for GSM8K / BBH / IFEval (evaluation/gsm8k.py, bbh.py, ifeval.py).

Prompts are the exact ones lm-eval 0.4.9.1 builds (evaluation/build_prompts.py, lm-eval's --log_samples layout), and
generation follows lm-eval's HFLM.generate_until: greedy, the base model's generation_config, left-padded batches
sorted longest first, stop strings = the task's `until` + the model's eos, prompts tokenized without special tokens
except for Gemma (lm-eval forces a BOS there). Every model / bit-width answers the same prompts with the same settings
(fp16, batch 8 in the paper); only the model differs.
"""
import json
import time

import torch

STATE = {"add_special_tokens": False}  # set per model by setup_tokenizer (lm-eval: True only for Gemma)


def add_model_args(p):
    p.add_argument("--base_model", required=True, help="the FP16 base model (tokenizer, generation_config)")
    p.add_argument("--ckpt", default=None, help="quantized checkpoint: raw dir, compact HF dir or Hub repo id; "
                                                "omit to evaluate the FP16 base model")
    p.add_argument("--bits", type=int, default=None, help="number of codebooks to use (default: all)")
    p.add_argument("--dtype", default="float16", choices=["float16", "auto"],
                   help="float16 (paper) or the model's own dtype")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--last_logits_only", action="store_true",
                   help="feed the LM head only the last position at prefill (generate() reads only that one); "
                        "saves memory on long prompts with transformers 4.44, identical next-token logits")
    p.add_argument("--samples", required=True, help="prompt file from evaluation/build_prompts.py")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", required=True)


def setup_tokenizer(base_model):
    from transformers import AutoConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    STATE["add_special_tokens"] = "gemma" in getattr(AutoConfig.from_pretrained(base_model), "model_type", "")
    return tokenizer


def greedy_config(base_model, max_new_tokens):
    from transformers import GenerationConfig

    gen_config = GenerationConfig.from_pretrained(base_model)
    gen_config.do_sample = False
    gen_config.temperature = None
    gen_config.top_p = None
    gen_config.top_k = None
    gen_config.max_new_tokens = max_new_tokens
    gen_config.max_length = None
    return gen_config


def load_model(a):
    """The FP16 base model, or the quantized model at `bits` codebooks as an equivalent dense model."""
    if a.ckpt is None:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(a.base_model, torch_dtype=torch.float16, device_map="cuda")
        return model.eval(), torch.device("cuda")
    from evaluation.dense import load_dense

    model = load_dense(a.base_model, a.ckpt, a.bits, dtype=a.dtype)
    if a.last_logits_only:
        model.lm_head.register_forward_pre_hook(
            lambda mod, args: (args[0][:, -1:, :],) if args[0].dim() == 3 and args[0].shape[1] > 1 else None
        )
    return model, torch.device("cuda")


def load_prompts(path, limit=None):
    """[(doc_id, prompt, target)] from an lm-eval --log_samples style file, sorted by doc_id."""
    docs = {}
    for line in open(path):
        s = json.loads(line)
        args = s["arguments"]
        if isinstance(args, dict):  # lm-eval >= 0.4.3: {"gen_args_0": {"arg_0": prompt, "arg_1": kwargs}}
            prompt = args["gen_args_0"]["arg_0"]
        else:  # older: [[prompt, kwargs]]
            prompt = args[0][0]
        docs[s["doc_id"]] = (prompt, s["target"])
    ids = sorted(docs)[:limit] if limit else sorted(docs)
    return [(i, *docs[i]) for i in ids]


@torch.no_grad()
def generate_all(model, tokenizer, gen_config, prompts, until, batch_size, device):
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    until = list(until) + [tokenizer.decode([tokenizer.eos_token_id], skip_special_tokens=False)]
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))  # long first, like lm-eval
    outs = [None] * len(prompts)
    t0 = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b : b + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=STATE["add_special_tokens"])
        enc = {k: v.to(device) for k, v in enc.items()}
        gen = model.generate(**enc, generation_config=gen_config, stop_strings=until, tokenizer=tokenizer,
                             pad_token_id=tokenizer.pad_token_id, use_cache=True)
        for j, i in enumerate(idx):
            s = tokenizer.decode(gen[j, enc["input_ids"].shape[1] :].tolist(), skip_special_tokens=True)
            for term in until:
                if term:
                    s = s.split(term)[0]
            outs[i] = s
        print(f"  {min(b + batch_size, len(order))}/{len(order)} done ({time.time() - t0:.0f}s)", flush=True)
    return outs
