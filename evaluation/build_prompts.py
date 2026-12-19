"""Build the exact GSM8K / IFEval / BBH prompts lm-eval 0.4.9.1 would build, without generating (CPU only).
Run in the lm-eval 0.4.9.1 environment (requirements-lmeval.txt); the generation scripts read the output.

Same calls as lm_eval.evaluator: task.set_fewshot_seed(seed) then task.build_all_requests(apply_chat_template=...,
fewshot_as_multiturn=..., chat_template=<HFLM.apply_chat_template>), with HFLM's chat_template_args default
({"enable_thinking": None}). Output uses lm-eval's --log_samples layout (byte-identical prompts to lm-eval's own runs).

python evaluation/build_prompts.py --model <hf> --fewshot_seed 1234 [--chat] --out <jsonl>   (GSM8K, 5-shot; --chat for
  Instruct models = --apply_chat_template --fewshot_as_multiturn; paper seeds 1234, 42, 7)
python evaluation/build_prompts.py --task ifeval --model <hf> --chat --out <jsonl>   (0-shot)
python evaluation/build_prompts.py --task bbh_cot_fewshot --model <hf> --out <jsonl>   (27 subtasks, fixed 3-shot CoT
  exemplars per subtask; rows carry a "task" field)
"""
import argparse
import json
import os

import jinja2
from lm_eval.tasks import TaskManager, get_task_dict
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--fewshot_seed", type=int, default=1234)
p.add_argument("--chat", action="store_true", help="--apply_chat_template --fewshot_as_multiturn (Instruct models)")
p.add_argument("--out", required=True)
p.add_argument("--task", default="gsm8k", choices=["gsm8k", "ifeval", "bbh_cot_fewshot"])  # ifeval: 0-shot, so seed/multiturn have no effect
a = p.parse_args()

tok = AutoTokenizer.from_pretrained(a.model)
CHAT_ARGS = {"enable_thinking": None}  # HFLM default


def apply_chat_template(chat_history, add_generation_prompt=True):  # = HFLM.apply_chat_template
    kw = dict(tokenize=False, add_generation_prompt=add_generation_prompt,
              continue_final_message=not add_generation_prompt, **CHAT_ARGS)
    try:
        return tok.apply_chat_template(chat_history, **kw)
    except jinja2.exceptions.TemplateError:
        return tok.apply_chat_template([m for m in chat_history if m["role"] != "system"], **kw)


if a.task == "bbh_cot_fewshot":  # the group's 27 subtasks, each with its own config (num_fewshot 3, sampler first_n)
    import lm_eval
    import yaml
    grp = os.path.join(os.path.dirname(lm_eval.__file__), "tasks/bbh/cot_fewshot/_bbh_cot_fewshot.yaml")
    names = yaml.safe_load(open(grp))["task"]
else:
    names = [a.task]
if a.task == "ifeval":  # read the data file directly: the Hub's schema for this dataset needs a newer datasets version
    ifeval_file = "hf://datasets/google/IFEval@966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl"
    specs = [{"task": "ifeval", "dataset_path": "json", "dataset_kwargs": {"data_files": ifeval_file}}]
else:
    specs = names
tasks = get_task_dict(specs, TaskManager())
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
n_written = 0
with open(a.out, "w") as f:
    for name in names:
        task = tasks[name]
        if a.task != "bbh_cot_fewshot":
            task.set_config(key="num_fewshot", value=5 if a.task == "gsm8k" else 0)
        task.set_fewshot_seed(seed=a.fewshot_seed)
        task.build_all_requests(limit=None, rank=0, world_size=1, apply_chat_template=a.chat, fewshot_as_multiturn=a.chat,
                                chat_template=apply_chat_template if a.chat else None,
                                tokenizer_name=a.model.replace("/", "__") if a.chat else "")
        for inst in task.instances:
            ctx, gen_kwargs = inst.arguments
            row = {"doc_id": inst.doc_id, "target": task.doc_to_target(inst.doc),
                   "arguments": {"gen_args_0": {"arg_0": ctx, "arg_1": gen_kwargs}}}
            if a.task == "bbh_cot_fewshot":
                row["task"] = name
            f.write(json.dumps(row) + "\n")
            n_written += 1
print(f"wrote {n_written} prompts -> {a.out} (chat={a.chat}, fewshot_seed={a.fewshot_seed})")
