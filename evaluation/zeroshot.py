"""Zero-shot evaluation with lm-eval 0.4.0 (lm-evaluation-harness's __main__.py, plus two changes):
  1. --aqlm_checkpoint_path (raw checkpoint dir, compact HF dir or Hub repo id): after the base model is loaded, its
     weights are replaced by the quantized model's dense weights with the first --num_codebooks codebooks (Hadamard
     rotation folded in; evaluation.dense.fill_dense). --bias ckpt (default) | base, see fill_dense. Without
     --aqlm_checkpoint_path the plain base model is evaluated.
  2. Gemma always gets a leading BOS token (lm_eval==0.4.0 never adds one); the first encoded context is checked to
     really start with BOS.
Paper setting: --model hf --model_args pretrained=<base>,dtype=float16,parallelize=True
  --tasks winogrande,piqa,hellaswag,arc_easy,arc_challenge --batch_size 8; average = acc_norm where available
  (arc_easy, arc_challenge, hellaswag, piqa), acc for winogrande.
Usage (from the repository root): python -m evaluation.zeroshot --model hf --model_args ... --tasks ...
  --aqlm_checkpoint_path <ckpt> --num_codebooks k --output_path results.json
"""

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Union

import numpy as np
from lm_eval import evaluator, utils
from lm_eval.api.registry import ALL_TASKS
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import include_path, initialize_tasks
from lm_eval.utils import make_table
from transformers import AutoModelForCausalLM

from evaluation.dense import fill_dense

# lm_eval==0.4.0 hardcodes add_special_tokens=False for all AutoModelForCausalLM models
# and has no add_bos_token option at all (that was only added in later lm-eval-harness
# releases, alongside a gemma-specific default of True). Gemma is documented to degrade
# sharply without a leading BOS token, so we force it back on for gemma/gemma2 here.
_GEMMA_MODEL_TYPES = ("gemma", "gemma2")
_original_encode_pair = HFLM._encode_pair
_bos_checked = False


def _encode_pair_with_gemma_bos(self, context: str, continuation: str):
    global _bos_checked
    if getattr(self._config, "model_type", None) not in _GEMMA_MODEL_TYPES:
        return _original_encode_pair(self, context, continuation)

    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]

    whole_enc = self.tok_encode(context + continuation, add_special_tokens=True)
    context_enc = self.tok_encode(context, add_special_tokens=True)
    context_enc_len = len(context_enc)
    continuation_enc = whole_enc[context_enc_len:]
    if not _bos_checked:
        _bos_checked = True
        print(f"[bos] gemma: first context tokens {context_enc[:3]}, bos_token_id={self.tokenizer.bos_token_id}", flush=True)
        assert context_enc[0] == self.tokenizer.bos_token_id, "BOS was not added"
    return context_enc, continuation_enc


HFLM._encode_pair = _encode_pair_with_gemma_bos


def _handle_non_serializable(o):
    if isinstance(o, np.int64) or isinstance(o, np.int32):
        return int(o)
    elif isinstance(o, set):
        return list(o)
    else:
        return str(o)


def parse_eval_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", "-m", default="hf", help="Name of model e.g. `hf`")
    parser.add_argument("--tasks", "-t", default=None, metavar="task1,task2",
                        help="To get full list of tasks, use the command lm-eval --tasks list")
    parser.add_argument("--model_args", "-a", default="",
                        help="Comma separated string arguments for model, e.g. `pretrained=EleutherAI/pythia-160m,dtype=float32`")
    parser.add_argument("--num_fewshot", "-f", type=int, default=None, metavar="N", help="Number of examples in few-shot context")
    parser.add_argument("--batch_size", "-b", type=str, default=1, metavar="auto|auto:N|N",
                        help="Acceptable values are 'auto', 'auto:N' or N, where N is an integer. Default 1.")
    parser.add_argument("--max_batch_size", type=int, default=None, metavar="N", help="Maximal batch size to try with --batch_size auto.")
    parser.add_argument("--device", type=str, default=None, help="Device to use (e.g. cuda, cuda:0, cpu).")
    parser.add_argument("--output_path", "-o", default=None, type=str, metavar="DIR|DIR/file.json",
                        help="The path to the output file where the result metrics will be saved.")
    parser.add_argument("--limit", "-L", type=float, default=None, metavar="N|0<N<1",
                        help="Limit the number of examples per task. If <1, limit is a percentage of the total number of examples.")
    parser.add_argument("--use_cache", "-c", type=str, default=None, metavar="DIR",
                        help="A path to a sqlite db file for caching model responses. `None` if not caching.")
    parser.add_argument("--decontamination_ngrams_path", default=None)  # TODO: not used
    parser.add_argument("--check_integrity", action="store_true", help="Whether to run the relevant part of the test suite for the tasks.")
    parser.add_argument("--write_out", "-w", action="store_true", default=False, help="Prints the prompt for the first few documents.")
    parser.add_argument("--log_samples", "-s", action="store_true", default=False,
                        help="If True, write out all model outputs and documents for per-sample measurement and post-hoc analysis.")
    parser.add_argument("--show_config", action="store_true", default=False, help="If True, shows the the full config of all tasks at the end.")
    parser.add_argument("--include_path", type=str, default=None, metavar="DIR", help="Additional path to include if there are external tasks to include.")
    parser.add_argument("--gen_kwargs", default=None, help="String arguments for model generation on greedy_until tasks.")
    parser.add_argument("--verbosity", "-v", type=str.upper, default="INFO", metavar="CRITICAL|ERROR|WARNING|INFO|DEBUG",
                        help="Controls the reported logging error level.")
    parser.add_argument("--aqlm_checkpoint_path", type=str, default=None,
                        help="Quantized checkpoint: raw dir (main.py --save), compact HF dir or Hub repo id.")
    parser.add_argument("--num_codebooks", type=int, default=None, help="Use only the first k codebooks (default: all).")
    parser.add_argument("--bias", choices=["ckpt", "base"], default="ckpt",
                        help="ckpt: the checkpoint's biases (the quantized model); base: keep the base model's biases "
                             "of the quantized linears, as the paper's zero-shot numbers did")
    return parser.parse_args()


def cli_evaluate(args: Union[argparse.Namespace, None] = None) -> None:
    if not args:
        # we allow for args to be passed externally, else we parse them ourselves
        args = parse_eval_args()
    if args.aqlm_checkpoint_path:
        aqlm_checkpoint_path = args.aqlm_checkpoint_path
        num_codebooks = args.num_codebooks
        bias = args.bias
        # Backup old init
        from_pretrained_old = AutoModelForCausalLM.from_pretrained

        # Define new init
        def from_pretrained_aqlm(*args, **kwargs):
            model = from_pretrained_old(*args, **kwargs)
            model = fill_dense(model, aqlm_checkpoint_path, num_codebooks, bias=bias)
            return model

        # Override init
        AutoModelForCausalLM.from_pretrained = staticmethod(from_pretrained_aqlm)

    eval_logger = utils.eval_logger
    eval_logger.setLevel(getattr(logging, f"{args.verbosity}"))
    eval_logger.info(f"Verbosity set to {args.verbosity}")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    initialize_tasks(args.verbosity)

    if args.limit:
        eval_logger.warning(" --limit SHOULD ONLY BE USED FOR TESTING." "REAL METRICS SHOULD NOT BE COMPUTED USING LIMIT.")
    if args.include_path is not None:
        eval_logger.info(f"Including path: {args.include_path}")
        include_path(args.include_path)

    if args.tasks is None:
        task_names = ALL_TASKS
    elif args.tasks == "list":
        eval_logger.info("Available Tasks:\n - {}".format("\n - ".join(sorted(ALL_TASKS))))
        sys.exit()
    else:
        if os.path.isdir(args.tasks):
            import glob

            task_names = []
            yaml_path = os.path.join(args.tasks, "*.yaml")
            for yaml_file in glob.glob(yaml_path):
                config = utils.load_yaml_config(yaml_file)
                task_names.append(config)
        else:
            tasks_list = args.tasks.split(",")
            task_names = utils.pattern_match(tasks_list, ALL_TASKS)
            for task in [task for task in tasks_list if task not in task_names]:
                if os.path.isfile(task):
                    config = utils.load_yaml_config(task)
                    task_names.append(config)
            task_missing = [task for task in tasks_list if task not in task_names and "*" not in task]

            if task_missing:
                missing = ", ".join(task_missing)
                eval_logger.error(f"Tasks were not found: {missing}\n{utils.SPACING}Try `lm-eval --tasks list` for list of available tasks")
                raise ValueError(f"Tasks not found: {missing}.")

    if args.output_path:
        path = Path(args.output_path)
        # check if file or 'dir/results.json' exists
        if path.is_file() or Path(args.output_path).joinpath("results.json").is_file():
            eval_logger.warning(f"File already exists at {path}. Results will be overwritten.")
            output_path_file = path.joinpath("results.json")
            assert not path.is_file(), "File already exists"
        # if path json then get parent dir
        elif path.suffix in (".json", ".jsonl"):
            output_path_file = path
            path.parent.mkdir(parents=True, exist_ok=True)
            path = path.parent
        else:
            path.mkdir(parents=True, exist_ok=True)
            output_path_file = path.joinpath("results.json")
    elif args.log_samples and not args.output_path:
        assert args.output_path, "Specify --output_path"

    eval_logger.info(f"Selected Tasks: {task_names}")

    results = evaluator.simple_evaluate(
        model=args.model,
        model_args=args.model_args,
        tasks=task_names,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        max_batch_size=args.max_batch_size,
        device=args.device,
        use_cache=args.use_cache,
        limit=args.limit,
        decontamination_ngrams_path=args.decontamination_ngrams_path,
        check_integrity=args.check_integrity,
        write_out=args.write_out,
        log_samples=args.log_samples,
        gen_kwargs=args.gen_kwargs,
    )

    if results is not None:
        if args.log_samples:
            samples = results.pop("samples")
        dumped = json.dumps(results, indent=2, default=_handle_non_serializable, ensure_ascii=False)
        if args.show_config:
            print(dumped)

        batch_sizes = ",".join(map(str, results["config"]["batch_sizes"]))

        if args.output_path:
            output_path_file.open("w").write(dumped)

            if args.log_samples:
                for task_name, config in results["configs"].items():
                    output_name = "{}_{}".format(re.sub("/|=", "__", args.model_args), task_name)
                    filename = path.joinpath(f"{output_name}.jsonl")
                    samples_dumped = json.dumps(samples[task_name], indent=2, default=_handle_non_serializable, ensure_ascii=False)
                    filename.open("w").write(samples_dumped)

        print(
            f"{args.model} ({args.model_args}), gen_kwargs: ({args.gen_kwargs}), limit: {args.limit}, num_fewshot: {args.num_fewshot}, "
            f"batch_size: {args.batch_size}{f' ({batch_sizes})' if batch_sizes else ''}"
        )
        print(make_table(results))
        if "groups" in results:
            print(make_table(results, "groups"))


if __name__ == "__main__":
    cli_evaluate()
