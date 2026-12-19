"""Score IFEval responses with lm-eval 0.4.9.1's own rules (tasks/ifeval/utils.process_results + agg_inst_level_acc).
Reads evaluation/ifeval.py outputs or an lm-eval --log_samples file; writes the four lm-eval metrics into the result
json (key "scores") and prints them.
python evaluation/score_ifeval.py <ifeval result .json | lm-eval samples jsonl> ...   (lm-eval 0.4.9.1 environment,
  plus langdetect and immutabledict for IFEval's checks)
"""
import json
import sys

from datasets import load_dataset
from langdetect import DetectorFactory
from lm_eval.tasks.ifeval.utils import agg_inst_level_acc, process_results

DetectorFactory.seed = 0  # langdetect is randomized; fix it so the language checks give the same verdict every time

# lm-eval's test_split; doc_id = row index. Read from the data file itself: load_dataset("google/IFEval") takes its schema
# from the Hub, which now uses a feature type that the pinned datasets version does not know.
IFEVAL_FILE = "hf://datasets/google/IFEval@966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl"
DOCS = load_dataset("json", data_files=IFEVAL_FILE, split="train")
METRICS = ["prompt_level_strict_acc", "inst_level_strict_acc", "prompt_level_loose_acc", "inst_level_loose_acc"]


def responses(path):
    if path.endswith(".jsonl"):  # lm-eval --log_samples
        return {s["doc_id"]: s["resps"][0][0] for s in map(json.loads, open(path))}, None
    d = json.load(open(path))
    return {s["doc_id"]: s["resp"] for s in d["samples"]}, d


def score(resp):
    per = {m: [] for m in METRICS}
    rows = {}
    for i, r in sorted(resp.items()):
        out = process_results(DOCS[i], [r])
        rows[i] = out
        for m in METRICS:
            per[m].append(out[m])
    agg = {m: 100 * (agg_inst_level_acc(per[m]) if m.startswith("inst") else sum(per[m]) / len(per[m])) for m in METRICS}
    return agg, rows


for path in sys.argv[1:]:
    resp, d = responses(path)
    agg, rows = score(resp)
    print(path, f"n={len(resp)}", "  ".join(f"{m}={v:.2f}" for m, v in agg.items()))
    if d is not None:
        d["scores"] = agg
        for s in d["samples"]:
            s.update({m: rows[s["doc_id"]][m] for m in ("prompt_level_strict_acc", "prompt_level_loose_acc")})
        json.dump(d, open(path, "w"), indent=1)
