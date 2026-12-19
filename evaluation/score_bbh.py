"""Score BBH responses with lm-eval 0.4.9.1's own `bbh_cot_fewshot` rules: filter "get-answer" = RegexFilter
"(?<=the answer is )(.*)(?=.)" + take_first (fallback "[invalid]"), then exact_match with no normalisation (the task
config leaves ignore_case / ignore_punctuation off), aggregated over all 6,511 prompts (weight_by_size) and per subtask.
Reads evaluation/bbh.py outputs or lm-eval --log_samples files (a directory of samples_bbh_cot_fewshot_*.jsonl).
python evaluation/score_bbh.py <bbh result .json | lm-eval output dir> ...   (lm-eval 0.4.9.1 environment)
"""
import glob
import json
import os
import sys
from collections import defaultdict

from lm_eval.filters.extraction import RegexFilter

FILTER = RegexFilter(regex_pattern=r"(?<=the answer is )(.*)(?=.)", group_select=0, fallback="[invalid]")


def load(path):
    if os.path.isdir(path):  # lm-eval output dir: one samples file per subtask
        rows = []
        for f in glob.glob(os.path.join(path, "**", "samples_bbh_cot_fewshot_*.jsonl"), recursive=True):
            task = "bbh_cot_fewshot_" + os.path.basename(f).split("samples_bbh_cot_fewshot_")[1].rsplit("_20", 1)[0]
            for s in map(json.loads, open(f)):
                rows.append(dict(task=task, doc_id=s["doc_id"], target=s["target"], resp=s["resps"][0][0],
                                 lmeval_em=s.get("exact_match")))
        return rows, None
    d = json.load(open(path))
    return d["samples"], d


def score(rows):
    per = defaultdict(list)
    for r in rows:
        pred = FILTER.apply([[r["resp"]]], None)[0][0]  # take_first
        r["pred"] = pred
        r["em"] = float(pred == r["target"])
        per[r["task"]].append(r["em"])
    overall = 100 * sum(sum(v) for v in per.values()) / sum(len(v) for v in per.values())
    return overall, {t: 100 * sum(v) / len(v) for t, v in sorted(per.items())}


for path in sys.argv[1:]:
    rows, d = load(path)
    overall, per = score(rows)
    msg = f"{path} n={len(rows)} exact_match={overall:.2f}"
    if d is None and all(r.get("lmeval_em") is not None for r in rows):
        agree = sum(r["em"] == r["lmeval_em"] for r in rows)
        msg += f"  (agrees with lm-eval's per-sample exact_match on {agree}/{len(rows)})"
    print(msg)
    if d is not None:
        d["scores"] = {"exact_match": overall, "per_task": per}
        json.dump(d, open(path, "w"), indent=1)
