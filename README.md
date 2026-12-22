# 💧 Drop by Drop (DbyD)

Code for **Multi-Bitwidth Quantization for LLMs Using Additive Codebooks** (ICLR 2027) by Liza Babaoglu, Shuangyi Chen
and Ashish Khisti. [[Paper](https://arxiv.org/abs/2606.12876)] 

DbyD trains **one** additively quantized LLM checkpoint that can be used at several bit-widths. Each weight matrix is
stored as M additive 8-bit codebooks over groups of 8 weights, so one codebook costs 1 bit per weight (plus the small
codebooks and scales). The codebooks are trained with a prefix-weighted loss, so dropping the last codebooks leaves a good lower-bit model. Nothing is retrained to change the bit-width. An optional
block-Hadamard rotation of the inputs is applied before quantization.

**Ready-made models are on the Hugging Face Hub: [huggingface.co/Drop-by-Drop](https://huggingface.co/Drop-by-Drop).** Load
them and switch their bit-width with `load_dbyd`; see [Quick start](#2-quick-start) and
[Load a model in Python](#load-a-model-in-python). You can also run evaluations and analysis on the quantized models
directly (perplexity, zero-shot, GSM8K, BBH, IFEval), no conversion to raw checkpoints needed. Enjoy!

**Contents:** [Install](#1-install) · [Quick start](#2-quick-start) · [Quantize](#3-quantize) ·
[Perplexity](#4-evaluate-perplexity) · [Hugging Face format](#5-hugging-face-format) ·
[Load a model in Python](#load-a-model-in-python) ·
[Matryoshka fine-tuning](#6-matryoshka-fine-tuning-m-ft) · [Greedy stacking](#7-greedy-stacking) ·
[Zero-shot and generation](#8-zero-shot-and-generation-tasks) · [Per-layer bits](#9-per-layer-bit-widths) ·
[GPU kernels](#10-gpu-kernels) · [Troubleshooting](#11-troubleshooting)

Run every command from the repository root.

## 1. Install

Python 3.12, CUDA 12.6. Three environments are needed for everything; most users need only the first.

| file | use it for |
|---|---|
| `requirements.txt` | quantization, fine-tuning, perplexity, zero-shot, generation, kernels |
| `requirements-qwen3.txt` | the same, for Qwen3 models (needs transformers 4.51) |
| `requirements-lmeval.txt` | building GSM8K/BBH/IFEval prompts and scoring BBH/IFEval (lm-eval 0.4.9.1) |

```bash
git clone https://github.com/liza-babaoglu/Drop-by-Drop.git && cd Drop-by-Drop
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
```

Models and datasets (WikiText-2, C4) are downloaded from the Hugging Face Hub. The paper used NVIDIA L40S GPUs (48 GB):
1–2 for the small models and 4 for 7B and larger.

## 2. Quick start

### Use a released model

No quantization needed: `load_dbyd` downloads the model from the Hub.

```python
from transformers import AutoTokenizer
from hf.dbyd_hf import load_dbyd

repo = "Drop-by-Drop/Qwen2.5-3B-DbyD-35W-3to5"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = load_dbyd(repo, bits=3, max_bits=5, device="cuda")      # start at 3 bits
inputs = tokenizer("The capital of France is", return_tensors="pt").to("cuda")
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=20)[0]))
model.set_bits(5)                                               # same model, now at 5 bits
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=20)[0]))
```

All models are at [huggingface.co/Drop-by-Drop](https://huggingface.co/Drop-by-Drop). The end of the name tells you which
bit-widths a model supports:

| name ends with | bits | method |
|---|---|---|
| `-DbyD-35W-3to5` | 3, 4, 5 | Hadamard + 35W |
| `-DbyD-24W-2to4-FT` | 2, 3, 4 | Hadamard + 24W, then Matryoshka fine-tuning |
| `-DbyD-234W-2to4-FT` | 2, 3, 4 | Hadamard + 234W, then Matryoshka fine-tuning |

Qwen2.5-32B is available as `35W` only. The Qwen3 models need the `requirements-qwen3.txt` environment.

### Quantize a model yourself

Quantize Qwen2.5-0.5B-Instruct to 5 codebooks with the main DbyD setting (Hadamard + 35W), then evaluate the same
checkpoint at 3, 4 and 5 bits:

```bash
bash scripts/quantize.sh Qwen/Qwen2.5-0.5B-Instruct 5 checkpoints/q05-35W --alpha 35W
for k in 3 4 5; do bash scripts/eval_ppl.sh Qwen/Qwen2.5-0.5B-Instruct checkpoints/q05-35W $k; done
```

To load your own checkpoint with `load_dbyd`, convert it to the Hugging Face format and pass the new folder instead of the
Hub name:

```bash
python -m hf.to_hf checkpoints/q05-35W checkpoints/q05-35W-hf
```

## 3. Quantize

`scripts/quantize.sh <model> <num_codebooks> <save_dir> [flags]` runs `main.py` with the paper's settings (WikiText-2
calibration, 1024 sequences of 4096 tokens, seed 0). It uses all visible GPUs and resumes an interrupted run.

Two flags select the method:

| flag | meaning |
|---|---|
| `--alpha <preset or list>` | the prefix weights α (DbyD). Omitted = plain AQLM loss |
| `--no_hadamard` | turn off the block-Hadamard rotation (on by default) |

| preset | α | codebooks | trained prefixes |
|---|---|---|---|
| `35W` | 0, 0, 1/2, 0, 1/2 | 5 | 3 and 5 bits (4 also works) |
| `345W` | 0, 0, 1/3, 1/3, 1/3 | 5 | 3, 4, 5 bits |
| `uni` | 1/5 each | 5 | 1 to 5 bits |
| `34W` | 0, 0, 1/2, 1/2 | 4 | 3, 4 bits |
| `24W` | 0, 1/2, 0, 1/2 | 4 | 2 and 4 bits (3 also works) |
| `234W` | 0, 1/3, 1/3, 1/3 | 4 | 2, 3, 4 bits |

Any other weights work as a list with one value per codebook, e.g. `--alpha 0,0.2,0.3,0.5` with 4 codebooks.

### Paper configurations

`scripts/paper/3to5.sh <model> <variant>` (3–5 bits) and `scripts/paper/2to4.sh <model> <variant>` (2–4 bits):

| method | script and variant |
|---|---|
| AQLM (Ind.), one model per bit-width | `3to5.sh … aqlm3`, `aqlm4`, `aqlm5` |
| AQLM (Drop), the 5-bit model with codebooks dropped | `aqlm5`, evaluated at 3 and 4 codebooks |
| AQLM (Ind.) with Hadamard | `aqlm-had3`, `aqlm-had4`, `aqlm-had5` |
| DbyD (Uni.) / DbyD (35W), no Hadamard | `uni` / `35W` |
| **DbyD (Had.+35W)**, main model | `had-35W` |
| loss ablations, no Hadamard (Appendix G.2, G.3) | `3to5.sh … 3W`, `345W`, `34W`, `234W` |
| DbyD (Had.+24W) / (Had.+234W) | `2to4.sh … 24W` / `234W` |

`<model>` is one of the short names below. Some are base models and some are instruction-tuned, so check the exact version:

| short name | Hugging Face model |
|---|---|
| `qwen2.5-0.5b` | `Qwen/Qwen2.5-0.5B-Instruct` |
| `qwen2.5-3b` | `Qwen/Qwen2.5-3B` |
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` |
| `qwen2.5-14b` | `Qwen/Qwen2.5-14B-Instruct` |
| `qwen2.5-32b` | `Qwen/Qwen2.5-32B-Instruct` |
| `gemma-2b` | `google/gemma-2b` |
| `mistral-7b` | `mistralai/Mistral-7B-v0.3` |
| `llama-3.1-8b` | `meta-llama/Llama-3.1-8B` |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` (needs `requirements-qwen3.txt`) |
| `qwen3-4b` | `Qwen/Qwen3-4B` (needs `requirements-qwen3.txt`) |

Example:

```bash
bash scripts/paper/3to5.sh qwen2.5-7b had-35W
```

Models are downloaded from the Hugging Face Hub. To use local copies, set `MODEL_ROOT=<dir>`; each folder in it must be
named like the part after the `/`, e.g. `<dir>/Qwen2.5-7B-Instruct`. Gemma and Llama need you to accept their license on the
Hub and log in (`huggingface-cli login`).

Every configuration calibrates on 1024 sequences; to use fewer, append e.g. `--nsamples=128` to `scripts/quantize.sh`.

Runs are seeded, but some GPU operations are not deterministic: repeating a run gives slightly different codes and
perplexities.

### Checkpoint format ("raw")

`<save_dir>` holds one `{i}.pth` per transformer block (a pickled module), `not_quantized_weights.pt` and `args.pt`.
Pickles can execute code, so only load raw checkpoints you trust; use the [Hugging Face format](#5-hugging-face-format)
for sharing.

## 4. Evaluate perplexity

```bash
bash scripts/eval_ppl.sh <model> <checkpoint_dir> 3     # 3 bits: use only the first 3 codebooks
bash scripts/eval_ppl.sh <model> <checkpoint_dir>       # no number: use every codebook in the checkpoint
```

This reports WikiText-2 and C4 perplexity at context 4096. To score several models on exactly the same tokens, save the
test sets once and pass them to any perplexity command with `--eval_tokens`:

```bash
python -m evaluation.make_tokens --model_path <model> --name mymodel --out_dir tokens
python main.py <model> wikitext2 --model_seqlen=4096 --load <checkpoint_dir> --eval_num_codebooks 3 \
  --eval_tokens wikitext2=tokens/mymodel_wikitext2.pt c4=tokens/mymodel_c4.pt
```

**Gemma:** add `--bos_every_window` to `make_tokens`. Gemma expects a BOS token at the start of every window; without it
its perplexity is far worse.

## 5. Hugging Face format

The compact format uses safetensors: codes are stored as 8-bit integers, one tensor per codebook, so a low-bit load reads
only the codebooks it needs. Conversion is lossless in both directions.

```bash
python -m hf.to_hf   <raw_dir> <hf_dir> --model_path <local base model dir>   # raw -> HF (also copies the tokenizer)
python -m hf.from_hf <hf_dir or repo id> <raw_dir>                            # HF -> raw
python -m hf.eval_hf <hf_dir or repo id> --model_path <model> --bits 3 4 5    # perplexity, one load
```

The released models convert to raw too, for example to use them with the per-layer bit search or M-FT:

```bash
python -m hf.from_hf Drop-by-Drop/Qwen2.5-3B-DbyD-35W-3to5 checkpoints/qwen2.5-3b-35w
```

They do not include the quantization settings (`args.pt`), which only `greedy` and `hf.compare_raw` read; loading,
evaluation and fine-tuning do not need them.

### Load a model in Python

`load_dbyd` (in `hf/dbyd_hf.py`) loads a checkpoint in the Hugging Face format, from a local directory or a Hub repo id, and
returns a normal `transformers` model. Convert a raw checkpoint with `hf.to_hf` first.

```python
from hf.dbyd_hf import load_dbyd

# run at 3 bits, but load all 5 codebooks so that the bit-width can change later
model = load_dbyd("<hf_dir or repo id>", bits=3, max_bits=5, device="cuda")
model.set_bits(5)                                    # switch to 5 bits without reloading

# load only what 2 bits need (less disk reading and memory; cannot go above 2 afterwards)
model = load_dbyd("<hf_dir or repo id>", bits=2, device="cuda")

# a different bit-width per layer: layer 0 at 4 bits, everything else at 3
model = load_dbyd("<hf_dir or repo id>", bits={"default": 3, "model.layers.0": 4}, device="cuda")
```

| argument | meaning |
|---|---|
| `bits` | codebooks to use: one number, or a dictionary per layer. Omitted = all |
| `max_bits` | how many codebooks to load into memory. `set_bits` can switch to any bit-width up to this number. If omitted, only the codebooks needed for `bits` are loaded |
| `device` | where to put the model. Omitted = CPU |

`hf/dbyd_hf.py` needs only torch, transformers, safetensors and huggingface_hub, so it can be copied into other projects.

## 6. Matryoshka fine-tuning (M-FT)

M-FT was added for the 2-bit regime: at 2 bits, quantization alone can leave a large gap to the higher bit-widths, and this
step closes much of it. It is an optional end-to-end step after quantization, meant for the 2–4-bit models (`24W`, `234W`).

Each step samples a prefix k with probability αₖ, runs the model with its
first k codebooks, and minimizes the KL divergence to the FP16 model's predictions. The codes stay frozen; codebooks,
scales, norms and biases are trained, so the bit-width and storage do not change.

```bash
# on a 24W checkpoint
python -m finetune.matryoshka_ft --model_path <model> --ckpt <raw_dir> --out <raw_dir>-FT --prefixes 2,3,4 --alpha 0.5,0,0.5
# on a 234W checkpoint
python -m finetune.matryoshka_ft --model_path <model> --ckpt <raw_dir> --out <raw_dir>-FT --prefixes 2,3,4 --alpha 0.333333,0.333333,0.333334
```

Here `--alpha` has one value per entry of `--prefixes`. The defaults are the settings we used: learning rate 1e-5, one epoch over
1024 WikiText-2 sequences (32 held out), gradient accumulation 8. The output is a normal raw checkpoint.

For large models, add `--grad_ckpt`, put the FP16 teacher on its own GPUs (`--student_devices cuda:0,cuda:1
--teacher_devices cuda:2,cuda:3`), and use `--state <file>` to make the run resumable.

## 7. Greedy stacking

Our second way to build a multi-bit-width model, without a prefix loss: start from a plain AQLM model, freeze it, and fit one
extra codebook at a time to the remaining error. The lower bit-widths stay exactly as they were, and more bits can be added
to an existing model later.

```bash
bash scripts/quantize.sh <model> 2 ckpt/base2                                                    # 2-bit base
python -m greedy.stack --model_path <model> --base ckpt/base2 --prev ckpt/base2   --out ckpt/greedy3   # 3rd codebook
python -m greedy.stack --model_path <model> --base ckpt/base2 --prev ckpt/greedy3 --out ckpt/greedy4   # 4th codebook
python -m greedy.eval  --model_path <model> --ckpt ckpt/greedy4 --codebooks 2 3 4
```

It works with and without Hadamard (it follows the base). Evaluate raw greedy checkpoints with `greedy.eval`, not
`main.py --load`. They can be fine-tuned with M-FT, and converted to the Hugging Face format like any other checkpoint
(section 5): `hf.eval_hf`, `load_dbyd` and the tasks in section 8 then work from the base's bit-width up to the total
(2 to 4 above). Each added codebook keeps its own scales, so the GPU kernels (section 10) do not support them.

## 8. Zero-shot and generation tasks

All of these accept `<ckpt>` as a raw directory, a Hugging Face directory or a Hub repo id. They expand the first k
codebooks into an ordinary dense FP16 model in memory, so they measure accuracy, not speed or memory use.

**Zero-shot** (lm-eval 0.4.0):

```bash
python -m evaluation.zeroshot --model hf --model_args pretrained=<model>,dtype=float16 \
  --tasks winogrande,piqa,hellaswag,arc_easy,arc_challenge --batch_size 8 \
  --aqlm_checkpoint_path <ckpt> --num_codebooks 3 --output_path results.json
```

The paper averages `acc_norm` over the tasks that have it, and `acc` for WinoGrande. The paper's runs kept the base
model's bias vectors; add `--bias base` to reproduce them exactly. The default (`--bias ckpt`) uses the checkpoint's own
biases and changes the average by at most 0.05 points.

**GSM8K, BBH, IFEval.** Build the prompts once per model, and score BBH and IFEval, in the `requirements-lmeval.txt`
environment; generate in the main one.

```bash
# 1. prompts (lm-eval environment). --chat applies the chat template, for Instruct models
python evaluation/build_prompts.py --task gsm8k --model <model> --fewshot_seed 1234 [--chat] --out gsm8k.jsonl
python evaluation/build_prompts.py --task bbh_cot_fewshot --model <model> --out bbh.jsonl
python evaluation/build_prompts.py --task ifeval --model <model> --chat --out ifeval.jsonl

# 2. generate (main environment). Leave out --ckpt and --bits for the FP16 model
python -m evaluation.gsm8k  --base_model <model> --ckpt <ckpt> --bits 3 --samples gsm8k.jsonl  --out gsm8k_3bit.json
python -m evaluation.bbh    --base_model <model> --ckpt <ckpt> --bits 3 --samples bbh.jsonl    --out bbh_3bit.json
python -m evaluation.ifeval --base_model <model> --ckpt <ckpt> --bits 3 --samples ifeval.jsonl --out ifeval_3bit.json

# 3. score BBH and IFEval (lm-eval environment). GSM8K prints its score directly
python evaluation/score_bbh.py bbh_3bit.json
python evaluation/score_ifeval.py ifeval_3bit.json
```

Settings we used: greedy decoding, FP16, batch size 8. GSM8K is 5-shot, averaged over few-shot seeds 1234, 42 and 7, with
`--max_new_tokens 256` for base models and `1024` with `--chat` for Instruct models. IFEval is for Instruct models only.

**Any other benchmark:** export a dense model and use your own tools on it.

```bash
python -m evaluation.export_dense --base_model <model> --ckpt <ckpt> --bits 3 4 5 --out_root dense   # dense/3bit, ...
```

## 9. Per-layer bit-widths

Each block can use a different number of codebooks from the same checkpoint. This script measures on held-out data how much
each block gains from one more codebook, gives the extra codebook to the most sensitive blocks, and compares the result
with random choices:

```bash
python -m evaluation.make_tokens --model_path <model> --name mymodel --out_dir tokens --datasets wikitext2 c4 wikitext2_validation
python -m evaluation.mixed_precision --model_path <model> --ckpt <raw_dir> --k_low 3 --k_high 4 \
  --heldout_tokens tokens/mymodel_wikitext2_validation.pt \
  --eval_tokens wikitext2=tokens/mymodel_wikitext2.pt c4=tokens/mymodel_c4.pt --out mixed.json
```

It needs a raw checkpoint (convert with `hf.from_hf` if necessary). To run a chosen assignment, pass it to `load_dbyd` as
in [section 5](#5-hugging-face-format).

## 10. GPU kernels

`kernels/` has CUDA kernels for batch-1 matrix-vector products directly on the compressed weights:

- `codeNx8_kernel`: 3, 4 or 5 codebooks, no rotation.
- `codeNx8_had_kernel`: the same with the Hadamard rotation fused in. Codes are packed once; the number of active
  codebooks is chosen at run time.

They compile on first use (`nvcc` must be on the path). The evaluation scripts above do not use them.

```bash
python -m kernels.test_codeNx8                                  # correctness against dequantize + matmul
python -m kernels.test_codeNx8_had [--checkpoint <raw_dir>]     # same, optionally on a real Hadamard checkpoint
python -m kernels.bench_codeNx8_had --json results_had.json     # latency against dense FP16 (cuBLAS)
python -m kernels.bench_codeNx8     --json results.json
```

"Hot" timings have the data in the L2 cache; "cold" timings flush it before every call (`--flush dirty`, as in the paper).

## 11. Troubleshooting

- **Out of memory while quantizing:** use more GPUs, or lower `--finetune_batch_size` / `--nsamples` by adding them at the
  end of the `quantize.sh` command (this changes the results).
- **`model_type qwen3` not recognized:** use the `requirements-qwen3.txt` environment.
- **`No module named 'src'` when loading a raw checkpoint:** run the command from the repository root. Raw checkpoints can
  only be opened when Python can find this repository's `src/` folder. To share a model, convert it to the
  [Hugging Face format](#5-hugging-face-format), which stores only the weights and settings.
- **No internet on the compute nodes:** download models and datasets first, or save tokens with `evaluation.make_tokens`
  and pass `--eval_tokens`.

## Repository layout

| path | contents |
|---|---|
| `main.py`, `aq_engine.py`, `src/` | quantization and perplexity (AQLM plus the DbyD loss, rotation and prefix evaluation) |
| `scripts/`, `scripts/paper/` | commands with the paper's settings |
| `hf/` | Hugging Face format: convert, load, evaluate |
| `finetune/` | Matryoshka fine-tuning |
| `greedy/` | greedy stacking |
| `evaluation/` | token files, zero-shot, GSM8K, BBH, IFEval, dense export, per-layer bits |
| `kernels/` | CUDA kernels, tests and benchmarks |

## Credits

DbyD extends [AQLM](https://github.com/Vahe1994/AQLM) by Egiazarian et al. `main.py`, `aq_engine.py` and `src/` are
modified versions of AQLM's code.

## Citation

```bibtex
@inproceedings{babaoglu2027multibitwidth,
  title={Multi-Bitwidth Quantization for {LLMs} Using Additive Codebooks},
  author={Liza Babaoglu and Shuangyi Chen and Ashish Khisti},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  eprint={2606.12876},
  archivePrefix={arXiv}
}
```
