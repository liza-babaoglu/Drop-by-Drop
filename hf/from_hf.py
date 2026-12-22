"""Compact HF-style dir (written by hf/to_hf.py)  ->  raw DbyD/AQLM checkpoint dir, loadable by main.py --load,
finetune/matryoshka_ft.py --ckpt and the evaluation scripts.

Each layer is rebuilt by constructing the decoder layer class recorded in config.json (so the rotary caches are
recomputed exactly as at load time), then replacing every quantized linear with a QuantizedLinear whose
QuantizedWeight is created WITHOUT running its __init__ (which would re-run k-means), from the stored tensors.
Greedy-stacking layers (format version 2) are rebuilt as greedy.modules.GreedyLinear (base + residual codebooks).

Usage (from the repository root): python -m hf.from_hf <hf_dir or repo id> <raw_out_dir>

args.pt (the quantization settings) is written only if the HF dir has dbyd_args.json. The released models do not;
args.pt is read only by greedy/stack.py (--base) and hf/compare_raw.py, not by loading or evaluation.
"""
import argparse
import importlib
import json
import os
import shutil

import torch
import torch.nn as nn
from safetensors.torch import load_file

import transformers

from greedy.modules import GreedyLinear
from src.aq import QuantizedLinear, QuantizedWeight

DT = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
ID = {"torch.int32": torch.int32, "torch.int64": torch.int64, "torch.int16": torch.int16, "torch.uint8": torch.uint8,
      "torch.int8": torch.int8}


def unjson(v):
    if isinstance(v, dict) and set(v) == {"__device__"}:
        return torch.device(v["__device__"])
    if isinstance(v, dict) and set(v) == {"__dtype__"}:
        return getattr(torch, v["__dtype__"].replace("torch.", ""))
    if isinstance(v, list):
        return [unjson(x) for x in v]
    if isinstance(v, dict):
        return {k: unjson(x) for k, x in v.items()}
    return v


def load_tensors(d):
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(idx):
        out = {}
        for fn in sorted(set(json.load(open(idx))["weight_map"].values())):
            out.update(load_file(os.path.join(d, fn)))
        return out
    return load_file(os.path.join(d, "model.safetensors"))


def make_qweight(meta, codes, codebooks, scales):
    qw = QuantizedWeight.__new__(QuantizedWeight)
    nn.Module.__init__(qw)
    for k in ("out_features", "in_features", "out_group_size", "in_group_size", "num_codebooks",
              "nbits_per_codebook", "codebook_size", "codebook_value_nbits", "codebook_value_num_groups"):
        setattr(qw, k, meta[k])
    qw.codebook_value_clusters = None
    qw.scales = qw.scales_clusters = qw.scales_indices = None
    qw.straight_through_gradient = meta["straight_through_gradient"]
    qw.scale_nbits = meta["scale_nbits"]
    qw.scales_are_lossless = meta["scales_are_lossless"]
    rg = meta["param_requires_grad"]
    qw.scales = nn.Parameter(scales, requires_grad=rg["scales"])
    qw.codebooks = nn.Parameter(codebooks, requires_grad=rg["codebooks"])
    qw.codes = nn.Parameter(codes.to(ID[meta["code_dtype"]]), requires_grad=False)
    qw.codes_storage = None
    return qw


def iter_layers(hf_dir):
    """Yields (i, layer) for every decoder layer, rebuilt exactly as the raw {i}.pth would load (same class, same
    tensors, same flags), then finally ("not_quantized", state_dict). Used by main() and, in memory, by loaders that
    want the raw objects without writing a raw checkpoint to disk."""
    cfgd = json.load(open(os.path.join(hf_dir, "config.json")))
    q = cfgd.pop("quantization_config")
    attn_impl = cfgd.pop("_attn_implementation_raw", None)
    lm = q["layer"]
    config = transformers.AutoConfig.for_model(cfgd.pop("model_type"), **{k: v for k, v in cfgd.items()
                                                                           if not k.startswith("_")})
    config._name_or_path = cfgd.get("_name_or_path", "")
    if attn_impl is not None:
        config._attn_implementation = attn_impl
    LayerCls = getattr(importlib.import_module(lm["class_module"]), lm["class_name"])
    dtype = DT[lm["dtype"]]
    T = load_tensors(hf_dir)
    rg_other = {n: r for n, r in q["other_layer_params"]}

    for i in range(q["num_layers"]):
        p = f"model.layers.{i}"
        blk = LayerCls(config, i).to(dtype)
        assert type(blk.self_attn).__name__ == lm["attn_class"], (type(blk.self_attn).__name__, lm["attn_class"])
        qnames = [k[len(p) + 1:] for k in q["modules"] if k.startswith(p + ".")]
        for name in qnames:
            meta = q["modules"][f"{p}.{name}"]
            C = meta["num_codebooks"]
            codes = torch.stack([T[f"{p}.{name}.codes.{c}"] for c in range(C)], dim=-1)
            qw = make_qweight(meta, codes, T[f"{p}.{name}.codebooks"], T[f"{p}.{name}.scales"])
            bkey = f"{p}.{name}.bias"
            bias = None if bkey not in T else nn.Parameter(T[bkey], requires_grad=meta["param_requires_grad"]["bias"])
            ql = QuantizedLinear(qw, bias)
            ql.use_checkpoint = meta["use_checkpoint"]
            if meta["rotation"] is not None:
                ql.rotation_d_in = meta["rotation"]["d_in"]
                ql.rotation_block_size = meta["rotation"]["block_size"]
                ql.register_buffer("rotation_signs", T[f"{p}.{name}.rotation_signs"].to(ID[meta["rotation"]["signs_dtype"]]))
            g = meta.get("greedy")
            if g is not None:
                gl = GreedyLinear(ql)
                for j, rmeta in enumerate(g["residuals"]):
                    gl.residuals.append(make_qweight(rmeta, T[f"{p}.{name}.codes.{C + j}"].unsqueeze(-1),
                                                     T[f"{p}.{name}.residuals.{j}.codebooks"],
                                                     T[f"{p}.{name}.residuals.{j}.scales"]))
                gl.num_active = g["num_active"]
                ql = gl
            parent, _, child = name.rpartition(".")
            setattr(blk.get_submodule(parent) if parent else blk, child, ql)
        for name, prm in list(blk.named_parameters()):
            mod = name.rsplit(".", 1)[0]
            if any(mod == s or mod.startswith(s + ".") for s in qnames):
                continue
            t = T[f"{p}.{name}"]
            assert t.shape == prm.shape, (name, t.shape, prm.shape)
            prm.data = t.clone()
            prm.requires_grad_(rg_other.get(name, True))
        blk.train(lm["training"])
        yield i, blk
    yield "not_quantized", {k: T[k] for k in q["not_quantized_keys"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir", help="local HF-format dir or Hugging Face Hub repo id")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    from hf.dbyd_hf import _resolve
    a.hf_dir = _resolve(a.hf_dir)
    os.makedirs(a.out_dir, exist_ok=True)
    for i, obj in iter_layers(a.hf_dir):
        if i == "not_quantized":
            torch.save(obj, os.path.join(a.out_dir, "not_quantized_weights.pt"))
        else:
            torch.save(obj, os.path.join(a.out_dir, f"{i}.pth"))
            print(f"layer {i}: rebuilt", flush=True)
    af = os.path.join(a.hf_dir, "dbyd_args.json")
    if os.path.exists(af):
        ad = json.load(open(af))
        args = unjson(ad["value"])
        if ad["__type__"] == "Namespace":
            import argparse as _ap
            args = _ap.Namespace(**args)
        torch.save(args, os.path.join(a.out_dir, "args.pt"))
    else:
        print("no dbyd_args.json: args.pt not written (not needed to load, evaluate or fine-tune)", flush=True)
    ex = os.path.join(a.hf_dir, "raw_extras")
    if os.path.isdir(ex):
        for f in os.listdir(ex):
            shutil.copy(os.path.join(ex, f), a.out_dir)
    print(f"wrote raw checkpoint to {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
