"""Raw DbyD/AQLM checkpoint dir  ->  compact HF-style dir (safetensors). Read-only on the input.

Raw input (as written by main.py --save / finetune/matryoshka_ft.py):
  {i}.pth                    pickled decoder layer with QuantizedLinear modules (codes int32, signs int64)
  not_quantized_weights.pt   embeddings / final norm / lm_head (whatever is outside the layers)
  args.pt                    quantization args (dict); optional (absent after hf/from_hf.py on a released model)
  other files (e.g. matryoshka_ft.json) are copied verbatim into raw_extras/

Output:
  config.json                base model config + "quantization_config" (everything needed to decode and to rebuild raw)
  model.safetensors or model-0000x-of-0000y.safetensors + model.safetensors.index.json
  dbyd_args.json, raw_extras/, generation_config.json + tokenizer files (if --model_path given)

Per quantized linear <p> = model.layers.{i}.<module>:
  <p>.codes.{c}       uint8  [out_groups, in_groups]   one tensor per codebook level c (prefix k reads c < k only)
  <p>.codebooks       orig dtype [C, 2^nbits, out_group, in_group]
  <p>.scales          orig dtype
  <p>.rotation_signs  int8 (+-1)                        Hadamard signs 
  <p>.bias            orig dtype (if any)
Greedy-stacking layers (greedy.modules.GreedyLinear: a frozen b-codebook base plus residual codebooks, each with its own
per-row scales) store the base as above (codebooks/scales = the base's b levels) and, for residual j:
  <p>.codes.{b+j}                 uint8, as above
  <p>.residuals.{j}.codebooks     [1, 2^nbits, out_group, in_group]
  <p>.residuals.{j}.scales
with "greedy" in the module's metadata; such checkpoints get format_version 2 and quantization_config["greedy"].
Everything else in a layer (norms, ...) is stored under its own name, in its own dtype. Recomputable buffers
(rotary cos/sin caches, inv_freq) are not stored; hf/from_hf.py rebuilds them by constructing the layer.

Usage (from the repository root): python -m hf.to_hf <raw_dir> <out_dir> [--model_path BASE] [--shard_gb 4]
"""
import argparse
import json
import os
import shutil

import torch
from safetensors.torch import save_file

from greedy.modules import GreedyLinear, load_block
from src.aq import QuantizedLinear, QuantizedWeight

QW_ATTRS = ["out_features", "in_features", "out_group_size", "in_group_size", "num_codebooks", "nbits_per_codebook",
            "codebook_size", "codebook_value_nbits", "codebook_value_num_groups", "straight_through_gradient",
            "scale_nbits", "scales_are_lossless"]
SKIP_BUFFERS = ("rotary_emb.inv_freq", "rotary_emb.cos_cached", "rotary_emb.sin_cached")
DT = {torch.float32: "float32", torch.float16: "float16", torch.bfloat16: "bfloat16"}


def jsonable(v):
    if isinstance(v, torch.device):
        return {"__device__": str(v)}
    if isinstance(v, torch.dtype):
        return {"__dtype__": str(v)}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: jsonable(x) for k, x in v.items()}
    return v


def check_qweight(qw, where):
    assert isinstance(qw, QuantizedWeight), where
    assert qw.codes is not None and qw.scales is not None and qw.codebook_value_clusters is None \
        and qw.scales_clusters is None, f"unsupported QuantizedWeight variant in {where}"
    assert qw.codes.min() >= 0 and qw.codes.max() < 2 ** qw.nbits_per_codebook <= 256, f"codes do not fit uint8 ({where})"


def qweight_meta(qw, use_checkpoint=None, bias=False):
    """Metadata of one QuantizedWeight; key order as in format version 1 (bias=False: no bias entry)."""
    meta = {k: getattr(qw, k) for k in QW_ATTRS}
    meta["code_dtype"] = str(qw.codes.dtype)
    if use_checkpoint is not None:
        meta["use_checkpoint"] = use_checkpoint
    meta["param_requires_grad"] = {"codebooks": qw.codebooks.requires_grad, "scales": qw.scales.requires_grad}
    if bias is not False:
        meta["param_requires_grad"]["bias"] = None if bias is None else bias.requires_grad
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--model_path", default=None, help="base model dir: copies tokenizer + generation_config")
    ap.add_argument("--shard_gb", type=float, default=4.0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    nl = len([f for f in os.listdir(a.raw_dir) if f.endswith(".pth") and f[:-4].isdigit()])

    tensors, quant_modules, layer_meta, other_params = {}, {}, None, set()
    for i in range(nl):
        blk = load_block(os.path.join(a.raw_dir, f"{i}.pth"))
        if i == 0:
            layer_meta = {"class_module": type(blk).__module__, "class_name": type(blk).__name__}
            attn = getattr(blk, "self_attn", None)
            cfg = blk.self_attn.config if attn is not None and hasattr(attn, "config") else None
            assert cfg is not None, "cannot find the model config inside layer 0"
            layer_meta["attn_class"] = type(attn).__name__
            layer_meta["training"] = blk.training
            layer_meta["dtype"] = DT[blk.input_layernorm.weight.dtype] if hasattr(blk, "input_layernorm") else None
            config = cfg.to_dict()
            config["_attn_implementation_raw"] = getattr(cfg, "_attn_implementation", None)
        p = f"model.layers.{i}"
        seen, greedy_names = set(), set()
        for name, m in blk.named_modules():
            if isinstance(m, GreedyLinear):
                greedy_names.add(name)
                g, m = m, m.base
            elif isinstance(m, QuantizedLinear) and not any(name.startswith(gn + ".") for gn in greedy_names):
                g = None
            else:
                continue
            qw = m.quantized_weight
            check_qweight(qw, f"{p}.{name}")
            codes = qw.codes.data
            for c in range(codes.shape[-1]):
                tensors[f"{p}.{name}.codes.{c}"] = codes[..., c].to(torch.uint8).contiguous()
            tensors[f"{p}.{name}.codebooks"] = qw.codebooks.data.contiguous()
            tensors[f"{p}.{name}.scales"] = qw.scales.data.contiguous()
            if m.bias is not None:
                tensors[f"{p}.{name}.bias"] = m.bias.data.contiguous()
            meta = qweight_meta(qw, use_checkpoint=bool(getattr(m, "use_checkpoint", False)), bias=m.bias)
            if g is not None:
                b = codes.shape[-1]
                res_meta = []
                for j, r in enumerate(g.residuals):
                    check_qweight(r, f"{p}.{name}.residuals.{j}")
                    assert r.codes.shape[-1] == 1, "a greedy residual must have exactly one codebook"
                    tensors[f"{p}.{name}.codes.{b + j}"] = r.codes.data[..., 0].to(torch.uint8).contiguous()
                    tensors[f"{p}.{name}.residuals.{j}.codebooks"] = r.codebooks.data.contiguous()
                    tensors[f"{p}.{name}.residuals.{j}.scales"] = r.scales.data.contiguous()
                    res_meta.append(qweight_meta(r))
                meta["greedy"] = {"base_num_codebooks": b, "num_active": g.num_active, "residuals": res_meta,
                                  "training": g.training}
            if hasattr(m, "rotation_signs"):
                s = m.rotation_signs
                assert set(s.unique().tolist()) <= {-1, 1}
                tensors[f"{p}.{name}.rotation_signs"] = s.to(torch.int8).contiguous()
                meta["rotation"] = {"d_in": m.rotation_d_in, "block_size": m.rotation_block_size,
                                    "signs_dtype": str(s.dtype)}
            else:
                meta["rotation"] = None
            quant_modules[f"{p}.{name}"] = meta
            seen.add(name)
        for name, prm in blk.named_parameters():
            mod = name.rsplit(".", 1)[0]
            if any(mod == s or mod.startswith(s + ".") for s in seen):
                continue  # part of a quantized linear (stored above)
            tensors[f"{p}.{name}"] = prm.data.contiguous()
            other_params.add((name, prm.requires_grad))
        for name, b in blk.named_buffers():
            if any(name.endswith(s) for s in SKIP_BUFFERS):
                continue
            mod = name.rsplit(".", 1)[0]
            if name.endswith("rotation_signs") and any(mod == s or (s in greedy_names and mod == s + ".base")
                                                      for s in seen):
                continue
            raise RuntimeError(f"unexpected buffer {p}.{name}; refusing to drop it silently")
        print(f"layer {i}: {len(seen)} quantized linears", flush=True)

    nq = torch.load(os.path.join(a.raw_dir, "not_quantized_weights.pt"), map_location="cpu")
    for k, v in nq.items():
        tensors[k] = v.contiguous()

    any_q = next(iter(quant_modules.values()))
    rot = any_q["rotation"]
    greedy = [m["greedy"] for m in quant_modules.values() if "greedy" in m]
    assert not greedy or len(greedy) == len(quant_modules), "mix of greedy and plain quantized layers"
    levels = any_q["num_codebooks"] + (len(greedy[0]["residuals"]) if greedy else 0)
    for m in quant_modules.values():
        assert m["num_codebooks"] + (len(m["greedy"]["residuals"]) if greedy else 0) == levels, "unequal codebook counts"
    config["quantization_config"] = {
        "quant_method": "dbyd",
        "format_version": 2 if greedy else 1,
        "num_codebooks": levels,
        "nbits_per_codebook": any_q["nbits_per_codebook"],
        "in_group_size": any_q["in_group_size"],
        "out_group_size": any_q["out_group_size"],
        "hadamard": None if rot is None else {"block_size": rot["block_size"], "random_signs": True},
        "codes_layout": "codes.{c}: uint8 [out_groups, in_groups], one tensor per codebook level",
        "not_quantized_keys": list(nq.keys()),  # original order (compare_raw checks order)
        "modules": quant_modules,
        "layer": layer_meta,
        "other_layer_params": sorted([list(x) for x in other_params]),
        "num_layers": nl,
    }
    if greedy:
        config["quantization_config"]["greedy"] = {"base_num_codebooks": greedy[0]["base_num_codebooks"],
                                                   "num_residuals": len(greedy[0]["residuals"])}
        assert all(g["base_num_codebooks"] == greedy[0]["base_num_codebooks"] for g in greedy)

    # shards
    lim = int(a.shard_gb * 2 ** 30)
    shards, cur, size = [], {}, 0
    for k in tensors:
        n = tensors[k].numel() * tensors[k].element_size()
        if cur and size + n > lim:
            shards.append(cur); cur, size = {}, 0
        cur[k] = tensors[k]; size += n
    shards.append(cur)
    md = {"format": "pt", "quant_method": "dbyd"}
    if len(shards) == 1:
        save_file(shards[0], os.path.join(a.out_dir, "model.safetensors"), metadata=md)
    else:
        wm, total = {}, 0
        for j, sh in enumerate(shards):
            fn = f"model-{j + 1:05d}-of-{len(shards):05d}.safetensors"
            save_file(sh, os.path.join(a.out_dir, fn), metadata=md)
            for k, t in sh.items():
                wm[k] = fn; total += t.numel() * t.element_size()
        json.dump({"metadata": {"total_size": total}, "weight_map": wm},
                  open(os.path.join(a.out_dir, "model.safetensors.index.json"), "w"), indent=1)
    json.dump(config, open(os.path.join(a.out_dir, "config.json"), "w"), indent=1, default=str)

    if os.path.exists(os.path.join(a.raw_dir, "args.pt")):
        args = torch.load(os.path.join(a.raw_dir, "args.pt"), map_location="cpu", weights_only=False)
        json.dump({"__type__": type(args).__name__, "value": jsonable(args if isinstance(args, dict) else vars(args))},
                  open(os.path.join(a.out_dir, "dbyd_args.json"), "w"), indent=1)
    extras = [f for f in os.listdir(a.raw_dir)
              if not (f.endswith(".pth") and f[:-4].isdigit()) and f not in ("not_quantized_weights.pt", "args.pt")]
    if extras:
        os.makedirs(os.path.join(a.out_dir, "raw_extras"), exist_ok=True)
        for f in extras:
            src = os.path.join(a.raw_dir, f)
            if os.path.isfile(src):
                shutil.copy(src, os.path.join(a.out_dir, "raw_extras", f))
    if a.model_path:
        for f in os.listdir(a.model_path):
            if f.startswith("tokenizer") or f in ("generation_config.json", "vocab.json", "merges.txt",
                                                   "special_tokens_map.json"):
                shutil.copy(os.path.join(a.model_path, f), a.out_dir)
    print(f"wrote {len(tensors)} tensors in {len(shards)} shard(s) to {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
