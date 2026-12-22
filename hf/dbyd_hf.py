"""Load a Drop-by-Drop (DbyD) checkpoint directly from its compact HF directory (written by hf/to_hf.py) and run it at any
precision: one bit-width for the whole model, a different one per layer/module, and switching at run time.

Standalone: depends only on torch, transformers and safetensors (+ huggingface_hub to load by repo id). Numerics follow
AQLM (Apache-2.0; https://github.com/Vahe1994/AQLM) exactly: additive-codebook dequantization with the first k codebooks,
input-side block-Hadamard rotation, fast Walsh-Hadamard transform, so results match the original checkpoints bit for bit.

    from hf.dbyd_hf import load_dbyd
    model = load_dbyd("<user>/<repo>", bits=3)                       # whole model at 3 codebooks (repo id or local dir)
    model = load_dbyd(d, bits={"default": 3, "model.layers.0": 4})   # per-module (longest prefix wins)
    model.set_bits(4)                                               # switch, no reload
    model = load_dbyd(d, bits=2, max_bits=2)                         # read only codes.0-1 from disk

One codebook = 1 bit per weight (groups of 8 weights, 8-bit codes), so "bits" = number of active codebooks.
Greedy-stacking checkpoints (format version 2) load the same way; their bit-width can go from the base's number of
codebooks up to the total (e.g. 2-4 for a 2x8 base), as with greedy.eval.
"""
import json
import os
from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from safetensors import safe_open

DT = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def fast_walsh_hadamard_transform(X: torch.Tensor) -> torch.Tensor:
    """Same as aq_engine.fast_walsh_hadamard_transform (orthonormal FWHT over the last dim)."""
    d = X.shape[-1]
    assert (d & (d - 1)) == 0, "Dimension must be a power of 2"
    X = X.clone()
    h = 1
    while h < d:
        X = X.view(*X.shape[:-1], d // (2 * h), 2, h)
        x0 = X[..., 0, :].clone()
        x1 = X[..., 1, :].clone()
        X[..., 0, :] = x0 + x1
        X[..., 1, :] = x0 - x1
        X = X.view(*X.shape[:-3], d)
        h *= 2
    return X / (d ** 0.5)


def _dequantize(codes: torch.Tensor, cb: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Sum of the codewords selected by `codes` from all codebooks in `cb`, times `scales` (as src.utils._dequantize_weight)."""
    k = cb.shape[0]
    codes = codes.to(torch.int32)
    num_out_groups, num_in_groups, _ = codes.shape
    _, codebook_size, out_group_size, in_group_size = cb.shape
    offsets = torch.arange(0, k * codebook_size, codebook_size, device=codes.device)
    flat = F.embedding_bag(codes.flatten(0, -2) + offsets, cb.flatten(0, 1).flatten(-2, -1), mode="sum")
    w = flat.view(num_out_groups, num_in_groups, out_group_size, in_group_size).mul(scales)
    return w.swapaxes(-3, -2).reshape(num_out_groups * out_group_size, num_in_groups * in_group_size)


class DbyDLinear(nn.Module):
    """Linear layer stored as additive codes. Uses the first `active_codebooks` codebooks (prefix = lower bit-width).
    Greedy layers (base_levels set): the first base_levels codebooks share `scales`; each further codebook j has its own
    residual codebook and scales (residual_codebooks[j], residual_scales[j]), as greedy.modules.GreedyLinear."""

    def __init__(self, codes: torch.Tensor, codebooks: torch.Tensor, scales: torch.Tensor,
                 bias: Optional[torch.Tensor], rotation_signs: Optional[torch.Tensor], rotation_block_size: int,
                 in_features: int, out_features: int, active_codebooks: int, base_levels: Optional[int] = None,
                 residual_codebooks: Sequence[torch.Tensor] = (), residual_scales: Sequence[torch.Tensor] = ()):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("codes", codes)                # uint8 [out_groups, in_groups, levels_loaded]
        self.register_buffer("codebooks", codebooks)        # [levels (base_levels if greedy), 2^nbits, out_group, in_group]
        self.register_buffer("scales", scales)
        self.register_buffer("rotation_signs", rotation_signs)  # int8 +-1 or None
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)
        self.rotation_block_size = rotation_block_size
        self.levels_loaded = codes.shape[-1]
        self.base_levels = base_levels
        assert len(residual_codebooks) == len(residual_scales)
        for j, (c, s) in enumerate(zip(residual_codebooks, residual_scales)):
            self.register_buffer(f"residual_codebooks_{j}", c)
            self.register_buffer(f"residual_scales_{j}", s)
        self.num_residuals = len(residual_codebooks)
        if base_levels is not None:
            assert self.levels_loaded == base_levels + self.num_residuals
        self.set_bits(active_codebooks)

    def set_bits(self, k: int):
        lo = 1 if self.base_levels is None else self.base_levels
        if not lo <= k <= self.levels_loaded:
            raise ValueError(f"bits={k}, but this layer supports {lo} to {self.levels_loaded} (codebook levels loaded)")
        self.active_codebooks = k

    def extra_repr(self):
        g = "" if self.base_levels is None else f", greedy base={self.base_levels}"
        return (f"in={self.in_features}, out={self.out_features}, bits={self.active_codebooks}/{self.levels_loaded}, "
                f"hadamard={self.rotation_signs is not None}{g}")

    def dequantize(self) -> torch.Tensor:
        k = self.active_codebooks
        if self.base_levels is None:
            return _dequantize(self.codes[..., :k], self.codebooks[:k], self.scales)
        b = self.base_levels
        w = _dequantize(self.codes[..., :b], self.codebooks, self.scales)
        for j in range(k - b):
            r = _dequantize(self.codes[..., b + j:b + j + 1], getattr(self, f"residual_codebooks_{j}"),
                            getattr(self, f"residual_scales_{j}"))
            w = w + r.to(w.dtype)
        return w

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.rotation_signs is not None:
            d_in, B = self.in_features, self.rotation_block_size
            x = input.float()
            x = x * self.rotation_signs.to(x.device)
            x = fast_walsh_hadamard_transform(x.view(*x.shape[:-1], d_in // B, B)).view(*x.shape[:-1], d_in)
            input = x.to(input.dtype)
        return F.linear(input, self.dequantize(), self.bias)


def _bits_for(name: str, bits: Union[int, Dict[str, int]], full: int) -> int:
    if isinstance(bits, int):
        return bits
    best, val = -1, bits.get("default", full)
    for prefix, k in bits.items():
        if prefix != "default" and (name == prefix or name.startswith(prefix + ".")) and len(prefix) > best:
            best, val = len(prefix), k
    return val


def _set_bits(model: nn.Module, bits: Union[int, Dict[str, int]]):
    full = model.config.quantization_config["num_codebooks"]
    for name, m in model.named_modules():
        if isinstance(m, DbyDLinear):
            m.set_bits(_bits_for(name, bits, full))


def bits_per_weight_summary(model: nn.Module) -> dict:
    """Average active codebooks over all quantized weights (weighted by size) = average bits per weight (codes only)."""
    tot = num = 0
    for m in model.modules():
        if isinstance(m, DbyDLinear):
            n = m.in_features * m.out_features
            tot += n * m.active_codebooks; num += n
    return {"avg_bits_codes_only": tot / num, "quantized_weights": num}


def _resolve(hf_dir: str) -> str:
    """Local directory as is; otherwise a Hugging Face Hub repo id (e.g. "<user>/<repo>"), downloaded once and
    cached by huggingface_hub."""
    if os.path.isdir(os.path.expanduser(hf_dir)):
        return os.path.expanduser(hf_dir)
    from huggingface_hub import snapshot_download
    return snapshot_download(hf_dir)


def _open_tensors(hf_dir: str):
    idx = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
    else:
        with safe_open(os.path.join(hf_dir, "model.safetensors"), "pt") as f:
            wm = {k: "model.safetensors" for k in f.keys()}
    handles = {fn: safe_open(os.path.join(hf_dir, fn), "pt") for fn in set(wm.values())}
    return wm, (lambda k: handles[wm[k]].get_tensor(k))


def _make_linear(get, name: str, meta: dict, levels: int, active: int, bias=None, rotation=True) -> DbyDLinear:
    """DbyDLinear for module `name` with its first `levels` codebook levels read from disk."""
    rot = meta["rotation"] if rotation else None
    g = meta.get("greedy")
    codes = torch.stack([get(f"{name}.codes.{c}") for c in range(levels)], dim=-1)
    if g is None:
        codebooks, base, res_cb, res_s = get(f"{name}.codebooks")[:levels].clone(), None, [], []
    else:
        base = g["base_num_codebooks"]
        if levels < base:
            raise ValueError(f"greedy checkpoint: at least the base's {base} codebooks are needed, got {levels}")
        codebooks = get(f"{name}.codebooks")
        res_cb = [get(f"{name}.residuals.{j}.codebooks") for j in range(levels - base)]
        res_s = [get(f"{name}.residuals.{j}.scales") for j in range(levels - base)]
    return DbyDLinear(codes=codes, codebooks=codebooks, scales=get(f"{name}.scales"), bias=bias,
                      rotation_signs=get(f"{name}.rotation_signs") if rot is not None else None,
                      rotation_block_size=rot["block_size"] if rot is not None else 0,
                      in_features=meta["in_features"], out_features=meta["out_features"], active_codebooks=active,
                      base_levels=base, residual_codebooks=res_cb, residual_scales=res_s)


@torch.no_grad()
def fill_dense_from_hf(model: nn.Module, hf_dir: str, bits: Optional[int] = None, bias: str = "ckpt") -> nn.Module:
    """Write the k-bit DbyD weights from an HF dir into an ordinary (e.g. FP16) HF model, as a DENSE model:
    dequantize the first k codebooks, undo the block-Hadamard rotation in the weight (W <- FWHT(W) * signs), cast to
    the model's dtype, so lm_eval tasks (zero-shot, GSM8K, ...) can run on a plain dense model.
    bias="ckpt" (default, correct): the checkpoint's biases, i.e. the same model as load_dbyd / perplexity.
    bias="base": keeps the base model's biases of the quantized linears; only to reproduce the original zero-shot
    evaluation, which (by mistake) ignored the calibrated / fine-tuned biases."""
    hf_dir = _resolve(hf_dir)
    q = json.load(open(os.path.join(hf_dir, "config.json")))["quantization_config"]
    k = bits or q["num_codebooks"]
    wm, get = _open_tensors(hf_dir)
    for name, meta in q["modules"].items():
        lin = _make_linear(get, name, meta, levels=k, active=k, rotation=False)
        w = lin.dequantize().float()
        rot = meta["rotation"]
        if rot is not None:
            d_in, B = meta["in_features"], rot["block_size"]
            signs = get(f"{name}.rotation_signs").float()
            w = fast_walsh_hadamard_transform(w.view(w.shape[0], d_in // B, B)).view(w.shape[0], d_in)
            w = w * signs.unsqueeze(0)
        target = model.get_submodule(name)
        target.weight.data.copy_(w.to(dtype=target.weight.dtype, device=target.weight.device))
        if bias == "ckpt" and f"{name}.bias" in wm:
            target.bias.data.copy_(get(f"{name}.bias").to(dtype=target.bias.dtype, device=target.bias.device))
    qset = tuple(n + "." for n in q["modules"])
    params = dict(model.named_parameters())
    for key in wm:  # norms inside the blocks + embeddings / final norm / lm_head
        if key.startswith(qset) or key not in params:
            continue
        params[key].data.copy_(get(key).to(dtype=params[key].dtype, device=params[key].device))
    return model


def load_dbyd(hf_dir: str, bits: Union[int, Dict[str, int], None] = None, max_bits: Optional[int] = None,
              device: Optional[str] = None, dtype: Optional[torch.dtype] = None) -> nn.Module:
    """bits: int or {"default": k, "<module prefix>": k, ...}; None = all codebooks.
    max_bits: number of codebook levels read from disk (default: enough for `bits`); set_bits can go up to it.
    hf_dir: local directory or Hugging Face Hub repo id."""
    hf_dir = _resolve(hf_dir)
    cfgd = json.load(open(os.path.join(hf_dir, "config.json")))
    q = cfgd.pop("quantization_config")
    attn_impl = cfgd.pop("_attn_implementation_raw", None)
    full = q["num_codebooks"]
    lo = q["greedy"]["base_num_codebooks"] if "greedy" in q else 1
    bits = full if bits is None else bits
    need = bits if isinstance(bits, int) else max([bits.get("default", full)] + [v for v in bits.values()])
    max_bits = need if max_bits is None else max_bits
    assert lo <= need <= max_bits <= full, f"bits must be between {lo} and {full} (need {need}, max_bits {max_bits})"
    dtype = dtype or DT[q["layer"]["dtype"]]

    config = transformers.AutoConfig.for_model(cfgd.pop("model_type"), **{k: v for k, v in cfgd.items()
                                                                           if not k.startswith("_")})
    config._name_or_path = cfgd.get("_name_or_path", "")
    if attn_impl is not None:
        config._attn_implementation = attn_impl
    config.quantization_config = q  # informational (num_codebooks etc.), read by set_bits

    # tensors: open shards lazily, read only what is needed
    idx = os.path.join(hf_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
    else:
        with safe_open(os.path.join(hf_dir, "model.safetensors"), "pt") as f:
            wm = {k: "model.safetensors" for k in f.keys()}
    handles = {fn: safe_open(os.path.join(hf_dir, fn), "pt") for fn in set(wm.values())}
    get = lambda k: handles[wm[k]].get_tensor(k)  # noqa: E731

    with transformers.modeling_utils.no_init_weights():
        model = transformers.AutoModelForCausalLM.from_config(config, torch_dtype=dtype)
    model.config.quantization_config = q

    qmods = q["modules"]
    for name, meta in qmods.items():
        lin = _make_linear(get, name, meta, levels=max_bits, active=_bits_for(name, bits, full),
                           bias=get(f"{name}.bias") if f"{name}.bias" in wm else None)
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, lin)

    # remaining (non-quantized) weights: embeddings, norms, lm_head, ...
    qset = tuple(n + "." for n in qmods)
    for pname, prm in list(model.named_parameters()):
        if pname.startswith(qset):
            continue
        if pname not in wm:
            if pname == "lm_head.weight" and getattr(config, "tie_word_embeddings", False):
                continue
            raise KeyError(f"{pname} missing from {hf_dir}")
        t = get(pname)
        assert t.shape == prm.shape, (pname, t.shape, prm.shape)
        prm.data = t.to(prm.dtype)
    if getattr(config, "tie_word_embeddings", False):
        model.tie_weights()
    # Match the original checkpoints: their decoder layers were saved after layer.to(layer dtype), so floating buffers
    # inside each layer (rotary inv_freq) are in that dtype (e.g. bf16), not the float32 a fresh layer has. Models whose
    # attention uses the per-layer rotary module (Mistral, Gemma in transformers 4.44) otherwise differ slightly.
    layer_dtype = DT[q["layer"]["dtype"]]
    for layer in model.model.layers:
        for mod in layer.modules():
            if isinstance(mod, DbyDLinear):
                continue
            for bname, buf in list(mod.named_buffers(recurse=False)):
                if buf is not None and torch.is_floating_point(buf) and buf.dtype != layer_dtype:
                    setattr(mod, bname, buf.to(layer_dtype))
    model.requires_grad_(False).eval()
    model.set_bits = lambda b: _set_bits(model, b)  # noqa: E731
    model.bits_per_weight_summary = lambda: bits_per_weight_summary(model)  # noqa: E731
    return model.to(device) if device else model
