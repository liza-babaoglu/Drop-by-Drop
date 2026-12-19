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
"""
import json
import os
from typing import Dict, Optional, Union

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


class DbyDLinear(nn.Module):
    """Linear layer stored as additive codes. Uses the first `active_codebooks` codebooks (prefix = lower bit-width)."""

    def __init__(self, codes: torch.Tensor, codebooks: torch.Tensor, scales: torch.Tensor,
                 bias: Optional[torch.Tensor], rotation_signs: Optional[torch.Tensor], rotation_block_size: int,
                 in_features: int, out_features: int, active_codebooks: int):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("codes", codes)                # uint8 [out_groups, in_groups, levels_loaded]
        self.register_buffer("codebooks", codebooks)        # [levels_loaded, 2^nbits, out_group, in_group]
        self.register_buffer("scales", scales)
        self.register_buffer("rotation_signs", rotation_signs)  # int8 +-1 or None
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)
        self.rotation_block_size = rotation_block_size
        self.levels_loaded = codes.shape[-1]
        self.set_bits(active_codebooks)

    def set_bits(self, k: int):
        if not 1 <= k <= self.levels_loaded:
            raise ValueError(f"bits={k} but only {self.levels_loaded} codebook levels were loaded")
        self.active_codebooks = k

    def extra_repr(self):
        return (f"in={self.in_features}, out={self.out_features}, bits={self.active_codebooks}/{self.levels_loaded}, "
                f"hadamard={self.rotation_signs is not None}")

    def dequantize(self) -> torch.Tensor:
        k = self.active_codebooks
        codes = self.codes[..., :k].to(torch.int32)
        cb = self.codebooks[:k]
        num_out_groups, num_in_groups, _ = codes.shape
        _, codebook_size, out_group_size, in_group_size = cb.shape
        offsets = torch.arange(0, k * codebook_size, codebook_size, device=codes.device)
        flat = F.embedding_bag(codes.flatten(0, -2) + offsets, cb.flatten(0, 1).flatten(-2, -1), mode="sum")
        w = flat.view(num_out_groups, num_in_groups, out_group_size, in_group_size).mul(self.scales)
        return w.swapaxes(-3, -2).reshape(num_out_groups * out_group_size, num_in_groups * in_group_size)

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
        codes = torch.stack([get(f"{name}.codes.{c}") for c in range(k)], dim=-1)
        lin = DbyDLinear(codes=codes, codebooks=get(f"{name}.codebooks")[:k].clone(), scales=get(f"{name}.scales"),
                         bias=None, rotation_signs=None, rotation_block_size=0,
                         in_features=meta["in_features"], out_features=meta["out_features"], active_codebooks=k)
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
    bits = full if bits is None else bits
    need = bits if isinstance(bits, int) else max([bits.get("default", full)] + [v for v in bits.values()])
    max_bits = need if max_bits is None else max_bits
    assert 1 <= need <= max_bits <= full, (need, max_bits, full)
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
        rot = meta["rotation"]
        codes = torch.stack([get(f"{name}.codes.{c}") for c in range(max_bits)], dim=-1)
        lin = DbyDLinear(codes=codes, codebooks=get(f"{name}.codebooks")[:max_bits].clone(),
                         scales=get(f"{name}.scales"),
                         bias=get(f"{name}.bias") if f"{name}.bias" in wm else None,
                         rotation_signs=get(f"{name}.rotation_signs") if rot is not None else None,
                         rotation_block_size=rot["block_size"] if rot is not None else 0,
                         in_features=meta["in_features"], out_features=meta["out_features"],
                         active_codebooks=_bits_for(name, bits, full))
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
