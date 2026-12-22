"""Quantized checkpoint -> equivalent dense model, in memory (evaluation only; nothing is written to disk).

src.aq.QuantizedLinear computes y = F.linear(blockFWHT(x * signs), W_q) + b and rebuilds W_q from the codebooks on every
call: fine for perplexity, far too slow for token-by-token generation or lm-eval. Because the block FWHT is orthonormal
and symmetric, the same layer is y = (blockFWHT_rows(W_q) * signs) x + b, so each layer can be replaced by a dense
weight built from its first `bits` codebooks with the rotation folded in.

Greedy-stacking layers (greedy.modules.GreedyLinear) are expanded the same way, from the base plus the residual codebooks
that `bits` needs.

Two entry points, for a raw checkpoint (main.py --save) or a compact HF dir / Hub repo id (hf/to_hf.py):
  load_dense(base_model, ckpt, bits, dtype)   rebuild the quantized model, then replace every QuantizedLinear by an
                                              nn.Linear (used for GSM8K / BBH / IFEval generation)
  fill_dense(model, ckpt, bits, bias)         write the dense k-bit weights into an already loaded HF model, e.g. the
                                              FP16 model lm-eval builds (used for zero-shot)
"""
import math
import os

import torch
import torch.nn as nn

from aq_engine import fast_walsh_hadamard_transform
from greedy.modules import GreedyLinear, load_block
from src.aq import QuantizedLinear, QuantizedWeight
from src.modelutils import get_model


def is_hf_dir(path: str) -> bool:
    """Compact HF dir (or Hub repo id) written by hf/to_hf.py, as opposed to a raw {i}.pth checkpoint dir."""
    if not os.path.isdir(path):
        return True  # Hub repo id
    return os.path.exists(os.path.join(path, "config.json")) and not os.path.exists(os.path.join(path, "0.pth"))


@torch.no_grad()
def dense_weight(q, bits, device="cuda") -> torch.Tensor:
    """Weight of the first `bits` codebooks (all if None) in the original (unrotated) space, float32.
    q: QuantizedLinear, or GreedyLinear (its base plus bits - base residuals, computed as GreedyLinear does)."""
    if isinstance(q, GreedyLinear):
        k = len(q.residuals) if bits is None else bits - q.base_num_codebooks
        assert 0 <= k <= len(q.residuals), f"greedy layer: bits must be between {q.base_num_codebooks} and " \
                                           f"{q.base_num_codebooks + len(q.residuals)}, got {bits}"
        q.to(device)
        w = q.base.quantized_weight()
        for r in q.residuals[:k]:
            w = w + r().to(w.dtype)
        w = w.float()  # [out, in], rotated space if the base is rotated
        q.to("cpu")
        q = q.base
    else:
        qw = q.quantized_weight.to(device)
        w = qw(num_codebooks=bits).float()  # [out, in], rotated space
        q.quantized_weight.to("cpu")
    if hasattr(q, "rotation_signs"):
        d_in, blk = q.rotation_d_in, q.rotation_block_size
        w = fast_walsh_hadamard_transform(w.view(w.shape[0], d_in // blk, blk)).view(w.shape[0], d_in)
        w = w * q.rotation_signs.to(device).float().unsqueeze(0)
    return w


def _quantized_linears(layer):
    """(name, module) of every QuantizedLinear or GreedyLinear in a decoder layer (not the bases inside GreedyLinear)."""
    greedy = [n for n, m in layer.named_modules() if isinstance(m, GreedyLinear)]
    return [(n, m) for n, m in layer.named_modules() if isinstance(m, GreedyLinear)
            or (isinstance(m, QuantizedLinear) and not any(n.startswith(g + ".") for g in greedy))]


# ---------------- generation: replace QuantizedLinear modules by nn.Linear ----------------
@torch.no_grad()
def load_dense(base_model: str, ckpt: str, bits: int, dtype: str = "float16", device: str = "cuda"):
    """Quantized model at `bits` codebooks as an ordinary dense model. dtype "float16" (used for every generation
    result) or "auto" (the model's own dtype)."""
    if is_hf_dir(ckpt):
        model = _quantized_model_from_hf(base_model, ckpt, dtype)
    else:
        model = get_model(base_model, ckpt, dtype)
    return _densify(model.train(False), bits, dtype, device)


def _quantized_model_from_hf(base_model, hf_dir, dtype):
    """The decoder layers rebuilt in memory by hf.from_hf.iter_layers (the exact objects of the raw {i}.pth files),
    installed the way src.modelutils.load_quantized_model installs them."""
    from hf.from_hf import iter_layers

    if not os.path.isdir(hf_dir):
        from huggingface_hub import snapshot_download

        hf_dir = snapshot_download(hf_dir)
    model = get_model(base_model, None, dtype)
    for i, obj in iter_layers(hf_dir):
        if i == "not_quantized":
            model.load_state_dict(obj, strict=False)
            continue
        model.model.layers[i] = obj.to(model.model.layers[i].input_layernorm.weight.device)
        for module in model.model.layers[i].modules():
            if isinstance(module, QuantizedWeight) and not hasattr(module, "codes_storage"):
                module.codes_storage = None
    return model


@torch.no_grad()
def _densify(model, bits, dtype, device):
    n = 0
    ref_dtype = next(p.dtype for p in model.parameters() if p.is_floating_point())
    for parent in list(model.modules()):
        if isinstance(parent, GreedyLinear):
            continue  # its base is part of the GreedyLinear, replaced as a whole
        for name, child in list(parent.named_children()):
            if isinstance(child, (QuantizedLinear, GreedyLinear)):
                w = dense_weight(child, bits, device)
                b = child.base.bias if isinstance(child, GreedyLinear) else child.bias
                lin = nn.Linear(child.in_features, child.out_features, bias=b is not None,
                                device=device, dtype=w.dtype)
                lin.weight.data = w.to(ref_dtype)
                if b is not None:
                    lin.bias.data = b.data.to(device=device, dtype=ref_dtype)
                setattr(parent, name, lin.to(ref_dtype))
                n += 1
    if dtype == "float16":
        # the pickled decoder layers keep their own dtype for norms etc.; cast everything so the whole model is fp16
        model = model.to(torch.float16)
    model = model.to(device)
    model.config.use_cache = True
    print(f"[dense] replaced {n} QuantizedLinear by nn.Linear (bits={bits}, dtype={next(model.parameters()).dtype})",
          flush=True)
    return model


# ---------------- zero-shot: fill the weights of an existing HF model ----------------
def _sqnr_db(w, w_hat):
    w = w.float().to(w_hat.device)
    return 10 * math.log10(w.pow(2).sum().item() / (w - w_hat).pow(2).sum().item())


@torch.no_grad()
def fill_dense(model, ckpt: str, bits=None, bias: str = "ckpt"):
    """Overwrite the linear weights (and the norms inside the blocks, and embeddings / final norm / LM head) of an
    ordinary HF model with the quantized model's dense k-bit weights.
    bias="ckpt" (default): the checkpoint's biases, i.e. exactly the quantized model (as perplexity and generation).
    bias="base": keep the base model's biases of the quantized linears (only Qwen2.5 has such biases); this reproduces
    the paper's zero-shot numbers, whose loader kept them (differences in average accuracy <= 0.05 points)."""
    assert bias in ("ckpt", "base"), bias
    if is_hf_dir(ckpt):
        from hf.dbyd_hf import fill_dense_from_hf

        return fill_dense_from_hf(model, ckpt, bits, bias=bias)
    layers = model.model.layers
    for i in range(len(layers)):
        quant_layer = load_block(os.path.join(ckpt, f"{i}.pth"))
        quant_names = []
        for name, m in _quantized_linears(quant_layer):
            ql = m.base if isinstance(m, GreedyLinear) else m
            if not hasattr(ql.quantized_weight, "codes_storage"):
                ql.quantized_weight.codes_storage = None  # backwards compatibility
            quant_names.append(name)
            target = layers[i].get_submodule(name)
            w_hat = dense_weight(m, bits, device="cpu")  # on the CPU, as for the paper's zero-shot numbers
            if i == 0:  # before overwriting, target still holds the original weight
                total = ql.quantized_weight.num_codebooks + (len(m.residuals) if ql is not m else 0)
                print(f"[dense] layer0 {name}: rotated={hasattr(ql, 'rotation_signs')} "
                      f"codebooks={bits or total}/{total} "
                      f"SQNR={_sqnr_db(target.weight, w_hat):.2f} dB", flush=True)
            target.weight.data.copy_(w_hat.to(dtype=target.weight.dtype, device=target.weight.device))
            if bias == "ckpt" and ql.bias is not None:
                target.bias.data.copy_(ql.bias.data.to(dtype=target.bias.dtype, device=target.bias.device))
        layer_params = dict(layers[i].named_parameters())
        for name, p in quant_layer.named_parameters():  # parameters outside the quantized linears (norms)
            if any(name.startswith(q + ".") for q in quant_names) or name not in layer_params:
                continue
            layer_params[name].data.copy_(p.data.to(dtype=layer_params[name].dtype, device=layer_params[name].device))
        del quant_layer
    nq = torch.load(os.path.join(ckpt, "not_quantized_weights.pt"), map_location="cpu")
    model.load_state_dict(nq, strict=False)
    return model
