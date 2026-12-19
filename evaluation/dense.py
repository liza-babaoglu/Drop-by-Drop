"""Quantized checkpoint -> equivalent dense model, in memory (evaluation only; nothing is written to disk).

src.aq.QuantizedLinear computes y = F.linear(blockFWHT(x * signs), W_q) + b and rebuilds W_q from the codebooks on every
call: fine for perplexity, far too slow for token-by-token generation or lm-eval. Because the block FWHT is orthonormal
and symmetric, the same layer is y = (blockFWHT_rows(W_q) * signs) x + b, so each layer can be replaced by a dense
weight built from its first `bits` codebooks with the rotation folded in.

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
from src.aq import QuantizedLinear, QuantizedWeight
from src.modelutils import get_model


def is_hf_dir(path: str) -> bool:
    """Compact HF dir (or Hub repo id) written by hf/to_hf.py, as opposed to a raw {i}.pth checkpoint dir."""
    if not os.path.isdir(path):
        return True  # Hub repo id
    return os.path.exists(os.path.join(path, "config.json")) and not os.path.exists(os.path.join(path, "0.pth"))


@torch.no_grad()
def dense_weight(q: QuantizedLinear, bits, device="cuda") -> torch.Tensor:
    """Weight of the first `bits` codebooks (all if None) in the original (unrotated) space, float32."""
    qw = q.quantized_weight.to(device)
    w = qw(num_codebooks=bits).float()  # [out, in], rotated space
    if hasattr(q, "rotation_signs"):
        d_in, blk = q.rotation_d_in, q.rotation_block_size
        w = fast_walsh_hadamard_transform(w.view(w.shape[0], d_in // blk, blk)).view(w.shape[0], d_in)
        w = w * q.rotation_signs.to(device).float().unsqueeze(0)
    q.quantized_weight.to("cpu")
    return w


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
        for name, child in list(parent.named_children()):
            if isinstance(child, QuantizedLinear):
                w = dense_weight(child, bits, device)
                lin = nn.Linear(child.in_features, child.out_features, bias=child.bias is not None,
                                device=device, dtype=w.dtype)
                lin.weight.data = w.to(ref_dtype)
                if child.bias is not None:
                    lin.bias.data = child.bias.data.to(device=device, dtype=ref_dtype)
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
        quant_layer = torch.load(os.path.join(ckpt, f"{i}.pth"), map_location="cpu", weights_only=False)
        quant_names = []
        for name, m in quant_layer.named_modules():
            if not isinstance(m, QuantizedLinear):
                continue
            if not hasattr(m.quantized_weight, "codes_storage"):
                m.quantized_weight.codes_storage = None  # backwards compatibility
            quant_names.append(name)
            target = layers[i].get_submodule(name)
            w_hat = dense_weight(m, bits, device="cpu")  # on the CPU, as for the paper's zero-shot numbers
            if i == 0:  # before overwriting, target still holds the original weight
                print(f"[dense] layer0 {name}: rotated={hasattr(m, 'rotation_signs')} "
                      f"codebooks={bits or m.quantized_weight.num_codebooks}/{m.quantized_weight.num_codebooks} "
                      f"SQNR={_sqnr_db(target.weight, w_hat):.2f} dB", flush=True)
            target.weight.data.copy_(w_hat.to(dtype=target.weight.dtype, device=target.weight.device))
            if bias == "ckpt" and m.bias is not None:
                target.bias.data.copy_(m.bias.data.to(dtype=target.bias.dtype, device=target.bias.device))
        layer_params = dict(layers[i].named_parameters())
        for name, p in quant_layer.named_parameters():  # parameters outside the quantized linears (norms)
            if any(name.startswith(q + ".") for q in quant_names) or name not in layer_params:
                continue
            layer_params[name].data.copy_(p.data.to(dtype=layer_params[name].dtype, device=layer_params[name].device))
        del quant_layer
    nq = torch.load(os.path.join(ckpt, "not_quantized_weights.pt"), map_location="cpu")
    model.load_state_dict(nq, strict=False)
    return model
