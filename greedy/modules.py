"""GreedyLinear: a frozen AQLM (Ind.) QuantizedLinear base (its codebooks, codes, scales, bias and, if present, its
block-Hadamard rotation) plus residual QuantizedWeights, each with ONE 8-bit codebook fitted on what the codebooks before
it leave unexplained.

With a rotated base, every weight lives in the base layer's rotated space and the input is rotated once, exactly as
src.aq.QuantizedLinear does. With a non-rotated base everything lives in the original weight space.
Kept in its own module so that torch.load can unpickle the saved blocks.
"""
import pickle
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from aq_engine import fast_walsh_hadamard_transform
from src.aq import QuantizedLinear


def rotate_weight(W: torch.Tensor, signs: torch.Tensor, block: int) -> torch.Tensor:
    """Same as aq_engine.AQEngine.quantize: W -> blockwise FWHT(W * signs) along the input dimension."""
    d_in = W.shape[1]
    return fast_walsh_hadamard_transform((W * signs.unsqueeze(0)).view(-1, d_in // block, block)).view(-1, d_in)


def rotate_xtx(XTX: torch.Tensor, signs: torch.Tensor, block: int) -> torch.Tensor:
    """Same as aq_engine.AQEngine.quantize, including that only the diagonal BLOCKxBLOCK blocks are kept, so the residual
    is fitted against exactly the objective the rotated AQLM / DbyD layers optimize."""
    d_in = XTX.shape[0]
    X = XTX.float() * signs.unsqueeze(0) * signs.unsqueeze(1)
    out = torch.zeros_like(X)
    for i in range(d_in // block):
        s, e = i * block, (i + 1) * block
        out[s:e, s:e] = fast_walsh_hadamard_transform(fast_walsh_hadamard_transform(X[s:e, s:e]).T).T
    return out


class GreedyLinear(nn.Module):
    """base (frozen k-codebook QuantizedLinear) + residuals[0] (codebook k+1) + residuals[1] (codebook k+2) + ...
    num_active = how many residuals to use (None = all)."""

    def __init__(self, base: QuantizedLinear):
        super().__init__()
        self.base = base
        self.residuals = nn.ModuleList()
        self.num_active = None
        self.out_features, self.in_features = base.out_features, base.in_features

    @property
    def rotated(self) -> bool:
        return hasattr(self.base, "rotation_signs")

    @property
    def base_num_codebooks(self) -> int:
        return self.base.quantized_weight.num_codebooks

    def dequantized_weight(self) -> torch.Tensor:
        """Dequantized weight from the base and the active residuals (in the rotated space if the base is rotated)."""
        W = self.base.quantized_weight()
        k = len(self.residuals) if self.num_active is None else self.num_active
        for r in self.residuals[:k]:
            W = W + r().to(W.dtype)
        return W

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        b = self.base
        if not self.rotated:
            return F.linear(input, self.dequantized_weight().to(input.dtype), b.bias)
        x = input.float()
        x = x * b.rotation_signs.to(x.device)
        x = fast_walsh_hadamard_transform(
            x.view(*x.shape[:-1], b.rotation_d_in // b.rotation_block_size, b.rotation_block_size)
        ).view(*x.shape[:-1], b.rotation_d_in)
        return F.linear(x.to(input.dtype), self.dequantized_weight().to(input.dtype), b.bias)


# Classes of earlier greedy checkpoints (same attributes and the same computation as GreedyLinear).
_LEGACY_CLASSES = {("greedy_modules", "GreedyLinear"), ("greedy_modules_norot", "GreedyLinearNR")}


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _LEGACY_CLASSES:
            return GreedyLinear
        return super().find_class(module, name)


_pickle_module = types.SimpleNamespace(Unpickler=_Unpickler, load=pickle.load, __name__="pickle")


def load_block(path: str, map_location="cpu") -> nn.Module:
    """torch.load of a saved decoder block (raw checkpoint), also accepting greedy blocks from earlier versions of this
    code, whose layers are loaded as GreedyLinear."""
    return torch.load(path, map_location=map_location, weights_only=False, pickle_module=_pickle_module)


def set_num_codebooks_greedy(module: nn.Module, num_codebooks: int) -> None:
    """Use the base plus as many residuals as needed to reach `num_codebooks` codebooks in every GreedyLinear."""
    for m in module.modules():
        if isinstance(m, GreedyLinear):
            extra = num_codebooks - m.base_num_codebooks
            assert 0 <= extra <= len(m.residuals), (num_codebooks, m.base_num_codebooks, len(m.residuals))
            m.num_active = extra
