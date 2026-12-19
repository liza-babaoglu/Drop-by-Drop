"""
JIT loader + helpers for the DbyD-Hadamard GEMV kernel (kernels/codeNx8_had_kernel.cu).

This is the inference path for checkpoints quantized with the block-Hadamard rotation
(aq_engine.py, saved as QuantizedLinear with `rotation_signs` / `rotation_block_size`).
The plain (non-rotated) kernel stays in codeNx8_kernel.py; the two are separate extensions
and can be loaded in the same process.

Usage:
    from kernels.codeNx8_had_kernel import HadCodeNx8Linear
    lin = HadCodeNx8Linear.from_quantized_linear(quantized_linear_module, num_codebooks=4)
    y = lin.forward(x_1d)                       # x_1d: [in_features], raw (unrotated) input

    # or with raw tensors:
    packed = had_pack_codes(codes)              # one-time, load-time
    sw = had_pack_signs(signs, block_size)      # one-time, load-time
    had_gemv_fused(x_1d, out, packed, codebooks, sw, scales, bias, block_size, num_codebooks)
"""
import os
from typing import Optional

import torch
from torch.utils.cpp_extension import load

CNX8_KERNEL_FOLDER = os.path.dirname(os.path.abspath(__file__))

_KERNEL = load(
    name="codeNx8_had_cuda",
    sources=[
        os.path.join(CNX8_KERNEL_FOLDER, "codeNx8_had_kernel.cpp"),
        os.path.join(CNX8_KERNEL_FOLDER, "codeNx8_had_kernel.cu"),
    ],
)

_gemv_fused = _KERNEL.had_gemv_fused
_rotate = _KERNEL.had_rotate


def had_gemv_fused(input, output, packed, codebooks, sign_words, scales, bias, block_size: int, num_codebooks: int = 0):
    """Batch=1: output = scale * (W_q @ blockFWHT(signs * input)) + bias, one kernel launch.
    num_codebooks = how many of the stored codebooks to use (DbyD drop level); 0 = all.
    Validation is in C++ (per-call Python asserts cost ~2-3us at batch=1)."""
    _gemv_fused(input, output, packed, codebooks, sign_words, scales, bias, block_size, num_codebooks)
    return output


def had_gemv_lut(input, output, packed, codebooks, sign_words, scales, bias, block_size: int,
                 num_codebooks: int = 0, rpt: int = 0, ksplit: int = 0):
    """Tuning/test entry with explicit rows-per-thread / split-K (0 = heuristic).
    Returns the plan [rpt, tiles, ksplit, chunks_per_split]."""
    return _KERNEL.had_gemv_lut(input, output, packed, codebooks, sign_words, scales, bias,
                                block_size, num_codebooks, rpt, ksplit)


def had_rotate(input, output, sign_bits, block_size: int):
    """Standalone rotation kernel: output = blockFWHT(signs * input) / sqrt(block_size)."""
    _rotate(input, output, sign_bits, block_size)
    return output


def had_pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """AQLM codes [M, num_groups, NC] (int8, or int32 holding 0..255 as in DbyD checkpoints)
    -> codebook-major planes [num_groups/16, NC, M, 16] int8: byte g of plane (chunk, c, row)
    is the codebook-c code of group chunk*16+g. Running with the first k codebooks reads only
    k planes, so one stored tensor serves every DbyD drop level."""
    m, num_groups, nc = codes.shape
    assert num_groups % 16 == 0, "packed layout needs in_features % 128 == 0"
    c8 = (codes.to(torch.int32) & 0xFF).to(torch.uint8).view(torch.int8)
    return c8.reshape(m, num_groups // 16, 16, nc).permute(1, 3, 0, 2).contiguous()


def _lane_offsets(device):
    # Local chunk indices of the 4 U elements lane (gid, tig) feeds to mma.m16n8k16's B operand.
    lane = torch.arange(32, device=device)
    gid, tig = lane // 4, lane % 4
    k = torch.arange(4, device=device)
    return (16 * tig + gid)[:, None] + ((k & 1) * 8 + (k >> 1) * 64)[None, :]   # [32, 4]


def had_pack_signs(signs: torch.Tensor, block_size: int) -> torch.Tensor:
    """Rotation signs [in_features] (+-1) -> int32 [num_chunks * 32] sign words for the fused
    kernel: bits 0-3 negate the lane's 4 elements of this chunk, bits 4-7 the same 4 elements of
    the other half of its 256-block. For the second half of a 256-block the primary bits are
    also flipped, which folds H256 = [[H, H], [H, -H]] into the signs."""
    assert block_size in (128, 256)
    d_in = signs.numel()
    assert d_in % block_size == 0 and d_in % 128 == 0
    neg = (signs.reshape(-1) < 0).to(torch.int32)
    num_chunks = d_in // 128
    off = _lane_offsets(signs.device)                                             # [32, 4]
    chunk = torch.arange(num_chunks, device=signs.device)[:, None, None]         # [C, 1, 1]
    prim = neg[chunk * 128 + off]                                                 # [C, 32, 4]
    shift = torch.arange(4, device=signs.device)
    if block_size == 256:
        prim = prim ^ (chunk % 2).to(torch.int32)
        part = neg[(chunk ^ 1) * 128 + off]
        words = (prim << shift).sum(-1) + (part << (shift + 4)).sum(-1)
    else:
        words = (prim << shift).sum(-1)
    return words.reshape(-1).to(torch.int32).contiguous()


def had_pack_sign_bits(signs: torch.Tensor) -> torch.Tensor:
    """Rotation signs [in_features] -> uint8 [in_features/8] bitmask for had_rotate."""
    neg = (signs.reshape(-1, 8) < 0).to(torch.int32)
    return (neg << torch.arange(8, device=signs.device)).sum(-1).to(torch.uint8).contiguous()


def fast_walsh_hadamard_transform(X):
    """Same as aq_engine.fast_walsh_hadamard_transform (kept here so the kernels package does not
    depend on the quantization code)."""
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


def hadamard_rotate_reference(x: torch.Tensor, signs: torch.Tensor, block_size: int) -> torch.Tensor:
    """The input rotation exactly as src/aq.py QuantizedLinear._forward does it."""
    d_in = x.shape[-1]
    xf = x.float() * signs.to(x.device)
    blocks = xf.view(*x.shape[:-1], d_in // block_size, block_size)
    return fast_walsh_hadamard_transform(blocks).view(*x.shape[:-1], d_in).to(x.dtype)


class HadCodeNx8Linear:
    """Stateful batch=1 wrapper for one DbyD-Hadamard linear layer: codes/signs are packed once,
    the output buffer is allocated once, forward is a single kernel launch."""

    def __init__(self, codes, codebooks, scales, bias, signs, block_size: int, num_codebooks: Optional[int] = None):
        self.in_features = codes.shape[1] * 8
        self.block_size = int(block_size)
        self.num_codebooks = int(num_codebooks or codes.shape[2])
        self.fast = self.in_features % 128 == 0 and self.block_size in (128, 256)
        self.codebooks, self.scales, self.bias = codebooks.contiguous(), scales.contiguous(), bias
        self.output = torch.zeros(codes.shape[0], device=codes.device, dtype=codebooks.dtype)
        if self.fast:
            self.packed = had_pack_codes(codes)
            self.sign_words = had_pack_signs(signs, self.block_size)
        else:
            # Any other block size (64/32 when in_features % 128 != 0): rotation in torch +
            # dequantize matmul, i.e. the reference computation.
            self.codes, self.signs = codes, signs.to(codebooks.dtype)

    @classmethod
    def from_quantized_linear(cls, module, num_codebooks: Optional[int] = None, dtype=torch.float16):
        """Build from a src/aq.py QuantizedLinear with rotation_signs (DbyD checkpoint)."""
        assert hasattr(module, "rotation_signs"), "not a Hadamard-rotated layer: use codeNx8_kernel.CodeNx8Linear"
        qw = module.quantized_weight
        codes = qw.codes if qw.codes is not None else qw.codes_storage()
        codebooks = qw.get_codebooks().detach()
        assert codebooks.shape[1:] == (256, 1, 8), "DbyD-Hadamard kernel needs 8-bit codebooks, in_group_size=8"
        scales = qw.get_scales().detach()
        assert scales.numel() == qw.out_features, "per-output-channel scales required"
        dev = codebooks.device
        bias = module.bias.detach().to(dev, dtype) if module.bias is not None else None
        return cls(codes.to(dev), codebooks.to(dtype), scales.to(dtype).reshape(-1), bias,
                   module.rotation_signs.to(dev), module.rotation_block_size, num_codebooks)

    def forward(self, input_1d):
        if self.fast:
            return had_gemv_fused(input_1d, self.output, self.packed, self.codebooks, self.sign_words,
                                  self.scales, self.bias, self.block_size, self.num_codebooks)
        k = self.num_codebooks
        x = hadamard_rotate_reference(input_1d, self.signs, self.block_size)
        cb = self.codebooks[:k]
        w = cb[torch.arange(k, device=cb.device), self.codes[..., :k].long() & 0xFF]   # [M, G, k, 1, 8]
        w = w.sum(2).reshape(self.output.shape[0], -1) * self.scales.reshape(-1, 1)
        y = torch.nn.functional.linear(x, w, self.bias)
        self.output.copy_(y)
        return self.output
