"""
JIT loader for the CodeNx8 CUDA kernel (kernels/codeNx8_kernel.cu).

Generalizes AQLM's hand-written CUDA matvec kernels (which only cover
num_codebooks in {1, 2}) to num_codebooks in {3, 4, 5} with codebook_size=256,
in_group_size=8, out_group_size=1 -- the configs this benchmark targets
(5x8 / 4x8 / 3x8 on Qwen2.5-0.5B). See codeNx8_kernel.cu for the design notes.

Usage:
    from kernels.codeNx8_kernel import codeNx8_matmat
    output = codeNx8_matmat(input, codes, codebooks, scales, bias)
"""
import os
from typing import Optional

import torch
from torch.utils.cpp_extension import load

CNX8_KERNEL_FOLDER = os.path.dirname(os.path.abspath(__file__))

_KERNEL = load(
    name="codeNx8_cuda",
    sources=[
        os.path.join(CNX8_KERNEL_FOLDER, "codeNx8_kernel.cpp"),
        os.path.join(CNX8_KERNEL_FOLDER, "codeNx8_kernel.cu"),
    ],
)


def codeNx8_matmat(
    input: torch.Tensor,
    codes: torch.CharTensor,  # [num_out_groups, num_in_groups, num_codebooks] int8
    codebooks: torch.Tensor,  # [num_codebooks, 256, 1, 8]
    scales: torch.Tensor,  # [num_out_groups, 1, 1, 1]
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    num_codebooks, codebook_size, out_group_size, in_group_size = codebooks.shape
    assert codebook_size == 256, "codeNx8 kernel requires 8-bit (256-entry) codebooks"
    assert out_group_size == 1, "codeNx8 kernel requires out_group_size == 1"
    assert in_group_size == 8, "codeNx8 kernel requires in_group_size == 8"
    assert num_codebooks in (3, 4, 5), f"codeNx8 kernel only supports num_codebooks in {{3,4,5}}, got {num_codebooks}"
    assert input.is_cuda and codes.is_cuda and codebooks.is_cuda
    return _KERNEL.codeNx8_matmat(input, codes, codebooks, scales, bias)


def codeNx8_gemv_fused(
    input: torch.Tensor,  # [in_features], 1D
    output: torch.Tensor,  # [out_features], 1D, preallocated, written in place
    codes: torch.CharTensor,
    codebooks: torch.Tensor,
    scales: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    """Fast path for batch=1: single kernel launch, scale/bias fused in,
    writes into a caller-owned `output` buffer. See codeNx8_kernel.cu /
    codeNx8_gemv_fused in codeNx8_kernel.cpp for why this exists -- it
    removes the aten::select/aten::empty/separate-mul/clone overhead that
    dominates codeNx8_matmat's latency at batch=1.

    Shape/dtype/device validation happens in C++ (TORCH_CHECK in
    cnx8_check_gemv_args): at batch=1 the per-call Python-side asserts cost
    ~2-3us of host time, comparable to the kernel itself."""
    _gemv_fused(input, output, codes, codebooks, scales, bias)
    return output


_gemv_fused = _KERNEL.codeNx8_gemv_fused


def codeNx8_repack(codes: torch.Tensor) -> torch.Tensor:
    """One-time (load-time) relayout of AQLM codes [M, num_groups, NC] into the
    LUT kernel's coalesced layout [num_groups/16, NC, M, 16]: for each 16-group
    chunk, the q-th 16 bytes of every row are stored next to each other, so a
    warp's code load is one contiguous 512B segment instead of 32 scattered
    rows. The result can be passed anywhere codes are accepted by
    codeNx8_gemv_fused / codeNx8_gemv_lut (batch=1 only)."""
    m, num_groups, nc = codes.shape
    assert num_groups % 16 == 0, "packed layout needs in_features % 128 == 0"
    return codes.reshape(m, num_groups // 16, nc, 16).permute(1, 2, 0, 3).contiguous()


def codeNx8_gemv_lut(input, output, codes, codebooks, scales, bias, rpt: int = 0, ksplit: int = 0):
    """Tuning entry: runs the LUT kernel with explicit rows-per-thread / split-K
    (0 = heuristic). Returns the plan used [rpt, tiles, ksplit, chunks_per_split]."""
    return _KERNEL.codeNx8_gemv_lut(input, output, codes, codebooks, scales, bias, rpt, ksplit)


class CodeNx8Linear:
    """Minimal stateful wrapper with a preallocated output
    pattern: the output buffer is allocated once, and codes are repacked into
    the LUT kernel's coalesced layout once, not on every forward call."""

    def __init__(self, codes, codebooks, scales, bias=None):
        self.codes = codeNx8_repack(codes) if codes.shape[1] % 16 == 0 else codes
        self.codebooks, self.scales, self.bias = codebooks, scales, bias
        self.output = torch.zeros(codes.shape[0], device=codes.device, dtype=codebooks.dtype)

    def forward(self, input_1d):
        return codeNx8_gemv_fused(input_1d, self.output, self.codes, self.codebooks, self.scales, self.bias)
