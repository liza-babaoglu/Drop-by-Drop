"""
Correctness check for the CodeNx8 CUDA kernel against the reference dequantize + matmul
(src.utils._dequantize_weight, the function the quantized model itself uses).

Run on a GPU node, from the repository root:
    python -m kernels.test_codeNx8
"""
import sys

import torch
import torch.nn.functional as F

from kernels.codeNx8_kernel import codeNx8_gemv_fused, codeNx8_gemv_lut, codeNx8_matmat, codeNx8_repack
from src.utils import _dequantize_weight


def dequantize_gemm(x, codes, codebooks, scales, bias):
    """Reference: y = x @ W^T + b with W dequantized from all codebooks. Codes are stored as int8 (as the
    kernel takes them); as unsigned 8-bit indices they are codes mod 256."""
    weight = _dequantize_weight(codes.to(torch.int64) % codebooks.shape[1], codebooks, scales)
    return F.linear(x, weight.to(x.dtype), bias)

IN_GROUP_SIZE = 8
CODEBOOK_SIZE = 256


def rel_err_ok(ref32, got32, dtype):
    # Elementwise max-relative-error is dominated by near-zero entries that arise from
    # random cancellation in this synthetic (untrained) data and is not a meaningful
    # correctness signal on its own; use whole-vector relative L2 error instead, which is
    # the standard way to compare two fp16/bf16 GEMM implementations that may differ in
    # summation order/intermediate precision.
    l2_rel_err = ((ref32 - got32).norm() / ref32.norm().clamp_min(1e-6)).item()
    abs_err = (ref32 - got32).abs().max().item()
    tol = 0.03 if dtype == torch.float16 else 0.05
    return l2_rel_err < tol, l2_rel_err, abs_err


def check(num_codebooks, out_features, in_features, batch, dtype):
    device = "cuda"
    num_in_groups = in_features // IN_GROUP_SIZE
    codes = torch.randint(-128, 128, (out_features, num_in_groups, num_codebooks), device=device, dtype=torch.int8)
    codebooks = torch.randn(num_codebooks, CODEBOOK_SIZE, 1, IN_GROUP_SIZE, device=device, dtype=dtype) * 0.1
    scales = torch.rand(out_features, 1, 1, 1, device=device, dtype=dtype) * 0.5 + 0.5
    bias = torch.randn(out_features, device=device, dtype=dtype) * 0.1
    x = torch.randn(batch, in_features, device=device, dtype=dtype)

    ref = dequantize_gemm(x, codes.to(torch.int32), codebooks, scales, bias)
    got = codeNx8_matmat(x, codes, codebooks, scales, bias)

    ok, l2_rel_err, abs_err = rel_err_ok(ref.float(), got.float(), dtype)
    status = "OK" if ok else "FAIL"
    print(
        f"[{status}] matmat   N={num_codebooks} shape=({out_features},{in_features}) batch={batch} dtype={dtype} "
        f"l2_rel_err={l2_rel_err:.4e} max_abs_err={abs_err:.4e}"
    )
    return ok


def check_fused(num_codebooks, out_features, in_features, dtype):
    """codeNx8_gemv_fused (batch=1, the batch-1 path the benchmarks
    now use) exercises the duplicated shared-memory codebook table added in
    codeNx8_kernel.cu (see codeNx8_dup_for) -- checked separately from codeNx8_matmat
    since it's a different kernel launch (CodeNx8MatVecFused vs CodeNx8MatVec) with its
    own dynamic-shared-memory sizing and dup_lane indexing that needs its own coverage."""
    device = "cuda"
    num_in_groups = in_features // IN_GROUP_SIZE
    codes = torch.randint(-128, 128, (out_features, num_in_groups, num_codebooks), device=device, dtype=torch.int8)
    codebooks = torch.randn(num_codebooks, CODEBOOK_SIZE, 1, IN_GROUP_SIZE, device=device, dtype=dtype) * 0.1
    scales = torch.rand(out_features, 1, 1, 1, device=device, dtype=dtype) * 0.5 + 0.5
    bias = torch.randn(out_features, device=device, dtype=dtype) * 0.1
    x = torch.randn(1, in_features, device=device, dtype=dtype)

    ref = dequantize_gemm(x, codes.to(torch.int32), codebooks, scales, bias).reshape(out_features)

    x_1d = x.reshape(in_features)
    output = torch.zeros(out_features, device=device, dtype=dtype)
    got = codeNx8_gemv_fused(x_1d, output, codes, codebooks, scales, bias)

    ok, l2_rel_err, abs_err = rel_err_ok(ref.float(), got.float(), dtype)
    status = "OK" if ok else "FAIL"
    print(
        f"[{status}] fused    N={num_codebooks} shape=({out_features},{in_features}) batch=1 dtype={dtype} "
        f"l2_rel_err={l2_rel_err:.4e} max_abs_err={abs_err:.4e}"
    )
    return ok


def check_lut_paths(num_codebooks, out_features, in_features, dtype):
    """The LUT kernel (what codeNx8_gemv_fused uses when in_features % 128 == 0)
    under every launch plan the heuristic can pick: split-K 1 (direct write) and
    >1 (workspace + last-block reduction), rows-per-thread 1, 2, 4 and 8, partial last
    row tile. Also checks repeated launches are bit-identical, which verifies the
    split-K tickets are reset correctly and the reduction order is fixed."""
    device = "cuda"
    num_in_groups = in_features // IN_GROUP_SIZE
    codes = torch.randint(-128, 128, (out_features, num_in_groups, num_codebooks), device=device, dtype=torch.int8)
    codebooks = torch.randn(num_codebooks, CODEBOOK_SIZE, 1, IN_GROUP_SIZE, device=device, dtype=dtype) * 0.1
    scales = torch.rand(out_features, 1, 1, 1, device=device, dtype=dtype) * 0.5 + 0.5
    bias = torch.randn(out_features, device=device, dtype=dtype) * 0.1
    x = torch.randn(1, in_features, device=device, dtype=dtype)
    ref = dequantize_gemm(x, codes.to(torch.int32), codebooks, scales, bias).reshape(out_features).float()
    x_1d = x.reshape(in_features)
    packed = codeNx8_repack(codes)

    all_ok = True
    num_chunks = in_features // 128
    for rpt in (1, 2, 4, 8):
        for ksplit in sorted({1, 2, min(7, num_chunks), num_chunks, 0}):
            out = torch.zeros(out_features, device=device, dtype=dtype)
            plan = codeNx8_gemv_lut(x_1d, out, codes, codebooks, scales, bias, rpt, ksplit)
            first = out.clone()
            for _ in range(3):
                codeNx8_gemv_lut(x_1d, out, codes, codebooks, scales, bias, rpt, ksplit)
            deterministic = torch.equal(first, out)
            # Packed layout only changes where code bytes live, not the math: must be bit-identical.
            out_packed = torch.zeros_like(out)
            codeNx8_gemv_lut(x_1d, out_packed, packed, codebooks, scales, bias, rpt, ksplit)
            packed_same = torch.equal(out_packed, out)
            ok, l2_rel_err, abs_err = rel_err_ok(ref, out.float(), dtype)
            ok = ok and deterministic and packed_same and len(plan) == 4
            all_ok &= ok
            print(
                f"[{'OK' if ok else 'FAIL'}] lut      N={num_codebooks} shape=({out_features},{in_features}) dtype={dtype} "
                f"plan[rpt,tiles,ksplit,cps]={plan} l2_rel_err={l2_rel_err:.4e} max_abs_err={abs_err:.4e} "
                f"deterministic={deterministic} packed_same={packed_same}"
            )
    out_packed = torch.zeros(out_features, device=device, dtype=dtype)
    codeNx8_gemv_fused(x_1d, out_packed, packed, codebooks, scales, bias)
    ok, l2_rel_err, abs_err = rel_err_ok(ref, out_packed.float(), dtype)
    all_ok &= ok
    print(
        f"[{'OK' if ok else 'FAIL'}] packed   N={num_codebooks} shape=({out_features},{in_features}) dtype={dtype} "
        f"(codeNx8_gemv_fused) l2_rel_err={l2_rel_err:.4e} max_abs_err={abs_err:.4e}"
    )
    return all_ok


def main():
    assert torch.cuda.is_available(), "This test requires a GPU."
    torch.manual_seed(0)
    all_ok = True
    for dtype in (torch.float16, torch.bfloat16):
        for num_codebooks in (3, 4, 5):
            for out_features, in_features in [(896, 896), (128, 896), (4864, 896), (896, 4864)]:
                for batch in (1, 4):
                    all_ok &= check(num_codebooks, out_features, in_features, batch, dtype)
                all_ok &= check_fused(num_codebooks, out_features, in_features, dtype)
            # (1000, 1088): in_features % 128 != 0 -> fused falls back to CodeNx8MatVecFused.
            for out_features, in_features in [(4096, 14336), (27648, 5120), (1000, 1088)]:
                all_ok &= check_fused(num_codebooks, out_features, in_features, dtype)
            for out_features, in_features in [(896, 896), (1000, 4864), (14336, 4096)]:
                all_ok &= check_lut_paths(num_codebooks, out_features, in_features, dtype)
    print("\nALL PASSED" if all_ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
