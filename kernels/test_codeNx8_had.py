"""
Correctness check for the DbyD-Hadamard kernel (codeNx8_had_kernel.cu).

Reference = what src/aq.py QuantizedLinear._forward computes:
    x' = blockFWHT(signs * x) / sqrt(B)   (fp32, then cast to the input dtype)
    y  = F.linear(x', dequantized W with the first k codebooks) (* scale, + bias)

Two modes:
  synthetic (default):   python -m kernels.test_codeNx8_had        (from the repository root)
      random layers, every launch plan, drop levels k=2..5 from one 5-codebook packed tensor,
      bit-identity of drop-k vs. a natively packed k-codebook tensor, determinism, the
      standalone rotation kernel, and fused vs. unfused (had_rotate + plain codeNx8).
  checkpoint:  python -m kernels.test_codeNx8_had --checkpoint <DbyD checkpoint dir> [...]
      every linear of block 0 of a real DbyD checkpoint, reference weight from the repo's own
      src.utils._dequantize_weight.
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

from kernels.codeNx8_had_kernel import (
    HadCodeNx8Linear, had_gemv_fused, had_gemv_lut, had_pack_codes, had_pack_sign_bits, had_pack_signs,
    had_rotate, hadamard_rotate_reference,
)


def rel_err_ok(ref32, got32, dtype):
    # Same criterion as test_codeNx8.py: whole-vector relative L2 error (elementwise
    # relative error is dominated by near-zero outputs from random cancellation).
    l2_rel_err = ((ref32 - got32).norm() / ref32.norm().clamp_min(1e-6)).item()
    abs_err = (ref32 - got32).abs().max().item()
    tol = 0.03 if dtype == torch.float16 else 0.05
    return l2_rel_err < tol, l2_rel_err, abs_err


def reference(x, codes, codebooks, scales, bias, signs, block, k):
    xr = hadamard_rotate_reference(x, signs, block).float()
    cb = codebooks[:k].float()
    w = cb[torch.arange(k, device=cb.device), codes[..., :k].long() & 0xFF].sum(2)   # [M, G, 1, 8]
    w = w.reshape(codes.shape[0], -1) * scales.float().reshape(-1, 1)
    return F.linear(xr, w, None if bias is None else bias.float())


def make_layer(out_features, in_features, nc, dtype, device="cuda"):
    codes = torch.randint(0, 256, (out_features, in_features // 8, nc), device=device, dtype=torch.int32)
    codebooks = torch.randn(nc, 256, 1, 8, device=device, dtype=dtype) * 0.1
    scales = torch.rand(out_features, device=device, dtype=dtype) * 0.5 + 0.5
    bias = torch.randn(out_features, device=device, dtype=dtype) * 0.1
    signs = torch.randint(0, 2, (in_features,), device=device) * 2 - 1
    x = torch.randn(in_features, device=device, dtype=dtype)
    return x, codes, codebooks, scales, bias, signs


def report(tag, ok, extra):
    print(f"[{'OK' if ok else 'FAIL'}] {tag} {extra}")
    return ok


def check_rotate(in_features, block, dtype):
    x = torch.randn(in_features, device="cuda", dtype=dtype)
    signs = torch.randint(0, 2, (in_features,), device="cuda") * 2 - 1
    ref = hadamard_rotate_reference(x, signs, block).float()
    got = torch.empty_like(x)
    had_rotate(x, got, had_pack_sign_bits(signs), block)
    # Both round the same fp32 value once; only fp32 summation order differs -> within 1 ulp.
    err = ((ref - got.float()).abs() / ref.abs().clamp_min(1e-3)).max().item()
    tol = 1e-2 if dtype == torch.bfloat16 else 2e-3
    return report("rotate  ", err < tol, f"K={in_features} B={block} dtype={dtype} max_rel_err={err:.2e}")


def check_fused(out_features, in_features, block, dtype, nc_stored=5):
    x, codes, codebooks, scales, bias, signs = make_layer(out_features, in_features, nc_stored, dtype)
    packed = had_pack_codes(codes)
    sw = had_pack_signs(signs, block)
    all_ok = True
    for k in range(2, nc_stored + 1):
        ref = reference(x, codes, codebooks, scales, bias, signs, block, k)
        out = torch.zeros(out_features, device="cuda", dtype=dtype)
        had_gemv_fused(x, out, packed, codebooks, sw, scales, bias, block, k)
        ok, l2, ab = rel_err_ok(ref, out.float(), dtype)
        # Drop semantics: first k planes of the 5-codebook tensor == natively packed k codebooks.
        out_native = torch.zeros_like(out)
        had_gemv_fused(x, out_native, had_pack_codes(codes[..., :k].contiguous()), codebooks[:k].contiguous(),
                       sw, scales, bias, block, 0)
        same = torch.equal(out, out_native)
        all_ok &= report("fused   ", ok and same,
                         f"k={k}/{nc_stored} shape=({out_features},{in_features}) B={block} dtype={dtype} "
                         f"l2_rel_err={l2:.4e} max_abs_err={ab:.4e} drop==native={same}")
    return all_ok


def check_lut_paths(out_features, in_features, block, dtype, k):
    """Every launch plan the heuristic can pick (split-K 1 / >1, rpt 1/2/4, partial row tile),
    and repeated launches bit-identical (split-K tickets reset, fixed reduction order)."""
    x, codes, codebooks, scales, bias, signs = make_layer(out_features, in_features, 5, dtype)
    packed, sw = had_pack_codes(codes), had_pack_signs(signs, block)
    ref = reference(x, codes, codebooks, scales, bias, signs, block, k)
    num_chunks = in_features // 128
    all_ok = True
    for rpt in (1, 2, 4):
        for ksplit in sorted({1, 2, min(7, num_chunks), num_chunks, 0}):
            out = torch.zeros(out_features, device="cuda", dtype=dtype)
            plan = had_gemv_lut(x, out, packed, codebooks, sw, scales, bias, block, k, rpt, ksplit)
            first = out.clone()
            for _ in range(3):
                had_gemv_lut(x, out, packed, codebooks, sw, scales, bias, block, k, rpt, ksplit)
            det = torch.equal(first, out)
            ok, l2, ab = rel_err_ok(ref, out.float(), dtype)
            all_ok &= report("lut     ", ok and det and len(plan) == 4,
                             f"k={k} shape=({out_features},{in_features}) B={block} dtype={dtype} "
                             f"plan[rpt,tiles,ksplit,cps]={plan} l2_rel_err={l2:.4e} deterministic={det}")
    return all_ok


def check_unfused(out_features, in_features, block, dtype, k):
    """Fused kernel vs. the two-launch path the benchmark uses as 'unfused' (had_rotate, then the
    plain codeNx8 LUT GEMV on the rotated input)."""
    from kernels.codeNx8_kernel import codeNx8_gemv_fused, codeNx8_repack
    x, codes, codebooks, scales, bias, signs = make_layer(out_features, in_features, 5, dtype)
    ref = reference(x, codes, codebooks, scales, bias, signs, block, k)
    xr = torch.empty_like(x)
    had_rotate(x, xr, had_pack_sign_bits(signs), block)
    codes_k = codeNx8_repack((codes[..., :k] & 0xFF).to(torch.uint8).view(torch.int8).contiguous())
    out_u = torch.zeros(out_features, device="cuda", dtype=dtype)
    codeNx8_gemv_fused(xr, out_u, codes_k, codebooks[:k].contiguous(), scales, bias)
    out_f = torch.zeros_like(out_u)
    had_gemv_fused(x, out_f, had_pack_codes(codes), codebooks, had_pack_signs(signs, block), scales, bias, block, k)
    ok_u, l2_u, _ = rel_err_ok(ref, out_u.float(), dtype)
    ok_f, l2_f, _ = rel_err_ok(ref, out_f.float(), dtype)
    l2_fu = ((out_u.float() - out_f.float()).norm() / out_u.float().norm()).item()
    return report("unfused ", ok_u and ok_f and l2_fu < 1e-2,
                  f"k={k} shape=({out_features},{in_features}) B={block} dtype={dtype} "
                  f"l2(unfused,ref)={l2_u:.4e} l2(fused,ref)={l2_f:.4e} l2(fused,unfused)={l2_fu:.4e}")


def check_checkpoint(path, dtype):
    from src.utils import _dequantize_weight
    blob = torch.load(os.path.join(path, "0.pth"), map_location="cpu", weights_only=False)
    all_ok = True
    for name, mod in blob.named_modules():
        if not hasattr(mod, "rotation_signs"):
            continue
        mod = mod.cuda()
        qw = mod.quantized_weight
        nc = qw.num_codebooks
        x = torch.randn(qw.in_features, device="cuda", dtype=dtype)
        for k in range(2, nc + 1):
            lin = HadCodeNx8Linear.from_quantized_linear(mod, num_codebooks=k, dtype=dtype)
            got = lin.forward(x).float()
            with torch.no_grad():
                codes = qw.codes if qw.codes is not None else qw.codes_storage()
                w = _dequantize_weight(codes.long(), qw.get_codebooks().float(), qw.get_scales().float(), k)
                xr = hadamard_rotate_reference(x, mod.rotation_signs, mod.rotation_block_size).float()
                ref = F.linear(xr, w, None if mod.bias is None else mod.bias.float())
            ok, l2, ab = rel_err_ok(ref, got, dtype)
            all_ok &= report("ckpt    ", ok,
                             f"{os.path.basename(path)} {name} k={k}/{nc} shape=({qw.out_features},{qw.in_features}) "
                             f"B={mod.rotation_block_size} fast={lin.fast} dtype={dtype} l2_rel_err={l2:.4e} max_abs_err={ab:.4e}")
    return all_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", nargs="*", default=None, help="DbyD-Hadamard checkpoint dirs (<i>.pth blocks)")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "This test requires a GPU."
    torch.manual_seed(0)
    all_ok = True
    if args.checkpoint:
        for path in args.checkpoint:
            for dtype in (torch.float16, torch.bfloat16):
                all_ok &= check_checkpoint(path, dtype)
    else:
        for dtype in (torch.float16, torch.bfloat16):
            for in_features, block in [(896, 128), (4864, 256), (4096, 256), (1024, 128), (27648, 256)]:
                all_ok &= check_rotate(in_features, block, dtype)
            # (896, *) is Qwen2.5-0.5B's B=128 case; (1000, *) has a partial last row tile.
            for out_features, in_features, block in [(896, 896, 128), (4864, 896, 128), (896, 4864, 256),
                                                      (1000, 4096, 256), (4096, 14336, 256), (27648, 5120, 256)]:
                all_ok &= check_fused(out_features, in_features, block, dtype)
            for out_features, in_features, block in [(896, 896, 128), (1000, 4864, 256), (14336, 4096, 256)]:
                for k in (3, 5):
                    all_ok &= check_lut_paths(out_features, in_features, block, dtype, k)
            for k in (3, 4, 5):
                all_ok &= check_unfused(4096, 4096, 256, dtype, k)
                all_ok &= check_unfused(4864, 896, 128, dtype, k)
    print("\nALL PASSED" if all_ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
