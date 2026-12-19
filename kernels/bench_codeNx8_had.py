"""
Latency benchmark for the DbyD-Hadamard kernel (codeNx8_had_kernel.cu), same methodology,
shapes and output conventions as bench_codeNx8.py.

Per (model, shape, bits = k active codebooks):
  had        ours: rotation + LUT GEMV + scale fused, one launch. Codes are packed ONCE with 5
             codebooks (a DbyD checkpoint) and run with the first k -- the drop-level deployment;
             the kernel reads only k code planes, so this is the same traffic as a native k.
  unfused    had_rotate (standalone rotation kernel) + plain codeNx8_gemv_fused: two launches.
  norot      plain codeNx8_gemv_fused without any rotation (the existing kernel): the rotation
             overhead reference. Not a valid DbyD-Hadamard computation on its own.
  cublas     dense fp16 F.linear (no rotation).
Hadamard block size per shape follows aq_engine.py: 256 if in_features % 256 == 0, else 128.

Usage (GPU node, from the repository root):
    python -m kernels.bench_codeNx8_had --json results_had.json --flush dirty
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

from kernels.codeNx8_had_kernel import had_gemv_fused, had_pack_codes, had_pack_sign_bits, had_pack_signs, had_rotate
from kernels.codeNx8_kernel import codeNx8_gemv_fused, codeNx8_repack

IN_GROUP_SIZE = 8
CODEBOOK_SIZE = 256
NC_STORED = 5
BITWIDTHS = (3, 4, 5)
N_REPS = 3


def make_shapes(hidden_size, intermediate_size, num_attention_heads, num_key_value_heads, head_dim=None):
    if head_dim is None:
        head_dim = hidden_size // num_attention_heads
    q = num_attention_heads * head_dim
    return {
        "square": (q, hidden_size),
        "expand": (intermediate_size, hidden_size),
        "contract": (hidden_size, intermediate_size),
    }


# Same shapes as bench_codeNx8.py (from each model's config.json).
MODELS = {
    "Qwen2.5-0.5B": make_shapes(896, 4864, 14, 2),
    "Qwen2.5-3B": make_shapes(2048, 11008, 16, 2),
    "Qwen2.5-7B": make_shapes(3584, 18944, 28, 4),
    "Qwen2.5-14B": make_shapes(5120, 13824, 40, 8),
    "Qwen2.5-32B": make_shapes(5120, 27648, 40, 8),
    "Gemma-2B": make_shapes(2048, 16384, 8, 1, head_dim=256),
    "Mistral-7B-v0.3": make_shapes(4096, 14336, 32, 8),
    "Llama-3-8B": make_shapes(4096, 14336, 32, 8),
}


def time_once(f, warmup, iters):
    for _ in range(warmup):
        f()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def time_once_cold(f, flush, warmup, iters):
    for _ in range(warmup):
        flush()
        torch.cuda.synchronize()
        f()
    torch.cuda.synchronize()
    total = 0.0
    for _ in range(iters):
        flush()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        f()
        torch.cuda.synchronize()
        total += time.perf_counter() - t0
    return total / iters


def benchmark_reps(f, warmup, iters, n_reps=N_REPS):
    reps = [time_once(f, warmup, iters) for _ in range(n_reps)]
    return statistics.mean(reps), (statistics.pstdev(reps) if n_reps > 1 else 0.0)


def benchmark_reps_cold(f, flush, warmup, iters, n_reps=N_REPS):
    reps = [time_once_cold(f, flush, warmup, iters) for _ in range(n_reps)]
    return statistics.mean(reps), (statistics.pstdev(reps) if n_reps > 1 else 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=str, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup-cold", type=int, default=10)
    parser.add_argument("--iters-cold", type=int, default=100)
    parser.add_argument("--flush", choices=("dirty", "clean"), default="dirty",
                        help="dirty: flush_buf.add_(1.0) (paper tables); clean: read-only flush_buf.sum()")
    args = parser.parse_args()

    assert torch.cuda.is_available()
    device = "cuda"
    dtype = torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch={torch.__version__}, dtype={dtype}, N_REPS={N_REPS}, "
          f"flush={args.flush}, codes stored with {NC_STORED} codebooks\n")

    flush_buf = torch.zeros((384 * 1024 * 1024) // 2, dtype=dtype, device=device)

    def flush():
        # Must match the --flush of every other benchmark in the same table.
        if args.flush == "dirty":
            flush_buf.add_(1.0)
        else:
            flush_buf.sum()

    def measure(f):
        hot = benchmark_reps(f, args.warmup, args.iters)
        cold = benchmark_reps_cold(f, flush, args.warmup_cold, args.iters_cold)
        return hot, cold

    rows = []
    print(f"{'model':<16}{'shape':<10}{'N':<8}{'K':<8}{'B':<5}{'bits':<6}"
          f"{'cublas_cold':<13}{'had_hot':<10}{'had_cold':<10}{'unfused_cold':<14}{'norot_cold':<12}{'rot_ovh':<8}")
    for model_name, shapes in MODELS.items():
        for shape_name, (out_features, in_features) in shapes.items():
            block = 256 if in_features % 256 == 0 else 128
            weight_fp16 = torch.randn(out_features, in_features, device=device, dtype=dtype) * 0.02
            x_dense = torch.randn(in_features, device=device, dtype=dtype)
            (cb_hot, cb_hot_s), (cb_cold, cb_cold_s) = measure(lambda: F.linear(x_dense, weight_fp16))

            codes = torch.randint(0, CODEBOOK_SIZE, (out_features, in_features // IN_GROUP_SIZE, NC_STORED),
                                  device=device, dtype=torch.int32)
            codebooks = torch.randn(NC_STORED, CODEBOOK_SIZE, 1, IN_GROUP_SIZE, device=device, dtype=dtype)
            scales = torch.rand(out_features, 1, 1, 1, device=device, dtype=dtype) * 0.5 + 0.5
            signs = torch.randint(0, 2, (in_features,), device=device) * 2 - 1
            x = torch.randn(in_features, device=device, dtype=dtype)
            output = torch.zeros(out_features, device=device, dtype=dtype)
            bias = None

            # One-time load-time packing (not timed).
            packed = had_pack_codes(codes)
            sign_words = had_pack_signs(signs, block)
            sign_bits = had_pack_sign_bits(signs)
            x_rot = torch.empty_like(x)

            for k in BITWIDTHS:
                codes_k = codeNx8_repack((codes[..., :k] & 0xFF).to(torch.uint8).view(torch.int8).contiguous())
                codebooks_k = codebooks[:k].contiguous()

                def call_had():
                    had_gemv_fused(x, output, packed, codebooks, sign_words, scales, bias, block, k)

                def call_unfused():
                    had_rotate(x, x_rot, sign_bits, block)
                    codeNx8_gemv_fused(x_rot, output, codes_k, codebooks_k, scales, bias)

                def call_norot():
                    codeNx8_gemv_fused(x, output, codes_k, codebooks_k, scales, bias)

                (h_hot, h_hot_s), (h_cold, h_cold_s) = measure(call_had)
                (u_hot, u_hot_s), (u_cold, u_cold_s) = measure(call_unfused)
                (n_hot, n_hot_s), (n_cold, n_cold_s) = measure(call_norot)

                print(f"{model_name:<16}{shape_name:<10}{out_features:<8}{in_features:<8}{block:<5}{k:<6}"
                      f"{cb_cold*1e6:<13.2f}{h_hot*1e6:<10.2f}{h_cold*1e6:<10.2f}{u_cold*1e6:<14.2f}"
                      f"{n_cold*1e6:<12.2f}{h_cold/n_cold:<8.3f}")
                rows.append({
                    "model": model_name, "shape": shape_name, "N": out_features, "K": in_features,
                    "bits": k, "block": block, "nc_stored": NC_STORED,
                    "cublas_hot_us": cb_hot * 1e6, "cublas_hot_std_us": cb_hot_s * 1e6,
                    "cublas_cold_us": cb_cold * 1e6, "cublas_cold_std_us": cb_cold_s * 1e6,
                    "had_hot_us": h_hot * 1e6, "had_hot_std_us": h_hot_s * 1e6,
                    "had_cold_us": h_cold * 1e6, "had_cold_std_us": h_cold_s * 1e6,
                    "unfused_hot_us": u_hot * 1e6, "unfused_hot_std_us": u_hot_s * 1e6,
                    "unfused_cold_us": u_cold * 1e6, "unfused_cold_std_us": u_cold_s * 1e6,
                    "norot_hot_us": n_hot * 1e6, "norot_hot_std_us": n_hot_s * 1e6,
                    "norot_cold_us": n_cold * 1e6, "norot_cold_std_us": n_cold_s * 1e6,
                })

    with open(args.json, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nWrote {len(rows)} rows to {args.json}")


if __name__ == "__main__":
    main()
