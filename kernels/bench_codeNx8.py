"""
Batch-1 latency benchmark: codeNx8 (N in {3,4,5} 8-bit codebooks) vs. cuBLAS fp16 dense, on the linear-layer shapes
of each model (random weights; latency does not depend on the values). Hot = codes L2-resident; cold = L2 flushed
before every call (--flush dirty: writing flush, as in the paper tables; clean: read-only flush).

With --aqlm (needs `pip install aqlm[gpu]`), also times what AQLM's own library runs at these settings: triton_matmul
for N=4 and the dequantize+GEMM fallback for N=3,5 (Triton needs a power-of-two range), plus, separately, AQLM's
hand-written code2x8 kernel at N=2 as a reference point (a different bit budget, not a head-to-head).

Statistical rigor for a paper table: every (shape, bits, hot/cold) cell is
measured as N_REPS independent repetitions of a (warmup + iters) loop, and we
report mean +/- population std across those repetition means -- not just a
single mean over iters, which would understate run-to-run variance (thermal
state, scheduler jitter, etc).

Usage (GPU node, from the repository root):
    python -m kernels.bench_codeNx8 --json results_codeNx8.json [--aqlm --json-native results_aqlm_native.json]
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

from kernels.codeNx8_kernel import codeNx8_gemv_fused, codeNx8_repack

IN_GROUP_SIZE = 8
CODEBOOK_SIZE = 256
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


# Shapes from each model's config.json.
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


def make_layer(out_features, in_features, num_codebooks, device, dtype):
    num_in_groups = in_features // IN_GROUP_SIZE
    codes = torch.randint(-128, 128, (out_features, num_in_groups, num_codebooks), device=device, dtype=torch.int8)
    codebooks = torch.randn(num_codebooks, CODEBOOK_SIZE, 1, IN_GROUP_SIZE, device=device, dtype=dtype)
    scales = torch.rand(out_features, 1, 1, 1, device=device, dtype=dtype) * 0.5 + 0.5
    bias = None
    input_vec_1d = torch.randn(in_features, device=device, dtype=dtype)
    output = torch.zeros(out_features, device=device, dtype=dtype)
    return input_vec_1d, output, codes, codebooks, scales, bias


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
    parser.add_argument("--json", type=str, required=True, help="path for the main (N in {3,4,5}) results JSON")
    parser.add_argument("--aqlm", action="store_true",
                        help="also time AQLM's own kernels (needs `pip install aqlm[gpu]`): what AQLM dispatches to "
                             "at N in {3,4,5}, and its hand-written code2x8 kernel at N=2 (written to --json-native)")
    parser.add_argument("--json-native", type=str, default=None, help="with --aqlm: path for the N=2 code2x8 JSON")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup-cold", type=int, default=8)
    parser.add_argument("--iters-cold", type=int, default=60)
    parser.add_argument("--flush", choices=("dirty", "clean"), default="dirty",
                        help="dirty: flush_buf.add_(1.0) (paper tables); clean: read-only flush_buf.sum()")
    args = parser.parse_args()

    assert torch.cuda.is_available()
    device = "cuda"
    dtype = torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch={torch.__version__}, dtype={dtype}, N_REPS={N_REPS}, flush={args.flush}\n")

    if args.aqlm:
        from aqlm.inference_kernels.dequantization import dequantize_gemm
        from aqlm.inference_kernels.triton_kernel import triton_matmul

    flush_elems = (384 * 1024 * 1024) // 2
    flush_buf = torch.zeros(flush_elems, dtype=dtype, device=device)

    def flush():
        # dirty (default, the paper tables): add_ leaves L2 full of dirty lines whose write-back
        # competes with the timed kernel's reads. clean: read-only sum() leaves clean lines.
        # Every benchmark in one table must use the same --flush.
        if args.flush == "dirty":
            flush_buf.add_(1.0)
        else:
            flush_buf.sum()

    # ---------- main sweep: cuBLAS / codeNx8 (ours) / AQLM-today, N in {3,4,5} ----------
    rows = []
    header = (
        f"{'model':<16}{'shape':<10}{'N':<8}{'K':<8}{'bits':<6}"
        f"{'cublas_hot':<16}{'cublas_cold':<17}{'ours_hot':<16}{'ours_cold':<17}"
        f"{'aqlm_today_hot':<18}{'aqlm_today_cold':<19}"
    )
    print(header)
    for model_name, shapes in MODELS.items():
        for shape_name, (out_features, in_features) in shapes.items():
            weight_fp16 = torch.randn(out_features, in_features, device=device, dtype=dtype) * 0.02
            x_dense = torch.randn(in_features, device=device, dtype=dtype)
            cublas_hot_m, cublas_hot_s = benchmark_reps(lambda: F.linear(x_dense, weight_fp16), args.warmup, args.iters)
            cublas_cold_m, cublas_cold_s = benchmark_reps_cold(
                lambda: F.linear(x_dense, weight_fp16), flush, args.warmup_cold, args.iters_cold
            )

            for num_codebooks in BITWIDTHS:
                iv, output, codes, codebooks, scales, bias = make_layer(
                    out_features, in_features, num_codebooks, device, dtype
                )

                # One-time load-time relayout; not timed.
                codes_packed = codeNx8_repack(codes) if in_features % 128 == 0 else codes

                def call_ours():
                    codeNx8_gemv_fused(iv, output, codes_packed, codebooks, scales, bias)

                ours_hot_m, ours_hot_s = benchmark_reps(call_ours, args.warmup, args.iters)
                ours_cold_m, ours_cold_s = benchmark_reps_cold(call_ours, flush, args.warmup_cold, args.iters_cold)

                x2 = iv.unsqueeze(0)  # aqlm's triton_matmul / dequantize_gemm expect a batch dim
                if not args.aqlm:
                    call_aqlm_today = None
                elif num_codebooks == 4:
                    codes_i16 = codes.to(torch.int16)

                    def call_aqlm_today():
                        triton_matmul(x2, codes_i16, codebooks, scales, bias)

                else:
                    codes_i32 = codes.to(torch.int32)

                    def call_aqlm_today():
                        dequantize_gemm(x2, codes_i32, codebooks, scales, bias)

                if call_aqlm_today is None:
                    aqlm_hot_m = aqlm_hot_s = aqlm_cold_m = aqlm_cold_s = float("nan")
                else:
                    aqlm_hot_m, aqlm_hot_s = benchmark_reps(call_aqlm_today, args.warmup, args.iters)
                    aqlm_cold_m, aqlm_cold_s = benchmark_reps_cold(
                        call_aqlm_today, flush, args.warmup_cold, args.iters_cold
                    )

                print(
                    f"{model_name:<16}{shape_name:<10}{out_features:<8}{in_features:<8}{num_codebooks:<6}"
                    f"{cublas_hot_m*1e6:<16.2f}{cublas_cold_m*1e6:<17.2f}"
                    f"{ours_hot_m*1e6:<16.2f}{ours_cold_m*1e6:<17.2f}"
                    f"{aqlm_hot_m*1e6:<18.2f}{aqlm_cold_m*1e6:<19.2f}"
                )
                rows.append({
                    "model": model_name, "shape": shape_name, "N": out_features, "K": in_features,
                    "bits": num_codebooks,
                    "cublas_hot_us": cublas_hot_m * 1e6, "cublas_hot_std_us": cublas_hot_s * 1e6,
                    "cublas_cold_us": cublas_cold_m * 1e6, "cublas_cold_std_us": cublas_cold_s * 1e6,
                    "codeNx8_hot_us": ours_hot_m * 1e6, "codeNx8_hot_std_us": ours_hot_s * 1e6,
                    "codeNx8_cold_us": ours_cold_m * 1e6, "codeNx8_cold_std_us": ours_cold_s * 1e6,
                    "aqlm_today_hot_us": aqlm_hot_m * 1e6, "aqlm_today_hot_std_us": aqlm_hot_s * 1e6,
                    "aqlm_today_cold_us": aqlm_cold_m * 1e6, "aqlm_today_cold_std_us": aqlm_cold_s * 1e6,
                })

    with open(args.json, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nWrote {len(rows)} rows to {args.json}")

    # ---------- supplementary: AQLM-native code2x8_matmat at N=2 (their own fast kernel) ----------
    if not (args.aqlm and args.json_native):
        return
    print("\n\n===== AQLM-native code2x8_matmat (N=2, their own hand-written fast kernel) =====")
    from aqlm.inference_kernels.cuda_kernel import CUDA_KERNEL  # noqa: E402, F401 (registers torch.ops.aqlm.*)

    native_rows = []
    header2 = f"{'model':<16}{'shape':<10}{'N':<8}{'K':<8}{'cublas_hot':<16}{'cublas_cold':<17}{'aqlm_native_hot':<18}{'aqlm_native_cold':<19}"
    print(header2)
    for model_name, shapes in MODELS.items():
        for shape_name, (out_features, in_features) in shapes.items():
            weight_fp16 = torch.randn(out_features, in_features, device=device, dtype=dtype) * 0.02
            x_dense = torch.randn(1, in_features, device=device, dtype=dtype)
            cublas_hot_m, cublas_hot_s = benchmark_reps(lambda: F.linear(x_dense, weight_fp16), args.warmup, args.iters)
            cublas_cold_m, cublas_cold_s = benchmark_reps_cold(
                lambda: F.linear(x_dense, weight_fp16), flush, args.warmup_cold, args.iters_cold
            )

            iv, _output, codes, codebooks, scales, bias = make_layer(out_features, in_features, 2, device, dtype)
            x2 = iv.unsqueeze(0)

            def call_native():
                torch.ops.aqlm.code2x8_matmat(x2, codes, codebooks, scales, bias)

            native_hot_m, native_hot_s = benchmark_reps(call_native, args.warmup, args.iters)
            native_cold_m, native_cold_s = benchmark_reps_cold(call_native, flush, args.warmup_cold, args.iters_cold)

            print(
                f"{model_name:<16}{shape_name:<10}{out_features:<8}{in_features:<8}"
                f"{cublas_hot_m*1e6:<16.2f}{cublas_cold_m*1e6:<17.2f}"
                f"{native_hot_m*1e6:<18.2f}{native_cold_m*1e6:<19.2f}"
            )
            native_rows.append({
                "model": model_name, "shape": shape_name, "N": out_features, "K": in_features, "bits": 2,
                "cublas_hot_us": cublas_hot_m * 1e6, "cublas_hot_std_us": cublas_hot_s * 1e6,
                "cublas_cold_us": cublas_cold_m * 1e6, "cublas_cold_std_us": cublas_cold_s * 1e6,
                "aqlm_native_hot_us": native_hot_m * 1e6, "aqlm_native_hot_std_us": native_hot_s * 1e6,
                "aqlm_native_cold_us": native_cold_m * 1e6, "aqlm_native_cold_std_us": native_cold_s * 1e6,
            })

    with open(args.json_native, "w") as f:
        json.dump(native_rows, f, indent=2)
    print(f"\nWrote {len(native_rows)} rows to {args.json_native}")


if __name__ == "__main__":
    main()
