// CodeNx8MatVec: additive-codebook matrix-vector kernel generalized to an
// arbitrary (compile-time) number of 8-bit codebooks (codebook_size=256,
// in_group_size=8, out_group_size=1).
//
// Context: AQLM's hand-written CUDA kernels (cuda_kernel.cu in inference_lib)
// only cover num_codebooks=1 (16-bit codebook) and num_codebooks=2 (2x 8-bit
// codebooks). For num_codebooks=2, that kernel caches the codebook table in
// shared memory with an 8x duplication trick to avoid bank conflicts
// (2 * 256 entries * 8 duplicates * 16 bytes = 64KB). That trick does not
// scale to 3/4/5 codebooks: 3x would need 96KB, 4x 128KB, 5x 160KB of shared
// memory per block, which exceeds the ~99KB opt-in budget on Ada/Ampere GPUs
// (like the L40 this was benchmarked on). Because there is no fast kernel for
// num_codebooks >= 3, AQLM silently falls back to a much slower generic path
// (Triton gemv on GPU, or a full dequantize+cuBLAS gemm), which is the "AQLM
// is slow" behavior this kernel targets.
//
// Fix used here: drop the 8x duplication and cache each codebook table once
// (NUM_CODEBOOKS * 256 * 16 bytes -- e.g. 20KB for 5 codebooks), which fits
// shared memory trivially for any realistic num_codebooks. Occasional shared
// memory bank conflicts from the missing duplication are far cheaper than the
// fallback path this replaces.
//
// Update: diag_bank_conflicts.py measured this "occasional" cost directly --
// isolated CUDA kernel time (torch.profiler) for the same shape/bitwidth with
// codes forced to all-zero (every lane reads codebook row 0 -> pure
// broadcast, zero possible conflict) vs. random codes (current setup, every
// lane reads an independent row -> worst-case conflict potential). At small
// shapes the two are within noise (launch overhead dominates), but at 7B+
// shapes random-index time runs 1.4-1.7x the constant-index time, growing
// with both problem size and num_codebooks -- i.e. per-lane random shared-
// memory codebook lookups genuinely do cost more than constant-index ones.
//
// Tried and REJECTED (both made real latency worse, not better -- kept here
// so this isn't re-attempted blind): duplicating the codebook table DUP
// times in shared memory (generalizing AQLM's Code2x8MatVec 8x-duplication
// trick) so each lane reads one of DUP physical copies (dup_lane = lane %
// DUP), reducing the number of lanes that can collide on one copy from 32 to
// ~32/DUP.
//   - DUP=7/5/4 (N=3/4/5) via dynamic shared memory + cudaFuncSetAttribute
//     opt-in (82-86KB/block): Qwen2.5-14B square hot latency went from
//     ~20-28us (DUP=1) to ~36-45us -- nearly 2x WORSE.
//   - DUP=3/2/2, capped to fit the default 48KB no-opt-in budget
//     (36-41KB/block): same shape went to ~27-41us -- still worse than
//     DUP=1.
// In both cases the random/constant *ratio* did drop toward 1.0 (conflicts
// went down as intended), but absolute latency still rose, because even
// 36-41KB/block is enough to cut how many blocks fit resident per SM
// relative to DUP=1's 12-20KB/block, and this kernel's small GEMV blocks
// depend on that multi-block occupancy more than they suffer from the
// conflicts. Occupancy loss dominated the conflict-avoidance gain at every
// DUP tried. Conclusion: on this kernel, shared-memory codebook duplication
// is a dead end -- any further latency work here should look at parallelism
// structure (e.g. thread_m/occupancy tuning, restructuring what each
// warp/block owns) rather than shared-memory layout. DUP is kept at 1
// (effectively disabled) below.
//
// Layout assumptions (must match aqlm.inference.QuantizedLinear):
//   codes:     [num_out_groups, num_in_groups, num_codebooks] int8 (read as uint8)
//   codebooks: [num_codebooks, 256, 1, 8] fp16/bf16
//   input:     [in_features] fp16/bf16, in_features == num_in_groups * 8
//   output:    [num_out_groups] fp16/bf16 (before scale/bias, applied by caller)

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cstdint>

// Codebook shared-memory duplication factor -- see design-notes comment
// above. Every DUP tried (7/5/4, then 3/2/2) measurably regressed real
// latency by costing more occupancy than the bank conflicts it removed, so
// this stays at 1 (no duplication, the original single-copy layout) until a
// different approach is found. The dup_lane plumbing is left in place
// (harmless at DUP=1: dup_lane = lane % 1 = 0 for every lane, i.e. every
// lane reads the single copy, identical to the pre-duplication kernel) so
// a future attempt only needs to change this function.
inline int codeNx8_dup_for(int num_codebooks) {
  (void) num_codebooks;
  return 1;
}

template <int NUM_CODEBOOKS, bool use_bfloat16>
__global__ void CodeNx8MatVec(
  const uint8_t* __restrict__ A,      // [prob_m, num_groups, NUM_CODEBOOKS]
  const int4* __restrict__ B,         // [num_groups] (8 half/bf16 values each)
        int4* __restrict__ C,         // [prob_m]
  const int4* __restrict__ codebook,  // [NUM_CODEBOOKS * 256] (8 half/bf16 values each)
  int prob_m,
  int prob_k,
  int dup                             // codebook duplication factor, see codeNx8_dup_for
) {
  const int num_groups = prob_k / 8;
  const int lane = threadIdx.x % 32;
  const int dup_lane = lane % dup;    // which physical codebook copy this lane reads from
  const int row = (blockDim.x / 32) * blockIdx.x + threadIdx.x / 32;
  const bool pred = row < prob_m;

  extern __shared__ int4 sh_dyn[];
  int4* sh_code = sh_dyn;                              // [dup][NUM_CODEBOOKS][256]
  int4* sh_b = sh_dyn + (size_t)dup * NUM_CODEBOOKS * 256; // [32]

  for (int i = threadIdx.x; i < NUM_CODEBOOKS * 256; i += blockDim.x) {
    int4 dec = codebook[i];
    for (int r = 0; r < dup; r++)
      sh_code[(size_t)r * NUM_CODEBOOKS * 256 + i] = dec;
  }

  const uint8_t* A_row = A + (size_t)row * num_groups * NUM_CODEBOOKS;
  float res = 0.f;

  for (int base = 0; base < num_groups; base += 32) {
    __syncthreads();
    if (threadIdx.x < 32) {
      int g = base + threadIdx.x;
      if (g < num_groups)
        sh_b[threadIdx.x] = B[g];
    }
    __syncthreads();

    int g = base + lane;
    if (pred && g < num_groups) {
      int4 acc4 = make_int4(0, 0, 0, 0);

      #pragma unroll
      for (int c = 0; c < NUM_CODEBOOKS; c++) {
        uint8_t idx = __ldg(&A_row[g * NUM_CODEBOOKS + c]);
        const int4 entry = sh_code[(size_t)dup_lane * NUM_CODEBOOKS * 256 + c * 256 + idx];
        if constexpr (use_bfloat16) {
          nv_bfloat162* acc_h = reinterpret_cast<nv_bfloat162*>(&acc4);
          const nv_bfloat162* e_h = reinterpret_cast<const nv_bfloat162*>(&entry);
          #pragma unroll
          for (int j = 0; j < 4; j++) acc_h[j] = __hadd2(acc_h[j], e_h[j]);
        } else {
          half2* acc_h = reinterpret_cast<half2*>(&acc4);
          const half2* e_h = reinterpret_cast<const half2*>(&entry);
          #pragma unroll
          for (int j = 0; j < 4; j++) acc_h[j] = __hadd2(acc_h[j], e_h[j]);
        }
      }

      if constexpr (use_bfloat16) {
        nv_bfloat162* a = reinterpret_cast<nv_bfloat162*>(&acc4);
        nv_bfloat162* b = reinterpret_cast<nv_bfloat162*>(&sh_b[lane]);
        nv_bfloat162 r2 = {};
        #pragma unroll
        for (int j = 0; j < 4; j++) r2 = __hfma2(a[j], b[j], r2);
        res += __bfloat162float(r2.x) + __bfloat162float(r2.y);
      } else {
        half2* a = reinterpret_cast<half2*>(&acc4);
        half2* b = reinterpret_cast<half2*>(&sh_b[lane]);
        half2 r2 = {};
        #pragma unroll
        for (int j = 0; j < 4; j++) r2 = __hfma2(a[j], b[j], r2);
        res += __half2float(r2.x) + __half2float(r2.y);
      }
    }
  }

  if (pred) {
    #pragma unroll
    for (int off = 16; off > 0; off /= 2)
      res += __shfl_down_sync(0xffffffff, res, off);
    if (lane == 0) {
      if constexpr (use_bfloat16)
        reinterpret_cast<__nv_bfloat16*>(C)[row] = __float2bfloat16(res);
      else
        reinterpret_cast<__half*>(C)[row] = __float2half(res);
    }
  }
}

// Fused variant: folds the per-row scale multiply (and optional bias add)
// directly into the kernel's final write, instead of leaving them as
// separate ATen ops (aten::mul_ / add) issued by the caller. Each separate
// op is its own cudaLaunchKernel with ~5-7us of CPU-side dispatch overhead
// on top of whatever the op itself costs -- for a ~4-6us matvec, that
// overhead dominates. AnyBCQ's kernel does the same fusion (alpha/beta
// applied inside nqmv_bias), which is why its "hot" latency sits almost
// exactly on the cuBLAS floor while an un-fused wrapper does not. Computes
// the identical value as CodeNx8MatVec followed by `* scale [+ bias]`; only
// the number of kernel launches changes.
template <int NUM_CODEBOOKS, bool use_bfloat16>
__global__ void CodeNx8MatVecFused(
  const uint8_t* __restrict__ A,
  const int4* __restrict__ B,
        int4* __restrict__ C,
  const int4* __restrict__ codebook,
  const void* __restrict__ scale,   // [prob_m], same dtype as B/C
  const void* __restrict__ bias,    // [prob_m] or nullptr
  int prob_m,
  int prob_k,
  int dup                           // codebook duplication factor, see codeNx8_dup_for
) {
  const int num_groups = prob_k / 8;
  const int lane = threadIdx.x % 32;
  const int dup_lane = lane % dup;    // which physical codebook copy this lane reads from
  const int row = (blockDim.x / 32) * blockIdx.x + threadIdx.x / 32;
  const bool pred = row < prob_m;

  extern __shared__ int4 sh_dyn[];
  int4* sh_code = sh_dyn;                              // [dup][NUM_CODEBOOKS][256]
  int4* sh_b = sh_dyn + (size_t)dup * NUM_CODEBOOKS * 256; // [32]

  for (int i = threadIdx.x; i < NUM_CODEBOOKS * 256; i += blockDim.x) {
    int4 dec = codebook[i];
    for (int r = 0; r < dup; r++)
      sh_code[(size_t)r * NUM_CODEBOOKS * 256 + i] = dec;
  }

  const uint8_t* A_row = A + (size_t)row * num_groups * NUM_CODEBOOKS;
  float res = 0.f;

  for (int base = 0; base < num_groups; base += 32) {
    __syncthreads();
    if (threadIdx.x < 32) {
      int g = base + threadIdx.x;
      if (g < num_groups)
        sh_b[threadIdx.x] = B[g];
    }
    __syncthreads();

    int g = base + lane;
    if (pred && g < num_groups) {
      int4 acc4 = make_int4(0, 0, 0, 0);

      #pragma unroll
      for (int c = 0; c < NUM_CODEBOOKS; c++) {
        uint8_t idx = __ldg(&A_row[g * NUM_CODEBOOKS + c]);
        const int4 entry = sh_code[(size_t)dup_lane * NUM_CODEBOOKS * 256 + c * 256 + idx];
        if constexpr (use_bfloat16) {
          nv_bfloat162* acc_h = reinterpret_cast<nv_bfloat162*>(&acc4);
          const nv_bfloat162* e_h = reinterpret_cast<const nv_bfloat162*>(&entry);
          #pragma unroll
          for (int j = 0; j < 4; j++) acc_h[j] = __hadd2(acc_h[j], e_h[j]);
        } else {
          half2* acc_h = reinterpret_cast<half2*>(&acc4);
          const half2* e_h = reinterpret_cast<const half2*>(&entry);
          #pragma unroll
          for (int j = 0; j < 4; j++) acc_h[j] = __hadd2(acc_h[j], e_h[j]);
        }
      }

      if constexpr (use_bfloat16) {
        nv_bfloat162* a = reinterpret_cast<nv_bfloat162*>(&acc4);
        nv_bfloat162* b = reinterpret_cast<nv_bfloat162*>(&sh_b[lane]);
        nv_bfloat162 r2 = {};
        #pragma unroll
        for (int j = 0; j < 4; j++) r2 = __hfma2(a[j], b[j], r2);
        res += __bfloat162float(r2.x) + __bfloat162float(r2.y);
      } else {
        half2* a = reinterpret_cast<half2*>(&acc4);
        half2* b = reinterpret_cast<half2*>(&sh_b[lane]);
        half2 r2 = {};
        #pragma unroll
        for (int j = 0; j < 4; j++) r2 = __hfma2(a[j], b[j], r2);
        res += __half2float(r2.x) + __half2float(r2.y);
      }
    }
  }

  if (pred) {
    #pragma unroll
    for (int off = 16; off > 0; off /= 2)
      res += __shfl_down_sync(0xffffffff, res, off);
    if (lane == 0) {
      if constexpr (use_bfloat16) {
        float s = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scale)[row]);
        res *= s;
        if (bias != nullptr)
          res += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(bias)[row]);
        reinterpret_cast<__nv_bfloat16*>(C)[row] = __float2bfloat16(res);
      } else {
        float s = __half2float(reinterpret_cast<const __half*>(scale)[row]);
        res *= s;
        if (bias != nullptr)
          res += __half2float(reinterpret_cast<const __half*>(bias)[row]);
        reinterpret_cast<__half*>(C)[row] = __float2half(res);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// CodeNx8LutGemv: the batch=1 fast path (what codeNx8_gemv_fused dispatches to).
//
// Why the kernels above are slow at large shapes: for every code byte they do
// one random 16-byte shared-memory read (a codebook row) plus 4 HADD2s. A
// 128-bit load from 32 random rows costs ~10-12 shared-memory wavefronts
// instead of 4 (bank conflicts that duplication couldn't fix, see above), so
// the kernel is capped at ~1 code-byte/clk/SM-lane-group -- measured ~0.6 TB/s
// of codes even when they are L2-resident, vs AnyBCQ/AnyPrec at >2 TB/s.
//
// Batch=1 lets us move the dot product *before* the lookup. For a chunk of
// G=16 input groups, precompute
//     LUT[g][c][i] = <codebook[c][i], x[g*8 : g*8+8]>        (one scalar each)
// so that   out[row] = scale[row] * sum_{g,c} LUT[g][c][codes[row,g,c]].
// Each code byte then costs ONE 2-byte shared-memory lookup (~3.5 wavefronts
// per 32 lanes, no vector math) instead of a 16-byte lookup + 8 fp16 ops.
//
// Building the LUT is a tiny GEMM, [16 groups x 8] x [8 x NC*256 entries], done
// on tensor cores (mma.m16n8k8, fp32 accumulate): 4*NC mma per warp per chunk.
// The codebook B-fragments are loaded into registers once per block and
// reused for every chunk, so the build costs ~1/(7*RPT) of the lookup phase's
// shared-memory traffic -- the LUT only has to be amortized over 256*RPT rows.
//
// Work split: lane = one output row (16*NC contiguous code bytes per chunk,
// read as NC 16-byte loads), block = 256*RPT rows x a contiguous range of
// chunks. K is split across blocks (split-K) so that even M=896 fills the GPU.
// Split-K partials go to an fp32 workspace; the last block to finish a row
// tile (atomic ticket) sums them in a fixed order -> deterministic results,
// one kernel launch, no memset (the last block resets its ticket to 0).
//
// Requires num_groups % 16 == 0 (in_features % 128 == 0, true for every model
// shape benchmarked) and 16B-aligned codes; otherwise the host falls back to
// CodeNx8MatVecFused above.
//
// Code layout (measured with bench_lut_layout.py, L40S): with AQLM's layout
// each warp's code load touches 32 rows' worth of cache lines, which costs L1
// wavefronts on the same datapath the LUT lookups use. The packed layout
// (codeNx8_repack, one-time at load) makes every warp load one contiguous 512B
// segment: 1.3-1.5x faster L2-hot and ~2x faster cold on 7B+ shapes. After
// packing, (a) all-zero codes (every lookup a broadcast, no bank conflicts)
// are only ~10-15% faster than random codes, so a bank-conflict-free LUT
// layout is not worth its complexity; (b) cold time with a read-only L2 flush
// streams codes at 600-710 GB/s on 7B+ shapes, ~80% of DRAM peak.
// ---------------------------------------------------------------------------

constexpr int LUT_G = 16;          // input groups per chunk (16 * 8 = 128 inputs)
constexpr int LUT_THREADS = 256;   // 8 warps; one output row per thread per sub-tile

// Per-group LUT stride in halfs: NC*256 entries + 8 halfs (16B) padding so the
// mma-fragment stores (8 groups x 4 column pairs per warp) hit 32 distinct
// banks. Padding doesn't affect the random-index lookups.
template <int NC> struct LutLayout {
  static constexpr int GS = NC * 256 + 8;
  static constexpr int HALFS = LUT_G * GS;   // NC=5: 41,216 B -- under the 48KB static limit
};

template <bool use_bfloat16>
__device__ __forceinline__ void mma_m16n8k8(
  float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t b0
) {
  if constexpr (use_bfloat16) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(a0), "r"(a1), "r"(b0), "f"(0.f));
  } else {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(a0), "r"(a1), "r"(b0), "f"(0.f));
  }
}

template <bool use_bfloat16>
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  if constexpr (use_bfloat16) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
  } else {
    __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
  }
}

template <bool use_bfloat16>
__device__ __forceinline__ float lut_to_float(uint16_t v) {
  if constexpr (use_bfloat16) return __uint_as_float(((uint32_t) v) << 16);
  else return __half2float(__ushort_as_half(v));
}

template <bool use_bfloat16>
__device__ __forceinline__ float elem_to_float(const void* p, int i) {
  if constexpr (use_bfloat16) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]);
  else return __half2float(reinterpret_cast<const __half*>(p)[i]);
}

template <int NC, bool use_bfloat16, int RPT>
__global__ void __launch_bounds__(LUT_THREADS, 2) CodeNx8LutGemv(
  const uint8_t* __restrict__ A,         // codes: AQLM [prob_m, num_groups, NC], or packed (see codeNx8_repack)
  const uint32_t* __restrict__ X,        // input [prob_k] as half2/bf162 pairs
        void* __restrict__ C,            // output [prob_m]
  const uint32_t* __restrict__ codebook, // [NC, 256, 8] as pairs
  const void* __restrict__ scale,        // [prob_m]
  const void* __restrict__ bias,         // [prob_m] or nullptr
  float* __restrict__ workspace,         // [ksplit, prob_m], only used if ksplit > 1
  int* __restrict__ tickets,             // [gridDim.x], all zero on entry and on exit
  int prob_m,
  int num_groups,
  int chunks_per_split,
  int packed                             // 1: A is [num_chunks, NC, prob_m, 16 bytes]
) {
  using L = LutLayout<NC>;
  __shared__ __align__(16) uint16_t lut[L::HALFS];
  __shared__ bool is_last;

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int gid = (tid % 32) / 4;   // mma groupID
  const int tig = tid % 4;          // mma threadID_in_group
  const int ksplit = gridDim.y;
  const int split = blockIdx.y;
  const int num_chunks = num_groups / LUT_G;
  const int chunk_begin = split * chunks_per_split;
  const int chunk_end = min(num_chunks, chunk_begin + chunks_per_split);
  const int tile_base = blockIdx.x * (LUT_THREADS * RPT);

  // Codebook B-fragments, fixed for the whole block. Warp w owns n-tiles
  // j = w + 8k (k < 4*NC); tile j covers codebook c = j/32, entries (j%32)*8..+8.
  constexpr int TILES_PER_WARP = NC * 256 / 8 / (LUT_THREADS / 32);
  uint32_t bfrag[TILES_PER_WARP];
  #pragma unroll
  for (int k = 0; k < TILES_PER_WARP; k++) {
    const int j = warp + 8 * k;
    const int entry = (j / 32) * 256 + (j % 32) * 8 + gid;
    bfrag[k] = __ldg(&codebook[entry * 4 + tig]);
  }

  const int row_bytes = num_groups * NC;
  float acc[RPT];
  #pragma unroll
  for (int r = 0; r < RPT; r++) acc[r] = 0.f;

  // Software pipeline: the block walks (chunk, sub-tile) steps; the code bytes
  // for step t+1 (and the x fragment for chunk+1) are loaded into registers
  // while step t's lookups run, so global/L2 latency is hidden behind shared-
  // memory work instead of stalling after every barrier. The RPT sub-tiles of
  // a chunk are processed one after another against the same LUT, so each
  // (cheap) LUT build + 2 barriers is amortized over 256*RPT rows while only
  // two sub-tiles' worth of code registers are ever live.
  auto load_codes = [&](uint32_t (&dst)[4 * NC], int chunk, int r) {
    const int row = tile_base + r * LUT_THREADS + tid;
    // AQLM layout: one row's 16*NC chunk bytes are contiguous, so a warp's
    // load hits 32 different cache lines. Packed layout: the q-th 16 bytes of
    // consecutive rows are adjacent, so each warp load is one 512B segment.
    const int4* src = packed
      ? reinterpret_cast<const int4*>(A) + (size_t) chunk * NC * prob_m + row
      : reinterpret_cast<const int4*>(A + (size_t) row * row_bytes + chunk * (LUT_G * NC));
    const size_t q_stride = packed ? (size_t) prob_m : 1;
    #pragma unroll
    for (int q = 0; q < NC; q++) {
      int4 v = make_int4(0, 0, 0, 0);
      if (row < prob_m) v = __ldg(src + q * q_stride);
      dst[4 * q + 0] = v.x; dst[4 * q + 1] = v.y;
      dst[4 * q + 2] = v.z; dst[4 * q + 3] = v.w;
    }
  };
  auto load_x = [&](uint32_t& a0, uint32_t& a1, int chunk) {
    // A-fragment: x for this chunk's 16 groups (16 x 8 row-major).
    const int g0 = chunk * LUT_G;
    a0 = __ldg(&X[(g0 + gid) * 4 + tig]);
    a1 = __ldg(&X[(g0 + gid + 8) * 4 + tig]);
  };

  uint32_t cur[4 * NC];
  uint32_t xa0 = 0, xa1 = 0;
  if (chunk_begin < chunk_end) {
    load_codes(cur, chunk_begin, 0);
    load_x(xa0, xa1, chunk_begin);
  }

  for (int chunk = chunk_begin; chunk < chunk_end; chunk++) {
    const bool has_next_chunk = chunk + 1 < chunk_end;

    __syncthreads();  // previous chunk's lookups are done with lut[]
    #pragma unroll
    for (int k = 0; k < TILES_PER_WARP; k++) {
      const int j = warp + 8 * k;
      const int col = (j / 32) * 256 + (j % 32) * 8 + 2 * tig;   // c*256 + i
      float d0, d1, d2, d3;
      mma_m16n8k8<use_bfloat16>(d0, d1, d2, d3, xa0, xa1, bfrag[k]);
      *reinterpret_cast<uint32_t*>(&lut[gid * L::GS + col]) = pack2<use_bfloat16>(d0, d1);
      *reinterpret_cast<uint32_t*>(&lut[(gid + 8) * L::GS + col]) = pack2<use_bfloat16>(d2, d3);
    }
    if (has_next_chunk) load_x(xa0, xa1, chunk + 1);
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < RPT; r++) {
      uint32_t nxt[4 * NC];
      if (r + 1 < RPT) load_codes(nxt, chunk, r + 1);
      else if (has_next_chunk) load_codes(nxt, chunk + 1, 0);

      float s0 = 0.f, s1 = 0.f;   // two chains for ILP
      #pragma unroll
      for (int g = 0; g < LUT_G; g++) {
        #pragma unroll
        for (int c = 0; c < NC; c++) {
          const int b = g * NC + c;
          const uint32_t idx = (cur[b / 4] >> (8 * (b % 4))) & 0xFF;
          const float v = lut_to_float<use_bfloat16>(lut[g * L::GS + c * 256 + idx]);
          if (b % 2) s1 += v; else s0 += v;
        }
      }
      acc[r] += s0 + s1;

      if (r + 1 < RPT || has_next_chunk) {
        #pragma unroll
        for (int w = 0; w < 4 * NC; w++) cur[w] = nxt[w];
      }
    }
  }

  auto write_out = [&](int row, float v) {
    v *= elem_to_float<use_bfloat16>(scale, row);
    if (bias != nullptr) v += elem_to_float<use_bfloat16>(bias, row);
    if constexpr (use_bfloat16) reinterpret_cast<__nv_bfloat16*>(C)[row] = __float2bfloat16(v);
    else reinterpret_cast<__half*>(C)[row] = __float2half(v);
  };

  if (ksplit == 1) {
    #pragma unroll
    for (int r = 0; r < RPT; r++) {
      const int row = tile_base + r * LUT_THREADS + tid;
      if (row < prob_m) write_out(row, acc[r]);
    }
    return;
  }

  #pragma unroll
  for (int r = 0; r < RPT; r++) {
    const int row = tile_base + r * LUT_THREADS + tid;
    if (row < prob_m) workspace[(size_t) split * prob_m + row] = acc[r];
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) is_last = (atomicAdd(&tickets[blockIdx.x], 1) == ksplit - 1);
  __syncthreads();
  if (!is_last) return;

  __threadfence();
  #pragma unroll
  for (int r = 0; r < RPT; r++) {
    const int row = tile_base + r * LUT_THREADS + tid;
    if (row < prob_m) {
      float v = 0.f;
      for (int s = 0; s < ksplit; s++) v += __ldcg(&workspace[(size_t) s * prob_m + row]);  // fixed order
      write_out(row, v);
    }
  }
  if (tid == 0) tickets[blockIdx.x] = 0;   // ready for the next launch on this stream
}

// Launch configuration: pick RPT (rows/thread) and ksplit.
// Fitted to the full rpt x ksplit sweep in bench_lut_layout.py (L40S, packed
// codes, all 8 models x N in {3,4,5}): the best plans use the largest RPT that
// still leaves >= 8 row tiles (bigger RPT amortizes the per-chunk LUT build
// over more rows) and a grid of ~one block per SM, not one per resident slot
// -- within 1% (geomean) / 11% (worst) of the per-shape best on shapes large
// enough not to be launch-bound, vs 5% / 49% for the old rpt=1, 2-blocks/SM plan.
struct LutPlan { int rpt, tiles, ksplit, chunks_per_split; };

inline LutPlan lut_plan(int prob_m, int num_groups, int sms, int rpt_override, int ksplit_override) {
  const int num_chunks = num_groups / LUT_G;
  auto tiles_for = [&](int rpt) { return (prob_m + LUT_THREADS * rpt - 1) / (LUT_THREADS * rpt); };
  LutPlan p;
  if (rpt_override == 8 || rpt_override == 4 || rpt_override == 2 || rpt_override == 1) p.rpt = rpt_override;
  else p.rpt = tiles_for(4) >= 8 ? 4 : tiles_for(2) >= 8 ? 2 : 1;
  p.tiles = tiles_for(p.rpt);
  int ks = ksplit_override > 0 ? ksplit_override : (sms + p.tiles / 2) / p.tiles;
  ks = std::max(1, std::min(ks, num_chunks));
  p.chunks_per_split = (num_chunks + ks - 1) / ks;
  p.ksplit = (num_chunks + p.chunks_per_split - 1) / p.chunks_per_split;   // no empty splits
  return p;
}

template <int NC, bool use_bfloat16, int RPT>
void codeNx8_lut_launch(
  const void* A, const void* B, void* C, const void* codebook, const void* scale, const void* bias,
  float* workspace, int* tickets, int prob_m, int num_groups, int packed, const LutPlan& p, cudaStream_t stream
) {
  dim3 grid(p.tiles, p.ksplit);
  CodeNx8LutGemv<NC, use_bfloat16, RPT><<<grid, LUT_THREADS, 0, stream>>>(
    (const uint8_t*) A, (const uint32_t*) B, C, (const uint32_t*) codebook, scale, bias,
    workspace, tickets, prob_m, num_groups, p.chunks_per_split, packed
  );
}

inline int cnx8_sm_count() {
  static int sms = [] { int d, s; cudaGetDevice(&d); cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, d); return s; }();
  return sms;
}

template <int NC, bool use_bfloat16>
void codeNx8_lut_run_t(
  const void* A, const void* B, void* C, const void* codebook, const void* scale, const void* bias,
  float* workspace, int* tickets, int prob_m, int num_groups, int packed, const LutPlan& p
) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  if (p.rpt == 8)
    codeNx8_lut_launch<NC, use_bfloat16, 8>(A, B, C, codebook, scale, bias, workspace, tickets, prob_m, num_groups, packed, p, stream);
  else if (p.rpt == 4)
    codeNx8_lut_launch<NC, use_bfloat16, 4>(A, B, C, codebook, scale, bias, workspace, tickets, prob_m, num_groups, packed, p, stream);
  else if (p.rpt == 2)
    codeNx8_lut_launch<NC, use_bfloat16, 2>(A, B, C, codebook, scale, bias, workspace, tickets, prob_m, num_groups, packed, p, stream);
  else
    codeNx8_lut_launch<NC, use_bfloat16, 1>(A, B, C, codebook, scale, bias, workspace, tickets, prob_m, num_groups, packed, p, stream);
}

// Host entry points with plain-int interfaces (called from codeNx8_kernel.cpp).
// Step 1: plan -> caller sizes workspace (ksplit * prob_m floats) and tickets
// (tiles zeroed ints). Step 2: run with that plan.
void codeNx8_lut_plan(
  int nc, bool use_bfloat16, int prob_m, int num_groups, int rpt_override, int ksplit_override,
  int* rpt, int* tiles, int* ksplit, int* chunks_per_split
) {
  (void) nc; (void) use_bfloat16;   // plan is the same for every NC/dtype (see lut_plan)
  LutPlan p = lut_plan(prob_m, num_groups, cnx8_sm_count(), rpt_override, ksplit_override);
  *rpt = p.rpt; *tiles = p.tiles; *ksplit = p.ksplit; *chunks_per_split = p.chunks_per_split;
}

void codeNx8_lut_run(
  int nc, bool use_bfloat16,
  const void* A, const void* B, void* C, const void* codebook, const void* scale, const void* bias,
  float* workspace, int* tickets, int prob_m, int num_groups, int packed,
  int rpt, int tiles, int ksplit, int chunks_per_split
) {
  LutPlan p{rpt, tiles, ksplit, chunks_per_split};
  #define CNX8_RUN(N) if (nc == N) { \
    if (use_bfloat16) codeNx8_lut_run_t<N, true>(A, B, C, codebook, scale, bias, workspace, tickets, prob_m, num_groups, packed, p); \
    else codeNx8_lut_run_t<N, false>(A, B, C, codebook, scale, bias, workspace, tickets, prob_m, num_groups, packed, p); \
    return; }
  CNX8_RUN(3) CNX8_RUN(4) CNX8_RUN(5)
  #undef CNX8_RUN
}

inline int ceildiv_cnx8(int a, int b) { return (a + b - 1) / b; }

const int CNX8_THREAD_M = 16;

template <int NUM_CODEBOOKS, bool use_bfloat16>
void codeNx8_matvec_cuda(
  const void* A,
  const void* B,
        void* C,
  const void* codebook,
  int prob_m,
  int prob_k
) {
  int sms;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  int waves = 0;
  int thread_m;
  do {
    waves++;
    thread_m = ceildiv_cnx8(prob_m, waves * sms);
  } while (thread_m > CNX8_THREAD_M);

  int blocks = ceildiv_cnx8(prob_m, thread_m);
  int threads = 32 * thread_m;
  int dup = codeNx8_dup_for(NUM_CODEBOOKS);
  size_t shared_bytes = (size_t)dup * NUM_CODEBOOKS * 256 * 16 + 32 * 16;
  cudaFuncSetAttribute(
    CodeNx8MatVec<NUM_CODEBOOKS, use_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shared_bytes
  );
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  CodeNx8MatVec<NUM_CODEBOOKS, use_bfloat16><<<blocks, threads, shared_bytes, stream>>>(
    (const uint8_t*) A,
    (const int4*) B,
    (int4*) C,
    (const int4*) codebook,
    prob_m,
    prob_k,
    dup
  );
}

template <int NUM_CODEBOOKS, bool use_bfloat16>
void codeNx8_matvec_fused_cuda(
  const void* A,
  const void* B,
        void* C,
  const void* codebook,
  const void* scale,
  const void* bias,
  int prob_m,
  int prob_k
) {
  int sms;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  int waves = 0;
  int thread_m;
  do {
    waves++;
    thread_m = ceildiv_cnx8(prob_m, waves * sms);
  } while (thread_m > CNX8_THREAD_M);

  int blocks = ceildiv_cnx8(prob_m, thread_m);
  int threads = 32 * thread_m;
  int dup = codeNx8_dup_for(NUM_CODEBOOKS);
  size_t shared_bytes = (size_t)dup * NUM_CODEBOOKS * 256 * 16 + 32 * 16;
  cudaFuncSetAttribute(
    CodeNx8MatVecFused<NUM_CODEBOOKS, use_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shared_bytes
  );
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  CodeNx8MatVecFused<NUM_CODEBOOKS, use_bfloat16><<<blocks, threads, shared_bytes, stream>>>(
    (const uint8_t*) A,
    (const int4*) B,
    (int4*) C,
    (const int4*) codebook,
    scale,
    bias,
    prob_m,
    prob_k,
    dup
  );
}

#define CNX8_INSTANTIATE(N) \
  template void codeNx8_matvec_cuda<N, false>(const void*, const void*, void*, const void*, int, int); \
  template void codeNx8_matvec_cuda<N, true>(const void*, const void*, void*, const void*, int, int); \
  template void codeNx8_matvec_fused_cuda<N, false>(const void*, const void*, void*, const void*, const void*, const void*, int, int); \
  template void codeNx8_matvec_fused_cuda<N, true>(const void*, const void*, void*, const void*, const void*, const void*, int, int);

CNX8_INSTANTIATE(3)
CNX8_INSTANTIATE(4)
CNX8_INSTANTIATE(5)
