// CodeNx8HadLutGemv: batch=1 GEMV for DbyD (Drop-by-Drop) checkpoints quantized with the
// block-Hadamard rotation (aq_engine.py / src/aq.py). Separate from
// codeNx8_kernel.cu so both inference paths stay available.
//
// What a DbyD-Hadamard layer computes (QuantizedLinear._forward in src/aq.py):
//     x' = blockFWHT_B(signs * x) / sqrt(B)       B = 256 (or 128 when d_in % 256 != 0)
//     y  = scale * (W_q x') + bias                W_q = AQLM Nx8 dequantized weight
// Every linear layer has its own random signs (q/k/v included), so the rotation cannot be
// shared between layers that read the same input; it is per-GEMV work. Doing it as a separate
// kernel costs a second launch per layer, which at batch=1 is as expensive as the rotation
// itself. Here it is fused into the LUT build of CodeNx8LutGemv (see codeNx8_kernel.cu for the
// LUT design), so the rotated layer is still one launch.
//
// Rotation on tensor cores. A LUT chunk is 128 inputs = 16 groups x 8, i.e. a 16x8 matrix U
// (row g = group). Sylvester Hadamard factors over the index bits j = 8g + i:
//     H128 = H16 (x) H8   =>   X' = H16 . U . H8
// For B = 256 the chunk is one half h of a 256-block, H256 = H2 (x) H128, so
//     X'_h = H128 (a + (-1)^h b) / 16,   a, b = the block's two signed halves.
// Per chunk each warp does:  U = s_p*x_p + s_q*x_q  (partner half q only for B = 256; the
// (-1)^h is folded into the packed signs), Y = H16 . U with one mma.m16n8k16 (two for B = 256:
// U is split into fp16 hi + lo so the sum a +- b is not rounded before the transform), then
// X' = Y . H8 with one in-register butterfly and two shfl_xor stages. The m16n8 accumulator
// layout of Y is exactly the A-fragment layout the LUT's mma.m16n8k8 wants, so X' never
// leaves registers. Result is rounded to fp16/bf16 once, like the reference's
// x_rotated.to(input.dtype).
//
// The rotation for chunk t+1 is computed in the middle of chunk t's lookup phase, so its mma
// and shuffle latency overlaps other warps' shared-memory lookups instead of sitting between
// the two barriers.
//
// Code layout (had_pack_codes in codeNx8_had_kernel.py): codebook-major planes
//     packed[chunk][c][row][16 bytes]   byte g = code of group chunk*16+g in codebook c.
// Same 512B-per-warp coalescing as codeNx8_repack, but codebook c's bytes are a contiguous
// plane, so running with only the first k <= NC_stored codebooks (DbyD's "drop" at inference)
// reads only k planes: one stored 5-codebook tensor serves k = 2..5 at native-k cost.

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cstdint>

namespace cnx8_had {

constexpr int LUT_G = 16;          // input groups per chunk (16 * 8 = 128 inputs)
constexpr int LUT_THREADS = 256;   // 8 warps; one output row per thread per sub-tile

template <int NC> struct LutLayout {
  static constexpr int GS = NC * 256 + 8;    // +16B pad: conflict-free mma-fragment stores
  static constexpr int HALFS = LUT_G * GS;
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

// D += A(16x16) . B(16x8)
template <bool use_bfloat16>
__device__ __forceinline__ void mma_m16n8k16_acc(
  float& d0, float& d1, float& d2, float& d3, const uint32_t (&a)[4], uint32_t b0, uint32_t b1
) {
  if constexpr (use_bfloat16) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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
__device__ __forceinline__ float u16_to_float(uint16_t v) {
  if constexpr (use_bfloat16) return __uint_as_float(((uint32_t) v) << 16);
  else return __half2float(__ushort_as_half(v));
}

// Round to the storage dtype and back: hi part of the hi/lo split.
template <bool use_bfloat16>
__device__ __forceinline__ float round_dtype(float v) {
  if constexpr (use_bfloat16) return __bfloat162float(__float2bfloat16(v));
  else return __half2float(__float2half(v));
}

template <bool use_bfloat16>
__device__ __forceinline__ float elem_to_float(const void* p, int i) {
  if constexpr (use_bfloat16) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]);
  else return __half2float(reinterpret_cast<const __half*>(p)[i]);
}

// A-fragment of the (unnormalized) Sylvester H16 for mma.m16n8k16: a[0] = (gid, 2tig..+1),
// a[1] = (gid+8, 2tig..+1), a[2] = (gid, 2tig+8..+9), a[3] = (gid+8, 2tig+8..+9).
template <bool use_bfloat16>
__device__ __forceinline__ void h16_fragment(uint32_t (&a)[4], int gid, int tig) {
  const uint16_t one = use_bfloat16 ? 0x3F80 : 0x3C00;
  auto e = [&](int r, int c) -> uint32_t {
    return (uint32_t) one | ((uint32_t) (__popc(r & c) & 1) << 15);
  };
  auto pr = [&](int r, int c) -> uint32_t { return e(r, c) | (e(r, c + 1) << 16); };
  a[0] = pr(gid, 2 * tig);
  a[1] = pr(gid + 8, 2 * tig);
  a[2] = pr(gid, 2 * tig + 8);
  a[3] = pr(gid + 8, 2 * tig + 8);
}

// Raw (unrotated) inputs one thread needs for one chunk: the 4 elements of U's B-fragment
// (local indices 16tig+gid, +8, +64, +72), the same 4 of the partner half (BLOCK = 256), and
// the packed sign word (bits 0-3 primary, 4-7 partner; see had_pack_signs). Elements are kept
// as 16-bit pairs: this is live across the LUT build, and NC=5/RPT=4 spilled with 9 registers.
template <int BLOCK>
struct RawX {
  uint32_t p[2];
  uint32_t q[BLOCK == 256 ? 2 : 1];
  uint32_t s;
};

template <int BLOCK>
__device__ __forceinline__ void load_raw(RawX<BLOCK>& r, const uint16_t* __restrict__ X,
                                         const uint32_t* __restrict__ signs, int chunk, int lane, int gid, int tig) {
  const int base = chunk * 128 + 16 * tig + gid;
  #pragma unroll
  for (int k = 0; k < 2; k++)
    r.p[k] = (uint32_t) __ldg(&X[base + k * 64]) | ((uint32_t) __ldg(&X[base + k * 64 + 8]) << 16);
  if constexpr (BLOCK == 256) {
    const int pbase = (chunk ^ 1) * 128 + 16 * tig + gid;   // other half of the same 256-block
    #pragma unroll
    for (int k = 0; k < 2; k++)
      r.q[k] = (uint32_t) __ldg(&X[pbase + k * 64]) | ((uint32_t) __ldg(&X[pbase + k * 64 + 8]) << 16);
  }
  r.s = __ldg(&signs[chunk * 32 + lane]);
}

// Rotated A-fragment (xa0 = X'[gid][2tig..+1], xa1 = X'[gid+8][2tig..+1]) of one chunk.
template <int BLOCK, bool use_bfloat16>
__device__ __forceinline__ void rotate_chunk(uint32_t& xa0, uint32_t& xa1, const RawX<BLOCK>& r, int gid, int tig) {
  uint32_t h16[4];   // recomputed (a few ALU ops) rather than held: registers are the limit
  h16_fragment<use_bfloat16>(h16, gid, tig);
  float u[4];
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    float v = u16_to_float<use_bfloat16>((uint16_t) (r.p[k / 2] >> (16 * (k % 2))));
    if ((r.s >> k) & 1) v = -v;
    if constexpr (BLOCK == 256) {
      float w = u16_to_float<use_bfloat16>((uint16_t) (r.q[k / 2] >> (16 * (k % 2))));
      if ((r.s >> (4 + k)) & 1) w = -w;
      v += w;
    }
    u[k] = v;
  }
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  if constexpr (BLOCK == 256) {
    float hi[4], lo[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) { hi[k] = round_dtype<use_bfloat16>(u[k]); lo[k] = u[k] - hi[k]; }
    mma_m16n8k16_acc<use_bfloat16>(d0, d1, d2, d3, h16, pack2<use_bfloat16>(hi[0], hi[1]), pack2<use_bfloat16>(hi[2], hi[3]));
    mma_m16n8k16_acc<use_bfloat16>(d0, d1, d2, d3, h16, pack2<use_bfloat16>(lo[0], lo[1]), pack2<use_bfloat16>(lo[2], lo[3]));
  } else {
    // B = 128: u = +-x is exact in the input dtype, no lo part.
    mma_m16n8k16_acc<use_bfloat16>(d0, d1, d2, d3, h16, pack2<use_bfloat16>(u[0], u[1]), pack2<use_bfloat16>(u[2], u[3]));
  }
  // Y . H8 over the row's 8 columns (col = 2tig + p): H2 in-thread, then H4 across tig.
  float y[4] = {d0 + d1, d0 - d1, d2 + d3, d2 - d3};
  #pragma unroll
  for (int m = 1; m <= 2; m <<= 1) {
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const float o = __shfl_xor_sync(0xffffffff, y[k], m);
      y[k] = (tig & m) ? (o - y[k]) : (y[k] + o);
    }
  }
  constexpr float norm = BLOCK == 256 ? 0.0625f : 0.08838834764831845f;   // 1/sqrt(BLOCK)
  xa0 = pack2<use_bfloat16>(y[0] * norm, y[1] * norm);
  xa1 = pack2<use_bfloat16>(y[2] * norm, y[3] * norm);
}

template <int NC, int BLOCK, bool use_bfloat16, int RPT>
__global__ void __launch_bounds__(LUT_THREADS, 2) CodeNx8HadLutGemv(
  const uint8_t* __restrict__ A,         // packed planes [num_chunks, nc_stored, prob_m, 16]
  const uint16_t* __restrict__ X,        // raw (unrotated) input [prob_k]
        void* __restrict__ C,            // output [prob_m]
  const uint32_t* __restrict__ codebook, // [nc_stored, 256, 8] as pairs (first NC used)
  const uint32_t* __restrict__ signs,    // packed sign words [num_chunks, 32]
  const void* __restrict__ scale,        // [prob_m]
  const void* __restrict__ bias,         // [prob_m] or nullptr
  float* __restrict__ workspace,         // [ksplit, prob_m], only used if ksplit > 1
  int* __restrict__ tickets,             // [gridDim.x], all zero on entry and on exit
  int prob_m,
  int num_groups,
  int chunks_per_split,
  int nc_stored
) {
  using L = LutLayout<NC>;
  __shared__ __align__(16) uint16_t lut[L::HALFS];
  __shared__ bool is_last;

  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int gid = lane / 4;
  const int tig = lane % 4;
  const int ksplit = gridDim.y;
  const int split = blockIdx.y;
  const int num_chunks = num_groups / LUT_G;
  const int chunk_begin = split * chunks_per_split;
  const int chunk_end = min(num_chunks, chunk_begin + chunks_per_split);
  const int tile_base = blockIdx.x * (LUT_THREADS * RPT);

  // Codebook B-fragments, fixed for the whole block. Warp w owns n-tiles j = w + 8k; tile j
  // covers codebook c = j/32, entries (j%32)*8..+8.
  constexpr int TILES_PER_WARP = NC * 256 / 8 / (LUT_THREADS / 32);
  uint32_t bfrag[TILES_PER_WARP];
  #pragma unroll
  for (int k = 0; k < TILES_PER_WARP; k++) {
    const int j = warp + 8 * k;
    const int entry = (j / 32) * 256 + (j % 32) * 8 + gid;
    bfrag[k] = __ldg(&codebook[entry * 4 + tig]);
  }
  float acc[RPT];
  #pragma unroll
  for (int r = 0; r < RPT; r++) acc[r] = 0.f;

  const size_t plane = (size_t) prob_m;   // int4s per (chunk, codebook) plane
  auto load_codes = [&](uint32_t (&dst)[4 * NC], int chunk, int r) {
    const int row = tile_base + r * LUT_THREADS + tid;
    const int4* src = reinterpret_cast<const int4*>(A) + (size_t) chunk * nc_stored * plane + row;
    #pragma unroll
    for (int c = 0; c < NC; c++) {
      int4 v = make_int4(0, 0, 0, 0);
      if (row < prob_m) v = __ldg(src + c * plane);
      dst[4 * c + 0] = v.x; dst[4 * c + 1] = v.y;
      dst[4 * c + 2] = v.z; dst[4 * c + 3] = v.w;
    }
  };

  uint32_t cur[4 * NC];
  uint32_t xa0 = 0, xa1 = 0;
  RawX<BLOCK> raw;
  if (chunk_begin < chunk_end) {
    load_codes(cur, chunk_begin, 0);
    load_raw<BLOCK>(raw, X, signs, chunk_begin, lane, gid, tig);
    rotate_chunk<BLOCK, use_bfloat16>(xa0, xa1, raw, gid, tig);
  }

  // Lookup step (r, g) at which chunk t+1's rotation is computed: 4 groups before the end of
  // the phase, so the raw loads issued after the build have the whole phase to land and the
  // rotation's mma/shuffle latency still overlaps lookups. Earlier points (1/2, 3/4 of the
  // phase) keep more code registers live across it and spill at NC=5/RPT=4 (ptxas: 24-40B);
  // this one is spill-free for every instance.
  constexpr int ROT_STEP = RPT * LUT_G - 4;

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
    if (has_next_chunk) load_raw<BLOCK>(raw, X, signs, chunk + 1, lane, gid, tig);
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < RPT; r++) {
      uint32_t nxt[4 * NC];
      if (r + 1 < RPT) load_codes(nxt, chunk, r + 1);
      else if (has_next_chunk) load_codes(nxt, chunk + 1, 0);

      float s0 = 0.f, s1 = 0.f;   // two chains for ILP
      #pragma unroll
      for (int g = 0; g < LUT_G; g++) {
        if (r * LUT_G + g == ROT_STEP && has_next_chunk)
          rotate_chunk<BLOCK, use_bfloat16>(xa0, xa1, raw, gid, tig);
        #pragma unroll
        for (int c = 0; c < NC; c++) {
          const uint32_t idx = (cur[4 * c + g / 4] >> (8 * (g % 4))) & 0xFF;
          const float v = u16_to_float<use_bfloat16>(lut[g * L::GS + c * 256 + idx]);
          if (c % 2) s1 += v; else s0 += v;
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
  if (tid == 0) tickets[blockIdx.x] = 0;
}

// Standalone rotation (the "unfused" comparison point and a building block for callers that
// want x' itself): one warp per BLOCK-sized Hadamard block, BLOCK/32 contiguous elements per
// lane, in-lane butterflies then 5 shfl_xor stages. sign_bits: 1 bit per element, LSB-first.
template <int BLOCK, bool use_bfloat16>
__global__ void HadRotate(const uint16_t* __restrict__ X, uint16_t* __restrict__ Y,
                          const uint8_t* __restrict__ sign_bits, int num_blocks) {
  constexpr int E = BLOCK / 32;   // 8 or 4
  const int lane = threadIdx.x % 32;
  const int blk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (blk >= num_blocks) return;
  const int base = blk * BLOCK + lane * E;
  float v[E];
  uint16_t raw[E];
  if constexpr (E == 8) *reinterpret_cast<int4*>(raw) = __ldg(reinterpret_cast<const int4*>(X + base));
  else *reinterpret_cast<uint2*>(raw) = __ldg(reinterpret_cast<const uint2*>(X + base));
  const uint32_t sb = __ldg(&sign_bits[base / 8]) >> (base % 8);
  #pragma unroll
  for (int k = 0; k < E; k++) {
    v[k] = u16_to_float<use_bfloat16>(raw[k]);
    if ((sb >> k) & 1) v[k] = -v[k];
  }
  #pragma unroll
  for (int h = 1; h < E; h <<= 1) {
    #pragma unroll
    for (int k = 0; k < E; k++) {
      if ((k & h) == 0) {
        const float a = v[k], b = v[k + h];
        v[k] = a + b; v[k + h] = a - b;
      }
    }
  }
  #pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    #pragma unroll
    for (int k = 0; k < E; k++) {
      const float o = __shfl_xor_sync(0xffffffff, v[k], m);
      v[k] = (lane & m) ? (o - v[k]) : (v[k] + o);
    }
  }
  constexpr float norm = BLOCK == 256 ? 0.0625f : 0.08838834764831845f;
  uint32_t out[E / 2];
  #pragma unroll
  for (int k = 0; k < E / 2; k++) out[k] = pack2<use_bfloat16>(v[2 * k] * norm, v[2 * k + 1] * norm);
  if constexpr (E == 8) *reinterpret_cast<int4*>(Y + base) = *reinterpret_cast<int4*>(out);
  else *reinterpret_cast<uint2*>(Y + base) = *reinterpret_cast<uint2*>(out);
}

struct LutPlan { int rpt, tiles, ksplit, chunks_per_split; };

// Same fitted plan as codeNx8_kernel.cu's lut_plan (rpt 4/2/1, ~one block per SM).
inline LutPlan lut_plan(int prob_m, int num_groups, int sms, int rpt_override, int ksplit_override) {
  const int num_chunks = num_groups / LUT_G;
  auto tiles_for = [&](int rpt) { return (prob_m + LUT_THREADS * rpt - 1) / (LUT_THREADS * rpt); };
  LutPlan p;
  if (rpt_override == 4 || rpt_override == 2 || rpt_override == 1) p.rpt = rpt_override;
  else p.rpt = tiles_for(4) >= 8 ? 4 : tiles_for(2) >= 8 ? 2 : 1;
  p.tiles = tiles_for(p.rpt);
  int ks = ksplit_override > 0 ? ksplit_override : (sms + p.tiles / 2) / p.tiles;
  ks = std::max(1, std::min(ks, num_chunks));
  p.chunks_per_split = (num_chunks + ks - 1) / ks;
  p.ksplit = (num_chunks + p.chunks_per_split - 1) / p.chunks_per_split;
  return p;
}

inline int sm_count() {
  static int sms = [] { int d, s; cudaGetDevice(&d); cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, d); return s; }();
  return sms;
}

struct HadArgs {
  const void *A, *X, *codebook, *signs, *scale, *bias;
  void* C;
  float* workspace;
  int* tickets;
  int prob_m, num_groups, nc_stored;
};

template <int NC, int BLOCK, bool use_bfloat16, int RPT>
void launch(const HadArgs& a, const LutPlan& p, cudaStream_t stream) {
  dim3 grid(p.tiles, p.ksplit);
  CodeNx8HadLutGemv<NC, BLOCK, use_bfloat16, RPT><<<grid, LUT_THREADS, 0, stream>>>(
    (const uint8_t*) a.A, (const uint16_t*) a.X, a.C, (const uint32_t*) a.codebook, (const uint32_t*) a.signs,
    a.scale, a.bias, a.workspace, a.tickets, a.prob_m, a.num_groups, p.chunks_per_split, a.nc_stored
  );
}

template <int NC, int BLOCK, bool use_bfloat16>
void run_rpt(const HadArgs& a, const LutPlan& p, cudaStream_t stream) {
  if (p.rpt == 4) launch<NC, BLOCK, use_bfloat16, 4>(a, p, stream);
  else if (p.rpt == 2) launch<NC, BLOCK, use_bfloat16, 2>(a, p, stream);
  else launch<NC, BLOCK, use_bfloat16, 1>(a, p, stream);
}

template <int NC>
void run_nc(const HadArgs& a, const LutPlan& p, int block, bool bf16, cudaStream_t stream) {
  if (block == 256) { if (bf16) run_rpt<NC, 256, true>(a, p, stream); else run_rpt<NC, 256, false>(a, p, stream); }
  else              { if (bf16) run_rpt<NC, 128, true>(a, p, stream); else run_rpt<NC, 128, false>(a, p, stream); }
}

}  // namespace cnx8_had

// Host entry points with plain-int interfaces (called from codeNx8_had_kernel.cpp).
void had_lut_plan(int prob_m, int num_groups, int rpt_override, int ksplit_override,
                  int* rpt, int* tiles, int* ksplit, int* chunks_per_split) {
  auto p = cnx8_had::lut_plan(prob_m, num_groups, cnx8_had::sm_count(), rpt_override, ksplit_override);
  *rpt = p.rpt; *tiles = p.tiles; *ksplit = p.ksplit; *chunks_per_split = p.chunks_per_split;
}

void had_lut_run(
  int nc, int nc_stored, int block, bool use_bfloat16,
  const void* A, const void* X, void* C, const void* codebook, const void* signs,
  const void* scale, const void* bias, float* workspace, int* tickets, int prob_m, int num_groups,
  int rpt, int tiles, int ksplit, int chunks_per_split
) {
  cnx8_had::HadArgs a{A, X, codebook, signs, scale, bias, C, workspace, tickets, prob_m, num_groups, nc_stored};
  cnx8_had::LutPlan p{rpt, tiles, ksplit, chunks_per_split};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  switch (nc) {
    case 2: cnx8_had::run_nc<2>(a, p, block, use_bfloat16, stream); break;
    case 3: cnx8_had::run_nc<3>(a, p, block, use_bfloat16, stream); break;
    case 4: cnx8_had::run_nc<4>(a, p, block, use_bfloat16, stream); break;
    case 5: cnx8_had::run_nc<5>(a, p, block, use_bfloat16, stream); break;
  }
}

void had_rotate_run(int block, bool use_bfloat16, const void* X, void* Y, const void* sign_bits, int prob_k) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const int num_blocks = prob_k / block;
  const int warps = 4;
  dim3 grid((num_blocks + warps - 1) / warps);
  #define CNX8_ROT(B, BF) cnx8_had::HadRotate<B, BF><<<grid, 32 * warps, 0, stream>>>( \
      (const uint16_t*) X, (uint16_t*) Y, (const uint8_t*) sign_bits, num_blocks)
  if (block == 256) { if (use_bfloat16) CNX8_ROT(256, true); else CNX8_ROT(256, false); }
  else              { if (use_bfloat16) CNX8_ROT(128, true); else CNX8_ROT(128, false); }
  #undef CNX8_ROT
}
