#include <torch/all.h>
#include <torch/python.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>

namespace F = torch::nn::functional;

template <int NUM_CODEBOOKS, bool use_bfloat16>
void codeNx8_matvec_cuda(
  const void* A, const void* B, void* C, const void* codebook, int prob_m, int prob_k
);

#define CNX8_DECLARE(N) \
  extern template void codeNx8_matvec_cuda<N, false>(const void*, const void*, void*, const void*, int, int); \
  extern template void codeNx8_matvec_cuda<N, true>(const void*, const void*, void*, const void*, int, int);

CNX8_DECLARE(3)
CNX8_DECLARE(4)
CNX8_DECLARE(5)

template <int NUM_CODEBOOKS, bool use_bfloat16>
void codeNx8_matvec_fused_cuda(
  const void* A, const void* B, void* C, const void* codebook,
  const void* scale, const void* bias, int prob_m, int prob_k
);

#define CNX8_DECLARE_FUSED(N) \
  extern template void codeNx8_matvec_fused_cuda<N, false>(const void*, const void*, void*, const void*, const void*, const void*, int, int); \
  extern template void codeNx8_matvec_fused_cuda<N, true>(const void*, const void*, void*, const void*, const void*, const void*, int, int);

CNX8_DECLARE_FUSED(3)
CNX8_DECLARE_FUSED(4)
CNX8_DECLARE_FUSED(5)

// LUT (batch=1) kernel, see CodeNx8LutGemv in codeNx8_kernel.cu.
void codeNx8_lut_plan(
  int nc, bool use_bfloat16, int prob_m, int num_groups, int rpt_override, int ksplit_override,
  int* rpt, int* tiles, int* ksplit, int* chunks_per_split
);
void codeNx8_lut_run(
  int nc, bool use_bfloat16,
  const void* A, const void* B, void* C, const void* codebook, const void* scale, const void* bias,
  float* workspace, int* tickets, int prob_m, int num_groups, int packed,
  int rpt, int tiles, int ksplit, int chunks_per_split
);

inline bool cnx8_check_use_bfloat16(const torch::Tensor& input) {
  auto dtype = input.dtype();
  if (dtype == at::kHalf) return false;
  if (dtype == at::kBFloat16) return true;
  throw c10::NotImplementedError(
    {__func__, __FILE__, static_cast<uint32_t>(__LINE__)},
    c10::str("codeNx8 kernels only support float16 and bfloat16. Got ", dtype.name(), ".")
  );
}

void codeNx8_matvec(
  const torch::Tensor& A,        // codes: [prob_m, num_groups, NUM_CODEBOOKS] int8
  const torch::Tensor& B,        // input: [prob_k]
        torch::Tensor& C,        // output: [prob_m]
  const torch::Tensor& codebook, // [NUM_CODEBOOKS, 256, 1, 8]
  bool use_bfloat16
) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(A));
  int prob_m = C.size(0);
  int prob_k = B.size(0);
  int num_codebooks = codebook.size(0);

  #define CNX8_DISPATCH(N) \
    if (num_codebooks == N) { \
      if (use_bfloat16) codeNx8_matvec_cuda<N, true>(A.data_ptr(), B.data_ptr(), C.data_ptr(), codebook.data_ptr(), prob_m, prob_k); \
      else codeNx8_matvec_cuda<N, false>(A.data_ptr(), B.data_ptr(), C.data_ptr(), codebook.data_ptr(), prob_m, prob_k); \
      return; \
    }
  CNX8_DISPATCH(3)
  CNX8_DISPATCH(4)
  CNX8_DISPATCH(5)
  #undef CNX8_DISPATCH

  throw c10::NotImplementedError(
    {__func__, __FILE__, static_cast<uint32_t>(__LINE__)},
    c10::str("codeNx8 kernel only supports num_codebooks in {3, 4, 5}. Got ", num_codebooks, ".")
  );
}

inline torch::Tensor cnx8_scale_bias_unflatten(
        torch::Tensor& flat_output,
  const torch::Tensor& scales,
  const std::optional<torch::Tensor>& bias,
  const c10::IntArrayRef& input_sizes
) {
  flat_output *= scales.flatten().unsqueeze(0);
  if (bias.has_value()) flat_output += bias->unsqueeze(0);
  auto output_sizes = input_sizes.vec();
  output_sizes.pop_back();
  output_sizes.push_back(flat_output.size(-1));
  return flat_output.reshape(output_sizes).clone();
}

torch::Tensor codeNx8_matmat(
  const torch::Tensor& input,
  const torch::Tensor& codes,     // [num_out_groups, num_in_groups, num_codebooks] int8
  const torch::Tensor& codebooks, // [num_codebooks, 256, 1, 8]
  const torch::Tensor& scales,
  const std::optional<torch::Tensor>& bias
) {
  bool use_bfloat16 = cnx8_check_use_bfloat16(input);
  auto input_sizes = input.sizes();
  auto out_features = codes.size(0) * codebooks.size(2);
  auto flat_input = input.reshape({-1, input.size(-1)});
  auto flat_output = torch::empty({flat_input.size(0), out_features},
    torch::TensorOptions().dtype(input.dtype()).device(input.device()));

  for (int i = 0; i < flat_input.size(0); ++i) {
    auto input_vec = flat_input.index({i});
    auto output_vec = flat_output.index({i});
    codeNx8_matvec(codes, input_vec, output_vec, codebooks, use_bfloat16);
  }
  return cnx8_scale_bias_unflatten(flat_output, scales, bias, input_sizes);
}

// Split-K scratch for the LUT kernel, cached per device so the hot path does
// no allocation and no memset. Tickets are zeroed once at allocation; every
// launch leaves them at zero again (the last block per row tile resets its
// own), so reuse across launches on one stream is safe. Not safe for two
// launches running concurrently on *different* streams of the same device.
struct Cnx8LutScratch { torch::Tensor ws, tickets; };

inline Cnx8LutScratch& cnx8_lut_scratch(const torch::Tensor& like, int64_t ws_floats, int64_t tiles) {
  static Cnx8LutScratch cache[64];
  auto& s = cache[like.get_device()];
  if (!s.ws.defined() || s.ws.numel() < ws_floats)
    s.ws = torch::empty({std::max<int64_t>(ws_floats, 1 << 18)}, like.options().dtype(torch::kFloat32));
  if (!s.tickets.defined() || s.tickets.numel() < tiles)
    s.tickets = torch::zeros({std::max<int64_t>(tiles, 1024)}, like.options().dtype(torch::kInt32));
  return s;
}

inline bool cnx8_aligned16(const torch::Tensor& t) {
  return (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16) == 0;
}

// Packed codes (see codeNx8_repack in codeNx8_kernel.py) are 4D
// [num_chunks, NC, prob_m, 16]; AQLM-layout codes are 3D.
inline bool cnx8_is_packed(const torch::Tensor& codes) { return codes.dim() == 4; }

// Returns true if the LUT kernel handled the call (false -> caller falls back).
// Packed codes can only run on the LUT kernel, so for them ineligibility is an error.
inline bool cnx8_try_lut(
  const torch::Tensor& input, torch::Tensor& output, const torch::Tensor& codes,
  const torch::Tensor& codebooks, const torch::Tensor& scales, const void* bias_ptr,
  bool use_bfloat16, int rpt_override, int ksplit_override, std::vector<int64_t>* plan_out
) {
  const int prob_m = output.size(0);
  const int prob_k = input.size(0);
  const int num_groups = prob_k / 8;
  const int nc = codebooks.size(0);
  const bool packed = cnx8_is_packed(codes);
  const bool eligible = num_groups % 16 == 0 && codes.is_contiguous() && input.is_contiguous() &&
      codebooks.is_contiguous() && scales.is_contiguous() && cnx8_aligned16(codes) &&
      (reinterpret_cast<uintptr_t>(input.data_ptr()) % 4) == 0;
  TORCH_CHECK(eligible || !packed, "codeNx8: packed codes need contiguous, 16B-aligned tensors and in_features % 128 == 0");
  if (!eligible) return false;

  int rpt, tiles, ksplit, cps;
  codeNx8_lut_plan(nc, use_bfloat16, prob_m, num_groups, rpt_override, ksplit_override, &rpt, &tiles, &ksplit, &cps);
  float* ws = nullptr;
  int* tickets = nullptr;
  if (ksplit > 1) {
    auto& s = cnx8_lut_scratch(input, (int64_t) ksplit * prob_m, tiles);
    ws = s.ws.data_ptr<float>();
    tickets = s.tickets.data_ptr<int>();
  }
  codeNx8_lut_run(nc, use_bfloat16, codes.data_ptr(), input.data_ptr(), output.data_ptr(), codebooks.data_ptr(),
                  scales.data_ptr(), bias_ptr, ws, tickets, prob_m, num_groups, packed ? 1 : 0,
                  rpt, tiles, ksplit, cps);
  if (plan_out) *plan_out = {rpt, tiles, ksplit, cps};
  return true;
}

inline void cnx8_check_gemv_args(
  const torch::Tensor& input, const torch::Tensor& output, const torch::Tensor& codes,
  const torch::Tensor& codebooks, const torch::Tensor& scales, const std::optional<torch::Tensor>& bias
) {
  TORCH_CHECK(input.is_cuda() && output.is_cuda() && codes.is_cuda() && codebooks.is_cuda(), "codeNx8: CUDA tensors required");
  TORCH_CHECK(input.dim() == 1 && output.dim() == 1, "codeNx8_gemv_fused: input/output must be 1D");
  TORCH_CHECK(codebooks.dim() == 4 && codebooks.size(1) == 256 && codebooks.size(2) == 1 && codebooks.size(3) == 8,
              "codeNx8: codebooks must be [num_codebooks, 256, 1, 8]");
  if (cnx8_is_packed(codes)) {
    TORCH_CHECK(codes.size(0) * 128 == input.size(0) && codes.size(1) == codebooks.size(0) &&
                codes.size(2) == output.size(0) && codes.size(3) == 16, "codeNx8: packed codes shape mismatch");
  } else {
    TORCH_CHECK(codes.dim() == 3 && codes.size(0) == output.size(0) && codes.size(1) * 8 == input.size(0) &&
                codes.size(2) == codebooks.size(0), "codeNx8: codes shape mismatch");
  }
  TORCH_CHECK(scales.numel() == output.size(0), "codeNx8: scales must have out_features elements");
  TORCH_CHECK(!bias.has_value() || bias->numel() == output.size(0), "codeNx8: bias must have out_features elements");
}

// Fast path for the batch=1 (single-token decode) case: writes directly into
// a caller-preallocated `output` (1D, [out_features]), with scale and bias
// fused into the same kernel launch. No torch::empty, no separate scale/bias
// ops, no reshape().clone() -- a single CUDA kernel launch end to end,
// matching AnyBCQLinear's preallocated-output / fused-alpha-beta pattern.
// `input` must already be 1D [in_features] (the caller's responsibility --
// this function skips the per-row indexing/reshaping codeNx8_matmat does so
// that batch>1 callers stay correct; use codeNx8_matmat for that case).
// Uses the LUT kernel whenever in_features % 128 == 0, else CodeNx8MatVecFused.
void codeNx8_gemv_fused(
  const torch::Tensor& input,     // [in_features]
        torch::Tensor& output,    // [out_features], preallocated, written in place
  const torch::Tensor& codes,     // [num_out_groups, num_in_groups, num_codebooks] int8, or packed 4D
  const torch::Tensor& codebooks, // [num_codebooks, 256, 1, 8]
  const torch::Tensor& scales,    // [out_features] or [out_features,1,1,1]
  const std::optional<torch::Tensor>& bias
) {
  cnx8_check_gemv_args(input, output, codes, codebooks, scales, bias);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  bool use_bfloat16 = cnx8_check_use_bfloat16(input);
  int prob_m = output.size(0);
  int prob_k = input.size(0);
  int num_codebooks = codebooks.size(0);
  TORCH_CHECK(num_codebooks >= 3 && num_codebooks <= 5, "codeNx8 kernel only supports num_codebooks in {3, 4, 5}");
  const void* bias_ptr = bias.has_value() ? bias->data_ptr() : nullptr;
  if (cnx8_try_lut(input, output, codes, codebooks, scales, bias_ptr, use_bfloat16, 0, 0, nullptr)) return;

  auto flat_scales = scales.flatten().contiguous();

  #define CNX8_DISPATCH_FUSED(N) \
    if (num_codebooks == N) { \
      if (use_bfloat16) codeNx8_matvec_fused_cuda<N, true>(codes.data_ptr(), input.data_ptr(), output.data_ptr(), codebooks.data_ptr(), flat_scales.data_ptr(), bias_ptr, prob_m, prob_k); \
      else codeNx8_matvec_fused_cuda<N, false>(codes.data_ptr(), input.data_ptr(), output.data_ptr(), codebooks.data_ptr(), flat_scales.data_ptr(), bias_ptr, prob_m, prob_k); \
      return; \
    }
  CNX8_DISPATCH_FUSED(3)
  CNX8_DISPATCH_FUSED(4)
  CNX8_DISPATCH_FUSED(5)
  #undef CNX8_DISPATCH_FUSED

  throw c10::NotImplementedError(
    {__func__, __FILE__, static_cast<uint32_t>(__LINE__)},
    c10::str("codeNx8 kernel only supports num_codebooks in {3, 4, 5}. Got ", num_codebooks, ".")
  );
}

// Tuning/diagnostic entry: forces the LUT kernel with an explicit rows-per-
// thread / split-K (0 = heuristic). Returns the plan used: [rpt, tiles, ksplit,
// chunks_per_split], or [] if the shape isn't LUT-eligible.
std::vector<int64_t> codeNx8_gemv_lut(
  const torch::Tensor& input, torch::Tensor& output, const torch::Tensor& codes,
  const torch::Tensor& codebooks, const torch::Tensor& scales, const std::optional<torch::Tensor>& bias,
  int64_t rpt, int64_t ksplit
) {
  cnx8_check_gemv_args(input, output, codes, codebooks, scales, bias);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  bool use_bfloat16 = cnx8_check_use_bfloat16(input);
  std::vector<int64_t> plan;
  cnx8_try_lut(input, output, codes, codebooks, scales, bias.has_value() ? bias->data_ptr() : nullptr,
              use_bfloat16, (int) rpt, (int) ksplit, &plan);
  return plan;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("codeNx8_matmat", &codeNx8_matmat, "Generalized Nx8 (N in {3,4,5}) codebook matrix-matrix product.");
  m.def("codeNx8_gemv_fused", &codeNx8_gemv_fused, "Fused (scale+bias in-kernel, preallocated-output) Nx8 GEMV for batch=1.");
  m.def("codeNx8_gemv_lut", &codeNx8_gemv_lut, "LUT GEMV with explicit rpt/ksplit (tuning).");
}
