#include <torch/all.h>
#include <torch/python.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>

// DbyD-Hadamard LUT GEMV, see CodeNx8HadLutGemv in codeNx8_had_kernel.cu.
void had_lut_plan(int prob_m, int num_groups, int rpt_override, int ksplit_override,
                  int* rpt, int* tiles, int* ksplit, int* chunks_per_split);
void had_lut_run(
  int nc, int nc_stored, int block, bool use_bfloat16,
  const void* A, const void* X, void* C, const void* codebook, const void* signs,
  const void* scale, const void* bias, float* workspace, int* tickets, int prob_m, int num_groups,
  int rpt, int tiles, int ksplit, int chunks_per_split
);
void had_rotate_run(int block, bool use_bfloat16, const void* X, void* Y, const void* sign_bits, int prob_k);

inline bool had_use_bfloat16(const torch::Tensor& input) {
  auto dtype = input.dtype();
  if (dtype == at::kHalf) return false;
  if (dtype == at::kBFloat16) return true;
  TORCH_CHECK(false, "codeNx8_had kernels only support float16 and bfloat16. Got ", dtype.name(), ".");
  return false;
}

inline bool had_aligned(const torch::Tensor& t, uintptr_t a) {
  return (reinterpret_cast<uintptr_t>(t.data_ptr()) % a) == 0;
}

// Split-K scratch, cached per device (same scheme as cnx8_lut_scratch in codeNx8_kernel.cpp:
// tickets are zeroed once and every launch leaves them at zero; single-stream use only).
struct HadScratch { torch::Tensor ws, tickets; };

inline HadScratch& had_scratch(const torch::Tensor& like, int64_t ws_floats, int64_t tiles) {
  static HadScratch cache[64];
  auto& s = cache[like.get_device()];
  if (!s.ws.defined() || s.ws.numel() < ws_floats)
    s.ws = torch::empty({std::max<int64_t>(ws_floats, 1 << 18)}, like.options().dtype(torch::kFloat32));
  if (!s.tickets.defined() || s.tickets.numel() < tiles)
    s.tickets = torch::zeros({std::max<int64_t>(tiles, 1024)}, like.options().dtype(torch::kInt32));
  return s;
}

// packed:    [num_chunks, nc_stored, out_features, 16] int8 (had_pack_codes)
// codebooks: [nc_stored, 256, 1, 8]
// signs:     [num_chunks * 32] int32 (had_pack_signs)
// num_codebooks: codebooks actually used (the first k planes); 0 = all stored.
std::vector<int64_t> had_gemv_impl(
  const torch::Tensor& input, torch::Tensor& output, const torch::Tensor& packed,
  const torch::Tensor& codebooks, const torch::Tensor& signs, const torch::Tensor& scales,
  const std::optional<torch::Tensor>& bias, int64_t block_size, int64_t num_codebooks,
  int64_t rpt_override, int64_t ksplit_override
) {
  TORCH_CHECK(input.is_cuda() && output.is_cuda() && packed.is_cuda() && codebooks.is_cuda() && signs.is_cuda(),
              "codeNx8_had: CUDA tensors required");
  TORCH_CHECK(input.dim() == 1 && output.dim() == 1, "codeNx8_had: input/output must be 1D (batch=1)");
  TORCH_CHECK(input.dtype() == output.dtype() && input.dtype() == codebooks.dtype() && input.dtype() == scales.dtype(),
              "codeNx8_had: input, output, codebooks and scales must share a dtype");
  TORCH_CHECK(packed.dim() == 4 && packed.size(3) == 16 && packed.element_size() == 1,
              "codeNx8_had: codes must be packed with had_pack_codes");
  const int prob_k = input.size(0);
  const int prob_m = output.size(0);
  const int nc_stored = packed.size(1);
  const int nc = num_codebooks > 0 ? (int) num_codebooks : nc_stored;
  TORCH_CHECK(packed.size(0) * 128 == prob_k && packed.size(2) == prob_m, "codeNx8_had: packed codes shape mismatch");
  TORCH_CHECK(codebooks.dim() == 4 && codebooks.size(0) == nc_stored && codebooks.size(1) == 256 &&
              codebooks.size(2) == 1 && codebooks.size(3) == 8, "codeNx8_had: codebooks must be [nc_stored, 256, 1, 8]");
  TORCH_CHECK(nc >= 2 && nc <= 5 && nc <= nc_stored, "codeNx8_had: num_codebooks must be in [2, min(5, stored)]");
  TORCH_CHECK(block_size == 128 || block_size == 256, "codeNx8_had: Hadamard block size must be 128 or 256");
  TORCH_CHECK(prob_k % block_size == 0, "codeNx8_had: in_features must be a multiple of the block size");
  TORCH_CHECK(signs.dtype() == torch::kInt32 && signs.numel() == (int64_t) prob_k / 128 * 32,
              "codeNx8_had: signs must be packed with had_pack_signs");
  TORCH_CHECK(scales.numel() == prob_m, "codeNx8_had: scales must have out_features elements");
  TORCH_CHECK(!bias.has_value() || (bias->numel() == prob_m && bias->dtype() == input.dtype()),
              "codeNx8_had: bias must have out_features elements");
  TORCH_CHECK(input.is_contiguous() && packed.is_contiguous() && codebooks.is_contiguous() && signs.is_contiguous() &&
              scales.is_contiguous() && (!bias.has_value() || bias->is_contiguous()) && had_aligned(packed, 16),
              "codeNx8_had: tensors must be contiguous, packed codes 16B-aligned");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const bool bf16 = had_use_bfloat16(input);
  const int num_groups = prob_k / 8;
  int rpt, tiles, ksplit, cps;
  had_lut_plan(prob_m, num_groups, (int) rpt_override, (int) ksplit_override, &rpt, &tiles, &ksplit, &cps);
  float* ws = nullptr;
  int* tickets = nullptr;
  if (ksplit > 1) {
    auto& s = had_scratch(input, (int64_t) ksplit * prob_m, tiles);
    ws = s.ws.data_ptr<float>();
    tickets = s.tickets.data_ptr<int>();
  }
  had_lut_run(nc, nc_stored, (int) block_size, bf16, packed.data_ptr(), input.data_ptr(), output.data_ptr(),
              codebooks.data_ptr(), signs.data_ptr(), scales.data_ptr(),
              bias.has_value() ? bias->data_ptr() : nullptr, ws, tickets, prob_m, num_groups,
              rpt, tiles, ksplit, cps);
  return {rpt, tiles, ksplit, cps};
}

// Batch=1 fast path: rotation + GEMV + scale + bias in one launch, into a preallocated output.
void had_gemv_fused(
  const torch::Tensor& input, torch::Tensor& output, const torch::Tensor& packed,
  const torch::Tensor& codebooks, const torch::Tensor& signs, const torch::Tensor& scales,
  const std::optional<torch::Tensor>& bias, int64_t block_size, int64_t num_codebooks
) {
  had_gemv_impl(input, output, packed, codebooks, signs, scales, bias, block_size, num_codebooks, 0, 0);
}

// Tuning/test entry: explicit rows-per-thread / split-K (0 = heuristic). Returns the plan
// [rpt, tiles, ksplit, chunks_per_split].
std::vector<int64_t> had_gemv_lut(
  const torch::Tensor& input, torch::Tensor& output, const torch::Tensor& packed,
  const torch::Tensor& codebooks, const torch::Tensor& signs, const torch::Tensor& scales,
  const std::optional<torch::Tensor>& bias, int64_t block_size, int64_t num_codebooks, int64_t rpt, int64_t ksplit
) {
  return had_gemv_impl(input, output, packed, codebooks, signs, scales, bias, block_size, num_codebooks, rpt, ksplit);
}

// Standalone rotation x' = blockFWHT(signs * x) / sqrt(B). sign_bits: uint8 [in_features / 8],
// bit j of byte i = element 8i + j is negated (had_pack_sign_bits).
void had_rotate(const torch::Tensor& input, torch::Tensor& output, const torch::Tensor& sign_bits, int64_t block_size) {
  TORCH_CHECK(input.is_cuda() && output.is_cuda() && sign_bits.is_cuda(), "had_rotate: CUDA tensors required");
  TORCH_CHECK(input.dim() == 1 && output.sizes() == input.sizes() && output.dtype() == input.dtype(),
              "had_rotate: input/output must be matching 1D tensors");
  TORCH_CHECK(block_size == 128 || block_size == 256, "had_rotate: block size must be 128 or 256");
  TORCH_CHECK(input.size(0) % block_size == 0, "had_rotate: in_features must be a multiple of the block size");
  TORCH_CHECK(sign_bits.element_size() == 1 && sign_bits.numel() * 8 == input.size(0), "had_rotate: bad sign_bits");
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous() && had_aligned(input, 16) && had_aligned(output, 16),
              "had_rotate: tensors must be contiguous and 16B-aligned");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  had_rotate_run((int) block_size, had_use_bfloat16(input), input.data_ptr(), output.data_ptr(),
                 sign_bits.data_ptr(), input.size(0));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("had_gemv_fused", &had_gemv_fused, "DbyD-Hadamard Nx8 GEMV (rotation fused), batch=1.");
  m.def("had_gemv_lut", &had_gemv_lut, "DbyD-Hadamard LUT GEMV with explicit rpt/ksplit (tuning).");
  m.def("had_rotate", &had_rotate, "Standalone block-Hadamard input rotation.");
}
