// Fused Gather-GEMV grouped-MoE decode kernels (CUDA).
// 8 warps (256 threads) per block, warp-level reduction via __shfl_down_sync.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

namespace {

__device__ __forceinline__ float apply_act_cuda(float g, int act_kind) {
  if (act_kind == 1) {
    float inner = 0.7978845608f * (g + 0.044715f * g * g * g);
    return 0.5f * g * (1.0f + tanhf(inner));
  }
  if (act_kind == 2) {
    return 0.5f * g * (1.0f + erff(g * 0.70710678118f));
  }
  return g / (1.0f + expf(-g));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
  }
  return val;
}

// Stage 1: grid = (ceil(I / 8), T * K), block = 256.
// One warp per intermediate column i.
template <typename scalar_t>
__global__ void moe_gate_up_act_cuda_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ gate_up,
    const int* __restrict__ topk_idx,
    float* __restrict__ inter_out,
    int H,
    int I,
    int K,
    int E,
    int act_kind) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int slot = blockIdx.y;
  const int i = blockIdx.x * 8 + warp;
  if (i >= I) return;

  const int e = topk_idx[slot];
  if (e < 0 || e >= E) {
    if (lane == 0) {
      inter_out[(long long)slot * I + i] = 0.0f;
    }
    return;
  }

  const int t = slot / K;
  const scalar_t* x_row = x + (long long)t * H;
  const long long expert_base = (long long)e * (long long)(2 * I) * H;
  const scalar_t* g_row = gate_up + expert_base + (long long)i * H;
  const scalar_t* u_row = gate_up + expert_base + (long long)(I + i) * H;

  float g_acc = 0.0f;
  float u_acc = 0.0f;
  for (int c = lane; c < H; c += 32) {
    const float xv = static_cast<float>(x_row[c]);
    g_acc += xv * static_cast<float>(g_row[c]);
    u_acc += xv * static_cast<float>(u_row[c]);
  }
  g_acc = warp_reduce_sum(g_acc);
  u_acc = warp_reduce_sum(u_acc);

  if (lane == 0) {
    inter_out[(long long)slot * I + i] = apply_act_cuda(g_acc, act_kind) * u_acc;
  }
}

// Stage 2: grid = (ceil(H / 8), T), block = 256.
// One warp per hidden column h.
template <typename scalar_t>
__global__ void moe_down_reduce_cuda_kernel(
    const float* __restrict__ inter,
    const scalar_t* __restrict__ down,
    const int* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    scalar_t* __restrict__ out,
    int H,
    int I,
    int K,
    int E) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.y;
  const int h = blockIdx.x * 8 + warp;
  if (h >= H) return;

  float total = 0.0f;
  for (int k = 0; k < K; ++k) {
    const int slot = t * K + k;
    const int e = topk_idx[slot];
    if (e < 0 || e >= E) continue;
    const float rw = topk_w[slot];

    const float* irow = inter + (long long)slot * I;
    const scalar_t* drow = down + ((long long)e * H + h) * (long long)I;

    float acc = 0.0f;
    for (int c = lane; c < I; c += 32) {
      acc += irow[c] * static_cast<float>(drow[c]);
    }
    acc = warp_reduce_sum(acc);
    total += rw * acc;
  }

  if (lane == 0) {
    out[(long long)t * H + h] = static_cast<scalar_t>(total);
  }
}

}  // namespace

void compact_moe_decode_inplace(
    torch::Tensor& out,
    torch::Tensor const& hidden_states,
    torch::Tensor const& gate_up_proj,
    torch::Tensor const& down_proj,
    torch::Tensor const& topk_idx,
    torch::Tensor const& topk_weights,
    int64_t act_kind) {
  TORCH_CHECK(hidden_states.is_cuda(), "hidden_states must be a CUDA tensor");
  TORCH_CHECK(hidden_states.dim() == 2, "hidden_states must be 2D [T, H]");

  const int64_t H = hidden_states.size(1);
  const int64_t T = hidden_states.size(0);
  const int64_t K = topk_idx.size(1);
  const int64_t E = gate_up_proj.size(0);
  const int64_t I = gate_up_proj.size(1) / 2;

  auto inter = torch::empty(
      {T * K, I}, hidden_states.options().dtype(torch::kFloat));
  auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      hidden_states.scalar_type(),
      "compact_moe_decode",
      [&] {
        const auto* x_ptr = hidden_states.data_ptr<scalar_t>();
        const auto* gu_ptr = gate_up_proj.data_ptr<scalar_t>();
        const auto* dn_ptr = down_proj.data_ptr<scalar_t>();
        auto* out_ptr = out.data_ptr<scalar_t>();
        const int* idx_ptr = topk_idx.data_ptr<int>();
        const float* w_ptr = topk_weights.data_ptr<float>();
        float* inter_ptr = inter.data_ptr<float>();

        dim3 grid1((I + 7) / 8, T * K);
        moe_gate_up_act_cuda_kernel<scalar_t><<<grid1, 256, 0, stream>>>(
            x_ptr, gu_ptr, idx_ptr, inter_ptr,
            (int)H, (int)I, (int)K, (int)E, (int)act_kind);

        dim3 grid2((H + 7) / 8, T);
        moe_down_reduce_cuda_kernel<scalar_t><<<grid2, 256, 0, stream>>>(
            inter_ptr, dn_ptr, idx_ptr, w_ptr, out_ptr,
            (int)H, (int)I, (int)K, (int)E);
      });
}
