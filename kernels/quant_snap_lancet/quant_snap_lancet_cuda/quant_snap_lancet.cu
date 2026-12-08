#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>
#include <cuda_runtime.h>
#include <cmath>

#define TG_SIZE 256
#define MAX_RANK 8

__device__ __forceinline__ float snap_e2m1(float val, float scale) {
    float u = fabsf(val) / scale;
    float q;
    if (u < 0.25f) {
        q = 0.0f;
    } else if (u < 0.75f) {
        q = 0.5f;
    } else if (u < 1.25f) {
        q = 1.0f;
    } else if (u < 1.75f) {
        q = 1.5f;
    } else if (u < 2.5f) {
        q = 2.0f;
    } else if (u < 3.5f) {
        q = 3.0f;
    } else if (u < 5.0f) {
        q = 4.0f;
    } else {
        q = 6.0f;
    }
    return (q == 0.0f) ? 0.0f : copysignf(q * scale, val);
}

template <typename scalar_t>
__global__ void quant_snap_lancet_cuda_kernel(
    scalar_t* __restrict__ weights,
    const float* __restrict__ directions,
    const float* __restrict__ expert_scales,
    float* __restrict__ crest_out,
    int R,
    int C,
    int K,
    float max_crest,
    int snap_nvfp4) {

    __shared__ float smem_red[256];
    __shared__ float smem_dots[8];
    __shared__ float smem_blk[256];

    const uint row_idx = blockIdx.x;
    const uint tid = threadIdx.x;
    const uint e = row_idx / uint(R);
    const size_t row_offset = static_cast<size_t>(row_idx) * static_cast<size_t>(C);

    // Router-selective early exit.
    float alpha = expert_scales[e];
    if (alpha <= 0.0f) {
        if (tid == 0) {
            crest_out[row_idx] = 0.0f;
        }
        return;
    }

    // Pass 1: original squared norm and projections onto directions.
    float local_orig_sq = 0.0f;
    float local_dot[MAX_RANK];
#pragma unroll
    for (int k = 0; k < MAX_RANK; ++k) {
        local_dot[k] = 0.0f;
    }

    for (int c = int(tid); c < C; c += int(TG_SIZE)) {
        float w = float(weights[row_offset + static_cast<size_t>(c)]);
        local_orig_sq += w * w;
        for (int k = 0; k < K; ++k) {
            local_dot[k] += w * directions[k * C + c];
        }
    }

    smem_red[tid] = local_orig_sq;
    __syncthreads();
    for (uint s = TG_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_red[tid] += smem_red[tid + s];
        }
        __syncthreads();
    }
    float orig_sq = smem_red[0];
    __syncthreads();

    for (int k = 0; k < K; ++k) {
        smem_red[tid] = local_dot[k];
        __syncthreads();
        for (uint s = TG_SIZE / 2; s > 0; s >>= 1) {
            if (tid < s) {
                smem_red[tid] += smem_red[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            smem_dots[k] = smem_red[0];
        }
        __syncthreads();
    }

    // Pass 2: remove the router projection and renormalise.
    float local_proj_sq = 0.0f;
    for (int c = int(tid); c < C; c += int(TG_SIZE)) {
        float proj = 0.0f;
        for (int k = 0; k < K; ++k) {
            proj += smem_dots[k] * directions[k * C + c];
        }
        float w_p = float(weights[row_offset + static_cast<size_t>(c)]) - alpha * proj;
        local_proj_sq += w_p * w_p;
    }

    smem_red[tid] = local_proj_sq;
    __syncthreads();
    for (uint s = TG_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_red[tid] += smem_red[tid + s];
        }
        __syncthreads();
    }
    float proj_sq = smem_red[0];
    __syncthreads();

    float eta = (orig_sq > 0.0f) ? sqrtf(orig_sq / fmaxf(proj_sq, 1e-16f)) : 1.0f;

    // Pass 3: crest clamp, optional NVFP4 snap, in-place write.
    float local_max_cf = 0.0f;

    for (int base = 0; base < C; base += int(TG_SIZE)) {
        int c = base + int(tid);
        bool active = (c < C);

        float w_val = 0.0f;
        if (active) {
            float w = float(weights[row_offset + static_cast<size_t>(c)]);
            float proj = 0.0f;
            for (int k = 0; k < K; ++k) {
                proj += smem_dots[k] * directions[k * C + c];
            }
            w_val = (w - alpha * proj) * eta;
        }

        smem_blk[tid] = w_val;
        __syncthreads();

        uint blk_start = tid & ~15u;

        if (active) {
            float sq = 0.0f;
#pragma unroll
            for (uint j = 0; j < 16; ++j) {
                float v = smem_blk[blk_start + j];
                sq += v * v;
            }
            float rms = sqrtf(sq * 0.0625f + 1e-8f);
            float cap = max_crest * rms;
            w_val = fminf(fmaxf(w_val, -cap), cap);
        }

        __syncthreads();
        smem_blk[tid] = w_val;
        __syncthreads();

        if (snap_nvfp4 != 0) {
            if (active) {
                float absmax = 0.0f;
#pragma unroll
                for (uint j = 0; j < 16; ++j) {
                    absmax = fmaxf(absmax, fabsf(smem_blk[blk_start + j]));
                }
                float scale = fminf(fmaxf(absmax / 6.0f, 1e-6f), 448.0f);
                w_val = snap_e2m1(w_val, scale);
            }
            __syncthreads();
            smem_blk[tid] = w_val;
            __syncthreads();
        }

        if (active) {
            float post_sq = 0.0f;
            float post_max = 0.0f;
#pragma unroll
            for (uint j = 0; j < 16; ++j) {
                float v = smem_blk[blk_start + j];
                post_sq += v * v;
                post_max = fmaxf(post_max, fabsf(v));
            }
            float post_rms = sqrtf(post_sq * 0.0625f + 1e-8f);
            local_max_cf = fmaxf(local_max_cf, post_max / (post_rms + 1e-8f));
            weights[row_offset + static_cast<size_t>(c)] = scalar_t(w_val);
        }

        __syncthreads();
    }

    // Reduce max crest factor across the block.
    smem_red[tid] = local_max_cf;
    __syncthreads();
    for (uint s = TG_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_red[tid] = fmaxf(smem_red[tid], smem_red[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        crest_out[row_idx] = smem_red[0];
    }
}

void quant_snap_lancet_inplace(
    torch::Tensor &weights,
    torch::Tensor const &directions,
    torch::Tensor const &expert_scales,
    torch::Tensor &crest_out,
    double max_crest,
    int64_t snap_nvfp4) {

    TORCH_CHECK(weights.dim() == 3, "weights must be 3D (experts, rows, cols)");
    TORCH_CHECK(weights.is_cuda(), "weights must be a CUDA tensor");
    TORCH_CHECK(weights.is_contiguous(), "weights must be contiguous");
    TORCH_CHECK(directions.is_cuda() && directions.is_contiguous(),
                "directions must be a contiguous CUDA tensor");
    TORCH_CHECK(expert_scales.is_cuda() && expert_scales.is_contiguous(),
                "expert_scales must be a contiguous CUDA tensor");
    TORCH_CHECK(crest_out.is_cuda() && crest_out.is_contiguous(),
                "crest_out must be a contiguous CUDA tensor");

    const int64_t E = weights.size(0);
    const int64_t R = weights.size(1);
    const int64_t C = weights.size(2);

    TORCH_CHECK(C % 16 == 0, "C must be divisible by 16");
    TORCH_CHECK(directions.dim() == 2 && directions.size(1) == C,
                "directions must have shape (K, C)");
    const int64_t K = directions.size(0);
    TORCH_CHECK(K >= 1 && K <= MAX_RANK, "K must be in [1, 8]");
    TORCH_CHECK(expert_scales.numel() >= E, "expert_scales must have at least E entries");
    TORCH_CHECK(crest_out.numel() >= E * R, "crest_out must have at least E * R entries");
    TORCH_CHECK(directions.scalar_type() == at::kFloat,
                "directions must be float32");
    TORCH_CHECK(expert_scales.scalar_type() == at::kFloat,
                "expert_scales must be float32");
    TORCH_CHECK(crest_out.scalar_type() == at::kFloat,
                "crest_out must be float32");

    const int64_t num_rows = E * R;
    if (num_rows == 0 || C == 0) {
        return;
    }

    const dim3 grid(static_cast<unsigned int>(num_rows));
    const dim3 block(TG_SIZE);

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        weights.scalar_type(),
        "quant_snap_lancet_cuda",
        ([&] {
            quant_snap_lancet_cuda_kernel<scalar_t><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
                weights.data_ptr<scalar_t>(),
                directions.data_ptr<float>(),
                expert_scales.data_ptr<float>(),
                crest_out.data_ptr<float>(),
                static_cast<int>(R),
                static_cast<int>(C),
                static_cast<int>(K),
                static_cast<float>(max_crest),
                static_cast<int>(snap_nvfp4));
        }));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
