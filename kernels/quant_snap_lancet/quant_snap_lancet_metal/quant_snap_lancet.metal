#include <metal_stdlib>
using namespace metal;

constant uint TG_SIZE = 256;
constant uint MAX_RANK = 8;

inline float snap_e2m1(float val, float scale) {
    float u = fabs(val) / scale;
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
    return (q == 0.0f) ? 0.0f : copysign(q * scale, val);
}

template <typename T>
inline void quant_snap_lancet_impl(
    device T* weights,
    device const float* directions,
    device const float* expert_scales,
    device float* crest_out,
    int R,
    int C,
    int K,
    float max_crest,
    int snap_nvfp4,
    uint row_idx,
    uint tid,
    threadgroup float* smem_red,
    threadgroup float* smem_dots,
    threadgroup float* smem_blk) {

    uint e = row_idx / uint(R);
    ulong row_offset = ulong(row_idx) * ulong(C);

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
    for (uint k = 0; k < MAX_RANK; ++k) {
        local_dot[k] = 0.0f;
    }

    for (int c = int(tid); c < C; c += int(TG_SIZE)) {
        float w = float(weights[row_offset + ulong(c)]);
        local_orig_sq += w * w;
        for (int k = 0; k < K; ++k) {
            local_dot[k] += w * directions[k * C + c];
        }
    }

    smem_red[tid] = local_orig_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_red[tid] += smem_red[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float orig_sq = smem_red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 0; k < K; ++k) {
        smem_red[tid] = local_dot[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = TG_SIZE / 2; s > 0; s >>= 1) {
            if (tid < s) {
                smem_red[tid] += smem_red[tid + s];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            smem_dots[k] = smem_red[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Pass 2: remove the router projection and renormalise.
    float local_proj_sq = 0.0f;
    for (int c = int(tid); c < C; c += int(TG_SIZE)) {
        float proj = 0.0f;
        for (int k = 0; k < K; ++k) {
            proj += smem_dots[k] * directions[k * C + c];
        }
        float w_p = float(weights[row_offset + ulong(c)]) - alpha * proj;
        local_proj_sq += w_p * w_p;
    }

    smem_red[tid] = local_proj_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_red[tid] += smem_red[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float proj_sq = smem_red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float eta = (orig_sq > 0.0f) ? sqrt(orig_sq / max(proj_sq, 1e-16f)) : 1.0f;

    // Pass 3: crest clamp, optional NVFP4 snap, in-place write.
    float local_max_cf = 0.0f;

    for (int base = 0; base < C; base += int(TG_SIZE)) {
        int c = base + int(tid);
        bool active = (c < C);

        float w_val = 0.0f;
        if (active) {
            float w = float(weights[row_offset + ulong(c)]);
            float proj = 0.0f;
            for (int k = 0; k < K; ++k) {
                proj += smem_dots[k] * directions[k * C + c];
            }
            w_val = (w - alpha * proj) * eta;
        }

        smem_blk[tid] = w_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint blk_start = tid & ~15u;

        if (active) {
            float sq = 0.0f;
            for (uint j = 0; j < 16; ++j) {
                float v = smem_blk[blk_start + j];
                sq += v * v;
            }
            float rms = sqrt(sq * 0.0625f + 1e-8f);
            float cap = max_crest * rms;
            w_val = clamp(w_val, -cap, cap);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem_blk[tid] = w_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (snap_nvfp4 != 0) {
            if (active) {
                float absmax = 0.0f;
                for (uint j = 0; j < 16; ++j) {
                    absmax = max(absmax, fabs(smem_blk[blk_start + j]));
                }
                float scale = min(max(absmax / 6.0f, 1e-6f), 448.0f);
                w_val = snap_e2m1(w_val, scale);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            smem_blk[tid] = w_val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            float post_sq = 0.0f;
            float post_max = 0.0f;
            for (uint j = 0; j < 16; ++j) {
                float v = smem_blk[blk_start + j];
                post_sq += v * v;
                post_max = max(post_max, fabs(v));
            }
            float post_rms = sqrt(post_sq * 0.0625f + 1e-8f);
            local_max_cf = max(local_max_cf, post_max / (post_rms + 1e-8f));
            weights[row_offset + ulong(c)] = T(w_val);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce max crest factor across the threadgroup.
    smem_red[tid] = local_max_cf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = TG_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            smem_red[tid] = max(smem_red[tid], smem_red[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        crest_out[row_idx] = smem_red[0];
    }
}

kernel void quant_snap_lancet_float(
    device float* weights [[buffer(0)]],
    device const float* directions [[buffer(1)]],
    device const float* expert_scales [[buffer(2)]],
    device float* crest_out [[buffer(3)]],
    constant int& R [[buffer(4)]],
    constant int& C [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant float& max_crest [[buffer(7)]],
    constant int& snap_nvfp4 [[buffer(8)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float smem_red[256];
    threadgroup float smem_dots[8];
    threadgroup float smem_blk[256];
    quant_snap_lancet_impl<float>(
        weights, directions, expert_scales, crest_out,
        R, C, K, max_crest, snap_nvfp4, row_idx, tid,
        smem_red, smem_dots, smem_blk);
}

kernel void quant_snap_lancet_half(
    device half* weights [[buffer(0)]],
    device const float* directions [[buffer(1)]],
    device const float* expert_scales [[buffer(2)]],
    device float* crest_out [[buffer(3)]],
    constant int& R [[buffer(4)]],
    constant int& C [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant float& max_crest [[buffer(7)]],
    constant int& snap_nvfp4 [[buffer(8)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float smem_red[256];
    threadgroup float smem_dots[8];
    threadgroup float smem_blk[256];
    quant_snap_lancet_impl<half>(
        weights, directions, expert_scales, crest_out,
        R, C, K, max_crest, snap_nvfp4, row_idx, tid,
        smem_red, smem_dots, smem_blk);
}

kernel void quant_snap_lancet_bfloat(
    device bfloat* weights [[buffer(0)]],
    device const float* directions [[buffer(1)]],
    device const float* expert_scales [[buffer(2)]],
    device float* crest_out [[buffer(3)]],
    constant int& R [[buffer(4)]],
    constant int& C [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant float& max_crest [[buffer(7)]],
    constant int& snap_nvfp4 [[buffer(8)]],
    uint row_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float smem_red[256];
    threadgroup float smem_dots[8];
    threadgroup float smem_blk[256];
    quant_snap_lancet_impl<bfloat>(
        weights, directions, expert_scales, crest_out,
        R, C, K, max_crest, snap_nvfp4, row_idx, tid,
        smem_red, smem_dots, smem_blk);
}
