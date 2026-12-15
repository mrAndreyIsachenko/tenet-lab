// Fused Gather-GEMV grouped-MoE decode kernels (Metal).
//
// Standalone translation unit: no local header includes so that
// `torch.mps.compile_shader` can compile this source directly.
//
// Stage 1 (`moe_gate_up_act_*`): for every (token-slot, intermediate column)
// pair, gather the routed expert's gate/up rows, compute both dot products
// against the token row, apply the activation on the gate branch and write
// the fused `act(gate) * up` value to a fp32 intermediate buffer.
//
// Stage 2 (`moe_down_reduce_*`): for every (token, hidden column) pair, walk
// the K routed experts of that token, dot the fp32 intermediate row of each
// slot with the corresponding down-projection row and accumulate the result
// weighted by the fp32 router weight.

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Activation
// ---------------------------------------------------------------------------
inline float metal_erf(float x) {
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float y = 1.0f - poly * exp(-ax * ax);
    return copysign(y, x);
}

inline float apply_act(float g, int act_kind) {
    if (act_kind == 1) {
        // gelu_tanh (Gemma-4)
        float inner = 0.7978845608f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + precise::tanh(inner));
    }
    if (act_kind == 2) {
        // gelu_erf
        return 0.5f * g * (1.0f + metal_erf(g * 0.70710678118f));
    }
    // silu (Qwen3 / Qwen3.6) and default
    return g / (1.0f + exp(-g));
}

// ---------------------------------------------------------------------------
// 4-wide vector loads widened to fp32 (no implicit narrowing surprises)
// ---------------------------------------------------------------------------
inline float4 moe_vec4_to_float4(float4 v) { return v; }

inline float4 moe_vec4_to_float4(half4 v) { return float4(v); }

inline float4 moe_vec4_to_float4(bfloat4 v) {
    return float4(float(v.x), float(v.y), float(v.z), float(v.w));
}

// ---------------------------------------------------------------------------
// Stage 1: gather gate/up GEMV + activation, I columns per token-slot
// One SIMD-group per intermediate column `i`; 8 SIMD-groups per threadgroup.
// grid = (ceil(I / 8), T * K)
// ---------------------------------------------------------------------------
template <typename T, typename Vec4T>
inline void moe_gate_up_act_impl(
    device const T* __restrict__ x,
    device const T* __restrict__ gate_up,
    device const int* __restrict__ topk_idx,
    device float* __restrict__ inter_out,
    constant int& H,
    constant int& I,
    constant int& K,
    constant int& E,
    constant int& act_kind,
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int slot = int(tg.y);
    int i = int(tg.x) * 8 + int(simd_id);
    if (i >= I) {
        return;
    }

    int e = topk_idx[slot];
    if (e < 0 || e >= E) {
        // Empty / padded route: zero contribution.
        if (lane == 0) {
            inter_out[ulong(slot) * ulong(I) + ulong(i)] = 0.0f;
        }
        return;
    }

    int t = slot / K;
    device const T* x_row = x + ulong(t) * ulong(H);
    ulong expert_base = ulong(e) * ulong(2 * I) * ulong(H);
    device const T* g_row = gate_up + expert_base + ulong(i) * ulong(H);
    device const T* u_row = gate_up + expert_base + ulong(I + i) * ulong(H);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    if ((H & 3) == 0) {
        int nv = H >> 2;
        device const Vec4T* x4 = reinterpret_cast<device const Vec4T*>(x_row);
        device const Vec4T* g4 = reinterpret_cast<device const Vec4T*>(g_row);
        device const Vec4T* u4 = reinterpret_cast<device const Vec4T*>(u_row);
        for (int c = int(lane); c < nv; c += 32) {
            float4 xv = moe_vec4_to_float4(x4[c]);
            g_acc += dot(xv, moe_vec4_to_float4(g4[c]));
            u_acc += dot(xv, moe_vec4_to_float4(u4[c]));
        }
    } else {
        for (int c = int(lane); c < H; c += 32) {
            float xv = float(x_row[c]);
            g_acc += xv * float(g_row[c]);
            u_acc += xv * float(u_row[c]);
        }
    }

    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);

    if (lane == 0) {
        inter_out[ulong(slot) * ulong(I) + ulong(i)] = apply_act(g_acc, act_kind) * u_acc;
    }
}

// ---------------------------------------------------------------------------
// Stage 2: weighted down-projection GEMV reduction over the K routed experts
// One SIMD-group per hidden column `h`; 8 SIMD-groups per threadgroup.
// grid = (ceil(H / 8), T)
// ---------------------------------------------------------------------------
template <typename T, typename Vec4T>
inline void moe_down_reduce_impl(
    device const float* __restrict__ inter,
    device const T* __restrict__ down,
    device const int* __restrict__ topk_idx,
    device const float* __restrict__ topk_w,
    device T* __restrict__ out,
    constant int& H,
    constant int& I,
    constant int& K,
    constant int& E,
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    int t = int(tg.y);
    int h = int(tg.x) * 8 + int(simd_id);
    if (h >= H) {
        return;
    }

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int slot = t * K + k;
        int e = topk_idx[slot];
        if (e < 0 || e >= E) {
            continue;
        }
        // Router weights are always fp32, regardless of the activation dtype.
        float rw = topk_w[slot];

        device const float* irow = inter + ulong(slot) * ulong(I);
        device const T* drow = down + (ulong(e) * ulong(H) + ulong(h)) * ulong(I);

        float acc = 0.0f;
        if ((I & 3) == 0) {
            int nv = I >> 2;
            device const float4* i4 = reinterpret_cast<device const float4*>(irow);
            device const Vec4T* d4 = reinterpret_cast<device const Vec4T*>(drow);
            for (int c = int(lane); c < nv; c += 32) {
                acc += dot(i4[c], moe_vec4_to_float4(d4[c]));
            }
        } else {
            for (int c = int(lane); c < I; c += 32) {
                acc += irow[c] * float(drow[c]);
            }
        }
        acc = simd_sum(acc);
        total += rw * acc;
    }

    if (lane == 0) {
        out[ulong(t) * ulong(H) + ulong(h)] = T(total);
    }
}

// ---------------------------------------------------------------------------
// Stage 1 entry points
// ---------------------------------------------------------------------------
kernel void moe_gate_up_act_float(
    device const float* x [[buffer(0)]],
    device const float* gate_up [[buffer(1)]],
    device const int* topk_idx [[buffer(2)]],
    device float* inter_out [[buffer(3)]],
    constant int& H [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant int& E [[buffer(7)]],
    constant int& act_kind [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    moe_gate_up_act_impl<float, float4>(
        x, gate_up, topk_idx, inter_out, H, I, K, E, act_kind, tg, simd_id, lane);
}

kernel void moe_gate_up_act_half(
    device const half* x [[buffer(0)]],
    device const half* gate_up [[buffer(1)]],
    device const int* topk_idx [[buffer(2)]],
    device float* inter_out [[buffer(3)]],
    constant int& H [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant int& E [[buffer(7)]],
    constant int& act_kind [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    moe_gate_up_act_impl<half, half4>(
        x, gate_up, topk_idx, inter_out, H, I, K, E, act_kind, tg, simd_id, lane);
}

kernel void moe_gate_up_act_bfloat(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* gate_up [[buffer(1)]],
    device const int* topk_idx [[buffer(2)]],
    device float* inter_out [[buffer(3)]],
    constant int& H [[buffer(4)]],
    constant int& I [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant int& E [[buffer(7)]],
    constant int& act_kind [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    moe_gate_up_act_impl<bfloat, bfloat4>(
        x, gate_up, topk_idx, inter_out, H, I, K, E, act_kind, tg, simd_id, lane);
}

// ---------------------------------------------------------------------------
// Stage 2 entry points
// ---------------------------------------------------------------------------
kernel void moe_down_reduce_float(
    device const float* inter [[buffer(0)]],
    device const float* down [[buffer(1)]],
    device const int* topk_idx [[buffer(2)]],
    device const float* topk_w [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int& H [[buffer(5)]],
    constant int& I [[buffer(6)]],
    constant int& K [[buffer(7)]],
    constant int& E [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    moe_down_reduce_impl<float, float4>(
        inter, down, topk_idx, topk_w, out, H, I, K, E, tg, simd_id, lane);
}

kernel void moe_down_reduce_half(
    device const float* inter [[buffer(0)]],
    device const half* down [[buffer(1)]],
    device const int* topk_idx [[buffer(2)]],
    device const float* topk_w [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant int& H [[buffer(5)]],
    constant int& I [[buffer(6)]],
    constant int& K [[buffer(7)]],
    constant int& E [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    moe_down_reduce_impl<half, half4>(
        inter, down, topk_idx, topk_w, out, H, I, K, E, tg, simd_id, lane);
}

kernel void moe_down_reduce_bfloat(
    device const float* inter [[buffer(0)]],
    device const bfloat* down [[buffer(1)]],
    device const int* topk_idx [[buffer(2)]],
    device const float* topk_w [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant int& H [[buffer(5)]],
    constant int& I [[buffer(6)]],
    constant int& K [[buffer(7)]],
    constant int& E [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    moe_down_reduce_impl<bfloat, bfloat4>(
        inter, down, topk_idx, topk_w, out, H, I, K, E, tg, simd_id, lane);
}
