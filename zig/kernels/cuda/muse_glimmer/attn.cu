// Muse-Glimmer-1.5-30B CUDA GQA attention with verbatim BF16/FP16 KV cache and sigmoid output gating.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"
#include "common/reduce.cuh"

namespace mg_attn {

using tf_common::warp_sum;
using tf_glue::tf_exp;
using tf_glue::tf_sigmoid;

constexpr int kHeadDim = 128;
constexpr int kPerLane = kHeadDim / 32;

__device__ __forceinline__ float load16(const uint16_t* p, int64_t i, int is_fp16) {
    return is_fp16 ? __half2float(__ushort_as_half(p[i])) : __bfloat162float(__ushort_as_bfloat16(p[i]));
}

__device__ __forceinline__ float unpack16(uint16_t raw, int is_fp16) {
    return is_fp16 ? __half2float(__ushort_as_half(raw)) : __bfloat162float(__ushort_as_bfloat16(raw));
}

__device__ __forceinline__ uint16_t store16(float v, int is_fp16) {
    return is_fp16 ? __half_as_ushort(__float2half_rn(v)) : __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ void unpack4(uint2 v, float out[4], int is_fp16) {
    out[0] = unpack16(static_cast<uint16_t>(v.x & 0xFFFFu), is_fp16);
    out[1] = unpack16(static_cast<uint16_t>(v.x >> 16), is_fp16);
    out[2] = unpack16(static_cast<uint16_t>(v.y & 0xFFFFu), is_fp16);
    out[3] = unpack16(static_cast<uint16_t>(v.y >> 16), is_fp16);
}

}  // namespace mg_attn

// One warp per (row, q_head) causal online-softmax attention with fused sigmoid output gate.
extern "C" __global__ void __launch_bounds__(128)
tf_mg_gqa_decode_gated(const uint16_t* q, const uint16_t* k_cache,
                       const uint16_t* v_cache, const uint16_t* gate,
                       uint16_t* __restrict__ out, const int64_t* positions,
                       int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
                       float sm_scale, int is_fp16) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int q_head = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + warp_in_block;
    const int64_t row = blockIdx.y;
    if (q_head >= q_heads) return;

    const int group = q_heads / kv_heads;
    const int kv_head = q_head / group;
    const int64_t pos = positions[row];
    const int64_t q_base = (row * static_cast<int64_t>(q_heads) + q_head) * mg_attn::kHeadDim;
    if (pos < 0 || (ring_window > 0 && kv_slots <= 0)) {
        for (int j = 0; j < mg_attn::kPerLane; ++j) {
            out[q_base + lane + j * 32] = mg_attn::store16(0.0f, is_fp16);
        }
        return;
    }

    float q_reg[mg_attn::kPerLane];
#pragma unroll
    for (int j = 0; j < mg_attn::kPerLane; ++j) {
        q_reg[j] = mg_attn::load16(q, q_base + lane + j * 32, is_fp16);
    }
    float acc[mg_attn::kPerLane];
#pragma unroll
    for (int j = 0; j < mg_attn::kPerLane; ++j) acc[j] = 0.0f;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    const int64_t start = (ring_window > 0 && pos >= static_cast<int64_t>(ring_window))
                              ? (pos - static_cast<int64_t>(ring_window) + 1)
                              : 0;
    const int64_t kv_row_stride = static_cast<int64_t>(kv_heads) * mg_attn::kHeadDim;
    const int64_t kv_head_off = static_cast<int64_t>(kv_head) * mg_attn::kHeadDim;

    for (int64_t t = start; t <= pos; ++t) {
        const int64_t slot = ring_window > 0 ? (t % kv_slots) : t;
        if (slot < 0 || slot >= kv_slots) continue;
        const int64_t kv_base = slot * kv_row_stride + kv_head_off;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < mg_attn::kPerLane; ++j) {
            const float kv = mg_attn::load16(k_cache, kv_base + lane + j * 32, is_fp16);
            dot = __fmaf_rn(q_reg[j], kv, dot);
        }
        const float score = __fmul_rn(mg_attn::warp_sum(dot), sm_scale);
        const float new_max = fmaxf(running_max, score);
        const float alpha = running_sum > 0.0f ? mg_attn::tf_exp(__fsub_rn(running_max, new_max)) : 0.0f;
        const float weight = mg_attn::tf_exp(__fsub_rn(score, new_max));
        running_sum = __fmaf_rn(running_sum, alpha, weight);
        running_max = new_max;
#pragma unroll
        for (int j = 0; j < mg_attn::kPerLane; ++j) {
            const float vv = mg_attn::load16(v_cache, kv_base + lane + j * 32, is_fp16);
            acc[j] = __fmaf_rn(acc[j], alpha, __fmul_rn(weight, vv));
        }
    }

    const float inv_sum = running_sum > 0.0f ? __fdiv_rn(1.0f, running_sum) : 0.0f;
#pragma unroll
    for (int j = 0; j < mg_attn::kPerLane; ++j) {
        const int d = lane + j * 32;
        const float att = __fmul_rn(acc[j], inv_sum);
        const float g = gate ? mg_attn::tf_sigmoid(mg_attn::load16(gate, q_base + d, is_fp16)) : 1.0f;
        out[q_base + d] = mg_attn::store16(__fmul_rn(att, g), is_fp16);
    }
}

// 16-way group-shared GQA Split-KV (16 Q heads share 1 uint4 SMEM KV tile; splits==1 fuses gate+out directly).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_gqa_decode_splitkv(const uint16_t* q, const uint16_t* k_cache,
                         const uint16_t* v_cache, const uint16_t* gate,
                         uint16_t* __restrict__ out, const int64_t* positions,
                         float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
                         int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
                         int splits, float sm_scale, int is_fp16) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    __shared__ uint16_t s_k[16][mg_attn::kHeadDim];
    __shared__ uint16_t s_v[16][mg_attn::kHeadDim];

    const int group = q_heads / kv_heads;
    const int sub_groups = (group + 15) >> 4;
    const int bx = static_cast<int>(blockIdx.x);
    const int kv_head = bx / sub_groups;
    const int sg = bx % sub_groups;
    const int split_id = static_cast<int>(blockIdx.y);
    const int64_t row = blockIdx.z;
    if (kv_head >= kv_heads || split_id >= splits) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ql0 = sg * 16 + warp;
    const int ql1 = ql0 + 8;
    const bool has0 = ql0 < group;
    const bool has1 = ql1 < group;
    const int qh0 = kv_head * group + ql0;
    const int qh1 = kv_head * group + ql1;

    const int64_t pos = positions[row];
    const bool bad_pos = (pos < 0) || (ring_window > 0 && kv_slots <= 0);
    const int64_t start = (!bad_pos && ring_window > 0 && pos >= static_cast<int64_t>(ring_window))
                              ? (pos - static_cast<int64_t>(ring_window) + 1)
                              : 0;
    const int64_t total_len = bad_pos ? 0 : (pos - start + 1);
    const int64_t chunk = (total_len + splits - 1) / splits;
    const int64_t t0 = start + static_cast<int64_t>(split_id) * chunk;
    const int64_t t1 = bad_pos ? t0 : min(pos + 1, t0 + chunk);

    if (t0 >= t1) {
        if (splits == 1) {
            if (has0) {
                const int64_t qb = (row * static_cast<int64_t>(q_heads) + qh0) * mg_attn::kHeadDim + lane * 4;
                for (int j = 0; j < 4; ++j) out[qb + j] = mg_attn::store16(0.0f, is_fp16);
            }
            if (has1) {
                const int64_t qb = (row * static_cast<int64_t>(q_heads) + qh1) * mg_attn::kHeadDim + lane * 4;
                for (int j = 0; j < 4; ++j) out[qb + j] = mg_attn::store16(0.0f, is_fp16);
            }
        } else if (lane == 0) {
            if (has0) {
                const int64_t s0 = (row * static_cast<int64_t>(q_heads) + qh0) * splits + split_id;
                part_m[s0] = -INFINITY;
                part_l[s0] = 0.0f;
            }
            if (has1) {
                const int64_t s1 = (row * static_cast<int64_t>(q_heads) + qh1) * splits + split_id;
                part_m[s1] = -INFINITY;
                part_l[s1] = 0.0f;
            }
        }
        return;
    }

    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t qb0 = (row * static_cast<int64_t>(q_heads) + qh0) * mg_attn::kHeadDim + lane * 4;
    const int64_t qb1 = (row * static_cast<int64_t>(q_heads) + qh1) * mg_attn::kHeadDim + lane * 4;
    if (has0) mg_attn::unpack4(*reinterpret_cast<const uint2*>(q + qb0), q0, is_fp16);
    if (has1) mg_attn::unpack4(*reinterpret_cast<const uint2*>(q + qb1), q1, is_fp16);

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const int64_t kv_row_stride = static_cast<int64_t>(kv_heads) * mg_attn::kHeadDim;
    const int64_t kv_head_off = static_cast<int64_t>(kv_head) * mg_attn::kHeadDim;
    const int load_ti = threadIdx.x >> 4;
    const int load_vi = threadIdx.x & 15;

    for (int64_t t_base = t0; t_base < t1; t_base += 16) {
        const int tile_len = (t1 - t_base < 16) ? static_cast<int>(t1 - t_base) : 16;
        if (load_ti < tile_len) {
            const int64_t t = t_base + load_ti;
            const int64_t slot = ring_window > 0 ? (t % kv_slots) : t;
            const int64_t kv_base = slot * kv_row_stride + kv_head_off + load_vi * 8;
            *reinterpret_cast<uint4*>(&s_k[load_ti][load_vi * 8]) =
                *reinterpret_cast<const uint4*>(k_cache + kv_base);
            *reinterpret_cast<uint4*>(&s_v[load_ti][load_vi * 8]) =
                *reinterpret_cast<const uint4*>(v_cache + kv_base);
        }
        __syncthreads();

        for (int ti = 0; ti < tile_len; ++ti) {
            float kv[4], vv[4];
            mg_attn::unpack4(*reinterpret_cast<const uint2*>(&s_k[ti][lane * 4]), kv, is_fp16);
            mg_attn::unpack4(*reinterpret_cast<const uint2*>(&s_v[ti][lane * 4]), vv, is_fp16);
            if (has0) {
                float dot = __fmaf_rn(q0[0], kv[0], __fmaf_rn(q0[1], kv[1], __fmaf_rn(q0[2], kv[2], __fmul_rn(q0[3], kv[3]))));
                const float sc = __fmul_rn(mg_attn::warp_sum(dot), sm_scale);
                const float nm = fmaxf(m0, sc);
                const float al = l0 > 0.0f ? mg_attn::tf_exp(__fsub_rn(m0, nm)) : 0.0f;
                const float wt = mg_attn::tf_exp(__fsub_rn(sc, nm));
                l0 = __fmaf_rn(l0, al, wt);
                m0 = nm;
#pragma unroll
                for (int j = 0; j < 4; ++j) acc0[j] = __fmaf_rn(acc0[j], al, __fmul_rn(wt, vv[j]));
            }
            if (has1) {
                float dot = __fmaf_rn(q1[0], kv[0], __fmaf_rn(q1[1], kv[1], __fmaf_rn(q1[2], kv[2], __fmul_rn(q1[3], kv[3]))));
                const float sc = __fmul_rn(mg_attn::warp_sum(dot), sm_scale);
                const float nm = fmaxf(m1, sc);
                const float al = l1 > 0.0f ? mg_attn::tf_exp(__fsub_rn(m1, nm)) : 0.0f;
                const float wt = mg_attn::tf_exp(__fsub_rn(sc, nm));
                l1 = __fmaf_rn(l1, al, wt);
                m1 = nm;
#pragma unroll
                for (int j = 0; j < 4; ++j) acc1[j] = __fmaf_rn(acc1[j], al, __fmul_rn(wt, vv[j]));
            }
        }
        __syncthreads();
    }

    if (splits == 1) {
        if (has0) {
            const float inv = l0 > 0.0f ? __fdiv_rn(1.0f, l0) : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = gate ? mg_attn::tf_sigmoid(mg_attn::load16(gate, qb0 + j, is_fp16)) : 1.0f;
                out[qb0 + j] = mg_attn::store16(__fmul_rn(__fmul_rn(acc0[j], inv), g), is_fp16);
            }
        }
        if (has1) {
            const float inv = l1 > 0.0f ? __fdiv_rn(1.0f, l1) : 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = gate ? mg_attn::tf_sigmoid(mg_attn::load16(gate, qb1 + j, is_fp16)) : 1.0f;
                out[qb1 + j] = mg_attn::store16(__fmul_rn(__fmul_rn(acc1[j], inv), g), is_fp16);
            }
        }
        return;
    }

    if (has0) {
        const int64_t s0 = (row * static_cast<int64_t>(q_heads) + qh0) * splits + split_id;
        if (lane == 0) {
            part_m[s0] = m0;
            part_l[s0] = l0;
        }
        *reinterpret_cast<float4*>(part_o + s0 * mg_attn::kHeadDim + lane * 4) =
            make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
    }
    if (has1) {
        const int64_t s1 = (row * static_cast<int64_t>(q_heads) + qh1) * splits + split_id;
        if (lane == 0) {
            part_m[s1] = m1;
            part_l[s1] = l1;
        }
        *reinterpret_cast<float4*>(part_o + s1 * mg_attn::kHeadDim + lane * 4) =
            make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
    }
}

// Deterministic Split-KV merge in ascending split order + fused sigmoid attention output gate.
extern "C" __global__ void __launch_bounds__(128)
tf_mg_gqa_reduce_gated(const float* part_o, const float* part_m,
                       const float* part_l, const uint16_t* gate,
                       uint16_t* __restrict__ out, int q_heads, int splits, int is_fp16) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int q_head = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + warp_in_block;
    const int64_t row = blockIdx.y;
    if (q_head >= q_heads) return;

    const int64_t base_slot = (row * static_cast<int64_t>(q_heads) + q_head) * splits;
    float peak = -INFINITY;
    for (int s = 0; s < splits; ++s) peak = fmaxf(peak, part_m[base_slot + s]);
    float denom = 0.0f;
    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (isfinite(peak)) {
        for (int s = 0; s < splits; ++s) {
            const float l = part_l[base_slot + s];
            const float m = part_m[base_slot + s];
            if (l <= 0.0f || !isfinite(m)) continue;
            const float w = mg_attn::tf_exp(__fsub_rn(m, peak));
            denom = __fmaf_rn(w, l, denom);
            const float4 po = *reinterpret_cast<const float4*>(part_o + (base_slot + s) * mg_attn::kHeadDim + lane * 4);
            tot[0] = __fmaf_rn(w, po.x, tot[0]);
            tot[1] = __fmaf_rn(w, po.y, tot[1]);
            tot[2] = __fmaf_rn(w, po.z, tot[2]);
            tot[3] = __fmaf_rn(w, po.w, tot[3]);
        }
    }

    const float inv_sum = denom > 0.0f ? __fdiv_rn(1.0f, denom) : 0.0f;
    const int64_t q_base = (row * static_cast<int64_t>(q_heads) + q_head) * mg_attn::kHeadDim + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float att = __fmul_rn(tot[j], inv_sum);
        const float g = gate ? mg_attn::tf_sigmoid(mg_attn::load16(gate, q_base + j, is_fp16)) : 1.0f;
        out[q_base + j] = mg_attn::store16(__fmul_rn(att, g), is_fp16);
    }
}

// 4-Q-row x 8-Q-head tiled causal/sliding FlashAttention prefill (32 Q vectors share each 16-row uint4 KV tile).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_gqa_prefill_flash(const uint16_t* q, const uint16_t* k_cache,
                        const uint16_t* v_cache, const uint16_t* gate,
                        uint16_t* __restrict__ out, const int64_t* positions,
                        int rows, int q_heads, int kv_heads, int64_t kv_slots, int ring_window,
                        float sm_scale, int is_fp16) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    __shared__ uint16_t s_k[16][mg_attn::kHeadDim];
    __shared__ uint16_t s_v[16][mg_attn::kHeadDim];

    const int group = q_heads / kv_heads;
    const int sub_groups = (group + 7) >> 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int kv_head = bx / sub_groups;
    const int sg = bx % sub_groups;
    const int r0 = static_cast<int>(blockIdx.y) * 4;
    if (kv_head >= kv_heads || r0 >= rows) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_local = sg * 8 + warp;
    const bool has_h = q_local < group;
    const int qh = kv_head * group + q_local;

    int64_t pos[4];
    int64_t lo[4];
    int64_t t_min = (1LL << 60);
    int64_t t_max = -1;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r = r0 + ri;
        if (r < rows) {
            const int64_t p = positions[r];
            pos[ri] = p;
            if (p >= 0 && !(ring_window > 0 && kv_slots <= 0)) {
                const int64_t st = (ring_window > 0 && p >= static_cast<int64_t>(ring_window))
                                       ? (p - static_cast<int64_t>(ring_window) + 1)
                                       : 0;
                lo[ri] = st;
                if (st < t_min) t_min = st;
                if (p > t_max) t_max = p;
            } else {
                pos[ri] = -1;
                lo[ri] = 0;
            }
        } else {
            pos[ri] = -1;
            lo[ri] = 0;
        }
    }

    float qv[4][4];
    float acc[4][4];
    float rm[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float rl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        acc[ri][0] = 0.0f; acc[ri][1] = 0.0f; acc[ri][2] = 0.0f; acc[ri][3] = 0.0f;
        if (has_h && pos[ri] >= 0) {
            const int64_t qb = (static_cast<int64_t>(r0 + ri) * q_heads + qh) * mg_attn::kHeadDim + lane * 4;
            mg_attn::unpack4(*reinterpret_cast<const uint2*>(q + qb), qv[ri], is_fp16);
        } else {
            qv[ri][0] = 0.0f; qv[ri][1] = 0.0f; qv[ri][2] = 0.0f; qv[ri][3] = 0.0f;
        }
    }

    const int64_t kv_row_stride = static_cast<int64_t>(kv_heads) * mg_attn::kHeadDim;
    const int64_t kv_head_off = static_cast<int64_t>(kv_head) * mg_attn::kHeadDim;
    const int load_ti = threadIdx.x >> 4;
    const int load_vi = threadIdx.x & 15;

    for (int64_t t_base = t_min; t_base <= t_max; t_base += 16) {
        const int tile_len = (t_max + 1 - t_base < 16) ? static_cast<int>(t_max + 1 - t_base) : 16;
        if (load_ti < tile_len) {
            const int64_t t = t_base + load_ti;
            const int64_t slot = ring_window > 0 ? (t % kv_slots) : t;
            const int64_t kv_base = slot * kv_row_stride + kv_head_off + load_vi * 8;
            *reinterpret_cast<uint4*>(&s_k[load_ti][load_vi * 8]) =
                *reinterpret_cast<const uint4*>(k_cache + kv_base);
            *reinterpret_cast<uint4*>(&s_v[load_ti][load_vi * 8]) =
                *reinterpret_cast<const uint4*>(v_cache + kv_base);
        }
        __syncthreads();

        if (has_h) {
            for (int ti = 0; ti < tile_len; ++ti) {
                const int64_t t = t_base + ti;
                float kv[4], vv[4];
                mg_attn::unpack4(*reinterpret_cast<const uint2*>(&s_k[ti][lane * 4]), kv, is_fp16);
                mg_attn::unpack4(*reinterpret_cast<const uint2*>(&s_v[ti][lane * 4]), vv, is_fp16);
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    if (t < lo[ri] || t > pos[ri]) continue;
                    const float dot = __fmaf_rn(qv[ri][0], kv[0], __fmaf_rn(qv[ri][1], kv[1],
                                      __fmaf_rn(qv[ri][2], kv[2], __fmul_rn(qv[ri][3], kv[3]))));
                    const float sc = __fmul_rn(mg_attn::warp_sum(dot), sm_scale);
                    const float nm = fmaxf(rm[ri], sc);
                    const float al = rl[ri] > 0.0f ? mg_attn::tf_exp(__fsub_rn(rm[ri], nm)) : 0.0f;
                    const float wt = mg_attn::tf_exp(__fsub_rn(sc, nm));
                    rl[ri] = __fmaf_rn(rl[ri], al, wt);
                    rm[ri] = nm;
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[ri][j] = __fmaf_rn(acc[ri][j], al, __fmul_rn(wt, vv[j]));
                }
            }
        }
        __syncthreads();
    }

    if (!has_h) return;
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int r = r0 + ri;
        if (r >= rows) continue;
        const int64_t qb = (static_cast<int64_t>(r) * q_heads + qh) * mg_attn::kHeadDim + lane * 4;
        const float inv = rl[ri] > 0.0f ? __fdiv_rn(1.0f, rl[ri]) : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g = gate ? mg_attn::tf_sigmoid(mg_attn::load16(gate, qb + j, is_fp16)) : 1.0f;
            out[qb + j] = mg_attn::store16(__fmul_rn(__fmul_rn(acc[ri][j], inv), g), is_fp16);
        }
    }
}

#include "muse_glimmer/attn_mma.cuh"
#include "muse_glimmer/attn_prefill_sm121.cuh"
