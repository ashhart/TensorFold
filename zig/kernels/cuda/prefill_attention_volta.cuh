// Volta (sm_70) causal head-major prompt attention on mma.m8n8k4 (D = 256, 32 rows/block, chunk-invariant).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "common/volta_mma.cuh"

namespace tf_prefill_volta {

using namespace tf_volta;

constexpr int D = 256;
constexpr int TK = 32;
constexpr int PSTRIDE = 36;

__device__ __forceinline__ int swz32(int d, int ck) {
    return d * 8 + (ck ^ (d & 7));
}

__device__ __forceinline__ float fmax_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

// Causal head-major prompt attention: 8 warps (256 threads), HPC = 2 heads, 32 rows/block (64 query lines).
template <bool HPAGED, bool P256, bool IDS>
__device__ __forceinline__ void hpattn_volta(
        const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
        const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK,
        int G, float scale, int CAP, const int* __restrict__ PT, long long PS, int PTOK, int PN) {
    constexpr int HPC = 2;
    constexpr int RB = 32;  // 4 warps/head * 8 rows/warp = 32 rows/block
    extern __shared__ uint4 smem[];
    __shared__ __align__(16) __half Pbuf[64][PSTRIDE];
    __shared__ float q_scale[64];
    __shared__ float k_scale[TK];
    __shared__ float v_scale[TK];
    __shared__ const __nv_bfloat16* v_nf_ptr[TK];

    uint4* qs = smem;                                       // 64 * 32 uint4 = 32768 B
    uint4* ks = smem + 2048;                                // 32 * 32 uint4 = 16384 B
    __half* vt = reinterpret_cast<__half*>(smem + 3072);    // 256 * 32 half = 16384 B
    const uint2* vt2 = reinterpret_cast<const uint2*>(vt);
    int* ids = reinterpret_cast<int*>(smem + 4096);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3;
    const int idx = (lane & 3) + 4 * (lane >= 16);
    const int row0_lane = (lane & 1) + 4 * (lane >= 16);
    const int groups = G / HPC;
    const int hk = blockIdx.y / groups;
    const int hg = blockIdx.y % groups;
    const int row0 = blockIdx.x * RB;
    const int last = min(row0 + RB, W) - 1;
    if (row0 >= W) return;

    if constexpr (IDS) {
        for (int i = tid; i < PN; i += 256) ids[i] = PT[i];
        __syncthreads();
    }

    // Load 64 query lines: warp w owns 8 rows for head = hk*G + hg*HPC + (w % HPC), wrow = row0 + (w / HPC) * 8.
    for (int qr = warp; qr < 64; qr += 8) {
        const int w = qr >> 3;
        const int r = qr & 7;
        const int row = row0 + (w / HPC) * 8 + r;
        const int hd = hk * G + hg * HPC + (w % HPC);
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        float amax = 0.0f;
        if (row < W) {
            raw = *reinterpret_cast<const uint4*>(q + (static_cast<int64_t>(row) * H + hd) * D + lane * 8);
            const uint32_t w4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                amax = fmaxf(amax, fabsf(bf2f(static_cast<uint16_t>(w4[j] & 0xFFFFu))));
                amax = fmaxf(amax, fabsf(bf2f(static_cast<uint16_t>(w4[j] >> 16))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const int e = row_exponent(amax);
        qs[swz256(qr, lane)] = make_uint4(
            bf2_to_h2_scaled(raw.x, -e), bf2_to_h2_scaled(raw.y, -e),
            bf2_to_h2_scaled(raw.z, -e), bf2_to_h2_scaled(raw.w, -e));
        if (lane == 0) q_scale[qr] = ldexpf(1.0f, e);
    }
    __syncthreads();

    const int head = hk * G + hg * HPC + (warp % HPC);
    const int wrow = row0 + (warp / HPC) * 8;
    const int qbase = warp * 8;
    const int r0 = wrow + row0_lane;
    const int r1 = r0 + 2;
    const int pos0 = p0 + r0;
    const int pos1 = p0 + r1;
    const bool act0 = r0 < W;
    const bool act1 = r1 < W;
    const int limit = p0 + last + 1;
    const int tiles = (limit + TK - 1) / TK;

    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float o[8][8];
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[t][i] = 0.0f;

    const float qsc[2] = {q_scale[qbase + row0_lane], q_scale[qbase + row0_lane + 2]};
    const int qr = qbase + idx;
    const int kr = 8 * qp + idx;

    for (int ti = 0; ti < tiles; ++ti) {
        const int t0 = ti * TK;
        for (int t = warp; t < TK; t += 8) {
            const int key = t0 + t;
            uint4 raw_k = make_uint4(0u, 0u, 0u, 0u);
            uint4 raw_v = make_uint4(0u, 0u, 0u, 0u);
            const __nv_bfloat16* vp = nullptr;
            float amax_k = 0.0f, amax_v = 0.0f;
            bool lane_nf = false;
            if (key < limit) {
                int64_t off = 0;
                if constexpr (P256) {
                    const int pg = key / 256;
                    off = static_cast<int64_t>(IDS ? ids[pg] : PT[pg]) * PS +
                          (static_cast<int64_t>(hk) * 256 + (key & 255)) * D;
                } else if constexpr (HPAGED) {
                    if (PT != nullptr) {
                        off = static_cast<int64_t>(PT[key / PTOK]) * PS +
                              (static_cast<int64_t>(hk) * PTOK + key % PTOK) * D;
                    } else {
                        off = (static_cast<int64_t>(hk) * CAP + key) * D;
                    }
                } else {
                    off = (static_cast<int64_t>(hk) * CAP + key) * D;
                }
                vp = vc + off;
                raw_k = *reinterpret_cast<const uint4*>(kc + off + lane * 8);
                raw_v = *reinterpret_cast<const uint4*>(vp + lane * 8);
                const uint32_t wk[4] = {raw_k.x, raw_k.y, raw_k.z, raw_k.w};
                const uint32_t wv[4] = {raw_v.x, raw_v.y, raw_v.z, raw_v.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    amax_k = fmaxf(amax_k, fabsf(bf2f(static_cast<uint16_t>(wk[j] & 0xFFFFu))));
                    amax_k = fmaxf(amax_k, fabsf(bf2f(static_cast<uint16_t>(wk[j] >> 16))));
                    const uint16_t vlo = static_cast<uint16_t>(wv[j] & 0xFFFFu);
                    const uint16_t vhi = static_cast<uint16_t>(wv[j] >> 16);
                    lane_nf = lane_nf || ((vlo & 0x7F80u) == 0x7F80u) || ((vhi & 0x7F80u) == 0x7F80u);
                    amax_v = fmaxf(amax_v, fabsf(bf2f(vlo)));
                    amax_v = fmaxf(amax_v, fabsf(bf2f(vhi)));
                }
            }
            const bool v_nf = __any_sync(0xffffffffu, lane_nf);
#pragma unroll
            for (int off_s = 16; off_s > 0; off_s >>= 1) {
                amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, off_s));
                amax_v = fmaxf(amax_v, __shfl_xor_sync(0xffffffffu, amax_v, off_s));
            }
            const int ek = row_exponent(amax_k);
            const int ev = row_exponent(amax_v);
            ks[swz256(t, lane)] = make_uint4(
                bf2_to_h2_scaled(raw_k.x, -ek), bf2_to_h2_scaled(raw_k.y, -ek),
                bf2_to_h2_scaled(raw_k.z, -ek), bf2_to_h2_scaled(raw_k.w, -ek));
            const uint32_t hv4[4] = {
                v_nf ? 0u : bf2_to_h2_scaled(raw_v.x, -ev), v_nf ? 0u : bf2_to_h2_scaled(raw_v.y, -ev),
                v_nf ? 0u : bf2_to_h2_scaled(raw_v.z, -ev), v_nf ? 0u : bf2_to_h2_scaled(raw_v.w, -ev)};
            const int ck = t >> 2;
            const int sub = t & 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = lane * 8 + j;
                const uint16_t h16 = static_cast<uint16_t>((hv4[j >> 1] >> ((j & 1) * 16)) & 0xFFFFu);
                vt[swz32(d, ck) * 4 + sub] = __ushort_as_half(h16);
            }
            if (lane == 0) {
                k_scale[t] = ldexpf(1.0f, ek);
                v_scale[t] = v_nf ? 0.0f : ldexpf(1.0f, ev);
                v_nf_ptr[t] = v_nf ? vp : nullptr;
            }
        }
        __syncthreads();

        float c[4][8];
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int i = 0; i < 8; ++i) c[k][i] = 0.0f;
#pragma unroll
        for (int c8 = 0; c8 < 32; c8 += 2) {
            const uint4 qa0 = qs[swz256(qr, c8)];
            const uint4 qa1 = qs[swz256(qr, c8 + 1)];
            const uint4 kb0 = ks[swz256(kr, c8)];
            const uint4 kb1 = ks[swz256(kr, c8 + 1)];
            mma884(c[0], qa0.x, qa0.y, kb0.x, kb0.y);
            mma884(c[1], qa0.z, qa0.w, kb0.z, kb0.w);
            mma884(c[2], qa1.x, qa1.y, kb1.x, kb1.y);
            mma884(c[3], qa1.z, qa1.w, kb1.z, kb1.w);
        }
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = (c[0][i] + c[1][i]) + (c[2][i] + c[3][i]);

        const bool act[2] = {act0, act1};
        const int pos[2] = {pos0, pos1};
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = (i >> 1) & 1;
            const int key = 8 * qp + (i & 1) + 2 * ((lane >> 1) & 1) + 4 * (i >> 2);
            const bool ok = act[r] && (t0 + key <= pos[r]);
            s[i] = ok ? s[i] * (qsc[r] * k_scale[key] * scale) : -INFINITY;
            mx[r] = fmax_nan(mx[r], s[i]);
        }
        float alpha[2], sum[2] = {0.0f, 0.0f}, pv_max[2] = {0.0f, 0.0f}, pv_val[8], p_arr[8];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            mx[r] = fmax_nan(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            mx[r] = fmax_nan(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 4));
            mx[r] = fmax_nan(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 8));
            const float nm = fmax_nan(m[r], mx[r]);
            alpha[r] = (!act[r] || mx[r] == -INFINITY) ? 1.0f : (m[r] == -INFINITY ? 0.0f : expf(m[r] - nm));
            if (act[r]) m[r] = nm;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = (i >> 1) & 1;
            const int key = 8 * qp + (i & 1) + 2 * ((lane >> 1) & 1) + 4 * (i >> 2);
            const float p = (!act[r] || s[i] == -INFINITY) ? 0.0f : expf(s[i] - m[r]);
            p_arr[i] = p;
            sum[r] += p;
            pv_val[i] = p * v_scale[key];
            pv_max[r] = fmaxf(pv_max[r], fabsf(pv_val[i]));
        }
        float pv_scale[2];
        int pv_neg_e[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
            sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 4);
            sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 8);
            if (act[r]) l[r] = fmaf(l[r], alpha[r], sum[r]);
            pv_max[r] = fmaxf(pv_max[r], __shfl_xor_sync(0xffffffffu, pv_max[r], 2));
            pv_max[r] = fmaxf(pv_max[r], __shfl_xor_sync(0xffffffffu, pv_max[r], 4));
            pv_max[r] = fmaxf(pv_max[r], __shfl_xor_sync(0xffffffffu, pv_max[r], 8));
            const int e = row_exponent(pv_max[r]);
            pv_neg_e[r] = -e;
            pv_scale[r] = act[r] ? ldexpf(1.0f, e) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = (i >> 1) & 1;
            const int key = 8 * qp + (i & 1) + 2 * ((lane >> 1) & 1) + 4 * (i >> 2);
            Pbuf[qbase + row0_lane + 2 * r][key] = __float2half_rn(ldexpf(pv_val[i], pv_neg_e[r]));
        }
        __syncwarp();
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            float pv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < TK / 4; ++kk) {
                const uint2 a = *reinterpret_cast<const uint2*>(&Pbuf[qbase + idx][4 * kk]);
                const uint2 b = vt2[swz32(8 * (4 * t + qp) + idx, kk)];
                mma884(pv, a.x, a.y, b.x, b.y);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = (i >> 1) & 1;
                if (act[r]) o[t][i] = fmaf(pv[i], pv_scale[r], o[t][i] * alpha[r]);
            }
        }
        // Propagate non-finite V keys only to causally visible active rows without poisoning masked rows.
        const uint32_t nf_mask = __ballot_sync(0xffffffffu, v_nf_ptr[lane] != nullptr);
        if (nf_mask != 0u) {
            for (uint32_t mask = nf_mask; mask; mask &= mask - 1u) {
                const int key = __ffs(static_cast<int>(mask)) - 1;
                const __nv_bfloat16* vp = v_nf_ptr[key];
                const int src_lane = (lane & 17) | ((key >> 3) << 2) | (((key >> 1) & 1) << 1);
                const float my_p0 = (key & 4) ? ((key & 1) ? p_arr[5] : p_arr[4]) : ((key & 1) ? p_arr[1] : p_arr[0]);
                const float my_p1 = (key & 4) ? ((key & 1) ? p_arr[7] : p_arr[6]) : ((key & 1) ? p_arr[3] : p_arr[2]);
                const float pk[2] = {__shfl_sync(0xffffffffu, my_p0, src_lane), __shfl_sync(0xffffffffu, my_p1, src_lane)};
                const bool okk[2] = {act[0] && (t0 + key <= pos[0]), act[1] && (t0 + key <= pos[1])};
                if (okk[0] || okk[1]) {
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int r = (i >> 1) & 1;
                            if (okk[r]) {
                                const int d = 8 * (4 * t + qp) + (i & 1) + 2 * ((lane >> 1) & 1) + 4 * (i >> 2);
                                o[t][i] = fmaf(pk[r], bf2f(vp[d]), o[t][i]);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Write normalized outputs (o / l) rounded once to BF16.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = (i >> 1) & 1;
        const int row = wrow + row0_lane + 2 * r;
        if (row >= W) continue;
        const float denom = l[r];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int d = 8 * (4 * t + qp) + (i & 1) + 2 * ((lane >> 1) & 1) + 4 * (i >> 2);
            out[(static_cast<int64_t>(row) * H + head) * D + d] = __float2bfloat16_rn(o[t][i] / denom);
        }
    }
}

}  // namespace tf_prefill_volta
