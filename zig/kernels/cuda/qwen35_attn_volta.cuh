// Volta (sm_70) decode/tree attention chunks on mma.m8n8k4 with per-row/key power-of-two BF16->FP16 scaling.
#pragma once

#include "common/volta_mma.cuh"
#include "qwen35.cuh"
#include "qwen35_page_run.h"

namespace tf_q35_volta {

using namespace tf_q35;
using namespace tf_volta;

constexpr int TK = 32;
constexpr int GROUP_LEN = 8192;
constexpr int PSTRIDE = 36;

__device__ __forceinline__ int swz32(int d, int ck) {
    return d * 8 + (ck ^ (d & 7));
}

__device__ __forceinline__ float fmax_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

// Cooperatively load a 32-key tile of K and V using `WARPS` warps (one warp per key row at a time).
template <int WARPS, typename KeyPtr>
__device__ __forceinline__ void load_kv_tile(uint4* __restrict__ ks, __half* __restrict__ vt,
                                             float* __restrict__ k_scale, float* __restrict__ v_scale,
                                             const __nv_bfloat16** __restrict__ v_nf_ptr,
                                             int t0, KeyPtr ptr_of) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int t = warp; t < TK; t += WARPS) {
        const __nv_bfloat16* kp = nullptr;
        const __nv_bfloat16* vp = nullptr;
        ptr_of(t0 + t, kp, vp);
        uint4 raw_k = make_uint4(0u, 0u, 0u, 0u);
        uint4 raw_v = make_uint4(0u, 0u, 0u, 0u);
        float amax_k = 0.0f, amax_v = 0.0f;
        bool lane_nf = false;
        if (kp != nullptr) {
            raw_k = *reinterpret_cast<const uint4*>(kp + lane * 8);
            raw_v = *reinterpret_cast<const uint4*>(vp + lane * 8);
            const uint32_t wk[4] = {raw_k.x, raw_k.y, raw_k.z, raw_k.w};
            const uint32_t wv[4] = {raw_v.x, raw_v.y, raw_v.z, raw_v.w};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                amax_k = fmaxf(amax_k, fabsf(bf2f(static_cast<uint16_t>(wk[h] & 0xFFFFu))));
                amax_k = fmaxf(amax_k, fabsf(bf2f(static_cast<uint16_t>(wk[h] >> 16))));
                const uint16_t vlo = static_cast<uint16_t>(wv[h] & 0xFFFFu);
                const uint16_t vhi = static_cast<uint16_t>(wv[h] >> 16);
                lane_nf = lane_nf || ((vlo & 0x7F80u) == 0x7F80u) || ((vhi & 0x7F80u) == 0x7F80u);
                amax_v = fmaxf(amax_v, fabsf(bf2f(vlo)));
                amax_v = fmaxf(amax_v, fabsf(bf2f(vhi)));
            }
        }
        const bool v_nf = __any_sync(0xffffffffu, lane_nf);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax_k = fmaxf(amax_k, __shfl_xor_sync(0xffffffffu, amax_k, o));
            amax_v = fmaxf(amax_v, __shfl_xor_sync(0xffffffffu, amax_v, o));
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
}

// Per-warp online attention state over 8 query lines on mma.m8n8k4 (HD = 256, KT = 32).
struct WarpState {
    float m[2];
    float l[2];
    float o[8][8];

    __device__ __forceinline__ void init() {
        m[0] = m[1] = -INFINITY;
        l[0] = l[1] = 0.0f;
#pragma unroll
        for (int t = 0; t < 8; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[t][i] = 0.0f;
    }

    template <typename KeyOk>
    __device__ __forceinline__ void step(int qbase, const uint4* __restrict__ qs, const uint4* __restrict__ ks,
                                         const uint2* __restrict__ vt2, __half (*P)[PSTRIDE],
                                         const float* __restrict__ q_scale, const float* __restrict__ k_scale,
                                         const float* __restrict__ v_scale,
                                         const __nv_bfloat16* const* __restrict__ v_nf_ptr, float scale,
                                         bool active0, bool active1, KeyOk key_ok) {
        const int lane = threadIdx.x & 31;
        const int qp = (lane >> 2) & 3;
        const int idx = (lane & 3) + 4 * (lane >= 16);
        const int row0 = (lane & 1) + 4 * (lane >= 16);
        const int qr = qbase + idx;
        const int kr = 8 * qp + idx;

        float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float c1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int c8 = 0; c8 < 32; ++c8) {
            const uint4 qa = qs[swz256(qr, c8)];
            const uint4 kb = ks[swz256(kr, c8)];
            mma884(c0, qa.x, qa.y, kb.x, kb.y);
            mma884(c1, qa.z, qa.w, kb.z, kb.w);
        }
        float s[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] = c0[i] + c1[i];

        const bool act[2] = {active0, active1};
        const float qsc[2] = {q_scale[qbase + row0], q_scale[qbase + row0 + 2]};
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = (i >> 1) & 1;
            const int key = 8 * qp + (i & 1) + 2 * ((lane >> 1) & 1) + 4 * (i >> 2);
            const bool ok = act[r] && key_ok(qbase + row0 + 2 * r, key);
            s[i] = ok ? s[i] * (qsc[r] * k_scale[key] * scale) : -INFINITY;
            mx[r] = fmax_nan(mx[r], s[i]);
        }

        float alpha[2];
        float sum[2] = {0.0f, 0.0f};
        float pv_max[2] = {0.0f, 0.0f};
        float pv_val[8], p_arr[8];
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
            P[qbase + row0 + 2 * r][key] = __float2half_rn(ldexpf(pv_val[i], pv_neg_e[r]));
        }
        __syncwarp();
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            float pv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int kk = 0; kk < TK / 4; ++kk) {
                const uint2 a = *reinterpret_cast<const uint2*>(&P[qbase + idx][4 * kk]);
                const uint2 b = vt2[swz32(8 * (4 * t + qp) + idx, kk)];
                mma884(pv, a.x, a.y, b.x, b.y);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = (i >> 1) & 1;
                if (act[r]) o[t][i] = fmaf(pv[i], pv_scale[r], o[t][i] * alpha[r]);
            }
        }
        const uint32_t nf_mask = __ballot_sync(0xffffffffu, v_nf_ptr[lane] != nullptr);
        if (nf_mask != 0u) {
            for (uint32_t mask = nf_mask; mask; mask &= mask - 1u) {
                const int key = __ffs(static_cast<int>(mask)) - 1;
                const __nv_bfloat16* vp = v_nf_ptr[key];
                const int src_lane = (lane & 17) | ((key >> 3) << 2) | (((key >> 1) & 1) << 1);
                const float my_p0 = (key & 4) ? ((key & 1) ? p_arr[5] : p_arr[4]) : ((key & 1) ? p_arr[1] : p_arr[0]);
                const float my_p1 = (key & 4) ? ((key & 1) ? p_arr[7] : p_arr[6]) : ((key & 1) ? p_arr[3] : p_arr[2]);
                const float pk[2] = {__shfl_sync(0xffffffffu, my_p0, src_lane), __shfl_sync(0xffffffffu, my_p1, src_lane)};
                const bool okk[2] = {act[0] && key_ok(qbase + row0, key), act[1] && key_ok(qbase + row0 + 2, key)};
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
        __syncwarp();
    }

    template <typename SlotOf>
    __device__ __forceinline__ void store(int qbase, float* __restrict__ PM, float* __restrict__ PL,
                                          float* __restrict__ PO, SlotOf slot_of) const {
        const int lane = threadIdx.x & 31;
        const int qp = (lane >> 2) & 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = (lane & 1) + 2 * ((i >> 1) & 1) + 4 * (lane >= 16);
            const long long slot = slot_of(qbase + r);
            if (slot < 0) continue;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int d = 8 * (4 * t + qp) + (i & 1) + 2 * ((lane >> 1) & 1) + 4 * (i >> 2);
                PO[slot * HD + d] = o[t][i];
            }
            if (qp == 0 && ((lane >> 1) & 1) == 0 && (i & 5) == 0) {
                PM[slot] = m[(i >> 1) & 1];
                PL[slot] = l[(i >> 1) & 1];
            }
        }
    }
};

template <bool PAGED>
__device__ __forceinline__ void kv_ptrs(const Seg& sg, int layer, int kvh, int h, int pos,
                                        const __nv_bfloat16*& kp, const __nv_bfloat16*& vp) {
    const __nv_bfloat16* kv = reinterpret_cast<const __nv_bfloat16*>(sg.kv);
    if constexpr (!PAGED) {
        const size_t kbase = ((size_t)layer * 2 * kvh + h) * sg.cap * HD;
        const size_t vbase = (((size_t)layer * 2 + 1) * kvh + h) * sg.cap * HD;
        kp = kv + kbase + static_cast<size_t>(pos) * HD;
        vp = kv + vbase + static_cast<size_t>(pos) * HD;
    } else {
        kp = kv + kv_row(sg, kvh, layer, 0, h, pos);
        vp = kv + kv_row(sg, kvh, layer, 1, h, pos);
    }
}

// Short stream (< GROUP_LEN): one block per (row, chunk, kv_head), 128 threads (4 warps; warps 0..1 compute G <= 16).
template <bool PAGED>
__device__ __forceinline__ void attn_one(uint4* smem, Geo geo, const __nv_bfloat16* __restrict__ Q,
                                         const Seg* __restrict__ segs, const int* __restrict__ rowseg,
                                         const Ancestor* __restrict__ rowanc, int layer, const int* __restrict__ P_dev,
                                         float scale, float* __restrict__ PM, float* __restrict__ PL,
                                         float* __restrict__ PO) {
    __shared__ __align__(16) __half Pbuf[16][PSTRIDE];
    __shared__ float q_scale[16];
    __shared__ float k_scale[TK];
    __shared__ float v_scale[TK];
    __shared__ const __nv_bfloat16* v_nf_ptr[TK];

    const int QH = geo.qh, KVH = geo.kvh, G = QH / KVH;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t m = blockIdx.x;
    const int c = blockIdx.y, h = blockIdx.z;
    if (G < 1 || G > 16 || c >= MAXCH || past_rows(P_dev, static_cast<int>(m))) return;
    const Seg sg = segs[rowseg[m]];
    if (sg.len >= GROUP_LEN) return;
    const Ancestor anc = rowanc[m];
    const int keys = sg.len + rows_seen(anc), ck = chunk_keys(keys);
    const int k0 = c * ck, k1 = min(k0 + ck, keys);
    const size_t base = (m * QH + static_cast<size_t>(h) * G) * MAXCH + c;
    if (k0 >= k1) {
        if (tid < G) {
            PM[base + tid * MAXCH] = -INFINITY;
            PL[base + tid * MAXCH] = 0.0f;
        }
        return;
    }

    uint4* qs = smem;
    uint4* ks = smem + 2048;
    __half* vt = reinterpret_cast<__half*>(smem + 3072);
    const uint2* vt2 = reinterpret_cast<const uint2*>(vt);

    // Load up to 16 query lines (4 warps x 4 lines).
    for (int qr = warp; qr < 16; qr += 4) {
        const __nv_bfloat16* qp = qr < G ? (Q + (m * QH + static_cast<size_t>(h) * G + qr) * HD) : nullptr;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        float amax = 0.0f;
        if (qp != nullptr) {
            raw = *reinterpret_cast<const uint4*>(qp + lane * 8);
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

    WarpState ws;
    ws.init();
    const bool compute_warp = warp * 8 < G;
    const int row0 = (lane & 1) + 4 * (lane >= 16);
    const bool act0 = compute_warp && (warp * 8 + row0 < G);
    const bool act1 = compute_warp && (warp * 8 + row0 + 2 < G);

    for (int t0 = k0; t0 < k1; t0 += TK) {
        load_kv_tile<4>(ks, vt, k_scale, v_scale, v_nf_ptr, t0, [&](int t, const __nv_bfloat16*& kp, const __nv_bfloat16*& vp) {
            if (t >= k1) return;
            const int pos = t < sg.len ? t : sg.len + seen_row(anc, t - sg.len);
            kv_ptrs<PAGED>(sg, layer, KVH, h, pos, kp, vp);
        });
        __syncthreads();
        if (compute_warp) {
            ws.step(warp * 8, qs, ks, vt2, Pbuf, q_scale, k_scale, v_scale, v_nf_ptr, scale, act0, act1,
                    [&](int, int key) { return t0 + key < k1; });
        }
        __syncthreads();
    }
    if (compute_warp) {
        ws.store(warp * 8, PM, PL, PO, [&](int qr) -> long long {
            return qr < G ? static_cast<long long>(base + static_cast<size_t>(qr) * MAXCH) : -1LL;
        });
    }
}

// Multi-row decode/verify block: 256 threads (8 warps x 8 query lines = 64 lines), identical per-row arithmetic.
template <bool PAGED>
__device__ __forceinline__ void attn_rows(uint4* smem, Geo geo, const __nv_bfloat16* __restrict__ Q,
                                          const Seg* __restrict__ segs, const int* __restrict__ rowseg,
                                          const Ancestor* __restrict__ rowanc, int layer, const int* __restrict__ P_dev,
                                          float scale, int total, float* __restrict__ PM, float* __restrict__ PL,
                                          float* __restrict__ PO, bool all_rows) {
    __shared__ __align__(16) __half Pbuf[64][PSTRIDE];
    __shared__ float q_scale[64];
    __shared__ float k_scale[TK];
    __shared__ float v_scale[TK];
    __shared__ const __nv_bfloat16* v_nf_ptr[TK];
    __shared__ int r_k0[32], r_k1[32], r_seg[32], r_ck[32];
    __shared__ Ancestor r_anc[32];

    const int QH = geo.qh, KVH = geo.kvh, G = QH / KVH;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int c = blockIdx.y, h = blockIdx.z;
    if (G < 2 || G > 16 || c >= MAXCH) return;
    const int RB = 64 / G, m0 = blockIdx.x * RB;

    if (tid < RB) {
        const int m = m0 + tid;
        r_seg[tid] = -1;
        if (m < total && !past_rows(P_dev, m) && (all_rows || segs[rowseg[m]].len >= GROUP_LEN)) {
            const Seg sg = segs[rowseg[m]];
            const Ancestor anc = rowanc[m];
            const int keys = sg.len + rows_seen(anc), ck = chunk_keys(keys);
            r_seg[tid] = rowseg[m];
            r_ck[tid] = ck;
            r_k0[tid] = c * ck;
            r_k1[tid] = min(c * ck + ck, keys);
            r_anc[tid] = anc;
        }
    }
    __syncthreads();
    bool any = false;
    for (int j = 0; j < RB; ++j) any = any || (r_seg[j] >= 0);
    if (!any) return;

    uint4* qs = smem;
    uint4* ks = smem + 2048;
    __half* vt = reinterpret_cast<__half*>(smem + 3072);
    const uint2* vt2 = reinterpret_cast<const uint2*>(vt);

    // Load up to 64 query lines (8 warps x 8 lines).
    for (int qr = warp; qr < 64; qr += 8) {
        const int j = qr / G, qh = qr % G;
        const __nv_bfloat16* qp = (j < RB && r_seg[j] >= 0)
            ? (Q + (static_cast<size_t>(m0 + j) * QH + static_cast<size_t>(h) * G + qh) * HD)
            : nullptr;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        float amax = 0.0f;
        if (qp != nullptr) {
            raw = *reinterpret_cast<const uint4*>(qp + lane * 8);
            const uint32_t w4[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                amax = fmaxf(amax, fabsf(bf2f(static_cast<uint16_t>(w4[k] & 0xFFFFu))));
                amax = fmaxf(amax, fabsf(bf2f(static_cast<uint16_t>(w4[k] >> 16))));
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

    const int row0 = (lane & 1) + 4 * (lane >= 16);
    const int qbase = warp * 8;
    const int j0 = (qbase + row0) / G;
    const int j1 = (qbase + row0 + 2) / G;

    for (unsigned done = 0;;) {
        int lead = -1;
        for (int j = 0; j < RB; ++j)
            if (r_seg[j] >= 0 && !(done >> j & 1)) { lead = j; break; }
        if (lead < 0) break;
        unsigned cls = 0;
        int kend = 0;
        for (int j = lead; j < RB; ++j) {
            if (r_seg[j] == r_seg[lead] && r_ck[j] == r_ck[lead]) {
                cls |= 1u << j;
                kend = max(kend, r_k1[j]);
            }
        }
        done |= cls;
        const int k0 = r_k0[lead];
        const Seg sg = segs[r_seg[lead]];

        WarpState ws;
        ws.init();
        const bool in0 = j0 < RB && (cls >> j0 & 1);
        const bool in1 = j1 < RB && (cls >> j1 & 1);

        if (k0 < kend) {
            for (int t0 = k0; t0 < kend; t0 += TK) {
                if (t0 + TK <= sg.len) {
                    load_kv_tile<8>(ks, vt, k_scale, v_scale, v_nf_ptr, t0,
                                    [&](int t, const __nv_bfloat16*& kp, const __nv_bfloat16*& vp) {
                                        if (t < kend) kv_ptrs<PAGED>(sg, layer, KVH, h, t, kp, vp);
                                    });
                    __syncthreads();
                    ws.step(qbase, qs, ks, vt2, Pbuf, q_scale, k_scale, v_scale, v_nf_ptr, scale, in0, in1,
                            [&](int qr, int key) { return t0 + key < r_k1[qr / G]; });
                    __syncthreads();
                } else {
                    for (int j = 0; j < RB; ++j) {
                        if (!(cls >> j & 1) || t0 >= r_k1[j]) continue;
                        load_kv_tile<8>(ks, vt, k_scale, v_scale, v_nf_ptr, t0,
                                        [&](int t, const __nv_bfloat16*& kp, const __nv_bfloat16*& vp) {
                                            if (t >= r_k1[j]) return;
                                            const int pos = t < sg.len ? t : sg.len + seen_row(r_anc[j], t - sg.len);
                                            kv_ptrs<PAGED>(sg, layer, KVH, h, pos, kp, vp);
                                        });
                        __syncthreads();
                        ws.step(qbase, qs, ks, vt2, Pbuf, q_scale, k_scale, v_scale, v_nf_ptr, scale,
                                in0 && j0 == j, in1 && j1 == j,
                                [&](int qr, int key) { return (qr / G) == j && t0 + key < r_k1[j]; });
                        __syncthreads();
                    }
                }
            }
        }
        ws.store(qbase, PM, PL, PO, [&](int qr) -> long long {
            const int j = qr / G;
            if (j >= RB || !(cls >> j & 1)) return -1LL;
            const int qh = h * G + qr % G;
            const size_t slot = (static_cast<size_t>(m0 + j) * QH + qh) * MAXCH + c;
            return static_cast<long long>(slot);
        });
    }
}

}  // namespace tf_q35_volta

namespace tf_q35_tc {

using namespace tf_q35;

struct VoltaTileArgs {
    uint4* tiles;
    const void* a;
    const void* b;
    const void* c;
};

template <int N>
struct Bf16Tiles {
    static constexpr bool PAGED = true;
};

template <int N>
struct WholeBf16Tiles {
    static constexpr bool PAGED = false;
};

template <typename Tiles>
__device__ __forceinline__ void attn_one(
        VoltaTileArgs args, Geo geo, const __nv_bfloat16* __restrict__ Q, const Seg* __restrict__ segs,
        const int* __restrict__ rowseg, const Ancestor* __restrict__ rowanc, int layer,
        const int* __restrict__ P, float scale,
        float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO) {
    tf_q35_volta::attn_one<Tiles::PAGED>(args.tiles, geo, Q, segs, rowseg, rowanc, layer, P, scale, PM, PL, PO);
}

template <int WARPS, typename Tiles, bool JOIN = false>
__device__ __forceinline__ void attn_rows(
        VoltaTileArgs args, Geo geo, const __nv_bfloat16* __restrict__ Q, const Seg* __restrict__ segs,
        const int* __restrict__ rowseg, const Ancestor* __restrict__ rowanc, int layer,
        const int* __restrict__ P, float scale, int total,
        float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO, bool all_rows) {
    tf_q35_volta::attn_rows<Tiles::PAGED>(args.tiles, geo, Q, segs, rowseg, rowanc, layer, P, scale, total, PM, PL, PO, all_rows);
}

}  // namespace tf_q35_tc
