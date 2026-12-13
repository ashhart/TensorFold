#pragma once

// Helper bodies for EXL3 W4A8 prefill: LDS f16 load, single-read paired rot_in, fused silu*mul+rot_in, quant_rows.

#include "exl3/exl3_w4a8_common.hpp"

namespace tf {
namespace exl3 {

// Direct LDS 4-half f16 load (never uses global-address-space gl()).
__device__ __forceinline__ void load4_lds_f16(const __half* p, int off, float v[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p + off);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
    v[0] = __low2float(h0);
    v[1] = __high2float(h0);
    v[2] = __low2float(h1);
    v[3] = __high2float(h1);
}

__device__ __forceinline__ void w4a8_had_store4_nt(const float* epi_row, const float sv[4], void* y, int y_kind,
                                                   long long off, int lane) {
    const f32x4 u4 = *reinterpret_cast<const f32x4*>(epi_row + 4 * lane);
    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
    fwht128(v, lane);
    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
    if (y_kind == 2) {
        const uint32_t lo = static_cast<uint32_t>(bf16_bits(o4[0])) | (static_cast<uint32_t>(bf16_bits(o4[1])) << 16);
        const uint32_t hi = static_cast<uint32_t>(bf16_bits(o4[2])) | (static_cast<uint32_t>(bf16_bits(o4[3])) << 16);
        __builtin_nontemporal_store(u32x2{lo, hi}, reinterpret_cast<u32x2*>(static_cast<uint16_t*>(y) + off));
    } else if (y_kind == 1) {
        const h4 o = {
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[0], -65504.f), 65504.f))),
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[1], -65504.f), 65504.f))),
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[2], -65504.f), 65504.f))),
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(o4[3], -65504.f), 65504.f))),
        };
        __builtin_nontemporal_store(__builtin_bit_cast(u32x2, o),
                                    reinterpret_cast<u32x2*>(static_cast<uint16_t*>(y) + off));
    } else {
        store4_out(y, y_kind, off, o4);
    }
}

__device__ __forceinline__ void w4a8_had_store4(const float* epi_row, const float sv[4], void* y, int y_kind,
                                                long long off, int lane) {
    const f32x4 u4 = *reinterpret_cast<const f32x4*>(epi_row + 4 * lane);
    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
    fwht128(v, lane);
    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
    store4_out(y, y_kind, off, o4);
}

// Fast 2-matrix single-x-read rot_in_group helper (count==2, K<=4096) for shared expert gate+up.
__device__ __forceinline__ void rot_quant_pair_8w(const void* x, int x_kind, long long off, const __half* suh0,
                                                  const __half* suh1, int8_t* xq0, int8_t* xq1, float* sc0, float* sm0,
                                                  float* sc1, float* sm1, long long row_idx, int K, int wave, int lane,
                                                  float (&s_max)[2][8], int (&s_sum)[2][8]) {
    const int n_kb = K >> 7;
    float r0[4][4], r1[4][4], m0 = 0.f, m1 = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kb = wave + 8 * p;
        if (kb < n_kb) {
            const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
            float xv[4], s0[4], s1[4];
            load4(x, x_kind, off + col, xv);
            load4_f16(suh0, col, s0);
            load4_f16(suh1, col, s1);
            float v0[4] = {xv[0] * s0[0], xv[1] * s0[1], xv[2] * s0[2], xv[3] * s0[3]};
            float v1[4] = {xv[0] * s1[0], xv[1] * s1[1], xv[2] * s1[2], xv[3] * s1[3]};
            fwht128(v0, lane);
            fwht128(v1, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                r0[p][j] = v0[j] * kHadScale;
                r1[p][j] = v1[j] * kHadScale;
                m0 = fmaxf(m0, fabsf(r0[p][j]));
                m1 = fmaxf(m1, fabsf(r1[p][j]));
            }
        }
    }
    m0 = wave_max_f32(m0);
    m1 = wave_max_f32(m1);
    if (lane == 0) { s_max[0][wave] = m0; s_max[1][wave] = m1; }
    lds_barrier();
    float am0 = s_max[0][0], am1 = s_max[1][0];
#pragma unroll
    for (int w = 1; w < 8; ++w) { am0 = fmaxf(am0, s_max[0][w]); am1 = fmaxf(am1, s_max[1][w]); }
    const float fsc0 = am0 > 0.f ? (am0 * (1.f / 127.f)) : 0.f, inv0 = am0 > 0.f ? (127.f / am0) : 0.f;
    const float fsc1 = am1 > 0.f ? (am1 * (1.f / 127.f)) : 0.f, inv1 = am1 > 0.f ? (127.f / am1) : 0.f;
    int qs0 = 0, qs1 = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kb = wave + 8 * p;
        if (kb < n_kb) {
            const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
            *reinterpret_cast<uint32_t*>(xq0 + off + col) = quant4_i8(r0[p], inv0, qs0);
            *reinterpret_cast<uint32_t*>(xq1 + off + col) = quant4_i8(r1[p], inv1, qs1);
        }
    }
    qs0 = wave_sum_i32(qs0);
    qs1 = wave_sum_i32(qs1);
    if (lane == 0) { s_sum[0][wave] = qs0; s_sum[1][wave] = qs1; }
    lds_barrier();
    if (wave == 0 && lane == 0) {
        int t0 = 0, t1 = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) { t0 += s_sum[0][w]; t1 += s_sum[1][w]; }
        sc0[row_idx] = fsc0; sm0[row_idx] = fsc0 * static_cast<float>(t0);
        sc1[row_idx] = fsc1; sm1[row_idx] = fsc1 * static_cast<float>(t1);
    }
}

// Barrier-free wave-per-row fused silu(gate)*up + suh + fwht128 + int8 quantize (replaces silu_mul + rot_in_group).
__device__ __forceinline__ void silu_rot_in_body(const void* gate, const void* up, int src_kind, const __half* suh,
                                                 int8_t* dst_q, float* dst_scale, float* dst_sum, int rows, int N) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const long long base = static_cast<long long>(row) * N;
    const int chunks = N >> 7;
    float reg[4][4], amax = 0.f;
    if (chunks <= 4) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < chunks) {
                const int col = c * 128 + 4 * lane;
                float gv[4], uv[4], sv[4], v[4];
                load4(gate, src_kind, base + col, gv);
                load4(up, src_kind, base + col, uv);
                load4_f16(suh, col, sv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float act = rounded(rounded(gv[j] / (1.f + expf(-gv[j])), src_kind) * uv[j], src_kind);
                    v[j] = act * sv[j];
                }
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    reg[c][j] = v[j] * kHadScale;
                    amax = fmaxf(amax, fabsf(reg[c][j]));
                }
            }
        }
    } else {
        for (int c = 0; c < chunks; ++c) {
            const int col = c * 128 + 4 * lane;
            float gv[4], uv[4], sv[4], v[4];
            load4(gate, src_kind, base + col, gv);
            load4(up, src_kind, base + col, uv);
            load4_f16(suh, col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float act = rounded(rounded(gv[j] / (1.f + expf(-gv[j])), src_kind) * uv[j], src_kind);
                v[j] = act * sv[j];
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j] * kHadScale));
        }
    }
    amax = wave_max_f32(amax);
    const float scale = amax > 0.f ? (amax * (1.f / 127.f)) : 0.f, inv = amax > 0.f ? (127.f / amax) : 0.f;
    int qsum = 0;
    if (chunks <= 4) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
            if (c < chunks) *reinterpret_cast<uint32_t*>(dst_q + base + c * 128 + 4 * lane) = quant4_i8(reg[c], inv, qsum);
    } else {
        for (int c = 0; c < chunks; ++c) {
            const int col = c * 128 + 4 * lane;
            float gv[4], uv[4], sv[4], v[4];
            load4(gate, src_kind, base + col, gv);
            load4(up, src_kind, base + col, uv);
            load4_f16(suh, col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float act = rounded(rounded(gv[j] / (1.f + expf(-gv[j])), src_kind) * uv[j], src_kind);
                v[j] = act * sv[j];
            }
            fwht128(v, lane);
            float o4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
            *reinterpret_cast<uint32_t*>(dst_q + base + col) = quant4_i8(o4, inv, qsum);
        }
    }
    qsum = wave_sum_i32(qsum);
    if (lane == 0) { dst_scale[row] = scale; dst_sum[row] = scale * static_cast<float>(qsum); }
}

// Fast barrier-free wave-per-row bf16 -> per-row int8 quantization (for MoE xd_bf16[pairs, N] -> xd_q).
__device__ __forceinline__ void quant_rows_body(const void* src, int src_kind, int8_t* dst_q, float* dst_scale,
                                                float* dst_sum, int rows, int N) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const long long base = static_cast<long long>(row) * N;
    const int chunks = N >> 7;
    float reg[4][4], amax = 0.f;
    if (chunks <= 4) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < chunks) {
                load4(src, src_kind, base + c * 128 + 4 * lane, reg[c]);
#pragma unroll
                for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(reg[c][j]));
            }
        }
    } else {
        for (int c = 0; c < chunks; ++c) {
            float v[4];
            load4(src, src_kind, base + c * 128 + 4 * lane, v);
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j]));
        }
    }
    amax = wave_max_f32(amax);
    const float scale = amax > 0.f ? (amax * (1.f / 127.f)) : 0.f, inv = amax > 0.f ? (127.f / amax) : 0.f;
    int qsum = 0;
    if (chunks <= 4) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
            if (c < chunks) *reinterpret_cast<uint32_t*>(dst_q + base + c * 128 + 4 * lane) = quant4_i8(reg[c], inv, qsum);
    } else {
        for (int c = 0; c < chunks; ++c) {
            float v[4];
            load4(src, src_kind, base + c * 128 + 4 * lane, v);
            *reinterpret_cast<uint32_t*>(dst_q + base + c * 128 + 4 * lane) = quant4_i8(v, inv, qsum);
        }
    }
    qsum = wave_sum_i32(qsum);
    if (lane == 0) { dst_scale[row] = scale; dst_sum[row] = scale * static_cast<float>(qsum); }
}

// DPP-parallel prefix scan + balanced item emission for 3-pass MoE route (bit-exact with tf_exl3_moe_route).
__device__ __forceinline__ void route_scan_body(int* seg_cnt, int experts, int tile, int* items,
                                                int* item_count, int max_items, int* sh) {
    __shared__ int s_wpo[8], s_wio[8];
    int *ecnt = sh, *eoff = sh + experts, *eitm = sh + 2 * experts;
    const int t = threadIdx.x, wave = t >> 5, lane = t & 31;
    for (int e = t; e < experts; e += 256) {
        int sum = 0;
        for (int s = 0; s < kW8RouteSegs; s += 4) {
            const int v0 = seg_cnt[(s + 0) * experts + e];
            const int v1 = seg_cnt[(s + 1) * experts + e];
            const int v2 = seg_cnt[(s + 2) * experts + e];
            const int v3 = seg_cnt[(s + 3) * experts + e];
            seg_cnt[(s + 0) * experts + e] = sum; sum += v0;
            seg_cnt[(s + 1) * experts + e] = sum; sum += v1;
            seg_cnt[(s + 2) * experts + e] = sum; sum += v2;
            seg_cnt[(s + 3) * experts + e] = sum; sum += v3;
        }
        ecnt[e] = sum;
        eitm[e] = (sum + tile - 1) / tile;
    }
    lds_barrier();
    int po_carry = 0, io_carry = 0;
    for (int b = 0; b < experts; b += 256) {
        const int e = b + t;
        const int vc = (e < experts) ? ecnt[e] : 0;
        const int vi = (e < experts) ? eitm[e] : 0;
        const int sc = wave_incl_scan_i32(vc, lane);
        const int si = wave_incl_scan_i32(vi, lane);
        if (lane == 31) { s_wpo[wave] = sc; s_wio[wave] = si; }
        lds_barrier();
        int bpo = 0, tpo = 0, bio = 0, tio = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wave) { bpo += s_wpo[w]; bio += s_wio[w]; }
            tpo += s_wpo[w]; tio += s_wio[w];
        }
        if (e < experts) { eoff[e] = po_carry + bpo + sc - vc; eitm[e] = io_carry + bio + si - vi; }
        po_carry += tpo; io_carry += tio;
        if (b + 256 < experts) lds_barrier();
    }
    if (t == 0) item_count[0] = min(io_carry, max_items);
    lds_barrier();
    for (int e = t; e < experts; e += 256) {
        const int base = eoff[e], n = ecnt[e], ni = (n + tile - 1) / tile, ib = eitm[e];
        for (int s = 0; s < kW8RouteSegs; s += 4) {
            const int o0 = seg_cnt[(s + 0) * experts + e];
            const int o1 = seg_cnt[(s + 1) * experts + e];
            const int o2 = seg_cnt[(s + 2) * experts + e];
            const int o3 = seg_cnt[(s + 3) * experts + e];
            seg_cnt[(s + 0) * experts + e] = o0 + base;
            seg_cnt[(s + 1) * experts + e] = o1 + base;
            seg_cnt[(s + 2) * experts + e] = o2 + base;
            seg_cnt[(s + 3) * experts + e] = o3 + base;
        }
        const int base_cnt = ni > 0 ? (n / ni) : 0, extra = n - base_cnt * ni;
        for (int i = 0; i < ni && ib + i < max_items; ++i) {
            items[3 * (ib + i)] = e;
            items[3 * (ib + i) + 1] = base + i * base_cnt + min(i, extra);
            items[3 * (ib + i) + 2] = base_cnt + (i < extra ? 1 : 0);
        }
    }
}

// Parallel coalesced LDS-buffered scatter (100% deterministic, bit-exact with tf_exl3_moe_route; optional inv_pos).
__device__ __forceinline__ void route_scatter_body(const int* pick, int pairs, int experts, const int* seg_off,
                                                   int* members, int* inv_pos, int* sh) {
    int *cur = sh, *s_pick = sh + experts, *s_dst = s_pick + 256;
    const int s = blockIdx.x, t = threadIdx.x;
    for (int e = t; e < experts; e += 256) cur[e] = seg_off[s * experts + e];
    lds_barrier();
    const int span = (pairs + kW8RouteSegs - 1) / kW8RouteSegs;
    const int p0 = s * span, p1 = min(pairs, p0 + span);
    for (int base = p0; base < p1; base += 256) {
        const int p = base + t, n_chunk = min(256, p1 - base);
        s_pick[t] = (p < p1) ? pick[p] : -1;
        lds_barrier();
        if (t == 0) {
            for (int i = 0; i < n_chunk; ++i) {
                const int e = s_pick[i];
                s_dst[i] = (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) ? cur[e]++ : -1;
            }
        }
        lds_barrier();
        if (p < p1) {
            const int dst = s_dst[t];
            if (dst >= 0) members[dst] = p;
            if (inv_pos != nullptr) inv_pos[p] = dst;
        }
        if (base + 256 < p1) lds_barrier();
    }
}

struct Exl3W4A8MoeRotInTokArgs {
    const void* x;
    const int* pick;
    const int* inv_pos;
    const __half* suh_g;
    const __half* suh_u;
    int8_t* xg_q;
    float* xg_scale;
    float* xg_sum;
    int8_t* xu_q;
    float* xu_scale;
    float* xu_sum;
    int M;
    int K;
    int experts;
    int pick_stride;
    int top_k;
    int m0;
};

// Token-outer 2-wave (64 thr) MoE rot_in: loads x[tok] once into registers across all top_k experts (K <= 2048, bf16).
__device__ __forceinline__ void moe_rot_in_tok_body(const Exl3W4A8MoeRotInTokArgs& a) {
    __shared__ float s_max[2][2][2];
    __shared__ int s_sum[2][2][2];
    const int tok = a.m0 + static_cast<int>(blockIdx.x);
    if (tok >= a.M) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_kb = a.K >> 7;
    const long long src = static_cast<long long>(tok) * a.K;
    const uint16_t* xb = static_cast<const uint16_t*>(a.x) + src;
    const bool has_u = (a.xu_q != nullptr);

    u32x2 rx[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int kb = wave + 2 * p;
        if (kb < n_kb) rx[p] = *gl(reinterpret_cast<const u32x2*>(xb + kb * 128 + 4 * lane));
    }

    auto emit_one = [&](const __half* suh, long long e_off, int8_t* xq, float* xsc, float* xsm,
                        int dst_r, int sb, int m_idx) {
        const long long dst = static_cast<long long>(dst_r) * a.K;
        float reg[8][4], mg = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int kb = wave + 2 * p;
            if (kb < n_kb) {
                const int col = kb * 128 + 4 * lane;
                float sv[4];
                load4_f16(suh, e_off + col, sv);
                float v[4] = {
                    __uint_as_float((rx[p][0] & 0xffffu) << 16) * sv[0],
                    __uint_as_float(rx[p][0] & 0xffff0000u) * sv[1],
                    __uint_as_float((rx[p][1] & 0xffffu) << 16) * sv[2],
                    __uint_as_float(rx[p][1] & 0xffff0000u) * sv[3],
                };
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    reg[p][j] = v[j] * kHadScale;
                    mg = fmaxf(mg, fabsf(reg[p][j]));
                }
            }
        }
        mg = wave_max_f32(mg);
        if (lane == 0) s_max[sb][m_idx][wave] = mg;
        lds_barrier();
        const float am = fmaxf(s_max[sb][m_idx][0], s_max[sb][m_idx][1]);
        const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
        const float inv = am > 0.f ? (127.f / am) : 0.f;
        int qs = 0;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int kb = wave + 2 * p;
            if (kb < n_kb) {
                const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
                __builtin_nontemporal_store(quant4_i8(reg[p], inv, qs), reinterpret_cast<uint32_t*>(xq + dst + col));
            }
        }
        qs = wave_sum_i32(qs);
        if (lane == 0) s_sum[sb][m_idx][wave] = qs;
        lds_barrier();
        if (wave == 0 && lane == 0) {
            xsc[dst_r] = sc;
            xsm[dst_r] = sc * static_cast<float>(s_sum[sb][m_idx][0] + s_sum[sb][m_idx][1]);
        }
    };

    int iter = 0;
    for (int s = 0; s < a.top_k; ++s) {
        const long long p_idx = static_cast<long long>(tok) * a.pick_stride + s;
        const int dst_r = uniform_i32(a.inv_pos[p_idx]);
        if (dst_r < 0) continue;
        const int e = uniform_i32(a.pick[p_idx]);
        if (static_cast<unsigned>(e) >= static_cast<unsigned>(a.experts)) continue;
        const int sb = (iter++) & 1;
        const long long e_off = static_cast<long long>(e) * a.K;
        emit_one(a.suh_g, e_off, a.xg_q, a.xg_scale, a.xg_sum, dst_r, sb, 0);
        if (has_u) emit_one(a.suh_u, e_off, a.xu_q, a.xu_scale, a.xu_sum, dst_r, sb, 1);
    }
}

// Per-expert wave-per-row fused SwiGLU + LDS suh_d + fwht128 + per-row int8 quant (pairs with moe_gateup_split).
__device__ __forceinline__ void moe_silu_rot_in_body(const Exl3W4A8MoeSiluRotArgs& a) {
    __shared__ __attribute__((aligned(16))) __half s_suh[512];
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = uniform_i32(a.items[3 * item + 2]);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int chunks = a.N >> 7;
    const long long eoff = static_cast<long long>(e) * a.N;
    if (chunks <= 4) {
        const int n_v4 = a.N >> 3;
        if (tid < n_v4) *reinterpret_cast<u32x4*>(s_suh + tid * 8) = *gl(reinterpret_cast<const u32x4*>(a.suh_d + eoff) + tid);
        lds_barrier();
    }
    const int r = static_cast<int>(blockIdx.x) * 8 + wave;
    if (r >= cnt) return;
    const long long base = static_cast<long long>(first + r) * a.N;
    float reg[4][4], amax = 0.f;
    if (chunks <= 4) {
        u32x2 rg[4], ru[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < chunks) {
                const int col = c * 128 + 4 * lane;
                rg[c] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(static_cast<const uint16_t*>(a.g_in) + base + col)));
                ru[c] = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(static_cast<const uint16_t*>(a.u_in) + base + col)));
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < chunks) {
                const int col = c * 128 + 4 * lane;
                const h4 gh = __builtin_bit_cast(h4, rg[c]), uh = __builtin_bit_cast(h4, ru[c]);
                float gv[4] = {static_cast<float>(gh[0]), static_cast<float>(gh[1]),
                               static_cast<float>(gh[2]), static_cast<float>(gh[3])};
                float uv[4] = {static_cast<float>(uh[0]), static_cast<float>(uh[1]),
                               static_cast<float>(uh[2]), static_cast<float>(uh[3])};
                float sv[4], v[4];
                load4_lds_f16(s_suh, col, sv);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = swiglu_act(gv[j], uv[j], a.limit, a.act_mode) * sv[j];
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) { reg[c][j] = v[j] * kHadScale; amax = fmaxf(amax, fabsf(reg[c][j])); }
            }
        }
    } else {
        for (int c = 0; c < chunks; ++c) {
            const int col = c * 128 + 4 * lane;
            float gv[4], uv[4], sv[4], v[4];
            load4(a.g_in, 1, base + col, gv); load4(a.u_in, 1, base + col, uv); load4_f16(a.suh_d, eoff + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = swiglu_act(gv[j], uv[j], a.limit, a.act_mode) * sv[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j] * kHadScale));
        }
    }
    amax = wave_max_f32(amax);
    const float sc = amax > 0.f ? (amax * (1.f / 127.f)) : 0.f, inv = amax > 0.f ? (127.f / amax) : 0.f;
    int qs = 0;
    if (chunks <= 4) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
            if (c < chunks) *reinterpret_cast<uint32_t*>(a.dst_q + base + c * 128 + 4 * lane) = quant4_i8(reg[c], inv, qs);
    } else {
        for (int c = 0; c < chunks; ++c) {
            const int col = c * 128 + 4 * lane;
            float gv[4], uv[4], sv[4], v[4];
            load4(a.g_in, 1, base + col, gv); load4(a.u_in, 1, base + col, uv); load4_f16(a.suh_d, eoff + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = swiglu_act(gv[j], uv[j], a.limit, a.act_mode) * sv[j];
            fwht128(v, lane);
            float o4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
            *reinterpret_cast<uint32_t*>(a.dst_q + base + col) = quant4_i8(o4, inv, qs);
        }
    }
    qs = wave_sum_i32(qs);
    if (lane == 0) { a.dst_scale[first + r] = sc; a.dst_sum[first + r] = sc * static_cast<float>(qs); }
}

}  // namespace exl3
}  // namespace tf
