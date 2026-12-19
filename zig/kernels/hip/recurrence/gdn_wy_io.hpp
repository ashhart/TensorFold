#pragma once

// Conv4 + QK-norm + gate/beta stage for chunked WY GDN prefill.

#include "recurrence/gdn_wy_common.hpp"

namespace tf {
namespace rocm {

__device__ __forceinline__ f32x8 wy_load8_win(const void* qkv, int kind, const float* cst, int ch, int t, int c0) {
    if (t < 3) {
        if (cst) {
            const float4 f0 = *reinterpret_cast<const float4*>(cst + static_cast<size_t>(t) * ch + c0);
            const float4 f1 = *reinterpret_cast<const float4*>(cst + static_cast<size_t>(t) * ch + c0 + 4);
            return f32x8{f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        }
        return f32x8{};
    }
    const uint16_t* p = static_cast<const uint16_t*>(qkv) + static_cast<size_t>(t - 3) * ch + c0;
    return wy_unpack8_act(*reinterpret_cast<const u32x4*>(p), kind);
}

}  // namespace rocm
}  // namespace tf

// Stage 0: 128-bit chunk-aligned conv4 (SEG=64, 64T, 2-row NT prefetch) + QK-norm + beta-V + log2-decay + conv state.
extern "C" __global__ void __launch_bounds__(64)
tf_gdn_wy_conv(tf::rocm::WyConvArgs a) {
    using namespace tf::rocm;
    constexpr int BT = kWyBt, D = kWyD, SEG = 64;
    const int kw = a.key_heads * D, vw = a.value_heads * D, ch = 2 * kw + vw;
    const int chunks = (a.sub_len + BT - 1) / BT;
    const int total_heads = 2 * a.key_heads + a.value_heads;
    const int wgs_h = (total_heads + 3) / 4;
    const int nMain = chunks * wgs_h;
    const int nG = (chunks * a.value_heads + 1) / 2;
    int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int l16 = tid & 15;
    const uint16_t* qkv16 = static_cast<const uint16_t*>(a.qkv);

    if (blk < nMain) {
        const int c_idx = blk % chunks;
        const int hd = ((blk / chunks + c_idx) % wgs_h) * 4 + hw;
        if (hd >= total_heads) return;
        const int r0_sub = c_idx * BT;
        const int c0 = hd * D + l16 * 8;
        const bool is_v = (hd >= 2 * a.key_heads);
        const bool is_q = (hd < a.key_heads);

        float w0[8], w1[8], w2[8], w3[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 f = *reinterpret_cast<const float4*>(a.cw + static_cast<size_t>(c0 + j) * 4);
            w0[j] = f.x;
            w1[j] = f.y;
            w2[j] = f.z;
            w3[j] = f.w;
        }
        f32x8 win0 = f32x8{}, win1 = f32x8{}, win2 = f32x8{};
        if (r0_sub < a.sub_len) {
            win0 = wy_load8_win(a.qkv, a.kind, a.cst, ch, a.sub_off + r0_sub + 0, c0);
            win1 = wy_load8_win(a.qkv, a.kind, a.cst, ch, a.sub_off + r0_sub + 1, c0);
            win2 = wy_load8_win(a.qkv, a.kind, a.cst, ch, a.sub_off + r0_sub + 2, c0);
        }

        if (!is_v) {
            const int hk = is_q ? hd : (hd - a.key_heads);
            const float* nwp = is_q ? a.qw : a.kw_w;
            const float4 nw0 = *reinterpret_cast<const float4*>(nwp + l16 * 8);
            const float4 nw1 = *reinterpret_cast<const float4*>(nwp + l16 * 8 + 4);
            const f32x8 nwv = f32x8{nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};
            uint16_t* dst = (is_q ? a.q_sub : a.k_sub) + (static_cast<size_t>(c_idx) * a.key_heads + hk) * (BT * D);
            u32x4 pf0 = (r0_sub < a.sub_len)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(qkv16 + static_cast<size_t>(a.sub_off + r0_sub) * ch + c0))
                : u32x4{0, 0, 0, 0};
            u32x4 pf1 = (r0_sub + 1 < a.sub_len)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(qkv16 + static_cast<size_t>(a.sub_off + r0_sub + 1) * ch + c0))
                : u32x4{0, 0, 0, 0};
#pragma nounroll
            for (int dr = 0; dr < SEG; ++dr) {
                const int r_sub = r0_sub + dr;
                const u32x4 cur_raw = pf0;
                pf0 = pf1;
                if (dr + 2 < SEG && r_sub + 2 < a.sub_len) {
                    pf1 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(qkv16 + static_cast<size_t>(a.sub_off + r_sub + 2) * ch + c0));
                }
                u32x4 out8 = u32x4{0, 0, 0, 0};
                if (r_sub < a.sub_len) {
                    const f32x8 win3 = wy_unpack8_act(cur_raw, a.kind);
                    f32x8 v;
                    float sq = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float acc = win0[j] * w0[j] + win1[j] * w1[j] + win2[j] * w2[j] + win3[j] * w3[j];
                        v[j] = wy_silu2(acc);
                        sq += v[j] * v[j];
                    }
                    win0 = win1;
                    win1 = win2;
                    win2 = win3;
#pragma unroll
                    for (int m = 8; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 16);
                    const float inv = rsqrtf(sq * (1.f / 128.f) + a.qk_eps);
                    out8 = wy_pack8_h(v * (nwv * inv));
                }
                *reinterpret_cast<u32x4*>(dst + dr * D + l16 * 8) = out8;
            }
        } else {
            const int hv = hd - 2 * a.key_heads;
            uint16_t* dst = a.vb_sub + (static_cast<size_t>(c_idx) * a.value_heads + hv) * (BT * D);
            const uint16_t* b16 = static_cast<const uint16_t*>(a.b_in);
            u32x4 pf0 = (r0_sub < a.sub_len)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(qkv16 + static_cast<size_t>(a.sub_off + r0_sub) * ch + c0))
                : u32x4{0, 0, 0, 0};
            u32x4 pf1 = (r0_sub + 1 < a.sub_len)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(qkv16 + static_cast<size_t>(a.sub_off + r0_sub + 1) * ch + c0))
                : u32x4{0, 0, 0, 0};
            uint16_t next_b = (l16 == 0 && r0_sub < a.sub_len)
                ? b16[static_cast<size_t>(a.sub_off + r0_sub) * a.value_heads + hv]
                : 0;
#pragma nounroll
            for (int dr = 0; dr < SEG; ++dr) {
                const int r_sub = r0_sub + dr;
                const u32x4 cur_raw = pf0;
                const uint16_t cur_b = next_b;
                pf0 = pf1;
                if (dr + 2 < SEG && r_sub + 2 < a.sub_len) {
                    pf1 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(qkv16 + static_cast<size_t>(a.sub_off + r_sub + 2) * ch + c0));
                }
                if (dr + 1 < SEG && r_sub + 1 < a.sub_len && l16 == 0) {
                    next_b = b16[static_cast<size_t>(a.sub_off + r_sub + 1) * a.value_heads + hv];
                }
                u32x4 out8 = u32x4{0, 0, 0, 0};
                if (r_sub < a.sub_len) {
                    const f32x8 win3 = wy_unpack8_act(cur_raw, a.kind);
                    const float br0 = (l16 == 0) ? wy_sig2((a.kind == 2) ? wy_bf16_to_f(cur_b) : wy_f16_to_f(cur_b)) : 0.f;
                    const float br = __shfl(br0, 0, 16);
                    f32x8 v;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float acc = win0[j] * w0[j] + win1[j] * w1[j] + win2[j] * w2[j] + win3[j] * w3[j];
                        v[j] = wy_silu2(acc) * br;
                    }
                    win0 = win1;
                    win1 = win2;
                    win2 = win3;
                    out8 = wy_pack8_h(v);
                }
                *reinterpret_cast<u32x4*>(dst + dr * D + l16 * 8) = out8;
            }
        }
        return;
    }
    blk -= nMain;
    if (blk < nG) {
        const int wave = tid >> 5, lane = tid & 31;
        const int unit = blk * 2 + wave;
        if (unit >= chunks * a.value_heads) return;
        const int hv = unit % a.value_heads, c_idx = unit / a.value_heads;
        const int r0_sub = c_idx * BT;
        const float neg_ea_l2 = -expf(a.a_log[hv]) * kWyLog2E;
        const float dtb = a.dt_bias[hv];
        float g0 = 0.f, g1 = 0.f, b0 = 0.f, b1 = 0.f;
        const int r_a = r0_sub + lane, r_b = r0_sub + 32 + lane;
        if (r_a < a.sub_len) {
            const size_t at = static_cast<size_t>(a.sub_off + r_a) * a.value_heads + hv;
            const float xa = wy_load1(a.a_in, a.kind, at) + dtb;
            g0 = neg_ea_l2 * (xa > 20.f ? xa : log1pf(expf(xa)));
            b0 = wy_sig2(wy_load1(a.b_in, a.kind, at));
        }
        if (r_b < a.sub_len) {
            const size_t at = static_cast<size_t>(a.sub_off + r_b) * a.value_heads + hv;
            const float xa = wy_load1(a.a_in, a.kind, at) + dtb;
            g1 = neg_ea_l2 * (xa > 20.f ? xa : log1pf(expf(xa)));
            b1 = wy_sig2(wy_load1(a.b_in, a.kind, at));
        }
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const float u0 = __shfl_up(g0, d, 32);
            const float u1 = __shfl_up(g1, d, 32);
            if (lane >= d) {
                g0 += u0;
                g1 += u1;
            }
        }
        g1 += __shfl(g0, 31, 32);
        const size_t slot = (static_cast<size_t>(c_idx) * a.value_heads + hv) * BT;
        a.g2_sub[slot + lane] = g0;
        a.g2_sub[slot + 32 + lane] = g1;
        a.b_sub[slot + lane] = (r_a < a.sub_len) ? b0 : 0.f;
        a.b_sub[slot + 32 + lane] = (r_b < a.sub_len) ? b1 : 0.f;
        a.bg_sub[slot + lane] = (r_a < a.sub_len) ? (b0 * exp2f(g0)) : 0.f;
        a.bg_sub[slot + 32 + lane] = (r_b < a.sub_len) ? (b1 * exp2f(g1)) : 0.f;
        return;
    }
    blk -= nG;
    if (a.nst != nullptr) {
        const size_t i = static_cast<size_t>(blk) * 64 + tid;
        if (i >= static_cast<size_t>(3) * ch) return;
        const int t = static_cast<int>(i / ch), c = static_cast<int>(i % ch);
        const int wt = a.total_len + t;
        a.nst[i] = (wt < 3) ? (a.cst ? a.cst[static_cast<size_t>(wt) * ch + c] : 0.f)
                            : wy_load1(a.qkv, a.kind, static_cast<size_t>(wt - 3) * ch + c);
    }
}
