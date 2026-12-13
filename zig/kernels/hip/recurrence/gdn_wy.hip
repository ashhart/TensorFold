// Chunked WY-form gated delta prefill on gfx12 WMMA (FP16 WMMA, FP32 state) with fused conv4, QK-norm, gates and gnorm.

#include "recurrence/gdn_wy_io.hpp"

using namespace tf::rocm;

// Stage 1: WY prep per (chunk, key_head) on gfx12 WMMA (32 KiB LDS = 8 waves/SIMD, in-place k -> K^T, dual T-invert).
extern "C" __global__ void __launch_bounds__(256)
tf_gdn_wy_prep(const uint16_t* __restrict__ q_sub, uint16_t* __restrict__ k_kt_sub,
               const uint16_t* __restrict__ vb_sub, const float* __restrict__ g2_sub,
               const float* __restrict__ b_sub, const float* __restrict__ bg_sub,
               uint16_t* __restrict__ lw_buf,
               int sub_len, int key_heads, int value_heads) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BT = kWyBt, DK = kWyD, DV = kWyD;
    const int c = blockIdx.x, hk = blockIdx.y;
    const int n = min(BT, sub_len - c * BT);
    if (n <= 0) return;
    const int hpk = value_heads / key_heads;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    const int wm = wave >> 1, wn = wave & 1;

    __shared__ __attribute__((aligned(16))) uint16_t bufA[BT * DK];
    __shared__ __attribute__((aligned(16))) uint16_t bufB[BT * DK];

    const size_t slot_k = static_cast<size_t>(c) * key_heads + hk;
    const uint16_t* q_p = q_sub + slot_k * (BT * DK);
    uint16_t* k_p = k_kt_sub + slot_k * (BT * DK);

#pragma unroll
    for (int q_i = 0; q_i < 4; ++q_i) {
        const int idx = tid + q_i * 256;
        wy_lds_st8<DK>(bufA, idx >> 4, idx & 15, *reinterpret_cast<const u32x4*>(k_p + idx * 8));
        wy_lds_st8<DK>(bufB, idx >> 4, idx & 15, *reinterpret_cast<const u32x4*>(q_p + idx * 8));
    }
    wy_lds_barrier();

    f32x8 kk[2] = {f32x8{}, f32x8{}};
    f32x8 qk[2] = {f32x8{}, f32x8{}};
    {
        const int t0 = wm * 16, n0 = wn * 32;
        if (n0 <= t0) {
            const bool do1 = (n0 + 16 <= t0);
            for (int c8 = 0; c8 < DK / 8; c8 += 2) {
                const u32x4 bk = wy_lds_ld8<DK>(bufA, t0 + l16, c8 + half);
                const u32x4 bq = wy_lds_ld8<DK>(bufB, t0 + l16, c8 + half);
                const u32x4 ak0 = wy_lds_ld8<DK>(bufA, n0 + l16, c8 + half);
                kk[0] = wy_wmma_h(ak0, bk, kk[0]);
                qk[0] = wy_wmma_h(ak0, bq, qk[0]);
                if (do1) {
                    const u32x4 ak1 = wy_lds_ld8<DK>(bufA, n0 + 16 + l16, c8 + half);
                    kk[1] = wy_wmma_h(ak1, bk, kk[1]);
                    qk[1] = wy_wmma_h(ak1, bq, qk[1]);
                }
            }
        }
    }
    // Overwrite k_p in-place with K^T (safe: all threads already copied k_p into bufA before the barrier above).
    {
        const int sub = lane & 7, grp = tid >> 3;
        u32x4 kt[4];
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            const int tile = grp + q_i * 32;
            kt[q_i] = wy_transpose8x8_16(wy_lds_ld8<DK>(bufA, (tile >> 4) * 8 + sub, tile & 15), lane);
        }
        wy_lds_barrier();
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            const int tile = grp + q_i * 32;
            *reinterpret_cast<u32x4*>(k_p + ((tile & 15) * 8 + sub) * BT + (tile >> 4) * 8) = kt[q_i];
        }
    }
    wy_lds_barrier();

    for (int hi0 = 0; hi0 < hpk; hi0 += 2) {
        const int pair_n = min(2, hpk - hi0);
        if (tid < BT) {
            for (int p = 0; p < pair_n; ++p) {
                const size_t sv = static_cast<size_t>(c) * value_heads + (hk * hpk + hi0 + p);
                uint16_t* aux_p = bufB + p * (BT * BT);
                reinterpret_cast<float*>(aux_p + 3840)[tid] = g2_sub[sv * BT + tid];
                reinterpret_cast<float*>(aux_p + 3968)[tid] = b_sub[sv * BT + tid];
            }
        }
        wy_lds_barrier();

        for (int p = 0; p < pair_n; ++p) {
            const int hv = hk * hpk + hi0 + p;
            uint16_t* lw = lw_buf + (static_cast<size_t>(c) * value_heads + hv) * kWyLwStride;
            uint16_t* t_s = bufA + p * (BT * BT);
            uint16_t* aux_p = bufB + p * (BT * BT);
            uint16_t* tt_blk = aux_p;
            const float* g_s = reinterpret_cast<const float*>(aux_p + 3840);
            const float* b_s = reinterpret_cast<const float*>(aux_p + 3968);

            const int row = wm * 16 + l16, n0 = wn * 32;
            const float gr = g_s[row], br = b_s[row];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col0 = n0 + j * 16 + half * 8;
                const int blk_c = (n0 + j * 16) >> 4;
                f32x8 pv = f32x8{}, lv = f32x8{};
                if (blk_c <= wm) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = col0 + e;
                        const float eg = (row < n && row >= col) ? exp2f(gr - g_s[col]) : 0.f;
                        pv[e] = eg * qk[j][e];
                        lv[e] = (row < n && row > col) ? (br * eg * kk[j][e]) : 0.f;
                    }
                }
                *reinterpret_cast<u32x4*>(lw + 2 * BT * DK + row * BT + col0) = wy_pack8_h(pv);
                if (wm == blk_c) {
                    const u32x4 tp = wy_pack8_h(wy_invert16x16_reg(lv, l16, half));
                    wy_lds_st8<BT>(t_s, row, (col0 >> 3), tp);
                    wy_lds_st8<16>(tt_blk + wm * 256, half * 8 + (lane & 7), (l16 & 8) >> 3, wy_transpose8x8_16(tp, lane));
                } else if (blk_c < wm) {
                    wy_lds_st8<BT>(t_s, row, (col0 >> 3), wy_pack8_h(lv));
                }
            }
        }
        wy_lds_barrier();

        {
            const int p = wave >> 1, w2 = wave & 1;
            if (p < pair_n) {
                uint16_t* t_s = bufA + p * (BT * BT);
                uint16_t* aux_p = bufB + p * (BT * BT);
                uint16_t* tt_blk = aux_p;
                uint16_t* mtmp = aux_p + 2048;
                const int rb = (w2 * 2 + 1) * 16, cb = (w2 * 2) * 16;
                const f32x8 m1 = wy_wmma_h(wy_lds_ld8<BT>(t_s, rb + l16, (cb >> 3) + half),
                                           wy_lds_ld8<16>(tt_blk + (w2 * 2) * 256, l16, half), f32x8{});
                wy_lds_st8<32>(mtmp, w2 * 16 + l16, half, wy_pack8_h(m1));
                __builtin_amdgcn_wave_barrier();
                const f32x8 t10 = -wy_wmma_h(wy_lds_ld8<32>(mtmp, w2 * 16 + l16, half),
                                             wy_lds_ld8<BT>(t_s, rb + l16, (rb >> 3) + half), f32x8{});
                const u32x4 p10 = wy_pack8_h(t10);
                wy_lds_st8<BT>(t_s, rb + l16, (cb >> 3) + half, p10);
                wy_lds_st8<16>(tt_blk + (4 + w2) * 256, half * 8 + (lane & 7), (l16 & 8) >> 3, wy_transpose8x8_16(p10, lane));
            }
        }
        wy_lds_barrier();

        {
            const int p = wave >> 2, w4 = wave & 3;
            if (p < pair_n) {
                uint16_t* t_s = bufA + p * (BT * BT);
                uint16_t* aux_p = bufB + p * (BT * BT);
                uint16_t* tt_blk = aux_p;
                uint16_t* mtmp = aux_p + 2048;
                const int mr = (w4 >> 1) * 16, mc = (w4 & 1) * 16;
                f32x8 m2 = f32x8{};
                if (mc == 0) {
                    m2 = wy_wmma_h(wy_lds_ld8<BT>(t_s, 32 + mr + l16, 0 + half), wy_lds_ld8<16>(tt_blk + 0 * 256, l16, half), m2);
                    m2 = wy_wmma_h(wy_lds_ld8<BT>(t_s, 32 + mr + l16, 2 + half), wy_lds_ld8<16>(tt_blk + 4 * 256, l16, half), m2);
                } else {
                    m2 = wy_wmma_h(wy_lds_ld8<BT>(t_s, 32 + mr + l16, 2 + half), wy_lds_ld8<16>(tt_blk + 1 * 256, l16, half), m2);
                }
                wy_lds_st8<32>(mtmp, mc + l16, (mr >> 3) + half, wy_pack8_h(m2));
            }
        }
        wy_lds_barrier();

        {
            const int p = wave >> 2, w4 = wave & 3;
            if (p < pair_n) {
                uint16_t* t_s = bufA + p * (BT * BT);
                uint16_t* aux_p = bufB + p * (BT * BT);
                uint16_t* mtmp = aux_p + 2048;
                const int mr = (w4 >> 1) * 16, mc = (w4 & 1) * 16;
                f32x8 t21 = f32x8{};
                for (int k0 = 0; k0 <= mr; k0 += 16) {
                    t21 = wy_wmma_h(wy_lds_ld8<32>(mtmp, mc + l16, (k0 >> 3) + half),
                                    wy_lds_ld8<BT>(t_s, 32 + mr + l16, ((32 + k0) >> 3) + half), t21);
                }
                wy_lds_st8<BT>(t_s, 32 + mr + l16, (mc >> 3) + half, wy_pack8_h(-t21));
            }
        }
        wy_lds_barrier();

        for (int p = 0; p < pair_n; ++p) {
            const int hv = hk * hpk + hi0 + p;
            const uint16_t* vb_p = vb_sub + (static_cast<size_t>(c) * value_heads + hv) * (BT * DV);
            uint16_t* lw = lw_buf + (static_cast<size_t>(c) * value_heads + hv) * kWyLwStride;
            uint16_t* t_s = bufA + p * (BT * BT);
            {
                const int sub = lane & 7, grp = tid >> 3;
                u32x4 vt[4];
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) {
                    const int tile = grp + q_i * 32;
                    vt[q_i] = wy_transpose8x8_16(*reinterpret_cast<const u32x4*>(vb_p + ((tile >> 4) * 8 + sub) * DV + (tile & 15) * 8), lane);
                }
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) {
                    const int tile = grp + q_i * 32;
                    wy_lds_st8<BT>(bufB, (tile & 15) * 8 + sub, tile >> 4, vt[q_i]);
                }
            }
            wy_lds_barrier();
            const int t0 = wm * 16, vn0 = wn * 64;
            f32x8 uu[4] = {f32x8{}, f32x8{}, f32x8{}, f32x8{}};
            for (int k0 = 0; k0 <= t0; k0 += 16) {
                const u32x4 bt = wy_lds_ld8<BT>(t_s, t0 + l16, (k0 >> 3) + half);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    uu[j] = wy_wmma_h(wy_lds_ld8<BT>(bufB, vn0 + j * 16 + l16, (k0 >> 3) + half), bt, uu[j]);
            }
            const int row = t0 + l16;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                *reinterpret_cast<u32x4*>(lw + BT * DK + row * DV + vn0 + j * 16 + half * 8) = wy_pack8_h(uu[j]);
            wy_lds_barrier();
        }

        // Reload K^T directly from in-place k_p (same thread owns the same tile; no second transpose).
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup", "global");
        {
            const int sub = lane & 7, grp = tid >> 3;
#pragma unroll
            for (int q_i = 0; q_i < 4; ++q_i) {
                const int tile = grp + q_i * 32;
                const u32x4 kt = *reinterpret_cast<const u32x4*>(k_p + ((tile & 15) * 8 + sub) * BT + (tile >> 4) * 8);
                wy_lds_st8<BT>(bufB, (tile & 15) * 8 + sub, tile >> 4, kt);
            }
        }
        {
            const int p = wave >> 2, wtid = tid & 127;
            if (p < pair_n) {
                const int hv = hk * hpk + hi0 + p;
                const float* bg = bg_sub + (static_cast<size_t>(c) * value_heads + hv) * BT;
                uint16_t* t_s = bufA + p * (BT * BT);
                for (int idx = wtid; idx < BT * (BT / 8); idx += 128) {
                    const int r = idx >> 3, c8 = idx & 7;
                    if (r < c8 * 8) continue;
                    f32x8 fv = wy_unpack8_h(wy_lds_ld8<BT>(t_s, r, c8));
                    const float4 b0 = *reinterpret_cast<const float4*>(bg + c8 * 8);
                    const float4 b1 = *reinterpret_cast<const float4*>(bg + c8 * 8 + 4);
                    fv *= f32x8{b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
                    wy_lds_st8<BT>(t_s, r, c8, wy_pack8_h(fv));
                }
            }
        }
        wy_lds_barrier();

        for (int p = 0; p < pair_n; ++p) {
            const int hv = hk * hpk + hi0 + p;
            uint16_t* lw = lw_buf + (static_cast<size_t>(c) * value_heads + hv) * kWyLwStride;
            uint16_t* t_s = bufA + p * (BT * BT);
            const int t0 = wm * 16, kn0 = wn * 64;
            f32x8 ww[4] = {f32x8{}, f32x8{}, f32x8{}, f32x8{}};
            for (int s0 = 0; s0 <= t0; s0 += 16) {
                const u32x4 bt = wy_lds_ld8<BT>(t_s, t0 + l16, (s0 >> 3) + half);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    ww[j] = wy_wmma_h(wy_lds_ld8<BT>(bufB, kn0 + j * 16 + l16, (s0 >> 3) + half), bt, ww[j]);
            }
            const int row = t0 + l16;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                *reinterpret_cast<u32x4*>(lw + row * DK + kn0 + j * 16 + half * 8) = wy_pack8_h(ww[j]);
        }
        if (hi0 + 2 < hpk) wy_lds_barrier();
    }
#else
    (void)q_sub;
    (void)k_kt_sub;
    (void)vb_sub;
    (void)g2_sub;
    (void)b_sub;
    (void)bg_sub;
    (void)lw_buf;
    (void)sub_len;
    (void)key_heads;
    (void)value_heads;
    __builtin_trap();
#endif
}

namespace tf {
namespace rocm {

// Stage 2 body: FP32/FP16-state recurrence + fused gated RMSNorm [+ optional bit-exact EXL3 fwht128 rot_in].
template <bool FUSE_ROT, bool STATE_F16>
__device__ __forceinline__ void wy_rec_body(WyRecArgs a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BT = kWyBt, DK = kWyD, DV = kWyD;
    const int hv = blockIdx.x;
    const int hk = hv / (a.value_heads / a.key_heads);
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    const int wm = wave >> 2, wn = wave & 3;
    const int h_wv = wave >> 2, h_wk = wave & 3;
    if (a.sub_len <= 0) return;

    __shared__ __attribute__((aligned(16))) uint16_t bufW[BT * DK];
    __shared__ __attribute__((aligned(16))) uint16_t bufQ[BT * DK];
    __shared__ __attribute__((aligned(16))) uint16_t s2[BT * DK];
    __shared__ __attribute__((aligned(16))) uint16_t s3[BT * DK];

    uint16_t* dt_s = s2;
    uint16_t* dtt_s = s3;
    float* rms_sq = reinterpret_cast<float*>(bufQ + BT * BT);
    const int t0 = wm * 16, vn0 = wn * 32, row = t0 + l16;

    f32x8 H[2][2];
    {
        if constexpr (STATE_F16) {
            const uint16_t* si = reinterpret_cast<const uint16_t*>(a.state) + static_cast<size_t>(hv) * DV * DK;
#pragma unroll
            for (int tv = 0; tv < 2; ++tv) {
                const int dv = h_wv * 32 + tv * 16 + l16;
#pragma unroll
                for (int tk = 0; tk < 2; ++tk) {
                    const int dk = h_wk * 32 + tk * 16 + half * 8;
                    H[tk][tv] = wy_unpack8_h(*reinterpret_cast<const u32x4*>(si + static_cast<size_t>(dv) * DK + dk));
                }
            }
        } else {
            const float* si = a.state + static_cast<size_t>(hv) * DV * DK;
#pragma unroll
            for (int tv = 0; tv < 2; ++tv) {
                const int dv = h_wv * 32 + tv * 16 + l16;
#pragma unroll
                for (int tk = 0; tk < 2; ++tk) {
                    const int dk = h_wk * 32 + tk * 16 + half * 8;
                    const float4 f0 = *reinterpret_cast<const float4*>(si + static_cast<size_t>(dv) * DK + dk);
                    const float4 f1 = *reinterpret_cast<const float4*>(si + static_cast<size_t>(dv) * DK + dk + 4);
                    H[tk][tv] = f32x8{f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
                }
            }
        }
    }

    const uint16_t* z16 = static_cast<const uint16_t*>(a.z);
    uint16_t* out16 = static_cast<uint16_t*>(a.out);
    const int total_chunks = (a.sub_len + BT - 1) / BT;

    for (int c = 0; c < total_chunks; ++c) {
        const int r0_sub = c * BT;
        const int n = min(BT, a.sub_len - r0_sub);
        const size_t slot_v = static_cast<size_t>(c) * a.value_heads + hv;
        const size_t slot_k = static_cast<size_t>(c) * a.key_heads + hk;

#pragma unroll
        for (int tv = 0; tv < 2; ++tv) {
            const int dv_full = h_wv * 32 + tv * 16 + l16;
            uint16_t* dst_h = (dv_full < 64) ? s2 : s3;
            const int dv_loc = dv_full & 63;
#pragma unroll
            for (int tk = 0; tk < 2; ++tk)
                wy_lds_st8<DK>(dst_h, dv_loc, h_wk * 4 + tk * 2 + half, wy_pack8_h(H[tk][tv]));
        }

        const uint16_t* lw = a.lw_buf + slot_v * kWyLwStride;
        const uint16_t* qp = a.q_sub + slot_k * (BT * DK);
        const uint16_t* ktp = a.kt_sub + slot_k * (BT * DK);
        const float g_row = (row < n) ? a.g2_sub[slot_v * BT + row] : 0.f;
        const float g_last = a.g2_sub[slot_v * BT + (n - 1)];

#pragma unroll
        for (int q_i = 0; q_i < 2; ++q_i) {
            const int idx = tid + q_i * 512;
            wy_lds_st8<DK>(bufW, idx >> 4, idx & 15, *reinterpret_cast<const u32x4*>(lw + idx * 8));
            wy_lds_st8<DK>(bufQ, idx >> 4, idx & 15, *reinterpret_cast<const u32x4*>(qp + idx * 8));
        }
        wy_lds_barrier();

        const u32x4 ur0 = *reinterpret_cast<const u32x4*>(lw + BT * DK + row * DV + vn0 + half * 8);
        const u32x4 ur1 = *reinterpret_cast<const u32x4*>(lw + BT * DK + row * DV + vn0 + 16 + half * 8);
        const u32x4 pf_p = *reinterpret_cast<const u32x4*>(lw + 2 * BT * DK + tid * 8);
        const u32x4 pf_kt0 = *reinterpret_cast<const u32x4*>(ktp + tid * 8);
        const u32x4 pf_kt1 = *reinterpret_cast<const u32x4*>(ktp + (tid + 512) * 8);

        f32x8 delta[2] = {f32x8{}, f32x8{}};
        f32x8 oo[2] = {f32x8{}, f32x8{}};
        const uint16_t* h_slab = (wn < 2) ? s2 : s3;
        const int vn_loc = (wn & 1) * 32;
#pragma nounroll
        for (int c8 = 0; c8 < DK / 8; c8 += 2) {
            const u32x4 ah0 = wy_lds_ld8<DK>(h_slab, vn_loc + l16, c8 + half);
            const u32x4 ah1 = wy_lds_ld8<DK>(h_slab, vn_loc + 16 + l16, c8 + half);
            const u32x4 bw = wy_lds_ld8<DK>(bufW, row, c8 + half);
            const u32x4 bq = wy_lds_ld8<DK>(bufQ, row, c8 + half);
            delta[0] = wy_wmma_h(ah0, bw, delta[0]);
            delta[1] = wy_wmma_h(ah1, bw, delta[1]);
            oo[0] = wy_wmma_h(ah0, bq, oo[0]);
            oo[1] = wy_wmma_h(ah1, bq, oo[1]);
        }
        const float eg = (row < n) ? exp2f(g_row) : 0.f;
        oo[0] *= eg;
        oo[1] *= eg;
        delta[0] = wy_unpack8_h(ur0) - delta[0];
        delta[1] = wy_unpack8_h(ur1) - delta[1];
        wy_lds_barrier();

        wy_lds_st8<BT>(bufQ, tid >> 3, tid & 7, pf_p);
        wy_lds_st8<BT>(bufW, tid >> 3, tid & 7, pf_kt0);
        wy_lds_st8<BT>(bufW, (tid + 512) >> 3, (tid + 512) & 7, pf_kt1);
        {
            const float d_sc = (row < n) ? exp2f(g_last - g_row) : 0.f;
            const int sr = (l16 & 8) >> 3, sub = lane & 7;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                f32x8 d0 = (row < n) ? delta[j] : f32x8{};
                const int vr = vn0 + j * 16 + half * 8 + sub;
                wy_lds_st8<BT>(dt_s, vr, (t0 >> 3) + sr, wy_transpose8x8_16(wy_pack8_h(d0), lane));
                wy_lds_st8<BT>(dtt_s, vr, (t0 >> 3) + sr, wy_transpose8x8_16(wy_pack8_h(d0 * d_sc), lane));
            }
        }
        wy_lds_barrier();

        for (int k0 = 0; k0 <= t0; k0 += 16) {
            const u32x4 bp = wy_lds_ld8<BT>(bufQ, row, (k0 >> 3) + half);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                oo[j] = wy_wmma_h(wy_lds_ld8<BT>(dt_s, vn0 + j * 16 + l16, (k0 >> 3) + half), bp, oo[j]);
        }

        u32x4 zraw0 = u32x4{0, 0, 0, 0}, zraw1 = u32x4{0, 0, 0, 0};
        const size_t io_at = (static_cast<size_t>(r0_sub + row) * a.value_heads + hv) * DV + vn0 + half * 8;
        if (row < n) {
            float sq = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) sq += oo[0][e] * oo[0][e] + oo[1][e] * oo[1][e];
            sq += __shfl_xor(sq, 16, 32);
            if (half == 0) rms_sq[row * 4 + wn] = sq;
            zraw0 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(z16 + io_at));
            zraw1 = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(z16 + io_at + 16));
        }

        {
            const float decay = exp2f(g_last);
#pragma unroll
            for (int tk = 0; tk < 2; ++tk)
#pragma unroll
                for (int tv = 0; tv < 2; ++tv) H[tk][tv] *= decay;
            for (int s0 = 0; s0 < n; s0 += 16) {
                u32x4 ak[2], bd[2];
#pragma unroll
                for (int tk = 0; tk < 2; ++tk) ak[tk] = wy_lds_ld8<BT>(bufW, h_wk * 32 + tk * 16 + l16, (s0 >> 3) + half);
#pragma unroll
                for (int tv = 0; tv < 2; ++tv) bd[tv] = wy_lds_ld8<BT>(dtt_s, h_wv * 32 + tv * 16 + l16, (s0 >> 3) + half);
#pragma unroll
                for (int tk = 0; tk < 2; ++tk)
#pragma unroll
                    for (int tv = 0; tv < 2; ++tv) H[tk][tv] = wy_wmma_h(ak[tk], bd[tv], H[tk][tv]);
            }
            if constexpr (STATE_F16) {
#pragma unroll
                for (int tk = 0; tk < 2; ++tk)
#pragma unroll
                    for (int tv = 0; tv < 2; ++tv) H[tk][tv] = wy_unpack8_h(wy_pack8_h_clamp(H[tk][tv]));
            }
        }
        wy_lds_barrier();

        if (row < n) {
            const float4 s4 = *reinterpret_cast<const float4*>(rms_sq + row * 4);
            const float inv = rsqrtf((s4.x + s4.y + s4.z + s4.w) * (1.f / 128.f) + a.norm_eps);
            const float4 nf0 = *reinterpret_cast<const float4*>(a.norm_w + vn0 + half * 8);
            const float4 nf1 = *reinterpret_cast<const float4*>(a.norm_w + vn0 + half * 8 + 4);
            const float4 nf2 = *reinterpret_cast<const float4*>(a.norm_w + vn0 + 16 + half * 8);
            const float4 nf3 = *reinterpret_cast<const float4*>(a.norm_w + vn0 + 16 + half * 8 + 4);
            const float nw0[8] = {nf0.x, nf0.y, nf0.z, nf0.w, nf1.x, nf1.y, nf1.z, nf1.w};
            const float nw1[8] = {nf2.x, nf2.y, nf2.z, nf2.w, nf3.x, nf3.y, nf3.z, nf3.w};
            const f32x8 zv0 = wy_unpack8_act(zraw0, a.kind);
            const f32x8 zv1 = wy_unpack8_act(zraw1, a.kind);
            f32x8 ov0, ov1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float g0 = wy_round_act(a.sigmoid_gate ? wy_sig2(zv0[j]) : wy_silu2(zv0[j]), a.kind);
                const float g1 = wy_round_act(a.sigmoid_gate ? wy_sig2(zv1[j]) : wy_silu2(zv1[j]), a.kind);
                ov0[j] = oo[0][j] * inv * nw0[j] * g0;
                ov1[j] = oo[1][j] * inv * nw1[j] * g1;
            }
            const u32x4 p0 = wy_pack8_act(ov0, a.kind);
            const u32x4 p1 = wy_pack8_act(ov1, a.kind);
            if constexpr (FUSE_ROT) {
                *reinterpret_cast<u32x4*>(bufW + row * DV + vn0 + half * 8) = p0;
                *reinterpret_cast<u32x4*>(bufW + row * DV + vn0 + 16 + half * 8) = p1;
            } else {
                __builtin_nontemporal_store(p0, reinterpret_cast<u32x4*>(out16 + io_at));
                __builtin_nontemporal_store(p1, reinterpret_cast<u32x4*>(out16 + io_at + 16));
            }
        }
        if constexpr (FUSE_ROT) {
            wy_lds_barrier();
            // 16 waves x 2 halves = 32 rows/iter -> 2 iters cover all 64 rows with 128-bit u32x4 NT stores!
            const int col8 = l16 * 8;
            const f32x8 su = wy_unpack8_h(*reinterpret_cast<const u32x4*>(a.suh + static_cast<size_t>(hv) * DV + col8));
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int rr = wave * 4 + ri * 2 + half;
                if (rr < n) {
                    const f32x8 xv = wy_unpack8_act(*reinterpret_cast<const u32x4*>(bufW + rr * DV + col8), a.kind);
                    const u32x4 rot = wy_fwht128_8(xv * su, l16);
                    __builtin_nontemporal_store(
                        rot, reinterpret_cast<u32x4*>(out16 + (static_cast<size_t>(r0_sub + rr) * a.value_heads + hv) * DV + col8));
                }
            }
        }
        if (c + 1 < total_chunks) wy_lds_barrier();
    }
    {
        if constexpr (STATE_F16) {
            uint16_t* so = reinterpret_cast<uint16_t*>(a.state) + static_cast<size_t>(hv) * DV * DK;
#pragma unroll
            for (int tv = 0; tv < 2; ++tv) {
                const int dv = h_wv * 32 + tv * 16 + l16;
#pragma unroll
                for (int tk = 0; tk < 2; ++tk) {
                    const int dk = h_wk * 32 + tk * 16 + half * 8;
                    *reinterpret_cast<u32x4*>(so + static_cast<size_t>(dv) * DK + dk) = wy_pack8_h_clamp(H[tk][tv]);
                }
            }
        } else {
            float* so = a.state + static_cast<size_t>(hv) * DV * DK;
#pragma unroll
            for (int tv = 0; tv < 2; ++tv) {
                const int dv = h_wv * 32 + tv * 16 + l16;
#pragma unroll
                for (int tk = 0; tk < 2; ++tk) {
                    const int dk = h_wk * 32 + tk * 16 + half * 8;
                    *reinterpret_cast<float4*>(so + static_cast<size_t>(dv) * DK + dk) =
                        make_float4(H[tk][tv][0], H[tk][tv][1], H[tk][tv][2], H[tk][tv][3]);
                    *reinterpret_cast<float4*>(so + static_cast<size_t>(dv) * DK + dk + 4) =
                        make_float4(H[tk][tv][4], H[tk][tv][5], H[tk][tv][6], H[tk][tv][7]);
                }
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace rocm
}  // namespace tf

// Stage 2: Chunked FP32 recurrence + fused gated RMSNorm epilogue (BV=128, 512T, 64 KiB LDS, 8 waves/SIMD).
extern "C" __global__ void __launch_bounds__(512)
tf_gdn_wy_rec(tf::rocm::WyRecArgs a) {
    tf::rocm::wy_rec_body<false, false>(a);
}

// Stage 2 + EXL3 out_proj input rotation (bit-exact 128-point FWHT -> fp16 xh, skips standalone tf_exl3_rot_in).
extern "C" __global__ void __launch_bounds__(512)
tf_gdn_wy_rec_rot(tf::rocm::WyRecArgs a) {
    tf::rocm::wy_rec_body<true, false>(a);
}

// Stage 2 with FP16 recurrent state storage (64-token chunk boundary fp16 rounding for exact chunk invariance).
extern "C" __global__ void __launch_bounds__(512)
tf_gdn_wy_rec_f16(tf::rocm::WyRecArgs a) {
    tf::rocm::wy_rec_body<false, true>(a);
}

// Stage 2 with FP16 recurrent state storage + EXL3 out_proj input rotation.
extern "C" __global__ void __launch_bounds__(512)
tf_gdn_wy_rec_rot_f16(tf::rocm::WyRecArgs a) {
    tf::rocm::wy_rec_body<true, true>(a);
}
