// Direct-from-sW MoE prefill: gpre4_w3_seg (4w) and gpre8_w3_seg (8w), plus TOK=16 include.
#pragma once
#include "fitq_moe_w3_dec.cuh"

namespace tf_fitq {

// Direct-from-sW 4x1 MoE prefill (128t, nth <= 64, 0 sA SMEM, 0 spills sm_80/86; reloads Seg after K-loop).
template <class Dec, bool SCATTER, int W_MAX = Pre4W3::W_MAX_T6>
FQ_DEV void gpre4_w3_seg(const Seg* __restrict__ segs, int per_u, int nth, float* __restrict__ y_f32, int ldy,
                         const int* __restrict__ members, const uint16_t* __restrict__ hdn_base) {
    constexpr int TOK = 64, BROW = 64, STAGES = 3;
    constexpr int B_BYTES = TOK * BROW;
    constexpr int STAGE = W_MAX + B_BYTES;
    constexpr int TOK_OFF = STAGES * STAGE;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const uint32_t wn_cp = uint32_t((nth + 7) >> 3) |
                           (((tid >> 2) < nth ? 16u : 0u) << 4) |
                           ((((tid >> 2) + 32) < nth ? 16u : 0u) << 12);
    int nh;
    const uint4* wbase;
    const uint8_t* gsrc0;
    const uint8_t* gsrc1;
    {
        float2* sTok = reinterpret_cast<float2*>(sbase + TOK_OFF);
        int2* sMeta = reinterpret_cast<int2*>(sbase + TOK_OFF + TOK * 8);
        const int si = int(blockIdx.x) / per_u;
        const int blk = int(blockIdx.x) - si * per_u;
        if (tid == 0) sMeta[0] = make_int2(si, blk);
        const Seg* sp = segs + si;
        nh = sp->kt;
        if (tid < nth) {
            const int* tok_in = sp->tok_in;
            const int xr = tok_in ? tok_in[tid] : tid;
            sTok[tid] = make_float2(fmul(sp->c, i2f(sp->xsum[xr])), fmul(sp->xamax[xr], sp->g));
        } else if (tid < TOK) {
            sTok[tid] = make_float2(0.0f, 0.0f);
        }
        constexpr int WCH = Dec::WORDS / 4;
        wbase = reinterpret_cast<const uint4*>(sp->w) + size_t(blk) * nh * WCH * 32;
        const int r0 = tid >> 2, c16 = tid & 3;
        const int* tok_in = sp->tok_in;
        const int ldx = sp->ldx;
        const uint8_t* xq = reinterpret_cast<const uint8_t*>(sp->xq) + 16 * c16;
        const int xr0 = r0 < nth ? (tok_in ? tok_in[r0] : r0) : 0;
        const int xr1 = (r0 + 32) < nth ? (tok_in ? tok_in[r0 + 32] : (r0 + 32)) : 0;
        gsrc0 = xq + size_t(xr0) * ldx;
        gsrc1 = xq + size_t(xr1) * ldx;
    }

    auto stage_off = [&](int h, int st_off, auto mn_tag) {
        constexpr int MN = decltype(mn_tag)::value;
        const int r0 = int(threadIdx.x) >> 2, c16 = int(threadIdx.x) & 3;
        w3_stage_w<Dec, 128>(wbase, h, reinterpret_cast<uint4*>(sbase + st_off));
        uint8_t* b = sbase + st_off + W_MAX + r0 * BROW + 16 * c16;
        const int wn = int(wn_cp & 15u);
        if constexpr (MN > 4) {
            cp_async16(b, gsrc0 + 64 * h, 16);
            cp_async16(b + 32 * BROW, gsrc1 + 64 * h, int((wn_cp >> 12) & 31u));
        } else {
            if (r0 < 8 * wn) cp_async16(b, gsrc0 + 64 * h, int((wn_cp >> 4) & 31u));
        }
    };

    int acc[2][8][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;

    auto step_off = [&](int st_off, auto mn_tag) {
        constexpr int MN = decltype(mn_tag)::value;
        constexpr int MIN_WN = (MN > 4) ? 5 : 1;
        w3_mma_step_2x<Dec, MN, BROW, MIN_WN>(reinterpret_cast<const uint4*>(sbase + st_off), w, lane,
                                              sbase + st_off + W_MAX + g * BROW + 16 * t, int(wn_cp & 15u), acc);
    };

    auto run_loop = [&](auto max_n_tag) {
        if (0 < nh) stage_off(0, 0 * STAGE, max_n_tag);
        cp_async_commit();
        if (1 < nh) stage_off(1, 1 * STAGE, max_n_tag);
        cp_async_commit();
        constexpr int MN_LOOP = decltype(max_n_tag)::value;
        if constexpr (MN_LOOP > 4 && W3PrefillTraits<Dec>::USE_UNROLL3_PRE4) {
            int h = 0;
#pragma unroll 1
            for (; h + 2 < nh; h += 3) {
                w3_cp_wait1(); __syncthreads();
                stage_off(h + 2, 2 * STAGE, max_n_tag); cp_async_commit();
                step_off(0 * STAGE, max_n_tag);

                w3_cp_wait1(); __syncthreads();
                if (h + 3 < nh) stage_off(h + 3, 0 * STAGE, max_n_tag);
                cp_async_commit();
                step_off(1 * STAGE, max_n_tag);

                w3_cp_wait1(); __syncthreads();
                if (h + 4 < nh) stage_off(h + 4, 1 * STAGE, max_n_tag);
                cp_async_commit();
                step_off(2 * STAGE, max_n_tag);
            }
            if (h < nh) {
                w3_cp_wait1(); __syncthreads();
                if (h + 2 < nh) stage_off(h + 2, 2 * STAGE, max_n_tag);
                cp_async_commit();
                step_off(0 * STAGE, max_n_tag);
                ++h;
            }
            if (h < nh) {
                w3_cp_wait1(); __syncthreads();
                cp_async_commit();
                step_off(1 * STAGE, max_n_tag);
            }
        } else {
            int st = 0;
#pragma unroll 1
            for (int h = 0; h < nh; ++h) {
                w3_cp_wait1();
                __syncthreads();
                const int nf = h + STAGES - 1;
                const int nxt = (st == 0) ? 2 : (st - 1);
                if (nf < nh) stage_off(nf, nxt * STAGE, max_n_tag);
                cp_async_commit();
                step_off(st * STAGE, max_n_tag);
                st = (st == 2) ? 0 : (st + 1);
            }
        }
    };

    const int wn0 = int(wn_cp & 15u);
    if (wn0 == 1) run_loop(std::integral_constant<int, 1>{});
    else if (wn0 == 2) run_loop(std::integral_constant<int, 2>{});
    else if (wn0 <= 4) run_loop(std::integral_constant<int, 4>{});
    else run_loop(std::integral_constant<int, 8>{});

    cp_async_wait0();
    __syncthreads();

    const float2* sTok = reinterpret_cast<const float2*>(sbase + TOK_OFF);
    const int2 meta = *reinterpret_cast<const int2*>(sbase + TOK_OFF + TOK * 8);
    const int si = meta.x, blk = meta.y;
    const Seg s = segs[si];
    const int nth_e = min(TOK, s.ntok);
    const size_t first = SCATTER ? (size_t(s.out - hdn_base) / size_t(s.ldo)) : 0;

    int4* sI4 = reinterpret_cast<int4*>(smem);
    const int row0 = blk * 128 + 4 * lane;
    const uint2 sv = epi_scales(s, row0);
    const uint32_t sb = epi_signs(s, row0);
    const int c4_wr = 4 * g + w;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int btok = 32 * half;
        if (btok < nth_e) {
#pragma unroll
            for (int dn = 0; dn < 4; ++dn) {
                const int n_idx = 4 * half + dn;
                const int lt0 = 8 * dn + 2 * t;
                if (btok + lt0 < nth_e) {
                    const int sw0 = (lt0 & 6) >> 1;
                    sI4[lt0 * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n_idx][0], acc[0][n_idx][2], acc[1][n_idx][0], acc[1][n_idx][2]);
                    if (btok + lt0 + 1 < nth_e) {
                        sI4[(lt0 + 1) * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n_idx][1], acc[0][n_idx][3], acc[1][n_idx][1], acc[1][n_idx][3]);
                    }
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int tt = 0; tt < 8; ++tt) {
                const int lt = w + 4 * tt;
                const int tok = btok + lt;
                if (tok >= nth_e) break;
                const int4 v = sI4[lt * 32 + (lane ^ ((lt & 6) >> 1))];
                const float2 tk = sTok[tok];
                epi_a8_rf_out<SCATTER>(s, tok, row0, sv, sb, tk.x, tk.y, lane, v, s.bo <= 1, y_f32, ldy,
                                       SCATTER ? members[first + tok] : 0);
            }
            if (half == 0 && 32 < nth_e) __syncthreads();
        }
    }
}

// Direct-from-sW 4x2 Balanced MoE prefill (256 threads, 8 warps, nth <= 128, 0 sA SMEM, 0 spills, 0 stack frame).
template <class Dec, bool SCATTER, int W_MAX = Pre8W3::W_MAX_T6>
FQ_DEV void gpre8_w3_seg(const Seg* __restrict__ sp, int blk, int nth, float* __restrict__ y_f32, int ldy,
                         const int* __restrict__ members, const uint16_t* __restrict__ hdn_base) {
    constexpr int TOK = 128, BROW = 64, STAGES = 3;
    constexpr int B_BYTES = TOK * BROW;
    constexpr int STAGE = W_MAX + B_BYTES;
    constexpr int TOK_OFF = STAGES * STAGE;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    float2* sTok = reinterpret_cast<float2*>(sbase + TOK_OFF);
    uint32_t* sOff = reinterpret_cast<uint32_t*>(sbase + TOK_OFF + TOK * 8);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int wr = w & 3, wc = w >> 2;
    const int g = lane >> 2, t = lane & 3;
    const int nh = sp->kt;

    const int tok_split = min(64, ((nth + 15) >> 4) << 3);
    const int wc_tok0 = wc ? tok_split : 0;
    const int wc_ntok = wc ? max(0, nth - tok_split) : min(nth, tok_split);
    const int wn = (wc_ntok + 7) >> 3;

    if (tid < TOK) {
        const int* tok_in = sp->tok_in;
        const int xr = tid < nth ? (tok_in ? tok_in[tid] : tid) : 0;
        sOff[tid] = uint32_t(xr) * uint32_t(sp->ldx);
        if (tid < nth) sTok[tid] = make_float2(fmul(sp->c, i2f(sp->xsum[xr])), fmul(sp->xamax[xr], sp->g));
        else sTok[tid] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    auto sW = [&](int st) { return reinterpret_cast<uint4*>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + W_MAX; };

    constexpr int WCH = Dec::WORDS / 4;
    const uint4* wbase = reinterpret_cast<const uint4*>(sp->w) + size_t(blk) * nh * WCH * 32;

    const int r0 = tid >> 2, c16 = tid & 3;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(sp->xq) + 16 * c16;
    const uint8_t* gsrc0 = xb + sOff[r0];
    const uint8_t* gsrc1 = xb + sOff[r0 + 64];
    const bool rv0 = (r0 < nth), rv1 = (r0 + 64 < nth);

    auto stage = [&](int h, int st) {
        w3_stage_w<Dec, 256>(wbase, h, sW(st));
        uint8_t* b = sB(st) + r0 * BROW + 16 * c16;
        cp_async16(b, gsrc0 + 64 * h, rv0 ? 16 : 0);
        if (64 < nth) cp_async16(b + 64 * BROW, gsrc1 + 64 * h, rv1 ? 16 : 0);
    };

    int acc[2][8][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;

#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < nh) stage(i, i);
        cp_async_commit();
    }

    const int max_wn = (tok_split + 7) >> 3;
    auto run_loop = [&](auto max_n_tag) {
        constexpr int MN = decltype(max_n_tag)::value;
        int st = 0;
#pragma unroll 1
        for (int h = 0; h < nh; ++h) {
            w3_cp_wait1();
            __syncthreads();
            const int nf = h + STAGES - 1;
            const int nxt = (st == 0) ? 2 : (st - 1);
            if (nf < nh) stage(nf, nxt);
            cp_async_commit();
            if (wn > 0) w3_mma_step_2x<Dec, MN, BROW>(sW(st), wr, lane, sB(st) + (wc_tok0 + g) * BROW + 16 * t, wn, acc);
            st = (st == 2) ? 0 : (st + 1);
        }
    };

    if (max_wn <= 4) run_loop(std::integral_constant<int, 4>{});
    else if (max_wn <= 6) run_loop(std::integral_constant<int, 6>{});
    else run_loop(std::integral_constant<int, 8>{});

    cp_async_wait0();
    __syncthreads();

    const Seg s = *sp;
    const size_t first = SCATTER ? (size_t(s.out - hdn_base) / size_t(s.ldo)) : 0;

    int4* sI4 = reinterpret_cast<int4*>(smem);
    const int row0 = blk * 128 + 4 * lane;
    const uint2 sv = epi_scales(s, row0);
    const uint32_t sb = epi_signs(s, row0);
    const int c4_wr = 4 * g + wr;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int btok = half ? tok_split : 0;
        const int hntok = half ? max(0, nth - tok_split) : min(nth, tok_split);
        if (hntok > 0) {
            if (wc == half && wn > 0) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const int lt0 = 8 * n + 2 * t;
                    if (lt0 < hntok) {
                        const int sw0 = (lt0 & 6) >> 1;
                        sI4[lt0 * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n][0], acc[0][n][2], acc[1][n][0], acc[1][n][2]);
                        if (lt0 + 1 < hntok) {
                            sI4[(lt0 + 1) * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n][1], acc[0][n][3], acc[1][n][1], acc[1][n][3]);
                        }
                    }
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int tt = 0; tt < 8; ++tt) {
                const int lt = w + 8 * tt;
                if (lt >= hntok) break;
                const int4 v = sI4[lt * 32 + (lane ^ ((lt & 6) >> 1))];
                const float2 tk = sTok[btok + lt];
                epi_a8_rf_out<SCATTER>(s, btok + lt, row0, sv, sb, tk.x, tk.y, lane, v, s.bo <= 1, y_f32, ldy,
                                       SCATTER ? members[first + btok + lt] : 0);
            }
            if (half == 0) __syncthreads();
        }
    }
}

}  // namespace tf_fitq

#include "fitq_moe_w3_t16.cuh"
