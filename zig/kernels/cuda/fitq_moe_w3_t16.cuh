// Compact TOK=16 direct-from-sW MoE prefill kernel.
#pragma once

namespace tf_fitq {

// Compact TOK=16 direct-from-sW MoE kernel (128t, 21.1 KiB SMEM -> occ=6 sm_80 / occ=4 sm_86, 80 regs, 0 spills).
struct Pre4Tok16 {
    static constexpr int TOK = 16, CK = 64, BROW = 64, STAGES = 3;
    static constexpr int W_MAX_T6 = 12 * 512;              // 6144 B (t2..t6)
    static constexpr int B_BYTES = TOK * BROW;             // 1024 B
    static constexpr int STAGE_T6 = W_MAX_T6 + B_BYTES;    // 7168 B
    static constexpr int TOK_OFF_T6 = STAGES * STAGE_T6;   // 21504 B
    static constexpr int SMEM_T6 = TOK_OFF_T6 + TOK * 8 + 16;  // 21648 B
};

template <class Dec, int MN, int BROW>
FQ_DEV void w3_mma_step_tok16(const uint4* __restrict__ sw, int wr, int lane,
                              const uint8_t* __restrict__ sb_c, int wn, int (&acc)[2][2][4]) {
    uint32_t a00[4], a10[4], a01[4], a11[4];
    W3SplitDec<Dec>::decode_all(sw, wr, lane, a00, a10, a01, a11);
    const uint4 b0 = *reinterpret_cast<const uint4*>(sb_c);
    uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (MN >= 2) {
        if (wn > 1) b1 = *reinterpret_cast<const uint4*>(sb_c + 8 * BROW);
    }
    mma_u8(acc[0][0], a00, b0.x, b0.y);
    mma_u8(acc[1][0], a10, b0.x, b0.y);
    mma_u8(acc[0][0], a01, b0.z, b0.w);
    mma_u8(acc[1][0], a11, b0.z, b0.w);
    if constexpr (MN >= 2) {
        if (wn > 1) {
            mma_u8(acc[0][1], a00, b1.x, b1.y);
            mma_u8(acc[1][1], a10, b1.x, b1.y);
            mma_u8(acc[0][1], a01, b1.z, b1.w);
            mma_u8(acc[1][1], a11, b1.z, b1.w);
        }
    }
}

template <class Dec, bool SCATTER, int W_MAX = Pre4Tok16::W_MAX_T6, int STAGES = 3>
FQ_DEV void gpre4_tok16_seg(const Seg* __restrict__ segs, int per_u, int nth, float* __restrict__ y_f32, int ldy,
                            const int* __restrict__ members, const uint16_t* __restrict__ hdn_base) {
    constexpr int TOK = 16, BROW = 64;
    constexpr int B_BYTES = TOK * BROW;
    constexpr int STAGE = W_MAX + B_BYTES;
    constexpr int TOK_OFF = STAGES * STAGE;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int wn = (nth + 7) >> 3;
    int nh;
    const uint4* wbase;
    const uint8_t* gsrc0;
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
        gsrc0 = xq + size_t(xr0) * ldx;
    }

    auto stage_off = [&](int h, int st_off) {
        const int r0 = int(threadIdx.x) >> 2, c16 = int(threadIdx.x) & 3;
        w3_stage_w<Dec, 128>(wbase, h, reinterpret_cast<uint4*>(sbase + st_off));
        if (r0 < 8 * wn) cp_async16(sbase + st_off + W_MAX + r0 * BROW + 16 * c16, gsrc0 + 64 * h, (r0 < nth) ? 16 : 0);
    };

    int acc[2][2][4];
#pragma unroll
    for (int dj = 0; dj < 2; ++dj)
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[dj][n][r] = 0;

    auto step_off = [&](int st_off, auto mn_tag) {
        constexpr int MN = decltype(mn_tag)::value;
        w3_mma_step_tok16<Dec, MN, BROW>(reinterpret_cast<const uint4*>(sbase + st_off), w, lane,
                                         sbase + st_off + W_MAX + g * BROW + 16 * t, wn, acc);
    };

    auto run_loop = [&](auto max_n_tag) {
#pragma unroll
        for (int i = 0; i < STAGES - 1; ++i) {
            if (i < nh) stage_off(i, i * STAGE);
            cp_async_commit();
        }
        if constexpr (STAGES == 3 && W3PrefillTraits<Dec>::USE_UNROLL3_TOK16) {
            int h = 0;
#pragma unroll 1
            for (; h + 2 < nh; h += 3) {
                w3_cp_wait1(); __syncthreads();
                stage_off(h + 2, 2 * STAGE); cp_async_commit();
                step_off(0 * STAGE, max_n_tag);

                w3_cp_wait1(); __syncthreads();
                if (h + 3 < nh) stage_off(h + 3, 0 * STAGE);
                cp_async_commit();
                step_off(1 * STAGE, max_n_tag);

                w3_cp_wait1(); __syncthreads();
                if (h + 4 < nh) stage_off(h + 4, 1 * STAGE);
                cp_async_commit();
                step_off(2 * STAGE, max_n_tag);
            }
            if (h < nh) {
                w3_cp_wait1(); __syncthreads();
                if (h + 2 < nh) stage_off(h + 2, 2 * STAGE);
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
                if constexpr (STAGES == 3) w3_cp_wait1();
                else cp_async_wait0();
                __syncthreads();
                const int nf = h + STAGES - 1;
                const int nxt = (STAGES == 3) ? ((st == 0) ? 2 : (st - 1)) : (st ^ 1);
                if (nf < nh) stage_off(nf, nxt * STAGE);
                cp_async_commit();
                step_off(st * STAGE, max_n_tag);
                st = (STAGES == 3) ? ((st == 2) ? 0 : (st + 1)) : (st ^ 1);
            }
        }
    };

    if (wn <= 1) run_loop(std::integral_constant<int, 1>{});
    else run_loop(std::integral_constant<int, 2>{});

    cp_async_wait0();
    __syncthreads();

    const float2* sTok = reinterpret_cast<const float2*>(sbase + TOK_OFF);
    const int2 meta = *reinterpret_cast<const int2*>(sbase + TOK_OFF + TOK * 8);
    const int si = meta.x, blk = meta.y;
    const Seg s = segs[si];
    const size_t first = SCATTER ? (size_t(s.out - hdn_base) / size_t(s.ldo)) : 0;

    int4* sI4 = reinterpret_cast<int4*>(smem);
    const int row0 = blk * 128 + 4 * lane;
    const uint2 sv = epi_scales(s, row0);
    const uint32_t sb = epi_signs(s, row0);
    const int c4_wr = 4 * g + w;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int lt0 = 8 * n + 2 * t;
        if (lt0 < nth) {
            const int sw0 = (lt0 & 6) >> 1;
            sI4[lt0 * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n][0], acc[0][n][2], acc[1][n][0], acc[1][n][2]);
            if (lt0 + 1 < nth) {
                sI4[(lt0 + 1) * 32 + (c4_wr ^ sw0)] = make_int4(acc[0][n][1], acc[0][n][3], acc[1][n][1], acc[1][n][3]);
            }
        }
    }
    __syncthreads();
#pragma unroll 4
    for (int tt = 0; tt < 4; ++tt) {
        const int tok = w + 4 * tt;
        if (tok >= nth) break;
        const int4 v = sI4[tok * 32 + (lane ^ ((tok & 6) >> 1))];
        const float2 tk = sTok[tok];
        float z[4] = {epi_z(v.x, tk.x, tk.y, uint16_t(sv.x)), epi_z(v.y, tk.x, tk.y, uint16_t(sv.x >> 16)),
                      epi_z(v.z, tk.x, tk.y, uint16_t(sv.y)), epi_z(v.w, tk.x, tk.y, uint16_t(sv.y >> 16))};
        if (s.bo > 1) fwht_out(z, lane, s.bo);
        if (row0 < s.N) {
#pragma unroll
            for (int q = 0; q < 4; ++q) z[q] = fneg_if(z[q], (sb >> q) & 1u);
            if constexpr (SCATTER) {
                const int dst_p = members[first + tok];
                st_cs4(reinterpret_cast<uint4*>(y_f32 + size_t(dst_p) * ldy + row0),
                       make_uint4(f2u(bf2f_bits(f2bf_bits(z[0]))), f2u(bf2f_bits(f2bf_bits(z[1]))),
                                  f2u(bf2f_bits(f2bf_bits(z[2]))), f2u(bf2f_bits(f2bf_bits(z[3])))));
            } else {
                *reinterpret_cast<uint2*>(s.out + size_t(tok) * s.ldo + row0) = make_uint2(
                    uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                    uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
            }
        }
    }
}

}  // namespace tf_fitq
