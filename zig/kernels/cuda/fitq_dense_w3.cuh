// Direct-from-sW dense prefill kernels (0 spills sm_80/86, 1-pass st_cs4 BF16 epilogue, L2 raster, Split-K).
#pragma once
#include "fitq_moe_w3.cuh"

namespace tf_fitq {

template <int GRP = 8>
FQ_DEV void w3_raster_2d(int bid, int nblocks, int ntb, int& gb, int& tb) {
    const int grp_tiles = GRP * ntb;
    const int gid = bid / grp_tiles;
    const int g0 = gid * GRP;
    const int gsz = min(GRP, nblocks - g0);
    const int rem = bid - gid * grp_tiles;
    tb = rem / gsz;
    gb = g0 + (rem - tb * gsz);
}

// Bit-exact 8-row in-register FWHT (stages row^1, row^2, row^4) matching fwht_out(z, lane, bo).
FQ_DEV void w4_fwht8_reg(float (&z)[8], int bo) {
    float a, b;
    if (bo >= 2) {
#pragma unroll
        for (int q = 0; q < 8; q += 2) { a = z[q]; b = z[q + 1]; z[q] = fadd(a, b); z[q + 1] = fsub(a, b); }
    }
    if (bo >= 4) {
#pragma unroll
        for (int q = 0; q < 8; q += 4) {
            a = z[q]; b = z[q + 2]; z[q] = fadd(a, b); z[q + 2] = fsub(a, b);
            a = z[q + 1]; b = z[q + 3]; z[q + 1] = fadd(a, b); z[q + 3] = fsub(a, b);
        }
    }
    if (bo >= 8) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            a = z[q]; b = z[q + 4];
            z[q] = fadd(b, a);
            z[q + 4] = fadd(a, fneg_if(b, 1u));
        }
    }
}

FQ_DEV void epi_a8_rows_sb_cs(const Seg& s, int n, int row0, uint2 sv, uint32_t sb, float cx, float mg, int lane, int4 v) {
    float z[4] = {epi_z(v.x, cx, mg, uint16_t(sv.x)), epi_z(v.y, cx, mg, uint16_t(sv.x >> 16)),
                  epi_z(v.z, cx, mg, uint16_t(sv.y)), epi_z(v.w, cx, mg, uint16_t(sv.y >> 16))};
    fwht_out(z, lane, s.bo);
    if (row0 >= s.N) return;
#pragma unroll
    for (int q = 0; q < 4; ++q) z[q] = fneg_if(z[q], (sb >> q) & 1u);
    w3_st_cs2(reinterpret_cast<uint2*>(s.out + size_t(n) * s.ldo + row0),
              make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                         uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16)));
}

template <int VAR>
FQ_DEV void w4_sI_epi(const Seg& s, uint8_t* sbase, int blk, int tb0, int nth, int tid, int lane, int w, int g, int t, int wr, int wc, bool wact, const int (&acc)[4][4][4]) {
    int* sI = reinterpret_cast<int*>(sbase);
    const int row0 = blk * 128 + 4 * lane;
    uint2 sv = make_uint2(0u, 0u);
    uint32_t sb = 0;
    float2* sTok = nullptr;
    if constexpr (VAR == V_FULL) {
        sv = epi_scales(s, row0);
        sb = epi_signs(s, row0);
        sTok = reinterpret_cast<float2*>(sbase + 33792);
        if (tid < 128) {
            float2 tk = make_float2(0.0f, 0.0f);
            if (tid < nth) {
                const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
                tk = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
            }
            sTok[tid] = tk;
        }
        __syncthreads();
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int base_tok = 64 * half;
        if (base_tok < nth) {
            if ((wc >> 1) == half && wact) {
                const int ltok0 = 32 * (wc & 1);
#pragma unroll
                for (int i = 0; i < 4; ++i) for (int n = 0; n < 4; ++n) for (int r = 0; r < 4; ++r) {
                    const int R = mrow(4 * wr + i, g, r >> 1), ltok = ltok0 + 8 * n + 2 * t + (r & 1);
                    if (base_tok + ltok < nth) sI[ltok * 132 + R] = acc[i][n][r];
                }
            }
            __syncthreads();
#pragma unroll 4
            for (int tt = 0; tt < 8; ++tt) {
                const int ltok = 8 * w + tt, tok = base_tok + ltok;
                if (tok >= nth) break;
                const int4 v = *reinterpret_cast<const int4*>(sI + ltok * 132 + 4 * lane);
                if constexpr (VAR == V_ACC) *reinterpret_cast<int4*>(s.acc + size_t(tb0 + tok) * s.n128 + blk * 128 + 4 * lane) = v;
                else epi_a8_rows_sb_cs(s, tb0 + tok, row0, sv, sb, sTok[tok].x, sTok[tok].y, lane, v);
            }
            if (half == 0) __syncthreads();
        }
    }
}


// Upgraded 8-warp (256t) 2x4 direct plain8 / pre1c with 1-pass st_cs4 BF16 epilogue + L2 raster (48 KiB, 0 spills).
template <int VAR, bool DIRECT_P8>
FQ_DEV void gpre_dense_w3_2x4_body(const Seg* __restrict__ segs, int nseg, int rows, const uint4* __restrict__ tab, int nch2) {
    constexpr int CK = 64, BROW = 64, TT = 128, STAGES = 3;
    constexpr int A_BYTES = 128 * CK, B_BYTES = TT * BROW, STAGE = A_BYTES + B_BYTES;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;
    if (nseg <= 0 || rows <= 0) return;
    const int nblocks = segs[nseg - 1].b0 + segs[nseg - 1].n128 / 128;
    const int ntb = (rows + TT - 1) / TT;
    if (int(blockIdx.x) >= nblocks * ntb) return;
    int gb, tb;
    w3_raster_2d<8>(int(blockIdx.x), nblocks, ntb, gb, tb);
    const Seg* sp = segs + seg_at(segs, nseg, gb);
    const int blk = gb - sp->b0, tb0 = tb * TT, nth = min(TT, rows - tb0);
    const int nh = sp->kt;
    const bool wact = 32 * wc < nth;
    auto sA = [&](int st) { return reinterpret_cast<uint4*>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + A_BYTES; };
    const uint4* atab = DIRECT_P8 ? (reinterpret_cast<const uint4*>(sp->w) + size_t(blk) * nh * 512)
                                  : (tab + size_t(gb) * nch2 * 1024);
    const int r0 = tid >> 2, c16 = tid & 3;
    const uint8_t* gsrc0;
    const uint8_t* gsrc1;
    bool rv0, rv1;
    {
        const int* tok_in = sp->tok_in;
        const int ldx = sp->ldx;
        const uint8_t* xq = reinterpret_cast<const uint8_t*>(sp->xq) + 16 * c16;
        const int xr0 = r0 < nth ? (tok_in ? tok_in[tb0 + r0] : tb0 + r0) : 0;
        const int xr1 = (r0 + 64) < nth ? (tok_in ? tok_in[tb0 + r0 + 64] : tb0 + r0 + 64) : 0;
        gsrc0 = xq + size_t(xr0) * ldx;
        gsrc1 = xq + size_t(xr1) * ldx;
        rv0 = (r0 < nth);
        rv1 = (r0 + 64 < nth);
    }
    auto stage = [&](int h, int st) {
        if constexpr (DIRECT_P8) {
            const uint4* a = atab + size_t(h) * 512 + tid;
            uint4* d = sA(st) + tid;
            cp_async16(d, a, 16);
            cp_async16(d + 256, a + 256, 16);
        } else {
            const uint4* a = atab + size_t(h >> 1) * 1024 + 2 * (h & 1) * 32;
            uint4* d = sA(st);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int idx = tid + 256 * m;
                cp_async16(d + idx, a + (idx >> 6) * 128 + (idx & 63), 16);
            }
        }
        uint8_t* b = sB(st) + r0 * BROW + 16 * c16;
        cp_async16(b, gsrc0 + 64 * h, rv0 ? 16 : 0);
        cp_async16(b + 64 * BROW, gsrc1 + 64 * h, rv1 ? 16 : 0);
    };
    int acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) for (int n = 0; n < 4; ++n) for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < nh) stage(i, i);
        cp_async_commit();
    }
    int st = 0;
#pragma unroll 1
    for (int h = 0; h < nh; ++h) {
        w3_cp_wait1();
        __syncthreads();
        const int nf = h + STAGES - 1;
        const int nxt = st == 0 ? 2 : st - 1;
        if (nf < nh) stage(nf, nxt);
        cp_async_commit();
        if (wact) {
            const uint4* a4 = sA(st) + (8 * wr) * 32 + lane;
            const uint8_t* sb_c = sB(st) + (32 * wc + g) * BROW + 16 * t;
            uint4 bb[4], u0[4], u1[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) bb[n] = *reinterpret_cast<const uint4*>(sb_c + 8 * n * BROW);
#pragma unroll
            for (int i = 0; i < 4; ++i) { u0[i] = a4[(2 * i) * 32]; u1[i] = a4[(2 * i + 1) * 32]; }
            if constexpr (DIRECT_P8) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a0[4] = {u0[i].x, u1[i].x, u0[i].y, u1[i].y};
#pragma unroll
                    for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a1[4] = {u0[i].z, u1[i].z, u0[i].w, u1[i].w};
#pragma unroll
                    for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a0[4] = {u0[i].x, u0[i].y, u0[i].z, u0[i].w};
#pragma unroll
                    for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a1[4] = {u1[i].x, u1[i].y, u1[i].z, u1[i].w};
#pragma unroll
                    for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
                }
            }
        }
        st = st == 2 ? 0 : st + 1;
    }
    cp_async_wait0();
    __syncthreads();

    const Seg s = *sp;
    if constexpr (VAR == V_FULL) {
        if (s.bo <= 1) {
            float2* sTok = reinterpret_cast<float2*>(sbase + 32768);
            if (tid < TT) {
                float2 tk = make_float2(0.0f, 0.0f);
                if (tid < nth) {
                    const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
                    tk = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
                }
                sTok[tid] = tk;
            }
            __syncthreads();
            const int r_base = blk * 128 + 16 * g + 8 * wr;
            const uint2 sv0 = epi_scales(s, r_base), sv1 = epi_scales(s, r_base + 4);
            const uint32_t sb0 = epi_signs(s, r_base), sb1 = epi_signs(s, r_base + 4);
            const float sc[8] = {
                h2f_bits(uint16_t(sv0.x)), h2f_bits(uint16_t(sv0.x >> 16)),
                h2f_bits(uint16_t(sv0.y)), h2f_bits(uint16_t(sv0.y >> 16)),
                h2f_bits(uint16_t(sv1.x)), h2f_bits(uint16_t(sv1.x >> 16)),
                h2f_bits(uint16_t(sv1.y)), h2f_bits(uint16_t(sv1.y >> 16))
            };
            const uint32_t sbm = sb0 | (sb1 << 4);
            uint32_t* sBF = reinterpret_cast<uint32_t*>(smem);
            const int ucol_b = 8 * g + 4 * wr;
            const int ucol[4] = {w3_bf_ucol(ucol_b), w3_bf_ucol(ucol_b + 1), w3_bf_ucol(ucol_b + 2), w3_bf_ucol(ucol_b + 3)};
            if (wact) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int lt = 32 * wc + 8 * n + 2 * t;
                    if (lt < nth) {
                        const float2 tk0 = sTok[lt];
                        auto pack2 = [&](int v0, int v1, float cx, float mg, int ri) -> uint32_t {
                            float z0 = fneg_if(fmul(fsub(i2f(v0), cx), fmul(mg, sc[ri])), (sbm >> ri) & 1u);
                            float z1 = fneg_if(fmul(fsub(i2f(v1), cx), fmul(mg, sc[ri + 1])), (sbm >> (ri + 1)) & 1u);
                            return uint32_t(f2bf_bits(z0)) | (uint32_t(f2bf_bits(z1)) << 16);
                        };
#pragma unroll
                        for (int i = 0; i < 4; ++i) sBF[lt * 64 + ucol[i]] = pack2(acc[i][n][0], acc[i][n][2], tk0.x, tk0.y, 2 * i);
                        if (lt + 1 < nth) {
                            const float2 tk1 = sTok[lt + 1];
#pragma unroll
                            for (int i = 0; i < 4; ++i) sBF[(lt + 1) * 64 + ucol[i]] = pack2(acc[i][n][1], acc[i][n][3], tk1.x, tk1.y, 2 * i);
                        }
                    }
                }
            }
            __syncthreads();
            const bool aligned16 = ((s.ldo & 7) == 0) && ((reinterpret_cast<uintptr_t>(s.out) & 15) == 0) && ((blk * 128 + 128) <= s.N);
            if (aligned16) {
                const int lt0 = tid >> 4, c4 = tid & 15;
                const int sc4 = c4 ^ (c4 >> 3);
                const int out_col = blk * 128 + 8 * c4;
#pragma unroll 4
                for (int it = 0; it < 8; ++it) {
                    const int tok = lt0 + 16 * it;
                    if (tok >= nth) break;
                    const uint4 v = reinterpret_cast<const uint4*>(sBF + tok * 64)[sc4];
                    st_cs4(reinterpret_cast<uint4*>(s.out + size_t(tb0 + tok) * s.ldo + out_col), v);
                }
            } else {
                const int row0 = blk * 128 + 4 * lane;
                const int u2s = w3_bf_ucol(lane * 2);
                for (int it = 0; it < 16; ++it) {
                    const int tok = w + 8 * it;
                    if (tok >= nth) break;
                    if (row0 < s.N) {
                        const uint2 v = *reinterpret_cast<const uint2*>(sBF + tok * 64 + u2s);
                        w3_st_cs2(reinterpret_cast<uint2*>(s.out + size_t(tb0 + tok) * s.ldo + row0), v);
                    }
                }
            }
            return;
        }
        const bool aligned16 = ((s.ldo & 7) == 0) && ((reinterpret_cast<uintptr_t>(s.out) & 15) == 0) && ((blk * 128 + 128) <= s.N);
        if (aligned16) {
            float2* sTok = reinterpret_cast<float2*>(sbase + 33792);
            if (tid < TT) {
                float2 tk = make_float2(0.0f, 0.0f);
                if (tid < nth) {
                    const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
                    tk = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
                }
                sTok[tid] = tk;
            }
            __syncthreads();
            const int r_base = blk * 128 + 16 * g + 8 * wr;
            const uint2 sv0 = epi_scales(s, r_base), sv1 = epi_scales(s, r_base + 4);
            const float sc[8] = {
                h2f_bits(uint16_t(sv0.x)), h2f_bits(uint16_t(sv0.x >> 16)),
                h2f_bits(uint16_t(sv0.y)), h2f_bits(uint16_t(sv0.y >> 16)),
                h2f_bits(uint16_t(sv1.x)), h2f_bits(uint16_t(sv1.x >> 16)),
                h2f_bits(uint16_t(sv1.y)), h2f_bits(uint16_t(sv1.y >> 16))
            };
            const int lt0 = tid >> 4, c4 = tid & 15, out_col = blk * 128 + 8 * c4;
            const uint32_t osb = s.osign ? ((s.osign[out_col >> 5] >> (out_col & 31)) & 0xFFu) : 0u;
            float* sF = reinterpret_cast<float*>(smem);
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                if (wact) {
#pragma unroll
                    for (int dn = 0; dn < 2; ++dn) {
                        const int n = 2 * pass + dn;
#pragma unroll
                        for (int odd = 0; odd < 2; ++odd) {
                            const int tok = 32 * wc + 8 * n + 2 * t + odd;
                            const int ltok = 16 * wc + 8 * dn + 2 * t + odd;
                            if (tok < nth) {
                                const float2 tk = sTok[tok];
                                float z[8];
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    z[2 * i]     = fmul(fsub(i2f(acc[i][n][0 + odd]), tk.x), fmul(tk.y, sc[2 * i]));
                                    z[2 * i + 1] = fmul(fsub(i2f(acc[i][n][2 + odd]), tk.x), fmul(tk.y, sc[2 * i + 1]));
                                }
                                w4_fwht8_reg(z, s.bo);
                                float* dst = sF + ltok * 132 + 16 * g + 8 * wr;
                                *reinterpret_cast<float4*>(dst)     = make_float4(z[0], z[1], z[2], z[3]);
                                *reinterpret_cast<float4*>(dst + 4) = make_float4(z[4], z[5], z[6], z[7]);
                            }
                        }
                    }
                }
                __syncthreads();
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int ltok = lt0 + 16 * it;
                    const int tok = 32 * (ltok >> 4) + 16 * pass + (ltok & 15);
                    float z[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    if (tok < nth) {
                        const float* row = sF + ltok * 132 + 8 * c4;
                        const float4 f0 = *reinterpret_cast<const float4*>(row);
                        const float4 f1 = *reinterpret_cast<const float4*>(row + 4);
                        z[0]=f0.x; z[1]=f0.y; z[2]=f0.z; z[3]=f0.w; z[4]=f1.x; z[5]=f1.y; z[6]=f1.z; z[7]=f1.w;
                    }
#pragma unroll
                    for (int dl = 1; dl < 16; dl <<= 1) {
                        if (8 * dl >= s.bo) break;
                        const uint32_t up = (c4 & dl) ? 1u : 0u;
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            const float y = __shfl_xor_sync(0xffffffffu, z[q], dl);
                            z[q] = fadd(y, fneg_if(z[q], up));
                        }
                    }
                    if (tok < nth) {
#pragma unroll
                        for (int q = 0; q < 8; ++q) z[q] = fneg_if(z[q], (osb >> q) & 1u);
                        const uint4 pk = make_uint4(
                            uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                            uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16),
                            uint32_t(f2bf_bits(z[4])) | (uint32_t(f2bf_bits(z[5])) << 16),
                            uint32_t(f2bf_bits(z[6])) | (uint32_t(f2bf_bits(z[7])) << 16));
                        st_cs4(reinterpret_cast<uint4*>(s.out + size_t(tb0 + tok) * s.ldo + out_col), pk);
                    }
                }
                if (pass == 0) __syncthreads();
            }
            return;
        }
    }

    w4_sI_epi<VAR>(s, sbase, blk, tb0, nth, tid, lane, w, g, t, wr, wc, wact, acc);
}

// Non-atomic int4 Split-K 8w 2x4 (grid=ntiles*nsplits; sk_buf unzeroed, sk_cnt self-zeroed by last arriver).
template <bool DIRECT_P8>
FQ_DEV void gpre_dense_w3_splitk_2x4_body(const Seg* __restrict__ segs, int nseg, int rows,
                                          const uint4* __restrict__ tab, int nch2,
                                          int nsplits, int* __restrict__ sk_buf, unsigned* __restrict__ sk_cnt) {
    constexpr int CK = 64, BROW = 64, TT = 128, STAGES = 3;
    constexpr int A_BYTES = 128 * CK, B_BYTES = TT * BROW, STAGE = A_BYTES + B_BYTES;
    extern __shared__ uint4 smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;
    if (nseg <= 0 || rows <= 0 || nsplits <= 0) return;
    const int nblocks = segs[nseg - 1].b0 + segs[nseg - 1].n128 / 128;
    const int ntb = (rows + TT - 1) / TT;
    const int ntiles = nblocks * ntb;
    const int tile_id = int(blockIdx.x) / nsplits;
    const int sp = int(blockIdx.x) - tile_id * nsplits;
    if (tile_id >= ntiles) return;
    const int gb = tile_id / ntb, tb = tile_id - gb * ntb;
    const Seg* segp = segs + seg_at(segs, nseg, gb);
    const int blk = gb - segp->b0, tb0 = tb * TT, nth = min(TT, rows - tb0);

    const int nh_tot = segp->kt;
    const bool do_sk = (nsplits > 1) && (nh_tot >= 24);
    if (!do_sk && sp != 0) return;
    const int eff_sp = do_sk ? nsplits : 1;
    const int kts = (nh_tot + eff_sp - 1) / eff_sp;
    const int h0 = sp * kts;
    const int h1 = min(nh_tot, h0 + kts);
    const int nh = max(0, h1 - h0);

    const bool wact = 32 * wc < nth;
    auto sA = [&](int st) { return reinterpret_cast<uint4*>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + A_BYTES; };
    const uint4* atab = DIRECT_P8 ? (reinterpret_cast<const uint4*>(segp->w) + size_t(blk) * nh_tot * 512)
                                  : (tab + size_t(gb) * nch2 * 1024);
    const int r0 = tid >> 2, c16 = tid & 3;
    const uint8_t* gsrc0;
    const uint8_t* gsrc1;
    bool rv0, rv1;
    {
        const int* tok_in = segp->tok_in;
        const int ldx = segp->ldx;
        const uint8_t* xq = reinterpret_cast<const uint8_t*>(segp->xq) + 16 * c16;
        const int xr0 = r0 < nth ? (tok_in ? tok_in[tb0 + r0] : tb0 + r0) : 0;
        const int xr1 = (r0 + 64) < nth ? (tok_in ? tok_in[tb0 + r0 + 64] : tb0 + r0 + 64) : 0;
        gsrc0 = xq + size_t(xr0) * ldx;
        gsrc1 = xq + size_t(xr1) * ldx;
        rv0 = (r0 < nth);
        rv1 = (r0 + 64 < nth);
    }
    auto stage = [&](int h_abs, int st) {
        if constexpr (DIRECT_P8) {
            const uint4* a = atab + size_t(h_abs) * 512 + tid;
            uint4* d = sA(st) + tid;
            cp_async16(d, a, 16);
            cp_async16(d + 256, a + 256, 16);
        } else {
            const uint4* a = atab + size_t(h_abs >> 1) * 1024 + 2 * (h_abs & 1) * 32;
            uint4* d = sA(st);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int idx = tid + 256 * m;
                cp_async16(d + idx, a + (idx >> 6) * 128 + (idx & 63), 16);
            }
        }
        uint8_t* b = sB(st) + r0 * BROW + 16 * c16;
        cp_async16(b, gsrc0 + 64 * h_abs, rv0 ? 16 : 0);
        cp_async16(b + 64 * BROW, gsrc1 + 64 * h_abs, rv1 ? 16 : 0);
    };
    int acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) for (int n = 0; n < 4; ++n) for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < nh) stage(h0 + i, i);
        cp_async_commit();
    }
    int st = 0;
#pragma unroll 1
    for (int h = 0; h < nh; ++h) {
        w3_cp_wait1();
        __syncthreads();
        const int nf = h + STAGES - 1;
        const int nxt = st == 0 ? 2 : st - 1;
        if (nf < nh) stage(h0 + nf, nxt);
        cp_async_commit();
        if (wact) {
            const uint4* a4 = sA(st) + (8 * wr) * 32 + lane;
            const uint8_t* sb_c = sB(st) + (32 * wc + g) * BROW + 16 * t;
            uint4 bb[4], u0[4], u1[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) bb[n] = *reinterpret_cast<const uint4*>(sb_c + 8 * n * BROW);
#pragma unroll
            for (int i = 0; i < 4; ++i) { u0[i] = a4[(2 * i) * 32]; u1[i] = a4[(2 * i + 1) * 32]; }
            if constexpr (DIRECT_P8) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a0[4] = {u0[i].x, u1[i].x, u0[i].y, u1[i].y};
#pragma unroll
                    for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a1[4] = {u0[i].z, u1[i].z, u0[i].w, u1[i].w};
#pragma unroll
                    for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a0[4] = {u0[i].x, u0[i].y, u0[i].z, u0[i].w};
#pragma unroll
                    for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a1[4] = {u1[i].x, u1[i].y, u1[i].z, u1[i].w};
#pragma unroll
                    for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
                }
            }
        }
        st = st == 2 ? 0 : st + 1;
    }
    cp_async_wait0();
    __syncthreads();

    // Direct epilogue when nh_tot < 24 or nsplits == 1 (zero sk_buf round-trip, zero atomics).
    if (!do_sk) {
        w4_sI_epi<V_FULL>(*segp, sbase, blk, tb0, nth, tid, lane, w, g, t, wr, wc, wact, acc);
        return;
    }
    int* sI = reinterpret_cast<int*>(smem);

    // Write this split's non-overlapping int4 slice (ZERO red_add atomics, 16-byte coalesced!)
    int* tile_base = sk_buf + size_t(tile_id) * nsplits * 16384;
    int* my_slice = tile_base + size_t(sp) * 16384;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int base_tok = 64 * half;
        if (base_tok < nth) {
            if ((wc >> 1) == half && wact) {
                const int ltok0 = 32 * (wc & 1);
#pragma unroll
                for (int i = 0; i < 4; ++i) for (int n = 0; n < 4; ++n) for (int r = 0; r < 4; ++r) {
                    const int R = mrow(4 * wr + i, g, r >> 1), ltok = ltok0 + 8 * n + 2 * t + (r & 1);
                    if (base_tok + ltok < nth) sI[ltok * 132 + R] = acc[i][n][r];
                }
            }
            __syncthreads();
#pragma unroll 4
            for (int tt = 0; tt < 8; ++tt) {
                const int ltok = 8 * w + tt, tok = base_tok + ltok;
                if (tok >= nth) break;
                const int4 v = *reinterpret_cast<const int4*>(sI + ltok * 132 + 4 * lane);
                st_cg4(my_slice + size_t(tok) * 128 + 4 * lane, v);
            }
            if (half == 0) __syncthreads();
        }
    }
    __syncthreads();
    unsigned* sflag = reinterpret_cast<unsigned*>(sbase + 33792);
    if (tid == 0) {
        *sflag = (arrive_acq_rel(sk_cnt + tile_id, 1u) + 1u == unsigned(nsplits)) ? 1u : 0u;
    }
    __syncthreads();
    if (*sflag) {
        const Seg s = *segp;
        const int row0 = blk * 128 + 4 * lane;
        const uint2 sv = epi_scales(s, row0);
        const uint32_t sb = epi_signs(s, row0);
        float2* sTok = reinterpret_cast<float2*>(sbase);
        if (tid < nth) {
            const int xr = s.tok_in ? s.tok_in[tb0 + tid] : tb0 + tid;
            sTok[tid] = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
        }
        __syncthreads();
        for (int tg = 0; tg < 16; tg += 4) {
            int4 v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = 16 * w + tg + u;
                v[u] = tok < nth ? ld_cg4(tile_base + size_t(tok) * 128 + 4 * lane) : make_int4(0, 0, 0, 0);
            }
            for (int k = 1; k < nsplits; ++k) {
                int4 p[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int tok = 16 * w + tg + u;
                    p[u] = tok < nth ? ld_cg4(tile_base + size_t(k) * 16384 + size_t(tok) * 128 + 4 * lane) : make_int4(0, 0, 0, 0);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) { v[u].x += p[u].x; v[u].y += p[u].y; v[u].z += p[u].z; v[u].w += p[u].w; }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = 16 * w + tg + u;
                if (tok < nth) {
                    const float2 tk = sTok[tok];
                    epi_a8_rows_sb_cs(s, tb0 + tok, row0, sv, sb, tk.x, tk.y, lane, v[u]);
                }
            }
        }
        if (tid == 0) sk_cnt[tile_id] = 0u;
    }
}

}  // namespace tf_fitq
