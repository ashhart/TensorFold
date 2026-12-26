// FITQ zero-plan direct 1-row (1u) routed MoE kernels: all 8 codes, compact 1-row SMEM, direct + inline-fed.
#pragma once
#include "fitq_mix_plan.cuh"

namespace mix10 {

// Initialize tok/sidx for 1-row calls before any early return on sentinel/remote picks.
__device__ __forceinline__ void u1_init_pairs(const tf_fitq::MoePlan& p, int topk) {
    for (int j = threadIdx.x; j < topk; j += blockDim.x) {
        const int ej = p.picks[j];
        p.tok[j] = 0;
        p.sidx[j] = (ej >= 0 && ej < p.experts) ? ej : 0;
    }
}

// Single-row unit kernel: NW warps over k-tiles, compact NW*128*4 B reduction SMEM, exact gx_epi bit-for-bit.
template <class Dec, bool DOWN, int NW, bool PIPE_T56, bool XS>
__device__ __forceinline__ void u1_body(const tf_fitq::MoeSide& m, int pair, int blk, const tf_fitq::MoeW& mw,
                                        const int8_t* xrow, const float* xamax_p, const int* xsum_p,
                                        float* __restrict__ y, int ldy, int* sm) {
    using namespace tf_fitq;
    constexpr int W = Dec::WORDS, WCH = W / 4;
    constexpr bool USE_U4 = dec_fq10_u4<Dec>();
    constexpr bool TWO_ACC = dec_fq10_u4_twoacc<Dec>();
    constexpr bool PIPE = (W <= 32) || (PIPE_T56 && W <= 48);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;

    int acc[FJ][4];
    int accs[TWO_ACC ? FJ : 1][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc[j][r] = 0;
            if constexpr (TWO_ACC) accs[j][r] = 0;
        }

    Seg s0{};
    s0.xq = xrow;
    const U4Lane u4l(s0, 1, lane);
    const bool x_act = USE_U4 ? (g < 2) : (g == 0);

    uint32_t wd[PIPE ? 2 : 1][W];
    uint4 bq[PIPE ? 2 : 1];
    const uint4* base = reinterpret_cast<const uint4*>(mw.w) + size_t(blk) * m.kt * WCH * 32 + lane;
    auto load = [&](int kt, uint32_t (&wv)[W], uint4& b) {
        const uint4* wp = base + size_t(kt) * WCH * 32;
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 v = ldg_stream16(wp + c * 32);
            wv[4 * c] = v.x;
            wv[4 * c + 1] = v.y;
            wv[4 * c + 2] = v.z;
            wv[4 * c + 3] = v.w;
        }
        if (x_act) {
            if constexpr (XS) b = *reinterpret_cast<const uint4*>(xrow + 16 * t + kt * KSPAN);
            else b = ldg_b16(xrow + 16 * t + kt * KSPAN);
        } else {
            b = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto comp = [&](const uint32_t (&wv)[W], const uint4& b) {
        if constexpr (USE_U4) {
            u4_fq10_tile_x<Dec>(acc, accs, wv, u4l, b);
        } else {
#pragma unroll
            for (int f = 0; f < FF; ++f)
#pragma unroll
                for (int j = 0; j < FJ; ++j) {
                    uint32_t a[4];
                    tile_regs<Dec>(wv, j, f, a);
                    mma_u8(acc[j], a, f ? b.z : b.x, f ? b.w : b.y);
                }
        }
    };

    if constexpr (PIPE) {
        if (w < m.kt) load(w, wd[0], bq[0]);
#pragma unroll 1
        for (int kt = w; kt < m.kt; kt += 2 * NW) {
            const int k2 = kt + NW;
            if (k2 < m.kt) load(k2, wd[1], bq[1]);
            comp(wd[0], bq[0]);
            if (k2 < m.kt) {
                if (k2 + NW < m.kt) load(k2 + NW, wd[0], bq[0]);
                comp(wd[1], bq[1]);
            }
        }
    } else {
#pragma unroll 1
        for (int kt = w; kt < m.kt; kt += NW) {
            load(kt, wd[0], bq[0]);
            comp(wd[0], bq[0]);
        }
    }

    if constexpr (USE_U4) {
        if constexpr (TWO_ACC) u4_fq10_fold<Dec>(acc, accs);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int v[2][2];
#pragma unroll
            for (int jj = 0; jj < 2; ++jj)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * q + jj;
                    const int o = __shfl_sync(0xffffffffu, acc[j][2 * h], (lane & ~3) | 3);
                    v[jj][h] = acc[j][2 * h] + (acc[j][2 * h + 1] << 4) - (o << 7);
                }
            if (t == 0)
                *reinterpret_cast<int4*>(sm + w * 128 + 16 * g + 4 * q) =
                    make_int4(v[0][0], v[0][1], v[1][0], v[1][1]);
        }
    } else {
        if (t == 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                *reinterpret_cast<int4*>(sm + w * 128 + 16 * g + 4 * q) =
                    make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
        }
    }
    __syncthreads();
    if (w == 0) {
        int4 v = *reinterpret_cast<const int4*>(sm + 4 * lane);
#pragma unroll
        for (int k = 1; k < NW; ++k) {
            const int4 q = *reinterpret_cast<const int4*>(sm + k * 128 + 4 * lane);
            v.x += q.x;
            v.y += q.y;
            v.z += q.z;
            v.w += q.w;
        }
        const int row0 = blk * 128 + 4 * lane;
        const uint2 sv = row0 < m.n ? *reinterpret_cast<const uint2*>(mw.srow + row0) : make_uint2(0u, 0u);
        const float cx = fmul(mw.c, i2f(*xsum_p)), mg = fmul(*xamax_p, mw.g);
        float z[4] = {epi_z(v.x, cx, mg, uint16_t(sv.x)), epi_z(v.y, cx, mg, uint16_t(sv.x >> 16)),
                      epi_z(v.z, cx, mg, uint16_t(sv.y)), epi_z(v.w, cx, mg, uint16_t(sv.y >> 16))};
        fwht_out(z, lane, mw.bo);
        if (row0 < m.n) {
            if (mw.osign) {
                const uint32_t sb = (mw.osign[row0 >> 5] >> (row0 & 31)) & 15u;
#pragma unroll
                for (int q = 0; q < 4; ++q) z[q] = fneg_if(z[q], (sb >> q) & 1u);
            }
            if constexpr (DOWN) {
                *reinterpret_cast<float4*>(y + size_t(pair) * ldy + row0) =
                    make_float4(bf2f_bits(f2bf_bits(z[0])), bf2f_bits(f2bf_bits(z[1])),
                                bf2f_bits(f2bf_bits(z[2])), bf2f_bits(f2bf_bits(z[3])));
            } else {
                *reinterpret_cast<uint2*>(m.out + size_t(pair) * m.ldo + row0) =
                    make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                               uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16));
            }
        }
    }
}

template <bool DOWN, int NW, bool PIPE_T56, bool XS>
__device__ __forceinline__ void u1_switch(int code, const tf_fitq::MoeSide& m, int pair, int blk,
                                          const tf_fitq::MoeW& mw, const int8_t* xrow, const float* xamax_p,
                                          const int* xsum_p, float* y, int ldy, int* sm) {
    using namespace tf_fitq;
#define TF_FITQ_U1_CASE(ID, DEC) \
    case ID: u1_body<DEC, DOWN, NW, PIPE_T56, XS>(m, pair, blk, mw, xrow, xamax_p, xsum_p, y, ldy, sm); break;
    switch (code) {
        TF_FITQ_U1_CASE(0, SyAv4f4)
        TF_FITQ_U1_CASE(1, SyAvT2p5)
        TF_FITQ_U1_CASE(2, SyAvT3)
        TF_FITQ_U1_CASE(3, Fq10T3p5Gx)
        TF_FITQ_U1_CASE(4, Fq10T4Gx)
        TF_FITQ_U1_CASE(5, Fq10T5Gx)
        TF_FITQ_U1_CASE(6, Fq10T6Gx)
        TF_FITQ_U1_CASE(7, T8)
        TF_FITQ_U1_CASE(8, Fq20Fq2Gx)
        TF_FITQ_U1_CASE(9, Fq20Fq2p5Gx)
        TF_FITQ_U1_CASE(10, Fq20Fq3Gx)
        TF_FITQ_U1_CASE(11, Fq20Fq6Gx)
        TF_FITQ_U1_CASE(12, Fq20Fq5p5Gx)
        default: break;
    }
#undef TF_FITQ_U1_CASE
}

// Direct 1-row dispatch from pre-quantized xq (single_code >= 0 for uniform side, < 0 for mixed).
template <bool DOWN, int NW, bool PIPE_T56>
__device__ __forceinline__ void run_u1_direct(const tf_fitq::MoePlan& p, const tf_fitq::MoeSide& m, float* y, int ldy,
                                              const MoeMix& mx, int topk, int single_code) {
    __shared__ int sm[NW * 128];
    if constexpr (!DOWN) {
        if (blockIdx.x == 0) u1_init_pairs(p, topk);
    }
    const int units = m.n128 / 128;
    const int pair = blockIdx.x / units;
    const int blk = blockIdx.x - pair * units;
    const int e = p.picks[pair];
    if (e < 0 || e >= p.experts) return;
    const int xr = DOWN ? pair : 0;
    const int code = single_code >= 0 ? single_code : int(mx.code[mx.of[e]]);
    const tf_fitq::MoeW mw = m.w[e];
    u1_switch<DOWN, NW, PIPE_T56, false>(code, m, pair, blk, mw, m.xq + size_t(xr) * m.ldx, m.xamax + xr,
                                         m.xsum + xr, y, ldy, sm);
}

// Hardware tanh.approx.f32 softcapped SwiGLU matching ink2fq5::actEvalFast bit-for-bit.
__device__ __forceinline__ float u1_fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint2 u1_ink_act4_fast(const __nv_bfloat16* g, const __nv_bfloat16* u, int k, float gc,
                                                  float inv_gc, float uc, float inv_uc) {
    const uint2 g4 = __ldg(reinterpret_cast<const uint2*>(g + k));
    const uint2 u4 = __ldg(reinterpret_cast<const uint2*>(u + k));
    const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(&g4);
    const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&u4);
    __nv_bfloat16 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float raw = __bfloat162float(gp[i]);
        const float gv = __fmul_rn(gc, u1_fast_tanh(__fmul_rn(raw, inv_gc)));
        const float uv = __fmul_rn(uc, u1_fast_tanh(__fmul_rn(__bfloat162float(up[i]), inv_uc)));
        const float sig = __fmaf_rn(0.5f, u1_fast_tanh(__fmul_rn(0.5f, raw)), 0.5f);
        o[i] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(gv, sig), uv));
    }
    return *reinterpret_cast<const uint2*>(o);
}

// Inline FWHT + int8 quant with ink2fq5::actEvalFast (ACT_KIND == 2), matching tf_ink2moe_act_rot128_8_p5 bit-for-bit.
template <int BS, int NW>
__device__ __forceinline__ void u1_gf_row_sc(const uint16_t* src, int D, const uint32_t* sg, int8_t* dst,
                                             float* amax_out, int* sum_out, float gc, float uc) {
    using namespace tf_fitq;
    constexpr int VL = BS / 32, MAXB = (12 + NW - 1) / NW;
    __shared__ float r_mx[NW];
    __shared__ int r_sum[NW];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nb = D / BS;
    const float inv_gc = 1.0f / gc, inv_uc = 1.0f / uc;
    float x[MAXB][VL];
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < MAXB; ++i) {
        const int blk = w + NW * i, base = blk * BS + lane * VL;
        if (blk >= nb) break;
#pragma unroll
        for (int k = 0; k < VL; k += 4) {
            const uint2 v = u1_ink_act4_fast(reinterpret_cast<const __nv_bfloat16*>(src),
                                             reinterpret_cast<const __nv_bfloat16*>(src) + D, base + k, gc, inv_gc, uc,
                                             inv_uc);
            x[i][k] = bf2f_bits(uint16_t(v.x));
            x[i][k + 1] = bf2f_bits(uint16_t(v.x >> 16));
            x[i][k + 2] = bf2f_bits(uint16_t(v.y));
            x[i][k + 3] = bf2f_bits(uint16_t(v.y >> 16));
        }
        if (sg) {
#pragma unroll
            for (int j = 0; j < VL; ++j) x[i][j] = fneg_if(x[i][j], (sg[(base + j) >> 5] >> ((base + j) & 31)) & 1u);
        }
#pragma unroll
        for (int h = 1; h < VL; h <<= 1)
#pragma unroll
            for (int j = 0; j < VL; ++j)
                if (!(j & h)) {
                    const float a = x[i][j], b = x[i][j + h];
                    x[i][j] = fadd(a, b);
                    x[i][j + h] = fsub(a, b);
                }
#pragma unroll
        for (int dl = 1; dl < 32; dl <<= 1) {
            const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
            for (int j = 0; j < VL; ++j) {
                const float y = __shfl_xor_sync(0xffffffffu, x[i][j], dl);
                x[i][j] = fadd(y, fneg_if(x[i][j], up));
            }
        }
#pragma unroll
        for (int j = 0; j < VL; ++j) {
            const float a = fabsf(x[i][j]);
            m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
        }
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    __syncthreads();
    float amax = r_mx[0];
#pragma unroll
    for (int i = 1; i < NW; ++i) amax = fmaxf(amax, r_mx[i]);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < MAXB; ++i) {
        const int blk = w + NW * i, base = blk * BS + lane * VL;
        if (blk >= nb) break;
#pragma unroll
        for (int k = 0; k < VL; k += 4) {
            uint32_t r[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                r[q] = f2u(fadd(fmul(bad ? 0.f : x[i][k + q], s), 12582912.f));
                sum += int(int8_t(r[q] & 255u));
            }
            *reinterpret_cast<uint32_t*>(dst + base + k) =
                __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
        }
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int tot = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) tot += r_sum[i];
        *amax_out = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *sum_out = tot;
    }
}

// Inline-fed 1-row dispatch (ACT_KIND: 0=rot_in gu, 1=SiLU+rot128 dn, 2=softcap SwiGLU+rot128 dn).
template <bool DOWN, int NW, bool PIPE_T56, int BS, int ACT_KIND>
__device__ __forceinline__ void run_u1_fed(const tf_fitq::MoePlan& p, const tf_fitq::MoeSide& m, float* y, int ldy,
                                           const MoeMix& mx, const tf_fitq::GxFeed& f, float gc, float uc, int topk,
                                           int single_code) {
    extern __shared__ int4 sm_raw[];
    int* sm = reinterpret_cast<int*>(sm_raw);
    int8_t* fx = reinterpret_cast<int8_t*>(sm + NW * 128);
    float* famax = reinterpret_cast<float*>(fx + f.D);
    int* fsum = reinterpret_cast<int*>(famax + 1);
    if constexpr (!DOWN) {
        if (blockIdx.x == 0) u1_init_pairs(p, topk);
    }
    const int units = m.n128 / 128;
    const int pair = blockIdx.x / units;
    const int blk = blockIdx.x - pair * units;
    const int e = p.picks[pair];
    if (e < 0 || e >= p.experts) return;
    const uint32_t* sg = (DOWN && f.isign) ? (f.isign + size_t(e) * f.sstride) : f.isign;
    const uint16_t* src = DOWN ? (f.x + size_t(pair) * f.ldx) : f.x;
    if constexpr (ACT_KIND == 2) {
        u1_gf_row_sc<BS, NW>(src, f.D, sg, fx, famax, fsum, gc, uc);
    } else {
        tf_fitq::gf_row_impl<BS, ACT_KIND, NW>(src, f.D, sg, fx, famax, fsum, gc, uc);
    }
    __syncthreads();
    const int code = single_code >= 0 ? single_code : int(mx.code[mx.of[e]]);
    const tf_fitq::MoeW mw = m.w[e];
    u1_switch<DOWN, NW, PIPE_T56, true>(code, m, pair, blk, mw, fx, famax, fsum, y, ldy, sm);
}

}  // namespace mix10
