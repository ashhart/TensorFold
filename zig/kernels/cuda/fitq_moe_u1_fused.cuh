// Fused M=1 routed MoE helpers (inline rot2048, gate_up, and overlapped SiLU/rot256 down).
#pragma once

namespace {

__device__ __forceinline__ void w5_rot2048_4w(const uint16_t* __restrict__ src, const uint32_t* __restrict__ isign,
                                              float* __restrict__ sm_f, int8_t* __restrict__ fx,
                                              float* __restrict__ famax, int* __restrict__ fsum,
                                              float* __restrict__ r_mx, int* __restrict__ r_sum) {
    using namespace tf_fitq;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, base = tid * 16;
    float x[16];
    {
        const uint4* p4 = reinterpret_cast<const uint4*>(src + base);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint4 u = __ldg(p4 + k);
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[8 * k + 2 * i] = bf2f_bits(uint16_t(ww[i]));
                x[8 * k + 2 * i + 1] = u2f(ww[i] & 0xFFFF0000u);
            }
        }
    }
    if (isign) {
        const uint32_t sw = __ldg(isign + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
#pragma unroll
    for (int h = 1; h < 16; h <<= 1)
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
            x[j] = fadd(y, fneg_if(x[j], up));
        }
    }
    float4* bsm4 = reinterpret_cast<float4*>(sm_f);
#pragma unroll
    for (int c = 0; c < 4; ++c) bsm4[(w * 4 + c) * 32 + lane] = make_float4(x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]);
    rbar(128);
    const float4 v0 = bsm4[(0 * 4 + w) * 32 + lane], v1 = bsm4[(1 * 4 + w) * 32 + lane];
    const float4 v2 = bsm4[(2 * 4 + w) * 32 + lane], v3 = bsm4[(3 * 4 + w) * 32 + lane];
    const float a0[4] = {v0.x, v0.y, v0.z, v0.w}, a1[4] = {v1.x, v1.y, v1.z, v1.w};
    const float a2[4] = {v2.x, v2.y, v2.z, v2.w}, a3[4] = {v3.x, v3.y, v3.z, v3.w};
    float y0[4], y1[4], y2[4], y3[4], m = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float p0 = fadd(a0[i], a1[i]), p1 = fsub(a0[i], a1[i]);
        const float p2 = fadd(a2[i], a3[i]), p3 = fsub(a2[i], a3[i]);
        y0[i] = fadd(p0, p2); y1[i] = fadd(p1, p3); y2[i] = fsub(p0, p2); y3[i] = fsub(p1, p3);
        const float f0 = fabsf(y0[i]), f1 = fabsf(y1[i]), f2 = fabsf(y2[i]), f3 = fabsf(y3[i]);
        m = fmaxf(m, f0 == f0 ? f0 : __int_as_float(0x7F800000));
        m = fmaxf(m, f1 == f1 ? f1 : __int_as_float(0x7F800000));
        m = fmaxf(m, f2 == f2 ? f2 : __int_as_float(0x7F800000));
        m = fmaxf(m, f3 == f3 ? f3 : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    rbar(128);
    const float amax = fmaxf(fmaxf(r_mx[0], r_mx[1]), fmaxf(r_mx[2], r_mx[3]));
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    auto q4 = [&](const float (&yv)[4], int dst_off) {
        uint32_t r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            r[q] = f2u(fadd(fmul(bad ? 0.f : yv[q], s), 12582912.f));
            sum += int(int8_t(r[q] & 255u));
        }
        *reinterpret_cast<uint32_t*>(fx + dst_off) =
            __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    };
    const int off = lane * 16 + w * 4;
    q4(y0, 0 * 512 + off); q4(y1, 1 * 512 + off); q4(y2, 2 * 512 + off); q4(y3, 3 * 512 + off);
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(128);
    if (tid == 0) {
        *famax = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *fsum = r_sum[0] + r_sum[1] + r_sum[2] + r_sum[3];
    }
}

__device__ __forceinline__ void w5_rot128_4w(const uint16_t* __restrict__ src, const uint32_t* __restrict__ isign,
                                              int8_t* __restrict__ fx, float* __restrict__ famax, int* __restrict__ fsum,
                                              float* __restrict__ r_mx, int* __restrict__ r_sum) {
    using namespace tf_fitq;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, base = tid * 16;
    float x[16];
    {
        const uint4* p4 = reinterpret_cast<const uint4*>(src + base);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint4 u = __ldg(p4 + k);
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[8 * k + 2 * i] = bf2f_bits(uint16_t(ww[i]));
                x[8 * k + 2 * i + 1] = u2f(ww[i] & 0xFFFF0000u);
            }
        }
    }
    if (isign) {
        const uint32_t sw = __ldg(isign + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
#pragma unroll
    for (int h = 1; h < 16; h <<= 1)
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < 8; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
            x[j] = fadd(y, fneg_if(x[j], up));
        }
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    rbar(128);
    const float amax = fmaxf(fmaxf(r_mx[0], r_mx[1]), fmaxf(r_mx[2], r_mx[3]));
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t pk[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            r[q] = f2u(fadd(fmul(bad ? 0.f : x[4 * k + q], s), 12582912.f));
            sum += int(int8_t(r[q] & 255u));
        }
        pk[k] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    *reinterpret_cast<uint4*>(fx + base) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(128);
    if (tid == 0) {
        *famax = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *fsum = r_sum[0] + r_sum[1] + r_sum[2] + r_sum[3];
    }
}

template <int BS>
__device__ __forceinline__ void w5_act_rot_2w(const uint16_t* __restrict__ hgu_row, const uint32_t* __restrict__ sg,
                                              int8_t* __restrict__ fx, float* __restrict__ famax, int* __restrict__ fsum,
                                              float* __restrict__ r_mx, int* __restrict__ r_sum) {
    static_assert(BS == 128 || BS == 256, "w5_act_rot_2w requires BS=128 or 256");
    using namespace tf_fitq;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, base = tid * 8;
    const __nv_bfloat16* g = reinterpret_cast<const __nv_bfloat16*>(hgu_row);
    const __nv_bfloat16* u = g + 512;
    float x[8];
#pragma unroll
    for (int k = 0; k < 8; k += 4) {
        const uint2 v = tf_q35::mlp_act4(g, u, base + k);
        x[k] = bf2f_bits(uint16_t(v.x)); x[k + 1] = bf2f_bits(uint16_t(v.x >> 16));
        x[k + 2] = bf2f_bits(uint16_t(v.y)); x[k + 3] = bf2f_bits(uint16_t(v.y >> 16));
    }
    if (sg) {
        const uint32_t sw = __ldg(sg + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < (BS / 8); dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
            x[j] = fadd(y, fneg_if(x[j], up));
        }
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    rbar(64);
    const float amax = fmaxf(r_mx[0], r_mx[1]);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
#pragma unroll
    for (int k = 0; k < 8; k += 4) {
        uint32_t r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            r[q] = f2u(fadd(fmul(bad ? 0.f : x[k + q], s), 12582912.f));
            sum += int(int8_t(r[q] & 255u));
        }
        *reinterpret_cast<uint32_t*>(fx + base + k) =
            __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(64);
    if (tid == 0) {
        *famax = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *fsum = r_sum[0] + r_sum[1];
    }
}

__device__ __forceinline__ void w5_act_rot256_2w(const uint16_t* __restrict__ hgu_row, const uint32_t* __restrict__ sg,
                                                 int8_t* __restrict__ fx, float* __restrict__ famax, int* __restrict__ fsum,
                                                 float* __restrict__ r_mx, int* __restrict__ r_sum) {
    w5_act_rot_2w<256>(hgu_row, sg, fx, famax, fsum, r_mx, r_sum);
}

template <class Dec>
__device__ __forceinline__ void w5_dn_kt8_compute_epi(const tf_fitq::MoeSide& m, int pair, int blk, const tf_fitq::MoeW& mw,
                                                      const uint32_t (&wd)[Dec::WORDS], const int8_t* fx, float famax, int fsum,
                                                      float* __restrict__ y, int ldy, int* sm) {
    using namespace tf_fitq;
    constexpr bool USE_U4 = dec_fq10_u4<Dec>();
    constexpr bool TWO_ACC = dec_fq10_u4_twoacc<Dec>();
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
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
    s0.xq = fx;
    const U4Lane u4l(s0, 1, lane);
    const bool x_act = USE_U4 ? (g < 2) : (g == 0);
    const uint4 b = x_act ? *reinterpret_cast<const uint4*>(fx + 16 * t + w * KSPAN) : make_uint4(0u, 0u, 0u, 0u);
    if constexpr (USE_U4) {
        u4_fq10_tile_x<Dec>(acc, accs, wd, u4l, b);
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
            if (t == 0) *reinterpret_cast<int4*>(sm + w * 128 + 16 * g + 4 * q) = make_int4(v[0][0], v[0][1], v[1][0], v[1][1]);
        }
    } else {
#pragma unroll
        for (int f = 0; f < FF; ++f)
#pragma unroll
            for (int j = 0; j < FJ; ++j) {
                uint32_t a[4];
                tile_regs<Dec>(wd, j, f, a);
                mma_u8(acc[j], a, f ? b.z : b.x, f ? b.w : b.y);
            }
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
        for (int k = 1; k < 8; ++k) {
            const int4 q = *reinterpret_cast<const int4*>(sm + k * 128 + 4 * lane);
            v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
        }
        const int row0 = blk * 128 + 4 * lane;
        const uint2 sv = row0 < m.n ? *reinterpret_cast<const uint2*>(mw.srow + row0) : make_uint2(0u, 0u);
        const float cx = fmul(mw.c, i2f(fsum)), mg = fmul(famax, mw.g);
        float z[4] = {epi_z(v.x, cx, mg, uint16_t(sv.x)), epi_z(v.y, cx, mg, uint16_t(sv.x >> 16)),
                      epi_z(v.z, cx, mg, uint16_t(sv.y)), epi_z(v.w, cx, mg, uint16_t(sv.y >> 16))};
        fwht_out(z, lane, mw.bo);
        if (row0 < m.n) {
            if (mw.osign) {
                const uint32_t sb = (mw.osign[row0 >> 5] >> (row0 & 31)) & 15u;
#pragma unroll
                for (int q = 0; q < 4; ++q) z[q] = fneg_if(z[q], (sb >> q) & 1u);
            }
            st_cs4(reinterpret_cast<uint4*>(y + size_t(pair) * ldy + row0),
                   make_uint4(f2u(bf2f_bits(f2bf_bits(z[0]))), f2u(bf2f_bits(f2bf_bits(z[1]))),
                              f2u(bf2f_bits(f2bf_bits(z[2]))), f2u(bf2f_bits(f2bf_bits(z[3])))));
        }
    }
}

__device__ __forceinline__ unsigned w6_ld_acq_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}


__device__ __forceinline__ unsigned w7_atom_acqrel_u32(unsigned* p, unsigned v) {
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ void w7_st_cg4(int* p, int4 v) {
    asm volatile("st.global.cg.v4.s32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ int4 w7_ld_cg4(const int* p) {
    int4 v;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void w7_st_cs2(uint2* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void w6_st_rel_u32(unsigned* p, unsigned v) {
    asm volatile("st.global.release.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint4 w6_ldg_cs4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

template <class Dec>
__device__ __forceinline__ void w6_burst_kloop_4w(
    const void* wptr, int blk, int kt_tot, int k0, int k1,
    const int8_t* xrow, const unsigned* ready_ptr, int w, int lane, int4* sm) {
    using namespace tf_fitq;
    constexpr int W = Dec::WORDS, WCH = W / 4;
    constexpr bool USE_U4 = dec_fq10_u4<Dec>();
    constexpr bool TWO_ACC = dec_fq10_u4_twoacc<Dec>();
    const int g = lane >> 2, t = lane & 3;
    const uint4* base = reinterpret_cast<const uint4*>(wptr) + size_t(blk) * kt_tot * WCH * 32 + lane;

    uint32_t wd[W];
    if (k0 + w < k1) {
        const uint4* wp = base + size_t(k0 + w) * WCH * 32;
#pragma unroll
        for (int c = 0; c < WCH; ++c) {
            const uint4 v = w6_ldg_cs4(wp + c * 32);
            wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
        }
    }
    if (ready_ptr) {
        if (threadIdx.x == 0) {
            while (w6_ld_acq_u32(ready_ptr) == 0u) {}
        }
        __syncthreads();
    }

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

    if (k0 + w < k1) {
#pragma unroll 1
        for (int kt = k0 + w; kt < k1; kt += 4) {
            const uint4 b = x_act ? __ldg(reinterpret_cast<const uint4*>(xrow + 16 * t + kt * KSPAN))
                                  : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (USE_U4) {
                u4_fq10_tile_x<Dec>(acc, accs, wd, u4l, b);
            } else {
#pragma unroll
                for (int f = 0; f < 2; ++f)
#pragma unroll
                    for (int j = 0; j < FJ; ++j) {
                        uint32_t a4[4];
                        tile_regs<Dec>(wd, j, f, a4);
                        mma_u8(acc[j], a4, f ? b.z : b.x, f ? b.w : b.y);
                    }
            }
            if (kt + 4 < k1) {
                const uint4* wp = base + size_t(kt + 4) * WCH * 32;
#pragma unroll
                for (int c = 0; c < WCH; ++c) {
                    const uint4 v = w6_ldg_cs4(wp + c * 32);
                    wd[4 * c] = v.x; wd[4 * c + 1] = v.y; wd[4 * c + 2] = v.z; wd[4 * c + 3] = v.w;
                }
            }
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
            if (t == 0) sm[w * 32 + 4 * g + q] = make_int4(v[0][0], v[0][1], v[1][0], v[1][1]);
        }
    } else {
        if (t == 0) {
#pragma unroll
            for (int q = 0; q < 4; ++q)
                sm[w * 32 + 4 * g + q] = make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
        }
    }
}

__device__ __forceinline__ void w6_burst_switch_4w(
    int code, const void* wptr, int blk, int kt_tot, int k0, int k1,
    const int8_t* xrow, const unsigned* ready_ptr, int w, int lane, int4* sm) {
    using namespace tf_fitq;
    switch (code) {
        case 0: w6_burst_kloop_4w<SyAv4f4>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 1: w6_burst_kloop_4w<SyAvT2p5>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 2: w6_burst_kloop_4w<SyAvT3>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 3: w6_burst_kloop_4w<Fq10T3p5Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 4: w6_burst_kloop_4w<Fq10T4Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 5: w6_burst_kloop_4w<Fq10T5Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 6: w6_burst_kloop_4w<Fq10T6Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 8: w6_burst_kloop_4w<Fq20Fq2Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 9: w6_burst_kloop_4w<Fq20Fq2p5Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 10: w6_burst_kloop_4w<Fq20Fq3Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 11: w6_burst_kloop_4w<Fq20Fq6Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        case 12: w6_burst_kloop_4w<Fq20Fq5p5Gx>(wptr, blk, kt_tot, k0, k1, xrow, ready_ptr, w, lane, sm); break;
        default: break;
    }
}

__device__ __forceinline__ int w6_scan256_excl(int v, int* wsum, int* tot_out) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, d);
        if (lane >= d) x += y;
    }
    if (lane == 31) wsum[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = (lane < 8) ? wsum[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, d);
            if (lane >= d) s += y;
        }
        if (lane < 8) wsum[lane] = s;
    }
    __syncthreads();
    const int wb = (w > 0) ? wsum[w - 1] : 0;
    if (tot_out) *tot_out = wsum[7];
    return wb + x - v;
}

}  // namespace
