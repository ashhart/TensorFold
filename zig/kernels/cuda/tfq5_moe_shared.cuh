// The shared expert inside the TFQ5 MoE launches: its BF16 gate/up and down run as extra blocks of the routed grids.
#pragma once
#include <cuda_bf16.h>
#include "tfq5_moe.cuh"

#define TFQ5M_GU_ARGS \
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, \
    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas, \
    const uint16_t* __restrict__ lut_f16, const void* x, \
    const int32_t* picks, void* __restrict__ act_out, \
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, \
    uint32_t pick_stride, uint32_t x_stride, uint32_t act_mode, \
    float param0, float param1, uint32_t flags
#define TFQ5M_GU_PASS words, scales, su_sv, metas, lut_f16, x, picks, act_out, dims, inter, experts, top_k, \
    pick_stride, x_stride, act_mode, param0, param1, flags

// tf_tfq5_moe_gu_swiglu at grid row `slot_flat`, line for line: a copy, so that kernel keeps its own machine code.
__device__ __forceinline__ void tfq5s_routed_gu(TFQ5M_GU_ARGS, uint32_t slot_flat) {
    uint32_t br = blockIdx.x;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ alignas(16) float s_xg[128];
    __shared__ alignas(16) float s_xu[128];
    __shared__ alignas(16) float s_yg[128];
    __shared__ alignas(16) float s_yu[128];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    __syncthreads();

    Tfq5ExpertMeta em = metas[eid];
    uint32_t nbc = dims >> 7;
    uint32_t in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    bool g_has_su = (em.flags & 1u) != 0u, g_has_sv = (em.flags & 2u) != 0u;
    bool u_has_su = (em.flags & 4u) != 0u, u_has_sv = (em.flags & 8u) != 0u;
    bool same_su = (!g_has_su && !u_has_su) || (g_has_su && u_has_su && em.gate_su_off == em.up_su_off);

    const uint32_t* g_row_w = words + em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.gate_rate_x2);
    const uint32_t* u_row_w = words + em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.up_rate_x2);
    const uint16_t* g_row_sc = scales + em.gate_sc_off + static_cast<uint64_t>(br) * nbc;
    const uint16_t* u_row_sc = scales + em.up_sc_off + static_cast<uint64_t>(br) * nbc;

    float glo = 0.0f, ghi = 0.0f, ulo = 0.0f, uhi = 0.0f;
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        if (warp == 0u) {
            uint32_t col = bc * 128u + lane * 4u;
            float4 vx = tfq5_load4_x(x, static_cast<uint64_t>(row) * x_stride + col, in_f32);
            vx = tfq5m_mul_su(vx, su_sv, em.gate_su_off, col, g_has_su);
            tfq5_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(s_xg + lane * 4u) = vx;
        } else if (!same_su && warp == 1u) {
            uint32_t col = bc * 128u + lane * 4u;
            float4 vx = tfq5_load4_x(x, static_cast<uint64_t>(row) * x_stride + col, in_f32);
            vx = tfq5m_mul_su(vx, su_sv, em.up_su_off, col, u_has_su);
            tfq5_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(s_xu + lane * 4u) = vx;
        }
        __syncthreads();

        float gsc = __half2float(*reinterpret_cast<const __half*>(&g_row_sc[bc]));
        float usc = __half2float(*reinterpret_cast<const __half*>(&u_row_sc[bc]));
        tfq5m_block_dispatch(em.gate_rate_x2, g_row_w, bc, gsc, s_lut, s_xg, warp, lane, glo, ghi);
        tfq5m_block_dispatch(em.up_rate_x2, u_row_w, bc, usc, s_lut, same_su ? s_xg : s_xu, warp, lane, ulo, uhi);
        __syncthreads();
    }

    glo += __shfl_xor_sync(0xFFFFFFFFu, glo, 1); glo += __shfl_xor_sync(0xFFFFFFFFu, glo, 2);
    ghi += __shfl_xor_sync(0xFFFFFFFFu, ghi, 1); ghi += __shfl_xor_sync(0xFFFFFFFFu, ghi, 2);
    ulo += __shfl_xor_sync(0xFFFFFFFFu, ulo, 1); ulo += __shfl_xor_sync(0xFFFFFFFFu, ulo, 2);
    uhi += __shfl_xor_sync(0xFFFFFFFFu, uhi, 1); uhi += __shfl_xor_sync(0xFFFFFFFFu, uhi, 2);

    uint32_t g = lane >> 2, t = lane & 3u;
    if (t == 0u) {
        s_yg[warp * 16u + g] = glo; s_yg[warp * 16u + g + 8u] = ghi;
        s_yu[warp * 16u + g] = ulo; s_yu[warp * 16u + g + 8u] = uhi;
    }
    __syncthreads();
    if (warp == 0u) {
        float4 vg = *reinterpret_cast<const float4*>(s_yg + lane * 4u);
        float4 vu = *reinterpret_cast<const float4*>(s_yu + lane * 4u);
        tfq5_fwht128_simd4(vg, lane);
        tfq5_fwht128_simd4(vu, lane);
        uint32_t col = br * 128u + lane * 4u;
        vg = tfq5m_mul_su(vg, su_sv, em.gate_sv_off, col, g_has_sv);
        vu = tfq5m_mul_su(vu, su_sv, em.up_sv_off, col, u_has_sv);
        float4 va = make_float4(
            tfq5m_activate(vg.x, vu.x, act_mode, param0, param1),
            tfq5m_activate(vg.y, vu.y, act_mode, param0, param1),
            tfq5m_activate(vg.z, vu.z, act_mode, param0, param1),
            tfq5m_activate(vg.w, vu.w, act_mode, param0, param1)
        );
        tfq5_store4_y(act_out, static_cast<uint64_t>(slot_flat) * inter + col, va, act_f32);
    }
}

#define TFQ5M_DOWN_ARGS \
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, \
    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas, \
    const uint16_t* __restrict__ lut_f16, const void* act_in, \
    const int32_t* picks, void* __restrict__ ey, \
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, \
    uint32_t pick_stride, uint32_t out_slot_stride, uint32_t flags
#define TFQ5M_DOWN_PASS words, scales, su_sv, metas, lut_f16, act_in, picks, ey, dims, inter, experts, top_k, \
    pick_stride, out_slot_stride, flags

// tf_tfq5_moe_down at grid row `slot_flat`, line for line: a copy, so that kernel keeps its own machine code.
__device__ __forceinline__ void tfq5s_routed_down(TFQ5M_DOWN_ARGS, uint32_t slot_flat) {
    uint32_t br = blockIdx.x;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    uint32_t out_f32 = (flags >> 1) & 1u, act_f32 = (flags >> 2) & 1u;

    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) {
        if (warp == 0u) {
            uint32_t col = br * 128u + lane * 4u;
            tfq5_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + col,
                          make_float4(0.0f, 0.0f, 0.0f, 0.0f), out_f32);
        }
        return;
    }

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ alignas(16) float s_xrot[128];
    __shared__ alignas(16) float s_yrot[128];
    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    __syncthreads();

    Tfq5ExpertMeta em = metas[eid];
    uint32_t nbc = inter >> 7;
    bool d_has_su = (em.flags & 16u) != 0u, d_has_sv = (em.flags & 32u) != 0u;
    const uint32_t* d_row_w = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    const uint16_t* d_row_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        if (warp == 0u) {
            uint32_t col = bc * 128u + lane * 4u;
            float4 vx = tfq5_load4_x(act_in, static_cast<uint64_t>(slot_flat) * inter + col, act_f32);
            vx = tfq5m_mul_su(vx, su_sv, em.down_su_off, col, d_has_su);
            tfq5_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(s_xrot + lane * 4u) = vx;
        }
        __syncthreads();
        float dsc = __half2float(*reinterpret_cast<const __half*>(&d_row_sc[bc]));
        tfq5m_block_dispatch(em.down_rate_x2, d_row_w, bc, dsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi);
        __syncthreads();
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1); acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1); acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);

    uint32_t g = lane >> 2, t = lane & 3u;
    if (t == 0u) {
        s_yrot[warp * 16u + g] = acc_lo;
        s_yrot[warp * 16u + g + 8u] = acc_hi;
    }
    __syncthreads();
    if (warp == 0u) {
        float4 vy = *reinterpret_cast<const float4*>(s_yrot + lane * 4u);
        tfq5_fwht128_simd4(vy, lane);
        uint32_t col = br * 128u + lane * 4u;
        vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, d_has_sv);
        tfq5_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + col, vy, out_f32);
    }
}

// BF16 weights in the lane matmul's packed order (qmmf.zig packBf16), rows and outputs as the side stream has them.
struct Tfq5Shared {
    const uint2* gate;
    const uint2* up;
    const uint2* down;
    const __nv_bfloat16* x;  // the mixed rows [rows][x_stride]
    __nv_bfloat16* act;      // [rows][width]
    float* y;                // the shared slot of row 0; rows ldy floats apart
    float gate_scale, up_scale, down_scale;
    uint32_t rows, dims, width, x_stride, ldy, slices, extra;  // extra: grid rows (y) ahead of the routed ones
};

// Every rounding as the lane matmul and fn_shared_swiglu make it, whatever this module's fast-math flags say.
__device__ __forceinline__ float tfq5s_add(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float tfq5s_sub(float a, float b) {
    float r;
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float tfq5s_mul(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float tfq5s_fma(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
__device__ __forceinline__ float tfq5s_div(float a, float b) {
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float tfq5s_rbf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// glue_math.cuh tf_exp, op for op.
__device__ __forceinline__ float tfq5s_exp(float x) {
    if (x != x) return x;
    if (x > 104.0f) return __int_as_float(0x7f800000);
    if (x < -104.0f) return 0.0f;
    const float j = tfq5s_sub(tfq5s_fma(x, 0x1.715476p+0f, 0x1.8p+23f), 0x1.8p+23f);
    float f = tfq5s_fma(j, -0x1.62e4p-1f, x);
    f = tfq5s_fma(j, -0x1.7f7d1cp-20f, f);
    float p = 0x1.a01a02p-13f;
    p = tfq5s_fma(p, f, 0x1.6c16c2p-10f);
    p = tfq5s_fma(p, f, 0x1.111112p-7f);
    p = tfq5s_fma(p, f, 0x1.555556p-5f);
    p = tfq5s_fma(p, f, 0x1.555556p-3f);
    p = tfq5s_fma(p, f, 0.5f);
    p = tfq5s_fma(p, f, 1.0f);
    p = tfq5s_fma(p, f, 1.0f);
    const int i = static_cast<int>(j);
    const float a = __int_as_float(i > 0 ? 0x7f000000 : 0x02000000);
    const float b = __int_as_float(i > 0 ? i << 23 : (i + 250) << 23);
    return tfq5s_mul(tfq5s_mul(p, a), b);
}

// fn_shared_swiglu on one gate and up value already rounded to bf16 by their projections.
__device__ __forceinline__ __nv_bfloat16 tfq5s_swiglu(__nv_bfloat16 g, __nv_bfloat16 u) {
    const float x = __bfloat162float(g);
    const float silu = tfq5s_rbf(tfq5s_div(x, tfq5s_add(1.0f, tfq5s_exp(-x))));
    return __float2bfloat16_rn(tfq5s_mul(silu, __bfloat162float(u)));
}

__device__ __forceinline__ void tfq5s_mma(float (&d)[4], const uint32_t (&a)[4], uint2 b) {
    qmm_frag::mma(d, a, b.x, b.y);
}

// The m16 x k16 input fragment ldmatrix x4 gives the lane matmul: rows m0 + lane/4 (+8), columns k + 2(lane%4) (+8).
__device__ __forceinline__ void tfq5s_rows(uint32_t (&a)[4], const __nv_bfloat16* x, uint32_t stride, uint32_t rows,
                                           uint32_t m0, uint32_t k, uint32_t lane) {
    const uint32_t r0 = m0 + (lane >> 2), r1 = r0 + 8u, c = k + 2u * (lane & 3u);
    a[0] = r0 < rows ? *reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r0) * stride + c) : 0u;
    a[1] = r1 < rows ? *reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r1) * stride + c) : 0u;
    a[2] = r0 < rows ? *reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r0) * stride + c + 8u) : 0u;
    a[3] = r1 < rows ? *reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r1) * stride + c + 8u) : 0u;
}

// One K slice, k64 groups [g0, g0 + n), of N (weight, n8 tile) pairs side by side: the lane matmul's chain for each.
template <int N>
__device__ __forceinline__ void tfq5s_chain(float (&acc)[N][4], const uint2* const (&w)[N], const uint32_t (&c)[N],
                                            uint32_t kg, uint32_t g0, uint32_t n, const __nv_bfloat16* x,
                                            uint32_t stride, uint32_t rows, uint32_t m0, uint32_t lane) {
#pragma unroll 2
    for (uint32_t g = g0; g < g0 + n; ++g) {
        uint2 b[N][4];
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const uint2* t = w[i] + (static_cast<size_t>(c[i] >> 3) * kg + g) * 1024u + (c[i] & 7u) * 128u + lane;
#pragma unroll
            for (uint32_t kt = 0u; kt < 4u; ++kt) b[i][kt] = tf_common::ld_u2_nc_evict_first(t + kt * 32u);
        }
#pragma unroll
        for (uint32_t kt = 0u; kt < 4u; ++kt) {
            uint32_t a[4];
            tfq5s_rows(a, x, stride, rows, m0, g * 64u + kt * 16u, lane);
#pragma unroll
            for (int i = 0; i < N; ++i) tfq5s_mma(acc[i], a, b[i][kt]);
        }
    }
}

// Gate/up, a warp per (n8 tile, K slice); slice 0's warp adds the rest in the cluster's order, then SwiGLU into act.
__device__ __forceinline__ void tfq5s_gu(const Tfq5Shared& p, uint32_t block) {
    __shared__ float s_part[7u * 8u * 32u];
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const uint32_t sk = p.slices, tiles = 8u / sk, cl = warp / sk, s = warp % sk;
    const uint32_t c = block * tiles + cl, kg = p.dims >> 6, per = kg / sk;
    const bool live = c < (p.width >> 3);
    for (uint32_t m0 = 0u; m0 < p.rows; m0 += 16u) {
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float (&g)[4] = acc[0], (&u)[4] = acc[1];
        const uint2* const w[2] = {p.gate, p.up};
        const uint32_t cc[2] = {c, c};
        if (live) tfq5s_chain<2>(acc, w, cc, kg, s * per, per, p.x, p.x_stride, p.rows, m0, lane);
        if (sk > 1u) {
            __syncthreads();
            float* mine = s_part + (cl * (sk - 1u) + (s == 0u ? 0u : s - 1u)) * 256u;
            if (s != 0u)
                for (uint32_t e = 0u; e < 4u; ++e) mine[e * 32u + lane] = g[e], mine[(4u + e) * 32u + lane] = u[e];
            __syncthreads();
            if (s == 0u)
                for (uint32_t q = 0u; q + 1u < sk; ++q)
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        g[e] = tfq5s_add(g[e], mine[q * 256u + e * 32u + lane]);
                        u[e] = tfq5s_add(u[e], mine[q * 256u + (4u + e) * 32u + lane]);
                    }
        }
        if (s != 0u || !live) continue;
        const uint32_t col = c * 8u + 2u * (lane & 3u);
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t row = m0 + (lane >> 2) + 8u * h;
            if (row >= p.rows) continue;
            for (uint32_t e = 0u; e < 2u; ++e) {
                const __nv_bfloat16 gv = __float2bfloat16_rn(tfq5s_mul(g[2u * h + e], p.gate_scale));
                const __nv_bfloat16 uv = __float2bfloat16_rn(tfq5s_mul(u[2u * h + e], p.up_scale));
                p.act[static_cast<size_t>(row) * p.width + col + e] = tfq5s_swiglu(gv, uv);
            }
        }
    }
}

// Down in one K slice, two n8 column tiles a warp, fp32 into each row's shared slot of y.
__device__ __forceinline__ void tfq5s_down(const Tfq5Shared& p, uint32_t block) {
    const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, kg = p.width >> 6;
    const uint32_t c0 = (block * 8u + warp) * 2u;
    if (c0 >= (p.dims >> 3)) return;
    for (uint32_t m0 = 0u; m0 < p.rows; m0 += 16u) {
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const uint2* const w[2] = {p.down, p.down};
        const uint32_t cc[2] = {c0, c0 + 1u};
        tfq5s_chain<2>(acc, w, cc, kg, 0u, kg, p.act, p.width, p.rows, m0, lane);
        for (uint32_t j = 0u; j < 2u; ++j)
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t row = m0 + (lane >> 2) + 8u * h;
                if (row >= p.rows) continue;
                float* dst = p.y + static_cast<size_t>(row) * p.ldy + (c0 + j) * 8u + 2u * (lane & 3u);
                dst[0] = tfq5s_mul(acc[j][2u * h], p.down_scale);
                dst[1] = tfq5s_mul(acc[j][2u * h + 1u], p.down_scale);
            }
    }
}

__device__ __forceinline__ uint32_t tfq5s_block(const Tfq5Shared& p) {
    return (blockIdx.z * p.extra + blockIdx.y) * gridDim.x + blockIdx.x;
}

// sm_12x: the routed kernels fit 48 registers (five blocks an SM), and the shared blocks are held to that budget.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define TFQ5S_MINB 5
#else
#define TFQ5S_MINB 1
#endif

// The routed kernels with the shared expert's blocks in grid rows [0, extra) ahead of their own.
extern "C" __global__ __launch_bounds__(256, TFQ5S_MINB) void tf_tfq5_moe_gu_swiglu_sx(TFQ5M_GU_ARGS, Tfq5Shared sh) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    if (blockIdx.y < sh.extra) return tfq5s_gu(sh, tfq5s_block(sh));
    tfq5s_routed_gu(TFQ5M_GU_PASS, blockIdx.y - sh.extra);
}

extern "C" __global__ __launch_bounds__(256, TFQ5S_MINB) void tf_tfq5_moe_down_sx(TFQ5M_DOWN_ARGS, Tfq5Shared sh) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    if (blockIdx.y < sh.extra) return tfq5s_down(sh, tfq5s_block(sh));
    tfq5s_routed_down(TFQ5M_DOWN_PASS, blockIdx.y - sh.extra);
}
