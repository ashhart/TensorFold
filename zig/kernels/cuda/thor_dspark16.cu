// Native sm_110a (Jetson AGX Thor) CUDA kernels for ALDRISE Q4-DSpark-16 + WideEngram-56 + INT8 DP4A Markov.
// Adapted from ALDRISE qwen4-spark (Apache-2.0) for TensorFold FlashNext external drafter VTable.
// 100% sm_110a native: mma.sync.aligned.m16n8k16.f32.f16, ldmatrix, __dp4a, warp Hadamard-32; zero sm_12x PTX.
// Built under TensorFold compile_fatbin.py flags (__CUDA_NO_HALF_OPERATORS__ / __CUDA_NO_BFLOAT16_CONVERSIONS__).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>

namespace {

static constexpr int DS_VOCAB_SIZE = 248320;
static constexpr int DS_RING_CAP   = 2048;
static constexpr int DS_RING_MASK  = DS_RING_CAP - 1;

// ---- Scalar & Warp Primitives ------------------------------------------------------------------

__device__ __forceinline__ float ds_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float ds_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float ds_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float ds_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float ds_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ds_decode_fp8_e4m3(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
    __half h;
    memcpy(&h, &hr, 2);
    return __half2float(h);
}

__device__ __forceinline__ uint4 ds_ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ds_ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ds_ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ds_ld_ca_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

// L2 cache-all load for the 8.52 MB INT8 Markov codebook (pinned hot across all 15 draft slots on Thor's 32 MiB L2).
__device__ __forceinline__ uint2 ds_ld_ca_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.ca.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ds_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ds_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ds_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ds_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ds_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ds_mma_m16n8k32_s32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ds_warp_max_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ uint32_t ds_f32_to_ord(float val) {
    uint32_t bits = __float_as_uint(val);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float ds_ord_to_f32(uint32_t ord) {
    uint32_t bits = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int ds_sw_c4(int c4) {
    return c4 ^ ((c4 >> 3) & 1);
}

__device__ __forceinline__ float ds_dot16_h2_f32(const __half2 a[8], const __half2* __restrict__ b) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 fa = __half22float2(a[i]);
        float2 fb = __half22float2(b[i]);
        s = fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, s));
    }
    return s;
}

__device__ __forceinline__ float ds_had32_warp(float x, int lane) {
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float o = __shfl_xor_sync(0xffffffffu, x, s);
        x = (lane & s) ? (o - x) : (x + o);
    }
    return x * 0.17677669529663688f; // 1 / sqrt(32)
}

// Optimal Gaussian Lloyd-Max 3-bit sign-magnitude decode (branchless FSEL).
__device__ __forceinline__ float ds_decode_u3_lm(uint32_t q) {
    float a = (q & 1u) ? 0.75601f : 0.24509f;
    float b = (q & 1u) ? 2.15195f : 1.34391f;
    float w = (q & 2u) ? b : a;
    return (q & 4u) ? -w : w;
}

__device__ __forceinline__ void ds_init_lm3_lut_h2(__half2 sLUT[64], int tid) {
    if (tid < 64) {
        sLUT[tid] = __floats2half2_rn(ds_decode_u3_lm(tid & 7u), ds_decode_u3_lm((tid >> 3) & 7u));
    }
}

__device__ __forceinline__ void ds_unpack16_u3_lut_lo(
    uint32_t u0, uint32_t u1, const __half2* __restrict__ sLUT, __half2 wh[8]
) {
    wh[0] = sLUT[u0 & 63u];
    wh[1] = sLUT[(u0 >> 6) & 63u];
    wh[2] = sLUT[(u0 >> 12) & 63u];
    wh[3] = sLUT[(u0 >> 18) & 63u];
    wh[4] = sLUT[(u0 >> 24) & 63u];
    wh[5] = sLUT[u1 & 63u];
    wh[6] = sLUT[(u1 >> 6) & 63u];
    wh[7] = sLUT[(u1 >> 12) & 63u];
}

__device__ __forceinline__ void ds_unpack16_u3_lut_hi(
    uint32_t u0, uint32_t u1, uint32_t u2, const __half2* __restrict__ sLUT, __half2 wh[8]
) {
    wh[0] = sLUT[(u1 >> 18) & 63u];
    wh[1] = sLUT[(u1 >> 24) & 63u];
    wh[2] = sLUT[u2 & 63u];
    wh[3] = sLUT[(u2 >> 6) & 63u];
    wh[4] = sLUT[(u2 >> 12) & 63u];
    wh[5] = sLUT[(u2 >> 18) & 63u];
    wh[6] = sLUT[(u2 >> 24) & 63u];
    uint32_t q30 = (u0 >> 30) | ((u2 >> 28) & 4u);
    uint32_t q31 = (u1 >> 30) | ((u2 >> 29) & 4u);
    wh[7] = sLUT[q30 | (q31 << 3)];
}

__device__ __forceinline__ uint64_t ds_pack_max_val_id(float val, uint32_t id) {
    uint32_t bits = __float_as_uint(val);
    uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(id);
}

__device__ __forceinline__ uint4 ds_philox4x32_10(uint64_t seed, uint64_t stream_id, uint64_t elem_id) {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = static_cast<uint32_t>(elem_id);
    uint32_t c1 = static_cast<uint32_t>(elem_id >> 32);
    uint32_t c2 = static_cast<uint32_t>(stream_id);
    uint32_t c3 = static_cast<uint32_t>(stream_id >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0;
        uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFull);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFull);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ double ds_philox_u01_f64(uint64_t seed, uint64_t stream_id, uint64_t elem_id) {
    uint4 r = ds_philox4x32_10(seed, stream_id, elem_id);
    uint64_t u53 = (static_cast<uint64_t>(r.x) << 21) ^ static_cast<uint64_t>(r.y >> 11);
    return (static_cast<double>(u53) + 0.5) * (1.0 / 9007199254740992.0);
}

// Exact 62-bit WideEngram-56 hashing (100% bit-exact to q4_dspark16_loader.h & model_q4_dspark.py).
__device__ __forceinline__ uint64_t ds_eng_mix62(uint64_t x, uint64_t p1, uint64_t p2, uint64_t sm) {
    constexpr uint64_t MASK62 = 0x3FFFFFFFFFFFFFFFULL;
    x = (x * p1) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    x = (x * p2) & MASK62;
    x = (x ^ (x >> 25)) & MASK62;
    return x & sm;
}

__device__ __forceinline__ uint64_t ds_eng_chain62(uint64_t prev_key, uint64_t tok18, uint64_t seed, uint64_t mul) {
    constexpr uint64_t MASK62 = 0x3FFFFFFFFFFFFFFFULL;
    uint64_t x = ((prev_key ^ seed) * mul) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    return (x ^ tok18) & MASK62;
}

// ---- V15-C3 Self-Contained MXFP8 (E4M3 + 128x4 UE8M0) Primitives (matches rht4_epi.cuh) --------

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || \
    defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define DS_HAS_F2FP8_PTX 1
#else
#define DS_HAS_F2FP8_PTX 0
#endif

__device__ __forceinline__ size_t ds_sf_swizzle_128x4(long long row, int col, int cp) {
    return ((((size_t)(row >> 7) * (size_t)(cp >> 2) + (size_t)(col >> 2)) << 9) +
            ((size_t)(row & 31) << 4) + ((size_t)((row >> 5) & 3) << 2) + (size_t)(col & 3));
}

__device__ __forceinline__ uint16_t ds_cvt_e4m3x2_f32(float lo, float hi) {
#if DS_HAS_F2FP8_PTX
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(h) : "f"(lo), "f"(hi));
    return h;
#else
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
#endif
}

__device__ __forceinline__ uint32_t ds_cvt_e4m3x4_f32(float a, float b, float c, float d) {
    const uint16_t p0 = ds_cvt_e4m3x2_f32(a, b);
    const uint16_t p1 = ds_cvt_e4m3x2_f32(c, d);
    return static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

__device__ __forceinline__ void ds_mxfp8_ue8m0_from_amax(float amax, bool valid, uint32_t& e_out, float& inv_scale_out) {
    uint32_t e = 127u;
    float inv_scale = 1.0f;
    if (valid && amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
        if (e < 1u) e = 1u;
        if (e > 254u) e = 254u;
        inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
    }
    e_out = e;
    inv_scale_out = inv_scale;
}

// ---- Template 3-bit Had-32 Tensor-Core GEMM Body (0 register spills) ---------------------------

template <int M_TILES, bool USE_CA = false>
__device__ __forceinline__ void ds_gemm_q3_tc_4w_impl(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3,
    const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2,
    int n_blk, int m_off
) {
    const int tid = threadIdx.x;
    const int kwid = tid >> 5;
    const int lane = tid & 31;
    if (n_blk * 32 >= N || m_off >= M) return;
    const int m_rem = M - m_off;
    const int m_tile = (m_rem < M_TILES * 8) ? m_rem : (M_TILES * 8);

    const int n_sg = K >> 7;
    const int k_h2 = K >> 1;
    const __half2* X_base = X_had_h2 + static_cast<int64_t>(m_off) * k_h2;
    const float* Xsc_base = X_sc ? (X_sc + m_off) : nullptr;
    __nv_bfloat16* Y_base = Y + static_cast<int64_t>(m_off) * N;
    const int64_t qb = static_cast<int64_t>(n_blk) * n_sg * 96;
    const int64_t sb = static_cast<int64_t>(n_blk) * n_sg * 32;

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 sLUT[64];
    __shared__ __half2 s_W[4][32][8];    // 4 KB XOR-swizzled, reused as float s_red[4][8][32]
    __shared__ __half2 s_X[4][SX_M][16]; // 2 / 4 / 6 KB XOR-swizzled
    ds_init_lm3_lut_h2(sLUT, tid);
    __syncthreads();

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    #pragma unroll 1
    for (int sg = kwid; sg < n_sg; sg += 4) {
        const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
        const uint4 q0 = USE_CA ? ds_ld_ca_u4(W_q3 + qoff + 0 * 32) : ds_ld_cs_u4(W_q3 + qoff + 0 * 32);
        const uint4 q1 = USE_CA ? ds_ld_ca_u4(W_q3 + qoff + 1 * 32) : ds_ld_cs_u4(W_q3 + qoff + 1 * 32);
        const uint4 q2 = USE_CA ? ds_ld_ca_u4(W_q3 + qoff + 2 * 32) : ds_ld_cs_u4(W_q3 + qoff + 2 * 32);
        const uint32_t sp = USE_CA ? ds_ld_ca_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane)
                                   : ds_ld_cs_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane);

        #pragma unroll 1
        for (int g4 = 0; g4 < 4; ++g4) {
            uint32_t u0, u1, u2;
            if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
            else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
            else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
            else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }

            {
                int m = lane >> 2, c4 = lane & 3;
                int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                uint4 xv = (m < m_tile)
                    ? reinterpret_cast<const uint4*>(X_base + static_cast<int64_t>(m) * k_h2 + sg * 64 + g4 * 16)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c4] = xv;
                if constexpr (M_TILES >= 2) {
                    int m2 = 8 + m;
                    uint4 xv2 = (m2 < m_tile)
                        ? reinterpret_cast<const uint4*>(X_base + static_cast<int64_t>(m2) * k_h2 + sg * 64 + g4 * 16)[c4]
                        : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m2])[dst_c4] = xv2;
                }
                if constexpr (M_TILES >= 3) {
                    int m3 = 16 + m;
                    uint4 xv3 = (m3 < m_tile)
                        ? reinterpret_cast<const uint4*>(X_base + static_cast<int64_t>(m3) * k_h2 + sg * 64 + g4 * 16)[c4]
                        : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m3])[dst_c4] = xv3;
                }
            }

            const __half2 sc = __float2half2_rn(ds_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
            __half2 wh[8];
            ds_unpack16_u3_lut_lo(u0, u1, sLUT, wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            {
                uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0, b1_hi = 0, b0_2 = 0, b1_2 = 0;
                ds_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][xb_c0]);
                if constexpr (M_TILES >= 2) ds_ldmatrix_x2(b0_hi, b1_hi, &s_X[kwid][8 + xb_r][xb_c0]);
                if constexpr (M_TILES >= 3) ds_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][xb_c0]);
                ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                ds_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
                ds_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            }

            ds_unpack16_u3_lut_hi(u0, u1, u2, sLUT, wh);
            #pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[kwid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncwarp();
            {
                uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0, b1_hi = 0, b0_2 = 0, b1_2 = 0;
                ds_ldmatrix_x2(b0, b1, &s_X[kwid][xb_r][8 + xb_c0]);
                if constexpr (M_TILES >= 2) ds_ldmatrix_x2(b0_hi, b1_hi, &s_X[kwid][8 + xb_r][8 + xb_c0]);
                if constexpr (M_TILES >= 3) ds_ldmatrix_x2(b0_2, b1_2, &s_X[kwid][16 + xb_r][8 + xb_c0]);
                ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
                ds_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
                ds_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            }
        }
    }
    __syncthreads();

    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    float* my_r = s_red + kwid * 256;

    auto flush_tile = [&](int m_base, int m_cnt,
                          float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0;
        my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2;
        my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0;
        my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2;
        my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        for (int idx = tid; idx < m_cnt * 32; idx += 128) {
            int ml = idx >> 5, r = idx & 31;
            int row = n_blk * 32 + r;
            if (row < N) {
                float tot = s_red[0 * 256 + ml * 32 + r] + s_red[1 * 256 + ml * 32 + r] +
                            s_red[2 * 256 + ml * 32 + r] + s_red[3 * 256 + ml * 32 + r];
                const float ws2 = (split2 > 0 && row >= split2) ? ws2_2 : ((split1 > 0 && row >= split1) ? ws2_1 : ws2_0);
                const float xsc = Xsc_base ? Xsc_base[m_base + ml] : 1.0f;
                Y_base[static_cast<int64_t>(m_base + ml) * N + row] = __float2bfloat16_rn(tot * ws2 * xsc);
            }
        }
    };

    flush_tile(0, min(8, m_tile), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (m_tile > 8) {
            __syncthreads();
            flush_tile(8, min(8, m_tile - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
    }
    if constexpr (M_TILES >= 3) {
        if (m_tile > 16) {
            __syncthreads();
            flush_tile(16, m_tile - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
    }
}

template <int M_TILES, bool USE_CA = false>
__device__ __forceinline__ void ds_lm_head_q3_bf16_impl(
    const __half2* __restrict__ X_had_h2, // [M, 1024]
    const float* __restrict__ X_sc,       // [M] nullable
    const uint4* __restrict__ W_q3,       // [N/32, 16, 3, 32]
    const uint32_t* __restrict__ W_s3,    // [N/32, 16, 32]
    __nv_bfloat16* __restrict__ Y_bf16,   // [M, N]
    int M, int N, float ws2,
    int n_blk_group, int m_off
) {
    if (m_off >= M) return;
    const int m_rem = M - m_off;
    const int m_tile = (m_rem < M_TILES * 8) ? m_rem : (M_TILES * 8);
    const __half2* X_base = X_had_h2 + static_cast<int64_t>(m_off) * 1024;
    const float* Xsc_base = X_sc ? (X_sc + m_off) : nullptr;
    __nv_bfloat16* Y_base = Y_bf16 + static_cast<int64_t>(m_off) * N;

    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int n_blk = n_blk_group * 4 + wid;
    const int row = n_blk * 32 + lane;
    const bool valid_w = (n_blk * 32 < N);

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 sLUT3[64];     // 256 B
    __shared__ __half2 s_W[4][32][8]; // 4 KB XOR-swizzled, reused as float s_out[4][8][32]
    __shared__ __half2 s_X[SX_M][64]; // 2 / 4 KB
    ds_init_lm3_lut_h2(sLUT3, tid);
    __syncthreads();

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int64_t qb = static_cast<int64_t>(n_blk) * 16 * 3 * 32;
    const int64_t sb = static_cast<int64_t>(n_blk) * 16 * 32;

    #pragma unroll 1
    for (int sg = 0; sg < 16; ++sg) {
        uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0), q2 = make_uint4(0, 0, 0, 0);
        uint32_t sp = 0u;
        if (valid_w) {
            const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
            q0 = USE_CA ? ds_ld_ca_u4(W_q3 + qoff + 0 * 32) : ds_ld_cs_u4(W_q3 + qoff + 0 * 32);
            q1 = USE_CA ? ds_ld_ca_u4(W_q3 + qoff + 1 * 32) : ds_ld_cs_u4(W_q3 + qoff + 1 * 32);
            q2 = USE_CA ? ds_ld_ca_u4(W_q3 + qoff + 2 * 32) : ds_ld_cs_u4(W_q3 + qoff + 2 * 32);
            sp = USE_CA ? ds_ld_ca_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane)
                        : ds_ld_cs_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane);
        }
        for (int idx = tid; idx < SX_M * 16; idx += 128) {
            int m = idx >> 4;
            int g4 = (idx >> 2) & 3;
            int c4 = idx & 3;
            int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            uint4 xv = (m < m_tile)
                ? reinterpret_cast<const uint4*>(X_base + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[m][g4 * 16])[dst_c4] = xv;
        }
        __syncthreads();

        if (valid_w) {
            #pragma unroll 1
            for (int g4 = 0; g4 < 4; ++g4) {
                uint32_t u0, u1, u2;
                if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
                else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
                else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
                else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
                const __half2 sc = __float2half2_rn(ds_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
                const int xoff = g4 * 16;
                {
                    __half2 wh[8];
                    ds_unpack16_u3_lut_lo(u0, u1, sLUT3, wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                    ds_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c0]);
                    if constexpr (M_TILES >= 2) ds_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                    if constexpr (M_TILES >= 3) ds_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c0]);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                }
                {
                    __half2 wh[8];
                    ds_unpack16_u3_lut_hi(u0, u1, u2, sLUT3, wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                    ds_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c0]);
                    if constexpr (M_TILES >= 2) ds_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                    if constexpr (M_TILES >= 3) ds_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c0]);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                }
            }
        }
        __syncthreads();
    }

    float* my_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    const int gid = lane >> 2, t4 = lane & 3;
    auto flush_w = [&](int m_base, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        my_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        if (valid_w && row < N) {
            #pragma unroll
            for (int ml = 0; ml < 8; ++ml) {
                if (ml < m_cnt) {
                    const float xsc = Xsc_base ? Xsc_base[m_base + ml] : 1.0f;
                    Y_base[static_cast<int64_t>(m_base + ml) * N + row] = __float2bfloat16_rn(my_out[ml * 32 + lane] * ws2 * xsc);
                }
            }
        }
        __syncwarp();
    };
    flush_w(0, min(8, m_tile), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (m_tile > 8) flush_w(8, min(8, m_tile - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (m_tile > 16) flush_w(16, min(8, m_tile - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
}

// V19 PHOTON R-pinned SWA ring slot mapping (credit: ALDRISE @robertjala, Apache-2.0).
// sink_pins == 0: exact Step-0 bit-identical `pos & 2047`.
// sink_pins > 0: pins positions [0..sink_pins) at slots [0..sink_pins) and wraps pos >= sink_pins in [sink_pins..2047].
__device__ __forceinline__ int ds_ring_slot(int64_t pos, int sink_pins) {
    if (sink_pins <= 0) return static_cast<int>(pos & DS_RING_MASK);
    if (pos < static_cast<int64_t>(sink_pins)) return static_cast<int>(pos);
    const uint32_t w_loc = static_cast<uint32_t>(DS_RING_CAP - sink_pins);
    return sink_pins + static_cast<int>(static_cast<uint32_t>(pos - static_cast<int64_t>(sink_pins)) % w_loc);
}

} // namespace

// ================================================================================================
// Extern "C" Kernels (loaded via cuda.Module.loadExternal("thor_dspark16", ...))
// ================================================================================================

extern "C" {

// 1. Gather circular tap ring rows [start_pos + row_idx] -> Had-32 FP16x2 [M, K_in/2].
// Grid: (M, K_in / 256), Block: 256 (8 warps x 32 elems/warp = 256).
__global__ void tf_dspark16_gather_taps_had32(
    const __nv_bfloat16* __restrict__ tap_ring, // [ring_rows, K_in]
    int64_t ring_rows,
    int64_t start_pos,
    const int32_t* __restrict__ rows_opt,       // nullable [M]
    __half2* __restrict__ out_had_h2,           // [M, K_in / 2]
    int M, int K_in
) {
    const int m = blockIdx.x;
    const int c_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;
    const int col = c_blk * 256 + wid * 32 + lane;
    if (col >= K_in) return;

    const int64_t rel = rows_opt ? static_cast<int64_t>(rows_opt[m]) : static_cast<int64_t>(m);
    const int64_t pos = start_pos + rel;
    const int64_t rrow = pos % ring_rows;
    const float v = __bfloat162float(tap_ring[rrow * K_in + col]);
    const float hy = ds_had32_warp(v, lane);
    const float partner = __shfl_xor_sync(0xffffffffu, hy, 1);
    if ((lane & 1) == 0) {
        out_had_h2[static_cast<int64_t>(m) * (K_in >> 1) + (col >> 1)] = __floats2half2_rn(hy, partner);
    }
}

// 2. Fused Post-L39 4-Stream HC State Per-Stream RMSNorm (2048 dims) + BF16 Round + Had-32 -> [M, 4096] FP16x2.
// Matches ALDRISE hn_buf exactly using TensorFold's engine.mixer.scale ([8192] FP32 with norm_offset baked in).
// Grid: (M, 4), Block: 256.
__global__ void tf_dspark16_hc4_norm_had32(
    const __nv_bfloat16* __restrict__ hc4_raw,      // [src_rows, 8192] BF16 (d.streams / prefill_streams / prompt_last)
    const float* __restrict__ hc4_scale_f32,        // [8192] FP32 (engine.mixer.scale)
    const int32_t* __restrict__ rows_opt,           // nullable [M]
    __half2* __restrict__ out_had_h2,               // [M, 4096] FP16x2
    int M, float eps
) {
    const int m = blockIdx.x;
    const int s = blockIdx.y; // 0..3
    if (m >= M || s >= 4) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;

    const int64_t src_row = rows_opt ? static_cast<int64_t>(rows_opt[m]) : static_cast<int64_t>(m);
    const __nv_bfloat16* xrow = hc4_raw + src_row * 8192 + s * 2048;
    const float* wrow = hc4_scale_f32 + s * 2048;

    float xv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const float v = __bfloat162float(xrow[idx]);
        xv[p] = v;
        sq = fmaf(v, v, sq);
    }
    sq = ds_warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) sw[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = sw[0];

    __half2* dst = out_had_h2 + static_cast<int64_t>(m) * 4096 + s * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const int idx = g * 32 + lane;
        // Exact BF16 hn_buf parity: round(x * inv * w) -> BF16 -> Had-32
        const float hn = __bfloat162float(__float2bfloat16_rn(xv[p] * inv * wrow[idx]));
        const float hy = ds_had32_warp(hn, lane);
        const float partner = __shfl_xor_sync(0xffffffffu, hy, 1);
        if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(hy, partner);
    }
}

// 3. Fused (fc_out += hc4_out_opt) + hidden_norm RMSNorm + Had-32 -> [M, 1024] FP16x2.
// Grid: (M), Block: 256.
__global__ void tf_dspark16_add_rmsnorm_had32(
    __nv_bfloat16* __restrict__ fc_out,             // [M, 2048]
    const __nv_bfloat16* __restrict__ hc4_out_opt,  // nullable [M, 2048]
    const __nv_bfloat16* __restrict__ hidden_norm_w,// [2048] (norm_offset=0.0f)
    __half2* __restrict__ out_had_h2,               // [M, 1024]
    int M, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t off = static_cast<int64_t>(m) * 2048;

    float xv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        float v = __bfloat162float(fc_out[off + idx]);
        if (hc4_out_opt) {
            v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(hc4_out_opt[off + idx])));
        }
        xv[p] = v;
        sq = fmaf(v, v, sq);
    }
    sq = ds_warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) sw[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = sw[0];

    __half2* dst = out_had_h2 + static_cast<int64_t>(m) * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const int idx = g * 32 + lane;
        const __nv_bfloat16 y_bf = __float2bfloat16_rn(xv[p] * inv * __bfloat162float(hidden_norm_w[idx]));
        fc_out[off + idx] = y_bf;
        const float hy = ds_had32_warp(__bfloat162float(y_bf), lane);
        const float partner = __shfl_xor_sync(0xffffffffu, hy, 1);
        if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(hy, partner);
    }
}

// 4. 3-bit Had-32 M=1 GEMV (4-warp Split-K, 0 spills).
// Grid: (N / 32), Block: 128.
__global__ void __launch_bounds__(128, 6)
tf_dspark16_gemm_q3_m1(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3,
    const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    if (M <= 0) return;
    const int n_blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int kwid = tid >> 5, lane = tid & 31;
    const int row = n_blk * 32 + lane;
    if (row >= N) return;

    const int n_sg = K >> 7;
    const float ws2 = (split2 > 0 && row >= split2) ? ws2_2 : ((split1 > 0 && row >= split1) ? ws2_1 : ws2_0);
    const float xsc = X_sc ? X_sc[0] : 1.0f;

    __shared__ __half2 sLUT[64];
    __shared__ __half2 s_X[4][64];
    __shared__ float s_red[4][32];
    ds_init_lm3_lut_h2(sLUT, tid);
    __syncthreads();

    const int64_t q_blk_base = static_cast<int64_t>(n_blk) * n_sg * 96;
    const int64_t s_blk_base = static_cast<int64_t>(n_blk) * n_sg * 32;
    float acc = 0.0f;

    #pragma unroll 1
    for (int sg = kwid; sg < n_sg; sg += 4) {
        const int64_t qoff = q_blk_base + static_cast<int64_t>(sg) * 96 + lane;
        const uint4 q0 = ds_ld_cs_u4(W_q3 + qoff + 0 * 32);
        const uint4 q1 = ds_ld_cs_u4(W_q3 + qoff + 1 * 32);
        const uint4 q2 = ds_ld_cs_u4(W_q3 + qoff + 2 * 32);
        const uint32_t sp = ds_ld_cs_u32(W_s3 + s_blk_base + static_cast<int64_t>(sg) * 32 + lane);

        const uint2* src = reinterpret_cast<const uint2*>(X_had_h2 + sg * 64);
        reinterpret_cast<uint2*>(s_X[kwid])[lane] = src[lane];
        __syncwarp();

        #pragma unroll 1
        for (int g4 = 0; g4 < 4; ++g4) {
            uint32_t u0, u1, u2;
            if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
            else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
            else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
            else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
            const float sc = ds_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu));
            __half2 wh[8];
            ds_unpack16_u3_lut_lo(u0, u1, sLUT, wh);
            acc = fmaf(sc, ds_dot16_h2_f32(wh, &s_X[kwid][g4 * 16]), acc);
            ds_unpack16_u3_lut_hi(u0, u1, u2, sLUT, wh);
            acc = fmaf(sc, ds_dot16_h2_f32(wh, &s_X[kwid][g4 * 16 + 8]), acc);
        }
    }
    s_red[kwid][lane] = acc;
    __syncthreads();
    if (kwid == 0) {
        float tot = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
        Y[row] = __float2bfloat16_rn(tot * ws2 * xsc);
    }
}

// 5-7. 3-bit Had-32 Tensor-Core GEMMs for M <= 8, M <= 16, M <= 24 (Grid: N/32, Block: 128).
__global__ void __launch_bounds__(128, 4)
tf_dspark16_gemm_q3_tc_m8(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y, int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    ds_gemm_q3_tc_4w_impl<1, false>(X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, blockIdx.x, 0);
}

__global__ void __launch_bounds__(128, 3)
tf_dspark16_gemm_q3_tc_m16(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y, int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    ds_gemm_q3_tc_4w_impl<2, false>(X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, blockIdx.x, 0);
}

__global__ void __launch_bounds__(128, 2)
tf_dspark16_gemm_q3_tc_m24(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y, int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    ds_gemm_q3_tc_4w_impl<3, false>(X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, blockIdx.x, 0);
}

// 7b. V14-P1B Batched 3-bit Had-32 Tensor-Core GEMM for arbitrary M > 24.
// Grid: ((M + 23) / 24, N / 32, 1), Block: 128. blockIdx.x = m_tile keeps each 32-row W_q3 slice L2-resident (1x DRAM read!).
__global__ void __launch_bounds__(128, 2)
tf_dspark16_gemm_q3_tc_batch(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y, int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    ds_gemm_q3_tc_4w_impl<3, true>(X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2, blockIdx.y, blockIdx.x * 24);
}

// 8-9. 4-Warp-N (128 rows/CTA) 3-Bit Had-32 lm_head GEMM -> [M, 32768] BF16 (Grid: (N+127)/128, Block: 128).
__global__ void __launch_bounds__(128, 4)
tf_dspark16_lm_head_q3_bf16_m8(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y_bf16, int M, int N, float ws2
) {
    ds_lm_head_q3_bf16_impl<1, false>(X_had_h2, X_sc, W_q3, W_s3, Y_bf16, M, N, ws2, blockIdx.x, 0);
}

__global__ void __launch_bounds__(128, 3)
tf_dspark16_lm_head_q3_bf16_m16(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y_bf16, int M, int N, float ws2
) {
    ds_lm_head_q3_bf16_impl<2, false>(X_had_h2, X_sc, W_q3, W_s3, Y_bf16, M, N, ws2, blockIdx.x, 0);
}

// 9b. V14-P1B Batched 3-Bit Had-32 lm_head GEMM for arbitrary M > 16.
// Grid: ((M + 15) / 16, (N + 127) / 128, 1), Block: 128. blockIdx.x = m_tile pins 104 KB W_q3 slice in Thor's 32 MiB L2!
__global__ void __launch_bounds__(128, 3)
tf_dspark16_lm_head_q3_bf16_batch(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y_bf16, int M, int N, float ws2
) {
    ds_lm_head_q3_bf16_impl<2, true>(X_had_h2, X_sc, W_q3, W_s3, Y_bf16, M, N, ws2, blockIdx.y, blockIdx.x * 16);
}

// 10. Fused BF16 Target Embed Lookup + Layer-0 RMSNorm (Grid: bs, Block: 256).
__global__ void tf_dspark16_embed_rmsnorm(
    const __nv_bfloat16* __restrict__ embed_table, // [vocab, 2048]
    const int32_t* __restrict__ tok_ids,           // [bs]
    const __nv_bfloat16* __restrict__ input_ln_w,  // [2048] (norm_offset=0.0f)
    __nv_bfloat16* __restrict__ dr_x,              // [bs, 2048]
    __nv_bfloat16* __restrict__ dr_norm,           // [bs, 2048]
    int bs, float eps
) {
    const int row = blockIdx.x;
    if (row >= bs) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    int32_t tok = tok_ids[row];
    if (tok < 0 || tok >= DS_VOCAB_SIZE) tok = 0;

    const __nv_bfloat16* src = embed_table + static_cast<int64_t>(tok) * 2048;
    const int64_t dst_off = static_cast<int64_t>(row) * 2048;

    float xv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const __nv_bfloat16 vb = src[idx];
        dr_x[dst_off + idx] = vb;
        const float v = __bfloat162float(vb);
        xv[p] = v;
        sq = fmaf(v, v, sq);
    }
    sq = ds_warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) sw[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        dr_norm[dst_off + idx] = __float2bfloat16_rn(xv[p] * inv * __bfloat162float(input_ln_w[idx]));
    }
}

// 11. GroupedDynamicCausalConv Projection [bs, 2048] x [512, 2048]^T -> [bs, 512] BF16.
// Grid: (512), Block: 128 (4 warps per output row -> 16 elems/thread = 2048).
__global__ void tf_dspark16_conv_proj(
    const __nv_bfloat16* __restrict__ x,       // [bs, 2048]
    const __nv_bfloat16* __restrict__ w,       // [512, 2048]
    __nv_bfloat16* __restrict__ dyn_out,       // [bs, 512]
    int bs
) {
    const int r = blockIdx.x;
    if (r >= 512) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(r) * 2048);
    const int c8_0 = tid;
    const int c8_1 = tid + 128;
    const uint4 wv0 = w_row[c8_0];
    const uint4 wv1 = w_row[c8_1];
    __shared__ float sw[4][8];

    for (int t0 = 0; t0 < bs; t0 += 8) {
        const int nt = min(8, bs - t0);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int c8 = (k == 0) ? c8_0 : c8_1;
            const uint4 wv = (k == 0) ? wv0 : wv1;
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float2 wf0 = __bfloat1622float2(wb[0]);
            const float2 wf1 = __bfloat1622float2(wb[1]);
            const float2 wf2 = __bfloat1622float2(wb[2]);
            const float2 wf3 = __bfloat1622float2(wb[3]);
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < nt) {
                    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(t0 + u) * 2048)[c8];
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const float2 xf0 = __bfloat1622float2(xb[0]);
                    const float2 xf1 = __bfloat1622float2(xb[1]);
                    const float2 xf2 = __bfloat1622float2(xb[2]);
                    const float2 xf3 = __bfloat1622float2(xb[3]);
                    acc[u] += fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                              fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                              fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                              fmaf(wf3.x, xf3.x, wf3.y * xf3.y)))))));
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (u < nt) {
                float s = ds_warp_sum(acc[u]);
                if (lane == 0) sw[wid][u] = s;
            }
        }
        __syncthreads();
        if (tid < nt) {
            dyn_out[static_cast<int64_t>(t0 + tid) * 512 + r] =
                __float2bfloat16_rn((sw[0][tid] + sw[1][tid]) + (sw[2][tid] + sw[3][tid]));
        }
        if (t0 + 8 < bs) __syncthreads();
    }
}

// 12. GroupedDynamicCausalConv::prepare() (stage 0, kernel_size=2, group_size=16) + Fused Scaled Had-32!
// Grid: (bs), Block: 256.
__global__ void tf_dspark16_conv_prepare(
    const __nv_bfloat16* __restrict__ x,          // [bs, 2048]
    const __nv_bfloat16* __restrict__ base_kern,  // [2, 2, 2048]
    const __nv_bfloat16* __restrict__ dyn,        // [bs, 512]
    __half2* __restrict__ out_h2,                 // [bs, 1024] Had-32 scaled FP16x2
    float* __restrict__ out_sc,                   // [bs] overflow-proof scale
    int bs
) {
    const int row = blockIdx.x;
    if (row >= bs) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(row) * 2048;
    const int64_t prev_off = static_cast<int64_t>(row - 1) * 2048;
    const __nv_bfloat16* dyn_row = dyn + static_cast<int64_t>(row) * 512;

    float xf[8];
    float am = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const int grp = idx >> 4;
        const float x0 = __bfloat162float(x[row_off + idx]);
        const float b0 = __bfloat162float(base_kern[idx]);
        const float d0 = __bfloat162float(dyn_row[grp]);
        float y = __bfloat162float(__float2bfloat16_rn(b0 * x0));
        y = __bfloat162float(__float2bfloat16_rn(fmaf(d0, x0, y)));
        if (row > 0) {
            const float x1 = __bfloat162float(x[prev_off + idx]);
            const float b1 = __bfloat162float(base_kern[2048 + idx]);
            const float d1 = __bfloat162float(dyn_row[128 + grp]);
            y = __bfloat162float(__float2bfloat16_rn(y + __bfloat162float(__float2bfloat16_rn(b1 * x1))));
            y = __bfloat162float(__float2bfloat16_rn(fmaf(d1, x1, y)));
        }
        float yf = __bfloat162float(__float2bfloat16_rn(y));
        yf = ds_had32_warp(yf, lane);
        xf[p] = yf;
        am = fmaxf(am, fabsf(yf));
    }

    __shared__ float sw_am[8];
    am = ds_warp_max(am);
    if (lane == 0) sw_am[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw_am[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) {
            float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw_am[0] = sc;
            if (out_sc) out_sc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = out_sc ? (1.0f / sw_am[0]) : 1.0f;
    __half2* dst = out_h2 + static_cast<int64_t>(row) * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const float vs = xf[p] * inv_sc;
        const float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
    }
}

// 13. GroupedDynamicCausalConv::finish() (stage 1) + Residual Add + Next RMSNorm.
// Grid: (bs), Block: 256.
__global__ void tf_dspark16_conv_finish_res_norm(
    const __nv_bfloat16* __restrict__ sub_out,    // [bs, 2048]
    const __nv_bfloat16* __restrict__ base_kern,  // [2, 2, 2048] (reads stage 1 at +4096)
    const __nv_bfloat16* __restrict__ dyn,        // [bs, 512] (reads stage 1 at +256)
    __nv_bfloat16* __restrict__ res_io,           // [bs, 2048] updated in-place
    const __nv_bfloat16* __restrict__ norm_w,     // [2048] (norm_offset=0.0f)
    __nv_bfloat16* __restrict__ norm_out,         // [bs, 2048]
    int bs, float eps
) {
    const int row = blockIdx.x;
    if (row >= bs) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(row) * 2048;
    const int64_t prev_off = static_cast<int64_t>(row - 1) * 2048;
    const __nv_bfloat16* base_s1 = base_kern + 4096;
    const __nv_bfloat16* dyn_s1 = dyn + static_cast<int64_t>(row) * 512 + 256;

    float rf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const int grp = idx >> 4;
        const float x0 = __bfloat162float(sub_out[row_off + idx]);
        const float b0 = __bfloat162float(base_s1[idx]);
        const float d0 = __bfloat162float(dyn_s1[grp]);
        float cy = __bfloat162float(__float2bfloat16_rn(b0 * x0));
        cy = __bfloat162float(__float2bfloat16_rn(fmaf(d0, x0, cy)));
        if (row > 0) {
            const float x1 = __bfloat162float(sub_out[prev_off + idx]);
            const float b1 = __bfloat162float(base_s1[2048 + idx]);
            const float d1 = __bfloat162float(dyn_s1[128 + grp]);
            cy = __bfloat162float(__float2bfloat16_rn(cy + __bfloat162float(__float2bfloat16_rn(b1 * x1))));
            cy = __bfloat162float(__float2bfloat16_rn(fmaf(d1, x1, cy)));
        }
        const float r_old = __bfloat162float(res_io[row_off + idx]);
        const __nv_bfloat16 r_bf = __float2bfloat16_rn(r_old + cy);
        res_io[row_off + idx] = r_bf;
        const float rv = __bfloat162float(r_bf);
        rf[p] = rv;
        sq = fmaf(rv, rv, sq);
    }
    sq = ds_warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sw[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        norm_out[row_off + idx] = __float2bfloat16_rn(rf[p] * inv * __bfloat162float(norm_w[idx]));
    }
}

// 14. QKV RMSNorm + Full NeoX RoPE (D=128, theta=1e7) + SWA=2048 Ring Store / Block Prep.
// Grid: (M, store_ctx ? hkv : (hq + hkv)), Block: 128.
__global__ void tf_dspark16_prep_qkv_rope_ring(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,      // [2048, hkv, 128] if store_ctx else [bs, hkv, 128]
    __nv_bfloat16* __restrict__ v_out,
    int64_t pos_base,
    int M, int hq, int hkv, int max_dst, int store_ctx
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    if (t >= M) return;
    const int wid = d >> 5, lane = d & 31;
    const int64_t pos = pos_base + t;
    const int qkv_stride = store_ctx ? (2 * hkv * 128) : ((hq + 2 * hkv) * 128);
    __shared__ float sw[4], sr[128];

    if (!store_ctx && h < hq) {
        const __nv_bfloat16* src = qkv + static_cast<int64_t>(t) * qkv_stride + h * 128;
        float qv = __bfloat162float(src[d]);
        float sq = ds_warp_sum(qv * qv);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? sw[lane] : 0.0f;
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
        }
        __syncthreads();
        sr[d] = __bfloat162float(__float2bfloat16_rn(qv * sw[0])) * __bfloat162float(q_nw[d]);
        __syncthreads();
        if (d < 64) {
            float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 128.0f));
            float ang = static_cast<float>(pos) * inv_freq;
            float sn, cs; sincosf(ang, &sn, &cs);
            float c_bf = __bfloat162float(__float2bfloat16_rn(cs));
            float s_bf = __bfloat162float(__float2bfloat16_rn(sn));
            float x0 = sr[d], x1 = sr[d + 64];
            q_out[(static_cast<int64_t>(t) * hq + h) * 128 + d]      = __float2bfloat16_rn(x0 * c_bf - x1 * s_bf);
            q_out[(static_cast<int64_t>(t) * hq + h) * 128 + d + 64] = __float2bfloat16_rn(x1 * c_bf + x0 * s_bf);
        }
    } else {
        const int kh = store_ctx ? h : (h - hq);
        const int kv_off_h = store_ctx ? 0 : hq;
        const __nv_bfloat16* ksrc = qkv + static_cast<int64_t>(t) * qkv_stride + (kv_off_h + kh) * 128;
        const __nv_bfloat16* vsrc = qkv + static_cast<int64_t>(t) * qkv_stride + (kv_off_h + hkv + kh) * 128;
        float kv = __bfloat162float(ksrc[d]);
        float sq = ds_warp_sum(kv * kv);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? sw[lane] : 0.0f;
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
        }
        __syncthreads();
        sr[d] = __bfloat162float(__float2bfloat16_rn(kv * sw[0])) * __bfloat162float(k_nw[d]);
        __syncthreads();
        const int dst_p = store_ctx ? static_cast<int>(pos & DS_RING_MASK) : t;
        if (store_ctx || dst_p < max_dst) {
            if (d < 64) {
                float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 128.0f));
                float ang = static_cast<float>(pos) * inv_freq;
                float sn, cs; sincosf(ang, &sn, &cs);
                float c_bf = __bfloat162float(__float2bfloat16_rn(cs));
                float s_bf = __bfloat162float(__float2bfloat16_rn(sn));
                float x0 = sr[d], x1 = sr[d + 64];
                k_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d]      = __float2bfloat16_rn(x0 * c_bf - x1 * s_bf);
                k_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d + 64] = __float2bfloat16_rn(x1 * c_bf + x0 * s_bf);
            }
            v_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d] = vsrc[d];
        }
    }
}

// 15. GQA-8 Split-K Tensor-Core Flash-Decoding Attention over Circular SWA=2048 Ring + Causal Block.
// Grid: (n_splits, hkv, (bs + 7) / 8), Block: 256.
__global__ void __launch_bounds__(256, 2)
tf_dspark16_attn_splitk_ring(
    const __nv_bfloat16* __restrict__ q,       // [bs, 16, 128]
    const __nv_bfloat16* __restrict__ k_ctx,   // [2048, 2, 128]
    const __nv_bfloat16* __restrict__ v_ctx,   // [2048, 2, 128]
    const __nv_bfloat16* __restrict__ k_blk,   // [bs, 2, 128]
    const __nv_bfloat16* __restrict__ v_blk,   // [bs, 2, 128]
    float* __restrict__ part_o,                // [bs, 16, n_splits, 128]
    float* __restrict__ part_m,                // [bs, 16, n_splits]
    float* __restrict__ part_l,                // [bs, 16, n_splits]
    int64_t anchor_pos,
    int bs, int hq, int hkv, int sliding_window, int is_causal, int n_splits
) {
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int t0 = blockIdx.z * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int h = kh * 8 + wid;
    const int eff_win = (sliding_window > 0 && sliding_window <= DS_RING_CAP) ? sliding_window : DS_RING_CAP;

    const int64_t blk_ctx_lo = (anchor_pos + t0 - eff_win + 1 > 0) ? (anchor_pos + t0 - eff_win + 1) : 0;
    const int ctx_len = (anchor_pos > blk_ctx_lo) ? static_cast<int>(anchor_pos - blk_ctx_lo) : 0;
    const int chunk = (ctx_len + n_splits - 1) / n_splits;
    const int64_t p_start = blk_ctx_lo + static_cast<int64_t>(sp) * chunk;
    const int64_t p_end = (p_start + chunk < anchor_pos) ? (p_start + chunk) : anchor_pos;

    if (p_start >= p_end && sp != 0) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int t = t0 + u;
            if (t < bs) {
                const int64_t idx = (static_cast<int64_t>(t) * hq + h) * n_splits + sp;
                if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                reinterpret_cast<float4*>(part_o + idx * 128)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    constexpr float SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    uint32_t q_b[8][2];
    const int t_q = t0 + gid;
    const __nv_bfloat16* qp = (t_q < bs) ? (q + (static_cast<int64_t>(t_q) * hq + h) * 128) : nullptr;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        if (qp) {
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + t4 * 2);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + 8 + t4 * 2);
            float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
            __half2 h0 = __floats2half2_rn(f0.x * SCALE_LOG2, f0.y * SCALE_LOG2);
            __half2 h1 = __floats2half2_rn(f1.x * SCALE_LOG2, f1.y * SCALE_LOG2);
            memcpy(&q_b[d][0], &h0, 4);
            memcpy(&q_b[d][1], &h1, 4);
        } else {
            q_b[d][0] = 0u; q_b[d][1] = 0u;
        }
    }

    const int q0 = t0 + t4 * 2, q1 = q0 + 1;
    const int64_t ctx_lo0 = (q0 < bs) ? ((anchor_pos + q0 - eff_win + 1 > 0) ? (anchor_pos + q0 - eff_win + 1) : 0) : (anchor_pos + 1);
    const int64_t ctx_lo1 = (q1 < bs) ? ((anchor_pos + q1 - eff_win + 1 > 0) ? (anchor_pos + q1 - eff_win + 1) : 0) : (anchor_pos + 1);
    const int blk_end0 = (q0 < bs) ? (is_causal ? (q0 + 1) : bs) : 0;
    const int blk_end1 = (q1 < bs) ? (is_causal ? (q1 + 1) : bs) : 0;

    float m_i0 = -1e30f, l_i0 = 0.0f, m_i1 = -1e30f, l_i1 = 0.0f;
    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};

    __shared__ alignas(16) uint4 s_KV[2][16][16];
    __shared__ alignas(16) __half2 s_P[8][16][4];

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;
    const int ld_kv = tid >> 7;
    const int ld_tid = tid & 127;
    const int ld_row = ld_tid >> 3;
    const int ld_c8 = ld_tid & 7;
    const int sw_c4_0 = (ld_c8 * 2) ^ (ld_row & 7);
    const int sw_c4_1 = (ld_c8 * 2 + 1) ^ (ld_row & 7);

    auto load_bf16_16_to_smem = [&](const __nv_bfloat16* src) {
        const uint4 r0 = reinterpret_cast<const uint4*>(src)[ld_c8 * 2 + 0];
        const uint4 r1 = reinterpret_cast<const uint4*>(src)[ld_c8 * 2 + 1];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        __half2 hv[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b0[i]);
            float2 f1 = __bfloat1622float2(b1[i]);
            hv[i]     = __floats2half2_rn(fminf(fmaxf(f0.x, -65000.0f), 65000.0f), fminf(fmaxf(f0.y, -65000.0f), 65000.0f));
            hv[4 + i] = __floats2half2_rn(fminf(fmaxf(f1.x, -65000.0f), 65000.0f), fminf(fmaxf(f1.y, -65000.0f), 65000.0f));
        }
        s_KV[ld_kv][ld_row][sw_c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
        s_KV[ld_kv][ld_row][sw_c4_1] = *reinterpret_cast<const uint4*>(&hv[4]);
    };

    auto run_tc_tile = [&](bool ok0_lo, bool ok1_lo, bool ok0_hi, bool ok1_hi) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t a0, a1, a2, a3;
            ds_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
            ds_mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_b[d][0], q_b[d][1]);
        }
        if (!ok0_lo) s0 = -1e20f;
        if (!ok1_lo) s1 = -1e20f;
        if (!ok0_hi) s2 = -1e20f;
        if (!ok1_hi) s3 = -1e20f;

        float mt0 = fmaxf(s0, s2), mt1 = fmaxf(s1, s3);
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
        }
        const bool v0 = (mt0 > -1e19f);
        const float m_new0 = v0 ? fmaxf(m_i0, mt0) : m_i0;
        const float alpha0 = (v0 && m_i0 > -1e19f && m_new0 > m_i0) ? ds_exp2f(m_i0 - m_new0) : 1.0f;
        const float p0 = (v0 && ok0_lo) ? ds_exp2f(s0 - m_new0) : 0.0f;
        const float p2 = (v0 && ok0_hi) ? ds_exp2f(s2 - m_new0) : 0.0f;
        float lt0 = p0 + p2;
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
        if (v0) { l_i0 = l_i0 * alpha0 + lt0; m_i0 = m_new0; }

        const bool v1 = (mt1 > -1e19f);
        const float m_new1 = v1 ? fmaxf(m_i1, mt1) : m_i1;
        const float alpha1 = (v1 && m_i1 > -1e19f && m_new1 > m_i1) ? ds_exp2f(m_i1 - m_new1) : 1.0f;
        const float p1 = (v1 && ok1_lo) ? ds_exp2f(s1 - m_new1) : 0.0f;
        const float p3 = (v1 && ok1_hi) ? ds_exp2f(s3 - m_new1) : 0.0f;
        float lt1 = p1 + p3;
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
        if (v1) { l_i1 = l_i1 * alpha1 + lt1; m_i1 = m_new1; }

        if (alpha0 != 1.0f || alpha1 != 1.0f) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                o0[d] *= alpha0; o2[d] *= alpha0;
                o1[d] *= alpha1; o3[d] *= alpha1;
            }
        }
        s_P[wid][gid][t4]     = __floats2half2_rn(p0, p1);
        s_P[wid][gid + 8][t4] = __floats2half2_rn(p2, p3);
        __syncwarp();
        uint32_t pb0, pb1;
        ds_ldmatrix_x2_trans(pb0, pb1, &s_P[wid][lane & 15][0]);
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t a0, a1, a2, a3;
            ds_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[1][tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
            ds_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
        }
    };

    #pragma unroll 1
    for (int64_t p_tile = p_start; p_tile < p_end; p_tile += 16) {
        const int n_rows = static_cast<int>((p_end - p_tile < 16) ? (p_end - p_tile) : 16);
        if (ld_row < n_rows) {
            const int ring_p = static_cast<int>((p_tile + ld_row) & DS_RING_MASK);
            const int64_t off = (static_cast<int64_t>(ring_p) * hkv + kh) * 128;
            load_bf16_16_to_smem((ld_kv == 0) ? (k_ctx + off) : (v_ctx + off));
        } else {
            s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
            s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        const int64_t pos_lo = p_tile + gid, pos_hi = p_tile + gid + 8;
        run_tc_tile(
            (gid < n_rows) && (q0 < bs) && (pos_lo >= ctx_lo0),
            (gid < n_rows) && (q1 < bs) && (pos_lo >= ctx_lo1),
            (gid + 8 < n_rows) && (q0 < bs) && (pos_hi >= ctx_lo0),
            (gid + 8 < n_rows) && (q1 < bs) && (pos_hi >= ctx_lo1));
        __syncthreads();
    }

    if (sp == 0) {
        for (int j0 = 0; j0 < bs; j0 += 16) {
            const int n_rows = min(16, bs - j0);
            if (ld_row < n_rows) {
                const int64_t off = (static_cast<int64_t>(j0 + ld_row) * hkv + kh) * 128;
                load_bf16_16_to_smem((ld_kv == 0) ? (k_blk + off) : (v_blk + off));
            } else {
                s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
                s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
            const int j_lo = j0 + gid, j_hi = j0 + gid + 8;
            run_tc_tile(
                (gid < n_rows) && (q0 < bs) && (j_lo < blk_end0),
                (gid < n_rows) && (q1 < bs) && (j_lo < blk_end1),
                (gid + 8 < n_rows) && (q0 < bs) && (j_hi < blk_end0),
                (gid + 8 < n_rows) && (q1 < bs) && (j_hi < blk_end1));
            __syncthreads();
        }
    }

    if (gid == 0) {
        if (q0 < bs) {
            const int64_t idx0 = (static_cast<int64_t>(q0) * hq + h) * n_splits + sp;
            part_m[idx0] = (m_i0 > -1e19f) ? (m_i0 * LN2) : -1e30f;
            part_l[idx0] = l_i0;
        }
        if (q1 < bs) {
            const int64_t idx1 = (static_cast<int64_t>(q1) * hq + h) * n_splits + sp;
            part_m[idx1] = (m_i1 > -1e19f) ? (m_i1 * LN2) : -1e30f;
            part_l[idx1] = l_i1;
        }
    }
    float* s_out = reinterpret_cast<float*>(&s_KV[0][0][0]) + wid * 256;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int u0 = p * 2, u1 = u0 + 1;
        if (t0 + u0 >= bs) break;
        if (t4 == p) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                s_out[0 * 128 + d * 16 + gid]     = o0[d];
                s_out[0 * 128 + d * 16 + gid + 8] = o2[d];
                s_out[1 * 128 + d * 16 + gid]     = o1[d];
                s_out[1 * 128 + d * 16 + gid + 8] = o3[d];
            }
        }
        __syncwarp();
        const int64_t idx0 = (static_cast<int64_t>(t0 + u0) * hq + h) * n_splits + sp;
        reinterpret_cast<float4*>(part_o + idx0 * 128)[lane] = reinterpret_cast<const float4*>(s_out + 0 * 128)[lane];
        if (t0 + u1 < bs) {
            const int64_t idx1 = (static_cast<int64_t>(t0 + u1) * hq + h) * n_splits + sp;
            reinterpret_cast<float4*>(part_o + idx1 * 128)[lane] = reinterpret_cast<const float4*>(s_out + 1 * 128)[lane];
        }
        __syncwarp();
    }
}

// 16. Split-K Attention Merge + Fused BF16 Round + Warp Had-32 -> [bs, 1024] FP16x2 for 3-bit O-proj.
// Grid: (bs, hq), Block: 32.
__global__ void tf_dspark16_attn_merge_had32(
    const float* __restrict__ part_o, // [bs, hq, n_splits, 128]
    const float* __restrict__ part_m, // [bs, hq, n_splits]
    const float* __restrict__ part_l, // [bs, hq, n_splits]
    __half2* __restrict__ out_had_h2, // [bs, hq * 64]
    int hq, int n_splits
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int64_t base_ml = (static_cast<int64_t>(t) * hq + h) * n_splits;

    float m_sp = (lane < n_splits) ? part_m[base_ml + lane] : -1e30f;
    float l_sp = (lane < n_splits) ? part_l[base_ml + lane] : 0.0f;
    const float g_max = ds_warp_max(m_sp);
    const float w_sp = (lane < n_splits && l_sp > 0.0f) ? __expf(m_sp - g_max) : 0.0f;
    const float g_l = ds_warp_sum(l_sp * w_sp);
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    __shared__ float s_w[32];
    __shared__ float s_y[128];
    s_w[lane] = w_sp;
    __syncwarp();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float wsp = s_w[sp];
        if (wsp == 0.0f) continue;
        const float4 po = reinterpret_cast<const float4*>(part_o + (base_ml + sp) * 128)[lane];
        a0 = fmaf(po.x, wsp, a0);
        a1 = fmaf(po.y, wsp, a1);
        a2 = fmaf(po.z, wsp, a2);
        a3 = fmaf(po.w, wsp, a3);
    }

    const __nv_bfloat162 ob0 = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
    const __nv_bfloat162 ob1 = __floats2bfloat162_rn(a2 * inv_l, a3 * inv_l);
    const float2 f0 = __bfloat1622float2(ob0);
    const float2 f1 = __bfloat1622float2(ob1);
    s_y[lane * 4 + 0] = f0.x;
    s_y[lane * 4 + 1] = f0.y;
    s_y[lane * 4 + 2] = f1.x;
    s_y[lane * 4 + 3] = f1.y;
    __syncwarp();

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float hy = ds_had32_warp(s_y[g * 32 + lane], lane);
        s_y[g * 32 + lane] = hy;
        __syncwarp();
        if (lane < 16) {
            out_had_h2[(static_cast<int64_t>(t) * hq + h) * 64 + g * 16 + lane] =
                __floats2half2_rn(s_y[g * 32 + 2 * lane], s_y[g * 32 + 2 * lane + 1]);
        }
    }
}

// 17. Fused SwiGLU + BF16 Round + Warp Had-32 -> [M, I/2] FP16x2 for 3-bit down_proj.
// Grid: ((M * I + 255) / 256), Block: 256. (I = 6144 is multiple of 256).
__global__ void tf_dspark16_swiglu_had32(
    const __nv_bfloat16* __restrict__ gu, // [M, 2 * I]
    __half2* __restrict__ out_had_h2,     // [M, I / 2]
    int M, int I
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * I) return;
    const int m = idx / I;
    const int i = idx - m * I;
    const float g = __bfloat162float(gu[static_cast<int64_t>(m) * (2 * I) + i]);
    const float u = __bfloat162float(gu[static_cast<int64_t>(m) * (2 * I) + I + i]);
    const float y = __bfloat162float(__float2bfloat16_rn(ds_silu(g) * u));

    const int lane = threadIdx.x & 31;
    const float hy = ds_had32_warp(y, lane);
    const float partner = __shfl_xor_sync(0xffffffffu, hy, 1);
    if ((lane & 1) == 0) {
        out_had_h2[idx >> 1] = __floats2half2_rn(hy, partner);
    }
}

// 18. Overflow-Proof Scaled Had-32 Pre-Rotation (K=2048 -> [M, 1024] FP16x2 + [M] FP32 scale).
// Grid: (M), Block: 256.
__global__ void tf_dspark16_had32_k2048_scaled(
    const __nv_bfloat16* __restrict__ X, // [M, 2048]
    __half2* __restrict__ X_had_h2,      // [M, 1024]
    float* __restrict__ X_sc,            // [M]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* row = X + static_cast<int64_t>(m) * 2048;

    float hv[8];
    float am = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const float v = __bfloat162float(row[g * 32 + lane]);
        const float h = ds_had32_warp(v, lane);
        hv[p] = h;
        am = fmaxf(am, fabsf(h));
    }
    am = ds_warp_max(am);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) {
            float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            if (X_sc) X_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv = X_sc ? (1.0f / sw[0]) : 1.0f;
    __half2* dst = X_had_h2 + static_cast<int64_t>(m) * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const float vs = hv[p] * inv;
        const float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
    }
}

// 19. Precompute Markov sel_hidden_proj [256] + WideEngram-56 q_proj [64] & q_proj_56 [64] for all K slots.
// Grid: (K, has_engram ? 384 : 256), Block: 128.
__global__ void tf_dspark16_prep_slot_projs(
    const __nv_bfloat16* __restrict__ pred_h,          // [K, 2048]
    const __nv_bfloat16* __restrict__ sel_hidden_proj, // [256, 2048]
    const __nv_bfloat16* __restrict__ eng_q_proj,      // nullable [64, 2048]
    const __nv_bfloat16* __restrict__ eng_q_proj_56,   // nullable [64, 2048]
    float* __restrict__ d_hp,                          // [K, 256]
    float* __restrict__ d_q34,                         // nullable [K, 64]
    float* __restrict__ d_q56,                         // nullable [K, 64]
    int K
) {
    const int j = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    if (j >= K) return;

    const __nv_bfloat16* w_row = nullptr;
    if (row < 256) {
        w_row = sel_hidden_proj + static_cast<int64_t>(row) * 2048;
    } else if (row < 320) {
        if (!eng_q_proj) return;
        w_row = eng_q_proj + static_cast<int64_t>(row - 256) * 2048;
    } else {
        if (!eng_q_proj_56) return;
        w_row = eng_q_proj_56 + static_cast<int64_t>(row - 320) * 2048;
    }

    const uint4* hp4 = reinterpret_cast<const uint4*>(pred_h + static_cast<int64_t>(j) * 2048);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_row);
    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int c8 = p * 128 + tid;
        const uint4 hv = hp4[c8];
        const uint4 wv = wp4[c8];
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf = __bfloat1622float2(hb[i]), wf = __bfloat1622float2(wb[i]);
            acc = fmaf(hf.x, wf.x, fmaf(hf.y, wf.y, acc));
        }
    }
    acc = ds_warp_sum(acc);
    __shared__ float sw[4];
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = (sw[0] + sw[1]) + (sw[2] + sw[3]);
        if (row < 256) {
            d_hp[j * 256 + row] = __bfloat162float(__float2bfloat16_rn(tot));
        } else if (row < 320) {
            d_q34[j * 64 + (row - 256)] = tot;
        } else {
            d_q56[j * 64 + (row - 320)] = tot;
        }
    }
}

// 20. Exact 62-bit Dual-Gated 8-Table WideEngram-56 + Context-Modulated Markov Vector -> INT8 d_ei8[256] + d_esc[1].
// Grid: (1), Block: 256.
__global__ void tf_dspark16_engram56_markov_vec(
    const float* __restrict__ d_hp,                // [K, 256]
    const float* __restrict__ d_q34,               // nullable [K, 64]
    const float* __restrict__ d_q56,               // nullable [K, 64]
    const __nv_bfloat16* __restrict__ sel_pred_cb, // [248320, 256]
    const __nv_bfloat16* __restrict__ e3_0,
    const __nv_bfloat16* __restrict__ e3_1,
    const __nv_bfloat16* __restrict__ e4_0,
    const __nv_bfloat16* __restrict__ e4_1,
    const __nv_bfloat16* __restrict__ e5_0,
    const __nv_bfloat16* __restrict__ e5_1,
    const __nv_bfloat16* __restrict__ e6_0,
    const __nv_bfloat16* __restrict__ e6_1,
    const __nv_bfloat16* __restrict__ eng_k_proj,    // nullable [64, 256]
    const __nv_bfloat16* __restrict__ eng_k_proj_56, // nullable [64, 256]
    float gate_scale, float gate_bias,
    float gate_scale_56, float gate_bias_56,
    int slots_34, int slots_56,
    const int32_t* __restrict__ d_hist_init,       // [5] = {t5, t4, t3, t2, t1}
    int32_t* __restrict__ d_hist_cur,              // [5] rolling history
    int8_t* __restrict__ d_ei8,                    // [256]
    float* __restrict__ d_esc,                     // [1]
    int j
) {
    const int r = threadIdx.x; // 0..255
    const int wid = r >> 5, lane = r & 31;
    if (j == 0 && r < 5) d_hist_cur[r] = d_hist_init[r];
    __syncthreads();

    __shared__ float s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[10];

    const int32_t t5 = d_hist_cur[0];
    const int32_t t4 = d_hist_cur[1];
    const int32_t t3 = d_hist_cur[2];
    const int32_t t2 = d_hist_cur[3];
    const int32_t t1 = d_hist_cur[4];

    const int32_t t1_cl = max(0, min(DS_VOCAB_SIZE - 1, t1));
    const float p1 = __bfloat162float(sel_pred_cb[static_cast<int64_t>(t1_cl) * 256 + r]);
    const float hp = d_hp[j * 256 + r];
    float e_r = __bfloat162float(__float2bfloat16_rn(p1 * hp));

    if (e3_0 && eng_k_proj && d_q34) {
        const uint64_t sm34 = static_cast<uint64_t>(slots_34 - 1);
        const uint64_t sm56 = static_cast<uint64_t>(slots_56 - 1);
        const uint64_t a1 = static_cast<uint64_t>(t1) & 0x3FFFFULL;
        const uint64_t a2 = static_cast<uint64_t>(t2) & 0x3FFFFULL;
        const uint64_t a3 = static_cast<uint64_t>(t3) & 0x3FFFFULL;
        const uint64_t a4 = static_cast<uint64_t>(t4) & 0x3FFFFULL;
        const uint64_t a5 = static_cast<uint64_t>(t5) & 0x3FFFFULL;

        const uint64_t key2 = (a2 << 18) | a1;
        const uint64_t key3 = (a3 << 36) | key2;
        const uint64_t key4 = ds_eng_chain62(key3, a4, 0x243F6A8885A308D3ULL, 0x13198A2E03707345ULL);
        const uint64_t key5 = ds_eng_chain62(key4, a5, 0x2B7E151628AED2A7ULL, 0x3C6EF372FE94F82BULL);

        const uint64_t h3a = ds_eng_mix62(key2 ^ 0x1A2B3C4D5E6F7081ULL, 0x2545F4914F6CDD1DULL, 0x369DEA0F31A53F85ULL, sm34);
        const uint64_t h3b = ds_eng_mix62(key2 ^ 0x2938475610293847ULL, 0x1D8E4E27C47D124FULL, 0x27BB2EE687B0B0FDULL, sm34);
        const uint64_t h4a = ds_eng_mix62(key3 ^ 0x3141592653589793ULL, 0x21F0AAAD1B873593ULL, 0x1E35A7BD29A5B7C5ULL, sm34);
        const uint64_t h4b = ds_eng_mix62(key3 ^ 0x0F1E2D3C4B5A6978ULL, 0x3243F6A8885A308DULL, 0x13198A2E03707345ULL, sm34);
        const uint64_t h5a = ds_eng_mix62(key4 ^ 0x1428571428571429ULL, 0x2A5B7C9D1E3F5071ULL, 0x3719283746556473ULL, sm56);
        const uint64_t h5b = ds_eng_mix62(key4 ^ 0x2F1E0D9C8B7A6957ULL, 0x19B8A79685746351ULL, 0x2C3D4E5F60718293ULL, sm56);
        const uint64_t h6a = ds_eng_mix62(key5 ^ 0x336699CCFF001123ULL, 0x2718281828459045ULL, 0x1618033988749895ULL, sm56);
        const uint64_t h6b = ds_eng_mix62(key5 ^ 0x0D1E2F3A4B5C6D79ULL, 0x3579BDF13579BDF1ULL, 0x1F2E3D4C5B6A7987ULL, sm56);

        const float v34 = 0.5f * (
            (__bfloat162float(e3_0[h3a * 256 + r]) + __bfloat162float(e3_1[h3b * 256 + r])) +
            (__bfloat162float(e4_0[h4a * 256 + r]) + __bfloat162float(e4_1[h4b * 256 + r])));
        const float v56 = 0.5f * (
            (__bfloat162float(e5_0[h5a * 256 + r]) + __bfloat162float(e5_1[h5b * 256 + r])) +
            (__bfloat162float(e6_0[h6a * 256 + r]) + __bfloat162float(e6_1[h6b * 256 + r])));
        s_e34[r] = v34;
        s_e56[r] = v56;
        __syncthreads();

        if (r < 64) {
            const __nv_bfloat16* kr = eng_k_proj + r * 256;
            float sum = 0.0f;
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + c));
                sum = fmaf(kf.x, s_e34[c], fmaf(kf.y, s_e34[c + 1], sum));
            }
            s_k34[r] = sum;
        } else if (r < 128) {
            const int g = r - 64;
            const __nv_bfloat16* kr = eng_k_proj_56 + g * 256;
            float sum = 0.0f;
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + c));
                sum = fmaf(kf.x, s_e56[c], fmaf(kf.y, s_e56[c + 1], sum));
            }
            s_k56[g] = sum;
        }
        __syncthreads();

        if (wid == 0) {
            const float q0 = d_q34[j * 64 + lane], q1 = d_q34[j * 64 + lane + 32];
            const float k0 = s_k34[lane],          k1 = s_k34[lane + 32];
            const float qsq = ds_warp_sum(q0 * q0 + q1 * q1);
            const float ksq = ds_warp_sum(k0 * k0 + k1 * k1);
            const float qr  = rsqrtf(qsq * (1.0f / 64.0f) + 1e-6f);
            const float kr  = rsqrtf(ksq * (1.0f / 64.0f) + 1e-6f);
            const float dot = ds_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
            if (lane == 0) s_sw[8] = ds_sigmoid((dot * (1.0f / 64.0f)) * gate_scale + gate_bias);
        } else if (wid == 1) {
            const float q0 = d_q56[j * 64 + lane], q1 = d_q56[j * 64 + lane + 32];
            const float k0 = s_k56[lane],          k1 = s_k56[lane + 32];
            const float qsq = ds_warp_sum(q0 * q0 + q1 * q1);
            const float ksq = ds_warp_sum(k0 * k0 + k1 * k1);
            const float qr  = rsqrtf(qsq * (1.0f / 64.0f) + 1e-6f);
            const float kr  = rsqrtf(ksq * (1.0f / 64.0f) + 1e-6f);
            const float dot = ds_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
            if (lane == 0) s_sw[9] = ds_sigmoid((dot * (1.0f / 64.0f)) * gate_scale_56 + gate_bias_56);
        }
        __syncthreads();
        const float eng_r = __bfloat162float(__float2bfloat16_rn(s_sw[8] * v34 + s_sw[9] * v56));
        e_r = __bfloat162float(__float2bfloat16_rn(e_r + eng_r));
    }

    float am = ds_warp_max(fabsf(e_r));
    if (lane == 0) s_sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? s_sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) s_sw[0] = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    }
    __syncthreads();
    const float esc = s_sw[0];
    if (r == 0) d_esc[0] = esc;
    d_ei8[r] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(e_r * (1.0f / esc)))));
}

// 21. INT8 DP4A Markov + Base Unary Logit Scoring + Exact Per-CTA Top-8 & LogSumExp (Stage 1 of 2).
// Grid: ((V_sub + 255) / 256) (= 128 for V_sub=32768), Block: 256. Uses L2-cached ld.global.ca on 8.52 MB sel_succ_i8.
__global__ void __launch_bounds__(256, 3)
tf_dspark16_dp4a_score_topk(
    const __nv_bfloat16* __restrict__ base_bf16,  // [K, V_sub]
    const int8_t* __restrict__ sel_succ_i8,       // [V_mk, 256]
    const float* __restrict__ sel_succ_sc,        // [V_mk]
    const int8_t* __restrict__ d_ei8,             // [256]
    const float* __restrict__ d_esc,              // [1]
    int32_t* __restrict__ d_blk_ids,              // [n_blks, 8]
    float* __restrict__ d_blk_vals,               // [n_blks, 8]
    float* __restrict__ d_blk_max,                // [n_blks]
    float* __restrict__ d_blk_sum,                // [n_blks]
    int j, int V_sub, float inv_temp, int V_mk, float ext_bias
) {
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;

    const __nv_bfloat16* brow = base_bf16 + static_cast<int64_t>(j) * V_sub;
    const int v_blk0 = blk * 256;
    const int v_blk1 = min(V_sub, v_blk0 + 256);
    const int n_loc = max(0, v_blk1 - v_blk0);

    __shared__ float s_lg[256];
    if (v_blk0 < V_mk) {
        const int v0 = v_blk0 + wid * 32;
        const int v1 = min(min(v_blk1, V_mk), v0 + 32);
        const uint2* s8_base = reinterpret_cast<const uint2*>(sel_succ_i8);
        const float e_sc = d_esc[0];
        const uint2 e2 = reinterpret_cast<const uint2*>(d_ei8)[lane];
        const int e_p0 = static_cast<int>(e2.x);
        const int e_p1 = static_cast<int>(e2.y);

        #pragma unroll 4
        for (int v = v0; v < v1; ++v) {
            const uint2 w2 = ds_ld_ca_u2(s8_base + static_cast<int64_t>(v) * 32 + lane);
            int acc = __dp4a(static_cast<int>(w2.x), e_p0, 0);
            acc     = __dp4a(static_cast<int>(w2.y), e_p1, acc);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0) {
                const float raw = __bfloat162float(brow[v]) + static_cast<float>(acc) * sel_succ_sc[v] * e_sc;
                s_lg[v - v_blk0] = raw * inv_temp;
            }
        }
        if (v_blk0 + tid >= V_mk && tid < n_loc) {
            s_lg[tid] = (__bfloat162float(brow[v_blk0 + tid]) + ext_bias) * inv_temp;
        }
        if (tid >= n_loc) s_lg[tid] = -1e30f;
    } else {
        s_lg[tid] = (tid < n_loc) ? ((__bfloat162float(brow[v_blk0 + tid]) + ext_bias) * inv_temp) : -1e30f;
    }
    __syncthreads();

    float my_v = s_lg[tid];
    float lmax = ds_warp_max(my_v);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float cmax = sw[0];

    float lsum = ds_warp_sum((tid < n_loc) ? __expf(my_v - cmax) : 0.0f);
    if (lane == 0) sw[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            d_blk_max[blk] = cmax;
            d_blk_sum[blk] = s;
        }
    }

    __shared__ uint64_t sw_pk[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint64_t pk = ds_pack_max_val_id(my_v, static_cast<uint32_t>(tid));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        uint64_t best = sw_pk[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (sw_pk[w] > best) best = sw_pk[w];
        const int best_loc = static_cast<int>(best & 0xFFFFFFFFull);
        if (tid == best_loc) {
            d_blk_ids[blk * 8 + k]  = v_blk0 + best_loc;
            d_blk_vals[blk * 8 + k] = my_v;
            my_v = -1e30f;
        }
    }
}

// 22. Exact Global Top-16 Reduction + Full-Vocab Log-Softmax + Greedy/Philox Sampling + Calibrated Confidence + Rolling Hist!
// Grid: (1), Block: ((n_blks + 31) & ~31) (= 128 for V_sub=32768).
__global__ void tf_dspark16_topk_reduce(
    const int32_t* __restrict__ d_blk_ids,     // [n_blks, 8]
    const float* __restrict__ d_blk_vals,      // [n_blks, 8]
    const float* __restrict__ d_blk_max,       // [n_blks]
    const float* __restrict__ d_blk_sum,       // [n_blks]
    const int32_t* __restrict__ d_sub_ids,     // [V_sub]
    int32_t* __restrict__ d_hist_cur,          // [5] shifted in-place for slot j+1
    uint32_t* __restrict__ d_draft_toks,       // [K_depth]
    float* __restrict__ d_dr_conf_probs,       // [K_depth]
    int j, int K_cand, float temperature, int top_k, float top_p,
    uint64_t seed, uint64_t step_idx, int n_blks
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int n_warps = (n_blks + 31) >> 5;

    const float bmax = (tid < n_blks) ? d_blk_max[tid] : -1e30f;
    const float bsum = (tid < n_blks) ? d_blk_sum[tid] : 0.0f;
    float gmax = ds_warp_max(bmax);
    __shared__ float sw[16];
    if (lane == 0) sw[wid] = gmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < n_warps) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float global_max = sw[0];

    float gsum = ds_warp_sum((tid < n_blks) ? (bsum * __expf(bmax - global_max)) : 0.0f);
    if (lane == 0) sw[wid] = gsum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < n_warps) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sw[0] = global_max + logf(fmaxf(s, 1e-30f));
    }
    __syncthreads();
    const float log_Z = sw[0];

    __shared__ uint64_t sw_pk[16];
    __shared__ int32_t s_top_sub[16];
    __shared__ int32_t s_top_id[16];
    __shared__ float   s_top_lp[16];
    __shared__ float   s_qf[16];
    int ptr = 0;
    float head_v = (tid < n_blks) ? d_blk_vals[tid * 8] : -1e30f;
    const int k_cap = min(16, K_cand);

    for (int k = 0; k < k_cap; ++k) {
        uint64_t pk = ds_pack_max_val_id(head_v, static_cast<uint32_t>(tid * 8 + ptr));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        uint64_t best = sw_pk[0];
        for (int w = 1; w < n_warps; ++w) {
            if (sw_pk[w] > best) best = sw_pk[w];
        }
        const int best_idx = static_cast<int>(best & 0xFFFFFFFFull);
        const int win_blk = best_idx >> 3;
        if (tid == win_blk && tid < n_blks) {
            s_top_sub[k] = best_idx;
            s_top_lp[k]  = head_v - log_Z;
            ++ptr;
            head_v = (ptr < 8) ? d_blk_vals[tid * 8 + ptr] : -1e30f;
        }
    }
    __syncthreads();

    if (tid < k_cap) {
        const int sub_v = d_blk_ids[s_top_sub[tid]];
        s_top_id[tid] = d_sub_ids[sub_v];
    }
    __syncthreads();

    if (tid == 0) {
        int32_t chosen_tok = s_top_id[0];
        int pick_k = 0;
        float top1_p = fminf(1.0f, fmaxf(1e-4f, expf(s_top_lp[0])));

        if (temperature > 0.0f) {
            const int k_eff = (top_k > 0 && top_k < k_cap) ? top_k : k_cap;
            float zf = 0.0f;
            for (int k = 0; k < k_eff; ++k) {
                s_qf[k] = __expf(s_top_lp[k]);
                zf += s_qf[k];
            }
            const float inv_zf = (zf > 0.0f) ? (1.0f / zf) : (1.0f / static_cast<float>(k_eff));
            float nuc = 0.0f;
            int ql = 0;
            for (int k = 0; k < k_eff; ++k) {
                s_qf[k] *= inv_zf;
                nuc += s_qf[k];
                ql = k + 1;
                if (top_p > 0.0f && top_p < 1.0f && nuc >= top_p) break;
            }
            const float inv_nuc = (nuc > 0.0f) ? (1.0f / nuc) : 1.0f;
            const double u = ds_philox_u01_f64(seed, step_idx * 32ull + static_cast<uint64_t>(j), 0ull);
            double cum = 0.0;
            int pick_q = ql - 1;
            for (int k = 0; k < ql; ++k) {
                cum += static_cast<double>(s_qf[k] * inv_nuc);
                if (u <= cum) { pick_q = k; break; }
            }
            chosen_tok = s_top_id[pick_q];
            pick_k = pick_q;
            top1_p = fminf(1.0f, fmaxf(1e-4f, s_qf[pick_q] * inv_nuc));
        }

        d_draft_toks[j] = static_cast<uint32_t>(chosen_tok);
        if (d_dr_conf_probs) {
            float p_conf = top1_p;
            if (temperature > 0.0f && temperature < 0.85f) {
                const float alpha = temperature * (1.0f / 0.85f);
                const float lp0 = s_top_lp[0];
                float zc = 0.0f;
                for (int k = 0; k < k_cap; ++k) zc += __expf((s_top_lp[k] - lp0) * alpha);
                p_conf = __expf((s_top_lp[pick_k] - lp0) * alpha) / fmaxf(zc, 1e-12f);
            }
            d_dr_conf_probs[j] = fminf(1.0f, fmaxf(1e-4f, p_conf));
        }

        // Shift 5-token rolling history in-place for slot j+1 WideEngram-56 + Markov!
        d_hist_cur[0] = d_hist_cur[1];
        d_hist_cur[1] = d_hist_cur[2];
        d_hist_cur[2] = d_hist_cur[3];
        d_hist_cur[3] = d_hist_cur[4];
        d_hist_cur[4] = chosen_tok;
    }
}

// 23. Optional 2-pass iterative diffusion denoising prep (zero sync, 100% graphable).
// Grid: (1), Block: 32.
__global__ void tf_dspark16_prep_pass2(
    int32_t* __restrict__ d_dr_tok_ids,
    const uint32_t* __restrict__ d_draft_toks,
    const int32_t* __restrict__ d_hist_init,
    int32_t* __restrict__ d_hist_cur,
    int32_t mask_id, int bs, int u_unmask
) {
    if (threadIdx.x != 0) return;
    for (int i = 0; i < u_unmask && (1 + i) < bs; ++i) {
        d_dr_tok_ids[1 + i] = static_cast<int32_t>(d_draft_toks[i]);
    }
    for (int i = 1 + u_unmask; i < bs; ++i) {
        d_dr_tok_ids[i] = mask_id;
    }
    int32_t h[5];
    #pragma unroll
    for (int k = 0; k < 5; ++k) h[k] = d_hist_init[k];
    for (int i = 0; i < u_unmask; ++i) {
        h[0] = h[1]; h[1] = h[2]; h[2] = h[3]; h[3] = h[4];
        h[4] = static_cast<int32_t>(d_draft_toks[i]);
    }
    #pragma unroll
    for (int k = 0; k < 5; ++k) d_hist_cur[k] = h[k];
}

// ================================================================================================
// V14-P1: Device-Table Multi-Lane Taps + Batched Q4-DSpark-16 Kernels (0 spills, sm_110a native)
// ================================================================================================

struct alignas(16) DsparkTapLaneJob {
    uint64_t ring;
    int32_t row0;
    int32_t rows;
};
static_assert(sizeof(DsparkTapLaneJob) == 16, "DsparkTapLaneJob must be 16 bytes");

struct alignas(8) DsparkAbsorbRow {
    uint64_t tap_ring;
    uint64_t hc4_row;
    uint64_t kv_ring;
    int64_t src_pos;
    int64_t dst_pos;
};
static_assert(sizeof(DsparkAbsorbRow) == 40, "DsparkAbsorbRow must be 40 bytes");

struct alignas(16) DsparkAttnLane {
    uint64_t kv_ring;
    int64_t anchor_pos;
    int32_t bs;
    int32_t eff_swa;
    int32_t _pad0;
    int32_t _pad1;
};
static_assert(sizeof(DsparkAttnLane) == 32, "DsparkAttnLane must be 32 bytes");

struct alignas(8) DsparkHeadLane {
    uint64_t seed;
    uint64_t step_idx;
    float temp;
    float inv_temp;
    float top_p;
    int32_t top_k;
    int32_t depth;
    int32_t _pad;
};
static_assert(sizeof(DsparkHeadLane) == 40, "DsparkHeadLane must be 40 bytes");

// 24. Device-Table Multi-Lane Taps (unlocks dev_ok=true pooled CUDA graphs when taps_on==true!).
// Grid: (widest, 1, n_lanes), Block: 256. Exact bit-match to fn_tap_rows (flashnext_tap.cuh).
__global__ void __launch_bounds__(256)
tf_dspark16_tap_rows_lanes(
    const __nv_bfloat16* __restrict__ H,
    const int* __restrict__ POS0,
    const DsparkTapLaneJob* __restrict__ jobs,
    int R, int width, int at, int D, int S, int mode
) {
    const int lane_id = blockIdx.z;
    const int r = blockIdx.x;
    const DsparkTapLaneJob jb = jobs[lane_id];
    if (jb.ring == 0ull || r >= jb.rows) return;
    const long long p = static_cast<long long>(POS0[lane_id * 4]) + r;
    const __nv_bfloat16* src = H + static_cast<size_t>(jb.row0 + r) * static_cast<size_t>(S) * static_cast<size_t>(D);
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(jb.ring) + static_cast<size_t>(p % R) * static_cast<size_t>(width) + at;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float v = 0.0f;
        if (mode >= 2) {
            v = __bfloat162float(src[static_cast<size_t>(mode - 2) * static_cast<size_t>(D) + c]);
        } else {
            for (int s = 0; s < S; ++s) v = __fadd_rn(v, __bfloat162float(src[static_cast<size_t>(s) * static_cast<size_t>(D) + c]));
            if (mode == 0) v = __fmul_rn(v, 1.0f / static_cast<float>(S));
        }
        dst[c] = __float2bfloat16_rn(v);
    }
}

// 25. Batched Tap-Ring Gather + Had-32 over heterogeneous streams (Grid: (M, K_in / 256, 1), Block: 256).
__global__ void tf_dspark16_gather_taps_had32_batch(
    const DsparkAbsorbRow* __restrict__ rows_meta,
    int64_t ring_rows,
    __half2* __restrict__ out_had_h2,
    int M, int K_in
) {
    const int m = blockIdx.x;
    const int c_blk = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    if (m >= M) return;
    const int col = c_blk * 256 + wid * 32 + lane;
    if (col >= K_in) return;
    const DsparkAbsorbRow rm = rows_meta[m];
    const __nv_bfloat16* tap_ring = reinterpret_cast<const __nv_bfloat16*>(rm.tap_ring);
    const int64_t rrow = rm.src_pos % ring_rows;
    const float v = __bfloat162float(tap_ring[rrow * K_in + col]);
    const float hy = ds_had32_warp(v, lane);
    const float partner = __shfl_xor_sync(0xffffffffu, hy, 1);
    if ((lane & 1) == 0) {
        out_had_h2[static_cast<int64_t>(m) * (K_in >> 1) + (col >> 1)] = __floats2half2_rn(hy, partner);
    }
}

// 26. Batched Post-L39 HC4 RMSNorm + Had-32 (Grid: (M, 4, 1), Block: 256).
__global__ void tf_dspark16_hc4_norm_had32_batch(
    const DsparkAbsorbRow* __restrict__ rows_meta,
    const float* __restrict__ hc4_scale_f32,
    __half2* __restrict__ out_had_h2,
    int M, float eps
) {
    const int m = blockIdx.x;
    const int s = blockIdx.y;
    if (m >= M || s >= 4) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const DsparkAbsorbRow rm = rows_meta[m];
    __half2* dst = out_had_h2 + static_cast<int64_t>(m) * 4096 + s * 1024;
    if (rm.hc4_row == 0ull) {
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int g = wid * 8 + p;
            if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(0.0f, 0.0f);
        }
        return;
    }
    const __nv_bfloat16* xrow = reinterpret_cast<const __nv_bfloat16*>(rm.hc4_row) + s * 2048;
    const float* wrow = hc4_scale_f32 + s * 2048;

    float xv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const float v = __bfloat162float(xrow[idx]);
        xv[p] = v;
        sq = fmaf(v, v, sq);
    }
    sq = ds_warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) sw[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = sw[0];

    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const int idx = g * 32 + lane;
        const float hn = __bfloat162float(__float2bfloat16_rn(xv[p] * inv * wrow[idx]));
        const float hy = ds_had32_warp(hn, lane);
        const float partner = __shfl_xor_sync(0xffffffffu, hy, 1);
        if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(hy, partner);
    }
}

// 27. Batched KV RMSNorm + NeoX RoPE + Per-Stream SWA=2048 Circular Ring Store (Grid: (M, hkv, 1), Block: 128).
__global__ void tf_dspark16_prep_kv_rope_ring_batch(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ k_nw,
    const DsparkAbsorbRow* __restrict__ rows_meta,
    uint64_t layer_kv_off,
    uint64_t layer_kv_bytes,
    int M, int hkv
) {
    const int t = blockIdx.x;
    const int kh = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= M || kh >= hkv) return;
    const int wid = d >> 5, lane = d & 31;
    const int64_t pos = rows_meta[t].dst_pos;
    const uint64_t kv_ring = rows_meta[t].kv_ring;
    const int qkv_stride = 2 * hkv * 128;
    const __nv_bfloat16* ksrc = qkv + static_cast<int64_t>(t) * qkv_stride + kh * 128;
    const __nv_bfloat16* vsrc = qkv + static_cast<int64_t>(t) * qkv_stride + (hkv + kh) * 128;

    __shared__ float sw[4], sr[128];
    float kv = __bfloat162float(ksrc[d]);
    float sq = ds_warp_sum(kv * kv);
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? sw[lane] : 0.0f;
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
    }
    __syncthreads();
    sr[d] = __bfloat162float(__float2bfloat16_rn(kv * sw[0])) * __bfloat162float(k_nw[d]);
    __syncthreads();

    __nv_bfloat16* k_out = reinterpret_cast<__nv_bfloat16*>(kv_ring + layer_kv_off);
    __nv_bfloat16* v_out = reinterpret_cast<__nv_bfloat16*>(kv_ring + layer_kv_off + layer_kv_bytes);
    const int dst_p = static_cast<int>(pos & DS_RING_MASK);
    if (d < 64) {
        float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 128.0f));
        double ang_d = static_cast<double>(static_cast<float>(pos) * inv_freq);
        float ang_red = static_cast<float>(ang_d - 6.28318530717958647693 * rint(ang_d * 0.15915494309189533577));
        float sn, cs; __sincosf(ang_red, &sn, &cs);
        float c_bf = __bfloat162float(__float2bfloat16_rn(cs));
        float s_bf = __bfloat162float(__float2bfloat16_rn(sn));
        float x0 = sr[d], x1 = sr[d + 64];
        k_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d]      = __float2bfloat16_rn(x0 * c_bf - x1 * s_bf);
        k_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d + 64] = __float2bfloat16_rn(x1 * c_bf + x0 * s_bf);
    }
    v_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d] = vsrc[d];
}

// 28. Batched Stride-Aware GroupedDynamicCausalConv::prepare() + Scaled Had-32 (Grid: (M_tot), Block: 256).
// Prevents cross-stream bleed at slot t == 0 of each stream (row % bs_stride == 0).
__global__ void tf_dspark16_conv_prepare_batch(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_kern,
    const __nv_bfloat16* __restrict__ dyn,
    __half2* __restrict__ out_h2,
    float* __restrict__ out_sc,
    int bs_stride, int M_tot
) {
    const int row = blockIdx.x;
    if (row >= M_tot) return;
    const int t_in_stream = row % bs_stride;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(row) * 2048;
    const int64_t prev_off = static_cast<int64_t>(row - 1) * 2048;
    const __nv_bfloat16* dyn_row = dyn + static_cast<int64_t>(row) * 512;

    float xf[8];
    float am = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const int grp = idx >> 4;
        const float x0 = __bfloat162float(x[row_off + idx]);
        const float b0 = __bfloat162float(base_kern[idx]);
        const float d0 = __bfloat162float(dyn_row[grp]);
        float y = __bfloat162float(__float2bfloat16_rn(b0 * x0));
        y = __bfloat162float(__float2bfloat16_rn(fmaf(d0, x0, y)));
        if (t_in_stream > 0) {
            const float x1 = __bfloat162float(x[prev_off + idx]);
            const float b1 = __bfloat162float(base_kern[2048 + idx]);
            const float d1 = __bfloat162float(dyn_row[128 + grp]);
            y = __bfloat162float(__float2bfloat16_rn(y + __bfloat162float(__float2bfloat16_rn(b1 * x1))));
            y = __bfloat162float(__float2bfloat16_rn(fmaf(d1, x1, y)));
        }
        float yf = __bfloat162float(__float2bfloat16_rn(y));
        yf = ds_had32_warp(yf, lane);
        xf[p] = yf;
        am = fmaxf(am, fabsf(yf));
    }

    __shared__ float sw_am[8];
    am = ds_warp_max(am);
    if (lane == 0) sw_am[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw_am[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) {
            float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw_am[0] = sc;
            if (out_sc) out_sc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = out_sc ? (1.0f / sw_am[0]) : 1.0f;
    __half2* dst = out_h2 + static_cast<int64_t>(row) * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const float vs = xf[p] * inv_sc;
        const float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
    }
}

// 29. Batched Stride-Aware GroupedDynamicCausalConv::finish() + Residual + Next RMSNorm (Grid: (M_tot), Block: 256).
__global__ void tf_dspark16_conv_finish_res_norm_batch(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ base_kern,
    const __nv_bfloat16* __restrict__ dyn,
    __nv_bfloat16* __restrict__ res_io,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ norm_out,
    int bs_stride, int M_tot, float eps
) {
    const int row = blockIdx.x;
    if (row >= M_tot) return;
    const int t_in_stream = row % bs_stride;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t row_off = static_cast<int64_t>(row) * 2048;
    const int64_t prev_off = static_cast<int64_t>(row - 1) * 2048;
    const __nv_bfloat16* base_s1 = base_kern + 4096;
    const __nv_bfloat16* dyn_s1 = dyn + static_cast<int64_t>(row) * 512 + 256;

    float rf[8];
    float sq = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        const int grp = idx >> 4;
        const float x0 = __bfloat162float(sub_out[row_off + idx]);
        const float b0 = __bfloat162float(base_s1[idx]);
        const float d0 = __bfloat162float(dyn_s1[grp]);
        float cy = __bfloat162float(__float2bfloat16_rn(b0 * x0));
        cy = __bfloat162float(__float2bfloat16_rn(fmaf(d0, x0, cy)));
        if (t_in_stream > 0) {
            const float x1 = __bfloat162float(sub_out[prev_off + idx]);
            const float b1 = __bfloat162float(base_s1[2048 + idx]);
            const float d1 = __bfloat162float(dyn_s1[128 + grp]);
            cy = __bfloat162float(__float2bfloat16_rn(cy + __bfloat162float(__float2bfloat16_rn(b1 * x1))));
            cy = __bfloat162float(__float2bfloat16_rn(fmaf(d1, x1, cy)));
        }
        const float r_old = __bfloat162float(res_io[row_off + idx]);
        const __nv_bfloat16 r_bf = __float2bfloat16_rn(r_old + cy);
        res_io[row_off + idx] = r_bf;
        const float rv = __bfloat162float(r_bf);
        rf[p] = rv;
        sq = fmaf(rv, rv, sq);
    }
    sq = ds_warp_sum(sq);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sw[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv = sw[0];
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int idx = (wid * 8 + p) * 32 + lane;
        norm_out[row_off + idx] = __float2bfloat16_rn(rf[p] * inv * __bfloat162float(norm_w[idx]));
    }
}

// 30. Batched QKV RMSNorm + Per-Stream NeoX RoPE -> Block Q/K/V (Grid: (M_tot, hq + hkv, 1), Block: 128).
__global__ void tf_dspark16_prep_qkv_rope_batch(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const DsparkAttnLane* __restrict__ lanes,
    int bs_stride, int M_tot, int hq, int hkv
) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (row >= M_tot) return;
    const int b = row / bs_stride;
    const int t = row - b * bs_stride;
    const DsparkAttnLane ln = lanes[b];
    if (t >= ln.bs) return;
    const int wid = d >> 5, lane = d & 31;
    const int64_t pos = ln.anchor_pos + t;
    const int qkv_stride = (hq + 2 * hkv) * 128;
    __shared__ float sw[4], sr[128];

    if (h < hq) {
        const __nv_bfloat16* src = qkv + static_cast<int64_t>(row) * qkv_stride + h * 128;
        float qv = __bfloat162float(src[d]);
        float sq = ds_warp_sum(qv * qv);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? sw[lane] : 0.0f;
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
        }
        __syncthreads();
        sr[d] = __bfloat162float(__float2bfloat16_rn(qv * sw[0])) * __bfloat162float(q_nw[d]);
        __syncthreads();
        if (d < 64) {
            float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 128.0f));
            float ang = static_cast<float>(pos) * inv_freq;
            float sn, cs; sincosf(ang, &sn, &cs);
            float c_bf = __bfloat162float(__float2bfloat16_rn(cs));
            float s_bf = __bfloat162float(__float2bfloat16_rn(sn));
            float x0 = sr[d], x1 = sr[d + 64];
            q_out[(static_cast<int64_t>(row) * hq + h) * 128 + d]      = __float2bfloat16_rn(x0 * c_bf - x1 * s_bf);
            q_out[(static_cast<int64_t>(row) * hq + h) * 128 + d + 64] = __float2bfloat16_rn(x1 * c_bf + x0 * s_bf);
        }
    } else {
        const int kh = h - hq;
        const __nv_bfloat16* ksrc = qkv + static_cast<int64_t>(row) * qkv_stride + (hq + kh) * 128;
        const __nv_bfloat16* vsrc = qkv + static_cast<int64_t>(row) * qkv_stride + (hq + hkv + kh) * 128;
        float kv = __bfloat162float(ksrc[d]);
        float sq = ds_warp_sum(kv * kv);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? sw[lane] : 0.0f;
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
        }
        __syncthreads();
        sr[d] = __bfloat162float(__float2bfloat16_rn(kv * sw[0])) * __bfloat162float(k_nw[d]);
        __syncthreads();
        if (d < 64) {
            float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 128.0f));
            float ang = static_cast<float>(pos) * inv_freq;
            float sn, cs; sincosf(ang, &sn, &cs);
            float c_bf = __bfloat162float(__float2bfloat16_rn(cs));
            float s_bf = __bfloat162float(__float2bfloat16_rn(sn));
            float x0 = sr[d], x1 = sr[d + 64];
            k_out[(static_cast<int64_t>(row) * hkv + kh) * 128 + d]      = __float2bfloat16_rn(x0 * c_bf - x1 * s_bf);
            k_out[(static_cast<int64_t>(row) * hkv + kh) * 128 + d + 64] = __float2bfloat16_rn(x1 * c_bf + x0 * s_bf);
        }
        v_out[(static_cast<int64_t>(row) * hkv + kh) * 128 + d] = vsrc[d];
    }
}

// 31. Batched GQA-8 Split-K Tensor-Core Flash-Decoding Attention across B streams (1 launch per layer!).
// Grid: (n_splits, hkv, B * ((bs_stride + 7) / 8)), Block: 256.
__global__ void __launch_bounds__(256, 2)
tf_dspark16_attn_splitk_ring_batch(
    const __nv_bfloat16* __restrict__ q_all,
    const DsparkAttnLane* __restrict__ lanes,
    uint64_t layer_kv_off,
    uint64_t layer_kv_bytes,
    const __nv_bfloat16* __restrict__ k_blk_all,
    const __nv_bfloat16* __restrict__ v_blk_all,
    float* __restrict__ part_o_all,
    float* __restrict__ part_m_all,
    float* __restrict__ part_l_all,
    int B, int bs_stride, int hq, int hkv, int is_causal, int n_splits
) {
    const int t_tiles = (bs_stride + 7) >> 3;
    const int b = blockIdx.z / t_tiles;
    if (b >= B) return;
    const int t0 = (blockIdx.z - b * t_tiles) * 8;
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int h = kh * 8 + wid;

    const DsparkAttnLane ln = lanes[b];
    const int bs = ln.bs;
    const int64_t anchor_pos = ln.anchor_pos;
    const int eff_win = (ln.eff_swa > 0 && ln.eff_swa <= DS_RING_CAP) ? ln.eff_swa : DS_RING_CAP;

    const int64_t row_base = static_cast<int64_t>(b) * bs_stride;
    const __nv_bfloat16* q = q_all + row_base * hq * 128;
    const __nv_bfloat16* k_blk = k_blk_all + row_base * hkv * 128;
    const __nv_bfloat16* v_blk = v_blk_all + row_base * hkv * 128;
    float* part_o = part_o_all + row_base * hq * n_splits * 128;
    float* part_m = part_m_all + row_base * hq * n_splits;
    float* part_l = part_l_all + row_base * hq * n_splits;
    const __nv_bfloat16* k_ctx = reinterpret_cast<const __nv_bfloat16*>(ln.kv_ring + layer_kv_off);
    const __nv_bfloat16* v_ctx = reinterpret_cast<const __nv_bfloat16*>(ln.kv_ring + layer_kv_off + layer_kv_bytes);

    // Zero any padded slots in [bs, bs_stride) so downstream attn_merge_had32 never reads uninitialized partials.
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int t = t0 + u;
        if (t >= bs && t < bs_stride) {
            const int64_t idx = (static_cast<int64_t>(t) * hq + h) * n_splits + sp;
            if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
            reinterpret_cast<float4*>(part_o + idx * 128)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    if (t0 >= bs) return;

    const int64_t blk_ctx_lo = (anchor_pos + t0 - eff_win + 1 > 0) ? (anchor_pos + t0 - eff_win + 1) : 0;
    const int ctx_len = (anchor_pos > blk_ctx_lo) ? static_cast<int>(anchor_pos - blk_ctx_lo) : 0;
    const int chunk = (ctx_len + n_splits - 1) / n_splits;
    const int64_t p_start = blk_ctx_lo + static_cast<int64_t>(sp) * chunk;
    const int64_t p_end = (p_start + chunk < anchor_pos) ? (p_start + chunk) : anchor_pos;

    if (p_start >= p_end && sp != 0) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int t = t0 + u;
            if (t < bs) {
                const int64_t idx = (static_cast<int64_t>(t) * hq + h) * n_splits + sp;
                if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                reinterpret_cast<float4*>(part_o + idx * 128)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    constexpr float SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    uint32_t q_b[8][2];
    const int t_q = t0 + gid;
    const __nv_bfloat16* qp = (t_q < bs) ? (q + (static_cast<int64_t>(t_q) * hq + h) * 128) : nullptr;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        if (qp) {
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + t4 * 2);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + 8 + t4 * 2);
            float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
            __half2 h0 = __floats2half2_rn(f0.x * SCALE_LOG2, f0.y * SCALE_LOG2);
            __half2 h1 = __floats2half2_rn(f1.x * SCALE_LOG2, f1.y * SCALE_LOG2);
            memcpy(&q_b[d][0], &h0, 4);
            memcpy(&q_b[d][1], &h1, 4);
        } else {
            q_b[d][0] = 0u; q_b[d][1] = 0u;
        }
    }

    const int q0 = t0 + t4 * 2, q1 = q0 + 1;
    const int64_t ctx_lo0 = (q0 < bs) ? ((anchor_pos + q0 - eff_win + 1 > 0) ? (anchor_pos + q0 - eff_win + 1) : 0) : (anchor_pos + 1);
    const int64_t ctx_lo1 = (q1 < bs) ? ((anchor_pos + q1 - eff_win + 1 > 0) ? (anchor_pos + q1 - eff_win + 1) : 0) : (anchor_pos + 1);
    const int blk_end0 = (q0 < bs) ? (is_causal ? (q0 + 1) : bs) : 0;
    const int blk_end1 = (q1 < bs) ? (is_causal ? (q1 + 1) : bs) : 0;

    float m_i0 = -1e30f, l_i0 = 0.0f, m_i1 = -1e30f, l_i1 = 0.0f;
    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};

    __shared__ alignas(16) uint4 s_KV[2][16][16];
    __shared__ alignas(16) __half2 s_P[8][16][4];

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;
    const int ld_kv = tid >> 7;
    const int ld_tid = tid & 127;
    const int ld_row = ld_tid >> 3;
    const int ld_c8 = ld_tid & 7;
    const int sw_c4_0 = (ld_c8 * 2) ^ (ld_row & 7);
    const int sw_c4_1 = (ld_c8 * 2 + 1) ^ (ld_row & 7);

    auto load_bf16_16_to_smem = [&](const __nv_bfloat16* src) {
        const uint4 r0 = reinterpret_cast<const uint4*>(src)[ld_c8 * 2 + 0];
        const uint4 r1 = reinterpret_cast<const uint4*>(src)[ld_c8 * 2 + 1];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        __half2 hv[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b0[i]);
            float2 f1 = __bfloat1622float2(b1[i]);
            hv[i]     = __floats2half2_rn(fminf(fmaxf(f0.x, -65000.0f), 65000.0f), fminf(fmaxf(f0.y, -65000.0f), 65000.0f));
            hv[4 + i] = __floats2half2_rn(fminf(fmaxf(f1.x, -65000.0f), 65000.0f), fminf(fmaxf(f1.y, -65000.0f), 65000.0f));
        }
        s_KV[ld_kv][ld_row][sw_c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
        s_KV[ld_kv][ld_row][sw_c4_1] = *reinterpret_cast<const uint4*>(&hv[4]);
    };

    auto run_tc_tile = [&](bool ok0_lo, bool ok1_lo, bool ok0_hi, bool ok1_hi) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t a0, a1, a2, a3;
            ds_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
            ds_mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_b[d][0], q_b[d][1]);
        }
        if (!ok0_lo) s0 = -1e20f;
        if (!ok1_lo) s1 = -1e20f;
        if (!ok0_hi) s2 = -1e20f;
        if (!ok1_hi) s3 = -1e20f;

        float mt0 = fmaxf(s0, s2), mt1 = fmaxf(s1, s3);
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
        }
        const bool v0 = (mt0 > -1e19f);
        const float m_new0 = v0 ? fmaxf(m_i0, mt0) : m_i0;
        const float alpha0 = (v0 && m_i0 > -1e19f && m_new0 > m_i0) ? ds_exp2f(m_i0 - m_new0) : 1.0f;
        const float p0 = (v0 && ok0_lo) ? ds_exp2f(s0 - m_new0) : 0.0f;
        const float p2 = (v0 && ok0_hi) ? ds_exp2f(s2 - m_new0) : 0.0f;
        float lt0 = p0 + p2;
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
        if (v0) { l_i0 = l_i0 * alpha0 + lt0; m_i0 = m_new0; }

        const bool v1 = (mt1 > -1e19f);
        const float m_new1 = v1 ? fmaxf(m_i1, mt1) : m_i1;
        const float alpha1 = (v1 && m_i1 > -1e19f && m_new1 > m_i1) ? ds_exp2f(m_i1 - m_new1) : 1.0f;
        const float p1 = (v1 && ok1_lo) ? ds_exp2f(s1 - m_new1) : 0.0f;
        const float p3 = (v1 && ok1_hi) ? ds_exp2f(s3 - m_new1) : 0.0f;
        float lt1 = p1 + p3;
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
        if (v1) { l_i1 = l_i1 * alpha1 + lt1; m_i1 = m_new1; }

        if (alpha0 != 1.0f || alpha1 != 1.0f) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                o0[d] *= alpha0; o2[d] *= alpha0;
                o1[d] *= alpha1; o3[d] *= alpha1;
            }
        }
        s_P[wid][gid][t4]     = __floats2half2_rn(p0, p1);
        s_P[wid][gid + 8][t4] = __floats2half2_rn(p2, p3);
        __syncwarp();
        uint32_t pb0, pb1;
        ds_ldmatrix_x2_trans(pb0, pb1, &s_P[wid][lane & 15][0]);
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t a0, a1, a2, a3;
            ds_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[1][tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
            ds_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
        }
    };

    #pragma unroll 1
    for (int64_t p_tile = p_start; p_tile < p_end; p_tile += 16) {
        const int n_rows = static_cast<int>((p_end - p_tile < 16) ? (p_end - p_tile) : 16);
        if (ld_row < n_rows) {
            const int ring_p = static_cast<int>((p_tile + ld_row) & DS_RING_MASK);
            const int64_t off = (static_cast<int64_t>(ring_p) * hkv + kh) * 128;
            load_bf16_16_to_smem((ld_kv == 0) ? (k_ctx + off) : (v_ctx + off));
        } else {
            s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
            s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        const int64_t pos_lo = p_tile + gid, pos_hi = p_tile + gid + 8;
        run_tc_tile(
            (gid < n_rows) && (q0 < bs) && (pos_lo >= ctx_lo0),
            (gid < n_rows) && (q1 < bs) && (pos_lo >= ctx_lo1),
            (gid + 8 < n_rows) && (q0 < bs) && (pos_hi >= ctx_lo0),
            (gid + 8 < n_rows) && (q1 < bs) && (pos_hi >= ctx_lo1));
        __syncthreads();
    }

    if (sp == 0) {
        for (int j0 = 0; j0 < bs; j0 += 16) {
            const int n_rows = min(16, bs - j0);
            if (ld_row < n_rows) {
                const int64_t off = (static_cast<int64_t>(j0 + ld_row) * hkv + kh) * 128;
                load_bf16_16_to_smem((ld_kv == 0) ? (k_blk + off) : (v_blk + off));
            } else {
                s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
                s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
            const int j_lo = j0 + gid, j_hi = j0 + gid + 8;
            run_tc_tile(
                (gid < n_rows) && (q0 < bs) && (j_lo < blk_end0),
                (gid < n_rows) && (q1 < bs) && (j_lo < blk_end1),
                (gid + 8 < n_rows) && (q0 < bs) && (j_hi < blk_end0),
                (gid + 8 < n_rows) && (q1 < bs) && (j_hi < blk_end1));
            __syncthreads();
        }
    }

    if (gid == 0) {
        if (q0 < bs) {
            const int64_t idx0 = (static_cast<int64_t>(q0) * hq + h) * n_splits + sp;
            part_m[idx0] = (m_i0 > -1e19f) ? (m_i0 * LN2) : -1e30f;
            part_l[idx0] = l_i0;
        }
        if (q1 < bs) {
            const int64_t idx1 = (static_cast<int64_t>(q1) * hq + h) * n_splits + sp;
            part_m[idx1] = (m_i1 > -1e19f) ? (m_i1 * LN2) : -1e30f;
            part_l[idx1] = l_i1;
        }
    }
    float* s_out = reinterpret_cast<float*>(&s_KV[0][0][0]) + wid * 256;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int u0 = p * 2, u1 = u0 + 1;
        if (t0 + u0 >= bs) break;
        if (t4 == p) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                s_out[0 * 128 + d * 16 + gid]     = o0[d];
                s_out[0 * 128 + d * 16 + gid + 8] = o2[d];
                s_out[1 * 128 + d * 16 + gid]     = o1[d];
                s_out[1 * 128 + d * 16 + gid + 8] = o3[d];
            }
        }
        __syncwarp();
        const int64_t idx0 = (static_cast<int64_t>(t0 + u0) * hq + h) * n_splits + sp;
        reinterpret_cast<float4*>(part_o + idx0 * 128)[lane] = reinterpret_cast<const float4*>(s_out + 0 * 128)[lane];
        if (t0 + u1 < bs) {
            const int64_t idx1 = (static_cast<int64_t>(t0 + u1) * hq + h) * n_splits + sp;
            reinterpret_cast<float4*>(part_o + idx1 * 128)[lane] = reinterpret_cast<const float4*>(s_out + 1 * 128)[lane];
        }
        __syncwarp();
    }
}

// 32. Batched Scaled Had-32 Pre-Rotation skipping slot 0 anchor per stream (Grid: (B * max_depth), Block: 256).
__global__ void tf_dspark16_had32_k2048_scaled_batch(
    const __nv_bfloat16* __restrict__ dr_norm, // [B * bs_stride, 2048]
    __half2* __restrict__ X_had_h2,            // [B * max_depth, 1024]
    float* __restrict__ X_sc,                  // [B * max_depth]
    int B, int bs_stride, int max_depth
) {
    const int m = blockIdx.x;
    const int total = B * max_depth;
    if (m >= total) return;
    const int b = m / max_depth;
    const int j = m - b * max_depth;
    const int src_row = b * bs_stride + 1 + j;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* row = dr_norm + static_cast<int64_t>(src_row) * 2048;

    float hv[8];
    float am = 0.0f;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const float v = __bfloat162float(row[g * 32 + lane]);
        const float h = ds_had32_warp(v, lane);
        hv[p] = h;
        am = fmaxf(am, fabsf(h));
    }
    am = ds_warp_max(am);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) {
            float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            if (X_sc) X_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv = X_sc ? (1.0f / sw[0]) : 1.0f;
    __half2* dst = X_had_h2 + static_cast<int64_t>(m) * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const float vs = hv[p] * inv;
        const float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
    }
}

// 33. Batched Markov + WideEngram-56 Query Projections skipping slot 0 anchor (Grid: (B * max_depth, 256|384), Block: 128).
__global__ void tf_dspark16_prep_slot_projs_batch(
    const __nv_bfloat16* __restrict__ dr_norm,
    const __nv_bfloat16* __restrict__ sel_hidden_proj,
    const __nv_bfloat16* __restrict__ eng_q_proj,
    const __nv_bfloat16* __restrict__ eng_q_proj_56,
    float* __restrict__ d_hp,
    float* __restrict__ d_q34,
    float* __restrict__ d_q56,
    int B, int bs_stride, int max_depth
) {
    const int m = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int total = B * max_depth;
    if (m >= total) return;
    const int b = m / max_depth;
    const int j = m - b * max_depth;
    const int src_row = b * bs_stride + 1 + j;

    const __nv_bfloat16* w_row = nullptr;
    if (row < 256) {
        w_row = sel_hidden_proj + static_cast<int64_t>(row) * 2048;
    } else if (row < 320) {
        if (!eng_q_proj) return;
        w_row = eng_q_proj + static_cast<int64_t>(row - 256) * 2048;
    } else {
        if (!eng_q_proj_56) return;
        w_row = eng_q_proj_56 + static_cast<int64_t>(row - 320) * 2048;
    }

    const uint4* hp4 = reinterpret_cast<const uint4*>(dr_norm + static_cast<int64_t>(src_row) * 2048);
    const uint4* wp4 = reinterpret_cast<const uint4*>(w_row);
    float acc = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int c8 = p * 128 + tid;
        const uint4 hv = hp4[c8];
        const uint4 wv = wp4[c8];
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 hf = __bfloat1622float2(hb[i]), wf = __bfloat1622float2(wb[i]);
            acc = fmaf(hf.x, wf.x, fmaf(hf.y, wf.y, acc));
        }
    }
    acc = ds_warp_sum(acc);
    __shared__ float sw[4];
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = (sw[0] + sw[1]) + (sw[2] + sw[3]);
        if (row < 256) {
            d_hp[static_cast<int64_t>(m) * 256 + row] = __bfloat162float(__float2bfloat16_rn(tot));
        } else if (row < 320) {
            d_q34[static_cast<int64_t>(m) * 64 + (row - 256)] = tot;
        } else {
            d_q56[static_cast<int64_t>(m) * 64 + (row - 320)] = tot;
        }
    }
}

// 34. Batched WideEngram-56 + Markov Vector across B streams for slot j (Grid: (B), Block: 256).
__global__ void tf_dspark16_engram56_markov_vec_batch(
    const float* __restrict__ d_hp_all,
    const float* __restrict__ d_q34_all,
    const float* __restrict__ d_q56_all,
    const __nv_bfloat16* __restrict__ sel_pred_cb,
    const __nv_bfloat16* __restrict__ e3_0,
    const __nv_bfloat16* __restrict__ e3_1,
    const __nv_bfloat16* __restrict__ e4_0,
    const __nv_bfloat16* __restrict__ e4_1,
    const __nv_bfloat16* __restrict__ e5_0,
    const __nv_bfloat16* __restrict__ e5_1,
    const __nv_bfloat16* __restrict__ e6_0,
    const __nv_bfloat16* __restrict__ e6_1,
    const __nv_bfloat16* __restrict__ eng_k_proj,
    const __nv_bfloat16* __restrict__ eng_k_proj_56,
    float gate_scale, float gate_bias,
    float gate_scale_56, float gate_bias_56,
    int slots_34, int slots_56,
    const int32_t* __restrict__ d_hist_init_all,
    int32_t* __restrict__ d_hist_cur_all,
    int8_t* __restrict__ d_ei8_all,
    float* __restrict__ d_esc_all,
    const DsparkHeadLane* __restrict__ head_lanes,
    int B, int max_depth, int j
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int r = threadIdx.x;
    const int wid = r >> 5, lane = r & 31;
    const int32_t* d_hist_init = d_hist_init_all + b * 5;
    int32_t* d_hist_cur = d_hist_cur_all + b * 5;
    if (j == 0 && r < 5) d_hist_cur[r] = d_hist_init[r];
    __syncthreads();
    if (j >= head_lanes[b].depth) return;

    __shared__ float s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[10];

    const int32_t t5 = d_hist_cur[0];
    const int32_t t4 = d_hist_cur[1];
    const int32_t t3 = d_hist_cur[2];
    const int32_t t2 = d_hist_cur[3];
    const int32_t t1 = d_hist_cur[4];

    const int64_t slot_m = static_cast<int64_t>(b) * max_depth + j;
    const int32_t t1_cl = max(0, min(DS_VOCAB_SIZE - 1, t1));
    const float p1 = __bfloat162float(sel_pred_cb[static_cast<int64_t>(t1_cl) * 256 + r]);
    const float hp = d_hp_all[slot_m * 256 + r];
    float e_r = __bfloat162float(__float2bfloat16_rn(p1 * hp));

    if (e3_0 && eng_k_proj && d_q34_all) {
        const uint64_t sm34 = static_cast<uint64_t>(slots_34 - 1);
        const uint64_t sm56 = static_cast<uint64_t>(slots_56 - 1);
        const uint64_t a1 = static_cast<uint64_t>(t1) & 0x3FFFFULL;
        const uint64_t a2 = static_cast<uint64_t>(t2) & 0x3FFFFULL;
        const uint64_t a3 = static_cast<uint64_t>(t3) & 0x3FFFFULL;
        const uint64_t a4 = static_cast<uint64_t>(t4) & 0x3FFFFULL;
        const uint64_t a5 = static_cast<uint64_t>(t5) & 0x3FFFFULL;

        const uint64_t key2 = (a2 << 18) | a1;
        const uint64_t key3 = (a3 << 36) | key2;
        const uint64_t key4 = ds_eng_chain62(key3, a4, 0x243F6A8885A308D3ULL, 0x13198A2E03707345ULL);
        const uint64_t key5 = ds_eng_chain62(key4, a5, 0x2B7E151628AED2A7ULL, 0x3C6EF372FE94F82BULL);

        const uint64_t h3a = ds_eng_mix62(key2 ^ 0x1A2B3C4D5E6F7081ULL, 0x2545F4914F6CDD1DULL, 0x369DEA0F31A53F85ULL, sm34);
        const uint64_t h3b = ds_eng_mix62(key2 ^ 0x2938475610293847ULL, 0x1D8E4E27C47D124FULL, 0x27BB2EE687B0B0FDULL, sm34);
        const uint64_t h4a = ds_eng_mix62(key3 ^ 0x3141592653589793ULL, 0x21F0AAAD1B873593ULL, 0x1E35A7BD29A5B7C5ULL, sm34);
        const uint64_t h4b = ds_eng_mix62(key3 ^ 0x0F1E2D3C4B5A6978ULL, 0x3243F6A8885A308DULL, 0x13198A2E03707345ULL, sm34);
        const uint64_t h5a = ds_eng_mix62(key4 ^ 0x1428571428571429ULL, 0x2A5B7C9D1E3F5071ULL, 0x3719283746556473ULL, sm56);
        const uint64_t h5b = ds_eng_mix62(key4 ^ 0x2F1E0D9C8B7A6957ULL, 0x19B8A79685746351ULL, 0x2C3D4E5F60718293ULL, sm56);
        const uint64_t h6a = ds_eng_mix62(key5 ^ 0x336699CCFF001123ULL, 0x2718281828459045ULL, 0x1618033988749895ULL, sm56);
        const uint64_t h6b = ds_eng_mix62(key5 ^ 0x0D1E2F3A4B5C6D79ULL, 0x3579BDF13579BDF1ULL, 0x1F2E3D4C5B6A7987ULL, sm56);

        const float v34 = 0.5f * (
            (__bfloat162float(e3_0[h3a * 256 + r]) + __bfloat162float(e3_1[h3b * 256 + r])) +
            (__bfloat162float(e4_0[h4a * 256 + r]) + __bfloat162float(e4_1[h4b * 256 + r])));
        const float v56 = 0.5f * (
            (__bfloat162float(e5_0[h5a * 256 + r]) + __bfloat162float(e5_1[h5b * 256 + r])) +
            (__bfloat162float(e6_0[h6a * 256 + r]) + __bfloat162float(e6_1[h6b * 256 + r])));
        s_e34[r] = v34;
        s_e56[r] = v56;
        __syncthreads();

        if (r < 64) {
            const __nv_bfloat16* kr = eng_k_proj + r * 256;
            float sum = 0.0f;
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + c));
                sum = fmaf(kf.x, s_e34[c], fmaf(kf.y, s_e34[c + 1], sum));
            }
            s_k34[r] = sum;
        } else if (r < 128) {
            const int g = r - 64;
            const __nv_bfloat16* kr = eng_k_proj_56 + g * 256;
            float sum = 0.0f;
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + c));
                sum = fmaf(kf.x, s_e56[c], fmaf(kf.y, s_e56[c + 1], sum));
            }
            s_k56[g] = sum;
        }
        __syncthreads();

        if (wid == 0) {
            const float q0 = d_q34_all[slot_m * 64 + lane], q1 = d_q34_all[slot_m * 64 + lane + 32];
            const float k0 = s_k34[lane],                   k1 = s_k34[lane + 32];
            const float qsq = ds_warp_sum(q0 * q0 + q1 * q1);
            const float ksq = ds_warp_sum(k0 * k0 + k1 * k1);
            const float qr  = rsqrtf(qsq * (1.0f / 64.0f) + 1e-6f);
            const float kr  = rsqrtf(ksq * (1.0f / 64.0f) + 1e-6f);
            const float dot = ds_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
            if (lane == 0) s_sw[8] = ds_sigmoid((dot * (1.0f / 64.0f)) * gate_scale + gate_bias);
        } else if (wid == 1) {
            const float q0 = d_q56_all[slot_m * 64 + lane], q1 = d_q56_all[slot_m * 64 + lane + 32];
            const float k0 = s_k56[lane],                   k1 = s_k56[lane + 32];
            const float qsq = ds_warp_sum(q0 * q0 + q1 * q1);
            const float ksq = ds_warp_sum(k0 * k0 + k1 * k1);
            const float qr  = rsqrtf(qsq * (1.0f / 64.0f) + 1e-6f);
            const float kr  = rsqrtf(ksq * (1.0f / 64.0f) + 1e-6f);
            const float dot = ds_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
            if (lane == 0) s_sw[9] = ds_sigmoid((dot * (1.0f / 64.0f)) * gate_scale_56 + gate_bias_56);
        }
        __syncthreads();
        const float eng_r = __bfloat162float(__float2bfloat16_rn(s_sw[8] * v34 + s_sw[9] * v56));
        e_r = __bfloat162float(__float2bfloat16_rn(e_r + eng_r));
    }

    float am = ds_warp_max(fabsf(e_r));
    if (lane == 0) s_sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? s_sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) s_sw[0] = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    }
    __syncthreads();
    const float esc = s_sw[0];
    if (r == 0) d_esc_all[b] = esc;
    d_ei8_all[b * 256 + r] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(e_r * (1.0f / esc)))));
}

// 35. Batched INT8 DP4A Markov Scoring + Per-CTA Top-8 & LSE across B streams.
// Grid: (B, n_blks, 1), Block: 256. blockIdx.x = b pins each 64 KB slice of sel_succ_i8 in L2 across all B streams!
__global__ void __launch_bounds__(256, 3)
tf_dspark16_dp4a_score_topk_batch(
    const __nv_bfloat16* __restrict__ base_bf16_all,
    const int8_t* __restrict__ sel_succ_i8,
    const float* __restrict__ sel_succ_sc,
    const int8_t* __restrict__ d_ei8_all,
    const float* __restrict__ d_esc_all,
    int32_t* __restrict__ d_blk_ids_all,
    float* __restrict__ d_blk_vals_all,
    float* __restrict__ d_blk_max_all,
    float* __restrict__ d_blk_sum_all,
    const DsparkHeadLane* __restrict__ head_lanes,
    int B, int max_depth, int j, int V_sub, int V_mk, int n_blks, float ext_bias
) {
    const int b = blockIdx.x;
    const int blk = blockIdx.y;
    if (b >= B || blk >= n_blks) return;
    const DsparkHeadLane hl = head_lanes[b];
    if (j >= hl.depth) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;

    const int64_t slot_m = static_cast<int64_t>(b) * max_depth + j;
    const __nv_bfloat16* brow = base_bf16_all + slot_m * V_sub;
    const float inv_temp = hl.inv_temp;
    const int v_blk0 = blk * 256;
    const int v_blk1 = min(V_sub, v_blk0 + 256);
    const int n_loc = max(0, v_blk1 - v_blk0);

    __shared__ float s_lg[256];
    if (v_blk0 < V_mk) {
        const int v0 = v_blk0 + wid * 32;
        const int v1 = min(min(v_blk1, V_mk), v0 + 32);
        const uint2* s8_base = reinterpret_cast<const uint2*>(sel_succ_i8);
        const float e_sc = d_esc_all[b];
        const uint2 e2 = reinterpret_cast<const uint2*>(d_ei8_all + b * 256)[lane];
        const int e_p0 = static_cast<int>(e2.x);
        const int e_p1 = static_cast<int>(e2.y);

        #pragma unroll 4
        for (int v = v0; v < v1; ++v) {
            const uint2 w2 = ds_ld_ca_u2(s8_base + static_cast<int64_t>(v) * 32 + lane);
            int acc = __dp4a(static_cast<int>(w2.x), e_p0, 0);
            acc     = __dp4a(static_cast<int>(w2.y), e_p1, acc);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            if (lane == 0) {
                const float raw = __bfloat162float(brow[v]) + static_cast<float>(acc) * sel_succ_sc[v] * e_sc;
                s_lg[v - v_blk0] = raw * inv_temp;
            }
        }
        if (v_blk0 + tid >= V_mk && tid < n_loc) {
            s_lg[tid] = (__bfloat162float(brow[v_blk0 + tid]) + ext_bias) * inv_temp;
        }
        if (tid >= n_loc) s_lg[tid] = -1e30f;
    } else {
        s_lg[tid] = (tid < n_loc) ? ((__bfloat162float(brow[v_blk0 + tid]) + ext_bias) * inv_temp) : -1e30f;
    }
    __syncthreads();

    float my_v = s_lg[tid];
    float lmax = ds_warp_max(my_v);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float cmax = sw[0];

    const int blk_out = b * n_blks + blk;
    float lsum = ds_warp_sum((tid < n_loc) ? __expf(my_v - cmax) : 0.0f);
    if (lane == 0) sw[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            d_blk_max_all[blk_out] = cmax;
            d_blk_sum_all[blk_out] = s;
        }
    }

    __shared__ uint64_t sw_pk[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint64_t pk = ds_pack_max_val_id(my_v, static_cast<uint32_t>(tid));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        uint64_t best = sw_pk[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (sw_pk[w] > best) best = sw_pk[w];
        const int best_loc = static_cast<int>(best & 0xFFFFFFFFull);
        if (tid == best_loc) {
            d_blk_ids_all[blk_out * 8 + k]  = v_blk0 + best_loc;
            d_blk_vals_all[blk_out * 8 + k] = my_v;
            my_v = -1e30f;
        }
    }
}

// 36. Batched Exact Global Top-16 Reduction + Sampling + Calibrated Confidence + Rolling Hist (Grid: (B), Block: red_threads).
__global__ void tf_dspark16_topk_reduce_batch(
    const int32_t* __restrict__ d_blk_ids_all,
    const float* __restrict__ d_blk_vals_all,
    const float* __restrict__ d_blk_max_all,
    const float* __restrict__ d_blk_sum_all,
    const int32_t* __restrict__ d_sub_ids,
    int32_t* __restrict__ d_hist_cur_all,
    uint32_t* __restrict__ d_draft_toks_all,
    float* __restrict__ d_dr_conf_probs_all,
    const DsparkHeadLane* __restrict__ head_lanes,
    int B, int max_depth, int j, int K_cand, int n_blks
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const DsparkHeadLane hl = head_lanes[b];
    if (j >= hl.depth) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int n_warps = (n_blks + 31) >> 5;

    const int32_t* d_blk_ids = d_blk_ids_all + static_cast<int64_t>(b) * n_blks * 8;
    const float* d_blk_vals  = d_blk_vals_all  + static_cast<int64_t>(b) * n_blks * 8;
    const float* d_blk_max   = d_blk_max_all   + static_cast<int64_t>(b) * n_blks;
    const float* d_blk_sum   = d_blk_sum_all   + static_cast<int64_t>(b) * n_blks;
    int32_t* d_hist_cur      = d_hist_cur_all  + b * 5;

    const float bmax = (tid < n_blks) ? d_blk_max[tid] : -1e30f;
    const float bsum = (tid < n_blks) ? d_blk_sum[tid] : 0.0f;
    float gmax = ds_warp_max(bmax);
    __shared__ float sw[16];
    if (lane == 0) sw[wid] = gmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < n_warps) ? sw[lane] : -1e30f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float global_max = sw[0];

    float gsum = ds_warp_sum((tid < n_blks) ? (bsum * __expf(bmax - global_max)) : 0.0f);
    if (lane == 0) sw[wid] = gsum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < n_warps) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sw[0] = global_max + logf(fmaxf(s, 1e-30f));
    }
    __syncthreads();
    const float log_Z = sw[0];

    __shared__ uint64_t sw_pk[16];
    __shared__ int32_t s_top_sub[16];
    __shared__ int32_t s_top_id[16];
    __shared__ float   s_top_lp[16];
    __shared__ float   s_qf[16];
    int ptr = 0;
    float head_v = (tid < n_blks) ? d_blk_vals[tid * 8] : -1e30f;
    const int k_cap = min(16, K_cand);

    for (int k = 0; k < k_cap; ++k) {
        uint64_t pk = ds_pack_max_val_id(head_v, static_cast<uint32_t>(tid * 8 + ptr));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        uint64_t best = sw_pk[0];
        for (int w = 1; w < n_warps; ++w) {
            if (sw_pk[w] > best) best = sw_pk[w];
        }
        const int best_idx = static_cast<int>(best & 0xFFFFFFFFull);
        const int win_blk = best_idx >> 3;
        if (tid == win_blk && tid < n_blks) {
            s_top_sub[k] = best_idx;
            s_top_lp[k]  = head_v - log_Z;
            ++ptr;
            head_v = (ptr < 8) ? d_blk_vals[tid * 8 + ptr] : -1e30f;
        }
    }
    __syncthreads();

    if (tid < k_cap) {
        const int sub_v = d_blk_ids[s_top_sub[tid]];
        s_top_id[tid] = d_sub_ids[sub_v];
    }
    __syncthreads();

    if (tid == 0) {
        int32_t chosen_tok = s_top_id[0];
        int pick_k = 0;
        float top1_p = fminf(1.0f, fmaxf(1e-4f, expf(s_top_lp[0])));
        const float temperature = hl.temp;

        if (temperature > 0.0f) {
            const int k_eff = (hl.top_k > 0 && hl.top_k < k_cap) ? hl.top_k : k_cap;
            float zf = 0.0f;
            for (int k = 0; k < k_eff; ++k) {
                s_qf[k] = __expf(s_top_lp[k]);
                zf += s_qf[k];
            }
            const float inv_zf = (zf > 0.0f) ? (1.0f / zf) : (1.0f / static_cast<float>(k_eff));
            float nuc = 0.0f;
            int ql = 0;
            for (int k = 0; k < k_eff; ++k) {
                s_qf[k] *= inv_zf;
                nuc += s_qf[k];
                ql = k + 1;
                if (hl.top_p > 0.0f && hl.top_p < 1.0f && nuc >= hl.top_p) break;
            }
            const float inv_nuc = (nuc > 0.0f) ? (1.0f / nuc) : 1.0f;
            const double u = ds_philox_u01_f64(hl.seed, hl.step_idx * 32ull + static_cast<uint64_t>(j), 0ull);
            double cum = 0.0;
            int pick_q = ql - 1;
            for (int k = 0; k < ql; ++k) {
                cum += static_cast<double>(s_qf[k] * inv_nuc);
                if (u <= cum) { pick_q = k; break; }
            }
            chosen_tok = s_top_id[pick_q];
            pick_k = pick_q;
            top1_p = fminf(1.0f, fmaxf(1e-4f, s_qf[pick_q] * inv_nuc));
        }

        const int out_idx = b * max_depth + j;
        d_draft_toks_all[out_idx] = static_cast<uint32_t>(chosen_tok);
        if (d_dr_conf_probs_all) {
            float p_conf = top1_p;
            if (temperature > 0.0f && temperature < 0.85f) {
                const float alpha = temperature * (1.0f / 0.85f);
                const float lp0 = s_top_lp[0];
                float zc = 0.0f;
                for (int k = 0; k < k_cap; ++k) zc += __expf((s_top_lp[k] - lp0) * alpha);
                p_conf = __expf((s_top_lp[pick_k] - lp0) * alpha) / fmaxf(zc, 1e-12f);
            }
            d_dr_conf_probs_all[out_idx] = fminf(1.0f, fmaxf(1e-4f, p_conf));
        }

        d_hist_cur[0] = d_hist_cur[1];
        d_hist_cur[1] = d_hist_cur[2];
        d_hist_cur[2] = d_hist_cur[3];
        d_hist_cur[3] = d_hist_cur[4];
        d_hist_cur[4] = chosen_tok;
    }
}

// =================================================================================================
// V15-C3 Kernels (`TF_THOR_V15_DSPARK_MX8=1`):
//   37. tf_dspark16_unpack_q3_to_mxfp8     — one-time load-time Q3 Had-32 -> MXFP8 E4M3 + 128x4 UE8M0
//   38. tf_dspark16_quant_h2_mxfp8         — Had-32 FP16x2 (+ optional X_sc) -> MXFP8 E4M3 + 128x4 UE8M0
//   39. tf_dspark16_dp4a_score_topk_batch_t8 — 8-stream tiled INT8 DP4A Markov scoring (8x less L2 reads)
// =================================================================================================

// 37. One-time load-time unpack of 3-bit Had-32 weights (W_q3, W_s3) directly into row-major E4M3
// [N, K] + 128x4 swizzled UE8M0 [rp_n, cp] with ws2 baked in (supports fused gate/up via split1).
// Grid: (rp_n / 32, (n_sg + 3) / 4, 1), Block: 128 (4 warps: warp handles 32 rows x 1 supergroup=128 cols).
__global__ void __launch_bounds__(128)
tf_dspark16_unpack_q3_to_mxfp8(
    const uint4* __restrict__ W_q3,
    const uint32_t* __restrict__ W_s3,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    int N, int K, int split1, float ws2_0, float ws2_1
) {
    const int n_blk = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sg = blockIdx.y * 4 + wid;
    const int n_sg = K >> 7;
    if (sg >= n_sg) return;

    const int cp = ((K >> 5) + 3) & ~3;
    const int rp_n = (N + 127) & ~127;
    const int row = n_blk * 32 + lane;
    if (row >= rp_n) return;

    if (row >= N) {
        *reinterpret_cast<uint32_t*>(out_sf + ds_sf_swizzle_128x4(row, sg * 4, cp)) = 0x7F7F7F7Fu;
        return;
    }

    const float ws2 = (row < split1) ? ws2_0 : ws2_1;
    const int64_t qoff = (static_cast<int64_t>(n_blk) * n_sg + sg) * 96 + lane;
    const uint4 q0 = ds_ld_cs_u4(W_q3 + qoff + 0);
    const uint4 q1 = ds_ld_cs_u4(W_q3 + qoff + 32);
    const uint4 q2 = ds_ld_cs_u4(W_q3 + qoff + 64);
    const uint32_t sp = ds_ld_cs_u32(W_s3 + (static_cast<int64_t>(n_blk) * n_sg + sg) * 32 + lane);

    uint8_t* dst_row = out_q + static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(sg) * 128u;
    uint32_t sf4 = 0u;

    #pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        uint32_t u0, u1, u2;
        if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
        else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
        else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
        else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }

        const float sc = ds_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)) * ws2;
        float w[32];
        w[0]  = ds_decode_u3_lm((u0 >>  0) & 7u) * sc;
        w[1]  = ds_decode_u3_lm((u0 >>  3) & 7u) * sc;
        w[2]  = ds_decode_u3_lm((u0 >>  6) & 7u) * sc;
        w[3]  = ds_decode_u3_lm((u0 >>  9) & 7u) * sc;
        w[4]  = ds_decode_u3_lm((u0 >> 12) & 7u) * sc;
        w[5]  = ds_decode_u3_lm((u0 >> 15) & 7u) * sc;
        w[6]  = ds_decode_u3_lm((u0 >> 18) & 7u) * sc;
        w[7]  = ds_decode_u3_lm((u0 >> 21) & 7u) * sc;
        w[8]  = ds_decode_u3_lm((u0 >> 24) & 7u) * sc;
        w[9]  = ds_decode_u3_lm((u0 >> 27) & 7u) * sc;
        w[10] = ds_decode_u3_lm((u1 >>  0) & 7u) * sc;
        w[11] = ds_decode_u3_lm((u1 >>  3) & 7u) * sc;
        w[12] = ds_decode_u3_lm((u1 >>  6) & 7u) * sc;
        w[13] = ds_decode_u3_lm((u1 >>  9) & 7u) * sc;
        w[14] = ds_decode_u3_lm((u1 >> 12) & 7u) * sc;
        w[15] = ds_decode_u3_lm((u1 >> 15) & 7u) * sc;
        w[16] = ds_decode_u3_lm((u1 >> 18) & 7u) * sc;
        w[17] = ds_decode_u3_lm((u1 >> 21) & 7u) * sc;
        w[18] = ds_decode_u3_lm((u1 >> 24) & 7u) * sc;
        w[19] = ds_decode_u3_lm((u1 >> 27) & 7u) * sc;
        w[20] = ds_decode_u3_lm((u2 >>  0) & 7u) * sc;
        w[21] = ds_decode_u3_lm((u2 >>  3) & 7u) * sc;
        w[22] = ds_decode_u3_lm((u2 >>  6) & 7u) * sc;
        w[23] = ds_decode_u3_lm((u2 >>  9) & 7u) * sc;
        w[24] = ds_decode_u3_lm((u2 >> 12) & 7u) * sc;
        w[25] = ds_decode_u3_lm((u2 >> 15) & 7u) * sc;
        w[26] = ds_decode_u3_lm((u2 >> 18) & 7u) * sc;
        w[27] = ds_decode_u3_lm((u2 >> 21) & 7u) * sc;
        w[28] = ds_decode_u3_lm((u2 >> 24) & 7u) * sc;
        w[29] = ds_decode_u3_lm((u2 >> 27) & 7u) * sc;
        const uint32_t q30 = (u0 >> 30) | ((u2 >> 28) & 4u);
        const uint32_t q31 = (u1 >> 30) | ((u2 >> 29) & 4u);
        w[30] = ds_decode_u3_lm(q30) * sc;
        w[31] = ds_decode_u3_lm(q31) * sc;

        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(w[i]));

        uint32_t sf_e = 127u;
        float inv_sc = 1.0f;
        ds_mxfp8_ue8m0_from_amax(amax, true, sf_e, inv_sc);
        sf4 |= (sf_e & 0xFFu) << (8 * g4);

        uint4 o0, o1;
        o0.x = ds_cvt_e4m3x4_f32(w[0]  * inv_sc, w[1]  * inv_sc, w[2]  * inv_sc, w[3]  * inv_sc);
        o0.y = ds_cvt_e4m3x4_f32(w[4]  * inv_sc, w[5]  * inv_sc, w[6]  * inv_sc, w[7]  * inv_sc);
        o0.z = ds_cvt_e4m3x4_f32(w[8]  * inv_sc, w[9]  * inv_sc, w[10] * inv_sc, w[11] * inv_sc);
        o0.w = ds_cvt_e4m3x4_f32(w[12] * inv_sc, w[13] * inv_sc, w[14] * inv_sc, w[15] * inv_sc);
        o1.x = ds_cvt_e4m3x4_f32(w[16] * inv_sc, w[17] * inv_sc, w[18] * inv_sc, w[19] * inv_sc);
        o1.y = ds_cvt_e4m3x4_f32(w[20] * inv_sc, w[21] * inv_sc, w[22] * inv_sc, w[23] * inv_sc);
        o1.z = ds_cvt_e4m3x4_f32(w[24] * inv_sc, w[25] * inv_sc, w[26] * inv_sc, w[27] * inv_sc);
        o1.w = ds_cvt_e4m3x4_f32(w[28] * inv_sc, w[29] * inv_sc, w[30] * inv_sc, w[31] * inv_sc);

        uint4* dst4 = reinterpret_cast<uint4*>(dst_row + static_cast<size_t>(g4) * 32u);
        dst4[0] = o0;
        dst4[1] = o1;
    }

    *reinterpret_cast<uint32_t*>(out_sf + ds_sf_swizzle_128x4(row, sg * 4, cp)) = sf4;
}

// 38. Quantize Had-32 FP16x2 activations [M, K/2] (+ optional per-row X_sc[M]) to MXFP8 E4M3 [M_pad, K]
// + 128x4 swizzled UE8M0 [rp_m, cp] (zeros rows M..M_pad-1 and fills SF rows M..rp_m-1 with 127).
// Requires K % 256 == 0. Grid: ((rp_m * (K / 256) + 7) / 8, 1, 1), Block: 256 (8 warps, 4 lanes/group32).
__global__ void __launch_bounds__(256)
tf_dspark16_quant_h2_mxfp8(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    int M, int M_pad, int K
) {
    const int wid_global = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w_per_row = K >> 8; // K / 256
    const int rp_m = (M_pad + 127) & ~127;
    if (wid_global >= rp_m * w_per_row) return;

    const int row = wid_global / w_per_row;
    const int w_col = wid_global - row * w_per_row;
    const int g32 = w_col * 8 + (lane >> 2);
    const int lane_in_4 = lane & 3;
    const int cp = ((K >> 5) + 3) & ~3;
    const bool valid_row = (row < M);

    float v[8];
    float amax = 0.0f;
    if (valid_row) {
        const float rsc = X_sc ? X_sc[row] : 1.0f;
        const size_t x_u4_idx = (static_cast<size_t>(row) * static_cast<size_t>(K >> 1) +
                                 static_cast<size_t>(g32) * 16u) / 4u + static_cast<size_t>(lane_in_4);
        const uint4 raw = reinterpret_cast<const uint4*>(X_had_h2)[x_u4_idx];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        v[0] = f0.x * rsc; v[1] = f0.y * rsc;
        v[2] = f1.x * rsc; v[3] = f1.y * rsc;
        v[4] = f2.x * rsc; v[5] = f2.y * rsc;
        v[6] = f3.x * rsc; v[7] = f3.y * rsc;
        amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                     fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint32_t sf_e = 127u;
    float inv_sc = 1.0f;
    ds_mxfp8_ue8m0_from_amax(amax, valid_row, sf_e, inv_sc);

    if (row < M_pad) {
        uint2 q2 = make_uint2(0u, 0u);
        if (valid_row) {
            q2.x = ds_cvt_e4m3x4_f32(v[0] * inv_sc, v[1] * inv_sc, v[2] * inv_sc, v[3] * inv_sc);
            q2.y = ds_cvt_e4m3x4_f32(v[4] * inv_sc, v[5] * inv_sc, v[6] * inv_sc, v[7] * inv_sc);
        }
        uint2* dst2 = reinterpret_cast<uint2*>(out_q + static_cast<size_t>(row) * static_cast<size_t>(K) +
                                               static_cast<size_t>(g32) * 32u);
        dst2[lane_in_4] = q2;
    }

    const uint32_t e1 = __shfl_down_sync(0xffffffffu, sf_e, 4);
    const uint32_t e2 = __shfl_down_sync(0xffffffffu, sf_e, 8);
    const uint32_t e3 = __shfl_down_sync(0xffffffffu, sf_e, 12);
    if ((lane & 15) == 0) {
        const uint32_t sf4 = (sf_e & 0xFFu) | ((e1 & 0xFFu) << 8) | ((e2 & 0xFFu) << 16) | ((e3 & 0xFFu) << 24);
        *reinterpret_cast<uint32_t*>(out_sf + ds_sf_swizzle_128x4(row, g32, cp)) = sf4;
    }
}

// 39. 8-Stream Tiled Batched INT8 DP4A Markov Scoring + Per-CTA Top-8 & LSE (bit-exact to #35).
// Grid: ((B + 7) / 8, n_blks, 1), Block: 256. Reads sel_succ_i8 & sel_succ_sc 1x per 8 streams (8x less L2 traffic)
// and performs 100% coalesced 256-thread base_bf16 / sel_succ_sc loads.
__global__ void __launch_bounds__(256, 3)
tf_dspark16_dp4a_score_topk_batch_t8(
    const __nv_bfloat16* __restrict__ base_bf16_all,
    const int8_t* __restrict__ sel_succ_i8,
    const float* __restrict__ sel_succ_sc,
    const int8_t* __restrict__ d_ei8_all,
    const float* __restrict__ d_esc_all,
    int32_t* __restrict__ d_blk_ids_all,
    float* __restrict__ d_blk_vals_all,
    float* __restrict__ d_blk_max_all,
    float* __restrict__ d_blk_sum_all,
    const DsparkHeadLane* __restrict__ head_lanes,
    int B, int max_depth, int j, int V_sub, int V_mk, int n_blks, float ext_bias
) {
    const int b0 = static_cast<int>(blockIdx.x) * 8;
    const int blk = static_cast<int>(blockIdx.y);
    if (b0 >= B || blk >= n_blks) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_acc[8][256];
    __shared__ float sw[8];
    __shared__ uint64_t sw_pk[8];
    __shared__ uint8_t s_active[8];
    __shared__ float s_inv_temp[8];
    __shared__ float s_e_sc[8];

    if (tid < 8) {
        const int b = b0 + tid;
        if (b < B) {
            const DsparkHeadLane hl = head_lanes[b];
            if (j < hl.depth) {
                s_active[tid] = 1u;
                s_inv_temp[tid] = hl.inv_temp;
                s_e_sc[tid] = d_esc_all[b];
            } else {
                s_active[tid] = 0u;
                s_inv_temp[tid] = 1.0f;
                s_e_sc[tid] = 0.0f;
            }
        } else {
            s_active[tid] = 0u;
            s_inv_temp[tid] = 1.0f;
            s_e_sc[tid] = 0.0f;
        }
    }
    __syncthreads();

    int any_active = 0;
    int e_p0[8];
    int e_p1[8];
    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        if (s_active[bi]) {
            any_active = 1;
            const int b = b0 + bi;
            const uint2 e2 = reinterpret_cast<const uint2*>(d_ei8_all + b * 256)[lane];
            e_p0[bi] = static_cast<int>(e2.x);
            e_p1[bi] = static_cast<int>(e2.y);
        } else {
            e_p0[bi] = 0;
            e_p1[bi] = 0;
        }
    }
    if (!any_active) return;

    const int v_blk0 = blk * 256;
    const int v_blk1 = min(V_sub, v_blk0 + 256);
    const int n_loc = max(0, v_blk1 - v_blk0);

    if (v_blk0 < V_mk) {
        const int v0 = v_blk0 + wid * 32;
        const int v1 = min(min(v_blk1, V_mk), v0 + 32);
        const uint2* s8_base = reinterpret_cast<const uint2*>(sel_succ_i8);

        #pragma unroll 2
        for (int v = v0; v < v1; ++v) {
            const uint2 w2 = ds_ld_ca_u2(s8_base + static_cast<int64_t>(v) * 32 + lane);
            const int wx = static_cast<int>(w2.x);
            const int wy = static_cast<int>(w2.y);
            int acc[8];
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                int a = __dp4a(wx, e_p0[bi], 0);
                acc[bi] = __dp4a(wy, e_p1[bi], a);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                #pragma unroll
                for (int bi = 0; bi < 8; ++bi) {
                    acc[bi] += __shfl_xor_sync(0xffffffffu, acc[bi], o);
                }
            }
            if (lane == 0) {
                const int lv = v - v_blk0;
                #pragma unroll
                for (int bi = 0; bi < 8; ++bi) {
                    s_acc[bi][lv] = acc[bi];
                }
            }
        }
        __syncthreads();
    }

    const bool in_loc = (tid < n_loc);
    const bool in_mk = (v_blk0 + tid < V_mk);
    const float sc_v = (in_loc && in_mk) ? sel_succ_sc[v_blk0 + tid] : 0.0f;

    for (int bi = 0; bi < 8; ++bi) {
        if (!s_active[bi]) continue;
        const int b = b0 + bi;
        const int64_t slot_m = static_cast<int64_t>(b) * max_depth + j;
        const __nv_bfloat16* brow = base_bf16_all + slot_m * V_sub;

        float my_v = -1e30f;
        if (in_loc) {
            const float base_v = __bfloat162float(brow[v_blk0 + tid]);
            const float raw = in_mk
                ? (base_v + static_cast<float>(s_acc[bi][tid]) * sc_v * s_e_sc[bi])
                : (base_v + ext_bias);
            my_v = raw * s_inv_temp[bi];
        }

        float lmax = ds_warp_max(my_v);
        if (lane == 0) sw[wid] = lmax;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < 8) ? sw[lane] : -1e30f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) sw[0] = mx;
        }
        __syncthreads();
        const float cmax = sw[0];

        const int blk_out = b * n_blks + blk;
        float lsum = ds_warp_sum(in_loc ? __expf(my_v - cmax) : 0.0f);
        if (lane == 0) sw[wid] = lsum;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? sw[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) {
                d_blk_max_all[blk_out] = cmax;
                d_blk_sum_all[blk_out] = s;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint64_t pk = ds_pack_max_val_id(my_v, static_cast<uint32_t>(tid));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
                if (o2 > pk) pk = o2;
            }
            if (lane == 0) sw_pk[wid] = pk;
            __syncthreads();
            uint64_t best = sw_pk[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) if (sw_pk[w] > best) best = sw_pk[w];
            const int best_loc = static_cast<int>(best & 0xFFFFFFFFull);
            if (tid == best_loc) {
                d_blk_ids_all[blk_out * 8 + k]  = v_blk0 + best_loc;
                d_blk_vals_all[blk_out * 8 + k] = my_v;
                my_v = -1e30f;
            }
            __syncthreads();
        }
    }
}

// 40. V16.5 16-Stream INT8 Tensor-Core (m16n8k32) Markov Scoring + Barrier-Free Warp Top-8 & LSE.
// Grid: ((B + 15) / 16, n_blks, 1), Block: 256 (8 warps, <=64 regs/thread, 0 B spills on sm_110a).
// Computes exact bit-identical int32 dot products over K=256 via mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
// (2x fewer L2 reads of sel_succ_i8 than t8) and replaces t8's 160 __syncthreads() epilogue with 0-barrier
// warp-per-stream LSE + tie-exact Top-8 matching ds_pack_max_val_id (2 total __syncthreads() per CTA).
__global__ void __launch_bounds__(256, 4)
tf_dspark16_dp4a_score_topk_batch_v165(
    const __nv_bfloat16* __restrict__ base_bf16_all,
    const int8_t* __restrict__ sel_succ_i8,
    const float* __restrict__ sel_succ_sc,
    const int8_t* __restrict__ d_ei8_all,
    const float* __restrict__ d_esc_all,
    int32_t* __restrict__ d_blk_ids_all,
    float* __restrict__ d_blk_vals_all,
    float* __restrict__ d_blk_max_all,
    float* __restrict__ d_blk_sum_all,
    const DsparkHeadLane* __restrict__ head_lanes,
    int B, int max_depth, int j, int V_sub, int V_mk, int n_blks, float ext_bias
) {
    const int b0 = static_cast<int>(blockIdx.x) * 16;
    const int blk = static_cast<int>(blockIdx.y);
    if (b0 >= B || blk >= n_blks) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    // Total static SMEM: 4096 + 4096 + 16896 + 1024 + 148 = 26,260 B (~25.6 KiB, 0-way bank conflicts).
    __shared__ __align__(128) uint4 s_A[16][16];      // [16 streams, 256 int8] XOR-swizzled c^(r&7)
    __shared__ __align__(128) uint4 s_B[8][8][4];     // warp-private [8 rows, 64 int8] XOR-swizzled c^((r>>1)&3)
    __shared__ __align__(128) int32_t s_acc[16][264]; // [16 streams, 256 int32 + 8-bank pad] sw_c4
    __shared__ __align__(16)  float s_sc[256];        // sel_succ_sc[v_blk0..+255] sw_c4
    __shared__ uint8_t s_active[16];
    __shared__ float s_inv_temp[16];
    __shared__ float s_e_sc[16];
    __shared__ int s_any_active;

    const int v_blk0 = blk * 256;
    const int v_blk1 = min(V_sub, v_blk0 + 256);
    const int n_loc = max(0, v_blk1 - v_blk0);
    const int v_mk_end = min(v_blk1, V_mk);

    // Stage 0: Load 16-stream metadata + s_sc + s_A before barrier #1.
    if (wid == 0) {
        uint8_t act = 0u;
        if (lane < 16) {
            const int b = b0 + lane;
            if (b < B) {
                const DsparkHeadLane hl = head_lanes[b];
                if (j < hl.depth) {
                    act = 1u;
                    s_inv_temp[lane] = hl.inv_temp;
                    s_e_sc[lane] = d_esc_all[b];
                } else {
                    s_inv_temp[lane] = 1.0f;
                    s_e_sc[lane] = 0.0f;
                }
            } else {
                s_inv_temp[lane] = 1.0f;
                s_e_sc[lane] = 0.0f;
            }
            s_active[lane] = act;
        }
        const int any_act = __any_sync(0xffffffffu, act != 0u);
        if (lane == 0) s_any_active = any_act;
    }

    // Coalesced load of sel_succ_sc into sw_c4-swizzled s_sc[256] (0-way bank conflict).
    const float sc_load = (tid < n_loc && v_blk0 + tid < V_mk) ? sel_succ_sc[v_blk0 + tid] : 0.0f;
    s_sc[(ds_sw_c4(tid >> 2) << 2) | (tid & 3)] = sc_load;

    // Coalesced 128-bit load of d_ei8_all[b0..b0+15, 0..255] into XOR-swizzled s_A (pad out-of-range rows with 0).
    if (v_blk0 < V_mk) {
        const int ar = tid >> 4;
        const int ac = tid & 15;
        const int ab = b0 + ar;
        const uint4 av = (ab < B)
            ? reinterpret_cast<const uint4*>(d_ei8_all + static_cast<int64_t>(ab) * 256)[ac]
            : make_uint4(0u, 0u, 0u, 0u);
        s_A[ar][ac ^ (ar & 7)] = av;
    }
    __syncthreads();

    if (!s_any_active) return;

    // Stage 1: INT8 Tensor Core mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (8 warps x 32 vocab = 256 vocab).
    if (v_blk0 < V_mk) {
        const int a_r = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int a_c_half = lane >> 4;
        const int b_r = lane & 7;
        const int b_c_half = (lane >> 3) & 1;
        const int b_wr_col = t4 ^ ((gid >> 1) & 3);
        const int b_rd_sw = (b_r >> 1) & 3;
        const int a_rd_sw = a_r & 7;

        #pragma unroll 1
        for (int nt = 0; nt < 4; ++nt) {
            const int v_base = v_blk0 + wid * 32 + nt * 8;
            const int v_row = v_base + gid;
            const bool v_ok = (v_row < v_mk_end);
            const uint4* w_row = reinterpret_cast<const uint4*>(sel_succ_i8 + static_cast<int64_t>(v_row) * 256);

            // Issue all 4 128-bit L2-hot reads (64B x 4 = full K=256) up front for full L2 MLP.
            const uint4 w0 = v_ok ? ds_ld_ca_u4(w_row + 0  + t4) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w1 = v_ok ? ds_ld_ca_u4(w_row + 4  + t4) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w2 = v_ok ? ds_ld_ca_u4(w_row + 8  + t4) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 w3 = v_ok ? ds_ld_ca_u4(w_row + 12 + t4) : make_uint4(0u, 0u, 0u, 0u);

            int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;

            auto mma_k64 = [&](const uint4& w_kp, int ks0) {
                s_B[wid][gid][b_wr_col] = w_kp;
                __syncwarp();
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    uint32_t a0, a1, a2, a3, b0_r, b1_r;
                    const int a_c = (ks0 + sub) * 2 + a_c_half;
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_A[a_r][a_c ^ a_rd_sw]);
                    const int b_c = sub * 2 + b_c_half;
                    ds_ldmatrix_x2(b0_r, b1_r, &s_B[wid][b_r][b_c ^ b_rd_sw]);
                    ds_mma_m16n8k32_s32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0_r, b1_r);
                }
                __syncwarp();
            };

            mma_k64(w0, 0);
            mma_k64(w1, 2);
            mma_k64(w2, 4);
            mma_k64(w3, 6);

            const int lv0 = wid * 32 + nt * 8 + t4 * 2;
            const int dst_lv0 = (ds_sw_c4(lv0 >> 2) << 2) | (lv0 & 2);
            *reinterpret_cast<int2*>(&s_acc[gid    ][dst_lv0]) = make_int2(c0, c1);
            *reinterpret_cast<int2*>(&s_acc[gid + 8][dst_lv0]) = make_int2(c2, c3);
        }
        __syncthreads();
    }

    // Stage 2: Barrier-free warp-per-stream epilogue (0 __syncthreads() across all 16 streams!).
    // Each warp wid owns streams bi = wid and bi = wid + 8; lane owns 8 contiguous vocab entries [lane*8..lane*8+7].
    const int lv_base = lane * 8;
    const int sw0_off = ds_sw_c4(lane * 2) << 2;
    const int sw1_off = ds_sw_c4(lane * 2 + 1) << 2;
    const float4 sc_lo = *reinterpret_cast<const float4*>(&s_sc[sw0_off]);
    const float4 sc_hi = *reinterpret_cast<const float4*>(&s_sc[sw1_off]);
    const float sc8[8] = { sc_lo.x, sc_lo.y, sc_lo.z, sc_lo.w, sc_hi.x, sc_hi.y, sc_hi.z, sc_hi.w };
    const bool full_blk = (n_loc == 256);

    #pragma unroll 1
    for (int slot = 0; slot < 2; ++slot) {
        const int bi = wid + slot * 8;
        if (!s_active[bi]) continue;

        const int b = b0 + bi;
        const int64_t slot_m = static_cast<int64_t>(b) * max_depth + j;
        const __nv_bfloat16* brow = base_bf16_all + slot_m * V_sub;
        const float e_sc = s_e_sc[bi];
        const float inv_temp = s_inv_temp[bi];

        // Load 8 bf16 base logits (1x coalesced 128-bit LDG on full 16B-aligned blocks, scalar fallback on tails).
        float val[8];
        if (full_blk && ((reinterpret_cast<uintptr_t>(brow + v_blk0) & 15u) == 0u)) {
            const uint4 raw = reinterpret_cast<const uint4*>(brow + v_blk0)[lane];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            val[0] = f0.x; val[1] = f0.y; val[2] = f1.x; val[3] = f1.y;
            val[4] = f2.x; val[5] = f2.y; val[6] = f3.x; val[7] = f3.y;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                val[i] = (lv_base + i < n_loc) ? __bfloat162float(brow[v_blk0 + lv_base + i]) : 0.0f;
            }
        }

        int4 a_lo = { 0, 0, 0, 0 };
        int4 a_hi = { 0, 0, 0, 0 };
        if (v_blk0 < V_mk) {
            a_lo = *reinterpret_cast<const int4*>(&s_acc[bi][sw0_off]);
            a_hi = *reinterpret_cast<const int4*>(&s_acc[bi][sw1_off]);
        }
        const int32_t acc8[8] = { a_lo.x, a_lo.y, a_lo.z, a_lo.w, a_hi.x, a_hi.y, a_hi.z, a_hi.w };

        float tmax = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lv = lv_base + i;
            if (lv < n_loc) {
                const float raw = (v_blk0 + lv < V_mk)
                    ? (val[i] + static_cast<float>(acc8[i]) * sc8[i] * e_sc)
                    : (val[i] + ext_bias);
                val[i] = raw * inv_temp;
                tmax = fmaxf(tmax, val[i]);
            } else {
                val[i] = -1e30f;
            }
        }

        // Exact warp-only max & LSE (0 barriers, 0 SMEM).
        const float cmax = ds_warp_max(tmax);
        float tsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (lv_base + i < n_loc) tsum += __expf(val[i] - cmax);
        }
        const float csum = ds_warp_sum(tsum);
        const int64_t blk_out = static_cast<int64_t>(b) * n_blks + blk;
        if (lane == 0) {
            d_blk_max_all[blk_out] = cmax;
            d_blk_sum_all[blk_out] = csum;
        }

        // Exact tie-consistent warp Top-8 (matches ds_pack_max_val_id bit-for-bit, 0 barriers, 0 SMEM).
        uint32_t o[8];
        uint32_t t_ord = 0u;
        int t_i = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t oi = (lv_base + i < n_loc) ? ds_f32_to_ord(val[i]) : 0u;
            o[i] = oi;
            if (oi >= t_ord && oi != 0u) {
                t_ord = oi;
                t_i = i;
            }
        }

        int32_t out_id = v_blk0;
        float out_val = -1e30f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t wmax_ord = ds_warp_max_u32(t_ord);
            const uint32_t tie_mask = __ballot_sync(0xffffffffu, t_ord == wmax_ord);
            const int win_lane = 31 - __clz(tie_mask);
            const int win_ti = __shfl_sync(0xffffffffu, t_i, win_lane);
            if (lane == k) {
                if (wmax_ord != 0u) {
                    out_id = v_blk0 + win_lane * 8 + win_ti;
                    out_val = ds_ord_to_f32(wmax_ord);
                } else {
                    out_id = v_blk0;
                    out_val = -1e30f;
                }
            }
            if (lane == win_lane && wmax_ord != 0u && k < 7) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i == t_i) o[i] = 0u;
                }
                t_ord = 0u;
                t_i = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (o[i] >= t_ord && o[i] != 0u) {
                        t_ord = o[i];
                        t_i = i;
                    }
                }
            }
        }
        if (lane < 8) {
            d_blk_ids_all[blk_out * 8 + lane] = out_id;
            d_blk_vals_all[blk_out * 8 + lane] = out_val;
        }
    }
}


// ================================================================================================
// V19 DSpark-24 (98K / BS=24 / PHOTON sink_pins=32 / w20_shortlist_k=256 / --tree-m 16) Kernels
// Credit: ALDRISE (@robertjala, Apache-2.0, Aldrise/aldrise-qwen4-spark: w20_shortlist.cuh, PHOTON)
// ================================================================================================

// V19-1. 4-Warp-N 3-Bit Had-32 lm_head GEMM for M <= 24 (DSpark-24 depth <= 23, Grid: (N+127)/128, Block: 128).
__global__ void __launch_bounds__(128, 2)
tf_dspark16_lm_head_q3_bf16_m24(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y_bf16, int M, int N, float ws2
) {
    ds_lm_head_q3_bf16_impl<3, false>(X_had_h2, X_sc, W_q3, W_s3, Y_bf16, M, N, ws2, blockIdx.x, 0);
}

// V19-2. PHOTON sink-pinned QKV RMSNorm + NeoX RoPE + Ring Store (Grid: (bs, hq+hkv) or (n, hkv), Block: 128).
__global__ void tf_dspark16_prep_qkv_rope_ring_sink(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int64_t pos_base, int n_toks, int hq, int hkv, int max_dst, int store_ctx, int sink_pins
) {
    const int t = blockIdx.x;
    const int blk = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= n_toks) return;
    const int wid = d >> 5, lane = d & 31;
    const int64_t pos = pos_base + t;
    __shared__ float sw[4];
    __shared__ float sr[128];

    if (!store_ctx && blk < hq) {
        const int h = blk;
        const int row_stride = (hq + 2 * hkv) * 128;
        const __nv_bfloat16* qsrc = qkv + static_cast<int64_t>(t) * row_stride + h * 128;
        float qv = __bfloat162float(qsrc[d]);
        float sq = ds_warp_sum(qv * qv);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? sw[lane] : 0.0f;
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
        }
        __syncthreads();
        sr[d] = __bfloat162float(__float2bfloat16_rn(qv * sw[0])) * __bfloat162float(q_nw[d]);
        __syncthreads();
        if (d < 64) {
            float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 128.0f));
            float ang = static_cast<float>(pos) * inv_freq;
            float sn, cs; sincosf(ang, &sn, &cs);
            float c_bf = __bfloat162float(__float2bfloat16_rn(cs));
            float s_bf = __bfloat162float(__float2bfloat16_rn(sn));
            float x0 = sr[d], x1 = sr[d + 64];
            q_out[(static_cast<int64_t>(t) * hq + h) * 128 + d]      = __float2bfloat16_rn(x0 * c_bf - x1 * s_bf);
            q_out[(static_cast<int64_t>(t) * hq + h) * 128 + d + 64] = __float2bfloat16_rn(x1 * c_bf + x0 * s_bf);
        }
    } else {
        const int kh = store_ctx ? blk : (blk - hq);
        if (kh < 0 || kh >= hkv) return;
        const int row_stride = store_ctx ? (2 * hkv * 128) : ((hq + 2 * hkv) * 128);
        const int k_col_base = store_ctx ? 0 : (hq * 128);
        const __nv_bfloat16* ksrc = qkv + static_cast<int64_t>(t) * row_stride + k_col_base + kh * 128;
        const __nv_bfloat16* vsrc = qkv + static_cast<int64_t>(t) * row_stride + k_col_base + (hkv + kh) * 128;
        float kv = __bfloat162float(ksrc[d]);
        float sq = ds_warp_sum(kv * kv);
        if (lane == 0) sw[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 4) ? sw[lane] : 0.0f;
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (lane == 0) sw[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
        }
        __syncthreads();
        sr[d] = __bfloat162float(__float2bfloat16_rn(kv * sw[0])) * __bfloat162float(k_nw[d]);
        __syncthreads();
        const int dst_p = store_ctx ? ds_ring_slot(pos, sink_pins) : t;
        if (store_ctx || dst_p < max_dst) {
            if (d < 64) {
                float inv_freq = exp2f(-23.253496664211536f * static_cast<float>(2 * d) * (1.0f / 128.0f));
                float ang = static_cast<float>(pos) * inv_freq;
                float sn, cs; sincosf(ang, &sn, &cs);
                float c_bf = __bfloat162float(__float2bfloat16_rn(cs));
                float s_bf = __bfloat162float(__float2bfloat16_rn(sn));
                float x0 = sr[d], x1 = sr[d + 64];
                k_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d]      = __float2bfloat16_rn(x0 * c_bf - x1 * s_bf);
                k_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d + 64] = __float2bfloat16_rn(x1 * c_bf + x0 * s_bf);
            }
            v_out[(static_cast<int64_t>(dst_p) * hkv + kh) * 128 + d] = vsrc[d];
        }
    }
}

// V19-3. PHOTON sink-pinned Split-K SWA Ring Attention (Grid: (n_splits, hkv, (bs+7)/8), Block: 256).
__global__ void __launch_bounds__(256, 2)
tf_dspark16_attn_splitk_ring_sink(
    const __nv_bfloat16* __restrict__ q,       // [bs, 16, 128]
    const __nv_bfloat16* __restrict__ k_ctx,   // [2048, 2, 128]
    const __nv_bfloat16* __restrict__ v_ctx,   // [2048, 2, 128]
    const __nv_bfloat16* __restrict__ k_blk,   // [bs, 2, 128]
    const __nv_bfloat16* __restrict__ v_blk,   // [bs, 2, 128]
    float* __restrict__ part_o,                // [bs, 16, n_splits, 128]
    float* __restrict__ part_m,                // [bs, 16, n_splits]
    float* __restrict__ part_l,                // [bs, 16, n_splits]
    int64_t anchor_pos,
    int bs, int hq, int hkv, int sliding_window, int is_causal, int n_splits, int sink_pins
) {
    const int sp = blockIdx.x;
    const int kh = blockIdx.y;
    const int t0 = blockIdx.z * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, t4 = lane & 3;
    const int h = kh * 8 + wid;
    const int eff_win = (sliding_window > 0 && sliding_window <= DS_RING_CAP) ? sliding_window : DS_RING_CAP;
    const int sp_pins = (sink_pins > 0 && sink_pins < eff_win) ? sink_pins : 0;
    const int w_loc = eff_win - sp_pins;
    const int64_t raw_lo = anchor_pos + t0 - w_loc + 1;
    const bool use_sinks = (sp_pins > 0) && (raw_lo > static_cast<int64_t>(sp_pins));
    const int64_t blk_ctx_lo = use_sinks ? raw_lo : ((anchor_pos + t0 - eff_win + 1 > 0) ? (anchor_pos + t0 - eff_win + 1) : 0);
    const int ctx_len = (anchor_pos > blk_ctx_lo) ? static_cast<int>(anchor_pos - blk_ctx_lo) : 0;
    const int chunk = (ctx_len + n_splits - 1) / n_splits;
    const int64_t p_start = blk_ctx_lo + static_cast<int64_t>(sp) * chunk;
    const int64_t p_end = (p_start + chunk < anchor_pos) ? (p_start + chunk) : anchor_pos;

    if (p_start >= p_end && sp != 0) {
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int t = t0 + u;
            if (t < bs) {
                const int64_t idx = (static_cast<int64_t>(t) * hq + h) * n_splits + sp;
                if (lane == 0) { part_m[idx] = -1e30f; part_l[idx] = 0.0f; }
                reinterpret_cast<float4*>(part_o + idx * 128)[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    constexpr float SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float LN2 = 0.6931471805599453f;

    uint32_t q_b[8][2];
    const int t_q = t0 + gid;
    const __nv_bfloat16* qp = (t_q < bs) ? (q + (static_cast<int64_t>(t_q) * hq + h) * 128) : nullptr;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        if (qp) {
            __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + t4 * 2);
            __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(qp + d * 16 + 8 + t4 * 2);
            float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
            __half2 h0 = __floats2half2_rn(f0.x * SCALE_LOG2, f0.y * SCALE_LOG2);
            __half2 h1 = __floats2half2_rn(f1.x * SCALE_LOG2, f1.y * SCALE_LOG2);
            memcpy(&q_b[d][0], &h0, 4);
            memcpy(&q_b[d][1], &h1, 4);
        } else {
            q_b[d][0] = 0u; q_b[d][1] = 0u;
        }
    }

    const int q0 = t0 + t4 * 2, q1 = q0 + 1;
    const int64_t ctx_lo0 = (q0 < bs) ? (use_sinks ? (anchor_pos + q0 - w_loc + 1) : ((anchor_pos + q0 - eff_win + 1 > 0) ? (anchor_pos + q0 - eff_win + 1) : 0)) : (anchor_pos + 1);
    const int64_t ctx_lo1 = (q1 < bs) ? (use_sinks ? (anchor_pos + q1 - w_loc + 1) : ((anchor_pos + q1 - eff_win + 1 > 0) ? (anchor_pos + q1 - eff_win + 1) : 0)) : (anchor_pos + 1);
    const int blk_end0 = (q0 < bs) ? (is_causal ? (q0 + 1) : bs) : 0;
    const int blk_end1 = (q1 < bs) ? (is_causal ? (q1 + 1) : bs) : 0;

    float m_i0 = -1e30f, l_i0 = 0.0f, m_i1 = -1e30f, l_i1 = 0.0f;
    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};

    __shared__ alignas(16) uint4 s_KV[2][16][16];
    __shared__ alignas(16) __half2 s_P[8][16][4];

    const int ld_r = lane & 15, ld_hi = lane >> 4;
    const int tv_r = (lane & 7) + ((lane >> 4) * 8), tv_hi = (lane >> 3) & 1;
    const int ld_kv = tid >> 7;
    const int ld_tid = tid & 127;
    const int ld_row = ld_tid >> 3;
    const int ld_c8 = ld_tid & 7;
    const int sw_c4_0 = (ld_c8 * 2) ^ (ld_row & 7);
    const int sw_c4_1 = (ld_c8 * 2 + 1) ^ (ld_row & 7);

    auto load_bf16_16_to_smem = [&](const __nv_bfloat16* src) {
        const uint4 r0 = reinterpret_cast<const uint4*>(src)[ld_c8 * 2 + 0];
        const uint4 r1 = reinterpret_cast<const uint4*>(src)[ld_c8 * 2 + 1];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
        __half2 hv[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b0[i]);
            float2 f1 = __bfloat1622float2(b1[i]);
            hv[i]     = __floats2half2_rn(fminf(fmaxf(f0.x, -65000.0f), 65000.0f), fminf(fmaxf(f0.y, -65000.0f), 65000.0f));
            hv[4 + i] = __floats2half2_rn(fminf(fmaxf(f1.x, -65000.0f), 65000.0f), fminf(fmaxf(f1.y, -65000.0f), 65000.0f));
        }
        s_KV[ld_kv][ld_row][sw_c4_0] = *reinterpret_cast<const uint4*>(&hv[0]);
        s_KV[ld_kv][ld_row][sw_c4_1] = *reinterpret_cast<const uint4*>(&hv[4]);
    };

    auto run_tc_tile = [&](bool ok0_lo, bool ok1_lo, bool ok0_hi, bool ok1_hi) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t a0, a1, a2, a3;
            ds_ldmatrix_x4(a0, a1, a2, a3, &s_KV[0][ld_r][(d * 2 + ld_hi) ^ (ld_r & 7)]);
            ds_mma_m16n8k16_f32_f16(s0, s1, s2, s3, a0, a1, a2, a3, q_b[d][0], q_b[d][1]);
        }
        if (!ok0_lo) s0 = -1e20f;
        if (!ok1_lo) s1 = -1e20f;
        if (!ok0_hi) s2 = -1e20f;
        if (!ok1_hi) s3 = -1e20f;

        float mt0 = fmaxf(s0, s2), mt1 = fmaxf(s1, s3);
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, off));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, off));
        }
        const bool v0 = (mt0 > -1e19f);
        const float m_new0 = v0 ? fmaxf(m_i0, mt0) : m_i0;
        const float alpha0 = (v0 && m_i0 > -1e19f && m_new0 > m_i0) ? ds_exp2f(m_i0 - m_new0) : 1.0f;
        const float p0 = (v0 && ok0_lo) ? ds_exp2f(s0 - m_new0) : 0.0f;
        const float p2 = (v0 && ok0_hi) ? ds_exp2f(s2 - m_new0) : 0.0f;
        float lt0 = p0 + p2;
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) lt0 += __shfl_xor_sync(0xffffffffu, lt0, off);
        if (v0) { l_i0 = l_i0 * alpha0 + lt0; m_i0 = m_new0; }

        const bool v1 = (mt1 > -1e19f);
        const float m_new1 = v1 ? fmaxf(m_i1, mt1) : m_i1;
        const float alpha1 = (v1 && m_i1 > -1e19f && m_new1 > m_i1) ? ds_exp2f(m_i1 - m_new1) : 1.0f;
        const float p1 = (v1 && ok1_lo) ? ds_exp2f(s1 - m_new1) : 0.0f;
        const float p3 = (v1 && ok1_hi) ? ds_exp2f(s3 - m_new1) : 0.0f;
        float lt1 = p1 + p3;
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) lt1 += __shfl_xor_sync(0xffffffffu, lt1, off);
        if (v1) { l_i1 = l_i1 * alpha1 + lt1; m_i1 = m_new1; }

        if (alpha0 != 1.0f || alpha1 != 1.0f) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                o0[d] *= alpha0; o2[d] *= alpha0;
                o1[d] *= alpha1; o3[d] *= alpha1;
            }
        }
        s_P[wid][gid][t4]     = __floats2half2_rn(p0, p1);
        s_P[wid][gid + 8][t4] = __floats2half2_rn(p2, p3);
        __syncwarp();
        uint32_t pb0, pb1;
        ds_ldmatrix_x2_trans(pb0, pb1, &s_P[wid][lane & 15][0]);
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t a0, a1, a2, a3;
            ds_ldmatrix_x4_trans(a0, a1, a2, a3, &s_KV[1][tv_r][(d * 2 + tv_hi) ^ (tv_r & 7)]);
            ds_mma_m16n8k16_f32_f16(o0[d], o1[d], o2[d], o3[d], a0, a1, a2, a3, pb0, pb1);
        }
    };

    #pragma unroll 1
    for (int64_t p_tile = p_start; p_tile < p_end; p_tile += 16) {
        const int n_rows = static_cast<int>((p_end - p_tile < 16) ? (p_end - p_tile) : 16);
        if (ld_row < n_rows) {
            const int ring_p = ds_ring_slot(p_tile + ld_row, sp_pins);
            const int64_t off = (static_cast<int64_t>(ring_p) * hkv + kh) * 128;
            load_bf16_16_to_smem((ld_kv == 0) ? (k_ctx + off) : (v_ctx + off));
        } else {
            s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
            s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        const int64_t pos_lo = p_tile + gid, pos_hi = p_tile + gid + 8;
        run_tc_tile(
            (gid < n_rows) && (q0 < bs) && (pos_lo >= ctx_lo0),
            (gid < n_rows) && (q1 < bs) && (pos_lo >= ctx_lo1),
            (gid + 8 < n_rows) && (q0 < bs) && (pos_hi >= ctx_lo0),
            (gid + 8 < n_rows) && (q1 < bs) && (pos_hi >= ctx_lo1));
        __syncthreads();
    }

    if (sp == 0 && use_sinks) {
        for (int s0 = 0; s0 < sp_pins; s0 += 16) {
            const int n_rows = min(16, sp_pins - s0);
            if (ld_row < n_rows) {
                const int64_t off = (static_cast<int64_t>(s0 + ld_row) * hkv + kh) * 128;
                load_bf16_16_to_smem((ld_kv == 0) ? (k_ctx + off) : (v_ctx + off));
            } else {
                s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
                s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
            run_tc_tile(
                (gid < n_rows) && (q0 < bs),
                (gid < n_rows) && (q1 < bs),
                (gid + 8 < n_rows) && (q0 < bs),
                (gid + 8 < n_rows) && (q1 < bs));
            __syncthreads();
        }
    }

    if (sp == 0) {
        for (int j0 = 0; j0 < bs; j0 += 16) {
            const int n_rows = min(16, bs - j0);
            if (ld_row < n_rows) {
                const int64_t off = (static_cast<int64_t>(j0 + ld_row) * hkv + kh) * 128;
                load_bf16_16_to_smem((ld_kv == 0) ? (k_blk + off) : (v_blk + off));
            } else {
                s_KV[ld_kv][ld_row][sw_c4_0] = make_uint4(0, 0, 0, 0);
                s_KV[ld_kv][ld_row][sw_c4_1] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
            const int j_lo = j0 + gid, j_hi = j0 + gid + 8;
            run_tc_tile(
                (gid < n_rows) && (q0 < bs) && (j_lo < blk_end0),
                (gid < n_rows) && (q1 < bs) && (j_lo < blk_end1),
                (gid + 8 < n_rows) && (q0 < bs) && (j_hi < blk_end0),
                (gid + 8 < n_rows) && (q1 < bs) && (j_hi < blk_end1));
            __syncthreads();
        }
    }

    if (gid == 0) {
        if (q0 < bs) {
            const int64_t idx0 = (static_cast<int64_t>(q0) * hq + h) * n_splits + sp;
            part_m[idx0] = (m_i0 > -1e19f) ? (m_i0 * LN2) : -1e30f;
            part_l[idx0] = l_i0;
        }
        if (q1 < bs) {
            const int64_t idx1 = (static_cast<int64_t>(q1) * hq + h) * n_splits + sp;
            part_m[idx1] = (m_i1 > -1e19f) ? (m_i1 * LN2) : -1e30f;
            part_l[idx1] = l_i1;
        }
    }
    float* s_out = reinterpret_cast<float*>(&s_KV[0][0][0]) + wid * 256;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int u0 = p * 2, u1 = u0 + 1;
        if (t0 + u0 >= bs) break;
        if (t4 == p) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                s_out[0 * 128 + d * 16 + gid]     = o0[d];
                s_out[0 * 128 + d * 16 + gid + 8] = o2[d];
                s_out[1 * 128 + d * 16 + gid]     = o1[d];
                s_out[1 * 128 + d * 16 + gid + 8] = o3[d];
            }
        }
        __syncwarp();
        const int64_t idx0 = (static_cast<int64_t>(t0 + u0) * hq + h) * n_splits + sp;
        reinterpret_cast<float4*>(part_o + idx0 * 128)[lane] = reinterpret_cast<const float4*>(s_out + 0 * 128)[lane];
        if (t0 + u1 < bs) {
            const int64_t idx1 = (static_cast<int64_t>(t0 + u1) * hq + h) * n_splits + sp;
            reinterpret_cast<float4*>(part_o + idx1 * 128)[lane] = reinterpret_cast<const float4*>(s_out + 1 * 128)[lane];
        }
        __syncwarp();
    }
}


// V19-4. Shortlist Stage A: extract sorted Top-8 unary logits per 256-token block from L2-hot base_bf16.
// Grid: (n_blks, k_cnt, 1), Block: 256.
__global__ void __launch_bounds__(256, 3)
tf_dspark16_shortlist_blk_top8(
    const __nv_bfloat16* __restrict__ base_bf16, // [k_cnt, V_sub]
    int32_t* __restrict__ sl_blk_ids,            // [k_cnt, n_blks, 8]
    float* __restrict__ sl_blk_vals,             // [k_cnt, n_blks, 8]
    int V_sub, int n_blks
) {
    const int b = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int idx = b * 256 + tid;

    float v = (idx < V_sub) ? __bfloat162float(base_bf16[static_cast<int64_t>(s) * V_sub + idx]) : -1e30f;
    __shared__ uint64_t sw_pk[8];
    __shared__ int32_t s_ids[8];
    __shared__ float s_vals[8];

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        uint64_t pk = ds_pack_max_val_id(v, static_cast<uint32_t>(tid));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        if (wid == 0) {
            uint64_t wpk = (lane < 8) ? sw_pk[lane] : 0ull;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                uint64_t o2 = __shfl_xor_sync(0xffffffffu, wpk, o);
                if (o2 > wpk) wpk = o2;
            }
            if (lane == 0) sw_pk[0] = wpk;
        }
        __syncthreads();
        const int win = static_cast<int>(sw_pk[0] & 0xFFFFFFFFull);
        if (tid == win) {
            s_ids[r] = idx;
            s_vals[r] = v;
            v = -1e30f;
        }
        __syncthreads();
    }
    if (tid < 8) {
        const int64_t out_off = (static_cast<int64_t>(s) * n_blks + b) * 8 + tid;
        sl_blk_ids[out_off] = s_ids[tid];
        sl_blk_vals[out_off] = s_vals[tid];
    }
}

// V19-5. Shortlist Stage B: merge n_blks (<= 512) sorted Top-8 block lists into exact Top-K_sl (<= 256) per slot.
// Grid: (k_cnt, 1, 1), Block: 256. Runs in parallel across slots (~6 us total for all 23 slots!).
__global__ void __launch_bounds__(256, 4)
tf_dspark16_shortlist_select256(
    const int32_t* __restrict__ sl_blk_ids,  // [k_cnt, n_blks, 8]
    const float* __restrict__ sl_blk_vals,   // [k_cnt, n_blks, 8]
    int32_t* __restrict__ sl_sub,            // [k_cnt, K_sl]
    float* __restrict__ sl_uval,             // [k_cnt, K_sl]
    int n_blks, int K_sl
) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int64_t base = static_cast<int64_t>(s) * n_blks * 8;

    const int b0 = tid;
    const int b1 = tid + 256;
    int p0 = 0, p1 = 0;
    float v0 = (b0 < n_blks) ? sl_blk_vals[base + static_cast<int64_t>(b0) * 8] : -1e30f;
    float v1 = (b1 < n_blks) ? sl_blk_vals[base + static_cast<int64_t>(b1) * 8] : -1e30f;

    __shared__ uint64_t sw_pk[8];
    for (int r = 0; r < K_sl; ++r) {
        const bool pick1 = (v1 > v0);
        const float cv = pick1 ? v1 : v0;
        uint64_t pk = ds_pack_max_val_id(cv, static_cast<uint32_t>(tid));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
            if (o2 > pk) pk = o2;
        }
        if (lane == 0) sw_pk[wid] = pk;
        __syncthreads();
        if (wid == 0) {
            uint64_t wpk = (lane < 8) ? sw_pk[lane] : 0ull;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                uint64_t o2 = __shfl_xor_sync(0xffffffffu, wpk, o);
                if (o2 > wpk) wpk = o2;
            }
            if (lane == 0) sw_pk[0] = wpk;
        }
        __syncthreads();
        const int win = static_cast<int>(sw_pk[0] & 0xFFFFFFFFull);
        if (tid == win) {
            int sub_id = 0;
            if (pick1) {
                sub_id = sl_blk_ids[base + static_cast<int64_t>(b1) * 8 + p1];
                ++p1;
                v1 = (p1 < 8 && b1 < n_blks) ? sl_blk_vals[base + static_cast<int64_t>(b1) * 8 + p1] : -1e30f;
            } else {
                sub_id = sl_blk_ids[base + static_cast<int64_t>(b0) * 8 + p0];
                ++p0;
                v0 = (p0 < 8 && b0 < n_blks) ? sl_blk_vals[base + static_cast<int64_t>(b0) * 8 + p0] : -1e30f;
            }
            sl_sub[static_cast<int64_t>(s) * K_sl + r] = sub_id;
            sl_uval[static_cast<int64_t>(s) * K_sl + r] = cv;
        }
        __syncthreads();
    }
}

// V19-6. Single-CTA Fused WideEngram-56 + w20_shortlist_k (K_sl <= 256) Markov DP4A + Sampling + Tree Top-K!
// Credit: ALDRISE (@robertjala, Apache-2.0, src/w20_shortlist.cuh).
// Bit-identical WideEngram-56 gating & quantization to tf_dspark16_engram56_markov_vec!
// Replaces 23 x 3 = 69 sequential launches & 588 MB full-vocab Markov scan with 1 launch & 1.47 MB (< 0.12 ms)!
// Grid: (1, 1, 1), Block: 256.
__global__ void __launch_bounds__(256, 1)
tf_dspark16_w20_shortlist_k(
    const float* __restrict__ d_hp,                // [max_depth, 256]
    const float* __restrict__ d_q34,               // nullable [max_depth, 64]
    const float* __restrict__ d_q56,               // nullable [max_depth, 64]
    const __nv_bfloat16* __restrict__ sel_pred_cb, // [248320, 256]
    const __nv_bfloat16* __restrict__ e3_0,
    const __nv_bfloat16* __restrict__ e3_1,
    const __nv_bfloat16* __restrict__ e4_0,
    const __nv_bfloat16* __restrict__ e4_1,
    const __nv_bfloat16* __restrict__ e5_0,
    const __nv_bfloat16* __restrict__ e5_1,
    const __nv_bfloat16* __restrict__ e6_0,
    const __nv_bfloat16* __restrict__ e6_1,
    const __nv_bfloat16* __restrict__ eng_k_proj,
    const __nv_bfloat16* __restrict__ eng_k_proj_56,
    float gate_scale, float gate_bias, float gate_scale_56, float gate_bias_56,
    int slots_34, int slots_56,
    const int32_t* __restrict__ sl_sub,            // [k_cnt, K_sl]
    const float* __restrict__ sl_uval,             // [k_cnt, K_sl]
    const int32_t* __restrict__ d_sub_ids,         // [V_sub]
    const int8_t* __restrict__ sel_succ_i8,        // [mk_vocab, 256]
    const float* __restrict__ sel_succ_sc,         // [mk_vocab]
    const int32_t* __restrict__ d_hist_init,       // [5]
    int32_t* __restrict__ d_hist_cur,              // [5]
    uint32_t* __restrict__ d_draft_toks,           // [max_depth]
    float* __restrict__ d_dr_conf_probs,           // [max_depth]
    uint32_t* __restrict__ d_tree_top_ids,         // nullable [max_depth, 16] for --tree-m 16
    float* __restrict__ d_tree_top_probs,          // nullable [max_depth, 16] for --tree-m 16
    int j_start, int j_end, int K_sl, int mk_vocab,
    float temperature, int top_k, float top_p, uint64_t seed, uint64_t step_idx
) {
    const int r = threadIdx.x;
    const int wid = r >> 5, lane = r & 31;

    __shared__ int32_t s_hist[5];
    __shared__ float s_e34[256];
    __shared__ float s_e56[256];
    __shared__ float s_k34[64];
    __shared__ float s_k56[64];
    __shared__ float s_sw[10];
    __shared__ int8_t s_ei8[256];
    __shared__ uint64_t sw_pk[8];
    __shared__ int32_t s_top_id[16];
    __shared__ float s_top_lp[16];
    __shared__ float s_qf[16];

    if (r < 5) {
        s_hist[r] = (j_start == 0) ? d_hist_init[r] : d_hist_cur[r];
    }
    __syncthreads();

    const float inv_t = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
    const int k_cap = (K_sl < 16) ? K_sl : 16;

    for (int j = j_start; j < j_end; ++j) {
        const int s_local = j - j_start;
        // 1. Exact WideEngram-56 + context-modulated Markov query vector (bit-exact to tf_dspark16_engram56_markov_vec)
        const int32_t t5 = s_hist[0];
        const int32_t t4 = s_hist[1];
        const int32_t t3 = s_hist[2];
        const int32_t t2 = s_hist[3];
        const int32_t t1 = s_hist[4];

        const int32_t t1_cl = max(0, min(DS_VOCAB_SIZE - 1, t1));
        const float p1 = __bfloat162float(sel_pred_cb[static_cast<int64_t>(t1_cl) * 256 + r]);
        const float hp = d_hp[j * 256 + r];
        float e_r = __bfloat162float(__float2bfloat16_rn(p1 * hp));

        if (e3_0 && eng_k_proj && d_q34) {
            const uint64_t sm34 = static_cast<uint64_t>(slots_34 - 1);
            const uint64_t sm56 = static_cast<uint64_t>(slots_56 - 1);
            const uint64_t a1 = static_cast<uint64_t>(t1) & 0x3FFFFULL;
            const uint64_t a2 = static_cast<uint64_t>(t2) & 0x3FFFFULL;
            const uint64_t a3 = static_cast<uint64_t>(t3) & 0x3FFFFULL;
            const uint64_t a4 = static_cast<uint64_t>(t4) & 0x3FFFFULL;
            const uint64_t a5 = static_cast<uint64_t>(t5) & 0x3FFFFULL;

            const uint64_t key2 = (a2 << 18) | a1;
            const uint64_t key3 = (a3 << 36) | key2;
            const uint64_t key4 = ds_eng_chain62(key3, a4, 0x243F6A8885A308D3ULL, 0x13198A2E03707345ULL);
            const uint64_t key5 = ds_eng_chain62(key4, a5, 0x2B7E151628AED2A7ULL, 0x3C6EF372FE94F82BULL);

            const uint64_t h3a = ds_eng_mix62(key2 ^ 0x1A2B3C4D5E6F7081ULL, 0x2545F4914F6CDD1DULL, 0x369DEA0F31A53F85ULL, sm34);
            const uint64_t h3b = ds_eng_mix62(key2 ^ 0x2938475610293847ULL, 0x1D8E4E27C47D124FULL, 0x27BB2EE687B0B0FDULL, sm34);
            const uint64_t h4a = ds_eng_mix62(key3 ^ 0x3141592653589793ULL, 0x21F0AAAD1B873593ULL, 0x1E35A7BD29A5B7C5ULL, sm34);
            const uint64_t h4b = ds_eng_mix62(key3 ^ 0x0F1E2D3C4B5A6978ULL, 0x3243F6A8885A308DULL, 0x13198A2E03707345ULL, sm34);
            const uint64_t h5a = ds_eng_mix62(key4 ^ 0x1428571428571429ULL, 0x2A5B7C9D1E3F5071ULL, 0x3719283746556473ULL, sm56);
            const uint64_t h5b = ds_eng_mix62(key4 ^ 0x2F1E0D9C8B7A6957ULL, 0x19B8A79685746351ULL, 0x2C3D4E5F60718293ULL, sm56);
            const uint64_t h6a = ds_eng_mix62(key5 ^ 0x336699CCFF001123ULL, 0x2718281828459045ULL, 0x1618033988749895ULL, sm56);
            const uint64_t h6b = ds_eng_mix62(key5 ^ 0x0D1E2F3A4B5C6D79ULL, 0x3579BDF13579BDF1ULL, 0x1F2E3D4C5B6A7987ULL, sm56);

            const float v34 = 0.5f * (
                (__bfloat162float(e3_0[h3a * 256 + r]) + __bfloat162float(e3_1[h3b * 256 + r])) +
                (__bfloat162float(e4_0[h4a * 256 + r]) + __bfloat162float(e4_1[h4b * 256 + r])));
            const float v56 = (e5_0 && eng_k_proj_56 && d_q56) ? (0.5f * (
                (__bfloat162float(e5_0[h5a * 256 + r]) + __bfloat162float(e5_1[h5b * 256 + r])) +
                (__bfloat162float(e6_0[h6a * 256 + r]) + __bfloat162float(e6_1[h6b * 256 + r])))) : 0.0f;
            s_e34[r] = v34;
            s_e56[r] = v56;
            __syncthreads();

            if (r < 64) {
                const __nv_bfloat16* kr = eng_k_proj + r * 256;
                float sum = 0.0f;
                for (int c = 0; c < 256; c += 2) {
                    const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + c));
                    sum = fmaf(kf.x, s_e34[c], fmaf(kf.y, s_e34[c + 1], sum));
                }
                s_k34[r] = sum;
            } else if (r < 128 && e5_0 && eng_k_proj_56 && d_q56) {
                const int g = r - 64;
                const __nv_bfloat16* kr = eng_k_proj_56 + g * 256;
                float sum = 0.0f;
                for (int c = 0; c < 256; c += 2) {
                    const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + c));
                    sum = fmaf(kf.x, s_e56[c], fmaf(kf.y, s_e56[c + 1], sum));
                }
                s_k56[g] = sum;
            }
            __syncthreads();

            if (wid == 0) {
                const float q0 = d_q34[j * 64 + lane], q1 = d_q34[j * 64 + lane + 32];
                const float k0 = s_k34[lane],          k1 = s_k34[lane + 32];
                const float qsq = ds_warp_sum(q0 * q0 + q1 * q1);
                const float ksq = ds_warp_sum(k0 * k0 + k1 * k1);
                const float qr  = rsqrtf(qsq * (1.0f / 64.0f) + 1e-6f);
                const float kr  = rsqrtf(ksq * (1.0f / 64.0f) + 1e-6f);
                const float dot = ds_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
                if (lane == 0) s_sw[8] = ds_sigmoid((dot * (1.0f / 64.0f)) * gate_scale + gate_bias);
            } else if (wid == 1) {
                if (e5_0 && eng_k_proj_56 && d_q56) {
                    const float q0 = d_q56[j * 64 + lane], q1 = d_q56[j * 64 + lane + 32];
                    const float k0 = s_k56[lane],          k1 = s_k56[lane + 32];
                    const float qsq = ds_warp_sum(q0 * q0 + q1 * q1);
                    const float ksq = ds_warp_sum(k0 * k0 + k1 * k1);
                    const float qr  = rsqrtf(qsq * (1.0f / 64.0f) + 1e-6f);
                    const float kr  = rsqrtf(ksq * (1.0f / 64.0f) + 1e-6f);
                    const float dot = ds_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
                    if (lane == 0) s_sw[9] = ds_sigmoid((dot * (1.0f / 64.0f)) * gate_scale_56 + gate_bias_56);
                } else if (lane == 0) {
                    s_sw[9] = 0.0f;
                }
            }
            __syncthreads();
            const float eng_r = __bfloat162float(__float2bfloat16_rn(s_sw[8] * v34 + s_sw[9] * v56));
            e_r = __bfloat162float(__float2bfloat16_rn(e_r + eng_r));
        }

        float am = ds_warp_max(fabsf(e_r));
        if (lane == 0) s_sw[wid] = am;
        __syncthreads();
        if (wid == 0) {
            float mx = (lane < 8) ? s_sw[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) s_sw[0] = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
        }
        __syncthreads();
        const float esc = s_sw[0];
        s_ei8[r] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(e_r * (1.0f / esc)))));
        __syncthreads();

        // 2. 256-candidate INT8 DP4A Markov scoring (64 KB read/step vs 25.6 MB full vocab!)
        const bool active = (r < K_sl);
        const int32_t sub_v = active ? sl_sub[static_cast<int64_t>(s_local) * K_sl + r] : 0;
        float score = -1e30f;
        if (active) {
            score = sl_uval[static_cast<int64_t>(s_local) * K_sl + r];
            if (sub_v >= 0 && sub_v < mk_vocab) {
                const int32_t* e4 = reinterpret_cast<const int32_t*>(s_ei8);
                const int32_t* s4 = reinterpret_cast<const int32_t*>(sel_succ_i8 + static_cast<int64_t>(sub_v) * 256);
                int acc = 0;
                #pragma unroll 8
                for (int k4 = 0; k4 < 64; ++k4) acc = __dp4a(e4[k4], s4[k4], acc);
                score = fmaf(static_cast<float>(acc) * esc, sel_succ_sc[sub_v], score);
            }
            score *= inv_t;
        }

        // 3. Softmax log_Z over K_sl candidates
        float gmax = ds_warp_max(score);
        if (lane == 0) s_sw[wid] = gmax;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < 8) ? s_sw[lane] : -1e30f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (lane == 0) s_sw[0] = m;
        }
        __syncthreads();
        const float global_max = s_sw[0];

        float gsum = ds_warp_sum(active ? __expf(score - global_max) : 0.0f);
        if (lane == 0) s_sw[wid] = gsum;
        __syncthreads();
        if (wid == 0) {
            float sm = (lane < 8) ? s_sw[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
            if (lane == 0) s_sw[0] = global_max + logf(fmaxf(sm, 1e-30f));
        }
        __syncthreads();
        const float log_Z = s_sw[0];

        // 4. Exact Top-16 extraction across K_sl candidates
        float cur_v = score;
        for (int k = 0; k < k_cap; ++k) {
            uint64_t pk = ds_pack_max_val_id(cur_v, static_cast<uint32_t>(r));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
                if (o2 > pk) pk = o2;
            }
            if (lane == 0) sw_pk[wid] = pk;
            __syncthreads();
            if (wid == 0) {
                uint64_t wpk = (lane < 8) ? sw_pk[lane] : 0ull;
                #pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    uint64_t o2 = __shfl_xor_sync(0xffffffffu, wpk, o);
                    if (o2 > wpk) wpk = o2;
                }
                if (lane == 0) sw_pk[0] = wpk;
            }
            __syncthreads();
            const int win = static_cast<int>(sw_pk[0] & 0xFFFFFFFFull);
            if (r == win) {
                s_top_id[k] = d_sub_ids[sub_v];
                s_top_lp[k] = cur_v - log_Z;
                cur_v = -1e30f;
            }
            __syncthreads();
        }

        // Optional --tree-m 16 Markov top-k emission for Wave-2 Combiner tree verification
        if (d_tree_top_ids && d_tree_top_probs && r < k_cap) {
            d_tree_top_ids[static_cast<int64_t>(j) * 16 + r] = static_cast<uint32_t>(s_top_id[r]);
            d_tree_top_probs[static_cast<int64_t>(j) * 16 + r] = fminf(1.0f, fmaxf(1e-6f, __expf(s_top_lp[r])));
        }

        // 5. Greedy / stochastic draw + calibrated confidence + rolling hist shift
        if (r == 0) {
            int32_t chosen_tok = s_top_id[0];
            int pick_k = 0;
            float top1_p = fminf(1.0f, fmaxf(1e-4f, expf(s_top_lp[0])));
            if (temperature > 0.0f) {
                const int k_eff = (top_k > 0 && top_k < k_cap) ? top_k : k_cap;
                float zf = 0.0f;
                for (int k = 0; k < k_eff; ++k) {
                    s_qf[k] = __expf(s_top_lp[k]);
                    zf += s_qf[k];
                }
                const float inv_zf = (zf > 0.0f) ? (1.0f / zf) : (1.0f / static_cast<float>(k_eff));
                float nuc = 0.0f;
                int ql = 0;
                for (int k = 0; k < k_eff; ++k) {
                    s_qf[k] *= inv_zf;
                    nuc += s_qf[k];
                    ql = k + 1;
                    if (top_p > 0.0f && top_p < 1.0f && nuc >= top_p) break;
                }
                const float inv_nuc = (nuc > 0.0f) ? (1.0f / nuc) : 1.0f;
                const double u = ds_philox_u01_f64(seed, step_idx * 32ull + static_cast<uint64_t>(j), 0ull);
                double cum = 0.0;
                int pick_q = ql - 1;
                for (int k = 0; k < ql; ++k) {
                    cum += static_cast<double>(s_qf[k] * inv_nuc);
                    if (u <= cum) { pick_q = k; break; }
                }
                chosen_tok = s_top_id[pick_q];
                pick_k = pick_q;
                top1_p = fminf(1.0f, fmaxf(1e-4f, s_qf[pick_q] * inv_nuc));
            }
            d_draft_toks[j] = static_cast<uint32_t>(chosen_tok);
            if (d_dr_conf_probs) {
                float p_conf = top1_p;
                if (temperature > 0.0f && temperature < 0.85f) {
                    const float alpha = temperature * (1.0f / 0.85f);
                    const float lp0 = s_top_lp[0];
                    float zc = 0.0f;
                    for (int k = 0; k < k_cap; ++k) zc += __expf((s_top_lp[k] - lp0) * alpha);
                    p_conf = __expf((s_top_lp[pick_k] - lp0) * alpha) / fmaxf(zc, 1e-12f);
                }
                d_dr_conf_probs[j] = fminf(1.0f, fmaxf(1e-4f, p_conf));
            }
            s_hist[0] = s_hist[1];
            s_hist[1] = s_hist[2];
            s_hist[2] = s_hist[3];
            s_hist[3] = s_hist[4];
            s_hist[4] = chosen_tok;
        }
        __syncthreads();
    }
    if (r < 5) d_hist_cur[r] = s_hist[r];
}

} // extern "C"
