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

// ---- Template 3-bit Had-32 Tensor-Core GEMM Body (0 register spills) ---------------------------

template <int M_TILES>
__device__ __forceinline__ void ds_gemm_q3_tc_4w_impl(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3,
    const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    const int n_blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int kwid = tid >> 5;
    const int lane = tid & 31;
    if (n_blk * 32 >= N) return;

    const int n_sg = K >> 7;
    const int k_h2 = K >> 1;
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
        const uint4 q0 = ds_ld_cs_u4(W_q3 + qoff + 0 * 32);
        const uint4 q1 = ds_ld_cs_u4(W_q3 + qoff + 1 * 32);
        const uint4 q2 = ds_ld_cs_u4(W_q3 + qoff + 2 * 32);
        const uint32_t sp = ds_ld_cs_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane);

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
                uint4 xv = (m < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * k_h2 + sg * 64 + g4 * 16)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(s_X[kwid][m])[dst_c4] = xv;
                if constexpr (M_TILES >= 2) {
                    int m2 = 8 + m;
                    uint4 xv2 = (m2 < M)
                        ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m2) * k_h2 + sg * 64 + g4 * 16)[c4]
                        : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][m2])[dst_c4] = xv2;
                }
                if constexpr (M_TILES >= 3) {
                    int m3 = 16 + m;
                    uint4 xv3 = (m3 < M)
                        ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m3) * k_h2 + sg * 64 + g4 * 16)[c4]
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
                const float xsc = X_sc ? X_sc[m_base + ml] : 1.0f;
                Y[static_cast<int64_t>(m_base + ml) * N + row] = __float2bfloat16_rn(tot * ws2 * xsc);
            }
        }
    };

    flush_tile(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) {
            __syncthreads();
            flush_tile(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
    }
    if constexpr (M_TILES >= 3) {
        if (M > 16) {
            __syncthreads();
            flush_tile(16, M - 16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        }
    }
}

template <int M_TILES>
__device__ __forceinline__ void ds_lm_head_q3_bf16_impl(
    const __half2* __restrict__ X_had_h2, // [M, 1024]
    const float* __restrict__ X_sc,       // [M] nullable
    const uint4* __restrict__ W_q3,       // [N/32, 16, 3, 32]
    const uint32_t* __restrict__ W_s3,    // [N/32, 16, 32]
    __nv_bfloat16* __restrict__ Y_bf16,   // [M, N]
    int M, int N, float ws2
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int n_blk = blockIdx.x * 4 + wid;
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

    const int64_t qb = static_cast<int64_t>(n_blk) * 16 * 3 * 32;
    const int64_t sb = static_cast<int64_t>(n_blk) * 16 * 32;

    #pragma unroll 1
    for (int sg = 0; sg < 16; ++sg) {
        uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0), q2 = make_uint4(0, 0, 0, 0);
        uint32_t sp = 0u;
        if (valid_w) {
            const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
            q0 = ds_ld_cs_u4(W_q3 + qoff + 0 * 32);
            q1 = ds_ld_cs_u4(W_q3 + qoff + 1 * 32);
            q2 = ds_ld_cs_u4(W_q3 + qoff + 2 * 32);
            sp = ds_ld_cs_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane);
        }
        for (int idx = tid; idx < SX_M * 16; idx += 128) {
            int m = idx >> 4;
            int g4 = (idx >> 2) & 3;
            int c4 = idx & 3;
            int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            uint4 xv = (m < M)
                ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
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
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u;
                    ds_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c0]);
                    if constexpr (M_TILES >= 2) ds_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                }
                {
                    __half2 wh[8];
                    ds_unpack16_u3_lut_hi(u0, u1, u2, sLUT3, wh);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u;
                    ds_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c0]);
                    if constexpr (M_TILES >= 2) ds_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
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
                    const float xsc = X_sc ? X_sc[m_base + ml] : 1.0f;
                    Y_bf16[static_cast<int64_t>(m_base + ml) * N + row] = __float2bfloat16_rn(my_out[ml * 32 + lane] * ws2 * xsc);
                }
            }
        }
        __syncwarp();
    };
    flush_w(0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (M > 8) flush_w(8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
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
    ds_gemm_q3_tc_4w_impl<1>(X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
}

__global__ void __launch_bounds__(128, 3)
tf_dspark16_gemm_q3_tc_m16(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y, int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    ds_gemm_q3_tc_4w_impl<2>(X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
}

__global__ void __launch_bounds__(128, 2)
tf_dspark16_gemm_q3_tc_m24(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y, int M, int N, int K,
    int split1, int split2, float ws2_0, float ws2_1, float ws2_2
) {
    ds_gemm_q3_tc_4w_impl<3>(X_had_h2, X_sc, W_q3, W_s3, Y, M, N, K, split1, split2, ws2_0, ws2_1, ws2_2);
}

// 8-9. 4-Warp-N (128 rows/CTA) 3-Bit Had-32 lm_head GEMM -> [M, 32768] BF16 (Grid: (N+127)/128, Block: 128).
__global__ void __launch_bounds__(128, 4)
tf_dspark16_lm_head_q3_bf16_m8(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y_bf16, int M, int N, float ws2
) {
    ds_lm_head_q3_bf16_impl<1>(X_had_h2, X_sc, W_q3, W_s3, Y_bf16, M, N, ws2);
}

__global__ void __launch_bounds__(128, 3)
tf_dspark16_lm_head_q3_bf16_m16(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    __nv_bfloat16* __restrict__ Y_bf16, int M, int N, float ws2
) {
    ds_lm_head_q3_bf16_impl<2>(X_had_h2, X_sc, W_q3, W_s3, Y_bf16, M, N, ws2);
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

} // extern "C"
