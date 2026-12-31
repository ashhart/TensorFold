// Clean-room 0-ULP two-pass INT8-g16 QSA block storage (160 B/block) and Pass-1/Pass-2 helpers.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "flashnext_pdl.cuh"

namespace fn_qsa_i8 {

#include "flashnext_pages.cuh"

using tf_common::block_sum_d_ru;
using tf_common::block_sum_serial;
using tf_glue::bf;
using tf_glue::rbf;
using tf_glue::warp_sum;

constexpr int kDi = 128;
constexpr int kGroup = 16;
constexpr int kGroups = kDi / kGroup;
constexpr int kBlockBytes = 160;
constexpr int kBlockBf16Elems = kBlockBytes / 2;  // 80 bf16 elements -> exact fit in Pg page_row
constexpr int kHistBins = 8192;                   // bits [30:18] of positive float key (3.125% bin width, 32 KiB SMEM)
constexpr float kInvSqrt128Rd = 0x1.6a09e6p-4f;   // 0x3db504f3 <= 1 / __fsqrt_rn(128.0f)
constexpr float kInvSqrt128Ru = 0x1.6a09e8p-4f;   // 0x3db504f4 >= 1 / __fsqrt_rn(128.0f)
constexpr float kMaxFp16Scale = 65504.0f;
constexpr float kDotRoundCoeff = 20.0f * 0x1.0p-24f;
constexpr float kDotRoundCoeffTile = 140.0f * 0x1.0p-24f;  // 10u (fn_qsa_scores) + 129u (128-FMA serial)
constexpr float kSubnormalSlack = 256.0f * 0x1.0p-149f;
constexpr float kMaxSafeDotBound = 0x1.0p+122f;  // 32x below FLT_MAX: rules out intermediate FP32 FMA overflow

struct __align__(16) QsaInt8Block {
    int8_t codes[kDi];      // [0..127]: 8 groups x 16 symmetric INT8 codes in [-127, 127]
    __half scales[kGroups]; // [128..143]: per-group-16 FP16 scales
    float err_l2;           // [144..147]: round-up ||k_exact - k_hat||_2 (+Inf on fail-closed)
    float k_norm;           // [148..151]: round-up ||k_exact||_2
    float k_hat_norm;       // [152..155]: round-up ||k_hat||_2
    uint32_t pad;           // [156..159]: zero padding
};
static_assert(sizeof(QsaInt8Block) == kBlockBytes, "QsaInt8Block must be 160 bytes");

__device__ __forceinline__ uint32_t qsa_key(float v) {
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float inv_rms(float ss, int n, float eps) { return tf_common::rms_scale(ss, n, eps); }

__device__ __forceinline__ int partner(int d, int half) {
    return d < half ? d + half : (d < 2 * half ? d - half : d);
}

__device__ __forceinline__ int media_pos(int pos, int d, int half, const int* rope3, int n, int delta) {
    if (!rope3) return pos;
    const int axis = (d < half ? d : d - half) % 3;
    return pos < n ? rope3[axis * n + pos] : pos + delta;
}

__device__ __forceinline__ float rope(float xn, float xpn, int d, int half, int pos, const float* inv) {
    if (d >= 2 * half) return xn;
    const int i = d < half ? d : d - half;
    float s, c;
    sincosf(__fmul_rn(static_cast<float>(pos), inv[i]), &s, &c);
    return d < half ? __fsub_rn(__fmul_rn(xn, c), __fmul_rn(xpn, s)) : __fadd_rn(__fmul_rn(xpn, s), __fmul_rn(xn, c));
}

// Bit-identical to fn_qsa_pool_body in flashnext_attn.cu: 128 threads compute block `b` pooled BF16 key.
template <bool PAGED>
__device__ __forceinline__ float compute_pooled_bf16(const __nv_bfloat16* IKC, int b, const float* W,
                                                     const float* INV, float eps, int HALF, int RATIO,
                                                     const int* rope3, int n, int delta, const Pg& pg,
                                                     float* xs, float* scratch) {
    const int d = threadIdx.x;
    const __nv_bfloat16* keys = IKC + (PAGED ? page_row(pg, RATIO * b, pg.ptok, kDi) : 0);
    const long long first = PAGED ? 0 : static_cast<long long>(RATIO) * b;
    float acc = bf(keys[first * kDi + d]);
    for (int k = 1; k < RATIO; ++k) acc = __fadd_rn(acc, bf(keys[(first + k) * kDi + d]));
    const float x = rbf(__fdiv_rn(acc, static_cast<float>(RATIO)));
    xs[d] = x;
    const float rinv = inv_rms(block_sum_serial(__fmul_rn(x, x), scratch), kDi, eps);
    const int p = partner(d, HALF);
    const float xn = rbf(__fmul_rn(__fmul_rn(x, rinv), W[d]));
    const float xpn = rbf(__fmul_rn(__fmul_rn(xs[p], rinv), W[p]));
    const __nv_bfloat16 out = __float2bfloat16_rn(rope(xn, xpn, d, HALF, media_pos(RATIO * b, d, HALF, rope3, n, delta), INV));
    return __bfloat162float(out);
}

__device__ __forceinline__ QsaInt8Block* block_ptr_mut(void* pooled, int b, bool paged, const Pg& pg, int ratio) {
    if (paged) {
        const long long elem = page_row(pg, b, pg.ptok / ratio, kBlockBf16Elems);
        return reinterpret_cast<QsaInt8Block*>(reinterpret_cast<__nv_bfloat16*>(pooled) + elem);
    }
    return reinterpret_cast<QsaInt8Block*>(pooled) + b;
}

__device__ __forceinline__ const QsaInt8Block* block_ptr_const(const void* pooled, int b, bool paged, const Pg& pg, int ratio) {
    if (paged) {
        const long long elem = page_row(pg, b, pg.ptok / ratio, kBlockBf16Elems);
        return reinterpret_cast<const QsaInt8Block*>(reinterpret_cast<const __nv_bfloat16*>(pooled) + elem);
    }
    return reinterpret_cast<const QsaInt8Block*>(pooled) + b;
}

// Exact FP32 round-up L2 norm of 128 elements (noinline loop keeps caller registers <= 48, zero FP64).
__device__ __noinline__ float head_l2_norm_ru(const float4* qv) {
    float max_a = 0.0f;
#pragma unroll 1
    for (int j = 0; j < kDi / 4; ++j) {
        const float4 v = qv[j];
        max_a = fmaxf(max_a, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    if (max_a == 0.0f) return 0.0f;
    if (!isfinite(max_a)) return INFINITY;
    float sc = 1.0f, inv_sc = 1.0f;
    if (max_a < 0x1.0p-60f) {
        sc = 0x1.0p+76f;
        inv_sc = 0x1.0p-76f;
    } else if (max_a > 0x1.0p+60f) {
        sc = 0x1.0p-76f;
        inv_sc = 0x1.0p+76f;
    }
    float sq = 0.0f;
#pragma unroll 1
    for (int j = 0; j < kDi / 4; ++j) {
        const float4 v = qv[j];
        const float x = __fmul_ru(fabsf(v.x), sc);
        const float y = __fmul_ru(fabsf(v.y), sc);
        const float z = __fmul_ru(fabsf(v.z), sc);
        const float w = __fmul_ru(fabsf(v.w), sc);
        sq = __fadd_ru(sq, __fmul_ru(x, x));
        sq = __fadd_ru(sq, __fmul_ru(y, y));
        sq = __fadd_ru(sq, __fmul_ru(z, z));
        sq = __fadd_ru(sq, __fmul_ru(w, w));
    }
    return __fmul_ru(__fsqrt_ru(sq), inv_sc);
}

// Pool newly completed blocks from IKC and pack into 160-byte INT8-g16 blocks with proved FP64 round-up L2 bounds.
template <bool PAGED>
__device__ __forceinline__ void pool_int8_body(const __nv_bfloat16* IKC, void* POOLED, const int* POS0,
                                               const float* W, const float* INV, float eps, int R, int HALF,
                                               int RATIO, const int* rope3, int n, int delta, const Pg& pg) {
    __shared__ float scratch[32];
    __shared__ float xs[kDi];
    __shared__ double dsum[4];
    __shared__ int any_bad;
    const int p0 = POS0[0];
    const int b = p0 / RATIO + blockIdx.x;
    const int d = threadIdx.x;
    if (RATIO * b + RATIO > p0 + R) return;
    if (d == 0) any_bad = 0;
    __syncthreads();

    const float kd = compute_pooled_bf16<PAGED>(IKC, b, W, INV, eps, HALF, RATIO, rope3, n, delta, pg, xs, scratch);
    if (!isfinite(kd)) atomicOr(&any_bad, 1);

    const int g = d >> 4;
    const int lane16 = d & 15;
    float amax = isfinite(kd) ? fabsf(kd) : 0.0f;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float s_f32 = __fdiv_rn(amax, 127.0f);
    if (!isfinite(s_f32) || s_f32 > kMaxFp16Scale) atomicOr(&any_bad, 1);
    __syncthreads();

    QsaInt8Block* dst = block_ptr_mut(POOLED, b, PAGED, pg, RATIO);
    if (any_bad != 0) {
        dst->codes[d] = 0;
        if (d < kGroups) dst->scales[d] = __float2half_rn(0.0f);
        if (d == 0) {
            dst->err_l2 = INFINITY;
            dst->k_norm = INFINITY;
            dst->k_hat_norm = INFINITY;
            dst->pad = 0u;
        }
        return;
    }

    const __half sh = __float2half_rn(s_f32);
    const float sf = __half2float(sh);
    int c = 0;
    if (sf > 0.0f) {
        const double qv = static_cast<double>(kd) / static_cast<double>(sf);
        long long r = llrint(qv);
        if (r < -127) r = -127;
        if (r > 127) r = 127;
        c = static_cast<int>(r);
    }
    dst->codes[d] = static_cast<int8_t>(c);
    if (lane16 == 0) dst->scales[g] = sh;

    const double dk = static_cast<double>(kd);
    const double dkh = static_cast<double>(sf) * static_cast<double>(c);
    const double r_lo = __dsub_rd(dk, dkh);
    const double r_hi = __dsub_ru(dk, dkh);
    const double r_abs = fmax(fabs(r_lo), fabs(r_hi));
    const double esq = block_sum_d_ru(__dmul_ru(r_abs, r_abs), dsum);
    const double ksq = block_sum_d_ru(__dmul_ru(dk, dk), dsum);
    const double khsq = block_sum_d_ru(__dmul_ru(dkh, dkh), dsum);
    if (d == 0) {
        dst->err_l2 = __double2float_ru(__dsqrt_ru(esq));
        dst->k_norm = __double2float_ru(__dsqrt_ru(ksq));
        dst->k_hat_norm = __double2float_ru(__dsqrt_ru(khsq));
        dst->pad = 0u;
    }
}

// Pack proved [lo, hi] into 32 bits: high 16 = lo floor, low 16 = hi ceiling (no global atomics).
__device__ __forceinline__ void emit_packed_bound(int r, int b, int nb, float lo, float hi, bool bad,
                                                  uint32_t* PACKED, int* ROW_NF) {
    if (bad || !isfinite(lo) || !isfinite(hi)) {
        PACKED[static_cast<long long>(r) * nb + b] = 0x0000ffffu;
        atomicOr(&ROW_NF[r], 1);
        return;
    }
    if (lo == 0.0f) lo = 0.0f;
    if (hi == 0.0f) hi = 0.0f;
    const uint32_t lo_f16 = (qsa_key(lo) - 0x80000000u) >> 16;
    const uint32_t hi_c16 = ((qsa_key(hi) - 0x80000000u) + 0xffffu) >> 16;
    PACKED[static_cast<long long>(r) * nb + b] = (lo_f16 << 16) | (hi_c16 & 0xffffu);
}

// Pass 1: 8-lane/block INT8-g16 scorer (FAULT: 0 = proved bound, 1 = planted zero-bound control).
template <int R, int HI, bool PAGED, int FAULT = 0>
__device__ __forceinline__ void scores_int8_body(const __nv_bfloat16* IQ, const void* POOLED, const int* POS0,
                                                 uint32_t* PACKED, int* ROW_NF, int NB, int RATIO,
                                                 int TOP, int rows, const Pg& pg) {
    __shared__ float4 qs[R][HI][4][8];  // [ri][h][w][g]: g=0..7 contiguous -> zero bank conflicts on LDS.128
    __shared__ float q_norm[R][HI];
    __shared__ int q_bad[R];

    const int r0 = blockIdx.x * R;
    const int pos0 = POS0[0];
    const int last = min(r0 + R, rows) - 1;
    const int cmax = (pos0 + last + 1) / RATIO;
    const int b_base = blockIdx.y * 128;  // 256 threads = 32 sub-warps x 4 iterations = 128 blocks/CTA
    if (cmax <= TOP || b_base >= cmax) return;

    if (threadIdx.x < R) q_bad[threadIdx.x] = 0;
    __syncthreads();

    for (int e = threadIdx.x; e < R * HI * (kDi / 4); e += blockDim.x) {
        const int ri = e / (HI * (kDi / 4));
        const int rem = e % (HI * (kDi / 4));
        const int h = rem / (kDi / 4);
        const int elem4 = rem % (kDi / 4);
        const int g_idx = elem4 >> 2;
        const int w_idx = elem4 & 3;
        const int r = min(r0 + ri, rows - 1);
        const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
            IQ + (static_cast<long long>(r) * HI * kDi + rem * 4));
        const float2 a = __bfloat1622float2(src[0]);
        const float2 c = __bfloat1622float2(src[1]);
        if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(c.x) || !isfinite(c.y)) atomicOr(&q_bad[ri], 1);
        qs[ri][h][w_idx][g_idx] = make_float4(a.x, a.y, c.x, c.y);
    }
    __syncthreads();

    if (threadIdx.x < R * HI) {
        const int ri = threadIdx.x / HI;
        const int h = threadIdx.x % HI;
        q_norm[ri][h] = q_bad[ri] ? INFINITY : head_l2_norm_ru(&qs[ri][h][0][0]);
    }
    __syncthreads();

    const int sub = threadIdx.x >> 3;  // 0..31
    const int g = threadIdx.x & 7;     // 0..7


#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int b = b_base + it * 32 + sub;
        if (b >= cmax) continue;
        const QsaInt8Block* blk = block_ptr_const(POOLED, b, PAGED, pg, RATIO);
        const uint4 raw_c = __ldg(reinterpret_cast<const uint4*>(blk->codes + g * kGroup));
        const float sg = __half2float(__ldg(&blk->scales[g]));
        const float4 meta = __ldg(reinterpret_cast<const float4*>(&blk->err_l2));

        const uint32_t words[4] = {raw_c.x, raw_c.y, raw_c.z, raw_c.w};
        float kh[16];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u = words[w];
            kh[w * 4 + 0] = sg * static_cast<float>(static_cast<int8_t>(u & 0xffu));
            kh[w * 4 + 1] = sg * static_cast<float>(static_cast<int8_t>((u >> 8) & 0xffu));
            kh[w * 4 + 2] = sg * static_cast<float>(static_cast<int8_t>((u >> 16) & 0xffu));
            kh[w * 4 + 3] = sg * static_cast<float>(static_cast<int8_t>((u >> 24) & 0xffu));
        }
        const float k_err = (FAULT == 1) ? 0.0f : __fmaf_ru(kDotRoundCoeff, __fadd_ru(meta.y, meta.z), meta.x);

#pragma unroll
        for (int ri = 0; ri < R; ++ri) {
            const int r = r0 + ri;
            if (r >= rows) break;
            const int complete = (pos0 + r + 1) / RATIO;
            if (complete <= TOP || b >= complete) continue;
            float acc[HI];
#pragma unroll
            for (int h = 0; h < HI; ++h) acc[h] = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float k0 = kh[w * 4 + 0], k1 = kh[w * 4 + 1], k2 = kh[w * 4 + 2], k3 = kh[w * 4 + 3];
#pragma unroll
                for (int h = 0; h < HI; ++h) {
                    const float4 q4 = qs[ri][h][w][g];
                    float a = acc[h];
                    a = __fmaf_rn(k0, q4.x, a);
                    a = __fmaf_rn(k1, q4.y, a);
                    a = __fmaf_rn(k2, q4.z, a);
                    a = __fmaf_rn(k3, q4.w, a);
                    acc[h] = a;
                }
            }
            float tot_lo = 0.0f;
            float tot_hi = 0.0f;
            bool bad = (q_bad[ri] != 0) || !isfinite(k_err);
#pragma unroll
            for (int h = 0; h < HI; ++h) {
                float a = acc[h];
                a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, 4));
                a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, 2));
                a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, 1));
                if (g == 0) {
                    const float eps_h = (FAULT == 1) ? 0.0f : __fmaf_ru(q_norm[ri][h], k_err, kSubnormalSlack);
                    const float qk_ub = __fmul_ru(q_norm[ri][h], fmaxf(meta.y, meta.z));
                    if (!isfinite(a) || !isfinite(eps_h) || (FAULT == 0 && !(qk_ub < kMaxSafeDotBound))) bad = true;
                    tot_lo = __fadd_rd(tot_lo, fmaxf(__fsub_rd(a, eps_h), 0.0f));
                    tot_hi = __fadd_ru(tot_hi, fmaxf(__fadd_ru(a, eps_h), 0.0f));
                }
            }
            if (g == 0) {
                emit_packed_bound(r, b, NB, __fmul_rd(tot_lo, kInvSqrt128Rd), __fmul_ru(tot_hi, kInvSqrt128Ru), bad, PACKED, ROW_NF);
            }
        }
    }
}


// Multi-row Pass-1 scorer (1 thread = 1 block, 256 blocks/CTA): zero shuffles, uniform SMEM broadcast, 160 B/block.
template <int R, int HI, bool PAGED>
__device__ __forceinline__ void scores_int8_tile_body(const __nv_bfloat16* IQ, const void* POOLED, const int* POS0,
                                                      uint32_t* PACKED, int* ROW_NF, int NB, int RATIO,
                                                      int TOP, int rows, const Pg& pg) {
    __shared__ float4 qs[R][HI][kDi / 4];
    __shared__ float q_norm[R][HI];
    __shared__ int q_bad[R];

    const int r0 = blockIdx.x * R;
    const int b = blockIdx.y * 256 + threadIdx.x;
    const int pos0 = POS0[0];
    const int last = min(r0 + R, rows) - 1;
    const int cmax = (pos0 + last + 1) / RATIO;
    if (cmax <= TOP || blockIdx.y * 256 >= cmax) return;

    if (threadIdx.x < R) q_bad[threadIdx.x] = 0;
    __syncthreads();

    for (int e = threadIdx.x; e < R * HI * (kDi / 4); e += blockDim.x) {
        const int ri = e / (HI * (kDi / 4));
        const int rem = e % (HI * (kDi / 4));
        const int r = min(r0 + ri, rows - 1);
        const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
            IQ + (static_cast<long long>(r) * HI * kDi + rem * 4));
        const float2 a = __bfloat1622float2(src[0]);
        const float2 c = __bfloat1622float2(src[1]);
        if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(c.x) || !isfinite(c.y)) atomicOr(&q_bad[ri], 1);
        reinterpret_cast<float4*>(qs)[e] = make_float4(a.x, a.y, c.x, c.y);
    }
    __syncthreads();

    if (threadIdx.x < R * HI) {
        const int ri = threadIdx.x / HI;
        const int h = threadIdx.x % HI;
        q_norm[ri][h] = q_bad[ri] ? INFINITY : head_l2_norm_ru(qs[ri][h]);
    }
    __syncthreads();
    if (b >= cmax) return;

    const QsaInt8Block* blk = block_ptr_const(POOLED, b, PAGED, pg, RATIO);
    float acc[R][HI];
#pragma unroll
    for (int ri = 0; ri < R; ++ri)
#pragma unroll
        for (int h = 0; h < HI; ++h) acc[ri][h] = 0.0f;

    const uint4 sc_raw = __ldg(reinterpret_cast<const uint4*>(blk->scales));
    const __half* sc_h = reinterpret_cast<const __half*>(&sc_raw);
    const float4 meta = __ldg(reinterpret_cast<const float4*>(&blk->err_l2));

#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        const uint4 raw_c = __ldg(reinterpret_cast<const uint4*>(blk->codes + g * kGroup));
        const float sg = __half2float(sc_h[g]);
        const uint32_t words[4] = {raw_c.x, raw_c.y, raw_c.z, raw_c.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u = words[w];
            const float k0 = sg * static_cast<float>(static_cast<int8_t>(u & 0xffu));
            const float k1 = sg * static_cast<float>(static_cast<int8_t>((u >> 8) & 0xffu));
            const float k2 = sg * static_cast<float>(static_cast<int8_t>((u >> 16) & 0xffu));
            const float k3 = sg * static_cast<float>(static_cast<int8_t>((u >> 24) & 0xffu));
            const int elem4 = g * 4 + w;
#pragma unroll
            for (int ri = 0; ri < R; ++ri) {
#pragma unroll
                for (int h = 0; h < HI; ++h) {
                    const float4 q4 = qs[ri][h][elem4];
                    float a = acc[ri][h];
                    a = __fmaf_rn(k0, q4.x, a);
                    a = __fmaf_rn(k1, q4.y, a);
                    a = __fmaf_rn(k2, q4.z, a);
                    a = __fmaf_rn(k3, q4.w, a);
                    acc[ri][h] = a;
                }
            }
        }
    }

    const float k_err = __fmaf_ru(kDotRoundCoeffTile, __fadd_ru(meta.y, meta.z), meta.x);
#pragma unroll
    for (int ri = 0; ri < R; ++ri) {
        const int r = r0 + ri;
        if (r >= rows) break;
        const int complete = (pos0 + r + 1) / RATIO;
        if (complete <= TOP || b >= complete) continue;
        float tot_lo = 0.0f, tot_hi = 0.0f;
        bool bad = (q_bad[ri] != 0) || !isfinite(k_err);
#pragma unroll
        for (int h = 0; h < HI; ++h) {
            const float a = acc[ri][h];
            const float eps_h = __fmaf_ru(q_norm[ri][h], k_err, kSubnormalSlack);
            const float qk_ub = __fmul_ru(q_norm[ri][h], fmaxf(meta.y, meta.z));
            if (!isfinite(a) || !isfinite(eps_h) || !(qk_ub < kMaxSafeDotBound)) bad = true;
            tot_lo = __fadd_rd(tot_lo, fmaxf(__fsub_rd(a, eps_h), 0.0f));
            tot_hi = __fadd_ru(tot_hi, fmaxf(__fadd_ru(a, eps_h), 0.0f));
        }
        emit_packed_bound(r, b, NB, __fmul_rd(tot_lo, kInvSqrt128Rd), __fmul_ru(tot_hi, kInvSqrt128Ru), bad, PACKED, ROW_NF);
    }
}

// Generic HI in [1, 8] single-row Pass-1 scorer.
__device__ __forceinline__ void scores_int8_gen_body(const __nv_bfloat16* IQ, const void* POOLED, const int* POS0,
                                                     uint32_t* PACKED, int* ROW_NF, int NB, int HI,
                                                     int RATIO, int TOP, int rows) {
    __shared__ float4 qs[8][kDi / 4];
    __shared__ float q_norm[8];
    __shared__ int q_bad;
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int complete = (POS0[0] + r + 1) / RATIO;
    const int b_base = blockIdx.y * 128;
    if (complete <= TOP || b_base >= complete) return;
    if (threadIdx.x == 0) q_bad = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < HI * (kDi / 4); e += blockDim.x) {
        const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(
            IQ + (static_cast<long long>(r) * HI * kDi + e * 4));
        const float2 a = __bfloat1622float2(src[0]);
        const float2 c = __bfloat1622float2(src[1]);
        if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(c.x) || !isfinite(c.y)) atomicOr(&q_bad, 1);
        reinterpret_cast<float4*>(qs)[e] = make_float4(a.x, a.y, c.x, c.y);
    }
    __syncthreads();
    if (threadIdx.x < HI) {
        const int h = threadIdx.x;
        q_norm[h] = q_bad ? INFINITY : head_l2_norm_ru(qs[h]);
    }
    __syncthreads();
    const int sub = threadIdx.x >> 3;
    const int g = threadIdx.x & 7;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int b = b_base + it * 32 + sub;
        if (b >= complete) continue;
        const QsaInt8Block* blk = reinterpret_cast<const QsaInt8Block*>(POOLED) + b;
        const uint4 raw_c = __ldg(reinterpret_cast<const uint4*>(blk->codes + g * kGroup));
        const float sg = __half2float(__ldg(&blk->scales[g]));
        const float4 meta = __ldg(reinterpret_cast<const float4*>(&blk->err_l2));
        const uint32_t words[4] = {raw_c.x, raw_c.y, raw_c.z, raw_c.w};
        float kh[16];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t u = words[w];
            kh[w * 4 + 0] = sg * static_cast<float>(static_cast<int8_t>(u & 0xffu));
            kh[w * 4 + 1] = sg * static_cast<float>(static_cast<int8_t>((u >> 8) & 0xffu));
            kh[w * 4 + 2] = sg * static_cast<float>(static_cast<int8_t>((u >> 16) & 0xffu));
            kh[w * 4 + 3] = sg * static_cast<float>(static_cast<int8_t>((u >> 24) & 0xffu));
        }
        const float k_err = __fmaf_ru(kDotRoundCoeff, __fadd_ru(meta.y, meta.z), meta.x);
        float tot_lo = 0.0f, tot_hi = 0.0f;
        bool bad = (q_bad != 0) || !isfinite(k_err);
        for (int h = 0; h < HI; ++h) {
            float acc = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float4 q4 = qs[h][g * 4 + w];
                acc = __fmaf_rn(kh[w * 4 + 0], q4.x, acc);
                acc = __fmaf_rn(kh[w * 4 + 1], q4.y, acc);
                acc = __fmaf_rn(kh[w * 4 + 2], q4.z, acc);
                acc = __fmaf_rn(kh[w * 4 + 3], q4.w, acc);
            }
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
            acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
            if (g == 0) {
                const float eps_h = __fmaf_ru(q_norm[h], k_err, kSubnormalSlack);
                const float qk_ub = __fmul_ru(q_norm[h], fmaxf(meta.y, meta.z));
                if (!isfinite(acc) || !isfinite(eps_h) || !(qk_ub < kMaxSafeDotBound)) bad = true;
                tot_lo = __fadd_rd(tot_lo, fmaxf(__fsub_rd(acc, eps_h), 0.0f));
                tot_hi = __fadd_ru(tot_hi, fmaxf(__fadd_ru(acc, eps_h), 0.0f));
            }
        }
        if (g == 0) {
            emit_packed_bound(r, b, NB, __fmul_rd(tot_lo, kInvSqrt128Rd), __fmul_ru(tot_hi, kInvSqrt128Ru), bad, PACKED, ROW_NF);
        }
    }
}

// Pass 2: exact BF16 recompute from IKC + bit-identical fn_qsa_scores reduction on surviving candidates only.
template <bool PAGED>
__device__ __forceinline__ void rescore_int8_body(const __nv_bfloat16* IQ, const __nv_bfloat16* IKC,
                                                  const float* W, const float* INV, float eps,
                                                  const int* CAND_IDS, const int* CAND_N, float* CAND_SC,
                                                  int NB, int HI, int HALF, int RATIO, int r0,
                                                  const int* rope3, int rope_n, int rope_delta, const Pg& pg) {
    __shared__ float scratch[32];
    __shared__ float xs[kDi];
    __shared__ float kb_s[kDi];
    __shared__ float qs[8][kDi];
    __shared__ float head_relu[8];

    const int sl = blockIdx.x;
    const int r = r0 + sl;
    const int n_cand = CAND_N[sl];
    if (n_cand <= 0) return;

    for (int e = threadIdx.x; e < HI * kDi; e += blockDim.x) {
        qs[e / kDi][e % kDi] = bf(IQ[static_cast<long long>(r) * HI * kDi + e]);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float scale = __fsqrt_rn(static_cast<float>(kDi));
    const int* row_cand = CAND_IDS + static_cast<long long>(sl) * NB;
    float* row_out = CAND_SC + static_cast<long long>(sl) * NB;

    for (int idx = blockIdx.y; idx < n_cand; idx += gridDim.y) {
        const int b = row_cand[idx];
        const float kd = compute_pooled_bf16<PAGED>(IKC, b, W, INV, eps, HALF, RATIO, rope3, rope_n, rope_delta, pg, xs, scratch);
        kb_s[threadIdx.x] = kd;
        __syncthreads();

        for (int h = warp; h < HI; h += 4) {
            float part = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                part = __fmaf_rn(kb_s[4 * lane + e], qs[h][4 * lane + e], part);
            }
            const float sum = warp_sum(part);
            if (lane == 0) head_relu[h] = fmaxf(sum, 0.0f);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0.0f;
            for (int h = 0; h < HI; ++h) total = __fadd_rn(total, head_relu[h]);
            row_out[idx] = __fdiv_rn(total, scale);
        }
        __syncthreads();
    }
}

}  // namespace fn_qsa_i8
