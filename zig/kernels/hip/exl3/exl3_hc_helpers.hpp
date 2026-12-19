#pragma once

// Shared padded WMMA helpers, fast hardware sigmoid/silu, and packed bf16/f16 converters for 2-WG/CU HC kernels.

#include "exl3/exl3_m24_common.hpp"

namespace {

using namespace tf::exl3;

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef short i16x8 __attribute__((ext_vector_type(8)));

constexpr int kHcMaxGroup = 4;
constexpr int kHcBand = 4;

// hc_down_gates: 64x128x32 double-buffered (M<4K, 32 KiB) and 64x256x32 single-buffered (M>=4K, 26.25 KiB, 1x h read).
constexpr int kHcDownBM = 64;
constexpr int kHcDownBN = 128;
constexpr int kHcDownWideBN = 256;
constexpr int kHcDownBK = 32;
constexpr int kHcDownLd = kHcDownBK + 8;  // 40 halves = 80B (bank-conflict-free)
constexpr int kHcDownTM = 2;
constexpr int kHcDownTN = 2;
constexpr int kHcDownWideTN = 4;
constexpr int kHcDownMaxInj = 8;

// hc_up_mix_rot: 64x128x32 double-buffered WMMA (30.7 KiB -> 2 WGs/CU, 16 waves/CU hiding h DRAM latency).
constexpr int kHcUpBM = 64;
constexpr int kHcUpBN = 128;
constexpr int kHcUpBK = 32;
constexpr int kHcUpLd = kHcUpBK + 8;      // 40 halves = 80B (bank-conflict-free)
constexpr int kHcUpTM = 2;
constexpr int kHcUpTN = 2;
constexpr int kHcHLd = kHcUpBN + 8;       // 136 halves = 272B
constexpr int kHcEpiRows = 16;
constexpr int kHcLde = 128 + 4;

struct Exl3HcDownArgs {
    const void* h;         // [M, S * H] bf16/fp16 (raw streams when part_sq != nullptr, else normed x)
    const float* part_sq;  // [M, S, nb_h] fp32 partial sum-of-squares, or nullptr if already normed
    const float* scale;    // [S * H] fp32 RMS scale (used when part_sq != nullptr)
    float* rinv_out;       // [M, S] fp32 optional rinv output (written by blockIdx.x == 0)
    const uint16_t* w;     // [N, S * H] f16 or bf16 weights, N = low + (inject ? streams : 0)
    void* act;             // [M, low] bf16/fp16
    void* inject;          // [M, streams] bf16/fp16, or nullptr
    int kind;              // 1: fp16, 2: bf16
    int M;
    int streams;
    int hidden;
    int low;
    int nb_h;
    float eps;
    int m0;
    int m_count;
    int h_row_stride;
    int h_stream_stride;
};

struct Exl3HcUpMixRotArgs {
    const void* act;             // [M, L] bf16/fp16
    const uint16_t* w_up;        // [S * H, L] f16 or bf16 weights
    const void* h;               // [M, S * H] bf16/fp16 (raw streams when rinv != nullptr, else normed x)
    const float* rinv;           // [M, S] fp32, or nullptr if h is already normed x
    const float* scale;          // [S * H] fp32 (used when rinv != nullptr)
    void* mixed_out;             // [M, H] bf16/fp16 optional (nullptr skips writing mixed)
    const __half* suh[kHcMaxGroup];
    __half* xh[kHcMaxGroup];
    int rot_count;               // 0..4
    int kind;                    // 1: fp16, 2: bf16
    int M;
    int streams;
    int hidden;
    int low;
    int m0;
    int m_count;
    int h_row_stride;
    int h_stream_stride;
};

struct Exl3HcUpMixRotFp8Args {
    const void* act;
    const uint16_t* w_up;
    const void* h;
    const float* rinv;
    const float* scale;
    void* mixed_out;
    const __half* suh[kHcMaxGroup];
    uint8_t* xh_fp8[kHcMaxGroup];
    float* xa_blk[kHcMaxGroup];  // [hidden / 128, M] per-128-K block scales
    int rot_count;
    int kind;
    int M;
    int streams;
    int hidden;
    int low;
    int m0;
    int m_count;
    int h_row_stride;
    int h_stream_stride;
};

struct Exl3PlainWmmaArgs {
    const void* x;       // [M, K] bf16/fp16
    const uint16_t* w1;  // [n1, K] f16 weights
    const uint16_t* w2;  // [n2, K] f16 weights, or nullptr
    void* y1;            // [M, n1] f32/fp16/bf16
    void* y2;            // [M, n2] f32/fp16/bf16, or nullptr
    int x_kind;          // 1: fp16, 2: bf16
    int y_kind;          // 0: f32, 1: fp16, 2: bf16
    int M;
    int K;
    int n1;
    int n2;
    int m0;
    int m_count;
};

// LDS-only workgroup barrier (orders LDS without invalidating L0 cache, matching tiles/wmma12_step.hpp).
__device__ __forceinline__ void hc_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void hc_band_tile(int& bx, int& by) {
    const int cols = gridDim.x, rows = gridDim.y;
    const int b = static_cast<int>(blockIdx.y) * cols + static_cast<int>(blockIdx.x);
    const int first = (b / (kHcBand * cols)) * kHcBand;
    const int in_band = b - first * cols;
    const int height = min(kHcBand, rows - first);
    by = first + (in_band % height);
    bx = in_band / height;
}

__device__ __forceinline__ float unpack_bf16(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

__device__ __forceinline__ float unpack_f16(uint16_t b) { return __half2float(*reinterpret_cast<const __half*>(&b)); }

// Fast hardware v_exp_f32 sigmoid/silu (22-bit precision >> bf16 7-bit; 1 instruction vs 300-inst __ocml_exp_f32).
__device__ __forceinline__ float fast_sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

__device__ __forceinline__ float fast_silu(float x) { return x * fast_sigmoid(x); }

// Bit-exact v_rcp_f32 helpers: wave-ballot tie guard falls back to IEEE 1/d whenever +-1 ULP can cross a rounding tie.
constexpr float kHcRcpSafeTop = 0x1p120f;
constexpr float kHcRcpF16MinNorm = 0x1p-14f;

__device__ __forceinline__ uint32_t hc_rcp_tie_bf16(float r) { return (__float_as_uint(r) - 0x7FFFu) & 0xFFFFu; }

__device__ __forceinline__ uint32_t hc_rcp_tie_f16(float r) { return (__float_as_uint(r) - 0x0FFFu) & 0x1FFFu; }

__device__ __forceinline__ uint32_t hc_ballot32(bool pred) {
#if TF_WAVE == 32
    return __builtin_amdgcn_ballot_w32(pred);
#else
    return tf::subwave_ballot(pred);
#endif
}

__device__ __forceinline__ void hc_sigmoid8_bf16_exact(const float (&x)[8], float (&out)[8]) {
    float d[8], r[8];
    uint32_t min_tie = 0xFFFFu;
    float dsum = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        d[e] = 1.f + __expf(-x[e]);
        r[e] = __builtin_amdgcn_rcpf(d[e]);
        const uint32_t td = hc_rcp_tie_bf16(r[e]);
        min_tie = td < min_tie ? td : min_tie;
        dsum += d[e];
    }
    if (hc_ballot32(min_tie < 3u || !(dsum < kHcRcpSafeTop))) {
#pragma unroll
        for (int e = 0; e < 8; ++e) r[e] = 1.f / d[e];
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) out[e] = r[e];
}

__device__ __forceinline__ void hc_sigmoid8_f16_exact(const float (&x)[8], float (&out)[8]) {
    float d[8], r[8];
    uint32_t min_tie = 0xFFFFu;
    bool sub = false;
    float dsum = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        d[e] = 1.f + __expf(-x[e]);
        r[e] = __builtin_amdgcn_rcpf(d[e]);
        const uint32_t td = hc_rcp_tie_f16(r[e]);
        min_tie = td < min_tie ? td : min_tie;
        sub |= (r[e] < kHcRcpF16MinNorm);
        dsum += d[e];
    }
    if (hc_ballot32(min_tie < 3u || sub || !(dsum < kHcRcpSafeTop))) {
#pragma unroll
        for (int e = 0; e < 8; ++e) r[e] = 1.f / d[e];
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) out[e] = r[e];
}

__device__ __forceinline__ void hc_silu8_bf16_exact(const float (&x)[8], float (&out)[8]) {
    float d[8], p[8];
    uint32_t min_tie = 0xFFFFu;
    float dsum = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        d[e] = 1.f + __expf(-x[e]);
        p[e] = x[e] * __builtin_amdgcn_rcpf(d[e]);
        const uint32_t td = (__float_as_uint(p[e]) - 0x7FFEu) & 0xFFFFu;
        min_tie = td < min_tie ? td : min_tie;
        dsum += d[e];
    }
    if (hc_ballot32(min_tie < 5u || !(dsum < kHcRcpSafeTop))) {
#pragma unroll
        for (int e = 0; e < 8; ++e) p[e] = x[e] * (1.f / d[e]);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) out[e] = p[e];
}

__device__ __forceinline__ void hc_silu8_f16_exact(const float (&x)[8], float (&out)[8]) {
    float d[8], p[8];
    uint32_t min_tie = 0xFFFFu;
    bool sub = false;
    float dsum = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        d[e] = 1.f + __expf(-x[e]);
        p[e] = x[e] * __builtin_amdgcn_rcpf(d[e]);
        const uint32_t td = (__float_as_uint(p[e]) - 0x0FFEu) & 0x1FFFu;
        min_tie = td < min_tie ? td : min_tie;
        sub |= (p[e] != 0.f && fabsf(p[e]) < kHcRcpF16MinNorm);
        dsum += d[e];
    }
    if (hc_ballot32(min_tie < 5u || sub || !(dsum < kHcRcpSafeTop))) {
#pragma unroll
        for (int e = 0; e < 8; ++e) p[e] = x[e] * (1.f / d[e]);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) out[e] = p[e];
}

// gfx12 hardware 8x8 transpose load of 16-bit elements across each 8-lane group (zero LDS transpose).
__device__ __forceinline__ u32x4 hc_load_tr_b128(const uint16_t* p) {
#if TF_DEVICE_WMMA_GFX12
    auto* gp = (__attribute__((address_space(1))) i16x8*)(uintptr_t)p;
    return __builtin_bit_cast(u32x4, __builtin_amdgcn_global_load_tr_b128_v8i16(gp));
#else
    (void)p;
    return u32x4{0, 0, 0, 0};
#endif
}

// Bit-exact fast 128-point FWHT using 1-cycle DPP (xor 1,2), ds_swizzle (xor 4,8), and v_permlanex16 (xor 16).
__device__ __forceinline__ void fwht128_fast(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float o = __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v[j]), 0xb1, 0xf, 0xf, true));
        v[j] = (lane & 1) ? o - v[j] : v[j] + o;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float o = __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v[j]), 0x4e, 0xf, 0xf, true));
        v[j] = (lane & 2) ? o - v[j] : v[j] + o;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float o = __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v[j]), 0x101f));
        v[j] = (lane & 4) ? o - v[j] : v[j] + o;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float o = __uint_as_float(__builtin_amdgcn_ds_swizzle(__float_as_uint(v[j]), 0x201f));
        v[j] = (lane & 8) ? o - v[j] : v[j] + o;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#if TF_DEVICE_WMMA_GFX12
        const uint32_t u = __float_as_uint(v[j]);
        const float o = __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
#else
        const float o = __shfl_xor(v[j], 16, 32);
#endif
        v[j] = (lane & 16) ? o - v[j] : v[j] + o;
    }
}

// Fast branchless RNE bf16 pack (exact for all finite values).
__device__ __forceinline__ uint32_t bf16_rne(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float bf16_round_fast(float v) {
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack2_f16(float a, float b) {
    const __half2 h2 = __float22half2_rn(float2{a, b});
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t pack2_bf16(float a, float b) { return bf16_rne(a) | (bf16_rne(b) << 16); }

// Branchless packed convert (runs AFTER WMMA has hidden fetch latency; bf16 fast-path preserves exact bf16 rounding).
template <bool F16W>
__device__ __forceinline__ u32x4 cvt_raw8_to_w(u32x4 raw, int kind, float rv, f32x4 s0, f32x4 s1, bool do_norm) {
    constexpr int kTarget = F16W ? 1 : 2;
    if (!do_norm && kind == kTarget) return raw;
    u32x4 out;
    const float sc[8] = {s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]};
    if (kind == 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = raw[k];
            float a = __uint_as_float(w << 16);
            float b = __uint_as_float(w & 0xFFFF0000u);
            if (do_norm) {
                a = bf16_round_fast((a * rv) * sc[2 * k]);
                b = bf16_round_fast((b * rv) * sc[2 * k + 1]);
            }
            out[k] = F16W ? pack2_f16(a, b) : pack2_bf16(a, b);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = raw[k];
            const __half2 h2 = *reinterpret_cast<const __half2*>(&w);
            float a = __low2float(h2);
            float b = __high2float(h2);
            if (do_norm) {
                a = rounded((a * rv) * sc[2 * k], 1);
                b = rounded((b * rv) * sc[2 * k + 1], 1);
            }
            out[k] = F16W ? pack2_f16(a, b) : pack2_bf16(a, b);
        }
    }
    return out;
}

__device__ __forceinline__ u32x4 cvt_raw8_norm_kind(u32x4 raw, int kind, float rv, f32x4 s0, f32x4 s1, bool do_norm) {
    if (!do_norm) return raw;
    u32x4 out;
    const float sc[8] = {s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]};
    if (kind == 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = raw[k];
            const float a = (__uint_as_float(w << 16) * rv) * sc[2 * k];
            const float b = (__uint_as_float(w & 0xFFFF0000u) * rv) * sc[2 * k + 1];
            out[k] = pack2_bf16(a, b);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = raw[k];
            const __half2 h2 = *reinterpret_cast<const __half2*>(&w);
            const float a = (__low2float(h2) * rv) * sc[2 * k];
            const float b = (__high2float(h2) * rv) * sc[2 * k + 1];
            out[k] = pack2_f16(a, b);
        }
    }
    return out;
}

__device__ __forceinline__ float compute_rinv(const float* part_sq, long long row, int s, int streams,
                                              int nb_h, int hidden, float eps) {
    const long long base = (row * streams + s) * nb_h;
    float sum = 0.f;
    for (int b = 0; b < nb_h; ++b) sum += part_sq[base + b];
    return rsqrtf(sum / static_cast<float>(hidden) + eps);
}

// TMxTN padded BK=32 WMMA step for hc_down_gates and hc_full (+ optional TMx1 inject on wave column wc == 0).
template <bool F16W, int TN, int TM = kHcDownTM>
__device__ __forceinline__ void mma_pad32_down_step(const uint16_t* xs, const uint16_t* ws, const uint16_t* ws_inj,
                                                    int wr, int wc, int lane, bool do_inj, int streams,
                                                    f32x8 acc[TM][TN], f32x8 inj_acc[TM]) {
    const int arow = wr * (16 * TM) + (lane & 15);
    const int bcol = wc * (16 * TN) + (lane & 15);
    const int irow = min(lane & 15, streams - 1);
    const int kh = 8 * (lane >> 4);
#if TF_DEVICE_WMMA_GFX12
#pragma unroll
    for (int kk = 0; kk < kHcDownBK; kk += 16) {
        if constexpr (F16W) {
            f16x8 av[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) av[i] = *reinterpret_cast<const f16x8*>(xs + (arow + 16 * i) * kHcDownLd + kk + kh);
            f16x8 bv[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j)
                bv[j] = *reinterpret_cast<const f16x8*>(ws + (bcol + 16 * j) * kHcDownLd + kk + kh);
#pragma unroll
            for (int j = 0; j < TN; ++j)
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[i], bv[j], acc[i][j]);
            if (do_inj && wc == 0) {
                const f16x8 bi = *reinterpret_cast<const f16x8*>(ws_inj + irow * kHcDownLd + kk + kh);
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    inj_acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[i], bi, inj_acc[i]);
            }
        } else {
            bf16x8 av[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) av[i] = *reinterpret_cast<const bf16x8*>(xs + (arow + 16 * i) * kHcDownLd + kk + kh);
            bf16x8 bv[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j)
                bv[j] = *reinterpret_cast<const bf16x8*>(ws + (bcol + 16 * j) * kHcDownLd + kk + kh);
#pragma unroll
            for (int j = 0; j < TN; ++j)
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av[i], bv[j], acc[i][j]);
            if (do_inj && wc == 0) {
                const bf16x8 bi = *reinterpret_cast<const bf16x8*>(ws_inj + irow * kHcDownLd + kk + kh);
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    inj_acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av[i], bi, inj_acc[i]);
            }
        }
    }
#else
    const int h = lane >> 4, c16 = lane & 15;
    for (int kk = 0; kk < kHcDownBK; kk += 16) {
        for (int i = 0; i < TM; ++i) {
            for (int j = 0; j < TN; ++j) {
                float o[8] = {acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                              acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]};
                const int bbase = (wc * (16 * TN) + 16 * j + c16) * kHcDownLd + kk;
                for (int k = 0; k < 16; ++k) {
                    const float bv = F16W ? unpack_f16(ws[bbase + k]) : unpack_bf16(ws[bbase + k]);
                    for (int e = 0; e < 8; ++e) {
                        const uint16_t ra = xs[(wr * (16 * TM) + 16 * i + 8 * h + e) * kHcDownLd + kk + k];
                        o[e] += (F16W ? unpack_f16(ra) : unpack_bf16(ra)) * bv;
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                acc[i][j] = f32x8{o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]};
            }
            if (do_inj && wc == 0) {
                float o[8] = {inj_acc[i][0], inj_acc[i][1], inj_acc[i][2], inj_acc[i][3],
                              inj_acc[i][4], inj_acc[i][5], inj_acc[i][6], inj_acc[i][7]};
                const int bbase = irow * kHcDownLd + kk;
                for (int k = 0; k < 16; ++k) {
                    const float bv = F16W ? unpack_f16(ws_inj[bbase + k]) : unpack_bf16(ws_inj[bbase + k]);
                    for (int e = 0; e < 8; ++e) {
                        const uint16_t ra = xs[(wr * (16 * TM) + 16 * i + 8 * h + e) * kHcDownLd + kk + k];
                        o[e] += (F16W ? unpack_f16(ra) : unpack_bf16(ra)) * bv;
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                inj_acc[i] = f32x8{o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]};
            }
        }
    }
#endif
}

// Register-reused TMxTN WMMA step reading A from LDS with stride ActLd at column offset k0 and B from padded ws.
template <bool F16W, int TM = kHcUpTM, int TN = kHcUpTN, int ActLd = kHcUpLd>
__device__ __forceinline__ void mma_pad32_up_step(const uint16_t* xs, const uint16_t* ws, int wr, int wc,
                                                  int lane, f32x8 acc[TM][TN], int k0 = 0) {
    const int arow = wr * (16 * TM) + (lane & 15);
    const int bcol = wc * (16 * TN) + (lane & 15);
    const int kh = 8 * (lane >> 4);
#if TF_DEVICE_WMMA_GFX12
#pragma unroll
    for (int kk = 0; kk < kHcUpBK; kk += 16) {
        if constexpr (F16W) {
            f16x8 av[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) av[i] = *reinterpret_cast<const f16x8*>(xs + (arow + 16 * i) * ActLd + k0 + kk + kh);
            f16x8 bv[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) bv[j] = *reinterpret_cast<const f16x8*>(ws + (bcol + 16 * j) * kHcUpLd + kk + kh);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[i], bv[j], acc[i][j]);
        } else {
            bf16x8 av[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) av[i] = *reinterpret_cast<const bf16x8*>(xs + (arow + 16 * i) * ActLd + k0 + kk + kh);
            bf16x8 bv[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) bv[j] = *reinterpret_cast<const bf16x8*>(ws + (bcol + 16 * j) * kHcUpLd + kk + kh);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av[i], bv[j], acc[i][j]);
        }
    }
#else
    const int h = lane >> 4, c16 = lane & 15;
    for (int kk = 0; kk < kHcUpBK; kk += 16) {
        for (int i = 0; i < TM; ++i) {
            for (int j = 0; j < TN; ++j) {
                float o[8] = {acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                              acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]};
                const int bbase = (wc * (16 * TN) + 16 * j + c16) * kHcUpLd + kk;
                for (int k = 0; k < 16; ++k) {
                    const float bv = F16W ? unpack_f16(ws[bbase + k]) : unpack_bf16(ws[bbase + k]);
                    for (int e = 0; e < 8; ++e) {
                        const uint16_t raw_a = xs[(wr * (16 * TM) + 16 * i + 8 * h + e) * ActLd + k0 + kk + k];
                        o[e] += (F16W ? unpack_f16(raw_a) : unpack_bf16(raw_a)) * bv;
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                acc[i][j] = f32x8{o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]};
            }
        }
    }
#endif
}

}  // namespace
