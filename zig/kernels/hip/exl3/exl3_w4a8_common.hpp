#pragma once

// Shared EXL3 W4A8 INT8 WMMA helpers for gfx1201: u24 mul1->uint8 decode, BK=32 XOR-swizzled LDS, per-row quant.

#include "exl3/exl3_common.hpp"

namespace tf {
namespace exl3 {

typedef int i32x2 __attribute__((ext_vector_type(2)));
typedef int i32x8 __attribute__((ext_vector_type(8)));

// Exact EXL3 mul1 codebook constants: w_fp16 = kMul1Scale * (1024 + bytesum) + kMul1Bias. Quantizing bytesum in [0..1020] to uint8 q = (bytesum + 2) >> 2 in [0..255] gives w ~= kW8Scale * q + kW8Bias.
constexpr float kMul1Scale = 0.00676727294921875f;  // fp16 0x1eee
constexpr float kMul1Bias = -10.3828125f;           // fp16 0xc931
constexpr float kW8Scale = 4.0f * kMul1Scale;       // 0.027069091796875f
constexpr float kW8Bias = 1024.0f * kMul1Scale + kMul1Bias - 0.5f * kMul1Scale;   // -3.4565086364746094f (zero mean bias)

// Exact 32-bit low product w * 0x83DCD12Du for 16-bit w using two full-rate v_mul_u32_u24 + v_lshl_add_u32.
__device__ __forceinline__ uint32_t mul1_u24(uint32_t w) {
    uint32_t lo = __umul24(w, 0x00DCD12Du);
    asm volatile("" : "+v"(lo));
    uint32_t hi = __umul24(w, 0x83u);
    asm volatile("" : "+v"(hi));
    return lo + (hi << 24);
}

// Exact low32 of u.hi16 * 0x83DCD12Du: pk_mul_lo_u16 gives (w*0x83DC)<<16, mad_u32_u16 adds w*0xD12D.
__device__ __forceinline__ uint32_t mul1_hi16(uint32_t u) {
    uint32_t x, p;
    asm("v_pk_mul_lo_u16 %0, %1, %2" : "=v"(x) : "v"(u), "s"(0x83DC0000u));
    asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(p) : "v"(u), "s"(0xD12Du), "v"(x));
    return p;
}

// Two consecutive mul1 weights (u.hi16, then D bits later): halves hold bytesum + 2, so q = half >> 2 in [0..255].
template <int D>
__device__ __forceinline__ uint32_t decode_pair_s(uint32_t u) {
    const uint32_t s0 = __builtin_amdgcn_sad_u8(mul1_hi16(u), 0u, 0x00020002u);
    return __builtin_amdgcn_sad_hi_u8(mul1_hi16(u << D), 0u, s0);
}

// Two consecutive mul1 weights quantized to uint8 [0..255]: q = (bytesum + 2) >> 2, packed in bytes 0..1.
template <int D>
__device__ __forceinline__ uint32_t decode_pair_u8(uint32_t u) {
    const uint32_t w0 = u >> 16;
    const uint32_t w1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const uint32_t q0 = __builtin_amdgcn_sad_u8(mul1_u24(w0), 0u, 2u) >> 2;
    const uint32_t q1 = __builtin_amdgcn_sad_u8(mul1_u24(w1), 0u, 2u) >> 2;
    return q0 | (q1 << 8);
}

// Packs two decode_pair_s results into 4 uint8 weights q = (bytesum + 2) >> 2.
__device__ __forceinline__ int pack_pair_s(uint32_t s0, uint32_t s1) {
    return static_cast<int>(__builtin_amdgcn_perm(s1 >> 2, s0 >> 2, 0x06040200u));
}

template <int D>
__device__ __forceinline__ uint32_t decode_pair_u8_perm(uint32_t u, uint32_t k_lo, uint32_t k_hi) {
    const uint32_t w0 = u >> 16;
    const uint32_t w1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    uint32_t lo0 = __umul24(w0, k_lo); asm volatile("" : "+v"(lo0));
    uint32_t hi0 = __umul24(w0, k_hi); asm volatile("" : "+v"(hi0));
    const uint32_t q0 = __builtin_amdgcn_sad_u8(lo0 + (hi0 << 24), 0u, 2u) >> 2;
    uint32_t lo1 = __umul24(w1, k_lo); asm volatile("" : "+v"(lo1));
    uint32_t hi1 = __umul24(w1, k_hi); asm volatile("" : "+v"(hi1));
    const uint32_t q1 = __builtin_amdgcn_sad_u8(lo1 + (hi1 << 24), 0u, 2u) >> 2;
    return __builtin_amdgcn_perm(q1, q0, 0x0c0c0400u);
}

// Decodes lane l's 8 uint8 weights of tile `tw` (col = l & 15, rows 8*(l>>4)+0..7) directly into a gfx12 i32x2 B-frag.
template <int K2>
__device__ __forceinline__ i32x2 decode_tile_b_u8(const uint32_t* tw, const CompactWin<K2>& w) {
    constexpr int TW = CompactWin<K2>::TW;
    constexpr int RING = CompactWin<K2>::RING;
    constexpr int D = CompactWin<K2>::D;
    uint32_t p[4];
    if constexpr (K2 == 8) {
        const int hi0 = w.s0 >> 5;
        const uint32_t r0 = tw[hi0 & 31], r1 = tw[(hi0 + 1) & 31], r2 = tw[(hi0 + 2) & 31];
        const uint32_t r3 = tw[(hi0 + 3) & 31], r4 = tw[(hi0 + 4) & 31];
        p[0] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r0, r1, w.sh0));
        p[1] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r1, r2, w.sh0));
        p[2] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r2, r3, w.sh0));
        p[3] = decode_pair_s<D>(__builtin_amdgcn_alignbit(r3, r4, w.sh0));
    } else if constexpr (K2 == 12) {
        const uint32_t k_lo = static_cast<uint32_t>(uniform_i32(0x00DCD12D));
        const uint32_t k_hi = static_cast<uint32_t>(uniform_i32(0x83));
        const int hi0 = w.s0 >> 5;
        const bool hi_half = (w.s0 & 31) >= 16;
        const int sh1 = (w.sh0 + 16) & 31;
        auto wrap48 = [](int x) -> int { return x >= 48 ? x - 48 : x; };
        const uint32_t r0 = tw[hi0], r1 = tw[wrap48(hi0 + 1)], r2 = tw[wrap48(hi0 + 2)], r3 = tw[wrap48(hi0 + 3)];
        p[0] = decode_pair_u8_perm<D>(__builtin_amdgcn_alignbit(r0, r1, w.sh0), k_lo, k_hi);
        p[1] = decode_pair_u8_perm<D>(__builtin_amdgcn_alignbit(hi_half ? r2 : r1, hi_half ? r3 : r2, sh1), k_lo, k_hi);
        const uint32_t r4 = tw[wrap48(hi0 + 4)], r5 = tw[wrap48(hi0 + 5)], r6 = tw[wrap48(hi0 + 6)];
        p[2] = decode_pair_u8_perm<D>(__builtin_amdgcn_alignbit(r3, r4, w.sh0), k_lo, k_hi);
        p[3] = decode_pair_u8_perm<D>(__builtin_amdgcn_alignbit(hi_half ? r5 : r4, hi_half ? r6 : r5, sh1), k_lo, k_hi);
        return i32x2{static_cast<int>(__builtin_amdgcn_perm(p[1], p[0], 0x05040100u)),
                     static_cast<int>(__builtin_amdgcn_perm(p[3], p[2], 0x05040100u))};
    } else if constexpr (K2 == 16) {
        const int hi0 = w.s0 >> 5;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t a0 = tw[(hi0 + 4 * g) & 63], b0 = tw[(hi0 + 4 * g + 1) & 63];
            const uint32_t a1 = tw[(hi0 + 4 * g + 2) & 63], b1 = tw[(hi0 + 4 * g + 3) & 63];
            p[2 * g] = decode_pair_s<D>(__builtin_amdgcn_alignbit(a0, b0, w.sh0));
            p[2 * g + 1] = decode_pair_s<D>(__builtin_amdgcn_alignbit(a1, b1, w.sh0));
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int s = w.s0 + 4 * K2 * q;
            if (s >= RING) s -= RING;
            const int o = s & 31;
            const int hi = s >> 5;
            const int next = hi + 1 == TW ? 0 : hi + 1;
            const int lo = o ? next : hi;
            const int sh = (32 - o) & 31;
            p[q] = decode_pair_s<D>(__builtin_amdgcn_alignbit(tw[hi], tw[lo], sh));
        }
    }
    return i32x2{pack_pair_s(p[0], p[1]), pack_pair_s(p[2], p[3])};
}

// Conflict-free XOR swizzle for BK=32 (32 B/row = 4 x 8B units) int8 LDS.
__device__ __forceinline__ int x8_off32(int r, int u) { return r * 32 + 8 * (u ^ ((r >> 2) & 3)); }

__device__ __forceinline__ u32x4 swap_halves(u32x4 v, bool swap) {
    return swap ? u32x4{v[2], v[3], v[0], v[1]} : v;
}

__device__ __forceinline__ void store_x32_swiz(int8_t* xs, int r, int xc, u32x4 v) {
    const int dst_c = xc ^ ((r >> 3) & 1);
    *reinterpret_cast<u32x4*>(xs + r * 32 + 16 * dst_c) = swap_halves(v, ((r >> 2) & 1) != 0);
}

// Packs 4 quantized ints into 4 int8 bytes and accumulates their integer sum into `qsum`.
__device__ __forceinline__ uint32_t quant4_i8(const float (&s)[4], float inv, int& qsum) {
    const int q0 = __float2int_rn(s[0] * inv);
    const int q1 = __float2int_rn(s[1] * inv);
    const int q2 = __float2int_rn(s[2] * inv);
    const int q3 = __float2int_rn(s[3] * inv);
    qsum += (q0 + q1) + (q2 + q3);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

// Per-row 8-wave fwht128 + int8 quantize helper: single-pass register-cached for K<=4096, 2-pass for K>4096.
__device__ __forceinline__ void rot_quant_row_8w(const void* x, int x_kind, long long x_row_off, const __half* suh,
                                                 long long suh_off, int8_t* xq, long long dst_off, float* x_scale,
                                                 float* x_sum, long long row_idx, int K, int wave, int lane,
                                                 float (&s_max)[8], int (&s_sum)[8]) {
    const int n_kb = K >> 7;
    if (n_kb <= 32) {
        float reg[4][4];
        float wmax = 0.f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kb = wave + 8 * p;
            if (kb < n_kb) {
                const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
                float xv[4], sv[4];
                load4(x, x_kind, x_row_off + col, xv);
                load4_f16(suh, suh_off + col, sv);
                float v[4] = {xv[0] * sv[0], xv[1] * sv[1], xv[2] * sv[2], xv[3] * sv[3]};
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    reg[p][j] = v[j] * kHadScale;
                    wmax = fmaxf(wmax, fabsf(reg[p][j]));
                }
            }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) wmax = fmaxf(wmax, __shfl_xor(wmax, m, 32));
        if (lane == 0) s_max[wave] = wmax;
        lds_barrier();
        float amax = s_max[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) amax = fmaxf(amax, s_max[w]);
        const float scale = amax > 0.f ? (amax * (1.f / 127.f)) : 0.f;
        const float inv = amax > 0.f ? (127.f / amax) : 0.f;
        int qsum = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kb = wave + 8 * p;
            if (kb < n_kb) {
                const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
                *reinterpret_cast<uint32_t*>(xq + dst_off + col) = quant4_i8(reg[p], inv, qsum);
            }
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) qsum += __shfl_xor(qsum, m, 32);
        if (lane == 0) s_sum[wave] = qsum;
        lds_barrier();
        if (wave == 0 && lane == 0) {
            int tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_sum[w];
            x_scale[row_idx] = scale;
            x_sum[row_idx] = scale * static_cast<float>(tot);
        }
        lds_barrier();
    } else {
        float wmax = 0.f;
        for (int kb = wave; kb < n_kb; kb += 8) {
            const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
            float xv[4], sv[4];
            load4(x, x_kind, x_row_off + col, xv);
            load4_f16(suh, suh_off + col, sv);
            float v[4] = {xv[0] * sv[0], xv[1] * sv[1], xv[2] * sv[2], xv[3] * sv[3]};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) wmax = fmaxf(wmax, fabsf(v[j] * kHadScale));
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) wmax = fmaxf(wmax, __shfl_xor(wmax, m, 32));
        if (lane == 0) s_max[wave] = wmax;
        lds_barrier();
        float amax = s_max[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) amax = fmaxf(amax, s_max[w]);
        const float scale = amax > 0.f ? (amax * (1.f / 127.f)) : 0.f;
        const float inv = amax > 0.f ? (127.f / amax) : 0.f;
        int qsum = 0;
        for (int kb = wave; kb < n_kb; kb += 8) {
            const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
            float xv[4], sv[4];
            load4(x, x_kind, x_row_off + col, xv);
            load4_f16(suh, suh_off + col, sv);
            float v[4] = {xv[0] * sv[0], xv[1] * sv[1], xv[2] * sv[2], xv[3] * sv[3]};
            fwht128(v, lane);
            float s[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
            *reinterpret_cast<uint32_t*>(xq + dst_off + col) = quant4_i8(s, inv, qsum);
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) qsum += __shfl_xor(qsum, m, 32);
        if (lane == 0) s_sum[wave] = qsum;
        lds_barrier();
        if (wave == 0 && lane == 0) {
            int tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_sum[w];
            x_scale[row_idx] = scale;
            x_sum[row_idx] = scale * static_cast<float>(tot);
        }
        lds_barrier();
    }
}

// 4-wave per-row 2-pass fallback (used by moe_rot_in for K > 2048).
__device__ __forceinline__ void rot_quant_row_4w(const void* x, int x_kind, long long src, const __half* suh,
                                                 long long e_off, int8_t* xq, long long dst, float* x_scale,
                                                 float* x_sum, long long row_idx, int K, int wave, int lane,
                                                 float (&s_max)[4], int (&s_sum)[4]) {
    const int n_kb = K >> 7;
    float wm = 0.f;
    for (int kb = wave; kb < n_kb; kb += 4) {
        const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
        float xv[4], sv[4];
        load4(x, x_kind, src + col, xv);
        load4_f16(suh, e_off + col, sv);
        float v[4] = {xv[0] * sv[0], xv[1] * sv[1], xv[2] * sv[2], xv[3] * sv[3]};
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) wm = fmaxf(wm, fabsf(v[j] * kHadScale));
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) wm = fmaxf(wm, __shfl_xor(wm, m, 32));
    if (lane == 0) s_max[wave] = wm;
    lds_barrier();
    const float am = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
    const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f, inv = am > 0.f ? (127.f / am) : 0.f;
    int qs = 0;
    for (int kb = wave; kb < n_kb; kb += 4) {
        const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
        float xv[4], sv[4];
        load4(x, x_kind, src + col, xv);
        load4_f16(suh, e_off + col, sv);
        float v[4] = {xv[0] * sv[0], xv[1] * sv[1], xv[2] * sv[2], xv[3] * sv[3]};
        fwht128(v, lane);
        float s4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
        *reinterpret_cast<uint32_t*>(xq + dst + col) = quant4_i8(s4, inv, qs);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) qs += __shfl_xor(qs, m, 32);
    if (lane == 0) s_sum[wave] = qs;
    lds_barrier();
    if (wave == 0 && lane == 0) {
        x_scale[row_idx] = sc;
        x_sum[row_idx] = sc * static_cast<float>((s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]));
    }
    lds_barrier();
}

// Parameterized WMMA adapter (Lane J can drop WmmaFp8 into the exact same BK=32 BM=256 tiling).
struct WmmaI8 {
    using AFrag = i32x2;
    using BFrag = i32x2;
    using Acc = i32x8;

    static __device__ __forceinline__ AFrag load_a32(const int8_t* xs, int row0, int ks, int lane) {
        return *reinterpret_cast<const i32x2*>(xs + x8_off32(row0 + (lane & 15), 2 * ks + (lane >> 4)));
    }

    template <int K2>
    static __device__ __forceinline__ BFrag decode_b(const uint32_t* wt, const CompactWin<K2>& win) {
        return decode_tile_b_u8<K2>(wt, win);
    }

#if TF_DEVICE_WMMA_GFX12
    static __device__ __forceinline__ Acc mma(AFrag a, BFrag b, Acc c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, false, b, c, false);
    }
#endif
};

#if TF_DEVICE_WMMA_GFX12
// Per-row BK=32 WMMA step: 1 B-tile decode amortized across MT=16 A-tiles (dense: 2.56 VALU/WMMA!).
template <class Op, int K2, int MT>
__device__ __forceinline__ void w4a8_step32_tn1(const int8_t* xs, int ks, const uint32_t* wt,
                                                const CompactWin<K2>& win, typename Op::Acc (&dot)[MT], int lane) {
    const auto b0 = Op::template decode_b<K2>(wt, win);
    auto a_cur = Op::load_a32(xs, 0, ks, lane);
#pragma unroll
    for (int i = 0; i + 1 < MT; ++i) {
        const auto a_nxt = Op::load_a32(xs, 16 * (i + 1), ks, lane);
        dot[i] = Op::mma(a_cur, b0, dot[i]);
        a_cur = a_nxt;
    }
    dot[MT - 1] = Op::mma(a_cur, b0, dot[MT - 1]);
}

// Per-row BK=32 WMMA step with block-uniform active M-tile skipping (STEP=2 saves ~30% WMMAs on partial MoE runs).
template <class Op, int K2, int MT, int STEP = 2>
__device__ __forceinline__ void w4a8_step32_tn1_sk(const int8_t* xs, int ks, const uint32_t* wt,
                                                   const CompactWin<K2>& win, typename Op::Acc (&dot)[MT],
                                                   int active_mt, int lane) {
    const auto b0 = Op::template decode_b<K2>(wt, win);
    auto run_n = [&](int base) {
        auto a_cur = Op::load_a32(xs, 16 * base, ks, lane);
#pragma unroll
        for (int j = 0; j + 1 < STEP; ++j) {
            const auto a_nxt = Op::load_a32(xs, 16 * (base + j + 1), ks, lane);
            dot[base + j] = Op::mma(a_cur, b0, dot[base + j]);
            a_cur = a_nxt;
        }
        dot[base + STEP - 1] = Op::mma(a_cur, b0, dot[base + STEP - 1]);
    };
    run_n(0);
#pragma unroll
    for (int b = STEP; b < MT; b += STEP) {
        if (active_mt > b) run_n(b);
    }
}
#endif

constexpr int kW8BM = 256;      // Dense BM=256 (TM=16, TN=1, BK=32): 16 WMMAs/decode, 191 VGPRs!
constexpr int kW8MT = 16;
constexpr int kW8MoeBM = 256;   // MoE BM=256 (16 waves, TM=16, TN=1, BK=32): halves decode VALU & weight loads!
constexpr int kW8MoeMT = 16;
constexpr int kW8EpiRows = 16;
constexpr int kW8LDE = 128 + 4;
constexpr int kW8Band = 4;
constexpr int kW8MaxGroup = 4;
constexpr int kW8RouteSegs = 128;

struct Exl3W4A8RotGroupArgs {
    const void* x; int x_kind;
    const __half* suh[kW8MaxGroup]; int8_t* xq[kW8MaxGroup];
    float* x_scale[kW8MaxGroup]; float* x_sum[kW8MaxGroup];
    int count; int M; int K; int m0;
};

struct Exl3W4A8MoeRotInArgs {
    const void* x; int x_kind;
    const int* items; const int* item_count; const int* members;
    const __half* suh_g; const __half* suh_u;
    int8_t* xg_q; float* xg_scale; float* xg_sum;
    int8_t* xu_q; float* xu_scale; float* xu_sum;
    int K; int x_div; int item_start;
};

struct Exl3W4A8DenseMat {
    const int8_t* xq; const float* x_scale; const float* x_sum;
    const uint32_t* T; long long stride_k; long long stride_nb;
    const __half* svh; void* y; int y_kind; int N;
};

struct Exl3W4A8DenseArgs { Exl3W4A8DenseMat mat; int M; int K; int m0; int m_count; int nb0; };
struct Exl3W4A8DenseGroupArgs { Exl3W4A8DenseMat mats[kW8MaxGroup]; int count; int M; int K; int m0; int m_count; int nb0; };

struct Exl3W4A8MoeGateUpArgs {
    const int8_t* xg_q;
    const float* xg_scale;
    const float* xg_sum;
    const int8_t* xu_q;
    const float* xu_scale;
    const float* xu_sum;
    const uint32_t* tg_base;
    const uint32_t* tu_base;
    const uint64_t* tg_ptrs;
    const uint64_t* tu_ptrs;
    long long stride_e;
    long long stride_k;
    long long stride_nb;
    const int* items;
    const int* item_count;
    const __half* svh_g;
    const __half* svh_u;
    const __half* suh_d;
    void* xd;
    int K;
    int N;
    float limit;
    int act_mode;
    int item_start;
};

struct Exl3W4A8MoeDownArgs {
    const int8_t* xd_q;
    const float* xd_scale;
    const float* xd_sum;
    const uint32_t* td_base;
    const uint64_t* td_ptrs;
    long long stride_e;
    long long stride_k;
    long long stride_nb;
    const int* items;
    const int* item_count;
    const int* members;
    const __half* svh_d;
    void* y;
    int y_kind;
    int K;
    int D;
    int item_start;
};

struct Exl3W4A8MoeGateUpSplitArgs {
    const int8_t* xg_q;
    const float* xg_scale;
    const float* xg_sum;
    const int8_t* xu_q;
    const float* xu_scale;
    const float* xu_sum;
    const uint32_t* tg_base;
    const uint32_t* tu_base;
    const uint64_t* tg_ptrs;
    const uint64_t* tu_ptrs;
    long long stride_e;
    long long stride_k;
    long long stride_nb;
    const int* items;
    const int* item_count;
    const __half* svh_g;
    const __half* svh_u;
    void* g_out;
    void* u_out;
    int K;
    int N;
    int item_start;
};

struct Exl3W4A8MoeSiluRotArgs {
    const void* g_in;
    const void* u_in;
    const int* items;
    const int* item_count;
    const __half* suh_d;
    int8_t* dst_q;
    float* dst_scale;
    float* dst_sum;
    int N;
    float limit;
    int act_mode;
    int item_start;
};

__device__ __forceinline__ void w8_band_tile(int& bx, int& by) {
    const int cols = gridDim.x, rows = gridDim.y;
    const int b = blockIdx.y * cols + blockIdx.x;
    const int first = (b / (kW8Band * cols)) * kW8Band;
    const int in_band = b - first * cols;
    const int height = min(kW8Band, rows - first);
    by = first + (in_band % height);
    bx = in_band / height;
}

// Per-row 256x128 (8 waves, TM=16, TN=1, BK=32 double-buffered) W4A8 core for dense and dense_group.
template <class Op, int K2, typename Epilogue>
__device__ __forceinline__ void w4a8_256x128_core(const int8_t* xq, const float* x_scale, const float* x_sum,
                                                  const uint32_t* t_base, long long stride_k, int row0, int cnt, int K,
                                                  Epilogue&& epilogue) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kW16Words = 8 * TW;
    constexpr int kW32Words = 2 * kW16Words;
    constexpr int kW32Vec4 = kW32Words / 4;

    union StageMem {
        struct {
            int8_t xs[2][kW8BM * 32];
            uint32_t ws[2][kW32Words];
        } k;
        struct {
            float epi[2][kW8EpiRows][kW8LDE];
            float sc[kW8BM];
            float sm[kW8BM];
        } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;

    const int xc = tid & 1;
    const int xr_base = tid >> 1;
    const int r0_s = min(xr_base, cnt - 1), r1_s = min(xr_base + 128, cnt - 1);
    const int8_t* x0_p = xq + static_cast<long long>(row0 + r0_s) * K + xc * 16;
    const int8_t* x1_p = xq + static_cast<long long>(row0 + r1_s) * K + xc * 16;
    const bool w_ok = tid < kW32Vec4;
    const int w_idx = min(tid, kW32Vec4 - 1);
    const int wk_t = w_idx / (2 * TW);
    const int wo_t = (w_idx - wk_t * (2 * TW)) * 4;
    const uint32_t* w_p = t_base + static_cast<long long>(wk_t) * stride_k + wo_t;
    const CompactWin<K2> win(lane);
    const int n_k32 = K >> 5;

    u32x4 rx0, rx1, rw;
    auto fetch_step = [&](int k32) {
        const long long k_off = static_cast<long long>(k32) * 32;
        rx0 = *gl(reinterpret_cast<const u32x4*>(x0_p + k_off));
        rx1 = *gl(reinterpret_cast<const u32x4*>(x1_p + k_off));
        rw = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(
            w_p + static_cast<long long>(k32) * (2 * stride_k))));
    };
    auto stash_step = [&](int buf) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
        store_x32_swiz(sm.k.xs[buf], xr_base, xc, rx0);
        store_x32_swiz(sm.k.xs[buf], xr_base + 128, xc, rx1);
        if constexpr (kW32Vec4 == 256) {
            *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
        } else if (w_ok) {
            *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
        }
    };

    fetch_step(0);
    typename Op::Acc dot[kW8MT];
#pragma unroll
    for (int i = 0; i < kW8MT; ++i) dot[i] = typename Op::Acc{};
    stash_step(0);
    lds_barrier();

    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        fetch_step(k32 + 1);
        w4a8_step32_tn1<Op, K2, kW8MT>(sm.k.xs[0], 0, sm.k.ws[0] + wave * TW, win, dot, lane);
        w4a8_step32_tn1<Op, K2, kW8MT>(sm.k.xs[0], 1, sm.k.ws[0] + kW16Words + wave * TW, win, dot, lane);
        stash_step(1);
        lds_barrier();

        if (k32 + 2 < n_k32) fetch_step(k32 + 2);
        w4a8_step32_tn1<Op, K2, kW8MT>(sm.k.xs[1], 0, sm.k.ws[1] + wave * TW, win, dot, lane);
        w4a8_step32_tn1<Op, K2, kW8MT>(sm.k.xs[1], 1, sm.k.ws[1] + kW16Words + wave * TW, win, dot, lane);
        if (k32 + 2 < n_k32) {
            stash_step(0);
            lds_barrier();
        }
    }
    lds_barrier();

    sm.e.sc[tid] = tid < cnt ? (kW8Scale * x_scale[row0 + tid]) : 0.f;
    sm.e.sm[tid] = tid < cnt ? (kW8Bias * x_sum[row0 + tid]) : 0.f;
    lds_barrier();

    epilogue(dot, sm.e.epi, sm.e.sc, sm.e.sm, wave, lane);
#else
    (void)xq, (void)x_scale, (void)x_sum, (void)t_base, (void)stride_k, (void)row0, (void)cnt, (void)K, (void)epilogue;
    __builtin_trap();
#endif
}

}  // namespace exl3
}  // namespace tf
