// TensorFold TFQ v6 (TFP6, format version 6) — Zero-LUT Pure-ALU Native Signed int8

// Apple Silicon Metal 3.1 + Metal 4 NAX (`mpp::tensor_ops::matmul2d`) Inference Kernels.

//

// Normative Format Invariants (`FORMAT_V6.md`):

//   - ZERO external codebook file: every weight is synthesized in 32-bit integer ALU registers

//     via decorrelated Irwin-Hall n=4 (IH-4) SWAR with 8 prime-root multipliers:

//       TFQ6_M0 = {0x6A09E667, 0xBB67AE85, 0x3C6EF373, 0xA54FF53B} (primes 2, 3, 5, 7)

//       TFQ6_M1 = {0x510E527F, 0x9B05688D, 0x1F83D9AB, 0x5BE0CD19} (primes 11, 13, 17, 19)

//       TFQ6_SEED = 0x9E375A5A, L = 18, ror18_7

//   - All 10 rates (`rate_x2 in 3..12` = 1.5..6.0 bpw) decode directly into exact zero-centered

//     signed `int8_t in [-125, +125]` with ZERO LUT, ZERO overflow, and ZERO `X_sum` bias.

//   - 128x128 super-blocks of 64 independent 16x16 tiles (`8*tc8 + tr8` column-tile-major order).

//   - Orthonormal 1D/2D Sylvester FWHT-128 (`scale = 1 / sqrt(128) = 0.08838834764831845f`).

//   - Supports `FLAG_HAS_SU` (1), `FLAG_HAS_SV` (2), `FLAG_PER_ROWBLK_RATE` (4), `FLAG_A8_HADAMARD` (8).

//   - Metal 4 (`__METAL_VERSION__ >= 400`) uses hardware NAX `int8 x int8 -> int32` `matmul2d`

//     (`8x128x128` for MTP M=2..8, `64x128x128` for Prefill M>=16, `16x128x128` for Batched MoE);

//     Metal 3.1 (`-std=metal3.1`) falls back cleanly to bit-exact `int32` inner products.
#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#if __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;
#endif

#define TFQ6_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint TFQ6_SEED = 0x9E375A5Au;
constant constexpr uint TFQ6_MASK = 0x0003FFFFu;
constant constexpr uint TFQ6_FLAG_HAS_SU          = 1u << 0;
constant constexpr uint TFQ6_FLAG_HAS_SV          = 1u << 1;
constant constexpr uint TFQ6_FLAG_PER_ROWBLK_RATE = 1u << 2;
#define TFQ6_FLAG_A8_HADAMARD (1u << 3)
constant constexpr uint TFQ6_NO_VEC               = 0xFFFFFFFFu;
constant constexpr uint TFQ6_MOE_TILE_BM          = 16u;

constant uint TFQ6_M0[4] = { 0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu };
constant uint TFQ6_M1[4] = { 0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u };

// Canonical 10-rate schedule (`rate_x2 = 3..12` -> 1.5..6.0 bpw) from FORMAT_V6.md §4.1.
constant uint TFQ6_A_MUL[13]    = { 0u, 0u, 0u, 1u, 1u, 1u, 1u, 1u, 2u, 3u, 3u, 3u, 3u };
constant uint TFQ6_B2_MUL[13]   = { 0u, 0u, 0u, 0u, 0u, 12u, 10u, 6u, 10u, 10u, 10u, 4u, 4u };
constant uint TFQ6_BIAS_SWAR[13] = {
    0u, 0u, 0u,
    0x62626262u, // r2=3  (1.5 bpw): bias=98
    0x62626262u, // r2=4  (2.0 bpw): bias=98
    0x5C5C5C5Cu, // r2=5  (2.5 bpw): bias=92
    0x5D5D5D5Du, // r2=6  (3.0 bpw): bias=93
    0x59595959u, // r2=7  (3.5 bpw): bias=89
    0x35353535u, // r2=8  (4.0 bpw): bias=53
    0x03030303u, // r2=9  (4.5 bpw): bias=3
    0x03030303u, // r2=10 (5.0 bpw): bias=3
    0x08080808u, // r2=11 (5.5 bpw): bias=8
    0x08080808u  // r2=12 (6.0 bpw): bias=8
};
constant uint TFQ6_UNIT_U32[13] = {
    0u, 0u, 0u,
    0x3DD1EB85u, // 0.1025f
    0x3DE56042u, // 0.1120f
    0x3DC7AE14u, // 0.0975f
    0x3DD91687u, // 0.1060f
    0x3DCCCCCDu, // 0.1000f
    0x3D54FDF4u, // 0.0520f
    0x3CFDF3B6u, // 0.0310f
    0x3CFDF3B6u, // 0.0310f
    0x3D1374BCu, // 0.0360f
    0x3D16BB99u  // 0.0368f
};

inline float tfq6_unit_f32(uint r2) {
    return as_type<float>(TFQ6_UNIT_U32[r2]);
}

// ============================================================================

// ABI Parameter Structs (verified with comptime @sizeOf in src/tfq6.zig)

// ============================================================================
struct Tfq6Params {
    uint rows;
    uint n;         // padded multiple of 128
    uint k;         // padded multiple of 128
    uint orig_n;    // unpadded output rows (<= n)
    uint orig_k;    // unpadded input cols (<= k)
    uint ldx;       // input row stride in elements (>= orig_k)
    uint ldo;       // output row stride in elements (>= orig_n)
    uint rate_x2;   // 3..12 for uniform; 0 when per-rowblk mixed
    uint has_su;    // 1 if su vector present
    uint has_sv;    // 1 if sv vector present
    uint is_mixed;  // 1 if FLAG_PER_ROWBLK_RATE
    uint add_res;   // 1 = Y += out, 0 = Y = out
    uint n_experts; // 1 for dense, >=1 for batched multi-expert dispatches
    uint row_off;   // offset into sv in half elements
    uint k_off;     // offset into su in half elements
    uint pad0;
};

struct Tfq6RmsNormParams {
    uint  rows;
    uint  k;               // padded multiple of 128
    uint  orig_k;          // unpadded hidden size (<= k)
    uint  ldx;             // input row stride in elements (>= orig_k)
    uint  has_su;          // 1 if su vector present
    uint  has_res;         // 1 = in-place h += delta before RMSNorm
    uint  write_normed;    // 1 = also write BF16 normed output for downstream ops
    uint  round_norm_bf16; // 1 = round RMSNorm output to BF16 before *su + FWHT-128
    uint  k_off;           // offset into su in half elements
    float eps;
};

struct Tfq6ExpertDesc {
    ulong word_off;     // offset in uint32 words within shard weights buffer
    uint  sc_off;       // offset in fp16 halfs within shard scales buffer
    uint  su_off;       // offset in fp16 halfs within shard su_sv buffer (TFQ6_NO_VEC if none)
    uint  sv_off;       // offset in fp16 halfs within shard su_sv buffer (TFQ6_NO_VEC if none)
    uint  rate_x2;      // 3..12 for uniform, 0 for FLAG_PER_ROWBLK_RATE
    uint  flags;        // bit0=has_su, bit1=has_sv, bit2=per_rowblk_rate, bit3=a8_hadamard
    uint  rb_rates_off; // byte offset into shard rowblk_rates buffer
    uint  rb_woffs_off; // element (ulong) offset into shard rowblk_woffs buffer
    uint  pad0;
};

struct Tfq6MoeBucketParams {
    uint rows;
    uint top_k;
    uint n_experts;
    uint tile_bm;
};

struct Tfq6MoeTile {
    uint expert;
    uint off;
    uint nb;
    uint pad0;
};

struct Tfq6MoeParams {
    uint  rows;
    uint  top_k;
    uint  n;         // padded multiple of 128
    uint  k;         // padded multiple of 128
    uint  orig_n;    // unpadded output dim
    uint  orig_k;    // unpadded input dim
    uint  add_res;   // 1 = OUT += sum, 0 = OUT = sum
    float eps;
};

union Tfq6NaxTg16 {
    int8_t sm_b[128 * 128]; // 16 KiB
    float  out[32 * 128];   // 16 KiB (reused after K-loop for inv FWHT-128!)
};

union Tfq6MoeExactSm {
    float a[TFQ6_MOE_TILE_BM * 128u];   // 8 KiB
    float out[TFQ6_MOE_TILE_BM * 128u]; // 8 KiB
};

union Tfq6MoeA8Tg16 {
    int8_t sm_b[128 * 128];                    // 16 KiB
    float  out_gu[2][TFQ6_MOE_TILE_BM * 128u]; // 16 KiB (holds both gate & up in epilogue!)
};

// ============================================================================

// Core Primitives: ror18_7, FWHT-128, Exact FMA/INT32 Dots, Pure-ALU IH-4 SWAR

// ============================================================================
inline uint tfq6_ror18_7(uint x) {
    return insert_bits(x >> 7u, x, 11u, 7u);
}

// Orthonormal length-128 Fast Walsh-Hadamard Transform across one 32-lane simdgroup (4 elems/lane).
inline void tfq6_fwht128_simd4(thread float4& v, ushort lane) {
    TFQ6_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

// Exact int8 x int8 dot-product accumulated in FP32 FMA:

// Max magnitude across one 128-element super-block is 128 * 125 * 127 = 2,032,000 < 2^24 (16,777,216),

// so every partial sum and the reduced 128-element dot are 100% bit-exact identical to int32 (0 ULP vs NAX)!
inline float tfq6_fma8_i8_exact(char4 w0, char4 w1, char4 x0, char4 x1, float acc) {
    acc = fma(float(w0.x), float(x0.x), acc);
    acc = fma(float(w0.y), float(x0.y), acc);
    acc = fma(float(w0.z), float(x0.z), acc);
    acc = fma(float(w0.w), float(x0.w), acc);
    acc = fma(float(w1.x), float(x1.x), acc);
    acc = fma(float(w1.y), float(x1.y), acc);
    acc = fma(float(w1.z), float(x1.z), acc);
    acc = fma(float(w1.w), float(x1.w), acc);
    return acc;
}

// Deterministic FP32 FMA reduction order shared by M=1, M=2..8, M=16, and Batched MoE

// so M=1 and A16 batched rows produce 0 bit diffs (0 ULP).
inline float tfq6_fma8_exact(char4 w0, char4 w1, float4 x0, float4 x1, float acc) {
    acc = fma(float(w0.x), x0.x, acc);
    acc = fma(float(w0.y), x0.y, acc);
    acc = fma(float(w0.z), x0.z, acc);
    acc = fma(float(w0.w), x0.w, acc);
    acc = fma(float(w1.x), x1.x, acc);
    acc = fma(float(w1.y), x1.y, acc);
    acc = fma(float(w1.z), x1.z, acc);
    acc = fma(float(w1.w), x1.w, acc);
    return acc;
}

template <typename T_IN>
inline float4 tfq6_load4_padded(const device T_IN* row_ptr, uint c0, uint orig_k, ushort lane) {
    uint i0 = c0 + uint(lane);
    uint i1 = i0 + 32u;
    uint i2 = i0 + 64u;
    uint i3 = i0 + 96u;
    return float4(
        (i0 < orig_k) ? float(row_ptr[i0]) : 0.0f,
        (i1 < orig_k) ? float(row_ptr[i1]) : 0.0f,
        (i2 < orig_k) ? float(row_ptr[i2]) : 0.0f,
        (i3 < orig_k) ? float(row_ptr[i3]) : 0.0f
    );
}

template <typename T_OUT>
inline void tfq6_store4_padded(device T_OUT* row_ptr, uint r0, uint orig_n, ushort lane, float4 v, uint add_res) {
    uint i0 = r0 + uint(lane);
    uint i1 = i0 + 32u;
    uint i2 = i0 + 64u;
    uint i3 = i0 + 96u;
    if (add_res != 0u) {
        if (i0 < orig_n) row_ptr[i0] = T_OUT(float(row_ptr[i0]) + v.x);
        if (i1 < orig_n) row_ptr[i1] = T_OUT(float(row_ptr[i1]) + v.y);
        if (i2 < orig_n) row_ptr[i2] = T_OUT(float(row_ptr[i2]) + v.z);
        if (i3 < orig_n) row_ptr[i3] = T_OUT(float(row_ptr[i3]) + v.w);
    } else {
        if (i0 < orig_n) row_ptr[i0] = T_OUT(v.x);
        if (i1 < orig_n) row_ptr[i1] = T_OUT(v.y);
        if (i2 < orig_n) row_ptr[i2] = T_OUT(v.z);
        if (i3 < orig_n) row_ptr[i3] = T_OUT(v.w);
    }
}

// Compile-time specialized pure-ALU IH-4 SWAR decoder for fixed rate_x2 (3..12),

// or dynamic uniform-rate decoder when FIXED_RATE == 0u (handles ALL 10 rates & mixed rowblk).
template <uint FIXED_RATE>
inline void tfq6_decode_lane8(const device uint* w, uint r2_dyn, ushort lane, thread char4& w0, thread char4& w1) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    if (FIXED_RATE >= 3u) {
        constexpr uint KS_C    = ((FIXED_RATE & 1u) != 0u) ? 6u : 8u;
        constexpr uint F_BITS  = (FIXED_RATE - 3u) >> 1;
        constexpr uint W_C     = (64u * KS_C) / 32u;
        constexpr uint B0_BASE = 32u - 18u + KS_C;
        constexpr uint WIN_SH  = 64u - (18u + KS_C);
        constexpr uint A_MUL   = (FIXED_RATE == 8u) ? 2u : ((FIXED_RATE >= 9u) ? 3u : 1u);
        constexpr uint B2_MUL  = (FIXED_RATE == 5u) ? 12u
                               : (FIXED_RATE == 7u) ? 6u
                               : (FIXED_RATE >= 11u) ? 4u
                               : (FIXED_RATE >= 6u) ? 10u : 0u;
        constexpr uint BIAS_SWAR = (FIXED_RATE <= 4u) ? 0x62626262u
                                 : (FIXED_RATE == 5u) ? 0x5C5C5C5Cu
                                 : (FIXED_RATE == 6u) ? 0x5D5D5D5Du
                                 : (FIXED_RATE == 7u) ? 0x59595959u
                                 : (FIXED_RATE == 8u) ? 0x35353535u
                                 : (FIXED_RATE <= 10u) ? 0x03030303u : 0x08080808u;

        uint b0   = B0_BASE + (2u * KS_C) * uint(lane);
        uint widx = b0 >> 5;
        uint off  = b0 & 31u;
        uint t0w  = (widx == 0u) ? TFQ6_SEED : w[widx - 1u];
        uint t1w  = w[min(widx, W_C - 1u)];
        uint win  = uint((((ulong(t0w) << 32) | ulong(t1w)) << off) >> WIN_SH);
        uint x0   = (win >> KS_C) & TFQ6_MASK;
        uint x1   = win & TFQ6_MASK;

        uint ph0 = (uint(lane) & 1u) << 1;
        uint A0 = x0 * TFQ6_M0[ph0],      B0 = tfq6_ror18_7(x0) * TFQ6_M1[ph0];
        uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
        uint A1 = x1 * TFQ6_M0[ph0 + 1u], B1 = tfq6_ror18_7(x1) * TFQ6_M1[ph0 + 1u];
        uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);

        uint u0 = (A_MUL == 1u) ? s0 : ((A_MUL == 2u) ? (s0 << 1) : (s0 * A_MUL));
        uint u1 = (A_MUL == 1u) ? s1 : ((A_MUL == 2u) ? (s1 << 1) : (s1 * A_MUL));
        if (F_BITS == 1u) {
            uint fw = w[W_C + (uint(lane) >> 2)] >> ((uint(lane) & 3u) * 2u);
            u0 += (fw & 0x01010101u) * B2_MUL;
            u1 += ((fw >> 1) & 0x01010101u) * B2_MUL;
        } else if (F_BITS == 2u) {
            uint fw = w[W_C + (uint(lane) >> 1)] >> ((uint(lane) & 1u) * 4u);
            u0 += (fw & 0x03030303u) * B2_MUL;
            u1 += ((fw >> 2) & 0x03030303u) * B2_MUL;
        } else if (F_BITS == 3u) {
            uint wi = uint(lane) >> 2, sh = (uint(lane) & 3u) * 2u;
            uint p0 = w[W_C + wi] >> sh, p1 = w[W_C + wi + 8u] >> sh, p2 = w[W_C + wi + 16u] >> sh;
            uint f0 = (p0 & 0x01010101u) | ((p1 & 0x01010101u) << 1) | ((p2 & 0x01010101u) << 2);
            uint f1 = ((p0 >> 1) & 0x01010101u) | (((p1 >> 1) & 0x01010101u) << 1) | (((p2 >> 1) & 0x01010101u) << 2);
            u0 += f0 * B2_MUL;
            u1 += f1 * B2_MUL;
        } else if (F_BITS == 4u) {
            uint fw = w[W_C + uint(lane)];
            u0 += (fw & 0x0F0F0F0Fu) * B2_MUL;
            u1 += ((fw >> 4) & 0x0F0F0F0Fu) * B2_MUL;
        }
        w0 = as_type<char4>((u0 + BIAS_SWAR) ^ 0x80808080u);
        w1 = as_type<char4>((u1 + BIAS_SWAR) ^ 0x80808080u);
    } else {
        uint kS   = ((r2_dyn & 1u) != 0u) ? 6u : 8u;
        uint W_c  = ((r2_dyn & 1u) != 0u) ? 12u : 16u;
        uint fb   = (r2_dyn - 3u) >> 1;
        uint b0   = (32u - 18u + kS) + (2u * kS) * uint(lane);
        uint widx = b0 >> 5;
        uint off  = b0 & 31u;
        uint t0w  = (widx == 0u) ? TFQ6_SEED : w[widx - 1u];
        uint t1w  = w[min(widx, W_c - 1u)];
        uint win  = uint((((ulong(t0w) << 32) | ulong(t1w)) << off) >> (64u - 18u - kS));
        uint x0   = (win >> kS) & TFQ6_MASK;
        uint x1   = win & TFQ6_MASK;

        uint ph0 = (uint(lane) & 1u) << 1;
        uint A0 = x0 * TFQ6_M0[ph0],      B0 = tfq6_ror18_7(x0) * TFQ6_M1[ph0];
        uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
        uint A1 = x1 * TFQ6_M0[ph0 + 1u], B1 = tfq6_ror18_7(x1) * TFQ6_M1[ph0 + 1u];
        uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);

        uint a_mul = TFQ6_A_MUL[r2_dyn];
        uint b2    = TFQ6_B2_MUL[r2_dyn];
        uint u0 = s0 * a_mul;
        uint u1 = s1 * a_mul;

        if (fb == 1u) {
            uint fw = w[W_c + (uint(lane) >> 2)] >> ((uint(lane) & 3u) * 2u);
            u0 += (fw & 0x01010101u) * b2;
            u1 += ((fw >> 1) & 0x01010101u) * b2;
        } else if (fb == 2u) {
            uint fw = w[W_c + (uint(lane) >> 1)] >> ((uint(lane) & 1u) * 4u);
            u0 += (fw & 0x03030303u) * b2;
            u1 += ((fw >> 2) & 0x03030303u) * b2;
        } else if (fb == 3u) {
            uint wi = uint(lane) >> 2, sh = (uint(lane) & 3u) * 2u;
            uint p0 = w[W_c + wi] >> sh, p1 = w[W_c + wi + 8u] >> sh, p2 = w[W_c + wi + 16u] >> sh;
            uint f0 = (p0 & 0x01010101u) | ((p1 & 0x01010101u) << 1) | ((p2 & 0x01010101u) << 2);
            uint f1 = ((p0 >> 1) & 0x01010101u) | (((p1 >> 1) & 0x01010101u) << 1) | (((p2 >> 1) & 0x01010101u) << 2);
            u0 += f0 * b2;
            u1 += f1 * b2;
        } else if (fb == 4u) {
            uint fw = w[W_c + uint(lane)];
            u0 += (fw & 0x0F0F0F0Fu) * b2;
            u1 += ((fw >> 4) & 0x0F0F0F0Fu) * b2;
        }
        uint bias = TFQ6_BIAS_SWAR[r2_dyn];
        w0 = as_type<char4>((u0 + bias) ^ 0x80808080u);
        w1 = as_type<char4>((u1 + bias) ^ 0x80808080u);
    }
}

inline const device uint* tfq6_resolve_dense_rb(
    const device uint* W,
    const device uchar* rb_rates,
    const device ulong* rb_woffs,
    constant Tfq6Params& P,
    uint rb,
    uint e,
    uint n_rb,
    uint n_bc,
    thread uint& out_r2
) {
    if (P.is_mixed != 0u) {
        out_r2 = uint(rb_rates[rb]);
        return W + rb_woffs[rb];
    }
    out_r2 = P.rate_x2;
    return W + (ulong(e) * n_rb + rb) * n_bc * (64ul * 4ul * ulong(out_r2));
}

inline const device uint* tfq6_resolve_expert_rb(
    const device uint* W,
    const device uchar* rb_rates,
    const device ulong* rb_woffs,
    Tfq6ExpertDesc desc,
    uint rb,
    uint n_bc,
    thread uint& out_r2
) {
    if ((desc.flags & TFQ6_FLAG_PER_ROWBLK_RATE) != 0u) {
        out_r2 = uint(rb_rates[desc.rb_rates_off + rb]);
        return W + desc.word_off + rb_woffs[desc.rb_woffs_off + rb];
    }
    out_r2 = desc.rate_x2;
    return W + desc.word_off + ulong(rb) * n_bc * (64ul * 4ul * ulong(out_r2));
}

// ============================================================================

// 1. Fused RMSNorm + Optional Residual Add + su + FWHT-128 + Per-Group128 A8 Quant

//    Writes ONE shared pre-rotated int8 buffer (X_I8 + X_SC) reused across

//    grouped projections ([qkv, z], [q, k, v], [gate, up])!

//    Grid: threadgroups(P.rows, 1, 1) of 256 threads (8 simdgroups).

// ============================================================================
kernel void tfq6_rmsnorm_fwht128_a8(
    device bfloat* H              [[buffer(0)]],
    const device bfloat* DELTA    [[buffer(1)]],
    const device bfloat* NORM_W   [[buffer(2)]],
    const device half* SU         [[buffer(3)]],
    device bfloat* NORMED_OUT     [[buffer(4)]],
    device int8_t* X_I8           [[buffer(5)]],
    device float* X_SC            [[buffer(6)]],
    constant Tfq6RmsNormParams& P [[buffer(7)]],
    uint row                      [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    if (row >= P.rows) return;
    uint n_bc = P.k >> 7;
    device bfloat* hr = H + ulong(row) * P.ldx;
    const device bfloat* dr = DELTA + ulong(row) * P.ldx;
    device bfloat* nr = NORMED_OUT + ulong(row) * P.orig_k;
    device int8_t* xi_row = X_I8 + ulong(row) * P.k;
    device float* xsc_row = X_SC + ulong(row) * n_bc;

    // Pass 1: optional residual add + RMS sum-of-squares across orig_k
    float sq = 0.0f;
    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        uint i0 = c0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
        if (P.has_res != 0u) {
            if (i0 < P.orig_k) { bfloat v = bfloat(float(hr[i0]) + float(dr[i0])); hr[i0] = v; float f = float(v); sq = fma(f, f, sq); }
            if (i1 < P.orig_k) { bfloat v = bfloat(float(hr[i1]) + float(dr[i1])); hr[i1] = v; float f = float(v); sq = fma(f, f, sq); }
            if (i2 < P.orig_k) { bfloat v = bfloat(float(hr[i2]) + float(dr[i2])); hr[i2] = v; float f = float(v); sq = fma(f, f, sq); }
            if (i3 < P.orig_k) { bfloat v = bfloat(float(hr[i3]) + float(dr[i3])); hr[i3] = v; float f = float(v); sq = fma(f, f, sq); }
        } else {
            if (i0 < P.orig_k) { float f = float(hr[i0]); sq = fma(f, f, sq); }
            if (i1 < P.orig_k) { float f = float(hr[i1]); sq = fma(f, f, sq); }
            if (i2 < P.orig_k) { float f = float(hr[i2]); sq = fma(f, f, sq); }
            if (i3 < P.orig_k) { float f = float(hr[i3]); sq = fma(f, f, sq); }
        }
    }
    sq = simd_sum(sq);
    threadgroup float sg_sq[8];
    if (lane == 0u) sg_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sg_sq[lane] : 0.0f);
        if (lane == 0u) sg_sq[0] = rsqrt(tot / float(P.orig_k) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sq[0];

    // Pass 2: RMSNorm -> optional normed_out -> * su -> FWHT-128 -> symmetric per-group128 A8 INT8
    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        uint i0 = c0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
        float4 v = float4(
            (i0 < P.orig_k) ? (float(hr[i0]) * inv_rms * float(NORM_W[i0])) : 0.0f,
            (i1 < P.orig_k) ? (float(hr[i1]) * inv_rms * float(NORM_W[i1])) : 0.0f,
            (i2 < P.orig_k) ? (float(hr[i2]) * inv_rms * float(NORM_W[i2])) : 0.0f,
            (i3 < P.orig_k) ? (float(hr[i3]) * inv_rms * float(NORM_W[i3])) : 0.0f
        );
        if (P.round_norm_bf16 != 0u || P.write_normed != 0u) {
            bfloat y0 = bfloat(v.x), y1 = bfloat(v.y), y2 = bfloat(v.z), y3 = bfloat(v.w);
            if (P.write_normed != 0u) {
                if (i0 < P.orig_k) nr[i0] = y0;
                if (i1 < P.orig_k) nr[i1] = y1;
                if (i2 < P.orig_k) nr[i2] = y2;
                if (i3 < P.orig_k) nr[i3] = y3;
            }
            if (P.round_norm_bf16 != 0u) {
                v = float4(float(y0), float(y1), float(y2), float(y3));
            }
        }
        if (P.has_su != 0u) {
            uint cs = P.k_off + c0;
            v *= float4(float(SU[cs + lane]), float(SU[cs + lane + 32u]), float(SU[cs + lane + 64u]), float(SU[cs + lane + 96u]));
        }
        tfq6_fwht128_simd4(v, lane);
        float amax = simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        device int8_t* dst = xi_row + c0;
        dst[lane]       = int8_t(clamp(rint(v.x * inv_sc), -127.0f, 127.0f));
        dst[lane + 32u] = int8_t(clamp(rint(v.y * inv_sc), -127.0f, 127.0f));
        dst[lane + 64u] = int8_t(clamp(rint(v.z * inv_sc), -127.0f, 127.0f));
        dst[lane + 96u] = int8_t(clamp(rint(v.w * inv_sc), -127.0f, 127.0f));
        if (lane == 0u) xsc_row[bc] = sc;
    }
}


// Fused RMSNorm + optional residual add + su + FWHT-128 -> FP32 X_ROT for A16 grouped projections.
kernel void tfq6_rmsnorm_fwht128_a16(
    device bfloat* H              [[buffer(0)]],
    const device bfloat* DELTA    [[buffer(1)]],
    const device bfloat* NORM_W   [[buffer(2)]],
    const device half* SU         [[buffer(3)]],
    device bfloat* NORMED_OUT     [[buffer(4)]],
    device float* X_ROT           [[buffer(5)]],
    constant Tfq6RmsNormParams& P [[buffer(6)]],
    uint row                      [[threadgroup_position_in_grid]],
    ushort sg                     [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]]
) {
    if (row >= P.rows) return;
    uint n_bc = P.k >> 7;
    device bfloat* hr = H + ulong(row) * P.ldx;
    const device bfloat* dr = DELTA + ulong(row) * P.ldx;
    device bfloat* nr = NORMED_OUT + ulong(row) * P.orig_k;
    device float* xr_row = X_ROT + ulong(row) * P.k;

    float sq = 0.0f;
    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        uint i0 = c0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
        if (P.has_res != 0u) {
            if (i0 < P.orig_k) { bfloat v = bfloat(float(hr[i0]) + float(dr[i0])); hr[i0] = v; float f = float(v); sq = fma(f, f, sq); }
            if (i1 < P.orig_k) { bfloat v = bfloat(float(hr[i1]) + float(dr[i1])); hr[i1] = v; float f = float(v); sq = fma(f, f, sq); }
            if (i2 < P.orig_k) { bfloat v = bfloat(float(hr[i2]) + float(dr[i2])); hr[i2] = v; float f = float(v); sq = fma(f, f, sq); }
            if (i3 < P.orig_k) { bfloat v = bfloat(float(hr[i3]) + float(dr[i3])); hr[i3] = v; float f = float(v); sq = fma(f, f, sq); }
        } else {
            if (i0 < P.orig_k) { float f = float(hr[i0]); sq = fma(f, f, sq); }
            if (i1 < P.orig_k) { float f = float(hr[i1]); sq = fma(f, f, sq); }
            if (i2 < P.orig_k) { float f = float(hr[i2]); sq = fma(f, f, sq); }
            if (i3 < P.orig_k) { float f = float(hr[i3]); sq = fma(f, f, sq); }
        }
    }
    sq = simd_sum(sq);
    threadgroup float sg_sq[8];
    if (lane == 0u) sg_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? sg_sq[lane] : 0.0f);
        if (lane == 0u) sg_sq[0] = rsqrt(tot / float(P.orig_k) + P.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sg_sq[0];

    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        uint i0 = c0 + uint(lane), i1 = i0 + 32u, i2 = i0 + 64u, i3 = i0 + 96u;
        float4 v = float4(
            (i0 < P.orig_k) ? (float(hr[i0]) * inv_rms * float(NORM_W[i0])) : 0.0f,
            (i1 < P.orig_k) ? (float(hr[i1]) * inv_rms * float(NORM_W[i1])) : 0.0f,
            (i2 < P.orig_k) ? (float(hr[i2]) * inv_rms * float(NORM_W[i2])) : 0.0f,
            (i3 < P.orig_k) ? (float(hr[i3]) * inv_rms * float(NORM_W[i3])) : 0.0f
        );
        if (P.round_norm_bf16 != 0u || P.write_normed != 0u) {
            bfloat y0 = bfloat(v.x), y1 = bfloat(v.y), y2 = bfloat(v.z), y3 = bfloat(v.w);
            if (P.write_normed != 0u) {
                if (i0 < P.orig_k) nr[i0] = y0;
                if (i1 < P.orig_k) nr[i1] = y1;
                if (i2 < P.orig_k) nr[i2] = y2;
                if (i3 < P.orig_k) nr[i3] = y3;
            }
            if (P.round_norm_bf16 != 0u) {
                v = float4(float(y0), float(y1), float(y2), float(y3));
            }
        }
        if (P.has_su != 0u) {
            uint cs = P.k_off + c0;
            v *= float4(float(SU[cs + lane]), float(SU[cs + lane + 32u]), float(SU[cs + lane + 64u]), float(SU[cs + lane + 96u]));
        }
        tfq6_fwht128_simd4(v, lane);
        device float* dst = xr_row + c0;
        dst[lane]       = v.x;
        dst[lane + 32u] = v.y;
        dst[lane + 64u] = v.z;
        dst[lane + 96u] = v.w;
    }
}

// ============================================================================

// 2. Standalone Input su + FWHT-128 (+ Dynamic A8 INT8 Quant) Kernels

//    Grid: threadgroups(P.k / 128, P.rows, max(1u, P.n_experts)) of 32 threads.

// ============================================================================
template <typename T_IN>
kernel void tfq6_fwht128_x_a16_impl(
    const device T_IN* X       [[buffer(0)]],
    const device half* su      [[buffer(1)]],
    device float* X_rot        [[buffer(2)]],
    constant Tfq6Params& P     [[buffer(3)]],
    uint3 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x, row = gid.y, e = gid.z;
    uint c0 = bc * 128u;
    uint ne = max(1u, P.n_experts);
    if (row >= P.rows || c0 >= P.k || e >= ne) return;
    ulong src_off = (ulong(e) * P.rows + row) * P.ldx;
    float4 v = tfq6_load4_padded(X + src_off, c0, P.orig_k, lane);
    if (P.has_su != 0u) {
        const device half* sp = su + ulong(e) * P.k + P.k_off + c0;
        v *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    tfq6_fwht128_simd4(v, lane);
    device float* dst = X_rot + (ulong(e) * P.rows + row) * P.k + c0;
    dst[lane]       = v.x;
    dst[lane + 32u] = v.y;
    dst[lane + 64u] = v.z;
    dst[lane + 96u] = v.w;
}

template <typename T_IN>
kernel void tfq6_fwht128_x_a8_impl(
    const device T_IN* X       [[buffer(0)]],
    const device half* su      [[buffer(1)]],
    device int8_t* X_i8        [[buffer(2)]],
    device float* X_sc         [[buffer(3)]],
    constant Tfq6Params& P     [[buffer(4)]],
    uint3 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x, row = gid.y, e = gid.z;
    uint c0 = bc * 128u;
    uint ne = max(1u, P.n_experts);
    if (row >= P.rows || c0 >= P.k || e >= ne) return;
    ulong src_off = (ulong(e) * P.rows + row) * P.ldx;
    float4 v = tfq6_load4_padded(X + src_off, c0, P.orig_k, lane);
    if (P.has_su != 0u) {
        const device half* sp = su + ulong(e) * P.k + P.k_off + c0;
        v *= float4(float(sp[lane]), float(sp[lane + 32u]), float(sp[lane + 64u]), float(sp[lane + 96u]));
    }
    tfq6_fwht128_simd4(v, lane);
    float amax = simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    ulong dst_off = (ulong(e) * P.rows + row) * P.k + c0;
    device int8_t* dst = X_i8 + dst_off;
    dst[lane]       = int8_t(clamp(rint(v.x * inv_sc), -127.0f, 127.0f));
    dst[lane + 32u] = int8_t(clamp(rint(v.y * inv_sc), -127.0f, 127.0f));
    dst[lane + 64u] = int8_t(clamp(rint(v.z * inv_sc), -127.0f, 127.0f));
    dst[lane + 96u] = int8_t(clamp(rint(v.w * inv_sc), -127.0f, 127.0f));
    if (lane == 0u) X_sc[(ulong(e) * P.rows + row) * (P.k >> 7) + bc] = sc;
}

template [[host_name("tfq6_fwht128_x_a16_bf16")]] [[kernel]] decltype(tfq6_fwht128_x_a16_impl<bfloat>) tfq6_fwht128_x_a16_impl<bfloat>;
template [[host_name("tfq6_fwht128_x_a16_f16")]]  [[kernel]] decltype(tfq6_fwht128_x_a16_impl<half>)   tfq6_fwht128_x_a16_impl<half>;
template [[host_name("tfq6_fwht128_x_a16_f32")]]  [[kernel]] decltype(tfq6_fwht128_x_a16_impl<float>)  tfq6_fwht128_x_a16_impl<float>;
template [[host_name("tfq6_fwht128_x_a8_bf16")]]  [[kernel]] decltype(tfq6_fwht128_x_a8_impl<bfloat>)  tfq6_fwht128_x_a8_impl<bfloat>;
template [[host_name("tfq6_fwht128_x_a8_f16")]]   [[kernel]] decltype(tfq6_fwht128_x_a8_impl<half>)    tfq6_fwht128_x_a8_impl<half>;
template [[host_name("tfq6_fwht128_x_a8_f32")]]   [[kernel]] decltype(tfq6_fwht128_x_a8_impl<float>)   tfq6_fwht128_x_a8_impl<float>;

// ============================================================================

// 3. Super-Block 2D Dequantization Kernel (`tfq6_dequant_f32`)

//    Decodes all 10 rates (and mixed rowblk) + 2D FWHT-128 + sv/su -> FP32 [orig_n, orig_k].

//    Grid: threadgroups(P.n / 128, P.k / 128, 1) of 256 threads (8 simdgroups).

// ============================================================================
kernel void tfq6_dequant_f32(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device half* su             [[buffer(2)]],
    const device half* sv             [[buffer(3)]],
    const device uchar* rb_rates      [[buffer(4)]],
    const device ulong* rb_woffs      [[buffer(5)]],
    device float* W_OUT               [[buffer(6)]],
    constant Tfq6Params& P            [[buffer(7)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, bc = gid.y;
    uint n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || bc >= n_bc) return;

    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_dense_rb(W, rb_rates, rb_woffs, P, rb, 0u, n_rb, n_bc, r2);
    uint tw = 4u * r2;
    ulong blk_w = ulong(bc) * (64ul * ulong(tw));
    float sc_u = float(scales[ulong(rb) * n_bc + bc]) * tfq6_unit_f32(r2);

    // 16 KiB TG SRAM holds 128x128 int8 -> transform rows -> transform cols -> write FP32.

    // To stay <= 32 KiB TG SRAM (128*128*4 = 64 KiB exceeds 32 KiB!), decode into int8_t sm_b[16384]

    // (16 KiB), run 1D row FWHT-128 into int16_t sm_r[16384]? Max row FWHT of int8 in [-125,125] is

    // 128 * 125 = 16,000 <= 32,767 -> FITS EXACTLY IN signed short (`int16_t`) with ZERO overflow!!
    threadgroup short sm_r[128 * 128]; // 32 KiB exact (max |val| = 16000 <= 32767)!

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
        char4 w0, w1;
        tfq6_decode_lane8<0u>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
        threadgroup short* dst = sm_r + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
        dst[0] = short(w0.x); dst[1] = short(w0.y); dst[2] = short(w0.z); dst[3] = short(w0.w);
        dst[4] = short(w1.x); dst[5] = short(w1.y); dst[6] = short(w1.z); dst[7] = short(w1.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Row-wise unnormalized integer FWHT-128 (exact, |val| <= 16000 <= 32767)
    for (uint r = uint(sg); r < 128u; r += 8u) {
        threadgroup short* row = sm_r + r * 128u;
        int4 v = int4(int(row[lane]), int(row[lane + 32u]), int(row[lane + 64u]), int(row[lane + 96u]));
        TFQ6_UNROLL for (ushort d = 1; d <= 16; d <<= 1) {
            int4 o = simd_shuffle_xor(v, d);
            v = ((lane & d) == 0u) ? (v + o) : (o - v);
        }
        int a0 = v.x + v.y, b0 = v.x - v.y;
        int a1 = v.z + v.w, b1 = v.z - v.w;
        row[lane]       = short(a0 + a1);
        row[lane + 32u] = short(b0 + b1);
        row[lane + 64u] = short(a0 - a1);
        row[lane + 96u] = short(b0 - b1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Column-wise unnormalized integer FWHT-128 + exact 1/128 scale + sv * su -> W_OUT
    float sc_u_inv = sc_u * 0.0078125f; // exact 1 / 128
    uint r0 = rb * 128u, c0 = bc * 128u;
    for (uint c = uint(sg); c < 128u; c += 8u) {
        uint gc = c0 + c;
        if (gc >= P.orig_k) continue;
        float su_val = (P.has_su != 0u) ? float(su[P.k_off + gc]) : 1.0f;
        int4 v = int4(
            int(sm_r[(uint(lane) +  0u) * 128u + c]),
            int(sm_r[(uint(lane) + 32u) * 128u + c]),
            int(sm_r[(uint(lane) + 64u) * 128u + c]),
            int(sm_r[(uint(lane) + 96u) * 128u + c])
        );
        TFQ6_UNROLL for (ushort d = 1; d <= 16; d <<= 1) {
            int4 o = simd_shuffle_xor(v, d);
            v = ((lane & d) == 0u) ? (v + o) : (o - v);
        }
        int a0 = v.x + v.y, b0 = v.x - v.y;
        int a1 = v.z + v.w, b1 = v.z - v.w;
        float4 fv = float4(float(a0 + a1), float(b0 + b1), float(a0 - a1), float(b0 - b1)) * (sc_u_inv * su_val);
        if (P.has_sv != 0u) {
            uint rs = P.row_off + r0;
            fv *= float4(float(sv[rs + lane]), float(sv[rs + lane + 32u]), float(sv[rs + lane + 64u]), float(sv[rs + lane + 96u]));
        }
        uint gr0 = r0 + uint(lane);
        if (gr0 +  0u < P.orig_n) W_OUT[ulong(gr0 +  0u) * P.ldo + gc] = fv.x;
        if (gr0 + 32u < P.orig_n) W_OUT[ulong(gr0 + 32u) * P.ldo + gc] = fv.y;
        if (gr0 + 64u < P.orig_n) W_OUT[ulong(gr0 + 64u) * P.ldo + gc] = fv.z;
        if (gr0 + 96u < P.orig_n) W_OUT[ulong(gr0 + 96u) * P.ldo + gc] = fv.w;
    }
}

// ============================================================================

// 4. Dense A16 Solo Decode (M=1, 512B TG SRAM) & Batched MTP/Prefill (0 Bit Diffs!)

//    Grid:

//      M=1 : threadgroups(P.n / 128, 1, max(1u, P.n_experts)) of 256 threads

//      M>1 : threadgroups(P.n / 128, (P.rows + 7) / 8, max(1u, P.n_experts)) of 256 threads

// ============================================================================
template <uint FIXED_RATE, typename T_OUT>
kernel void tfq6_decode_m1_a16_impl(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device float* X_rot         [[buffer(2)]],
    device T_OUT* OUT                 [[buffer(3)]],
    const device half* sv             [[buffer(4)]],
    const device uchar* rb_rates      [[buffer(5)]],
    const device ulong* rb_woffs      [[buffer(6)]],
    constant Tfq6Params& P            [[buffer(7)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, e = gid.z;
    uint ne = max(1u, P.n_experts);
    uint n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || e >= ne) return;

    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : 6u;
    const device uint* W_rb = (FIXED_RATE >= 3u)
        ? (W + (ulong(e) * n_rb + rb) * n_bc * (64ul * 4ul * ulong(FIXED_RATE)))
        : tfq6_resolve_dense_rb(W, rb_rates, rb_woffs, P, rb, e, n_rb, n_bc, r2);
    uint tw = (FIXED_RATE >= 3u) ? (4u * FIXED_RATE) : (4u * r2);
    float unit = tfq6_unit_f32((FIXED_RATE >= 3u) ? FIXED_RATE : r2);

    const device half* sc_row = scales + (ulong(e) * n_rb + rb) * n_bc;
    const device float* X_e   = X_rot + ulong(e) * P.k;
    threadgroup float sm_out[128]; // ONLY 512 bytes TG SRAM!

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    float acc = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        const device float* xb = X_e + bc * 128u + col8;
        float bacc = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            const device float4* xp = reinterpret_cast<const device float4*>(xb + tc8 * 16u);
            bacc = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc);
        }
        acc = fma(bacc, float(sc_row[bc]) * unit, acc);
    }
    acc += simd_shuffle_xor(acc, 1);
    if ((lane & 1u) == 0u) sm_out[uint(sg) * 16u + row_in_tile] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        uint r0 = rb * 128u;
        if (P.has_sv != 0u) {
            const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        tfq6_store4_padded(OUT + ulong(e) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
}

template <uint FIXED_RATE, typename T_OUT>
kernel void tfq6_decode_mtp_a16_impl(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device float* X_rot         [[buffer(2)]],
    device T_OUT* OUT                 [[buffer(3)]],
    const device half* sv             [[buffer(4)]],
    const device uchar* rb_rates      [[buffer(5)]],
    const device ulong* rb_woffs      [[buffer(6)]],
    constant Tfq6Params& P            [[buffer(7)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, m0 = gid.y * 8u, e = gid.z;
    uint ne = max(1u, P.n_experts);
    uint n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || m0 >= P.rows || e >= ne) return;
    uint nb = min(8u, P.rows - m0);

    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : 6u;
    const device uint* W_rb = (FIXED_RATE >= 3u)
        ? (W + (ulong(e) * n_rb + rb) * n_bc * (64ul * 4ul * ulong(FIXED_RATE)))
        : tfq6_resolve_dense_rb(W, rb_rates, rb_woffs, P, rb, e, n_rb, n_bc, r2);
    uint tw = (FIXED_RATE >= 3u) ? (4u * FIXED_RATE) : (4u * r2);
    float unit = tfq6_unit_f32((FIXED_RATE >= 3u) ? FIXED_RATE : r2);

    const device half* sc_row = scales + (ulong(e) * n_rb + rb) * n_bc;
    const device float* X_e   = X_rot + (ulong(e) * P.rows + m0) * P.k;
    threadgroup float sm_out[8 * 128]; // 4 KiB TG SRAM

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

    if (nb <= 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint bc = 0u; bc < n_bc; ++bc) {
            ulong blk_w = ulong(bc) * (64ul * ulong(tw));
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            #pragma clang loop unroll_count(2)
            for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
                uint xoff = bc * 128u + tc8 * 16u + col8;
                { const device float4* xp = reinterpret_cast<const device float4*>(X_e + xoff);
                  b0 = tfq6_fma8_exact(w0, w1, xp[0], xp[1], b0); }
                if (nb > 1u) { const device float4* xp = reinterpret_cast<const device float4*>(X_e + ulong(P.k) + xoff);
                  b1 = tfq6_fma8_exact(w0, w1, xp[0], xp[1], b1); }
                if (nb > 2u) { const device float4* xp = reinterpret_cast<const device float4*>(X_e + 2ul * ulong(P.k) + xoff);
                  b2 = tfq6_fma8_exact(w0, w1, xp[0], xp[1], b2); }
                if (nb > 3u) { const device float4* xp = reinterpret_cast<const device float4*>(X_e + 3ul * ulong(P.k) + xoff);
                  b3 = tfq6_fma8_exact(w0, w1, xp[0], xp[1], b3); }
            }
            float fsc = float(sc_row[bc]) * unit;
            a0 = fma(b0, fsc, a0);
            if (nb > 1u) a1 = fma(b1, fsc, a1);
            if (nb > 2u) a2 = fma(b2, fsc, a2);
            if (nb > 3u) a3 = fma(b3, fsc, a3);
        }
        a0 += simd_shuffle_xor(a0, 1); if ((lane & 1u) == 0u) sm_out[0u * 128u + uint(sg) * 16u + row_in_tile] = a0;
        if (nb > 1u) { a1 += simd_shuffle_xor(a1, 1); if ((lane & 1u) == 0u) sm_out[1u * 128u + uint(sg) * 16u + row_in_tile] = a1; }
        if (nb > 2u) { a2 += simd_shuffle_xor(a2, 1); if ((lane & 1u) == 0u) sm_out[2u * 128u + uint(sg) * 16u + row_in_tile] = a2; }
        if (nb > 3u) { a3 += simd_shuffle_xor(a3, 1); if ((lane & 1u) == 0u) sm_out[3u * 128u + uint(sg) * 16u + row_in_tile] = a3; }
    } else {
        float acc[8];
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
        for (uint bc = 0u; bc < n_bc; ++bc) {
            ulong blk_w = ulong(bc) * (64ul * ulong(tw));
            float bacc[8];
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) bacc[m] = 0.0f;
            for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
                uint xoff = bc * 128u + tc8 * 16u + col8;
                TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                    if (m < nb) {
                        const device float4* xp = reinterpret_cast<const device float4*>(X_e + ulong(m) * P.k + xoff);
                        bacc[m] = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc[m]);
                    }
                }
            }
            float fsc = float(sc_row[bc]) * unit;
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m < nb) acc[m] = fma(bacc[m], fsc, acc[m]);
            }
        }
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
            if (m < nb) {
                float v = acc[m] + simd_shuffle_xor(acc[m], 1);
                if ((lane & 1u) == 0u) sm_out[m * 128u + uint(sg) * 16u + row_in_tile] = v;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(sg) < nb) {
        const threadgroup float* ys = sm_out + uint(sg) * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        uint r0 = rb * 128u;
        if (P.has_sv != 0u) {
            const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        tfq6_store4_padded(OUT + (ulong(e) * P.rows + m0 + uint(sg)) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
}

// ============================================================================

// 5. Dense Normative A8 INT8 Kernels:

//    - M=1   : exact int32 register SWAR dot (0 bit diffs vs M=4 & M=64 NAX!)

//    - M=2..8: Metal 4 8x128x128 NAX matmul2d (int8 x int8 -> int32), Metal 3.1 exact int32 fallback

//    - M>=16 : Metal 4 64x128x128 NAX matmul2d (int8 x int8 -> int32), Metal 3.1 exact int32 fallback

// ============================================================================
template <uint FIXED_RATE, typename T_OUT>
kernel void tfq6_decode_m1_a8_impl(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device int8_t* X_i8         [[buffer(2)]],
    const device float* X_sc          [[buffer(3)]],
    device T_OUT* OUT                 [[buffer(4)]],
    const device half* sv             [[buffer(5)]],
    const device uchar* rb_rates      [[buffer(6)]],
    const device ulong* rb_woffs      [[buffer(7)]],
    constant Tfq6Params& P            [[buffer(8)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, e = gid.z;
    uint ne = max(1u, P.n_experts);
    uint n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || e >= ne) return;

    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : 6u;
    const device uint* W_rb = (FIXED_RATE >= 3u)
        ? (W + (ulong(e) * n_rb + rb) * n_bc * (64ul * 4ul * ulong(FIXED_RATE)))
        : tfq6_resolve_dense_rb(W, rb_rates, rb_woffs, P, rb, e, n_rb, n_bc, r2);
    uint tw = (FIXED_RATE >= 3u) ? (4u * FIXED_RATE) : (4u * r2);
    float unit = tfq6_unit_f32((FIXED_RATE >= 3u) ? FIXED_RATE : r2);

    const device half* sc_row = scales + (ulong(e) * n_rb + rb) * n_bc;
    const device int8_t* X_e  = X_i8 + ulong(e) * P.k;
    const device float* Xsc_e = X_sc + ulong(e) * n_bc;
    threadgroup float sm_out[128]; // 512 bytes TG SRAM

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    float acc = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        const device int8_t* xb = X_e + bc * 128u + col8;
        float bacc = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            const device char4* xp = reinterpret_cast<const device char4*>(xb + tc8 * 16u);
            bacc = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc);
        }
        // Reduce exact integer dot across lane pair BEFORE float scaling -> matches NAX matmul2d bit-for-bit!
        bacc += simd_shuffle_xor(bacc, 1);
        float wsc = float(sc_row[bc]) * unit;
        if ((lane & 1u) == 0u) {
            acc = fma(bacc, wsc * Xsc_e[bc], acc);
        }
    }
    if ((lane & 1u) == 0u) sm_out[uint(sg) * 16u + row_in_tile] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        uint r0 = rb * 128u;
        if (P.has_sv != 0u) {
            const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        tfq6_store4_padded(OUT + ulong(e) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
}


template <uint FIXED_RATE, typename T_OUT>
kernel void tfq6_decode_mtp_a8_impl(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device int8_t* X_i8         [[buffer(2)]],
    const device float* X_sc          [[buffer(3)]],
    device T_OUT* OUT                 [[buffer(4)]],
    const device half* sv             [[buffer(5)]],
    const device uchar* rb_rates      [[buffer(6)]],
    const device ulong* rb_woffs      [[buffer(7)]],
    constant Tfq6Params& P            [[buffer(8)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort tid                        [[thread_index_in_threadgroup]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, m0 = gid.y * 8u, e = gid.z;
    uint ne = max(1u, P.n_experts);
    uint n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || m0 >= P.rows || e >= ne) return;
    uint nb = min(8u, P.rows - m0);

    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : 6u;
    const device uint* W_rb = (FIXED_RATE >= 3u)
        ? (W + (ulong(e) * n_rb + rb) * n_bc * (64ul * 4ul * ulong(FIXED_RATE)))
        : tfq6_resolve_dense_rb(W, rb_rates, rb_woffs, P, rb, e, n_rb, n_bc, r2);
    uint tw = (FIXED_RATE >= 3u) ? (4u * FIXED_RATE) : (4u * r2);
    float unit = tfq6_unit_f32((FIXED_RATE >= 3u) ? FIXED_RATE : r2);

    const device half* sc_row = scales + (ulong(e) * n_rb + rb) * n_bc;
    const device int8_t* X_e  = X_i8 + (ulong(e) * P.rows + m0) * P.k;
    const device float* Xsc_e = X_sc + (ulong(e) * P.rows + m0) * n_bc;

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

#if __METAL_VERSION__ >= 400
    threadgroup Tfq6NaxTg16 tg;       // 16 KiB (sm_b in K-loop, out in epilogue)
    threadgroup int8_t sm_a[8 * 128]; // 1 KiB -> ONLY 17 KiB TG SRAM total!

    constexpr auto desc = matmul2d_descriptor(8, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 8));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 128));

    auto acc_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    TFQ6_UNROLL for (ushort i = 0; i < acc_coop.get_capacity(); ++i) acc_coop[i] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint rl = uint(tid) >> 5, cl = (uint(tid) & 31u) << 2;
        *reinterpret_cast<threadgroup char4*>(sm_a + rl * 128u + cl) =
            (rl < nb) ? *reinterpret_cast<const device char4*>(X_e + ulong(rl) * P.k + bc * 128u + cl) : char4(0);
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, c_coop);

        float wsc = float(sc_row[bc]) * unit;
        TFQ6_UNROLL for (ushort i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                if (uint(idx[1]) < nb) {
                    acc_coop[i] = fma(float(c_coop[i]), wsc * Xsc_e[ulong(idx[1]) * n_bc + bc], acc_coop[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(tg.out, dextents<int32_t, 2>(128, 8));
    acc_coop.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(sg) < nb) {
        const threadgroup float* ys = tg.out + uint(sg) * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        uint r0 = rb * 128u;
        if (P.has_sv != 0u) {
            const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        tfq6_store4_padded(OUT + (ulong(e) * P.rows + m0 + uint(sg)) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
#else
    // Metal 3.1 bit-exact int32 fallback (produces 0-ULP identical results to Metal 4 NAX!)
    threadgroup int8_t sm_a[8 * 128];
    threadgroup float  sm_out[8 * 128];
    float acc[8];
    TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint rl = uint(tid) >> 5, cl = (uint(tid) & 31u) << 2;
        *reinterpret_cast<threadgroup char4*>(sm_a + rl * 128u + cl) =
            (rl < nb) ? *reinterpret_cast<const device char4*>(X_e + ulong(rl) * P.k + bc * 128u + cl) : char4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        float bacc[8];
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) bacc[m] = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            uint xoff = tc8 * 16u + col8;
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m < nb) {
                    const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_a + m * 128u + xoff);
                    bacc[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc[m]);
                }
            }
        }
        float wsc = float(sc_row[bc]) * unit;
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
            if (m < nb) {
                float s = bacc[m] + simd_shuffle_xor(bacc[m], 1);
                if ((lane & 1u) == 0u) {
                    acc[m] = fma(s, wsc * Xsc_e[ulong(m) * n_bc + bc], acc[m]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((lane & 1u) == 0u) {
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
            if (m < nb) sm_out[m * 128u + uint(sg) * 16u + row_in_tile] = acc[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(sg) < nb) {
        const threadgroup float* ys = sm_out + uint(sg) * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        uint r0 = rb * 128u;
        if (P.has_sv != 0u) {
            const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        tfq6_store4_padded(OUT + (ulong(e) * P.rows + m0 + uint(sg)) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
#endif
}

template <uint FIXED_RATE, typename T_OUT>
kernel void tfq6_prefill_a8_impl(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device int8_t* X_i8         [[buffer(2)]],
    const device float* X_sc          [[buffer(3)]],
    device T_OUT* OUT                 [[buffer(4)]],
    const device half* sv             [[buffer(5)]],
    const device uchar* rb_rates      [[buffer(6)]],
    const device ulong* rb_woffs      [[buffer(7)]],
    constant Tfq6Params& P            [[buffer(8)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort tid                        [[thread_index_in_threadgroup]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, m0 = gid.y * 64u, e = gid.z;
    uint ne = max(1u, P.n_experts);
    uint n_rb = P.n >> 7, n_bc = P.k >> 7;
    if (rb >= n_rb || m0 >= P.rows || e >= ne) return;
    uint nb = min(64u, P.rows - m0);

    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : 6u;
    const device uint* W_rb = (FIXED_RATE >= 3u)
        ? (W + (ulong(e) * n_rb + rb) * n_bc * (64ul * 4ul * ulong(FIXED_RATE)))
        : tfq6_resolve_dense_rb(W, rb_rates, rb_woffs, P, rb, e, n_rb, n_bc, r2);
    uint tw = (FIXED_RATE >= 3u) ? (4u * FIXED_RATE) : (4u * r2);
    float unit = tfq6_unit_f32((FIXED_RATE >= 3u) ? FIXED_RATE : r2);

    const device half* sc_row = scales + (ulong(e) * n_rb + rb) * n_bc;
    const device int8_t* X_e  = X_i8 + ulong(e) * P.rows * P.k;
    const device float* Xsc_e = X_sc + ulong(e) * P.rows * n_bc;

    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

#if __METAL_VERSION__ >= 400
    (void)tid;
    threadgroup Tfq6NaxTg16 tg; // EXACTLY 16 KiB TG SRAM -> 2x TG occupancy!

    constexpr auto desc = matmul2d_descriptor(64, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 128));
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA_full(const_cast<device int8_t*>(X_e), dextents<int32_t, 2>(int(P.k), int(P.rows)));
    auto tA_proto = tA_full.slice<128, 64>(0, int(m0));
    auto acc_coop = op.get_destination_cooperative_tensor<decltype(tA_proto), decltype(tB), float>();
    TFQ6_UNROLL for (ushort i = 0; i < acc_coop.get_capacity(); ++i) acc_coop[i] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA_slice = tA_full.slice<128, 64>(int(bc * 128u), int(m0));
        auto c_coop = op.get_destination_cooperative_tensor<decltype(tA_slice), decltype(tB), int32_t>();
        op.run(tA_slice, tB, c_coop);

        float wsc = float(sc_row[bc]) * unit;
        TFQ6_UNROLL for (ushort i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                if (uint(idx[1]) < nb) {
                    acc_coop[i] = fma(float(c_coop[i]), wsc * Xsc_e[ulong(m0 + uint(idx[1])) * n_bc + bc], acc_coop[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint r0 = rb * 128u;
    for (uint mp = 0u; mp < 2u; ++mp) {
        uint mb = mp * 32u;
        if (mb >= nb) break;
        uint pr = min(32u, nb - mb);
        TFQ6_UNROLL for (ushort i = 0; i < acc_coop.get_capacity(); ++i) {
            if (acc_coop.is_valid_element(i)) {
                auto idx = acc_coop.get_multidimensional_index(i);
                uint mr = uint(idx[1]);
                if (mr >= mb && mr < mb + pr) tg.out[(mr - mb) * 128u + uint(idx[0])] = acc_coop[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rp = uint(sg); rp < pr; rp += 8u) {
            const threadgroup float* ys = tg.out + rp * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq6_fwht128_simd4(v, lane);
            if (P.has_sv != 0u) {
                const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
                v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
            }
            tfq6_store4_padded(OUT + (ulong(e) * P.rows + m0 + mb + rp) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    // Metal 3.1 bit-exact int32 prefill fallback (tiles 64 rows in 8-row passes, 0-ULP vs Metal 4 NAX!)
    threadgroup int8_t sm_a[8 * 128];
    threadgroup float  sm_out[8 * 128];
    uint r0 = rb * 128u;

    for (uint sub = 0u; sub < nb; sub += 8u) {
        uint sub_nb = min(8u, nb - sub);
        float acc[8];
        TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

        for (uint bc = 0u; bc < n_bc; ++bc) {
            uint rl = uint(tid) >> 5, cl = (uint(tid) & 31u) << 2;
            *reinterpret_cast<threadgroup char4*>(sm_a + rl * 128u + cl) =
                (rl < sub_nb) ? *reinterpret_cast<const device char4*>(X_e + ulong(m0 + sub + rl) * P.k + bc * 128u + cl) : char4(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong blk_w = ulong(bc) * (64ul * ulong(tw));
            float bacc[8];
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) bacc[m] = 0.0f;
            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
                uint xoff = tc8 * 16u + col8;
                TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                    if (m < sub_nb) {
                        const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_a + m * 128u + xoff);
                        bacc[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc[m]);
                    }
                }
            }
            float wsc = float(sc_row[bc]) * unit;
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m < sub_nb) {
                    float s = bacc[m] + simd_shuffle_xor(bacc[m], 1);
                    if ((lane & 1u) == 0u) {
                        acc[m] = fma(s, wsc * Xsc_e[ulong(m0 + sub + m) * n_bc + bc], acc[m]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if ((lane & 1u) == 0u) {
            TFQ6_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m < sub_nb) sm_out[m * 128u + uint(sg) * 16u + row_in_tile] = acc[m];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (uint(sg) < sub_nb) {
            const threadgroup float* ys = sm_out + uint(sg) * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq6_fwht128_simd4(v, lane);
            if (P.has_sv != 0u) {
                const device half* svp = sv + ulong(e) * P.n + P.row_off + r0;
                v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
            }
            tfq6_store4_padded(OUT + (ulong(e) * P.rows + m0 + sub + uint(sg)) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}

// Universal (all 10 rates + FLAG_PER_ROWBLK_RATE) instantiations
template [[host_name("tfq6_decode_m1_a16_bf16")]]  [[kernel]] decltype(tfq6_decode_m1_a16_impl<0u, bfloat>)  tfq6_decode_m1_a16_impl<0u, bfloat>;
template [[host_name("tfq6_decode_m1_a16_f32")]]   [[kernel]] decltype(tfq6_decode_m1_a16_impl<0u, float>)   tfq6_decode_m1_a16_impl<0u, float>;
template [[host_name("tfq6_decode_mtp_a16_bf16")]] [[kernel]] decltype(tfq6_decode_mtp_a16_impl<0u, bfloat>) tfq6_decode_mtp_a16_impl<0u, bfloat>;
template [[host_name("tfq6_decode_mtp_a16_f32")]]  [[kernel]] decltype(tfq6_decode_mtp_a16_impl<0u, float>)  tfq6_decode_mtp_a16_impl<0u, float>;
template [[host_name("tfq6_decode_m1_a8_bf16")]]   [[kernel]] decltype(tfq6_decode_m1_a8_impl<0u, bfloat>)   tfq6_decode_m1_a8_impl<0u, bfloat>;
template [[host_name("tfq6_decode_m1_a8_f32")]]    [[kernel]] decltype(tfq6_decode_m1_a8_impl<0u, float>)    tfq6_decode_m1_a8_impl<0u, float>;
template [[host_name("tfq6_decode_mtp_a8_bf16")]]  [[kernel]] decltype(tfq6_decode_mtp_a8_impl<0u, bfloat>)  tfq6_decode_mtp_a8_impl<0u, bfloat>;
template [[host_name("tfq6_decode_mtp_a8_f32")]]   [[kernel]] decltype(tfq6_decode_mtp_a8_impl<0u, float>)   tfq6_decode_mtp_a8_impl<0u, float>;
template [[host_name("tfq6_prefill_a8_bf16")]]     [[kernel]] decltype(tfq6_prefill_a8_impl<0u, bfloat>)     tfq6_prefill_a8_impl<0u, bfloat>;
template [[host_name("tfq6_prefill_a8_f32")]]      [[kernel]] decltype(tfq6_prefill_a8_impl<0u, float>)      tfq6_prefill_a8_impl<0u, float>;

// Hot uniform-rate compile-time specialized instantiations (3.0, 3.5, 4.0 bpw)
template [[host_name("tfq6_decode_m1_a16_bf16_r6")]]  [[kernel]] decltype(tfq6_decode_m1_a16_impl<6u, bfloat>)  tfq6_decode_m1_a16_impl<6u, bfloat>;
template [[host_name("tfq6_decode_m1_a16_bf16_r7")]]  [[kernel]] decltype(tfq6_decode_m1_a16_impl<7u, bfloat>)  tfq6_decode_m1_a16_impl<7u, bfloat>;
template [[host_name("tfq6_decode_m1_a16_bf16_r8")]]  [[kernel]] decltype(tfq6_decode_m1_a16_impl<8u, bfloat>)  tfq6_decode_m1_a16_impl<8u, bfloat>;
template [[host_name("tfq6_decode_m1_a16_f32_r6")]]   [[kernel]] decltype(tfq6_decode_m1_a16_impl<6u, float>)   tfq6_decode_m1_a16_impl<6u, float>;
template [[host_name("tfq6_decode_m1_a16_f32_r7")]]   [[kernel]] decltype(tfq6_decode_m1_a16_impl<7u, float>)   tfq6_decode_m1_a16_impl<7u, float>;
template [[host_name("tfq6_decode_m1_a16_f32_r8")]]   [[kernel]] decltype(tfq6_decode_m1_a16_impl<8u, float>)   tfq6_decode_m1_a16_impl<8u, float>;

template [[host_name("tfq6_decode_mtp_a16_bf16_r6")]] [[kernel]] decltype(tfq6_decode_mtp_a16_impl<6u, bfloat>) tfq6_decode_mtp_a16_impl<6u, bfloat>;
template [[host_name("tfq6_decode_mtp_a16_bf16_r7")]] [[kernel]] decltype(tfq6_decode_mtp_a16_impl<7u, bfloat>) tfq6_decode_mtp_a16_impl<7u, bfloat>;
template [[host_name("tfq6_decode_mtp_a16_bf16_r8")]] [[kernel]] decltype(tfq6_decode_mtp_a16_impl<8u, bfloat>) tfq6_decode_mtp_a16_impl<8u, bfloat>;
template [[host_name("tfq6_decode_mtp_a16_f32_r6")]]  [[kernel]] decltype(tfq6_decode_mtp_a16_impl<6u, float>)  tfq6_decode_mtp_a16_impl<6u, float>;
template [[host_name("tfq6_decode_mtp_a16_f32_r7")]]  [[kernel]] decltype(tfq6_decode_mtp_a16_impl<7u, float>)  tfq6_decode_mtp_a16_impl<7u, float>;
template [[host_name("tfq6_decode_mtp_a16_f32_r8")]]  [[kernel]] decltype(tfq6_decode_mtp_a16_impl<8u, float>)  tfq6_decode_mtp_a16_impl<8u, float>;

template [[host_name("tfq6_decode_m1_a8_bf16_r6")]]   [[kernel]] decltype(tfq6_decode_m1_a8_impl<6u, bfloat>)   tfq6_decode_m1_a8_impl<6u, bfloat>;
template [[host_name("tfq6_decode_m1_a8_bf16_r7")]]   [[kernel]] decltype(tfq6_decode_m1_a8_impl<7u, bfloat>)   tfq6_decode_m1_a8_impl<7u, bfloat>;
template [[host_name("tfq6_decode_m1_a8_bf16_r8")]]   [[kernel]] decltype(tfq6_decode_m1_a8_impl<8u, bfloat>)   tfq6_decode_m1_a8_impl<8u, bfloat>;
template [[host_name("tfq6_decode_m1_a8_f32_r6")]]    [[kernel]] decltype(tfq6_decode_m1_a8_impl<6u, float>)    tfq6_decode_m1_a8_impl<6u, float>;
template [[host_name("tfq6_decode_m1_a8_f32_r7")]]    [[kernel]] decltype(tfq6_decode_m1_a8_impl<7u, float>)    tfq6_decode_m1_a8_impl<7u, float>;
template [[host_name("tfq6_decode_m1_a8_f32_r8")]]    [[kernel]] decltype(tfq6_decode_m1_a8_impl<8u, float>)    tfq6_decode_m1_a8_impl<8u, float>;

template [[host_name("tfq6_decode_mtp_a8_bf16_r6")]]  [[kernel]] decltype(tfq6_decode_mtp_a8_impl<6u, bfloat>)  tfq6_decode_mtp_a8_impl<6u, bfloat>;
template [[host_name("tfq6_decode_mtp_a8_bf16_r7")]]  [[kernel]] decltype(tfq6_decode_mtp_a8_impl<7u, bfloat>)  tfq6_decode_mtp_a8_impl<7u, bfloat>;
template [[host_name("tfq6_decode_mtp_a8_bf16_r8")]]  [[kernel]] decltype(tfq6_decode_mtp_a8_impl<8u, bfloat>)  tfq6_decode_mtp_a8_impl<8u, bfloat>;
template [[host_name("tfq6_decode_mtp_a8_f32_r6")]]   [[kernel]] decltype(tfq6_decode_mtp_a8_impl<6u, float>)   tfq6_decode_mtp_a8_impl<6u, float>;
template [[host_name("tfq6_decode_mtp_a8_f32_r7")]]   [[kernel]] decltype(tfq6_decode_mtp_a8_impl<7u, float>)   tfq6_decode_mtp_a8_impl<7u, float>;
template [[host_name("tfq6_decode_mtp_a8_f32_r8")]]   [[kernel]] decltype(tfq6_decode_mtp_a8_impl<8u, float>)   tfq6_decode_mtp_a8_impl<8u, float>;

template [[host_name("tfq6_prefill_a8_bf16_r6")]]     [[kernel]] decltype(tfq6_prefill_a8_impl<6u, bfloat>)     tfq6_prefill_a8_impl<6u, bfloat>;
template [[host_name("tfq6_prefill_a8_bf16_r7")]]     [[kernel]] decltype(tfq6_prefill_a8_impl<7u, bfloat>)     tfq6_prefill_a8_impl<7u, bfloat>;
template [[host_name("tfq6_prefill_a8_bf16_r8")]]     [[kernel]] decltype(tfq6_prefill_a8_impl<8u, bfloat>)     tfq6_prefill_a8_impl<8u, bfloat>;
template [[host_name("tfq6_prefill_a8_f32_r6")]]      [[kernel]] decltype(tfq6_prefill_a8_impl<6u, float>)      tfq6_prefill_a8_impl<6u, float>;
template [[host_name("tfq6_prefill_a8_f32_r7")]]      [[kernel]] decltype(tfq6_prefill_a8_impl<7u, float>)      tfq6_prefill_a8_impl<7u, float>;
template [[host_name("tfq6_prefill_a8_f32_r8")]]      [[kernel]] decltype(tfq6_prefill_a8_impl<8u, float>)      tfq6_prefill_a8_impl<8u, float>;

// ============================================================================

// 6. Solo / Small-M Routed MoE Helpers & Kernels (2-Proj Ergo + 3-Proj SwiGLU)

//    All 10 rates (3..12) + FLAG_PER_ROWBLK_RATE + exact FP32 FMA matching batched!

// ============================================================================
inline float4 tfq6_moe_eval_rowblk_f32(
    const device uint* W_rb,
    const device half* sc_row,
    const device bfloat* x_row,
    const device half* su_ptr,
    const device half* sv_ptr,
    bool has_su,
    bool has_sv,
    uint r2,
    uint r0,
    uint orig_k,
    uint n_bc,
    threadgroup float* sm_x,
    threadgroup float* sm_out,
    ushort sg,
    ushort lane
) {
    uint tw = 4u * r2;
    float unit = tfq6_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

    float acc = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        if (sg == 0u) {
            uint c0 = bc * 128u;
            float4 vx = tfq6_load4_padded(x_row, c0, orig_k, lane);
            if (has_su) {
                vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
            }
            tfq6_fwht128_simd4(vx, lane);
            sm_x[lane]       = vx.x;
            sm_x[lane + 32u] = vx.y;
            sm_x[lane + 64u] = vx.z;
            sm_x[lane + 96u] = vx.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        float bacc = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_x + tc8 * 16u + col8);
            bacc = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc);
        }
        acc = fma(bacc, float(sc_row[bc]) * unit, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc += simd_shuffle_xor(acc, 1);
    if ((lane & 1u) == 0u) sm_out[uint(sg) * 16u + row_in_tile] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 v = float4(0.0f);
    if (sg == 0u) {
        v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

// Solo / small-M 2-proj Ergo MoE: up_proj + ReLU(x)^2 -> BF16

// Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads.
kernel void tfq6_moe_up_relu2_bf16(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* X             [[buffer(6)]],
    const device uint* expert_inds     [[buffer(7)]],
    device bfloat* ACT_OUT             [[buffer(8)]],
    constant Tfq6MoeParams& P          [[buffer(9)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq6ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;

    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);

    threadgroup float sm_x[128];
    threadgroup float sm_out[128];
    float4 v = tfq6_moe_eval_rowblk_f32(
        W_rb, sc_row, X + ulong(row) * P.orig_k,
        has_su ? (su_sv + desc.su_off) : su_sv,
        has_sv ? (su_sv + desc.sv_off) : su_sv,
        has_su, has_sv, r2, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        float4 r = max(v, float4(0.0f));
        tfq6_store4_padded(ACT_OUT + (ulong(row) * P.top_k + slot) * P.orig_n, r0, P.orig_n, lane, r * r, 0u);
    }
}


// Solo / small-M 3-proj GLM/Inkling MoE: gate + up + SiLU(gate) * up -> BF16

// Reuses rotated X in TG SRAM whenever gate & up share su_off!

// Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads.
kernel void tfq6_moe_gate_up_silu_bf16(
    const device uint* W                    [[buffer(0)]],
    const device half* scales               [[buffer(1)]],
    const device half* su_sv                [[buffer(2)]],
    const device uchar* rb_rates            [[buffer(3)]],
    const device ulong* rb_woffs            [[buffer(4)]],
    const device Tfq6ExpertDesc* gate_descs [[buffer(5)]],
    const device Tfq6ExpertDesc* up_descs   [[buffer(6)]],
    const device bfloat* X                  [[buffer(7)]],
    const device uint* expert_inds          [[buffer(8)]],
    device bfloat* ACT_OUT                  [[buffer(9)]],
    constant Tfq6MoeParams& P               [[buffer(10)]],
    uint3 gid                               [[threadgroup_position_in_grid]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq6ExpertDesc gd = gate_descs[e];
    Tfq6ExpertDesc ud = up_descs[e];
    uint n_bc = P.k >> 7;
    const device bfloat* x_row = X + ulong(row) * P.orig_k;

    uint r2_g = 6u, r2_u = 6u;
    const device uint* W_rb_g = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, gd, rb, n_bc, r2_g);
    const device uint* W_rb_u = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, ud, rb, n_bc, r2_u);
    const device half* sc_g = scales + ulong(gd.sc_off) + ulong(rb) * n_bc;
    const device half* sc_u = scales + ulong(ud.sc_off) + ulong(rb) * n_bc;

    bool g_has_su = ((gd.flags & TFQ6_FLAG_HAS_SU) != 0u) && (gd.su_off != TFQ6_NO_VEC);
    bool g_has_sv = ((gd.flags & TFQ6_FLAG_HAS_SV) != 0u) && (gd.sv_off != TFQ6_NO_VEC);
    bool u_has_su = ((ud.flags & TFQ6_FLAG_HAS_SU) != 0u) && (ud.su_off != TFQ6_NO_VEC);
    bool u_has_sv = ((ud.flags & TFQ6_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ6_NO_VEC);
    bool same_su  = (g_has_su == u_has_su) && (!g_has_su || (gd.su_off == ud.su_off));

    threadgroup float sm_x[128];
    threadgroup float sm_out[128];
    float4 gv = float4(0.0f), uv = float4(0.0f);

    if (same_su) {
        const device half* su_ptr = g_has_su ? (su_sv + gd.su_off) : su_sv;
        uint tw_g = 4u * r2_g, tw_u = 4u * r2_u;
        float unit_g = tfq6_unit_f32(r2_g), unit_u = tfq6_unit_f32(r2_u);
        uint row_in_tile = uint(lane) >> 1;
        uint col8 = (uint(lane) & 1u) * 8u;
        float acc_g = 0.0f, acc_u = 0.0f;

        for (uint bc = 0u; bc < n_bc; ++bc) {
            if (sg == 0u) {
                uint c0 = bc * 128u;
                float4 vx = tfq6_load4_padded(x_row, c0, P.orig_k, lane);
                if (g_has_su) {
                    vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
                }
                tfq6_fwht128_simd4(vx, lane);
                sm_x[lane] = vx.x; sm_x[lane + 32u] = vx.y; sm_x[lane + 64u] = vx.z; sm_x[lane + 96u] = vx.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong blk_g = ulong(bc) * (64ul * ulong(tw_g));
            ulong blk_u = ulong(bc) * (64ul * ulong(tw_u));
            float bg = 0.0f, bu = 0.0f;
            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_x + tc8 * 16u + col8);
                float4 x0 = xp[0], x1 = xp[1];
                char4 wg0, wg1, wu0, wu1;
                tfq6_decode_lane8<0u>(W_rb_g + blk_g + ulong(8u * tc8 + uint(sg)) * ulong(tw_g), r2_g, lane, wg0, wg1);
                bg = tfq6_fma8_exact(wg0, wg1, x0, x1, bg);
                tfq6_decode_lane8<0u>(W_rb_u + blk_u + ulong(8u * tc8 + uint(sg)) * ulong(tw_u), r2_u, lane, wu0, wu1);
                bu = tfq6_fma8_exact(wu0, wu1, x0, x1, bu);
            }
            acc_g = fma(bg, float(sc_g[bc]) * unit_g, acc_g);
            acc_u = fma(bu, float(sc_u[bc]) * unit_u, acc_u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        acc_g += simd_shuffle_xor(acc_g, 1);
        if ((lane & 1u) == 0u) sm_out[uint(sg) * 16u + row_in_tile] = acc_g;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            gv = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
            tfq6_fwht128_simd4(gv, lane);
            if (g_has_sv) {
                const device half* svp = su_sv + gd.sv_off + r0;
                gv *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        acc_u += simd_shuffle_xor(acc_u, 1);
        if ((lane & 1u) == 0u) sm_out[uint(sg) * 16u + row_in_tile] = acc_u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            uv = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
            tfq6_fwht128_simd4(uv, lane);
            if (u_has_sv) {
                const device half* svp = su_sv + ud.sv_off + r0;
                uv *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
            }
        }
    } else {
        gv = tfq6_moe_eval_rowblk_f32(
            W_rb_g, sc_g, x_row,
            g_has_su ? (su_sv + gd.su_off) : su_sv, g_has_sv ? (su_sv + gd.sv_off) : su_sv,
            g_has_su, g_has_sv, r2_g, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
        );
        uv = tfq6_moe_eval_rowblk_f32(
            W_rb_u, sc_u, x_row,
            u_has_su ? (su_sv + ud.su_off) : su_sv, u_has_sv ? (su_sv + ud.sv_off) : su_sv,
            u_has_su, u_has_sv, r2_u, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
        );
    }

    if (sg == 0u) {
        float4 act = float4(
            (gv.x / (1.0f + exp(-gv.x))) * uv.x,
            (gv.y / (1.0f + exp(-gv.y))) * uv.y,
            (gv.z / (1.0f + exp(-gv.z))) * uv.z,
            (gv.w / (1.0f + exp(-gv.w))) * uv.w
        );
        tfq6_store4_padded(ACT_OUT + (ulong(row) * P.top_k + slot) * P.orig_n, r0, P.orig_n, lane, act, 0u);
    }
}

// Solo / small-M parallel routed expert down_proj -> FP32 or BF16 [rows, top_k, orig_n]

// Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads.
template <typename T_OUT>
kernel void tfq6_moe_down_impl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* ACT_IN        [[buffer(6)]],
    const device uint* expert_inds     [[buffer(7)]],
    device T_OUT* Y_OUT                [[buffer(8)]],
    constant Tfq6MoeParams& P          [[buffer(9)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq6ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;

    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);

    threadgroup float sm_x[128];
    threadgroup float sm_out[128];
    float4 v = tfq6_moe_eval_rowblk_f32(
        W_rb, sc_row, ACT_IN + (ulong(row) * P.top_k + slot) * P.orig_k,
        has_su ? (su_sv + desc.su_off) : su_sv,
        has_sv ? (su_sv + desc.sv_off) : su_sv,
        has_su, has_sv, r2, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        tfq6_store4_padded(Y_OUT + (ulong(row) * P.top_k + slot) * P.orig_n, r0, P.orig_n, lane, v, 0u);
    }
}

template [[host_name("tfq6_moe_down_f32")]]  [[kernel]] decltype(tfq6_moe_down_impl<float>)  tfq6_moe_down_impl<float>;
template [[host_name("tfq6_moe_down_bf16")]] [[kernel]] decltype(tfq6_moe_down_impl<bfloat>) tfq6_moe_down_impl<bfloat>;

// Solo / small-M 3-proj routed expert down_proj + FP32 weighted top-k sum -> BF16

// Grid: threadgroups(P.n / 128, P.rows, 1) of 256 threads.
kernel void tfq6_moe_down_sum_bf16(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* ACT_IN        [[buffer(6)]],
    const device uint* expert_inds     [[buffer(7)]],
    const device float* expert_weights [[buffer(8)]],
    device bfloat* OUT                 [[buffer(9)]],
    constant Tfq6MoeParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, row = gid.y;
    uint r0 = rb * 128u;
    if (row >= P.rows || r0 >= P.n) return;

    uint n_bc = P.k >> 7;
    threadgroup float sm_x[128];
    threadgroup float sm_out[128];

    float4 total = float4(0.0f);
    for (uint slot = 0u; slot < P.top_k; ++slot) {
        uint e = expert_inds[ulong(row) * P.top_k + slot];
        float wk = expert_weights[ulong(row) * P.top_k + slot];
        Tfq6ExpertDesc desc = descs[e];

        uint r2 = 6u;
        const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
        const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
        bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
        bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);

        float4 v = tfq6_moe_eval_rowblk_f32(
            W_rb, sc_row, ACT_IN + (ulong(row) * P.top_k + slot) * P.orig_k,
            has_su ? (su_sv + desc.su_off) : su_sv,
            has_sv ? (su_sv + desc.sv_off) : su_sv,
            has_su, has_sv, r2, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
        );
        if (sg == 0u) total = fma(float4(wk), v, total);
    }
    if (sg == 0u) {
        tfq6_store4_padded(OUT + ulong(row) * P.orig_n, r0, P.orig_n, lane, total, P.add_res);
    }
}

// ============================================================================

// 7. Batched Expert-Tiled MoE Kernels (GPU Bucketing + A16 Exact & A8 NAX-i8)

//    - tfq6_moe_bucket_tokens         : GPU-resident bucketing (<= 512 experts)

//    - tfq6_moe_up_relu2_batched      : 2-proj Ergo A16 exact (0 bit diffs vs solo!)

//    - tfq6_moe_gu_swiglu_batched     : 3-proj GLM/Inkling A16 exact (0 bit diffs vs solo!)

//    - tfq6_moe_down_batched          : Ergo / GLM down_proj A16 exact -> FP32 (0 bit diffs!)

//    - tfq6_moe_up_relu2_batched_a8   : 2-proj Ergo A8 Metal 4 16x128x128 NAX / M3.1 int32

//    - tfq6_moe_gu_swiglu_batched_a8  : 3-proj GLM/Inkling A8 Metal 4 16x128x128 NAX / M3.1 int32

//    - tfq6_moe_down_batched_a8       : down_proj A8 Metal 4 16x128x128 NAX / M3.1 int32 -> FP32

// ============================================================================
kernel void tfq6_moe_bucket_tokens(
    const device uint* expert_inds  [[buffer(0)]],
    device Tfq6MoeTile* tiles       [[buffer(1)]],
    device uint* bucket_slots       [[buffer(2)]],
    constant Tfq6MoeBucketParams& P [[buffer(3)]],
    ushort tid                      [[thread_index_in_threadgroup]]
) {
    if (P.n_experts > 512u) return;
    uint bm = (P.tile_bm > 0u && P.tile_bm <= TFQ6_MOE_TILE_BM) ? P.tile_bm : TFQ6_MOE_TILE_BM;
    threadgroup uint cnt[512];
    threadgroup uint off[512];

    for (uint e = uint(tid); e < P.n_experts; e += 256u) cnt[e] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = P.rows * P.top_k;
    uint max_tiles = (total + bm - 1u) / bm + P.n_experts;
    if (tid == 0u) {
        for (uint s = 0u; s < total; ++s) {
            uint e = expert_inds[s];
            if (e < P.n_experts) cnt[e]++;
        }
        uint acc = 0u, nt = 0u;
        for (uint e = 0u; e < P.n_experts; ++e) {
            off[e] = acc;
            uint c = cnt[e];
            for (uint m = 0u; m < c; m += bm) {
                tiles[nt++] = { e, acc + m, min(bm, c - m), 0u };
            }
            acc += c;
        }
        for (uint t = nt; t < max_tiles; ++t) tiles[t] = { 0u, 0u, 0u, 0u };
        for (uint s = 0u; s < total; ++s) {
            uint e = expert_inds[s];
            if (e < P.n_experts) bucket_slots[off[e]++] = s;
        }
    }
}

// Helper: exact A16 single-projection batched expert dot into `sm_out[nb * 128]`.
inline void tfq6_moe_exact_proj_pass(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    bool has_su,
    uint r2,
    const device bfloat* X_in,
    bool is_up_src,
    const threadgroup uint* sm_slots,
    threadgroup float* sm_a,
    threadgroup float* sm_out,
    constant Tfq6MoeParams& P,
    uint nb,
    ushort sg,
    ushort lane
) {
    uint n_bc = P.k >> 7;
    uint tw = 4u * r2;
    float unit = tfq6_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

    float acc[TFQ6_MOE_TILE_BM];
    TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) acc[m] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint c0 = bc * 128u;
        for (uint rl = uint(sg); rl < nb; rl += 8u) {
            uint sl = sm_slots[rl];
            uint src_row = is_up_src ? (sl / P.top_k) : sl;
            float4 vx = tfq6_load4_padded(X_in + ulong(src_row) * P.orig_k, c0, P.orig_k, lane);
            if (has_su) {
                vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
            }
            tfq6_fwht128_simd4(vx, lane);
            threadgroup float* dst = sm_a + rl * 128u;
            dst[lane] = vx.x; dst[lane + 32u] = vx.y; dst[lane + 64u] = vx.z; dst[lane + 96u] = vx.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        float bacc[TFQ6_MOE_TILE_BM];
        TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) bacc[m] = 0.0f;

        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            uint xoff = tc8 * 16u + col8;
            for (uint m = 0u; m < nb; ++m) {
                const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_a + m * 128u + xoff);
                bacc[m] = tfq6_fma8_exact(w0, w1, xp[0], xp[1], bacc[m]);
            }
        }
        float fsc = float(sc_row[bc]) * unit;
        for (uint m = 0u; m < nb; ++m) acc[m] = fma(bacc[m], fsc, acc[m]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint m = 0u; m < nb; ++m) {
        float v = acc[m] + simd_shuffle_xor(acc[m], 1);
        if ((lane & 1u) == 0u) sm_out[m * 128u + uint(sg) * 16u + row_in_tile] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Batched 2-proj Ergo MoE: up_proj + ReLU(x)^2 -> BF16 (0 bit diffs vs tfq6_moe_up_relu2_bf16!)

// Grid: threadgroups(max_tiles, P.n / 128, 1) of 256 threads.
kernel void tfq6_moe_up_relu2_batched(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* X             [[buffer(6)]],
    const device Tfq6MoeTile* tiles    [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device bfloat* ACT_OUT             [[buffer(9)]],
    constant Tfq6MoeParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq6ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq6MoeExactSm sm;
    threadgroup uint sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_moe_exact_proj_pass(W_rb, sc_row, su_ptr, has_su, r2, X, true, sm_slots, sm.a, sm.out, P, tl.nb, sg, lane);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = sm.out + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
        float4 r = max(v, float4(0.0f));
        tfq6_store4_padded(ACT_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, r * r, 0u);
    }
}

// Batched 3-proj GLM/Inkling MoE: gate + up + SiLU(gate)*up -> BF16 (0 bit diffs vs solo!)

// Reuses rotated X across gate & up whenever gate.su_off == up.su_off!

// Grid: threadgroups(max_tiles, P.n / 128, 1) of 256 threads.
kernel void tfq6_moe_gu_swiglu_batched(
    const device uint* W                    [[buffer(0)]],
    const device half* scales               [[buffer(1)]],
    const device half* su_sv                [[buffer(2)]],
    const device uchar* rb_rates            [[buffer(3)]],
    const device ulong* rb_woffs            [[buffer(4)]],
    const device Tfq6ExpertDesc* gate_descs [[buffer(5)]],
    const device Tfq6ExpertDesc* up_descs   [[buffer(6)]],
    const device bfloat* X                  [[buffer(7)]],
    const device Tfq6MoeTile* tiles         [[buffer(8)]],
    const device uint* bucket_slots         [[buffer(9)]],
    device bfloat* ACT_OUT                  [[buffer(10)]],
    constant Tfq6MoeParams& P               [[buffer(11)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    ushort tid                              [[thread_index_in_threadgroup]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq6ExpertDesc gd = gate_descs[tl.expert];
    Tfq6ExpertDesc ud = up_descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2_g = 6u, r2_u = 6u;
    const device uint* W_rb_g = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, gd, rb, n_bc, r2_g);
    const device uint* W_rb_u = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, ud, rb, n_bc, r2_u);
    const device half* sc_g = scales + ulong(gd.sc_off) + ulong(rb) * n_bc;
    const device half* sc_u = scales + ulong(ud.sc_off) + ulong(rb) * n_bc;

    bool g_has_su = ((gd.flags & TFQ6_FLAG_HAS_SU) != 0u) && (gd.su_off != TFQ6_NO_VEC);
    bool g_has_sv = ((gd.flags & TFQ6_FLAG_HAS_SV) != 0u) && (gd.sv_off != TFQ6_NO_VEC);
    bool u_has_su = ((ud.flags & TFQ6_FLAG_HAS_SU) != 0u) && (ud.su_off != TFQ6_NO_VEC);
    bool u_has_sv = ((ud.flags & TFQ6_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ6_NO_VEC);
    bool same_su  = (g_has_su == u_has_su) && (!g_has_su || (gd.su_off == ud.su_off));

    threadgroup Tfq6MoeExactSm sm_au;               // 8 KiB (sm_a in K-loop, out_u in epilogue)
    threadgroup float sm_g[TFQ6_MOE_TILE_BM * 128u]; // 8 KiB -> 16 KiB TG SRAM total!
    threadgroup uint sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (same_su) {
        const device half* su_ptr = g_has_su ? (su_sv + gd.su_off) : su_sv;
        uint tw_g = 4u * r2_g, tw_u = 4u * r2_u;
        float unit_g = tfq6_unit_f32(r2_g), unit_u = tfq6_unit_f32(r2_u);
        uint row_in_tile = uint(lane) >> 1;
        uint col8 = (uint(lane) & 1u) * 8u;

        float acc_g[TFQ6_MOE_TILE_BM], acc_u[TFQ6_MOE_TILE_BM];
        TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        for (uint bc = 0u; bc < n_bc; ++bc) {
            uint c0 = bc * 128u;
            for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
                uint src_row = sm_slots[rl] / P.top_k;
                float4 vx = tfq6_load4_padded(X + ulong(src_row) * P.orig_k, c0, P.orig_k, lane);
                if (g_has_su) {
                    vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
                }
                tfq6_fwht128_simd4(vx, lane);
                threadgroup float* dst = sm_au.a + rl * 128u;
                dst[lane] = vx.x; dst[lane + 32u] = vx.y; dst[lane + 64u] = vx.z; dst[lane + 96u] = vx.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong blk_g = ulong(bc) * (64ul * ulong(tw_g));
            ulong blk_u = ulong(bc) * (64ul * ulong(tw_u));
            float bg[TFQ6_MOE_TILE_BM], bu[TFQ6_MOE_TILE_BM];
            TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) { bg[m] = 0.0f; bu[m] = 0.0f; }

            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 wg0, wg1, wu0, wu1;
                tfq6_decode_lane8<0u>(W_rb_g + blk_g + ulong(8u * tc8 + uint(sg)) * ulong(tw_g), r2_g, lane, wg0, wg1);
                tfq6_decode_lane8<0u>(W_rb_u + blk_u + ulong(8u * tc8 + uint(sg)) * ulong(tw_u), r2_u, lane, wu0, wu1);
                uint xoff = tc8 * 16u + col8;
                for (uint m = 0u; m < tl.nb; ++m) {
                    const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(sm_au.a + m * 128u + xoff);
                    float4 x0 = xp[0], x1 = xp[1];
                    bg[m] = tfq6_fma8_exact(wg0, wg1, x0, x1, bg[m]);
                    bu[m] = tfq6_fma8_exact(wu0, wu1, x0, x1, bu[m]);
                }
            }
            float fsc_g = float(sc_g[bc]) * unit_g;
            float fsc_u = float(sc_u[bc]) * unit_u;
            for (uint m = 0u; m < tl.nb; ++m) {
                acc_g[m] = fma(bg[m], fsc_g, acc_g[m]);
                acc_u[m] = fma(bu[m], fsc_u, acc_u[m]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint m = 0u; m < tl.nb; ++m) {
            float vg = acc_g[m] + simd_shuffle_xor(acc_g[m], 1);
            float vu = acc_u[m] + simd_shuffle_xor(acc_u[m], 1);
            if ((lane & 1u) == 0u) {
                sm_g[m * 128u + uint(sg) * 16u + row_in_tile]      = vg;
                sm_au.out[m * 128u + uint(sg) * 16u + row_in_tile] = vu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        tfq6_moe_exact_proj_pass(W_rb_g, sc_g, g_has_su ? (su_sv + gd.su_off) : su_sv, g_has_su, r2_g, X, true, sm_slots, sm_au.a, sm_g, P, tl.nb, sg, lane);
        tfq6_moe_exact_proj_pass(W_rb_u, sc_u, u_has_su ? (su_sv + ud.su_off) : su_sv, u_has_su, r2_u, X, true, sm_slots, sm_au.a, sm_au.out, P, tl.nb, sg, lane);
    }

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* yg = sm_g + rl * 128u;
        const threadgroup float* yu = sm_au.out + rl * 128u;
        float4 gv = float4(yg[lane], yg[lane + 32u], yg[lane + 64u], yg[lane + 96u]);
        float4 uv = float4(yu[lane], yu[lane + 32u], yu[lane + 64u], yu[lane + 96u]);
        tfq6_fwht128_simd4(gv, lane);
        tfq6_fwht128_simd4(uv, lane);
        if (g_has_sv) {
            const device half* svp = su_sv + gd.sv_off + r0;
            gv *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        if (u_has_sv) {
            const device half* svp = su_sv + ud.sv_off + r0;
            uv *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        float4 act = float4(
            (gv.x / (1.0f + exp(-gv.x))) * uv.x,
            (gv.y / (1.0f + exp(-gv.y))) * uv.y,
            (gv.z / (1.0f + exp(-gv.z))) * uv.z,
            (gv.w / (1.0f + exp(-gv.w))) * uv.w
        );
        tfq6_store4_padded(ACT_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, act, 0u);
    }
}


// Batched routed expert down_proj -> FP32 or BF16 [rows, top_k, orig_n] (0 bit diffs vs solo!)

// Grid: threadgroups(max_tiles, P.n / 128, 1) of 256 threads.
template <typename T_OUT>
kernel void tfq6_moe_down_batched_impl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* ACT_IN        [[buffer(6)]],
    const device Tfq6MoeTile* tiles    [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device T_OUT* Y_OUT                [[buffer(9)]],
    constant Tfq6MoeParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq6ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq6MoeExactSm sm;
    threadgroup uint sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_moe_exact_proj_pass(W_rb, sc_row, su_ptr, has_su, r2, ACT_IN, false, sm_slots, sm.a, sm.out, P, tl.nb, sg, lane);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = sm.out + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
        tfq6_store4_padded(Y_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, v, 0u);
    }
}

template [[host_name("tfq6_moe_down_batched")]]      [[kernel]] decltype(tfq6_moe_down_batched_impl<float>)  tfq6_moe_down_batched_impl<float>;
template [[host_name("tfq6_moe_down_batched_bf16")]] [[kernel]] decltype(tfq6_moe_down_batched_impl<bfloat>) tfq6_moe_down_batched_impl<bfloat>;

// Helper: quantize up to TFQ6_MOE_TILE_BM (16) bucketed token vectors for block `bc` into sm_a[16*128] + sm_xsc[16].
inline void tfq6_moe_fill_sm_a8(
    const device bfloat* X_in,
    const device half* su_ptr,
    bool has_su,
    bool is_up_src,
    const threadgroup uint* sm_slots,
    threadgroup int8_t* sm_a,
    threadgroup float* sm_xsc,
    constant Tfq6MoeParams& P,
    uint bc,
    uint nb,
    ushort sg,
    ushort lane
) {
    uint c0 = bc * 128u;
    for (uint rl = uint(sg); rl < TFQ6_MOE_TILE_BM; rl += 8u) {
        threadgroup int8_t* dst = sm_a + rl * 128u;
        if (rl < nb) {
            uint sl = sm_slots[rl];
            uint src_row = is_up_src ? (sl / P.top_k) : sl;
            float4 vx = tfq6_load4_padded(X_in + ulong(src_row) * P.orig_k, c0, P.orig_k, lane);
            if (has_su) {
                vx *= float4(float(su_ptr[c0 + lane]), float(su_ptr[c0 + lane + 32u]), float(su_ptr[c0 + lane + 64u]), float(su_ptr[c0 + lane + 96u]));
            }
            tfq6_fwht128_simd4(vx, lane);
            float amax = simd_max(max(max(fabs(vx.x), fabs(vx.y)), max(fabs(vx.z), fabs(vx.w))));
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
            dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc), -127.0f, 127.0f));
            dst[lane + 32u] = int8_t(clamp(rint(vx.y * inv_sc), -127.0f, 127.0f));
            dst[lane + 64u] = int8_t(clamp(rint(vx.z * inv_sc), -127.0f, 127.0f));
            dst[lane + 96u] = int8_t(clamp(rint(vx.w * inv_sc), -127.0f, 127.0f));
            if (lane == 0u) sm_xsc[rl] = sc;
        } else {
            dst[lane] = 0; dst[lane + 32u] = 0; dst[lane + 64u] = 0; dst[lane + 96u] = 0;
            if (lane == 0u) sm_xsc[rl] = 0.0f;
        }
    }
}

// Helper: single-projection A8 batched MoE pass (Metal 4 16x128x128 NAX / Metal 3.1 exact int32).
inline void tfq6_moe_a8_proj_pass(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    bool has_su,
    uint r2,
    const device bfloat* X_in,
    bool is_up_src,
    const threadgroup uint* sm_slots,
    threadgroup Tfq6MoeA8Tg16& tg,
    threadgroup int8_t* sm_a,
    threadgroup float* sm_xsc,
    threadgroup float* dst_out,
    constant Tfq6MoeParams& P,
    uint nb,
    ushort sg,
    ushort lane
) {
    uint n_bc = P.k >> 7;
    uint tw = 4u * r2;
    float unit = tfq6_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

#if __METAL_VERSION__ >= 400
    constexpr auto desc = matmul2d_descriptor(16, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 128));

    auto acc_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    TFQ6_UNROLL for (ushort i = 0; i < acc_coop.get_capacity(); ++i) acc_coop[i] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        tfq6_moe_fill_sm_a8(X_in, su_ptr, has_su, is_up_src, sm_slots, sm_a, sm_xsc, P, bc, nb, sg, lane);
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, c_coop);

        float wsc = float(sc_row[bc]) * unit;
        TFQ6_UNROLL for (ushort i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                if (uint(idx[1]) < nb) {
                    acc_coop[i] = fma(float(c_coop[i]), wsc * sm_xsc[uint(idx[1])], acc_coop[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOut(dst_out, dextents<int32_t, 2>(128, 16));
    acc_coop.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    (void)tg;
    float acc[TFQ6_MOE_TILE_BM];
    TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) acc[m] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        tfq6_moe_fill_sm_a8(X_in, su_ptr, has_su, is_up_src, sm_slots, sm_a, sm_xsc, P, bc, nb, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        float bacc[TFQ6_MOE_TILE_BM];
        TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) bacc[m] = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            uint xoff = tc8 * 16u + col8;
            for (uint m = 0u; m < nb; ++m) {
                const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_a + m * 128u + xoff);
                bacc[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc[m]);
            }
        }
        float wsc = float(sc_row[bc]) * unit;
        for (uint m = 0u; m < nb; ++m) {
            float s = bacc[m] + simd_shuffle_xor(bacc[m], 1);
            if ((lane & 1u) == 0u) acc[m] = fma(s, wsc * sm_xsc[m], acc[m]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((lane & 1u) == 0u) {
        for (uint m = 0u; m < nb; ++m) dst_out[m * 128u + uint(sg) * 16u + row_in_tile] = acc[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
}

// Batched A8 INT8 2-proj Ergo MoE: up_proj + ReLU(x)^2 -> BF16
kernel void tfq6_moe_up_relu2_batched_a8(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* X             [[buffer(6)]],
    const device Tfq6MoeTile* tiles    [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device bfloat* ACT_OUT             [[buffer(9)]],
    constant Tfq6MoeParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq6ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq6MoeA8Tg16 tg;
    threadgroup int8_t sm_a[TFQ6_MOE_TILE_BM * 128u];
    threadgroup float  sm_xsc[TFQ6_MOE_TILE_BM];
    threadgroup uint   sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_moe_a8_proj_pass(W_rb, sc_row, su_ptr, has_su, r2, X, true, sm_slots, tg, sm_a, sm_xsc, tg.out_gu[0], P, tl.nb, sg, lane);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = tg.out_gu[0] + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
        float4 r = max(v, float4(0.0f));
        tfq6_store4_padded(ACT_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, r * r, 0u);
    }
}

// Batched A8 INT8 3-proj GLM/Inkling MoE: gate + up + SiLU(gate)*up -> BF16

// Uses Metal 4 16x128x128 NAX matmul2d (or Metal 3.1 exact int32) and shares sm_a when gate.su_off == up.su_off!
kernel void tfq6_moe_gu_swiglu_batched_a8(
    const device uint* W                    [[buffer(0)]],
    const device half* scales               [[buffer(1)]],
    const device half* su_sv                [[buffer(2)]],
    const device uchar* rb_rates            [[buffer(3)]],
    const device ulong* rb_woffs            [[buffer(4)]],
    const device Tfq6ExpertDesc* gate_descs [[buffer(5)]],
    const device Tfq6ExpertDesc* up_descs   [[buffer(6)]],
    const device bfloat* X                  [[buffer(7)]],
    const device Tfq6MoeTile* tiles         [[buffer(8)]],
    const device uint* bucket_slots         [[buffer(9)]],
    device bfloat* ACT_OUT                  [[buffer(10)]],
    constant Tfq6MoeParams& P               [[buffer(11)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    ushort tid                              [[thread_index_in_threadgroup]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq6ExpertDesc gd = gate_descs[tl.expert];
    Tfq6ExpertDesc ud = up_descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2_g = 6u, r2_u = 6u;
    const device uint* W_rb_g = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, gd, rb, n_bc, r2_g);
    const device uint* W_rb_u = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, ud, rb, n_bc, r2_u);
    const device half* sc_g = scales + ulong(gd.sc_off) + ulong(rb) * n_bc;
    const device half* sc_u = scales + ulong(ud.sc_off) + ulong(rb) * n_bc;

    bool g_has_su = ((gd.flags & TFQ6_FLAG_HAS_SU) != 0u) && (gd.su_off != TFQ6_NO_VEC);
    bool g_has_sv = ((gd.flags & TFQ6_FLAG_HAS_SV) != 0u) && (gd.sv_off != TFQ6_NO_VEC);
    bool u_has_su = ((ud.flags & TFQ6_FLAG_HAS_SU) != 0u) && (ud.su_off != TFQ6_NO_VEC);
    bool u_has_sv = ((ud.flags & TFQ6_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ6_NO_VEC);
    bool same_su  = (g_has_su == u_has_su) && (!g_has_su || (gd.su_off == ud.su_off));

    threadgroup Tfq6MoeA8Tg16 tg;
    threadgroup int8_t sm_a[TFQ6_MOE_TILE_BM * 128u];
    threadgroup float  sm_xsc[TFQ6_MOE_TILE_BM];
    threadgroup uint   sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tw_g = 4u * r2_g, tw_u = 4u * r2_u;
    float unit_g = tfq6_unit_f32(r2_g), unit_u = tfq6_unit_f32(r2_u);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;

#if __METAL_VERSION__ >= 400
    constexpr auto desc = matmul2d_descriptor(16, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(sm_a, dextents<int32_t, 2>(128, 16));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(tg.sm_b, dextents<int32_t, 2>(128, 128));

    auto acc_g = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto acc_u = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    TFQ6_UNROLL for (ushort i = 0; i < acc_g.get_capacity(); ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    for (uint bc = 0u; bc < n_bc; ++bc) {
        tfq6_moe_fill_sm_a8(X, g_has_su ? (su_sv + gd.su_off) : su_sv, g_has_su, true, sm_slots, sm_a, sm_xsc, P, bc, tl.nb, sg, lane);
        ulong blk_g = ulong(bc) * (64ul * ulong(tw_g));
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb_g + blk_g + ulong(8u * tc8 + uint(sg)) * ulong(tw_g), r2_g, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cg = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, cg);
        float wsc_g = float(sc_g[bc]) * unit_g;
        TFQ6_UNROLL for (ushort i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) {
                auto idx = cg.get_multidimensional_index(i);
                if (uint(idx[1]) < tl.nb) acc_g[i] = fma(float(cg[i]), wsc_g * sm_xsc[uint(idx[1])], acc_g[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!same_su) {
            tfq6_moe_fill_sm_a8(X, u_has_su ? (su_sv + ud.su_off) : su_sv, u_has_su, true, sm_slots, sm_a, sm_xsc, P, bc, tl.nb, sg, lane);
        }
        ulong blk_u = ulong(bc) * (64ul * ulong(tw_u));
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb_u + blk_u + ulong(8u * tc8 + uint(sg)) * ulong(tw_u), r2_u, lane, w0, w1);
            threadgroup int8_t* bp = tg.sm_b + (uint(sg) * 16u + row_in_tile) * 128u + tc8 * 16u + col8;
            *reinterpret_cast<threadgroup char4*>(bp)      = w0;
            *reinterpret_cast<threadgroup char4*>(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cu = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, cu);
        float wsc_u = float(sc_u[bc]) * unit_u;
        TFQ6_UNROLL for (ushort i = 0; i < cu.get_capacity(); ++i) {
            if (cu.is_valid_element(i)) {
                auto idx = cu.get_multidimensional_index(i);
                if (uint(idx[1]) < tl.nb) acc_u[i] = fma(float(cu[i]), wsc_u * sm_xsc[uint(idx[1])], acc_u[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOutG(tg.out_gu[0], dextents<int32_t, 2>(128, 16));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tOutU(tg.out_gu[1], dextents<int32_t, 2>(128, 16));
    acc_g.store(tOutG);
    acc_u.store(tOutU);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    float acc_g[TFQ6_MOE_TILE_BM], acc_u[TFQ6_MOE_TILE_BM];
    TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (uint bc = 0u; bc < n_bc; ++bc) {
        tfq6_moe_fill_sm_a8(X, g_has_su ? (su_sv + gd.su_off) : su_sv, g_has_su, true, sm_slots, sm_a, sm_xsc, P, bc, tl.nb, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_g = ulong(bc) * (64ul * ulong(tw_g));
        float bg[TFQ6_MOE_TILE_BM];
        TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) bg[m] = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb_g + blk_g + ulong(8u * tc8 + uint(sg)) * ulong(tw_g), r2_g, lane, w0, w1);
            uint xoff = tc8 * 16u + col8;
            for (uint m = 0u; m < tl.nb; ++m) {
                const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_a + m * 128u + xoff);
                bg[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bg[m]);
            }
        }
        float wsc_g = float(sc_g[bc]) * unit_g;
        for (uint m = 0u; m < tl.nb; ++m) {
            float s = bg[m] + simd_shuffle_xor(bg[m], 1);
            if ((lane & 1u) == 0u) acc_g[m] = fma(s, wsc_g * sm_xsc[m], acc_g[m]);
        }

        if (!same_su) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tfq6_moe_fill_sm_a8(X, u_has_su ? (su_sv + ud.su_off) : su_sv, u_has_su, true, sm_slots, sm_a, sm_xsc, P, bc, tl.nb, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        ulong blk_u = ulong(bc) * (64ul * ulong(tw_u));
        float bu[TFQ6_MOE_TILE_BM];
        TFQ6_UNROLL for (uint m = 0u; m < TFQ6_MOE_TILE_BM; ++m) bu[m] = 0.0f;
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<0u>(W_rb_u + blk_u + ulong(8u * tc8 + uint(sg)) * ulong(tw_u), r2_u, lane, w0, w1);
            uint xoff = tc8 * 16u + col8;
            for (uint m = 0u; m < tl.nb; ++m) {
                const threadgroup char4* xp = reinterpret_cast<const threadgroup char4*>(sm_a + m * 128u + xoff);
                bu[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bu[m]);
            }
        }
        float wsc_u = float(sc_u[bc]) * unit_u;
        for (uint m = 0u; m < tl.nb; ++m) {
            float s = bu[m] + simd_shuffle_xor(bu[m], 1);
            if ((lane & 1u) == 0u) acc_u[m] = fma(s, wsc_u * sm_xsc[m], acc_u[m]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if ((lane & 1u) == 0u) {
        for (uint m = 0u; m < tl.nb; ++m) {
            tg.out_gu[0][m * 128u + uint(sg) * 16u + row_in_tile] = acc_g[m];
            tg.out_gu[1][m * 128u + uint(sg) * 16u + row_in_tile] = acc_u[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* yg = tg.out_gu[0] + rl * 128u;
        const threadgroup float* yu = tg.out_gu[1] + rl * 128u;
        float4 gv = float4(yg[lane], yg[lane + 32u], yg[lane + 64u], yg[lane + 96u]);
        float4 uv = float4(yu[lane], yu[lane + 32u], yu[lane + 64u], yu[lane + 96u]);
        tfq6_fwht128_simd4(gv, lane);
        tfq6_fwht128_simd4(uv, lane);
        if (g_has_sv) {
            const device half* svp = su_sv + gd.sv_off + r0;
            gv *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        if (u_has_sv) {
            const device half* svp = su_sv + ud.sv_off + r0;
            uv *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
        float4 act = float4(
            (gv.x / (1.0f + exp(-gv.x))) * uv.x,
            (gv.y / (1.0f + exp(-gv.y))) * uv.y,
            (gv.z / (1.0f + exp(-gv.z))) * uv.z,
            (gv.w / (1.0f + exp(-gv.w))) * uv.w
        );
        tfq6_store4_padded(ACT_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, act, 0u);
    }
}

// Batched A8 INT8 routed expert down_proj -> FP32 or BF16 [rows, top_k, orig_n]
template <typename T_OUT>
kernel void tfq6_moe_down_batched_a8_impl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device bfloat* ACT_IN        [[buffer(6)]],
    const device Tfq6MoeTile* tiles    [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device T_OUT* Y_OUT                [[buffer(9)]],
    constant Tfq6MoeParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq6ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq6MoeA8Tg16 tg;
    threadgroup int8_t sm_a[TFQ6_MOE_TILE_BM * 128u];
    threadgroup float  sm_xsc[TFQ6_MOE_TILE_BM];
    threadgroup uint   sm_slots[TFQ6_MOE_TILE_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_moe_a8_proj_pass(W_rb, sc_row, su_ptr, has_su, r2, ACT_IN, false, sm_slots, tg, sm_a, sm_xsc, tg.out_gu[0], P, tl.nb, sg, lane);

    for (uint rl = uint(sg); rl < tl.nb; rl += 8u) {
        const threadgroup float* ys = tg.out_gu[0] + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
        tfq6_store4_padded(Y_OUT + ulong(sm_slots[rl]) * P.orig_n, r0, P.orig_n, lane, v, 0u);
    }
}

template [[host_name("tfq6_moe_down_batched_a8")]]      [[kernel]] decltype(tfq6_moe_down_batched_a8_impl<float>)  tfq6_moe_down_batched_a8_impl<float>;
template [[host_name("tfq6_moe_down_batched_a8_bf16")]] [[kernel]] decltype(tfq6_moe_down_batched_a8_impl<bfloat>) tfq6_moe_down_batched_a8_impl<bfloat>;


// SMALL_BATCH_ERGO_A8_FAST V3
// Pre-rotates X once per (slot, bc) into x_i8[slot, K] + x_sc[slot, n_bc], then runs low-TG
// (~2.5 KiB total) FP32-FMA register-direct A8 MoE with hoisted rate_x2 specialization!
constant constexpr uint TFQ6_MOE_SMALL_BM = 4u;

kernel void tfq6_moe_prep_x_a8(
    const device bfloat* X_in          [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq6ExpertDesc* descs [[buffer(2)]],
    const device uint* expert_inds     [[buffer(3)]],
    device int8_t* X_I8_OUT            [[buffer(4)]],
    device float* X_SC_OUT             [[buffer(5)]],
    constant Tfq6MoeParams& P          [[buffer(6)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x;
    uint sl = gid.y;
    uint n_bc = P.k >> 7;
    if (bc >= n_bc || sl >= P.rows * P.top_k) return;

    uint e = expert_inds[sl];
    Tfq6ExpertDesc desc = descs[e];
    bool has_su = ((desc.flags & TFQ6_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_NO_VEC);
    uint c0 = bc * 128u;
    uint src_row = (P.add_res != 0u) ? (sl / P.top_k) : sl;
    float4 vx = tfq6_load4_padded(X_in + ulong(src_row) * P.orig_k, c0, P.orig_k, lane);
    if (has_su) {
        const device half* su_ptr = su_sv + desc.su_off + c0;
        vx *= float4(float(su_ptr[lane]), float(su_ptr[lane + 32u]), float(su_ptr[lane + 64u]), float(su_ptr[lane + 96u]));
    }
    tfq6_fwht128_simd4(vx, lane);
    float amax = simd_max(max(max(fabs(vx.x), fabs(vx.y)), max(fabs(vx.z), fabs(vx.w))));
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    device int8_t* dst = X_I8_OUT + ulong(sl) * P.k + c0;
    dst[lane]       = int8_t(clamp(rint(vx.x * inv_sc), -127.0f, 127.0f));
    dst[lane + 32u] = int8_t(clamp(rint(vx.y * inv_sc), -127.0f, 127.0f));
    dst[lane + 64u] = int8_t(clamp(rint(vx.z * inv_sc), -127.0f, 127.0f));
    dst[lane + 96u] = int8_t(clamp(rint(vx.w * inv_sc), -127.0f, 127.0f));
    if (lane == 0u) X_SC_OUT[ulong(sl) * n_bc + bc] = sc;
}

template <uint FIXED_RATE>
inline void tfq6_moe_small_kloop_pre(
    const device uint* W_rb,
    const device half* sc_row,
    uint r2_dyn,
    const device int8_t* X_i8,
    const device float* X_sc,
    const threadgroup uint* sm_slots,
    threadgroup float* sm_out,
    constant Tfq6MoeParams& P,
    uint nb,
    ushort sg,
    ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint n_bc = P.k >> 7;
    uint tw = 4u * r2;
    float unit = tfq6_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    if (nb == 1u) {
        uint sl0 = sm_slots[0];
        const device int8_t* x0_base = X_i8 + ulong(sl0) * P.k;
        const device float* xs0_base = X_sc + ulong(sl0) * n_bc;
        float acc0 = 0.0f;
        for (uint bc = 0u; bc < n_bc; ++bc) {
            ulong blk_w = ulong(bc) * (64ul * ulong(tw));
            const device int8_t* x_bc = x0_base + bc * 128u;
            float bacc0 = 0.0f;
            TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                char4 w0, w1;
                tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
                const device char4* xp = reinterpret_cast<const device char4*>(x_bc + tc8 * 16u + col8);
                bacc0 = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc0);
            }
            float s0 = bacc0 + simd_shuffle_xor(bacc0, 1);
            if ((lane & 1u) == 0u) acc0 = fma(s0, float(sc_row[bc]) * unit * xs0_base[bc], acc0);
        }
        if ((lane & 1u) == 0u) sm_out[uint(sg) * 16u + row_in_tile] = acc0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }

    float acc[TFQ6_MOE_SMALL_BM] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        float bacc[TFQ6_MOE_SMALL_BM] = { 0.0f, 0.0f, 0.0f, 0.0f };
        TFQ6_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, lane, w0, w1);
            uint xoff = bc * 128u + tc8 * 16u + col8;
            for (uint m = 0u; m < nb; ++m) {
                const device char4* xp = reinterpret_cast<const device char4*>(X_i8 + ulong(sm_slots[m]) * P.k + xoff);
                bacc[m] = tfq6_fma8_i8_exact(w0, w1, xp[0], xp[1], bacc[m]);
            }
        }
        float wsc = float(sc_row[bc]) * unit;
        for (uint m = 0u; m < nb; ++m) {
            float s = bacc[m] + simd_shuffle_xor(bacc[m], 1);
            if ((lane & 1u) == 0u) acc[m] = fma(s, wsc * X_sc[ulong(sm_slots[m]) * n_bc + bc], acc[m]);
        }
    }
    if ((lane & 1u) == 0u) {
        for (uint m = 0u; m < nb; ++m) sm_out[m * 128u + uint(sg) * 16u + row_in_tile] = acc[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void tfq6_moe_small_dispatch_rate_pre(
    const device uint* W_rb,
    const device half* sc_row,
    uint r2,
    const device int8_t* X_i8,
    const device float* X_sc,
    const threadgroup uint* sm_slots,
    threadgroup float* sm_out,
    constant Tfq6MoeParams& P,
    uint nb,
    ushort sg,
    ushort lane
) {
    switch (r2) {
        case 4u:  tfq6_moe_small_kloop_pre<4u>(W_rb, sc_row, 4u, X_i8, X_sc, sm_slots, sm_out, P, nb, sg, lane); break;
        case 5u:  tfq6_moe_small_kloop_pre<5u>(W_rb, sc_row, 5u, X_i8, X_sc, sm_slots, sm_out, P, nb, sg, lane); break;
        case 6u:  tfq6_moe_small_kloop_pre<6u>(W_rb, sc_row, 6u, X_i8, X_sc, sm_slots, sm_out, P, nb, sg, lane); break;
        case 7u:  tfq6_moe_small_kloop_pre<7u>(W_rb, sc_row, 7u, X_i8, X_sc, sm_slots, sm_out, P, nb, sg, lane); break;
        case 8u:  tfq6_moe_small_kloop_pre<8u>(W_rb, sc_row, 8u, X_i8, X_sc, sm_slots, sm_out, P, nb, sg, lane); break;
        case 9u:  tfq6_moe_small_kloop_pre<9u>(W_rb, sc_row, 9u, X_i8, X_sc, sm_slots, sm_out, P, nb, sg, lane); break;
        case 10u: tfq6_moe_small_kloop_pre<10u>(W_rb, sc_row, 10u, X_i8, X_sc, sm_slots, sm_out, P, nb, sg, lane); break;
        default:  tfq6_moe_small_kloop_pre<0u>(W_rb, sc_row, r2, X_i8, X_sc, sm_slots, sm_out, P, nb, sg, lane); break;
    }
}

kernel void tfq6_moe_up_relu2_small_a8(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device int8_t* X_i8          [[buffer(6)]],
    const device float* X_sc           [[buffer(7)]],
    const device Tfq6MoeTile* tiles    [[buffer(8)]],
    const device uint* bucket_slots    [[buffer(9)]],
    device bfloat* ACT_OUT             [[buffer(10)]],
    constant Tfq6MoeParams& P          [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u || tl.nb > TFQ6_MOE_SMALL_BM) return;

    Tfq6ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup float sm_out[TFQ6_MOE_SMALL_BM * 128u];
    threadgroup uint  sm_slots[TFQ6_MOE_SMALL_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_moe_small_dispatch_rate_pre(W_rb, sc_row, r2, X_i8, X_sc, sm_slots, sm_out, P, tl.nb, sg, lane);

    if (uint(sg) < tl.nb) {
        const threadgroup float* ys = sm_out + uint(sg) * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
        float4 r = max(v, float4(0.0f));
        tfq6_store4_padded(ACT_OUT + ulong(sm_slots[uint(sg)]) * P.orig_n, r0, P.orig_n, lane, r * r, 0u);
    }
}

kernel void tfq6_moe_down_small_a8(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    const device uchar* rb_rates       [[buffer(3)]],
    const device ulong* rb_woffs       [[buffer(4)]],
    const device Tfq6ExpertDesc* descs [[buffer(5)]],
    const device int8_t* ACT_i8        [[buffer(6)]],
    const device float* ACT_sc         [[buffer(7)]],
    const device Tfq6MoeTile* tiles    [[buffer(8)]],
    const device uint* bucket_slots    [[buffer(9)]],
    device float* Y_OUT                [[buffer(10)]],
    constant Tfq6MoeParams& P          [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    uint r0 = rb * 128u;
    if (r0 >= P.n) return;
    Tfq6MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u || tl.nb > TFQ6_MOE_SMALL_BM) return;

    Tfq6ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq6_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_sv = ((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC);
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup float sm_out[TFQ6_MOE_SMALL_BM * 128u];
    threadgroup uint  sm_slots[TFQ6_MOE_SMALL_BM];
    if (uint(tid) < tl.nb) sm_slots[tid] = bucket_slots[tl.off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tfq6_moe_small_dispatch_rate_pre(W_rb, sc_row, r2, ACT_i8, ACT_sc, sm_slots, sm_out, P, tl.nb, sg, lane);

    if (uint(sg) < tl.nb) {
        const threadgroup float* ys = sm_out + uint(sg) * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq6_fwht128_simd4(v, lane);
        if (has_sv) {
            v *= float4(float(sv_ptr[r0 + lane]), float(sv_ptr[r0 + lane + 32u]), float(sv_ptr[r0 + lane + 64u]), float(sv_ptr[r0 + lane + 96u]));
        }
        tfq6_store4_padded(Y_OUT + ulong(sm_slots[uint(sg)]) * P.orig_n, r0, P.orig_n, lane, v, 0u);
    }
}
