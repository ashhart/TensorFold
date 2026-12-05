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
    uint  act_mode;  // Tfq6 MoeActMode: 0=clamp, 1=plain silu, 2=Inkling softcap
    float cap0;      // clamp limit (mode 0) / gate cap (mode 2)
    float cap1;      // up cap (mode 2)
};

// Routed-expert SwiGLU modes; mirrors tfq5m_activate in core/tfq5_moe.metal and
// tfq6_activate in cuda/tfq6_common.cuh (same mode numbers, bf16-rounded gate/up,
// precise ops for CUDA bit-parity).
inline float tfq6m_activate(float g, float u, uint mode, float c0, float c1) {
  if (mode == 2u) {
    const float raw = float(bfloat(g));
    const float up = float(bfloat(u));
    const float gc = c0 * metal::precise::tanh(metal::precise::divide(raw, c0));
    const float uc = c1 * metal::precise::tanh(metal::precise::divide(up, c1));
    const float sig = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-raw));
    return (gc * sig) * uc;
  }
  float gv = g, uv = u;
  if (mode == 0u && c0 > 0.0f) {
    gv = min(gv, c0);
    uv = clamp(uv, -c0, c0);
  }
  return (gv / (1.0f + exp(-gv))) * uv;
}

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
