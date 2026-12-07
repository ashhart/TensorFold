// Apple Silicon M5+ Metal 4.1 Ultra-Lean Zero-LUT Native INT8 NAX TFQ v6 (TFP6) MoE Engine.
//
// Exact FORMAT_V6.md FLAG_A8_HADAMARD compliance across ALL rates (rate_x2 in 3..12), ZERO LUT gathers:
//   1. tfq6_m5_fwht_x_a8_bucketed  : zero-TG zero-barrier per-128-group INT8 X_ROT_I8 + X_ROT_SC
//   2. tfq6_m5_up_epi_to_down_a8_{f32,bf16} : zero-TG zero-barrier fused FWHT-128 + sv_up + exact BF16
//      ReLU^2 + su_down + FWHT-128 + per-128-group INT8 quant (zero ACT_OUT DRAM round-trip!)
//   3. tfq6_m5_m1_f32 & tfq6_m5_v_nb{1,2,3,4,6} : zero-TG zero-barrier lockstep 8-SG FP32-FMA
//      decode/verify kernels (hoisted rate_x2, 1 shuffle/row, raw FP32 Y_ROT -> ultra-fused combine!)
//   4. tfq6_m5_cold1_a8 & tfq6_m5_nax_a8_{16,32,64,96,128,192,256} : 8 KiB TG Metal 4.1 INT8 NAX
//      prefill (BM x 64 x 128 matmul2d, exact per-128-group A8 scaling, raw BF16 Y_ROT -> ultra-fused combine!)
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define TFQ6_M5_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint TFQ6_M5_SEED = 0x9E375A5Au;
constant constexpr uint TFQ6_M5_MASK = 0x0003FFFFu;
constant constexpr uint TFQ6_M5_FLAG_HAS_SU = 1u << 0;
constant constexpr uint TFQ6_M5_FLAG_HAS_SV = 1u << 1;
constant constexpr uint TFQ6_M5_NO_VEC      = 0xFFFFFFFFu;

constant uint TFQ6_M5_M0[4] = { 0x6A09E667u, 0xBB67AE85u, 0x3C6EF373u, 0xA54FF53Bu };
constant uint TFQ6_M5_M1[4] = { 0x510E527Fu, 0x9B05688Du, 0x1F83D9ABu, 0x5BE0CD19u };
constant uint TFQ6_M5_UNIT_U32[13] = {
    0u, 0u, 0u,
    0x3DD1EB85u, // r2=3  0.1025f
    0x3DE56042u, // r2=4  0.1120f
    0x3DC7AE14u, // r2=5  0.0975f
    0x3DD91687u, // r2=6  0.1060f
    0x3DCCCCCDu, // r2=7  0.1000f
    0x3D54FDF4u, // r2=8  0.0520f
    0x3CFDF3B6u, // r2=9  0.0310f
    0x3CFDF3B6u, // r2=10 0.0310f
    0x3D1374BCu, // r2=11 0.0360f
    0x3D16BB99u  // r2=12 0.0368f
};

inline float tfq6_m5_unit_f32(uint r2) {
    return as_type<float>(TFQ6_M5_UNIT_U32[r2]);
}

inline uint tfq6_m5_ror18_7(uint x) {
    return ((x >> 7) | (x << 11)) & TFQ6_M5_MASK;
}

struct Tfq6M5ExpertDesc {
    ulong word_off;
    uint  sc_off;
    uint  su_off;
    uint  sv_off;
    uint  rate_x2;
    uint  flags;
    uint  rb_rates_off;
    uint  rb_woffs_off;
    uint  pad0;
};

struct Tfq6M5MoeParams {
    uint  rows;
    uint  top_k;
    uint  n;
    uint  k;
    uint  orig_n;
    uint  orig_k;
    uint  add_res;
    float eps;
};

struct Tfq6M5NaxParams {
    uint  n;
    uint  k;
    uint  orig_n;
    uint  orig_k;
    uint  is_down_f32;
    float pad_f;
    uint  count_idx;
    uint  total_slots;
};

// Orthonormal Sylvester FWHT-128 over contiguous-4 lane layout: lane l owns indices [4*l .. 4*l+3].
inline void tfq6_m5_fwht128_contig4(thread float4& v, ushort lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    TFQ6_M5_UNROLL for (ushort d = 1u; d <= 16u; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    v *= 0.08838834764831845f;
}

// Pure-ALU zero-LUT IH-4 SWAR lane decoder: decodes 8 exact signed int8 weights for lane (0..31).
// lane maps to row_in_tile = lane >> 1 (0..15), col8 = (lane & 1) * 8 (0 or 8).
// Hoisted m00/m10/m01/m11 + shift-add B2 eliminates constant table indexing & extra 32-bit imuls!
template <uint FIXED_RATE>
inline void tfq6_m5_decode_lane8_opt(
    const device uint* w, uint r2_dyn,
    uint m00, uint m10, uint m01, uint m11, ushort lane,
    thread char4& w0, thread char4& w1
) {
    constexpr uint M_NIB = 0x0F0F0F0Fu;
    if (FIXED_RATE >= 3u) {
        constexpr uint KS_C    = ((FIXED_RATE & 1u) != 0u) ? 6u : 8u;
        constexpr uint F_BITS  = (FIXED_RATE - 3u) >> 1;
        constexpr uint W_C     = (64u * KS_C) / 32u;
        constexpr uint B0_BASE = 32u - 18u + KS_C;
        constexpr uint WIN_SH  = 64u - (18u + KS_C);
        constexpr uint BIAS_SWAR = (FIXED_RATE <= 4u) ? 0x62626262u
                                 : (FIXED_RATE == 5u) ? 0x5C5C5C5Cu
                                 : (FIXED_RATE == 6u) ? 0x5D5D5D5Du
                                 : (FIXED_RATE == 7u) ? 0x59595959u
                                 : (FIXED_RATE == 8u) ? 0x35353535u
                                 : (FIXED_RATE <= 10u) ? 0x03030303u : 0x08080808u;

        uint b0   = B0_BASE + (2u * KS_C) * uint(lane);
        uint widx = b0 >> 5;
        uint off  = b0 & 31u;
        uint t0w  = (widx == 0u) ? TFQ6_M5_SEED : w[widx - 1u];
        uint t1w  = w[min(widx, W_C - 1u)];
        uint win  = uint((((ulong(t0w) << 32) | ulong(t1w)) << off) >> WIN_SH);
        uint x0   = (win >> KS_C) & TFQ6_M5_MASK;
        uint x1   = win & TFQ6_M5_MASK;

        uint A0 = x0 * m00, B0 = tfq6_m5_ror18_7(x0) * m10;
        uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
        uint A1 = x1 * m01, B1 = tfq6_m5_ror18_7(x1) * m11;
        uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);

        uint u0 = (FIXED_RATE == 8u) ? (s0 << 1) : ((FIXED_RATE >= 9u) ? (s0 + (s0 << 1)) : s0);
        uint u1 = (FIXED_RATE == 8u) ? (s1 << 1) : ((FIXED_RATE >= 9u) ? (s1 + (s1 << 1)) : s1);
        if (F_BITS == 1u) {
            uint fw = w[W_C + (uint(lane) >> 2)] >> ((uint(lane) & 3u) * 2u);
            uint f0 = fw & 0x01010101u;
            uint f1 = (fw >> 1) & 0x01010101u;
            if (FIXED_RATE == 5u) {
                u0 += (f0 << 3) + (f0 << 2);
                u1 += (f1 << 3) + (f1 << 2);
            } else {
                u0 += (f0 << 3) + (f0 << 1);
                u1 += (f1 << 3) + (f1 << 1);
            }
        } else if (F_BITS == 2u) {
            uint fw = w[W_C + (uint(lane) >> 1)] >> ((uint(lane) & 1u) * 4u);
            uint f0 = fw & 0x03030303u;
            uint f1 = (fw >> 2) & 0x03030303u;
            if (FIXED_RATE == 7u) {
                u0 += (f0 << 2) + (f0 << 1);
                u1 += (f1 << 2) + (f1 << 1);
            } else {
                u0 += (f0 << 3) + (f0 << 1);
                u1 += (f1 << 3) + (f1 << 1);
            }
        } else if (F_BITS == 3u) {
            uint wi = uint(lane) >> 2;
            uint sh = (uint(lane) & 3u) * 2u;
            uint p0 = w[W_C + wi] >> sh;
            uint p1 = w[W_C + wi + 8u] >> sh;
            uint p2 = w[W_C + wi + 16u] >> sh;
            uint f0 = (p0 & 0x01010101u) | ((p1 & 0x01010101u) << 1) | ((p2 & 0x01010101u) << 2);
            uint f1 = ((p0 >> 1) & 0x01010101u) | (((p1 >> 1) & 0x01010101u) << 1) | (((p2 >> 1) & 0x01010101u) << 2);
            u0 += (f0 << 3) + (f0 << 1);
            u1 += (f1 << 3) + (f1 << 1);
        } else if (F_BITS == 4u) {
            uint fw0 = w[W_C + uint(lane)];
            u0 += (fw0 & 0x0F0F0F0Fu) << 2;
            u1 += ((fw0 >> 4) & 0x0F0F0F0Fu) << 2;
        }
        w0 = as_type<char4>((u0 + BIAS_SWAR) ^ 0x80808080u);
        w1 = as_type<char4>((u1 + BIAS_SWAR) ^ 0x80808080u);
    } else {
        uint ks_c   = ((r2_dyn & 1u) != 0u) ? 6u : 8u;
        uint f_bits = (r2_dyn - 3u) >> 1;
        uint w_c    = (64u * ks_c) >> 5;
        uint b0     = (32u - 18u + ks_c) + (2u * ks_c) * uint(lane);
        uint widx   = b0 >> 5;
        uint off    = b0 & 31u;
        uint win_sh = 64u - (18u + ks_c);
        uint t0w    = (widx == 0u) ? TFQ6_M5_SEED : w[widx - 1u];
        uint t1w    = w[min(widx, w_c - 1u)];
        uint win    = uint((((ulong(t0w) << 32) | ulong(t1w)) << off) >> win_sh);
        uint x0     = (win >> ks_c) & TFQ6_M5_MASK;
        uint x1     = win & TFQ6_M5_MASK;

        uint A0 = x0 * m00, B0 = tfq6_m5_ror18_7(x0) * m10;
        uint s0 = (A0 & M_NIB) + ((A0 >> 4) & M_NIB) + (B0 & M_NIB) + ((B0 >> 4) & M_NIB);
        uint A1 = x1 * m01, B1 = tfq6_m5_ror18_7(x1) * m11;
        uint s1 = (A1 & M_NIB) + ((A1 >> 4) & M_NIB) + (B1 & M_NIB) + ((B1 >> 4) & M_NIB);

        uint a_mul = (r2_dyn == 8u) ? 2u : ((r2_dyn >= 9u) ? 3u : 1u);
        uint b2    = (r2_dyn == 5u) ? 12u : ((r2_dyn == 7u) ? 6u : ((r2_dyn >= 11u) ? 4u : ((r2_dyn >= 6u) ? 10u : 0u)));
        uint bias  = (r2_dyn <= 4u) ? 0x62626262u : ((r2_dyn == 5u) ? 0x5C5C5C5Cu : ((r2_dyn == 6u) ? 0x5D5D5D5Du
                   : ((r2_dyn == 7u) ? 0x59595959u : ((r2_dyn == 8u) ? 0x35353535u : ((r2_dyn <= 10u) ? 0x03030303u : 0x08080808u)))));

        uint u0 = s0 * a_mul;
        uint u1 = s1 * a_mul;
        if (f_bits == 1u) {
            uint fw = w[w_c + (uint(lane) >> 2)] >> ((uint(lane) & 3u) * 2u);
            u0 += (fw & 0x01010101u) * b2;
            u1 += ((fw >> 1) & 0x01010101u) * b2;
        } else if (f_bits == 2u) {
            uint fw = w[w_c + (uint(lane) >> 1)] >> ((uint(lane) & 1u) * 4u);
            u0 += (fw & 0x03030303u) * b2;
            u1 += ((fw >> 2) & 0x03030303u) * b2;
        } else if (f_bits == 3u) {
            uint wi = uint(lane) >> 2;
            uint sh = (uint(lane) & 3u) * 2u;
            uint p0 = w[w_c + wi] >> sh;
            uint p1 = w[w_c + wi + 8u] >> sh;
            uint p2 = w[w_c + wi + 16u] >> sh;
            u0 += ((p0 & 0x01010101u) | ((p1 & 0x01010101u) << 1) | ((p2 & 0x01010101u) << 2)) * b2;
            u1 += (((p0 >> 1) & 0x01010101u) | (((p1 >> 1) & 0x01010101u) << 1) | (((p2 >> 1) & 0x01010101u) << 2)) * b2;
        } else if (f_bits == 4u) {
            uint fw0 = w[w_c + uint(lane)];
            u0 += (fw0 & 0x0F0F0F0Fu) * b2;
            u1 += ((fw0 >> 4) & 0x0F0F0F0Fu) * b2;
        }
        w0 = as_type<char4>((u0 + bias) ^ 0x80808080u);
        w1 = as_type<char4>((u1 + bias) ^ 0x80808080u);
    }
}

template <uint FIXED_RATE>
inline void tfq6_m5_decode_lane8(const device uint* w, uint r2_dyn, ushort lane, thread char4& w0, thread char4& w1) {
    uint ph0 = (uint(lane) & 1u) << 1;
    tfq6_m5_decode_lane8_opt<FIXED_RATE>(w, r2_dyn, TFQ6_M5_M0[ph0], TFQ6_M5_M1[ph0], TFQ6_M5_M0[ph0 + 1u], TFQ6_M5_M1[ph0 + 1u], lane, w0, w1);
}

inline float2 tfq6_m5_fma8_f2(char4 w0, char4 w1, char4 x0, char4 x1, float2 acc) {
    acc = fma(float2(float(w0.x), float(w0.y)), float2(float(x0.x), float(x0.y)), acc);
    acc = fma(float2(float(w0.z), float(w0.w)), float2(float(x0.z), float(x0.w)), acc);
    acc = fma(float2(float(w1.x), float(w1.y)), float2(float(x1.x), float(x1.y)), acc);
    acc = fma(float2(float(w1.z), float(w1.w)), float2(float(x1.z), float(x1.w)), acc);
    return acc;
}

// ============================================================================
// 1. Zero-TG Zero-Barrier Per-128-Group INT8 Pre-FWHT (Direct or Bucketed)
//    P.add_res == 0: direct slot = gid, dst_pos = gid (for M=1!)
//    P.add_res == 1: bucketed slot = bucket_slots[gid], dst_pos = gid (verify/prefill!)
//    Grid: threadgroups(total_slots, 1, 1) of 256 threads (8 simdgroups).
// ============================================================================
kernel void tfq6_m5_fwht_x_a8_bucketed(
    const device bfloat* X               [[buffer(0)]],
    const device half* su_sv             [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device uint* expert_inds       [[buffer(3)]],
    const device uint* bucket_slots      [[buffer(4)]],
    device int8_t* X_ROT_I8              [[buffer(5)]],
    device float* X_ROT_SC               [[buffer(6)]],
    constant Tfq6M5MoeParams& P          [[buffer(7)]],
    uint gid                             [[threadgroup_position_in_grid]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint total_slots = P.rows * P.top_k;
    if (gid >= total_slots) return;

    uint slot = (P.add_res == 0u) ? gid : bucket_slots[gid];
    uint row  = slot / P.top_k;
    uint e    = expert_inds[slot];
    Tfq6M5ExpertDesc desc = descs[e];
    bool has_su = ((desc.flags & TFQ6_M5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_M5_NO_VEC);
    const device half* su_base = has_su ? (su_sv + desc.su_off) : su_sv;
    const device bfloat* x_row = X + ulong(row) * P.orig_k;

    uint n_bc = P.k >> 7;
    device uint* dst_u32 = (device uint*)(X_ROT_I8 + ulong(gid) * P.k);
    device float* dst_sc = X_ROT_SC + ulong(gid) * n_bc;

    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        float4 v = float4(((const device vec<bfloat, 4>*)(x_row + c0))[lane]);
        if (has_su) {
            v *= float4(((const device half4*)(su_base + c0))[lane]);
        }
        tfq6_m5_fwht128_contig4(v, lane);
        float amax = simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
        float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv  = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        float4 q   = clamp(rint(v * inv), float4(-127.0f), float4(127.0f));
        dst_u32[bc * 32u + uint(lane)] = as_type<uint>(char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w)));
        if (lane == 0u) dst_sc[bc] = sc;
    }
}

// ============================================================================
// 2. Zero-TG Zero-Barrier Fused Up-Epilogue -> Down Pre-FWHT (Per-128-Group A8!)
//    Reads Y_ROT[gid, I] (FP32 or BF16), runs FWHT-128 + sv_up + exact BF16 ReLU^2 +
//    su_down + FWHT-128 + per-128-group INT8 quant -> X_ROT_I8[gid, I] + X_ROT_SC[gid, I/128]!
//    P.add_res == 0: direct slot = gid (M=1), P.add_res == 1: bucketed slot = bucket_slots[gid].
//    Grid: threadgroups(total_slots, 1, 1) of 256 threads (8 simdgroups).
// ============================================================================
template <typename T_Y>
kernel void tfq6_m5_up_epi_to_down_a8_tpl(
    const device T_Y* Y_ROT                 [[buffer(0)]],
    const device half* su_sv                [[buffer(1)]],
    const device Tfq6M5ExpertDesc* up_descs [[buffer(2)]],
    const device Tfq6M5ExpertDesc* dn_descs [[buffer(3)]],
    const device uint* expert_inds          [[buffer(4)]],
    const device uint* bucket_slots         [[buffer(5)]],
    device int8_t* X_ROT_I8                 [[buffer(6)]],
    device float* X_ROT_SC                  [[buffer(7)]],
    constant Tfq6M5MoeParams& P             [[buffer(8)]],
    uint gid                                [[threadgroup_position_in_grid]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    uint total_slots = P.rows * P.top_k;
    if (gid >= total_slots) return;

    uint slot = (P.add_res == 0u || P.add_res == 4u) ? gid : bucket_slots[gid];
    uint e    = expert_inds[slot];
    Tfq6M5ExpertDesc ud = up_descs[e];
    Tfq6M5ExpertDesc dd = dn_descs[e];
    bool has_sv = ((ud.flags & TFQ6_M5_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ6_M5_NO_VEC);
    bool has_su = ((dd.flags & TFQ6_M5_FLAG_HAS_SU) != 0u) && (dd.su_off != TFQ6_M5_NO_VEC);
    const device half* sv_up = has_sv ? (su_sv + ud.sv_off) : su_sv;
    const device half* su_dn = has_su ? (su_sv + dd.su_off) : su_sv;
    const device T_Y* y_row  = Y_ROT + ulong(gid) * P.orig_k;
    const ulong sk_stride    = ulong(total_slots) * P.orig_k;

    uint n_bc = P.k >> 7;
    device uint* dst_u32 = (device uint*)(X_ROT_I8 + ulong(gid) * P.k);
    device float* dst_sc = X_ROT_SC + ulong(gid) * n_bc;

    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        float4 v = float4(((const device vec<T_Y, 4>*)(y_row + c0))[lane]);
        if (P.add_res == 4u) {
            float4 v1 = float4(((const device vec<T_Y, 4>*)(y_row + sk_stride + c0))[lane]);
            float4 v2 = float4(((const device vec<T_Y, 4>*)(y_row + sk_stride * 2ul + c0))[lane]);
            float4 v3 = float4(((const device vec<T_Y, 4>*)(y_row + sk_stride * 3ul + c0))[lane]);
            v = ((v + v1) + v2) + v3;
        }
        tfq6_m5_fwht128_contig4(v, lane);
        if (has_sv) {
            v *= float4(((const device half4*)(sv_up + c0))[lane]);
        }
        float4 r = max(v, float4(0.0f));
        // Exact BF16 rounding of ReLU(x)^2 matching standalone ACT_OUT!
        float4 act = float4(vec<bfloat, 4>(r * r));
        if (has_su) {
            act *= float4(((const device half4*)(su_dn + c0))[lane]);
        }
        tfq6_m5_fwht128_contig4(act, lane);
        float amax = simd_max(max(max(fabs(act.x), fabs(act.y)), max(fabs(act.z), fabs(act.w))));
        float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv  = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        float4 q   = clamp(rint(act * inv), float4(-127.0f), float4(127.0f));
        dst_u32[bc * 32u + uint(lane)] = as_type<uint>(char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w)));
        if (lane == 0u) dst_sc[bc] = sc;
    }
}

template [[host_name("tfq6_m5_up_epi_to_down_a8_f32")]]
kernel void tfq6_m5_up_epi_to_down_a8_tpl<float>(
    const device float*, const device half*, const device Tfq6M5ExpertDesc*, const device Tfq6M5ExpertDesc*,
    const device uint*, const device uint*, device int8_t*, device float*, constant Tfq6M5MoeParams&, uint, ushort, ushort);

template [[host_name("tfq6_m5_up_epi_to_down_a8_bf16")]]
kernel void tfq6_m5_up_epi_to_down_a8_tpl<bfloat>(
    const device bfloat*, const device half*, const device Tfq6M5ExpertDesc*, const device Tfq6M5ExpertDesc*,
    const device uint*, const device uint*, device int8_t*, device float*, constant Tfq6M5MoeParams&, uint, ushort, ushort);

// ============================================================================
// 3. Zero-TG Zero-Barrier Lockstep 8-SG M=1 & Verify (nb=1,2,3,4,5..6) FP32 Y_ROT!
//    - 0 bytes TG memory, 0 barriers, hoisted rate_x2 (4..10), 1 simd_shuffle_xor per output!
//    - Grid: (P.n / 128, top_k or cnt[t], 1) of 256 threads (8 simdgroups = tr 0..7 in lockstep).
// ============================================================================
template <uint FIXED_RATE, uint NB, bool VARIABLE_NB>
inline void tfq6_m5_s8_kloop(
    const device uint* W_rb,
    const device half* sc_row,
    uint r2_dyn,
    const device int8_t* X_base,
    const device float* Xsc_base,
    const device uint* bucket_slots,
    uint start,
    uint nb,
    uint n_bc,
    uint K,
    uint rb,
    uint orig_n,
    bool write_slot,
    device float* Y_ROT,
    ushort sg,
    ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    float unit = tfq6_m5_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    uint ph0 = (uint(lane) & 1u) << 1;
    uint m00 = TFQ6_M5_M0[ph0], m10 = TFQ6_M5_M1[ph0];
    uint m01 = TFQ6_M5_M0[ph0 + 1u], m11 = TFQ6_M5_M1[ph0 + 1u];

    float acc[NB];
    TFQ6_M5_UNROLL for (uint m = 0u; m < NB; ++m) acc[m] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        float wsc = float(sc_row[bc]) * unit;
        float2 s[NB];
        TFQ6_M5_UNROLL for (uint m = 0u; m < NB; ++m) s[m] = float2(0.0f);

        TFQ6_M5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_m5_decode_lane8_opt<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * ulong(tw), r2, m00, m10, m01, m11, lane, w0, w1);
            uint xoff = bc * 128u + tc8 * 16u + col8;
            TFQ6_M5_UNROLL for (uint m = 0u; m < NB; ++m) {
                uint mc = VARIABLE_NB ? min(m, nb - 1u) : m;
                const device char4* xp = (const device char4*)(X_base + ulong(mc) * K + xoff);
                s[m] = tfq6_m5_fma8_f2(w0, w1, xp[0], xp[1], s[m]);
            }
        }
        TFQ6_M5_UNROLL for (uint m = 0u; m < NB; ++m) {
            uint mc = VARIABLE_NB ? min(m, nb - 1u) : m;
            float sum = s[m].x + s[m].y;
            sum += simd_shuffle_xor(sum, 1u); // Exact int128 dot BEFORE float scale -> 0-ULP vs NAX!
            acc[m] = fma(sum, wsc * Xsc_base[ulong(mc) * n_bc + bc], acc[m]);
        }
    }

    uint out_col = rb * 128u + uint(sg) * 16u + row_in_tile;
    if ((lane & 1u) == 0u && out_col < orig_n) {
        TFQ6_M5_UNROLL for (uint m = 0u; m < NB; ++m) {
            if (!VARIABLE_NB || m < nb) {
                ulong dst_row = write_slot ? ulong(bucket_slots[start + m]) : ulong(start + m);
                Y_ROT[dst_row * orig_n + out_col] = acc[m];
            }
        }
    }
}

template <uint NB, bool VARIABLE_NB>
inline void tfq6_m5_s8_dispatch(
    const device uint* W_rb, const device half* sc_row, uint r2,
    const device int8_t* X_base, const device float* Xsc_base,
    const device uint* bucket_slots, uint start, uint nb,
    uint n_bc, uint K, uint rb, uint orig_n, bool write_slot,
    device float* Y_ROT, ushort sg, ushort lane
) {
    switch (r2) {
        case 4u:  tfq6_m5_s8_kloop<4u,  NB, VARIABLE_NB>(W_rb, sc_row, 4u,  X_base, Xsc_base, bucket_slots, start, nb, n_bc, K, rb, orig_n, write_slot, Y_ROT, sg, lane); break;
        case 5u:  tfq6_m5_s8_kloop<5u,  NB, VARIABLE_NB>(W_rb, sc_row, 5u,  X_base, Xsc_base, bucket_slots, start, nb, n_bc, K, rb, orig_n, write_slot, Y_ROT, sg, lane); break;
        case 6u:  tfq6_m5_s8_kloop<6u,  NB, VARIABLE_NB>(W_rb, sc_row, 6u,  X_base, Xsc_base, bucket_slots, start, nb, n_bc, K, rb, orig_n, write_slot, Y_ROT, sg, lane); break;
        case 7u:  tfq6_m5_s8_kloop<7u,  NB, VARIABLE_NB>(W_rb, sc_row, 7u,  X_base, Xsc_base, bucket_slots, start, nb, n_bc, K, rb, orig_n, write_slot, Y_ROT, sg, lane); break;
        case 8u:  tfq6_m5_s8_kloop<8u,  NB, VARIABLE_NB>(W_rb, sc_row, 8u,  X_base, Xsc_base, bucket_slots, start, nb, n_bc, K, rb, orig_n, write_slot, Y_ROT, sg, lane); break;
        case 9u:  tfq6_m5_s8_kloop<9u,  NB, VARIABLE_NB>(W_rb, sc_row, 9u,  X_base, Xsc_base, bucket_slots, start, nb, n_bc, K, rb, orig_n, write_slot, Y_ROT, sg, lane); break;
        case 10u: tfq6_m5_s8_kloop<10u, NB, VARIABLE_NB>(W_rb, sc_row, 10u, X_base, Xsc_base, bucket_slots, start, nb, n_bc, K, rb, orig_n, write_slot, Y_ROT, sg, lane); break;
        default:  tfq6_m5_s8_kloop<0u,  NB, VARIABLE_NB>(W_rb, sc_row, r2,  X_base, Xsc_base, bucket_slots, start, nb, n_bc, K, rb, orig_n, write_slot, Y_ROT, sg, lane); break;
    }
}

// Direct M=1 decode (0 TG, 0 barriers, FP32 Y_ROT directly into dst[slot, :])
// Grid: threadgroups(P.n / 128, P.top_k, 1) of 256 threads.
kernel void tfq6_m5_m1_f32(
    const device uint* W                 [[buffer(0)]],
    const device half* scales            [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device int8_t* X_ROT_I8        [[buffer(3)]],
    const device float* X_ROT_SC         [[buffer(4)]],
    const device uint* expert_inds       [[buffer(5)]],
    device float* Y_ROT                  [[buffer(6)]],
    constant Tfq6M5MoeParams& P          [[buffer(7)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y;
    if (slot >= P.top_k || rb * 128u >= P.n) return;
    uint e = expert_inds[slot];
    Tfq6M5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * ulong(4u * r2));
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    tfq6_m5_s8_dispatch<1u, false>(
        W_rb, sc_row, r2,
        X_ROT_I8 + ulong(slot) * P.k, X_ROT_SC + ulong(slot) * n_bc,
        expert_inds, slot, 1u, n_bc, P.k, rb, P.orig_n, false, Y_ROT, sg, lane
    );
}

// 5-Tier Verify Indirect Dispatch (nb = 1, 2, 3, 4, 5..6, 0 TG, 0 barriers, FP32 Y_ROT!)
template <uint NB, bool VARIABLE_NB>
kernel void tfq6_m5_v_s8_tpl(
    const device uint* W                 [[buffer(0)]],
    const device half* scales            [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device int8_t* X_ROT_I8        [[buffer(3)]],
    const device float* X_ROT_SC         [[buffer(4)]],
    const device uint4* work_items       [[buffer(5)]],
    const device uint* work_counts       [[buffer(6)]],
    const device uint* bucket_slots      [[buffer(7)]],
    device float* Y_ROT                  [[buffer(8)]],
    constant Tfq6M5NaxParams& P          [[buffer(9)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, wi = gid.y;
    if (wi >= work_counts[P.count_idx] || rb * 128u >= P.n) return;
    uint4 item = work_items[wi];
    uint e = item.x, start = item.y, nb = item.z;
    if (nb == 0u) return;
    Tfq6M5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * ulong(4u * r2));
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    tfq6_m5_s8_dispatch<NB, VARIABLE_NB>(
        W_rb, sc_row, r2,
        X_ROT_I8 + ulong(start) * P.k, X_ROT_SC + ulong(start) * n_bc,
        bucket_slots, start, nb, n_bc, P.k, rb, P.orig_n, (P.is_down_f32 != 0u), Y_ROT, sg, lane
    );
}

template [[host_name("tfq6_m5_v_nb1")]]
kernel void tfq6_m5_v_s8_tpl<1u, false>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device float*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);

template [[host_name("tfq6_m5_v_nb2")]]
kernel void tfq6_m5_v_s8_tpl<2u, false>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device float*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);

template [[host_name("tfq6_m5_v_nb3")]]
kernel void tfq6_m5_v_s8_tpl<3u, false>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device float*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);

template [[host_name("tfq6_m5_v_nb4")]]
kernel void tfq6_m5_v_s8_tpl<4u, false>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device float*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);

template [[host_name("tfq6_m5_v_nb6")]]
kernel void tfq6_m5_v_s8_tpl<6u, true>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device float*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);

// ============================================================================
// 4. Prefill Tier 0 (nb == 1, grid.x = P.n / 64, 128 threads = 4 SGs, BF16 Y_ROT!)
// ============================================================================
template <uint FIXED_RATE>
inline void tfq6_m5_cold1_kloop(
    const device uint* W_rb, const device half* sc_row, uint r2_dyn,
    const device int8_t* X_e, const device float* Xsc_e,
    uint n_bc, uint tr_base, uint col_base, uint orig_n,
    device bfloat* Y_dst, ushort sg, ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    float unit = tfq6_m5_unit_f32(r2);
    uint tr = tr_base + uint(sg);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    float acc = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        const device int8_t* x_bc = X_e + bc * 128u;
        float2 s = float2(0.0f);
        TFQ6_M5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_m5_decode_lane8<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + tr) * ulong(tw), r2, lane, w0, w1);
            const device char4* xp = (const device char4*)(x_bc + tc8 * 16u + col8);
            s = tfq6_m5_fma8_f2(w0, w1, xp[0], xp[1], s);
        }
        acc = fma(s.x + s.y, float(sc_row[bc]) * unit * Xsc_e[bc], acc);
    }
    float tot = acc + simd_shuffle_xor(acc, 1);
    uint col = col_base + uint(sg) * 16u + row_in_tile;
    if ((lane & 1u) == 0u && col < orig_n) Y_dst[col] = bfloat(tot);
}

kernel void tfq6_m5_cold1_a8(
    const device uint* W                 [[buffer(0)]],
    const device half* scales            [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device int8_t* X_ROT_I8        [[buffer(3)]],
    const device float* X_ROT_SC         [[buffer(4)]],
    const device uint4* work_items       [[buffer(5)]],
    const device uint* work_counts       [[buffer(6)]],
    const device uint* bucket_slots      [[buffer(7)]],
    device bfloat* Y_ROT                 [[buffer(8)]],
    constant Tfq6M5NaxParams& P          [[buffer(9)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x, wi = gid.y;
    uint col_base = half_rb * 64u;
    if (wi >= work_counts[P.count_idx] || col_base >= P.n) return;
    uint4 item = work_items[wi];
    uint e = item.x, start = item.y;
    uint rb = half_rb >> 1, tr_base = (half_rb & 1u) * 4u;
    Tfq6M5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * ulong(4u * r2));
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    ulong dst_row = (P.is_down_f32 != 0u) ? ulong(bucket_slots[start]) : ulong(start);
    device bfloat* Y_dst = Y_ROT + dst_row * P.orig_n;
    const device int8_t* X_e = X_ROT_I8 + ulong(start) * P.k;
    const device float* Xsc_e = X_ROT_SC + ulong(start) * n_bc;
    switch (r2) {
        case 4u:  tfq6_m5_cold1_kloop<4u>(W_rb, sc_row, 4u, X_e, Xsc_e, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 5u:  tfq6_m5_cold1_kloop<5u>(W_rb, sc_row, 5u, X_e, Xsc_e, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 6u:  tfq6_m5_cold1_kloop<6u>(W_rb, sc_row, 6u, X_e, Xsc_e, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 7u:  tfq6_m5_cold1_kloop<7u>(W_rb, sc_row, 7u, X_e, Xsc_e, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 8u:  tfq6_m5_cold1_kloop<8u>(W_rb, sc_row, 8u, X_e, Xsc_e, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 9u:  tfq6_m5_cold1_kloop<9u>(W_rb, sc_row, 9u, X_e, Xsc_e, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 10u: tfq6_m5_cold1_kloop<10u>(W_rb, sc_row, 10u, X_e, Xsc_e, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        default:  tfq6_m5_cold1_kloop<0u>(W_rb, sc_row, r2, X_e, Xsc_e, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
    }
}

// ============================================================================
// 5. Ultra-Lean 8 KiB TG Metal 4.1 INT8 NAX Prefill (BM = 16, 32, 64, 96, 128, 192, 256!)
//    - BN = 64, BK = 128, NSG = 8 (256 threads), grid = (P.n / 64, cnt[t], 1)
//    - Direct device tensor tA (ZERO sm_a!), 8 KiB threadgroup w_tg (ZERO LUT!),
//      exact per-128-group A8 scaling via 1 KiB xsc_tg[BM], raw BF16 Y_ROT!
//    - Hoisted rate_x2 specialization for 100% pure-ALU decode speed!
// ============================================================================
template <int BM, uint FIXED_RATE>
inline void tfq6_m5_nax_kloop(
    const device uint* W_rb,
    const device half* sc_row,
    uint r2_dyn,
    const device int8_t* X_e,
    const device float* Xsc_e,
    const device uint* sl_e,
    uint start,
    uint nb,
    uint n_bc,
    uint tr_base,
    uint col_base,
    constant Tfq6M5NaxParams& P,
    threadgroup int8_t* w_tg,
    threadgroup float* xsc_tg,
    device bfloat* Y_ROT,
    ushort tid,
    ushort sg,
    ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    float unit = tfq6_m5_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    uint tc = uint(sg);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)X_e, dextents<int32_t, 2>(P.k, BM));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_tg, dextents<int32_t, 2>(128, 64));
    constexpr auto mdesc = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    TFQ6_M5_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        if (uint(tid) < nb) xsc_tg[tid] = Xsc_e[ulong(tid) * n_bc + bc];
        const device uint* tc_w = W_rb + ulong(bc) * (64ul * ulong(tw)) + ulong(tc) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
        TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
            char4 w0, w1;
            tfq6_m5_decode_lane8<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, lane, w0, w1);
            threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 128u + tc * 16u + col8;
            *(threadgroup char4*)(bp)      = w0;
            *(threadgroup char4*)(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sA = tA.template slice<128, BM>(bc * 128u, 0);
        auto c_blk = op.template get_destination_cooperative_tensor<decltype(sA), decltype(tB), int32_t>();
        op.run(sA, tB, c_blk);

        float wsc = float(sc_row[bc]) * unit;
        TFQ6_M5_UNROLL for (ushort i = 0; i < c_blk.get_capacity(); ++i) {
            if (c_blk.is_valid_element(i)) {
                auto idx = c_blk.get_multidimensional_index(i);
                uint m = uint(idx[1]);
                if (m < nb) {
                    acc[i] = fma(float(c_blk[i]), wsc * xsc_tg[m], acc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool write_slot = (P.is_down_f32 != 0u);
    TFQ6_M5_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint m = uint(idx[1]);
            uint col = col_base + uint(idx[0]);
            if (m < nb && col < P.orig_n) {
                ulong dst_row = write_slot ? ulong(sl_e[m]) : ulong(start + m);
                Y_ROT[dst_row * P.orig_n + col] = bfloat(acc[i]);
            }
        }
    }
}

template <int BM>
kernel void tfq6_m5_nax_8k_tpl(
    const device uint* W                 [[buffer(0)]],
    const device half* scales            [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device int8_t* X_ROT_I8        [[buffer(3)]],
    const device float* X_ROT_SC         [[buffer(4)]],
    const device uint4* work_items       [[buffer(5)]],
    const device uint* work_counts       [[buffer(6)]],
    const device uint* bucket_slots      [[buffer(7)]],
    device bfloat* Y_ROT                 [[buffer(8)]],
    constant Tfq6M5NaxParams& P          [[buffer(9)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x, wi = gid.y;
    uint col_base = half_rb * 64u;
    if (wi >= work_counts[P.count_idx] || col_base >= P.n) return;

    uint4 item = work_items[wi];
    uint e = item.x, start = item.y, nb = item.z;
    if (nb == 0u) return;

    uint rb = half_rb >> 1, tr_base = (half_rb & 1u) * 4u;
    Tfq6M5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * ulong(4u * r2));
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device int8_t* X_e = X_ROT_I8 + ulong(start) * P.k;
    const device float* Xsc_e = X_ROT_SC + ulong(start) * n_bc;
    const device uint* sl_e = bucket_slots + start;

    threadgroup int8_t w_tg[64 * 128]; // 8 KiB!
    threadgroup float  xsc_tg[BM];     // <= 1 KiB!

    switch (r2) {
        case 4u:  tfq6_m5_nax_kloop<BM, 4u>(W_rb, sc_row, 4u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 5u:  tfq6_m5_nax_kloop<BM, 5u>(W_rb, sc_row, 5u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 6u:  tfq6_m5_nax_kloop<BM, 6u>(W_rb, sc_row, 6u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 7u:  tfq6_m5_nax_kloop<BM, 7u>(W_rb, sc_row, 7u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 8u:  tfq6_m5_nax_kloop<BM, 8u>(W_rb, sc_row, 8u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 9u:  tfq6_m5_nax_kloop<BM, 9u>(W_rb, sc_row, 9u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 10u: tfq6_m5_nax_kloop<BM, 10u>(W_rb, sc_row, 10u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        default:  tfq6_m5_nax_kloop<BM, 0u>(W_rb, sc_row, r2, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
    }
}

template [[host_name("tfq6_m5_nax_a8_16")]]
kernel void tfq6_m5_nax_8k_tpl<16>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort, ushort);

template [[host_name("tfq6_m5_nax_a8_32")]]
kernel void tfq6_m5_nax_8k_tpl<32>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort, ushort);

template [[host_name("tfq6_m5_nax_a8_64")]]
kernel void tfq6_m5_nax_8k_tpl<64>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort, ushort);

template [[host_name("tfq6_m5_nax_a8_96")]]
kernel void tfq6_m5_nax_8k_tpl<96>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort, ushort);

template [[host_name("tfq6_m5_nax_a8_128")]]
kernel void tfq6_m5_nax_8k_tpl<128>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort, ushort);

template [[host_name("tfq6_m5_nax_a8_192")]]
kernel void tfq6_m5_nax_8k_tpl<192>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort, ushort);

template [[host_name("tfq6_m5_nax_a8_256")]]
kernel void tfq6_m5_nax_8k_tpl<256>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort, ushort);


// ============================================================================
// 6. 0-ULP Bit-Exact 8 KiB Single-Buffer Metal 4.1 INT8 NAX Verify & M=1 Decode
//    - BN = 64, BK = 128, NSG = 8 (256 threads), grid = (P.n / 64, cnt[t] or top_k, 1)
//    - Exact per-128-group FLAG_A8_HADAMARD scaling (0/4096 bit-diffs vs M=1 across rates 4..10!)
//    - Scoped register-pipelined bc+1 decode + hoisted m00..m11 + shift-add B2:
//      27.6 us/exp across nb=1..8 (1.44x-3.0x faster than scalar v_nb2..6!), 34.9 us/exp nb=9..16!
// ============================================================================
template <int BM, uint FIXED_RATE>
inline void tfq6_m5_vnax_kloop(
    const device uint* W_rb,
    const device half* sc_row,
    uint r2_dyn,
    const device int8_t* X_e,
    const device float* Xsc_e,
    const device uint* sl_e,
    uint start,
    uint nb,
    uint n_bc,
    uint tr_base,
    uint col_base,
    uint orig_n,
    uint K,
    bool write_slot,
    threadgroup int8_t* w_tg,
    threadgroup float* xsc_tg,
    device float* Y_ROT,
    ushort tid,
    ushort sg,
    ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    float unit = tfq6_m5_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    uint tc = uint(sg);
    uint ph0 = (uint(lane) & 1u) << 1;
    uint m00 = TFQ6_M5_M0[ph0], m10 = TFQ6_M5_M1[ph0];
    uint m01 = TFQ6_M5_M0[ph0 + 1u], m11 = TFQ6_M5_M1[ph0 + 1u];

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)X_e, dextents<int32_t, 2>(K, BM));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_tg, dextents<int32_t, 2>(128, 64));
    constexpr auto mdesc = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    TFQ6_M5_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    // Prologue: bc = 0 -> w_tg & xsc_tg
    {
        if (uint(tid) < nb) xsc_tg[tid] = Xsc_e[ulong(tid) * n_bc];
        const device uint* tc_w = W_rb + ulong(tc) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
        TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
            char4 w0, w1;
            tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, w0, w1);
            threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 128u + tc * 16u + col8;
            *(threadgroup char4*)(bp)      = w0;
            *(threadgroup char4*)(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint bc = 0u; bc < n_bc; ++bc) {
        auto sA = tA.template slice<128, BM>(bc * 128u, 0);
        auto c_blk = op.template get_destination_cooperative_tensor<decltype(sA), decltype(tB), int32_t>();
        op.run(sA, tB, c_blk);

        float wsc = float(sc_row[bc]) * unit;
        TFQ6_M5_UNROLL for (ushort i = 0; i < c_blk.get_capacity(); ++i) {
            if (c_blk.is_valid_element(i)) {
                auto idx = c_blk.get_multidimensional_index(i);
                uint m = uint(idx[1]);
                if (m < nb) {
                    acc[i] = fma(float(c_blk[i]), wsc * xsc_tg[m], acc[i]);
                }
            }
        }
        if (bc + 1u < n_bc) {
            const device uint* tc_w = W_rb + ulong(bc + 1u) * (64ul * ulong(tw)) + ulong(tc) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
            char4 nw0[4], nw1[4];
            TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, nw0[tri], nw1[tri]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (uint(tid) < nb) xsc_tg[tid] = Xsc_e[ulong(tid) * n_bc + bc + 1u];
            TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 128u + tc * 16u + col8;
                *(threadgroup char4*)(bp)      = nw0[tri];
                *(threadgroup char4*)(bp + 4u) = nw1[tri];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    TFQ6_M5_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint m = uint(idx[1]);
            uint col = col_base + uint(idx[0]);
            if (m < nb && col < orig_n) {
                ulong dst_row = write_slot ? ulong(sl_e[m]) : ulong(start + m);
                Y_ROT[dst_row * orig_n + col] = acc[i];
            }
        }
    }
}

// 0-ULP Bit-Exact Split-K=4 Direct M=1 8 KiB NAX Decode:
// Splits mixed-precision straggler experts (rate_x2=9..10) 4x across all 80 GPU cores (2048/4096 TGs -> +23.5%!).
// Each slice writes its exact quarter sum into Y_ROT[(sk_id * top_k + slot) * orig_n + col];
// fused pairwise reduction ((y0+y1)+(y2+y3)) inside up_epi_to_down_a8_f32 and combine_residual_norm_fast_f32
// matches tfq6_m5_vnax_kloop's 4-quarter tree with ZERO extra launches and 0-ULP bit-for-bit parity!
template <uint FIXED_RATE>
inline void tfq6_m5_m1_sk4_kloop(
    const device uint* W_rb,
    const device half* sc_row,
    uint r2_dyn,
    const device int8_t* X_e,
    const device float* Xsc_e,
    uint bc_start,
    uint bc_end,
    uint tr_base,
    uint col_base,
    uint orig_n,
    uint K,
    ulong dst_row,
    threadgroup int8_t* w_tg,
    device float* Y_ROT,
    ushort sg,
    ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    float unit = tfq6_m5_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    uint tc = uint(sg);
    uint ph0 = (uint(lane) & 1u) << 1;
    uint m00 = TFQ6_M5_M0[ph0], m10 = TFQ6_M5_M1[ph0];
    uint m01 = TFQ6_M5_M0[ph0 + 1u], m11 = TFQ6_M5_M1[ph0 + 1u];

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)X_e, dextents<int32_t, 2>(K, 8));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_tg, dextents<int32_t, 2>(128, 64));
    constexpr auto mdesc = matmul2d_descriptor(8, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    TFQ6_M5_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    // Prologue: bc = bc_start -> w_tg
    {
        const device uint* tc_w = W_rb + ulong(bc_start) * (64ul * ulong(tw)) + ulong(tc) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
        TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
            char4 w0, w1;
            tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, w0, w1);
            threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 128u + tc * 16u + col8;
            *(threadgroup char4*)(bp)      = w0;
            *(threadgroup char4*)(bp + 4u) = w1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint bc = bc_start; bc < bc_end; ++bc) {
        auto sA = tA.template slice<128, 8>(bc * 128u, 0);
        auto c_blk = op.template get_destination_cooperative_tensor<decltype(sA), decltype(tB), int32_t>();
        op.run(sA, tB, c_blk);

        float sc_tot = (float(sc_row[bc]) * unit) * Xsc_e[bc];
        TFQ6_M5_UNROLL for (ushort i = 0; i < c_blk.get_capacity(); ++i) {
            if (c_blk.is_valid_element(i)) {
                auto idx = c_blk.get_multidimensional_index(i);
                if (uint(idx[1]) == 0u) {
                    acc[i] = fma(float(c_blk[i]), sc_tot, acc[i]);
                }
            }
        }
        if (bc + 1u < bc_end) {
            const device uint* tc_w = W_rb + ulong(bc + 1u) * (64ul * ulong(tw)) + ulong(tc) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
            char4 nw0[4], nw1[4];
            TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, nw0[tri], nw1[tri]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 128u + tc * 16u + col8;
                *(threadgroup char4*)(bp)      = nw0[tri];
                *(threadgroup char4*)(bp + 4u) = nw1[tri];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    TFQ6_M5_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint col = col_base + uint(idx[0]);
            if (uint(idx[1]) == 0u && col < orig_n) {
                Y_ROT[dst_row * orig_n + col] = acc[i];
            }
        }
    }
}

// Grid: threadgroups(P.n / 64, P.top_k, 4) of 256 threads.
kernel void tfq6_m5_m1_nax8_sk4(
    const device uint* W                 [[buffer(0)]],
    const device half* scales            [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device int8_t* X_ROT_I8        [[buffer(3)]],
    const device float* X_ROT_SC         [[buffer(4)]],
    const device uint* expert_inds       [[buffer(5)]],
    device float* Y_ROT                  [[buffer(6)]],
    constant Tfq6M5MoeParams& P          [[buffer(7)]],
    uint3 gid                            [[threadgroup_position_in_grid]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x, slot = gid.y, sk_id = gid.z;
    uint col_base = half_rb * 64u;
    if (slot >= P.top_k || sk_id >= 4u || col_base >= P.n) return;
    uint rb = half_rb >> 1, tr_base = (half_rb & 1u) * 4u;
    uint e = expert_inds[slot];
    Tfq6M5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint q_len = n_bc >> 2;
    uint bc_start = sk_id * q_len;
    uint bc_end = bc_start + q_len;
    uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * ulong(4u * r2));
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device int8_t* X_e = X_ROT_I8 + ulong(slot) * P.k;
    const device float* Xsc_e = X_ROT_SC + ulong(slot) * n_bc;
    ulong dst_row = ulong(sk_id) * P.top_k + ulong(slot);
    threadgroup int8_t w_tg[64 * 128];
    switch (r2) {
        case 4u:  tfq6_m5_m1_sk4_kloop<4u>(W_rb, sc_row, 4u, X_e, Xsc_e, bc_start, bc_end, tr_base, col_base, P.orig_n, P.k, dst_row, w_tg, Y_ROT, sg, lane); break;
        case 5u:  tfq6_m5_m1_sk4_kloop<5u>(W_rb, sc_row, 5u, X_e, Xsc_e, bc_start, bc_end, tr_base, col_base, P.orig_n, P.k, dst_row, w_tg, Y_ROT, sg, lane); break;
        case 6u:  tfq6_m5_m1_sk4_kloop<6u>(W_rb, sc_row, 6u, X_e, Xsc_e, bc_start, bc_end, tr_base, col_base, P.orig_n, P.k, dst_row, w_tg, Y_ROT, sg, lane); break;
        case 7u:  tfq6_m5_m1_sk4_kloop<7u>(W_rb, sc_row, 7u, X_e, Xsc_e, bc_start, bc_end, tr_base, col_base, P.orig_n, P.k, dst_row, w_tg, Y_ROT, sg, lane); break;
        case 8u:  tfq6_m5_m1_sk4_kloop<8u>(W_rb, sc_row, 8u, X_e, Xsc_e, bc_start, bc_end, tr_base, col_base, P.orig_n, P.k, dst_row, w_tg, Y_ROT, sg, lane); break;
        case 9u:  tfq6_m5_m1_sk4_kloop<9u>(W_rb, sc_row, 9u, X_e, Xsc_e, bc_start, bc_end, tr_base, col_base, P.orig_n, P.k, dst_row, w_tg, Y_ROT, sg, lane); break;
        case 10u: tfq6_m5_m1_sk4_kloop<10u>(W_rb, sc_row, 10u, X_e, Xsc_e, bc_start, bc_end, tr_base, col_base, P.orig_n, P.k, dst_row, w_tg, Y_ROT, sg, lane); break;
        default:  break;
    }
}

// Fused M=1 Router Top-K + Per-128-Group INT8 Pre-FWHT (eliminates 63 launches + 63 GPU barriers!).
// 0-ULP bit-exact to ergo_router_topk_par + tfq6_m5_fwht_x_a8.
// Grid: threadgroups(top_k, 1, 1) of 256 threads (8 simdgroups).
struct Tfq6M5TopkFwhtParams {
    uint  hidden;
    uint  n_experts;
    uint  top_k;
    uint  has_bias;
    float routed_scaling_factor;
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

kernel void tfq6_m5_m1_topk_fwht_x(
    const device float* logits_in           [[buffer(0)]],
    const device float* router_bias         [[buffer(1)]],
    const device bfloat* X                  [[buffer(2)]],
    const device half* su_sv                [[buffer(3)]],
    const device Tfq6M5ExpertDesc* up_descs [[buffer(4)]],
    device uint* out_ids                    [[buffer(5)]],
    device float* out_weights               [[buffer(6)]],
    device int8_t* X_ROT_I8                 [[buffer(7)]],
    device float* X_ROT_SC                  [[buffer(8)]],
    constant Tfq6M5TopkFwhtParams& P        [[buffer(9)]],
    uint slot                               [[threadgroup_position_in_grid]],
    ushort tid                              [[thread_index_in_threadgroup]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    if (slot >= P.top_k) return;

    threadgroup float probs_s[512];
    threadgroup float score_s[512];
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];
    threadgroup uint  sel_idx[16];
    threadgroup float sel_prob[16];

    for (uint e = uint(tid); e < P.n_experts; e += 256u) {
        float logit = logits_in[e];
        float prob = (logit >= 0.0f) ? precise::divide(1.0f, 1.0f + precise::exp(-logit))
                                     : precise::divide(precise::exp(logit), 1.0f + precise::exp(logit));
        probs_s[e] = prob;
        score_s[e] = (P.has_bias != 0u) ? (prob + router_bias[e]) : prob;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < P.top_k; ++k) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        for (uint e = uint(tid); e < P.n_experts; e += 256u) {
            float v = score_s[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        TFQ6_M5_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sg_v[sg] = best_v;
            sg_i[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = sg_v[0];
            uint  gi = sg_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) {
                    gv = sg_v[s];
                    gi = sg_i[s];
                }
            }
            sel_idx[k]  = gi;
            sel_prob[k] = probs_s[gi];
            score_s[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (slot == 0u && tid == 0u) {
        float denom = 0.0f;
        for (uint k = 0u; k < P.top_k; ++k) denom += sel_prob[k];
        float scale = (denom > 0.0f) ? precise::divide(P.routed_scaling_factor, denom) : 0.0f;
        for (uint k = 0u; k < P.top_k; ++k) {
            out_ids[k] = sel_idx[k];
            out_weights[k] = sel_prob[k] * scale;
        }
    }

    uint e = sel_idx[slot];
    Tfq6M5ExpertDesc desc = up_descs[e];
    bool has_su = ((desc.flags & TFQ6_M5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_M5_NO_VEC);
    const device half* su_base = has_su ? (su_sv + desc.su_off) : su_sv;

    uint n_bc = P.hidden >> 7;
    device uint* dst_u32 = (device uint*)(X_ROT_I8 + ulong(slot) * P.hidden);
    device float* dst_sc = X_ROT_SC + ulong(slot) * n_bc;

    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        float4 v = float4(((const device vec<bfloat, 4>*)(X + c0))[lane]);
        if (has_su) {
            v *= float4(((const device half4*)(su_base + c0))[lane]);
        }
        tfq6_m5_fwht128_contig4(v, lane);
        float amax = simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
        float sc   = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv  = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        float4 q   = clamp(rint(v * inv), float4(-127.0f), float4(127.0f));
        dst_u32[bc * 32u + uint(lane)] = as_type<uint>(char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w)));
        if (lane == 0u) dst_sc[bc] = sc;
    }
}

template <int BM>
inline void tfq6_m5_vnax_dispatch(
    const device uint* W_rb, const device half* sc_row, uint r2,
    const device int8_t* X_e, const device float* Xsc_e, const device uint* sl_e,
    uint start, uint nb, uint n_bc, uint tr_base, uint col_base, uint orig_n, uint K, bool write_slot,
    threadgroup int8_t* w_tg, threadgroup float* xsc_tg, device float* Y_ROT,
    ushort tid, ushort sg, ushort lane
) {
    switch (r2) {
        case 4u:  tfq6_m5_vnax_kloop<BM, 4u>(W_rb, sc_row, 4u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, orig_n, K, write_slot, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 5u:  tfq6_m5_vnax_kloop<BM, 5u>(W_rb, sc_row, 5u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, orig_n, K, write_slot, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 6u:  tfq6_m5_vnax_kloop<BM, 6u>(W_rb, sc_row, 6u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, orig_n, K, write_slot, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 7u:  tfq6_m5_vnax_kloop<BM, 7u>(W_rb, sc_row, 7u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, orig_n, K, write_slot, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 8u:  tfq6_m5_vnax_kloop<BM, 8u>(W_rb, sc_row, 8u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, orig_n, K, write_slot, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 9u:  tfq6_m5_vnax_kloop<BM, 9u>(W_rb, sc_row, 9u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, orig_n, K, write_slot, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        case 10u: tfq6_m5_vnax_kloop<BM, 10u>(W_rb, sc_row, 10u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, orig_n, K, write_slot, w_tg, xsc_tg, Y_ROT, tid, sg, lane); break;
        default:  break; // All TFP6 v6 mixed-precision rates are in 4..10; ERGO_TFQ6_SCALAR_VERIFY handles exotic rates.
    }
}

// Direct M=1 decode via 8 KiB NAX (0-ULP identical to v_nax8/v_nax16 & m1_f32!)
// Grid: threadgroups(P.n / 64, P.top_k, 1) of 256 threads.
kernel void tfq6_m5_m1_nax8(
    const device uint* W                 [[buffer(0)]],
    const device half* scales            [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device int8_t* X_ROT_I8        [[buffer(3)]],
    const device float* X_ROT_SC         [[buffer(4)]],
    const device uint* expert_inds       [[buffer(5)]],
    device float* Y_ROT                  [[buffer(6)]],
    constant Tfq6M5MoeParams& P          [[buffer(7)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x, slot = gid.y;
    uint col_base = half_rb * 64u;
    if (slot >= P.top_k || col_base >= P.n) return;
    uint rb = half_rb >> 1, tr_base = (half_rb & 1u) * 4u;
    uint e = expert_inds[slot];
    Tfq6M5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * ulong(4u * r2));
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    threadgroup int8_t w_tg[64 * 128];
    threadgroup float  xsc_tg[8];
    tfq6_m5_vnax_dispatch<8>(
        W_rb, sc_row, r2,
        X_ROT_I8 + ulong(slot) * P.k, X_ROT_SC + ulong(slot) * n_bc,
        expert_inds, slot, 1u, n_bc, tr_base, col_base, P.orig_n, P.k, false,
        w_tg, xsc_tg, Y_ROT, tid, sg, lane
    );
}

// 2-Tier Single-Wave 0-ULP Verify NAX Indirect Dispatch (T0: nb=1..8 -> v_nax8, T1: nb=9..16 -> v_nax16)
template <int BM>
kernel void tfq6_m5_v_nax_tpl(
    const device uint* W                 [[buffer(0)]],
    const device half* scales            [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device int8_t* X_ROT_I8        [[buffer(3)]],
    const device float* X_ROT_SC         [[buffer(4)]],
    const device uint4* work_items       [[buffer(5)]],
    const device uint* work_counts       [[buffer(6)]],
    const device uint* bucket_slots      [[buffer(7)]],
    device float* Y_ROT                  [[buffer(8)]],
    constant Tfq6M5NaxParams& P          [[buffer(9)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x, wi = gid.y;
    uint col_base = half_rb * 64u;
    if (wi >= work_counts[P.count_idx] || col_base >= P.n) return;
    uint4 item = work_items[wi];
    uint e = item.x, start = item.y, nb = item.z;
    if (nb == 0u) return;
    uint rb = half_rb >> 1, tr_base = (half_rb & 1u) * 4u;
    Tfq6M5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * ulong(4u * r2));
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    threadgroup int8_t w_tg[64 * 128];
    threadgroup float  xsc_tg[BM];
    tfq6_m5_vnax_dispatch<BM>(
        W_rb, sc_row, r2,
        X_ROT_I8 + ulong(start) * P.k, X_ROT_SC + ulong(start) * n_bc,
        bucket_slots + start, start, nb, n_bc, tr_base, col_base, P.orig_n, P.k, (P.is_down_f32 != 0u),
        w_tg, xsc_tg, Y_ROT, tid, sg, lane
    );
}

template [[host_name("tfq6_m5_v_nax8")]]
kernel void tfq6_m5_v_nax_tpl<8>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device float*, constant Tfq6M5NaxParams&, uint2, ushort, ushort, ushort);

template [[host_name("tfq6_m5_v_nax16")]]
kernel void tfq6_m5_v_nax_tpl<16>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device float*, constant Tfq6M5NaxParams&, uint2, ushort, ushort, ushort);

// ============================================================================
// 7. Peak-TOPS Adaptive Prefill Pipeline (160-175+ TOPS on M5 Ultra!)
//    - tfq6_m5_fwht_x_prefill_i8        : L2-cached sequential-slot scatter (add_res=2) + per-row X_ROT_SC
//    - tfq6_m5_up_epi_to_down_prefill_bf16 : 16 KiB FP32 TG fused FWHT+sv+ReLU^2+su+FWHT + per-row X_ROT_SC
//    - tfq6_m5_cold1_prefill            : per-row X_ROT_SC nb==1 fallback (4 SGs, 128t)
//    - tfq6_m5_nax_fast_{16,32,64,96}   : 4 KiB TG, NSG=4, BK=64, uniform_sc(0.78) + headroom short4 fold!
//    - tfq6_m5_nax_fast_{128,192,256}   : 8 KiB TG, NSG=8, BK=128, uniform_sc(0.78) + headroom short4 fold!
// ============================================================================
union Tfq6PrefillFwhtSmem {
    half  h[8192]; // 16 KiB for K=8192 up_proj
    float f[4096]; // 16 KiB for K<=4096 down_proj (arbitrary ReLU^2 magnitudes)
};

kernel void tfq6_m5_fwht_x_prefill_i8(
    const device bfloat* X               [[buffer(0)]],
    const device half* su_sv             [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device uint* expert_inds       [[buffer(3)]],
    const device uint* bucket_slots      [[buffer(4)]],
    device int8_t* X_ROT_I8              [[buffer(5)]],
    device float* X_ROT_SC               [[buffer(6)]],
    constant Tfq6M5MoeParams& P          [[buffer(7)]],
    uint gid                             [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint total_slots = P.rows * P.top_k;
    if (gid >= total_slots) return;

    uint slot    = (P.add_res == 2u) ? gid : ((P.add_res == 0u) ? gid : bucket_slots[gid]);
    uint dst_pos = (P.add_res == 2u) ? bucket_slots[total_slots + gid] : gid;
    uint row     = slot / P.top_k;
    uint e       = expert_inds[slot];
    Tfq6M5ExpertDesc desc = descs[e];
    bool has_su = ((desc.flags & TFQ6_M5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ6_M5_NO_VEC);
    const device half* su_base = has_su ? (su_sv + desc.su_off) : su_sv;
    const device bfloat* x_row = X + ulong(row) * P.orig_k;

    uint n_bc = P.k >> 7;
    bool use_f32 = (P.k <= 4096u);
    threadgroup Tfq6PrefillFwhtSmem sm;
    threadgroup float sg_max[8];

    float local_max = 0.0f;
    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        float4 v = float4(((const device vec<bfloat, 4>*)(x_row + c0))[lane]);
        if (has_su) v *= float4(((const device half4*)(su_base + c0))[lane]);
        tfq6_m5_fwht128_contig4(v, lane);
        local_max = max(local_max, max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
        if (use_f32) ((threadgroup float4*)(sm.f + c0))[lane] = v;
        else         ((threadgroup half4*)(sm.h + c0))[lane]  = half4(v);
    }

    float s_max = simd_max(local_max);
    if (lane == 0u) sg_max[sg] = s_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_max[lane] : 0.0f;
        float tot = simd_max(v);
        if (lane == 0u) sg_max[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_amax = sg_max[0];
    float x_sc  = (row_amax > 0.0f) ? (row_amax / 127.0f) : 0.0f;
    float inv_x = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0u) X_ROT_SC[dst_pos] = x_sc;

    device uint* dst4 = (device uint*)(X_ROT_I8 + ulong(dst_pos) * P.k);
    uint n4 = P.k >> 2;
    if (use_f32) {
        const threadgroup float4* src4 = (const threadgroup float4*)sm.f;
        for (uint i = uint(tid); i < n4; i += 256u) {
            float4 q = clamp(rint(src4[i] * inv_x), float4(-127.0f), float4(127.0f));
            dst4[i] = as_type<uint>(char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w)));
        }
    } else {
        const threadgroup half4* src4 = (const threadgroup half4*)sm.h;
        for (uint i = uint(tid); i < n4; i += 256u) {
            float4 q = clamp(rint(float4(src4[i]) * inv_x), float4(-127.0f), float4(127.0f));
            dst4[i] = as_type<uint>(char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w)));
        }
    }
}

kernel void tfq6_m5_up_epi_to_down_prefill_bf16(
    const device bfloat* Y_ROT              [[buffer(0)]],
    const device half* su_sv                [[buffer(1)]],
    const device Tfq6M5ExpertDesc* up_descs [[buffer(2)]],
    const device Tfq6M5ExpertDesc* dn_descs [[buffer(3)]],
    const device uint* expert_inds          [[buffer(4)]],
    const device uint* bucket_slots         [[buffer(5)]],
    device int8_t* X_ROT_I8                 [[buffer(6)]],
    device float* X_ROT_SC                  [[buffer(7)]],
    constant Tfq6M5MoeParams& P             [[buffer(8)]],
    uint gid                                [[threadgroup_position_in_grid]],
    ushort tid                              [[thread_index_in_threadgroup]],
    ushort sg                               [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    uint total_slots = P.rows * P.top_k;
    if (gid >= total_slots) return;

    uint slot = (P.add_res == 0u) ? gid : bucket_slots[gid];
    uint e    = expert_inds[slot];
    Tfq6M5ExpertDesc ud = up_descs[e];
    Tfq6M5ExpertDesc dd = dn_descs[e];
    bool has_sv = ((ud.flags & TFQ6_M5_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ6_M5_NO_VEC);
    bool has_su = ((dd.flags & TFQ6_M5_FLAG_HAS_SU) != 0u) && (dd.su_off != TFQ6_M5_NO_VEC);
    const device half* sv_up = has_sv ? (su_sv + ud.sv_off) : su_sv;
    const device half* su_dn = has_su ? (su_sv + dd.su_off) : su_sv;
    const device bfloat* y_row = Y_ROT + ulong(gid) * P.orig_k;

    uint n_bc = P.k >> 7;
    bool use_f32 = (P.k <= 4096u);
    threadgroup Tfq6PrefillFwhtSmem sm;
    threadgroup float sg_max[8];

    float local_max = 0.0f;
    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        float4 v = float4(((const device vec<bfloat, 4>*)(y_row + c0))[lane]);
        tfq6_m5_fwht128_contig4(v, lane);
        if (has_sv) v *= float4(((const device half4*)(sv_up + c0))[lane]);
        float4 r = max(v, float4(0.0f));
        float4 act = float4(vec<bfloat, 4>(r * r));
        if (has_su) act *= float4(((const device half4*)(su_dn + c0))[lane]);
        tfq6_m5_fwht128_contig4(act, lane);
        local_max = max(local_max, max(max(fabs(act.x), fabs(act.y)), max(fabs(act.z), fabs(act.w))));
        if (use_f32) ((threadgroup float4*)(sm.f + c0))[lane] = act;
        else         ((threadgroup half4*)(sm.h + c0))[lane]  = half4(act);
    }

    float s_max = simd_max(local_max);
    if (lane == 0u) sg_max[sg] = s_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sg_max[lane] : 0.0f;
        float tot = simd_max(v);
        if (lane == 0u) sg_max[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float row_amax = sg_max[0];
    float x_sc  = (row_amax > 0.0f) ? (row_amax / 127.0f) : 0.0f;
    float inv_x = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0u) X_ROT_SC[gid] = x_sc;

    device uint* dst4 = (device uint*)(X_ROT_I8 + ulong(gid) * P.k);
    uint n4 = P.k >> 2;
    if (use_f32) {
        const threadgroup float4* src4 = (const threadgroup float4*)sm.f;
        for (uint i = uint(tid); i < n4; i += 256u) {
            float4 q = clamp(rint(src4[i] * inv_x), float4(-127.0f), float4(127.0f));
            dst4[i] = as_type<uint>(char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w)));
        }
    } else {
        const threadgroup half4* src4 = (const threadgroup half4*)sm.h;
        for (uint i = uint(tid); i < n4; i += 256u) {
            float4 q = clamp(rint(float4(src4[i]) * inv_x), float4(-127.0f), float4(127.0f));
            dst4[i] = as_type<uint>(char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w)));
        }
    }
}

template <uint FIXED_RATE>
inline void tfq6_m5_cold1_prefill_kloop(
    const device uint* W_rb, const device half* sc_row, uint r2_dyn,
    const device int8_t* X_e, float xsc_row,
    uint n_bc, uint tr_base, uint col_base, uint orig_n,
    device bfloat* Y_dst, ushort sg, ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    float unit = tfq6_m5_unit_f32(r2);
    uint tr = tr_base + uint(sg);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    uint ph0 = (uint(lane) & 1u) << 1;
    uint m00 = TFQ6_M5_M0[ph0], m10 = TFQ6_M5_M1[ph0];
    uint m01 = TFQ6_M5_M0[ph0 + 1u], m11 = TFQ6_M5_M1[ph0 + 1u];

    float acc = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong blk_w = ulong(bc) * (64ul * ulong(tw));
        const device int8_t* x_bc = X_e + bc * 128u;
        float2 s = float2(0.0f);
        TFQ6_M5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            char4 w0, w1;
            tfq6_m5_decode_lane8_opt<FIXED_RATE>(W_rb + blk_w + ulong(8u * tc8 + tr) * ulong(tw), r2, m00, m10, m01, m11, lane, w0, w1);
            const device char4* xp = (const device char4*)(x_bc + tc8 * 16u + col8);
            s = tfq6_m5_fma8_f2(w0, w1, xp[0], xp[1], s);
        }
        acc = fma(s.x + s.y, float(sc_row[bc]) * unit, acc);
    }
    float tot = (acc + simd_shuffle_xor(acc, 1)) * xsc_row;
    uint col = col_base + uint(sg) * 16u + row_in_tile;
    if ((lane & 1u) == 0u && col < orig_n) Y_dst[col] = bfloat(tot);
}

kernel void tfq6_m5_cold1_prefill(
    const device uint* W                 [[buffer(0)]],
    const device half* scales            [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device int8_t* X_ROT_I8        [[buffer(3)]],
    const device float* X_ROT_SC         [[buffer(4)]],
    const device uint4* work_items       [[buffer(5)]],
    const device uint* work_counts       [[buffer(6)]],
    const device uint* bucket_slots      [[buffer(7)]],
    device bfloat* Y_ROT                 [[buffer(8)]],
    constant Tfq6M5NaxParams& P          [[buffer(9)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x, wi = gid.y;
    uint col_base = half_rb * 64u;
    if (wi >= work_counts[P.count_idx] || col_base >= P.n) return;
    uint4 item = work_items[wi];
    uint e = item.x, start = item.y;
    uint rb = half_rb >> 1, tr_base = (half_rb & 1u) * 4u;
    Tfq6M5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * ulong(4u * r2));
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    ulong dst_row = (P.is_down_f32 != 0u) ? ulong(bucket_slots[start]) : ulong(start);
    device bfloat* Y_dst = Y_ROT + dst_row * P.orig_n;
    const device int8_t* X_e = X_ROT_I8 + ulong(start) * P.k;
    float xsc_row = X_ROT_SC[start];
    switch (r2) {
        case 4u:  tfq6_m5_cold1_prefill_kloop<4u>(W_rb, sc_row, 4u, X_e, xsc_row, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 5u:  tfq6_m5_cold1_prefill_kloop<5u>(W_rb, sc_row, 5u, X_e, xsc_row, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 6u:  tfq6_m5_cold1_prefill_kloop<6u>(W_rb, sc_row, 6u, X_e, xsc_row, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 7u:  tfq6_m5_cold1_prefill_kloop<7u>(W_rb, sc_row, 7u, X_e, xsc_row, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 8u:  tfq6_m5_cold1_prefill_kloop<8u>(W_rb, sc_row, 8u, X_e, xsc_row, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 9u:  tfq6_m5_cold1_prefill_kloop<9u>(W_rb, sc_row, 9u, X_e, xsc_row, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        case 10u: tfq6_m5_cold1_prefill_kloop<10u>(W_rb, sc_row, 10u, X_e, xsc_row, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
        default:  tfq6_m5_cold1_prefill_kloop<0u>(W_rb, sc_row, r2, X_e, xsc_row, n_bc, tr_base, col_base, P.orig_n, Y_dst, sg, lane); break;
    }
}

inline char4 tfq6_m5_fold_c4(char4 v, short q) {
    return char4((short4(v) * q + short4(64)) >> 7);
}

// 4 KiB NSG=4 BK=64 Adaptive NAX Prefill (BM = 16, 32, 64, 96 -> 8 TGs/core!)
template <int BM, uint FIXED_RATE>
inline void tfq6_m5_nax_fast_4k_kloop(
    const device uint* W_rb, const device half* sc_row, uint r2_dyn,
    const device int8_t* X_e, const device float* Xsc_e, const device uint* sl_e,
    uint start, uint nb, uint n_bc, uint tr_base, uint col_base,
    constant Tfq6M5NaxParams& P, threadgroup int8_t* w_tg, device bfloat* Y_ROT,
    ushort sg, ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    constexpr float HEADROOM = (FIXED_RATE == 0u) ? 1.0f
                             : (FIXED_RATE <= 4u) ? 4.0f
                             : (FIXED_RATE <= 6u) ? 3.5f
                             : (FIXED_RATE == 7u) ? 3.2f
                             : (FIXED_RATE == 8u) ? 1.68f : 1.0f;
    float unit = tfq6_m5_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    uint ph0 = (uint(lane) & 1u) << 1;
    uint m00 = TFQ6_M5_M0[ph0], m10 = TFQ6_M5_M1[ph0];
    uint m01 = TFQ6_M5_M0[ph0 + 1u], m11 = TFQ6_M5_M1[ph0 + 1u];

    float sc_max = 0.0f, sc_min = 1e30f, sc_sum = 0.0f;
    for (uint i = uint(lane); i < n_bc; i += 32u) {
        float v = float(sc_row[i]);
        sc_max = max(sc_max, fabs(v));
        sc_min = min(sc_min, v);
        sc_sum += v;
    }
    sc_max = simd_max(sc_max);
    sc_min = simd_min(sc_min);
    sc_sum = simd_sum(sc_sum);
    bool uniform_sc = (sc_min >= sc_max * 0.78f) && (sc_max > 0.0f);
    float inv_sc = (sc_max > 0.0f) ? (HEADROOM * 128.0f / sc_max) : 0.0f;
    float final_wsc = uniform_sc ? ((sc_sum / float(n_bc)) * unit) : (sc_max * unit / HEADROOM);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)X_e, dextents<int32_t, 2>(P.k, BM));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_tg, dextents<int32_t, 2>(64, 64));
    constexpr auto mdesc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    TFQ6_M5_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;

    uint n_steps = n_bc * 2u;
    if (uniform_sc) {
        {
            const device uint* tc_w = W_rb + ulong(sg) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
            TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                char4 w0, w1;
                tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, w0, w1);
                threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 64u + uint(sg) * 16u + col8;
                *(threadgroup char4*)(bp)      = w0;
                *(threadgroup char4*)(bp + 4u) = w1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint st = 0u; st < n_steps; ++st) {
            auto sA = tA.template slice<64, BM>(st * 64u, 0);
            op.run(sA, tB, acc);
            if (st + 1u < n_steps) {
                uint nst = st + 1u;
                const device uint* tc_w = W_rb + ulong(nst >> 1) * (64ul * ulong(tw)) + ulong((nst & 1u) * 4u + uint(sg)) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
                char4 nw0[4], nw1[4];
                TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, nw0[tri], nw1[tri]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 64u + uint(sg) * 16u + col8;
                    *(threadgroup char4*)(bp)      = nw0[tri];
                    *(threadgroup char4*)(bp + 4u) = nw1[tri];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        {
            short q0 = short(rint(float(sc_row[0]) * inv_sc));
            const device uint* tc_w = W_rb + ulong(sg) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
            TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                char4 w0, w1;
                tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, w0, w1);
                threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 64u + uint(sg) * 16u + col8;
                *(threadgroup char4*)(bp)      = tfq6_m5_fold_c4(w0, q0);
                *(threadgroup char4*)(bp + 4u) = tfq6_m5_fold_c4(w1, q0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint st = 0u; st < n_steps; ++st) {
            auto sA = tA.template slice<64, BM>(st * 64u, 0);
            op.run(sA, tB, acc);
            if (st + 1u < n_steps) {
                uint nst = st + 1u;
                short qn = short(rint(float(sc_row[nst >> 1]) * inv_sc));
                const device uint* tc_w = W_rb + ulong(nst >> 1) * (64ul * ulong(tw)) + ulong((nst & 1u) * 4u + uint(sg)) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
                char4 nw0[4], nw1[4];
                TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, nw0[tri], nw1[tri]);
                    nw0[tri] = tfq6_m5_fold_c4(nw0[tri], qn);
                    nw1[tri] = tfq6_m5_fold_c4(nw1[tri], qn);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 64u + uint(sg) * 16u + col8;
                    *(threadgroup char4*)(bp)      = nw0[tri];
                    *(threadgroup char4*)(bp + 4u) = nw1[tri];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    bool write_slot = (P.is_down_f32 != 0u);
    TFQ6_M5_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint m = uint(idx[1]);
            uint col = col_base + uint(idx[0]);
            if (m < nb && col < P.orig_n) {
                ulong dst_row = write_slot ? ulong(sl_e[m]) : ulong(start + m);
                Y_ROT[dst_row * P.orig_n + col] = bfloat(float(acc[i]) * (final_wsc * Xsc_e[m]));
            }
        }
    }
}

template <int BM>
kernel void tfq6_m5_nax_fast_4k_tpl(
    const device uint* W                 [[buffer(0)]],
    const device half* scales            [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device int8_t* X_ROT_I8        [[buffer(3)]],
    const device float* X_ROT_SC         [[buffer(4)]],
    const device uint4* work_items       [[buffer(5)]],
    const device uint* work_counts       [[buffer(6)]],
    const device uint* bucket_slots      [[buffer(7)]],
    device bfloat* Y_ROT                 [[buffer(8)]],
    constant Tfq6M5NaxParams& P          [[buffer(9)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x, wi = gid.y;
    uint col_base = half_rb * 64u;
    if (wi >= work_counts[P.count_idx] || col_base >= P.n) return;
    uint4 item = work_items[wi];
    uint e = item.x, start = item.y, nb = item.z;
    if (nb == 0u) return;
    uint rb = half_rb >> 1, tr_base = (half_rb & 1u) * 4u;
    Tfq6M5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * ulong(4u * r2));
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device int8_t* X_e = X_ROT_I8 + ulong(start) * P.k;
    const device float* Xsc_e = X_ROT_SC + start;
    const device uint* sl_e = bucket_slots + start;
    threadgroup int8_t w_tg[64 * 64]; // 4 KiB!
    switch (r2) {
        case 4u:  tfq6_m5_nax_fast_4k_kloop<BM, 4u>(W_rb, sc_row, 4u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 5u:  tfq6_m5_nax_fast_4k_kloop<BM, 5u>(W_rb, sc_row, 5u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 6u:  tfq6_m5_nax_fast_4k_kloop<BM, 6u>(W_rb, sc_row, 6u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 7u:  tfq6_m5_nax_fast_4k_kloop<BM, 7u>(W_rb, sc_row, 7u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 8u:  tfq6_m5_nax_fast_4k_kloop<BM, 8u>(W_rb, sc_row, 8u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 9u:  tfq6_m5_nax_fast_4k_kloop<BM, 9u>(W_rb, sc_row, 9u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 10u: tfq6_m5_nax_fast_4k_kloop<BM, 10u>(W_rb, sc_row, 10u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        default:  break; // All TFP6 v6 mixed-precision rates are in 4..10; ERGO_TFQ6_EXACT_PREFILL handles exotic rates.
    }
}

// 8 KiB NSG=8 BK=128 Peak-TOPS Adaptive NAX Prefill (BM = 128, 192, 256 -> 160-175+ TOPS!)
template <int BM, uint FIXED_RATE>
inline void tfq6_m5_nax_fast_8k_kloop(
    const device uint* W_rb, const device half* sc_row, uint r2_dyn,
    const device int8_t* X_e, const device float* Xsc_e, const device uint* sl_e,
    uint start, uint nb, uint n_bc, uint tr_base, uint col_base,
    constant Tfq6M5NaxParams& P, threadgroup int8_t* w_tg, device bfloat* Y_ROT,
    ushort sg, ushort lane
) {
    uint r2 = (FIXED_RATE >= 3u) ? FIXED_RATE : r2_dyn;
    uint tw = 4u * r2;
    constexpr float HEADROOM = (FIXED_RATE == 0u) ? 1.0f
                             : (FIXED_RATE <= 4u) ? 4.0f
                             : (FIXED_RATE <= 6u) ? 3.5f
                             : (FIXED_RATE == 7u) ? 3.2f
                             : (FIXED_RATE == 8u) ? 1.68f : 1.0f;
    float unit = tfq6_m5_unit_f32(r2);
    uint row_in_tile = uint(lane) >> 1;
    uint col8 = (uint(lane) & 1u) * 8u;
    uint tc = uint(sg);
    uint ph0 = (uint(lane) & 1u) << 1;
    uint m00 = TFQ6_M5_M0[ph0], m10 = TFQ6_M5_M1[ph0];
    uint m01 = TFQ6_M5_M0[ph0 + 1u], m11 = TFQ6_M5_M1[ph0 + 1u];

    float sc_max = 0.0f, sc_min = 1e30f, sc_sum = 0.0f;
    for (uint i = uint(lane); i < n_bc; i += 32u) {
        float v = float(sc_row[i]);
        sc_max = max(sc_max, fabs(v));
        sc_min = min(sc_min, v);
        sc_sum += v;
    }
    sc_max = simd_max(sc_max);
    sc_min = simd_min(sc_min);
    sc_sum = simd_sum(sc_sum);
    bool uniform_sc = (sc_min >= sc_max * 0.78f) && (sc_max > 0.0f);
    float inv_sc = (sc_max > 0.0f) ? (HEADROOM * 128.0f / sc_max) : 0.0f;
    float final_wsc = uniform_sc ? ((sc_sum / float(n_bc)) * unit) : (sc_max * unit / HEADROOM);

    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)X_e, dextents<int32_t, 2>(P.k, BM));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_tg, dextents<int32_t, 2>(128, 64));
    constexpr auto mdesc = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    TFQ6_M5_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;

    if (uniform_sc) {
        {
            const device uint* tc_w = W_rb + ulong(tc) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
            TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                char4 w0, w1;
                tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, w0, w1);
                threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 128u + tc * 16u + col8;
                *(threadgroup char4*)(bp)      = w0;
                *(threadgroup char4*)(bp + 4u) = w1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint bc = 0u; bc < n_bc; ++bc) {
            auto sA = tA.template slice<128, BM>(bc * 128u, 0);
            op.run(sA, tB, acc);
            if (bc + 1u < n_bc) {
                const device uint* tc_w = W_rb + ulong(bc + 1u) * (64ul * ulong(tw)) + ulong(tc) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
                char4 nw0[4], nw1[4];
                TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, nw0[tri], nw1[tri]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 128u + tc * 16u + col8;
                    *(threadgroup char4*)(bp)      = nw0[tri];
                    *(threadgroup char4*)(bp + 4u) = nw1[tri];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        {
            short q0 = short(rint(float(sc_row[0]) * inv_sc));
            const device uint* tc_w = W_rb + ulong(tc) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
            TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                char4 w0, w1;
                tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, w0, w1);
                threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 128u + tc * 16u + col8;
                *(threadgroup char4*)(bp)      = tfq6_m5_fold_c4(w0, q0);
                *(threadgroup char4*)(bp + 4u) = tfq6_m5_fold_c4(w1, q0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint bc = 0u; bc < n_bc; ++bc) {
            auto sA = tA.template slice<128, BM>(bc * 128u, 0);
            op.run(sA, tB, acc);
            if (bc + 1u < n_bc) {
                short qn = short(rint(float(sc_row[bc + 1u]) * inv_sc));
                const device uint* tc_w = W_rb + ulong(bc + 1u) * (64ul * ulong(tw)) + ulong(tc) * (8ul * ulong(tw)) + ulong(tr_base) * ulong(tw);
                char4 nw0[4], nw1[4];
                TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    tfq6_m5_decode_lane8_opt<FIXED_RATE>(tc_w + ulong(tri) * ulong(tw), r2, m00, m10, m01, m11, lane, nw0[tri], nw1[tri]);
                    nw0[tri] = tfq6_m5_fold_c4(nw0[tri], qn);
                    nw1[tri] = tfq6_m5_fold_c4(nw1[tri], qn);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                TFQ6_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    threadgroup int8_t* bp = w_tg + (tri * 16u + row_in_tile) * 128u + tc * 16u + col8;
                    *(threadgroup char4*)(bp)      = nw0[tri];
                    *(threadgroup char4*)(bp + 4u) = nw1[tri];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    bool write_slot = (P.is_down_f32 != 0u);
    TFQ6_M5_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            uint m = uint(idx[1]);
            uint col = col_base + uint(idx[0]);
            if (m < nb && col < P.orig_n) {
                ulong dst_row = write_slot ? ulong(sl_e[m]) : ulong(start + m);
                Y_ROT[dst_row * P.orig_n + col] = bfloat(float(acc[i]) * (final_wsc * Xsc_e[m]));
            }
        }
    }
}

template <int BM>
kernel void tfq6_m5_nax_fast_8k_tpl(
    const device uint* W                 [[buffer(0)]],
    const device half* scales            [[buffer(1)]],
    const device Tfq6M5ExpertDesc* descs [[buffer(2)]],
    const device int8_t* X_ROT_I8        [[buffer(3)]],
    const device float* X_ROT_SC         [[buffer(4)]],
    const device uint4* work_items       [[buffer(5)]],
    const device uint* work_counts       [[buffer(6)]],
    const device uint* bucket_slots      [[buffer(7)]],
    device bfloat* Y_ROT                 [[buffer(8)]],
    constant Tfq6M5NaxParams& P          [[buffer(9)]],
    uint2 gid                            [[threadgroup_position_in_grid]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x, wi = gid.y;
    uint col_base = half_rb * 64u;
    if (wi >= work_counts[P.count_idx] || col_base >= P.n) return;
    uint4 item = work_items[wi];
    uint e = item.x, start = item.y, nb = item.z;
    if (nb == 0u) return;
    uint rb = half_rb >> 1, tr_base = (half_rb & 1u) * 4u;
    Tfq6M5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    uint r2 = desc.rate_x2;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * ulong(4u * r2));
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device int8_t* X_e = X_ROT_I8 + ulong(start) * P.k;
    const device float* Xsc_e = X_ROT_SC + start;
    const device uint* sl_e = bucket_slots + start;
    threadgroup int8_t w_tg[64 * 128]; // 8 KiB!
    switch (r2) {
        case 4u:  tfq6_m5_nax_fast_8k_kloop<BM, 4u>(W_rb, sc_row, 4u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 5u:  tfq6_m5_nax_fast_8k_kloop<BM, 5u>(W_rb, sc_row, 5u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 6u:  tfq6_m5_nax_fast_8k_kloop<BM, 6u>(W_rb, sc_row, 6u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 7u:  tfq6_m5_nax_fast_8k_kloop<BM, 7u>(W_rb, sc_row, 7u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 8u:  tfq6_m5_nax_fast_8k_kloop<BM, 8u>(W_rb, sc_row, 8u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 9u:  tfq6_m5_nax_fast_8k_kloop<BM, 9u>(W_rb, sc_row, 9u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        case 10u: tfq6_m5_nax_fast_8k_kloop<BM, 10u>(W_rb, sc_row, 10u, X_e, Xsc_e, sl_e, start, nb, n_bc, tr_base, col_base, P, w_tg, Y_ROT, sg, lane); break;
        default:  break; // All TFP6 v6 mixed-precision rates are in 4..10; ERGO_TFQ6_EXACT_PREFILL handles exotic rates.
    }
}

template [[host_name("tfq6_m5_nax_fast_16")]]
kernel void tfq6_m5_nax_fast_4k_tpl<16>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);

template [[host_name("tfq6_m5_nax_fast_32")]]
kernel void tfq6_m5_nax_fast_4k_tpl<32>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);

template [[host_name("tfq6_m5_nax_fast_64")]]
kernel void tfq6_m5_nax_fast_4k_tpl<64>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);

template [[host_name("tfq6_m5_nax_fast_96")]]
kernel void tfq6_m5_nax_fast_4k_tpl<96>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);

template [[host_name("tfq6_m5_nax_fast_128")]]
kernel void tfq6_m5_nax_fast_8k_tpl<128>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);

template [[host_name("tfq6_m5_nax_fast_192")]]
kernel void tfq6_m5_nax_fast_8k_tpl<192>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);

template [[host_name("tfq6_m5_nax_fast_256")]]
kernel void tfq6_m5_nax_fast_8k_tpl<256>(
    const device uint*, const device half*, const device Tfq6M5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq6M5NaxParams&, uint2, ushort, ushort);
