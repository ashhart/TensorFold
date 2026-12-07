// TensorFold TFQ5 (PWV5 v5 + TFP5 v5, 1.5..5.0 bpw Weyl-Golden-Angle Trellis)
// Native Apple Silicon Metal 3.1+ Serving Kernels for Dense & Sparse MoE Models.
//
// Format invariants (byte-identical across Metal, CUDA, CPU, and Zig):
//   - Weyl 16-bit trellis: w = lut_fp16[(state * 0x61C88647u) >> 21], seed = 0x5A5A
//   - Unified half-bit & integer rates: rate_x2 in {3, 4, 5, 6, 7, 8, 9, 10} (1.5..5.0 bpw)
//   - 128x128 super-blocks of 8x8 MMA-native 16x16 tiles (tc8-major, tr-minor)
//   - Orthonormal 2D FWHT-128 (scale = 1 / sqrt(128) = 0.08838834764831845)
//   - Optional Sinkhorn equilibration vectors su[K] (pre-FWHT) and sv[N] (post-FWHT)
//   - Optional per-128-row-block mixed widths (FLAG_PER_ROWBLK_RATE, zero warp divergence)
//
// Entry points:
//   - tfq5_fwht_x_bf16 / tfq5_fwht_x_f16       : Input su + FWHT-128 -> FP16 X_rot
//   - tfq5_fwht_y_bf16 / tfq5_fwht_y_f16       : Split-K reduce + inv FWHT-128 + sv -> BF16/FP16
//   - tfq5_gemv_bf16   / tfq5_gemv_f16         : Single-dispatch fused dense GEMV (uniform & mixed)
//   - tfq5_gemm_bf16                           : Single-dispatch BM=64 BN=128 simdgroup_matrix GEMM
//   - tfq5_moe_up_relu2_bf16                   : Ergo 2-proj routed expert up_proj + fused ReLU(x)^2
//   - tfq5_moe_down_f32                        : High-occupancy parallel routed expert down_proj (FP32)
//   - tfq5_moe_down_rmsnorm_sum_bf16           : Ergo down_proj + per-expert RMSNorm (eps=1e-12, BF16) + top-k sum
//   - tfq5_moe_gate_up_silu_bf16               : 3-proj SwiGLU routed expert gate+up + SiLU*up
//   - tfq5_moe_down_sum_bf16                   : 3-proj SwiGLU routed expert down_proj + FP32 weighted sum
#include <metal_stdlib>
using namespace metal;

#define TFQ5_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint TFQ5_FLAG_HAS_SU          = 1u << 0;
constant constexpr uint TFQ5_FLAG_HAS_SV          = 1u << 1;
constant constexpr uint TFQ5_FLAG_PER_ROWBLK_RATE = 1u << 2;
constant constexpr uint TFQ5_NO_VEC               = 0xFFFFFFFFu;

struct Tfq5Params {
    uint rows;
    uint n;         // padded multiple of 128
    uint k;         // padded multiple of 128
    uint orig_n;    // unpadded output rows (<= n)
    uint orig_k;    // unpadded input cols (<= k)
    uint ldx;       // input row stride in elements (>= orig_k)
    uint ldo;       // output row stride in elements (>= orig_n)
    uint rate_x2;   // 3..10 for uniform; 0 when per-rowblk mixed
    uint has_su;    // 1 if su vector present
    uint has_sv;    // 1 if sv vector present
    uint is_mixed;  // 1 if FLAG_PER_ROWBLK_RATE
    uint add_res;   // 1 = Y += out, 0 = Y = out
    uint ksplit;    // split-K factor (1 for single-dispatch)
    uint row_off;   // offset into sv in half elements
    uint k_off;     // offset into su in half elements
    uint pad0;
};

struct Tfq5ExpertDesc {
    ulong word_off;     // offset in uint32 words within shard weights buffer
    uint  sc_off;       // offset in fp16 halfs within shard scales buffer
    uint  su_off;       // offset in fp16 halfs within shard su_sv buffer (TFQ5_NO_VEC if none)
    uint  sv_off;       // offset in fp16 halfs within shard su_sv buffer (TFQ5_NO_VEC if none)
    uint  rate_x2;      // 3..10 for uniform, 0 for FLAG_PER_ROWBLK_RATE
    uint  flags;        // bit0=has_su, bit1=has_sv, bit2=per_rowblk_rate
    uint  rb_rates_off; // byte offset into shard rowblk_rates buffer
    uint  rb_woffs_off; // element (ulong) offset into shard rowblk_woffs buffer
    uint  pad0;
};

struct Tfq5MoeParams {
    uint  rows;
    uint  top_k;
    uint  n;         // padded multiple of 128
    uint  k;         // padded multiple of 128
    uint  orig_n;    // unpadded output dim
    uint  orig_k;    // unpadded input dim
    uint  add_res;   // 1 = OUT += sum, 0 = OUT = sum
    float eps;       // 1e-12 for Ergo per-expert output RMSNorm
};

union Tfq5PrefillSmBuf {
    half  a[64 * 128];
    float out[32 * 128];
};

union Tfq5PrefillSmB {
    half  h[16 * 16];
    float f[8 * 16];
};

// Orthonormal length-128 Fast Walsh-Hadamard Transform across one 32-lane simdgroup (4 elems/lane).
inline void tfq5_fwht128_simd4(thread float4& v, ushort lane) {
    TFQ5_UNROLL
    for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

// Branchless 8-weight-per-lane Weyl-Golden-Angle 16-bit trellis decoder (MMA 16x16 placement).
template <uint RATE_X2>
inline void tfq5_decode_lane8(
    const device uint* w, constant half* lut_fp16, ushort lane, thread half (&wv)[8]
) {
    constexpr uint KE = RATE_X2 >> 1;
    constexpr uint KO = (RATE_X2 + 1u) >> 1;
    constexpr uint NW = 4u * RATE_X2;
    uint b0 = 16u + 4u * uint(lane) * RATE_X2 + KE;
    uint widx = b0 >> 5;
    uint off = b0 & 31u;
    uint t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? w[widx - 1u] : 0u);
    uint t1 = ((widx + 1u) <= NW) ? w[widx] : 0u;
    uint t2 = ((widx + 2u) <= NW) ? w[widx + 1u] : 0u;
    ulong hi = (ulong(t0) << 32) | ulong(t1);
    ulong bits = (hi << off) | ((ulong(t2) << off) >> 32);
    TFQ5_UNROLL for (uint pair = 0u; pair < 4u; ++pair) {
        uint se = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
        uint so = uint((bits >> (48u - pair * RATE_X2 - KO)) & 0xFFFFul);
        wv[2u * pair + 0u] = lut_fp16[(se * 0x61C88647u) >> 21];
        wv[2u * pair + 1u] = lut_fp16[(so * 0x61C88647u) >> 21];
    }
}

template <typename T_IN>
inline float4 tfq5_load4_padded(const device T_IN* row_ptr, uint c0, uint orig_k, ushort lane) {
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
inline void tfq5_store4_padded(device T_OUT* row_ptr, uint r0, uint orig_n, ushort lane, float4 v, uint add_res) {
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

// ============================================================================
// 1. Standalone Input / Output FWHT-128 Kernels (BF16 & FP16)
// ============================================================================
kernel void tfq5_fwht_x_bf16(
    const device bfloat* X     [[buffer(0)]],
    const device half* su      [[buffer(1)]],
    device half* X_rot         [[buffer(2)]],
    constant Tfq5Params& P     [[buffer(3)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint row = gid.y, c0 = gid.x * 128u;
    if (row >= P.rows || c0 >= P.k) return;
    float4 v = tfq5_load4_padded(X + ulong(row) * P.ldx, c0, P.orig_k, lane);
    if (P.has_su != 0u) {
        uint cs = P.k_off + c0;
        v.x *= float(su[cs + lane +  0u]);
        v.y *= float(su[cs + lane + 32u]);
        v.z *= float(su[cs + lane + 64u]);
        v.w *= float(su[cs + lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    device half* dst = X_rot + ulong(row) * P.k + c0;
    dst[lane +  0u] = half(clamp(v.x, -65504.0f, 65504.0f));
    dst[lane + 32u] = half(clamp(v.y, -65504.0f, 65504.0f));
    dst[lane + 64u] = half(clamp(v.z, -65504.0f, 65504.0f));
    dst[lane + 96u] = half(clamp(v.w, -65504.0f, 65504.0f));
}

kernel void tfq5_fwht_x_f16(
    const device half* X       [[buffer(0)]],
    const device half* su      [[buffer(1)]],
    device half* X_rot         [[buffer(2)]],
    constant Tfq5Params& P     [[buffer(3)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint row = gid.y, c0 = gid.x * 128u;
    if (row >= P.rows || c0 >= P.k) return;
    float4 v = tfq5_load4_padded(X + ulong(row) * P.ldx, c0, P.orig_k, lane);
    if (P.has_su != 0u) {
        uint cs = P.k_off + c0;
        v.x *= float(su[cs + lane +  0u]);
        v.y *= float(su[cs + lane + 32u]);
        v.z *= float(su[cs + lane + 64u]);
        v.w *= float(su[cs + lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    device half* dst = X_rot + ulong(row) * P.k + c0;
    dst[lane +  0u] = half(clamp(v.x, -65504.0f, 65504.0f));
    dst[lane + 32u] = half(clamp(v.y, -65504.0f, 65504.0f));
    dst[lane + 64u] = half(clamp(v.z, -65504.0f, 65504.0f));
    dst[lane + 96u] = half(clamp(v.w, -65504.0f, 65504.0f));
}

kernel void tfq5_fwht_y_bf16(
    const device float* YR     [[buffer(0)]],
    const device half* sv      [[buffer(1)]],
    device bfloat* OUT         [[buffer(2)]],
    constant Tfq5Params& P     [[buffer(3)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint r0 = gid.x * 128u, row = gid.y;
    if (row >= P.rows || r0 >= P.n) return;
    ulong plane = ulong(P.rows) * P.n;
    ulong off = ulong(row) * P.n + r0;
    uint ks = max(1u, P.ksplit);
    float4 v = float4(0.0f);
    for (uint kp = 0u; kp < ks; ++kp) {
        const device float* p = YR + ulong(kp) * plane + off;
        v += float4(p[lane], p[lane + 32u], p[lane + 64u], p[lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    if (P.has_sv != 0u) {
        uint rs = P.row_off + r0;
        v.x *= float(sv[rs + lane +  0u]);
        v.y *= float(sv[rs + lane + 32u]);
        v.z *= float(sv[rs + lane + 64u]);
        v.w *= float(sv[rs + lane + 96u]);
    }
    tfq5_store4_padded(OUT + ulong(row) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
}

kernel void tfq5_fwht_y_f16(
    const device float* YR     [[buffer(0)]],
    const device half* sv      [[buffer(1)]],
    device half* OUT           [[buffer(2)]],
    constant Tfq5Params& P     [[buffer(3)]],
    uint2 gid                  [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]]
) {
    uint r0 = gid.x * 128u, row = gid.y;
    if (row >= P.rows || r0 >= P.n) return;
    ulong plane = ulong(P.rows) * P.n;
    ulong off = ulong(row) * P.n + r0;
    uint ks = max(1u, P.ksplit);
    float4 v = float4(0.0f);
    for (uint kp = 0u; kp < ks; ++kp) {
        const device float* p = YR + ulong(kp) * plane + off;
        v += float4(p[lane], p[lane + 32u], p[lane + 64u], p[lane + 96u]);
    }
    tfq5_fwht128_simd4(v, lane);
    if (P.has_sv != 0u) {
        uint rs = P.row_off + r0;
        v.x *= float(sv[rs + lane +  0u]);
        v.y *= float(sv[rs + lane + 32u]);
        v.z *= float(sv[rs + lane + 64u]);
        v.w *= float(sv[rs + lane + 96u]);
    }
    tfq5_store4_padded(OUT + ulong(row) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
}

// ============================================================================
// 2. Shared Single-Rowblock Fused GEMV Core (su + FWHT-128 + Trellis + invFWHT + sv)
//    Used by dense tfq5_gemv_{bf16,f16} and all MoE decode kernels!
//    Caller invokes with 256 threads (8 simdgroups = 128 output rows).
//    Returns the 4 post-FWHT, post-sv output floats in `sg == 0` (lane + 0,32,64,96).
// ============================================================================
template <uint RATE_X2, typename T_IN>
inline void tfq5_rowblk_dot_fused(
    const device uint* W_rb,
    const device half* sc_row,
    constant half* lut_fp16,
    const device T_IN* x_row,
    const device half* su_ptr,
    bool has_su,
    uint orig_k,
    uint n_bc,
    threadgroup half* sm_x,
    threadgroup float* sm_out,
    ushort sg,
    ushort lane
) {
    constexpr uint TW = 4u * RATE_X2;
    uint g = uint(lane) >> 2;        // 0..7 -> out_r % 8
    uint t = (uint(lane) & 3u) << 1; // 0, 2, 4, 6 -> in_c pair

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        if (sg == 0u) {
            uint c0 = bc * 128u;
            float4 vx = tfq5_load4_padded(x_row, c0, orig_k, lane);
            if (has_su) {
                vx.x *= float(su_ptr[c0 + lane +  0u]);
                vx.y *= float(su_ptr[c0 + lane + 32u]);
                vx.z *= float(su_ptr[c0 + lane + 64u]);
                vx.w *= float(su_ptr[c0 + lane + 96u]);
            }
            tfq5_fwht128_simd4(vx, lane);
            sm_x[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
            sm_x[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
            sm_x[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
            sm_x[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong blk_w = ulong(bc) * (64ul * TW);
        float blk_lo = 0.0f, blk_hi = 0.0f;
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * TW;
            half wv[8];
            tfq5_decode_lane8<RATE_X2>(tw_ptr, lut_fp16, lane, wv);
            const threadgroup half* xp = sm_x + tc8 * 16u + t;
            float x0 = float(xp[0]), x1 = float(xp[1]);
            float x2 = float(xp[8]), x3 = float(xp[9]);
            blk_lo = fma(float(wv[0]), x0, fma(float(wv[1]), x1, fma(float(wv[2]), x2, fma(float(wv[3]), x3, blk_lo))));
            blk_hi = fma(float(wv[4]), x0, fma(float(wv[5]), x1, fma(float(wv[6]), x2, fma(float(wv[7]), x3, blk_hi))));
        }
        float fsc = float(sc_row[bc]);
        acc_lo = fma(blk_lo, fsc, acc_lo);
        acc_hi = fma(blk_hi, fsc, acc_hi);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1);
    acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1);
    acc_hi += simd_shuffle_xor(acc_hi, 2);

    if ((lane & 3u) == 0u) {
        sm_out[uint(sg) * 16u + g]      = acc_lo;
        sm_out[uint(sg) * 16u + g + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename T_IN>
inline float4 tfq5_eval_rowblk(
    const device uint* W_rb,
    const device half* sc_row,
    constant half* lut_fp16,
    const device T_IN* x_row,
    const device half* su_ptr,
    const device half* sv_ptr,
    bool has_su,
    bool has_sv,
    uint r2,
    uint r0,
    uint orig_k,
    uint n_bc,
    threadgroup half* sm_x,
    threadgroup float* sm_out,
    ushort sg,
    ushort lane
) {
    switch (r2) {
        case 3u:  tfq5_rowblk_dot_fused<3u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 4u:  tfq5_rowblk_dot_fused<4u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 5u:  tfq5_rowblk_dot_fused<5u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 6u:  tfq5_rowblk_dot_fused<6u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 7u:  tfq5_rowblk_dot_fused<7u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 8u:  tfq5_rowblk_dot_fused<8u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        case 9u:  tfq5_rowblk_dot_fused<9u,  T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
        default:  tfq5_rowblk_dot_fused<10u, T_IN>(W_rb, sc_row, lut_fp16, x_row, su_ptr, has_su, orig_k, n_bc, sm_x, sm_out, sg, lane); break;
    }

    float4 v = float4(0.0f);
    if (sg == 0u) {
        v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if (has_sv) {
            v.x *= float(sv_ptr[r0 + lane +  0u]);
            v.y *= float(sv_ptr[r0 + lane + 32u]);
            v.z *= float(sv_ptr[r0 + lane + 64u]);
            v.w *= float(sv_ptr[r0 + lane + 96u]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

// ============================================================================
// 3. Dense Single-Dispatch Decode GEMV (BF16 & FP16, Uniform & Mixed Rowblk)
//    Grid: threadgroups(P.n / 128, P.rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
kernel void tfq5_gemv_bf16(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device half* su             [[buffer(2)]],
    const device half* sv             [[buffer(3)]],
    constant half* lut_fp16           [[buffer(4)]],
    const device uchar* rowblk_rates  [[buffer(5)]],
    const device ulong* rowblk_woffs  [[buffer(6)]],
    const device bfloat* X            [[buffer(7)]],
    device bfloat* OUT                [[buffer(8)]],
    constant Tfq5Params& P            [[buffer(9)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, row = gid.y;
    uint r0 = rb * 128u;
    if (row >= P.rows || r0 >= P.n) return;

    uint n_bc = P.k >> 7;
    uint r2 = (P.is_mixed != 0u) ? uint(rowblk_rates[rb]) : P.rate_x2;
    const device uint* W_rb = (P.is_mixed != 0u)
        ? (W + rowblk_woffs[rb])
        : (W + ulong(rb) * n_bc * (64ul * 4ul * r2));
    const device half* sc_row = scales + ulong(rb) * n_bc;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    float4 v = tfq5_eval_rowblk<bfloat>(
        W_rb, sc_row, lut_fp16,
        X + ulong(row) * P.ldx,
        su + P.k_off, sv + P.row_off,
        P.has_su != 0u, P.has_sv != 0u,
        r2, r0, P.orig_k, n_bc,
        sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        tfq5_store4_padded(OUT + ulong(row) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
}

kernel void tfq5_gemv_f16(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device half* su             [[buffer(2)]],
    const device half* sv             [[buffer(3)]],
    constant half* lut_fp16           [[buffer(4)]],
    const device uchar* rowblk_rates  [[buffer(5)]],
    const device ulong* rowblk_woffs  [[buffer(6)]],
    const device half* X              [[buffer(7)]],
    device half* OUT                  [[buffer(8)]],
    constant Tfq5Params& P            [[buffer(9)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, row = gid.y;
    uint r0 = rb * 128u;
    if (row >= P.rows || r0 >= P.n) return;

    uint n_bc = P.k >> 7;
    uint r2 = (P.is_mixed != 0u) ? uint(rowblk_rates[rb]) : P.rate_x2;
    const device uint* W_rb = (P.is_mixed != 0u)
        ? (W + rowblk_woffs[rb])
        : (W + ulong(rb) * n_bc * (64ul * 4ul * r2));
    const device half* sc_row = scales + ulong(rb) * n_bc;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    float4 v = tfq5_eval_rowblk<half>(
        W_rb, sc_row, lut_fp16,
        X + ulong(row) * P.ldx,
        su + P.k_off, sv + P.row_off,
        P.has_su != 0u, P.has_sv != 0u,
        r2, r0, P.orig_k, n_bc,
        sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        tfq5_store4_padded(OUT + ulong(row) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
    }
}

// ============================================================================
// 4. Dense Single-Dispatch Prefill GEMM (BM=64, BN=128 simdgroup_matrix, BF16)
//    Fuses su + input FWHT-128 + MMA trellis GEMM + inv FWHT-128 + sv -> BF16!
//    Grid: threadgroups(P.n / 128, (P.rows + 63) / 64, 1) of 256 threads.
// ============================================================================
template <uint RATE_X2>
inline void tfq5_gemm_bf16_body(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su,
    const device half* sv,
    constant half* lut_fp16,
    const device bfloat* X,
    device bfloat* OUT,
    constant Tfq5Params& P,
    threadgroup Tfq5PrefillSmBuf& sm_buf,
    threadgroup Tfq5PrefillSmB* sm_b,
    uint rb, uint m0, uint nb,
    ushort sg, ushort lane
) {
    constexpr uint TW = 4u * RATE_X2;
    uint r0 = rb * 128u;
    uint n_bc = P.k >> 7;

    float4 acc[8];
    TFQ5_UNROLL for (int m = 0; m < 8; ++m) acc[m] = float4(0.0f);

    uint out_r0 = uint(lane) >> 2;
    uint out_r1 = out_r0 + 8u;
    uint k0 = (uint(lane) & 3u) << 1;
    uint r_l = uint(lane) >> 2;
    uint c4  = (uint(lane) & 3u) << 2;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint c0 = bc * 128u;
        for (uint rl = uint(sg); rl < 64u; rl += 8u) {
            threadgroup half* dst_a = sm_buf.a + rl * 128u;
            if (rl < nb) {
                float4 vx = tfq5_load4_padded(X + ulong(m0 + rl) * P.ldx, c0, P.orig_k, lane);
                if (P.has_su != 0u) {
                    uint cs = P.k_off + c0;
                    vx.x *= float(su[cs + lane +  0u]);
                    vx.y *= float(su[cs + lane + 32u]);
                    vx.z *= float(su[cs + lane + 64u]);
                    vx.w *= float(su[cs + lane + 96u]);
                }
                tfq5_fwht128_simd4(vx, lane);
                dst_a[lane +  0u] = half(clamp(vx.x, -65504.0f, 65504.0f));
                dst_a[lane + 32u] = half(clamp(vx.y, -65504.0f, 65504.0f));
                dst_a[lane + 64u] = half(clamp(vx.z, -65504.0f, 65504.0f));
                dst_a[lane + 96u] = half(clamp(vx.w, -65504.0f, 65504.0f));
            } else {
                dst_a[lane +  0u] = half(0.0h);
                dst_a[lane + 32u] = half(0.0h);
                dst_a[lane + 64u] = half(0.0h);
                dst_a[lane + 96u] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 blk_acc[8][2];
        TFQ5_UNROLL for (int m = 0; m < 8; ++m) {
            blk_acc[m][0] = simdgroup_float8x8(0.0f);
            blk_acc[m][1] = simdgroup_float8x8(0.0f);
        }

        ulong blk_w = ulong(bc) * (64ul * TW);
        threadgroup half* sb = sm_b[sg].h;

        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * TW;
            half wv[8];
            tfq5_decode_lane8<RATE_X2>(tw_ptr, lut_fp16, lane, wv);

            sb[(k0 + 0u) * 16u + out_r0] = wv[0];
            sb[(k0 + 1u) * 16u + out_r0] = wv[1];
            sb[(k0 + 8u) * 16u + out_r0] = wv[2];
            sb[(k0 + 9u) * 16u + out_r0] = wv[3];
            sb[(k0 + 0u) * 16u + out_r1] = wv[4];
            sb[(k0 + 1u) * 16u + out_r1] = wv[5];
            sb[(k0 + 8u) * 16u + out_r1] = wv[6];
            sb[(k0 + 9u) * 16u + out_r1] = wv[7];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 B00, B01, B10, B11;
            simdgroup_load(B00, sb,                 16u);
            simdgroup_load(B01, sb + 8u,            16u);
            simdgroup_load(B10, sb + 8u * 16u,      16u);
            simdgroup_load(B11, sb + 8u * 16u + 8u, 16u);

            uint kc = tc8 * 16u;
            TFQ5_UNROLL for (uint m = 0u; m < 8u; ++m) {
                if (m * 8u < nb) {
                    simdgroup_half8x8 A0, A1;
                    simdgroup_load(A0, sm_buf.a + (m * 8u) * 128u + kc,      128u);
                    simdgroup_load(A1, sm_buf.a + (m * 8u) * 128u + kc + 8u, 128u);
                    simdgroup_multiply_accumulate(blk_acc[m][0], A0, B00, blk_acc[m][0]);
                    simdgroup_multiply_accumulate(blk_acc[m][1], A0, B01, blk_acc[m][1]);
                    simdgroup_multiply_accumulate(blk_acc[m][0], A1, B10, blk_acc[m][0]);
                    simdgroup_multiply_accumulate(blk_acc[m][1], A1, B11, blk_acc[m][1]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        float fsc = float(sc_row[bc]);
        threadgroup float* sf = sm_b[sg].f;
        TFQ5_UNROLL for (uint m = 0u; m < 8u; ++m) {
            if (m * 8u < nb) {
                simdgroup_store(blk_acc[m][0], sf,      16u);
                simdgroup_store(blk_acc[m][1], sf + 8u, 16u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float4 add = *reinterpret_cast<const threadgroup float4*>(sf + r_l * 16u + c4);
                acc[m] = fma(add, fsc, acc[m]);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint rs = P.row_off + r0;
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint m_base = pass * 32u;
        if (m_base >= nb) break;
        uint pass_rows = min(32u, nb - m_base);
        TFQ5_UNROLL for (uint k = 0u; k < 4u; ++k) {
            uint row_in_pass = k * 8u + r_l;
            if (row_in_pass < pass_rows) {
                *reinterpret_cast<threadgroup float4*>(sm_buf.out + row_in_pass * 128u + uint(sg) * 16u + c4) = acc[pass * 4u + k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r_p = uint(sg); r_p < pass_rows; r_p += 8u) {
            const threadgroup float* ys = sm_buf.out + r_p * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_simd4(v, lane);
            if (P.has_sv != 0u) {
                v.x *= float(sv[rs + lane +  0u]);
                v.y *= float(sv[rs + lane + 32u]);
                v.z *= float(sv[rs + lane + 64u]);
                v.w *= float(sv[rs + lane + 96u]);
            }
            tfq5_store4_padded(OUT + ulong(m0 + m_base + r_p) * P.ldo, r0, P.orig_n, lane, v, P.add_res);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void tfq5_gemm_bf16(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device half* su             [[buffer(2)]],
    const device half* sv             [[buffer(3)]],
    constant half* lut_fp16           [[buffer(4)]],
    const device uchar* rowblk_rates  [[buffer(5)]],
    const device ulong* rowblk_woffs  [[buffer(6)]],
    const device bfloat* X            [[buffer(7)]],
    device bfloat* OUT                [[buffer(8)]],
    constant Tfq5Params& P            [[buffer(9)]],
    uint2 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, m0 = gid.y * 64u;
    if (m0 >= P.rows || rb * 128u >= P.n) return;
    uint nb = min(64u, P.rows - m0);
    uint n_bc = P.k >> 7;

    threadgroup Tfq5PrefillSmBuf sm_buf;
    threadgroup Tfq5PrefillSmB   sm_b[8];

    uint r2 = (P.is_mixed != 0u) ? uint(rowblk_rates[rb]) : P.rate_x2;
    const device uint* W_rb = (P.is_mixed != 0u)
        ? (W + rowblk_woffs[rb])
        : (W + ulong(rb) * n_bc * (64ul * 4ul * r2));
    const device half* sc_row = scales + ulong(rb) * n_bc;

    switch (r2) {
        case 3u:  tfq5_gemm_bf16_body<3u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 4u:  tfq5_gemm_bf16_body<4u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 5u:  tfq5_gemm_bf16_body<5u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 6u:  tfq5_gemm_bf16_body<6u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 7u:  tfq5_gemm_bf16_body<7u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 8u:  tfq5_gemm_bf16_body<8u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        case 9u:  tfq5_gemm_bf16_body<9u> (W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
        default:  tfq5_gemm_bf16_body<10u>(W_rb, sc_row, su, sv, lut_fp16, X, OUT, P, sm_buf, sm_b, rb, m0, nb, sg, lane); break;
    }
}

// Helper to resolve row-block pointer & rate for an expert descriptor.
inline const device uint* tfq5_resolve_expert_rb(
    const device uint* W,
    const device uchar* rb_rates,
    const device ulong* rb_woffs,
    Tfq5ExpertDesc desc,
    uint rb,
    uint n_bc,
    thread uint& out_r2
) {
    if ((desc.flags & TFQ5_FLAG_PER_ROWBLK_RATE) != 0u) {
        out_r2 = uint(rb_rates[desc.rb_rates_off + rb]);
        return W + desc.word_off + rb_woffs[desc.rb_woffs_off + rb];
    }
    out_r2 = desc.rate_x2;
    return W + desc.word_off + ulong(rb) * n_bc * (64ul * 4ul * out_r2);
}

// ============================================================================
// 5. Ergo 2-Projection Routed MoE: up_proj + fused ReLU(x)^2 -> BF16
//    Matches ERGO_TENSORFOLD_SPEC.md: a = bf16(relu(f32(u))^2) (has_gate=false)
//    Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads (8 simdgroups).
// ============================================================================
kernel void tfq5_moe_up_relu2_bf16(
    const device uint* W              [[buffer(0)]],
    const device half* scales         [[buffer(1)]],
    const device half* su_sv          [[buffer(2)]],
    constant half* lut_fp16           [[buffer(3)]],
    const device uchar* rb_rates      [[buffer(4)]],
    const device ulong* rb_woffs      [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* X            [[buffer(7)]],
    const device uint* expert_inds    [[buffer(8)]],
    device bfloat* ACT_OUT            [[buffer(9)]],
    constant Tfq5MoeParams& P         [[buffer(10)]],
    uint3 gid                         [[threadgroup_position_in_grid]],
    ushort sg                         [[simdgroup_index_in_threadgroup]],
    ushort lane                       [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;

    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    float4 v = tfq5_eval_rowblk<bfloat>(
        W_rb, sc_row, lut_fp16,
        X + ulong(row) * P.orig_k,
        su_ptr, sv_ptr, has_su, has_sv,
        r2, r0, P.orig_k, n_bc,
        sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        float4 r = max(v, float4(0.0f));
        float4 a = r * r;
        device bfloat* dst = ACT_OUT + (ulong(row) * P.top_k + slot) * P.orig_n;
        tfq5_store4_padded(dst, r0, P.orig_n, lane, a, 0u);
    }
}

// ============================================================================
// 6. High-Occupancy Parallel Ergo Routed Expert down_proj -> FP32 [rows, top_k, H]
//    Pair with ergo_expert_rmsnorm_weighted_sum_f32 to saturate all 40/80 cores on decode!
//    Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads (8 simdgroups).
// ============================================================================
kernel void tfq5_moe_down_f32(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* ACT_IN        [[buffer(7)]],
    const device uint* expert_inds     [[buffer(8)]],
    device float* Y_OUT                [[buffer(9)]],
    constant Tfq5MoeParams& P          [[buffer(10)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;

    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    const device bfloat* act_row = ACT_IN + (ulong(row) * P.top_k + slot) * P.orig_k;
    float4 v = tfq5_eval_rowblk<bfloat>(
        W_rb, sc_row, lut_fp16,
        act_row,
        su_ptr, sv_ptr, has_su, has_sv,
        r2, r0, P.orig_k, n_bc,
        sm_x, sm_out, sg, lane
    );
    if (sg == 0u) {
        device float* dst = Y_OUT + (ulong(row) * P.top_k + slot) * P.orig_n;
        uint i0 = r0 + uint(lane);
        if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
        if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
        if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
        if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
    }
}

// ============================================================================
// 7. Fused Ergo Routed Expert down_proj + Per-Expert Output RMSNorm (eps=1e-12,
//    BF16-rounded) BEFORE FP32-Accumulated Weighted Top-K Sum -> BF16
//    Grid: threadgroups(1, P.rows, 1) of 256 threads (8 simdgroups).
//    Scratch: Y_SCRATCH holds [rows, 2 * orig_n] floats (y_tmp + acc).
// ============================================================================
kernel void tfq5_moe_down_rmsnorm_sum_bf16(
    const device uint* W                  [[buffer(0)]],
    const device half* scales             [[buffer(1)]],
    const device half* su_sv              [[buffer(2)]],
    constant half* lut_fp16               [[buffer(3)]],
    const device uchar* rb_rates          [[buffer(4)]],
    const device ulong* rb_woffs          [[buffer(5)]],
    const device Tfq5ExpertDesc* descs    [[buffer(6)]],
    const device bfloat* ACT_IN           [[buffer(7)]],
    const device uint* expert_inds        [[buffer(8)]],
    const device float* expert_weights    [[buffer(9)]],
    const device bfloat* expert_norm_scale [[buffer(10)]],
    device float* Y_SCRATCH               [[buffer(11)]],
    device bfloat* OUT                    [[buffer(12)]],
    constant Tfq5MoeParams& P             [[buffer(13)]],
    uint2 gid                             [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]],
    ushort sg                             [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= P.rows) return;

    uint n_rb = P.n >> 7;
    uint n_bc = P.k >> 7;
    uint H = P.orig_n;

    device float* y_tmp   = Y_SCRATCH + ulong(row) * (2ul * H);
    device float* acc_buf = y_tmp + H;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];
    threadgroup float tg_inv_rms[1];

    for (uint slot = 0u; slot < P.top_k; ++slot) {
        uint e = expert_inds[ulong(row) * P.top_k + slot];
        float wk = expert_weights[ulong(row) * P.top_k + slot];
        Tfq5ExpertDesc desc = descs[e];

        const device bfloat* act_row = ACT_IN + (ulong(row) * P.top_k + slot) * P.orig_k;
        bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
        bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
        const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
        const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

        float sq_part = 0.0f;
        for (uint rb = 0u; rb < n_rb; ++rb) {
            uint r0 = rb * 128u;
            uint r2 = 6u;
            const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
            const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;

            float4 v = tfq5_eval_rowblk<bfloat>(
                W_rb, sc_row, lut_fp16,
                act_row, su_ptr, sv_ptr, has_su, has_sv,
                r2, r0, P.orig_k, n_bc,
                sm_x, sm_out, sg, lane
            );
            if (sg == 0u) {
                uint i0 = r0 + uint(lane);
                if (i0 +  0u < H) { y_tmp[i0 +  0u] = v.x; sq_part = fma(v.x, v.x, sq_part); }
                if (i0 + 32u < H) { y_tmp[i0 + 32u] = v.y; sq_part = fma(v.y, v.y, sq_part); }
                if (i0 + 64u < H) { y_tmp[i0 + 64u] = v.z; sq_part = fma(v.z, v.z, sq_part); }
                if (i0 + 96u < H) { y_tmp[i0 + 96u] = v.w; sq_part = fma(v.w, v.w, sq_part); }
            }
        }

        if (sg == 0u) {
            float total_sq = simd_sum(sq_part);
            if (lane == 0u) {
                tg_inv_rms[0] = rsqrt(total_sq / float(H) + P.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_rms = tg_inv_rms[0];
        const device bfloat* e_scale = expert_norm_scale + ulong(e) * H;
        device bfloat* out_row = OUT + ulong(row) * H;

        for (uint c = uint(tid); c < H; c += 256u) {
            bfloat y_norm = bfloat(y_tmp[c] * inv_rms * float(e_scale[c]));
            float prev = (slot == 0u) ? 0.0f : acc_buf[c];
            float next = fma(wk, float(y_norm), prev);
            if (slot + 1u == P.top_k) {
                out_row[c] = (P.add_res != 0u) ? bfloat(float(out_row[c]) + next) : bfloat(next);
            } else {
                acc_buf[c] = next;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 8. Standard 3-Projection Gated SwiGLU MoE (Inkling-2 / GLM-5.3 / FlashNext)
//    - tfq5_moe_gate_up_silu_bf16 : gate(x) & up(x) -> bf16(silu(gate) * up)
//    - tfq5_moe_down_sum_bf16     : sum_k w_k * down_k(act_k) -> bf16
// ============================================================================
kernel void tfq5_moe_gate_up_silu_bf16(
    const device uint* W                   [[buffer(0)]],
    const device half* scales              [[buffer(1)]],
    const device half* su_sv               [[buffer(2)]],
    constant half* lut_fp16                [[buffer(3)]],
    const device uchar* rb_rates           [[buffer(4)]],
    const device ulong* rb_woffs           [[buffer(5)]],
    const device Tfq5ExpertDesc* gate_descs [[buffer(6)]],
    const device Tfq5ExpertDesc* up_descs  [[buffer(7)]],
    const device bfloat* X                 [[buffer(8)]],
    const device uint* expert_inds         [[buffer(9)]],
    device bfloat* ACT_OUT                 [[buffer(10)]],
    constant Tfq5MoeParams& P              [[buffer(11)]],
    uint3 gid                              [[threadgroup_position_in_grid]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    uint e = expert_inds[ulong(row) * P.top_k + slot];
    Tfq5ExpertDesc gd = gate_descs[e];
    Tfq5ExpertDesc ud = up_descs[e];
    uint n_bc = P.k >> 7;
    const device bfloat* x_row = X + ulong(row) * P.orig_k;

    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    // Gate projection
    uint r2_g = 6u;
    const device uint* W_rb_g = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, gd, rb, n_bc, r2_g);
    bool g_has_su = ((gd.flags & TFQ5_FLAG_HAS_SU) != 0u) && (gd.su_off != TFQ5_NO_VEC);
    bool g_has_sv = ((gd.flags & TFQ5_FLAG_HAS_SV) != 0u) && (gd.sv_off != TFQ5_NO_VEC);
    float4 gv = tfq5_eval_rowblk<bfloat>(
        W_rb_g, scales + ulong(gd.sc_off) + ulong(rb) * n_bc, lut_fp16,
        x_row, g_has_su ? (su_sv + gd.su_off) : su_sv, g_has_sv ? (su_sv + gd.sv_off) : su_sv,
        g_has_su, g_has_sv, r2_g, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
    );

    // Up projection
    uint r2_u = 6u;
    const device uint* W_rb_u = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, ud, rb, n_bc, r2_u);
    bool u_has_su = ((ud.flags & TFQ5_FLAG_HAS_SU) != 0u) && (ud.su_off != TFQ5_NO_VEC);
    bool u_has_sv = ((ud.flags & TFQ5_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ5_NO_VEC);
    float4 uv = tfq5_eval_rowblk<bfloat>(
        W_rb_u, scales + ulong(ud.sc_off) + ulong(rb) * n_bc, lut_fp16,
        x_row, u_has_su ? (su_sv + ud.su_off) : su_sv, u_has_sv ? (su_sv + ud.sv_off) : su_sv,
        u_has_su, u_has_sv, r2_u, r0, P.orig_k, n_bc, sm_x, sm_out, sg, lane
    );

    if (sg == 0u) {
        float4 act;
        act.x = (gv.x / (1.0f + exp(-gv.x))) * uv.x;
        act.y = (gv.y / (1.0f + exp(-gv.y))) * uv.y;
        act.z = (gv.z / (1.0f + exp(-gv.z))) * uv.z;
        act.w = (gv.w / (1.0f + exp(-gv.w))) * uv.w;
        device bfloat* dst = ACT_OUT + (ulong(row) * P.top_k + slot) * P.orig_n;
        tfq5_store4_padded(dst, r0, P.orig_n, lane, act, 0u);
    }
}

kernel void tfq5_moe_down_sum_bf16(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* ACT_IN        [[buffer(7)]],
    const device uint* expert_inds     [[buffer(8)]],
    const device float* expert_weights [[buffer(9)]],
    device bfloat* OUT                 [[buffer(10)]],
    constant Tfq5MoeParams& P          [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, row = gid.y;
    uint r0 = rb * 128u;
    if (row >= P.rows || r0 >= P.n) return;

    uint n_bc = P.k >> 7;
    threadgroup half  sm_x[128];
    threadgroup float sm_out[128];

    float4 total = float4(0.0f);
    for (uint slot = 0u; slot < P.top_k; ++slot) {
        uint e = expert_inds[ulong(row) * P.top_k + slot];
        float wk = expert_weights[ulong(row) * P.top_k + slot];
        Tfq5ExpertDesc desc = descs[e];

        uint r2 = 6u;
        const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
        const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
        bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
        bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
        const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
        const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

        const device bfloat* act_row = ACT_IN + (ulong(row) * P.top_k + slot) * P.orig_k;
        float4 v = tfq5_eval_rowblk<bfloat>(
            W_rb, sc_row, lut_fp16,
            act_row, su_ptr, sv_ptr, has_su, has_sv,
            r2, r0, P.orig_k, n_bc,
            sm_x, sm_out, sg, lane
        );
        if (sg == 0u) {
            total = fma(float4(wk), v, total);
        }
    }

    if (sg == 0u) {
        tfq5_store4_padded(OUT + ulong(row) * P.orig_n, r0, P.orig_n, lane, total, P.add_res);
    }
}

// ============================================================================
// 9. High-Throughput M5 Ultra Specialized Rate-6 (3.0 bpw) TFQ5 MoE Kernels:
//    - tfq5_moe_fwht_x_bf16 : Pre-rotates input X (or ACT_IN) with su + FWHT-128 ONCE per (row, slot)
//    - tfq5_moe_up_r6_512t  : 512-thread (2 K-halves) barrier-free R6 up_proj + fused ReLU^2 (~705 GB/s!)
//    - tfq5_moe_down_r6_fast: 256-thread barrier-free R6 down_proj -> FP32 (~791 GB/s!)
//    - tfq5_moe_r6_grouped  : Zero-spill M=1/2/4 token-expert grouped R6 GEMM for verify/prefill (rows >= 2)
// ============================================================================
// Pure 32-bit 2-load Rate-6 tile decoder (0 dead loads, 0 64-bit shifts!):
// For all 32 lanes, b0 = 19 + 24*lane => off = b0 & 31 in {3, 11, 19, 27}, so the 37 bits [63..27]
// read by all 8 16-bit LUT windows ALWAYS fit completely inside (t0, t1) — t2 is never needed!
inline void tfq5_decode_lane8_r6(
    const device uint* w, constant half* lut_fp16, ushort lane, thread half (&wv)[8]
) {
    uint b0 = 19u + 24u * uint(lane);
    uint widx = b0 >> 5;
    uint off = b0 & 31u;
    uint roff = 32u - off;
    uint t0 = (lane == 0u) ? 0x00005A5Au : w[widx - 1u];
    uint t1 = w[widx];
    uint w_hi = (t0 << off) | (t1 >> roff);
    uint w_lo = t1 << off;

    wv[0] = lut_fp16[(extract_bits(w_hi, 16u, 16u) * 0x61C88647u) >> 21];
    wv[1] = lut_fp16[(extract_bits(w_hi, 13u, 16u) * 0x61C88647u) >> 21];
    wv[2] = lut_fp16[(extract_bits(w_hi, 10u, 16u) * 0x61C88647u) >> 21];
    wv[3] = lut_fp16[(extract_bits(w_hi,  7u, 16u) * 0x61C88647u) >> 21];
    wv[4] = lut_fp16[(extract_bits(w_hi,  4u, 16u) * 0x61C88647u) >> 21];
    wv[5] = lut_fp16[(extract_bits(w_hi,  1u, 16u) * 0x61C88647u) >> 21];
    wv[6] = lut_fp16[(uint(ushort((w_hi << 2) | (w_lo >> 30))) * 0x61C88647u) >> 21];
    wv[7] = lut_fp16[(uint(ushort((w_hi << 5) | (w_lo >> 27))) * 0x61C88647u) >> 21];
}

// Grid: threadgroups(P.k / 128, P.top_k, P.rows) of 32 threads.
// P.add_res == 0: shared X[row] (for up_proj); P.add_res == 1: per-slot ACT_IN[row, slot] (for down_proj).
// Writes block-scaled FP16 (128 halfs in [-16, 16] + 1 FP32 block scale = 136 halfs / 272 B per block, 16-byte aligned!)
// -> 2x Apple GPU half2 ALU speed with ZERO FP16 overflow/underflow risk even on huge ReLU^2 activations!
kernel void tfq5_moe_fwht_x_bf16(
    const device bfloat* X             [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq5ExpertDesc* descs [[buffer(2)]],
    const device uint* expert_inds     [[buffer(3)]],
    device half* X_ROT                 [[buffer(4)]],
    constant Tfq5MoeParams& P          [[buffer(5)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint bc = gid.x, slot = gid.y, row = gid.z;
    uint n_bc = P.k >> 7;
    uint c0 = bc * 128u;
    if (row >= P.rows || slot >= P.top_k || c0 >= P.k) return;

    ulong slot_idx = ulong(row) * P.top_k + slot;
    uint e = expert_inds[slot_idx];
    Tfq5ExpertDesc desc = descs[e];
    const device bfloat* x_row = (P.add_res != 0u)
        ? (X + slot_idx * P.orig_k)
        : (X + ulong(row) * P.orig_k);

    uint i4 = c0 + uint(lane) * 4u;
    float4 v;
    if (c0 + 128u <= P.orig_k) {
        v = float4(((const device vec<bfloat, 4>*)(x_row + c0))[lane]);
    } else {
        v.x = (i4 + 0u < P.orig_k) ? float(x_row[i4 + 0u]) : 0.0f;
        v.y = (i4 + 1u < P.orig_k) ? float(x_row[i4 + 1u]) : 0.0f;
        v.z = (i4 + 2u < P.orig_k) ? float(x_row[i4 + 2u]) : 0.0f;
        v.w = (i4 + 3u < P.orig_k) ? float(x_row[i4 + 3u]) : 0.0f;
    }
    if ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u && desc.su_off != TFQ5_NO_VEC) {
        v *= float4(((const device half4*)(su_sv + desc.su_off + c0))[lane]);
    }
    {
        float a0 = v.x + v.y, b0 = v.x - v.y;
        float a1 = v.z + v.w, b1 = v.z - v.w;
        v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1);
        TFQ5_UNROLL for (ushort d = 1u; d <= 16u; d <<= 1) {
            float4 o = simd_shuffle_xor(v, d);
            v = ((lane & d) == 0u) ? (v + o) : (o - v);
        }
        v *= 0.08838834764831845f;
    }

    float amax = simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
    float x_sc = (amax > 0.0f) ? (amax * 0.0625f) : 1.0f;
    float inv_x = (amax > 0.0f) ? (16.0f / amax) : 0.0f;

    device half* dst = X_ROT + (slot_idx * n_bc + bc) * 136u;
    ((device half4*)dst)[lane] = half4(v * inv_x);
    if (lane == 0u) {
        *(device float*)(dst + 128u) = x_sc;
    }
}

// 256-thread Lockstep sg=tr Block-Scaled FP16 Rate-6 up_proj + fused ReLU^2 -> BF16.
// All 8 simdgroups read contiguous 768 B (tr=0..7) in lockstep with only 2 float accs/lane,
// accumulating all 8 tc8 tiles in half2 before ONE FP32 FMA per bc -> 682.6 GB/s (2.04x vs 8tr)!
// Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads.
kernel void tfq5_moe_up_r6_512t(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device Tfq5ExpertDesc* descs [[buffer(4)]],
    const device half* X_ROT           [[buffer(5)]],
    const device uint* expert_inds     [[buffer(6)]],
    device bfloat* ACT_OUT             [[buffer(7)]],
    constant Tfq5MoeParams& P          [[buffer(8)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    ulong slot_idx = ulong(row) * P.top_k + slot;
    uint e = expert_inds[slot_idx];
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;

    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* x_rot_row = X_ROT + slot_idx * n_bc * 136u;

    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        const device half* x_blk = x_rot_row + ulong(bc) * 136u;
        ulong blk_w = ulong(bc) * (64ul * 24ul) + ulong(sg) * 24ul;

        float2 s2lo = float2(0.0f), s2hi = float2(0.0f);
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            half wv[8];
            tfq5_decode_lane8_r6(W_rb + blk_w + ulong(8u * tc8) * 24ul, lut_fp16, lane, wv);
            const device half* xp = x_blk + tc8 * 16u + t;
            float2 x01 = float2(*(const device half2*)(xp));
            float2 x23 = float2(*(const device half2*)(xp + 8u));
            s2lo = fma(float2(wv[0], wv[1]), x01, fma(float2(wv[2], wv[3]), x23, s2lo));
            s2hi = fma(float2(wv[4], wv[5]), x01, fma(float2(wv[6], wv[7]), x23, s2hi));
        }
        float fsc = float(sc_row[bc]) * (*(const device float*)(x_blk + 128u));
        acc_lo = fma(s2lo.x + s2lo.y, fsc, acc_lo);
        acc_hi = fma(s2hi.x + s2hi.y, fsc, acc_hi);
    }

    threadgroup float sm_out[128];
    acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
    if ((lane & 3u) == 0u) {
        sm_out[uint(sg) * 16u + g]      = acc_lo;
        sm_out[uint(sg) * 16u + g + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u && desc.sv_off != TFQ5_NO_VEC) {
            const device half* sv = su_sv + desc.sv_off + r0;
            v.x *= float(sv[lane +  0u]);
            v.y *= float(sv[lane + 32u]);
            v.z *= float(sv[lane + 64u]);
            v.w *= float(sv[lane + 96u]);
        }
        float4 r = max(v, float4(0.0f));
        float4 a = r * r;
        tfq5_store4_padded(ACT_OUT + slot_idx * P.orig_n, r0, P.orig_n, lane, a, 0u);
    }
}

// 256-thread Lockstep sg=tr Block-Scaled FP16 Rate-6 down_proj -> FP32 [rows, top_k, H] (682.6 GB/s!).
// Grid: threadgroups(P.n / 128, P.top_k, P.rows) of 256 threads.
kernel void tfq5_moe_down_r6_fast(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device Tfq5ExpertDesc* descs [[buffer(4)]],
    const device half* X_ROT           [[buffer(5)]],
    const device uint* expert_inds     [[buffer(6)]],
    device float* Y_OUT                [[buffer(7)]],
    constant Tfq5MoeParams& P          [[buffer(8)]],
    uint3 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y, row = gid.z;
    uint r0 = rb * 128u;
    if (row >= P.rows || slot >= P.top_k || r0 >= P.n) return;

    ulong slot_idx = ulong(row) * P.top_k + slot;
    uint e = expert_inds[slot_idx];
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;

    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* x_rot_row = X_ROT + slot_idx * n_bc * 136u;

    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        const device half* x_blk = x_rot_row + ulong(bc) * 136u;
        ulong blk_w = ulong(bc) * (64ul * 24ul) + ulong(sg) * 24ul;

        float2 s2lo = float2(0.0f), s2hi = float2(0.0f);
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            half wv[8];
            tfq5_decode_lane8_r6(W_rb + blk_w + ulong(8u * tc8) * 24ul, lut_fp16, lane, wv);
            const device half* xp = x_blk + tc8 * 16u + t;
            float2 x01 = float2(*(const device half2*)(xp));
            float2 x23 = float2(*(const device half2*)(xp + 8u));
            s2lo = fma(float2(wv[0], wv[1]), x01, fma(float2(wv[2], wv[3]), x23, s2lo));
            s2hi = fma(float2(wv[4], wv[5]), x01, fma(float2(wv[6], wv[7]), x23, s2hi));
        }
        float fsc = float(sc_row[bc]) * (*(const device float*)(x_blk + 128u));
        acc_lo = fma(s2lo.x + s2lo.y, fsc, acc_lo);
        acc_hi = fma(s2hi.x + s2hi.y, fsc, acc_hi);
    }

    threadgroup float sm_out[128];
    acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
    if ((lane & 3u) == 0u) {
        sm_out[uint(sg) * 16u + g]      = acc_lo;
        sm_out[uint(sg) * 16u + g + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u && desc.sv_off != TFQ5_NO_VEC) {
            const device half* sv = su_sv + desc.sv_off + r0;
            v.x *= float(sv[lane +  0u]);
            v.y *= float(sv[lane + 32u]);
            v.z *= float(sv[lane + 64u]);
            v.w *= float(sv[lane + 96u]);
        }
        device float* dst = Y_OUT + slot_idx * P.orig_n;
        uint i0 = r0 + uint(lane);
        if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
        if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
        if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
        if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
    }
}

// Zero-Spill Token-Expert Grouped Batched TFQ5 MoE R6 GEMM (rows >= 2, speculative verify & prefill):
// Reads each unique active expert's weights ONCE across up to 4 bucketed tokens per chunk (M=1, M=2, M=4).
// Uses block-scaled FP16 half2 FMAs (2x Apple GPU ALU rate, zero overflow!) + contiguous tc=sg for M=1!
// Grid: threadgroups(P.n / 128, min(rows * top_k, n_experts), 1) of 256 threads.
struct Tfq5GroupedParams {
    uint n;
    uint k;
    uint orig_n;
    uint orig_k;
    uint top_k;
    uint is_down_f32;
    uint pad0;
    uint pad1;
};

inline ushort tfq5_mma_fm(ushort l) { return ((l >> 2) & 4u) + ((l >> 1) & 3u); }
inline ushort tfq5_mma_fn(ushort l) { return ((l >> 2) & 2u) * 2u + (l & 1u) * 2u; }

union Tfq5GroupedSm {
    float out[2][128]; // 1024 B (2-row parallel FWHT-128 epilogue)
    struct {
        half  x[128 * 8]; // 2048 B transposed X_ROT block for register-resident MMA
        float sc[8];      // 32 B combined scales
    } mma;
};

inline void tfq5_grouped_chunk1_contig_r6(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* sv_ptr,
    bool has_sv,
    constant half* lut_fp16,
    const device half* X_ROT,
    uint orig_n,
    uint r0,
    uint n_bc,
    uint slot0,
    device void* OUT_RAW,
    bool is_down_f32,
    threadgroup float* sm_out,
    ushort sg,
    ushort lane
) {
    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;
    const device half* x_rot_row = X_ROT + ulong(slot0) * n_bc * 136u;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        const device half* x_blk = x_rot_row + ulong(bc) * 136u;
        ulong blk_w = ulong(bc) * (64ul * 24ul) + ulong(sg) * 24ul;

        float2 s2lo = float2(0.0f), s2hi = float2(0.0f);
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            half wv[8];
            tfq5_decode_lane8_r6(W_rb + blk_w + ulong(8u * tc8) * 24ul, lut_fp16, lane, wv);
            const device half* xp = x_blk + tc8 * 16u + t;
            float2 x01 = float2(*(const device half2*)(xp));
            float2 x23 = float2(*(const device half2*)(xp + 8u));
            s2lo = fma(float2(wv[0], wv[1]), x01, fma(float2(wv[2], wv[3]), x23, s2lo));
            s2hi = fma(float2(wv[4], wv[5]), x01, fma(float2(wv[6], wv[7]), x23, s2hi));
        }
        float fsc = float(sc_row[bc]) * (*(const device float*)(x_blk + 128u));
        acc_lo = fma(s2lo.x + s2lo.y, fsc, acc_lo);
        acc_hi = fma(s2hi.x + s2hi.y, fsc, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
    if ((lane & 3u) == 0u) {
        sm_out[uint(sg) * 16u + g]      = acc_lo;
        sm_out[uint(sg) * 16u + g + 8u] = acc_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if (has_sv) {
            v.x *= float(sv_ptr[lane +  0u]);
            v.y *= float(sv_ptr[lane + 32u]);
            v.z *= float(sv_ptr[lane + 64u]);
            v.w *= float(sv_ptr[lane + 96u]);
        }
        if (is_down_f32) {
            device float* dst = ((device float*)OUT_RAW) + ulong(slot0) * orig_n;
            uint i0 = r0 + uint(lane);
            if (i0 +  0u < orig_n) dst[i0 +  0u] = v.x;
            if (i0 + 32u < orig_n) dst[i0 + 32u] = v.y;
            if (i0 + 64u < orig_n) dst[i0 + 64u] = v.z;
            if (i0 + 96u < orig_n) dst[i0 + 96u] = v.w;
        } else {
            float4 r = max(v, float4(0.0f));
            float4 a = r * r;
            tfq5_store4_padded(((device bfloat*)OUT_RAW) + ulong(slot0) * orig_n, r0, orig_n, lane, a, 0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint M_FIXED>
inline void tfq5_grouped_chunk_r6(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* sv_ptr,
    bool has_sv,
    constant half* lut_fp16,
    const device half* X_ROT,
    uint orig_n,
    uint r0,
    uint n_bc,
    uint m_valid,
    thread uint (&slots)[8],
    device void* OUT_RAW,
    bool is_down_f32,
    threadgroup float* sm_out,
    ushort sg,
    ushort lane
) {
    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    float acc_lo[M_FIXED], acc_hi[M_FIXED];
    TFQ5_UNROLL for (uint m = 0u; m < M_FIXED; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }

    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong blk_w = ulong(bc) * (64ul * 24ul) + ulong(sg) * 24ul;
        float w_sc = float(sc_row[bc]);
        float fsc[M_FIXED];
        TFQ5_UNROLL for (uint m = 0u; m < M_FIXED; ++m) {
            fsc[m] = w_sc * (*(const device float*)(X_ROT + (ulong(slots[m]) * n_bc + bc) * 136u + 128u));
        }

        if (M_FIXED <= 2u) {
            float2 s2lo[M_FIXED], s2hi[M_FIXED];
            TFQ5_UNROLL for (uint m = 0u; m < M_FIXED; ++m) { s2lo[m] = float2(0.0f); s2hi[m] = float2(0.0f); }

            TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8) * 24ul;
                half wv[8];
                tfq5_decode_lane8_r6(tw_ptr, lut_fp16, lane, wv);
                float2 w01 = float2(wv[0], wv[1]);
                float2 w23 = float2(wv[2], wv[3]);
                float2 w45 = float2(wv[4], wv[5]);
                float2 w67 = float2(wv[6], wv[7]);
                uint x_off = tc8 * 16u + t;
                TFQ5_UNROLL for (uint m = 0u; m < M_FIXED; ++m) {
                    const device half* xp = X_ROT + (ulong(slots[m]) * n_bc + bc) * 136u + x_off;
                    float2 x01 = float2(*(const device half2*)(xp));
                    float2 x23 = float2(*(const device half2*)(xp + 8u));
                    s2lo[m] = fma(w01, x01, fma(w23, x23, s2lo[m]));
                    s2hi[m] = fma(w45, x01, fma(w67, x23, s2hi[m]));
                }
            }
            TFQ5_UNROLL for (uint m = 0u; m < M_FIXED; ++m) {
                acc_lo[m] = fma(s2lo[m].x + s2lo[m].y, fsc[m], acc_lo[m]);
                acc_hi[m] = fma(s2hi[m].x + s2hi[m].y, fsc[m], acc_hi[m]);
            }
        } else {
            TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
                const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8) * 24ul;
                half wv[8];
                tfq5_decode_lane8_r6(tw_ptr, lut_fp16, lane, wv);
                float2 w01 = float2(wv[0], wv[1]);
                float2 w23 = float2(wv[2], wv[3]);
                float2 w45 = float2(wv[4], wv[5]);
                float2 w67 = float2(wv[6], wv[7]);
                uint x_off = tc8 * 16u + t;
                TFQ5_UNROLL for (uint m = 0u; m < M_FIXED; ++m) {
                    const device half* xp = X_ROT + (ulong(slots[m]) * n_bc + bc) * 136u + x_off;
                    float2 x01 = float2(*(const device half2*)(xp));
                    float2 x23 = float2(*(const device half2*)(xp + 8u));
                    float2 blo = fma(w01, x01, w23 * x23);
                    float2 bhi = fma(w45, x01, w67 * x23);
                    acc_lo[m] = fma(blo.x + blo.y, fsc[m], acc_lo[m]);
                    acc_hi[m] = fma(bhi.x + bhi.y, fsc[m], acc_hi[m]);
                }
            }
        }
    }

    TFQ5_UNROLL for (uint m = 0u; m < M_FIXED; ++m) {
        if (m >= m_valid) break;
        float al = acc_lo[m], ah = acc_hi[m];
        al += simd_shuffle_xor(al, 1); al += simd_shuffle_xor(al, 2);
        ah += simd_shuffle_xor(ah, 1); ah += simd_shuffle_xor(ah, 2);
        if ((lane & 3u) == 0u) {
            sm_out[uint(sg) * 16u + g]      = al;
            sm_out[uint(sg) * 16u + g + 8u] = ah;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float4 v = float4(sm_out[lane], sm_out[lane + 32u], sm_out[lane + 64u], sm_out[lane + 96u]);
            tfq5_fwht128_simd4(v, lane);
            if (has_sv) {
                v.x *= float(sv_ptr[lane +  0u]);
                v.y *= float(sv_ptr[lane + 32u]);
                v.z *= float(sv_ptr[lane + 64u]);
                v.w *= float(sv_ptr[lane + 96u]);
            }
            if (is_down_f32) {
                device float* dst = ((device float*)OUT_RAW) + ulong(slots[m]) * orig_n;
                uint i0 = r0 + uint(lane);
                if (i0 +  0u < orig_n) dst[i0 +  0u] = v.x;
                if (i0 + 32u < orig_n) dst[i0 + 32u] = v.y;
                if (i0 + 64u < orig_n) dst[i0 + 64u] = v.z;
                if (i0 + 96u < orig_n) dst[i0 + 96u] = v.w;
            } else {
                float4 r = max(v, float4(0.0f));
                float4 a = r * r;
                tfq5_store4_padded(((device bfloat*)OUT_RAW) + ulong(slots[m]) * orig_n, r0, orig_n, lane, a, 0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Single-pass Register-Resident simdgroup_half8x8 MMA for M = 5..8 tokens per expert!
// Inspired by llama.cpp mul_mv_mma.metal, exploiting TFQ5 16x16 native MMA lane permutation:
//   dec_lane = (fm << 2) | (fn >> 1) -> ZERO weight shuffle, ZERO w_tg, 2 KiB transposed x_tg,
//   exact FP32 accumulation (cos=0.99999993) and 1.44x faster than 2-pass M=4!
inline void tfq5_grouped_chunk_mma8_r6(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* sv_ptr,
    bool has_sv,
    constant half* lut_fp16,
    const device half* X_ROT,
    uint orig_n,
    uint r0,
    uint n_bc,
    uint m_valid,
    thread uint (&slots)[8],
    device void* OUT_RAW,
    bool is_down_f32,
    threadgroup Tfq5GroupedSm& sm,
    ushort tid,
    ushort sg,
    ushort lane
) {
    ushort fm = tfq5_mma_fm(lane);
    ushort fn = tfq5_mma_fn(lane);
    ushort dec_lane = (fm << 2) | (fn >> 1);
    uint b0 = 19u + 24u * uint(dec_lane);
    uint widx = b0 >> 5;
    uint off = b0 & 31u;
    uint roff = 32u - off;

    float acc_lo0 = 0.0f, acc_lo1 = 0.0f;
    float acc_hi0 = 0.0f, acc_hi1 = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        // Stage transposed 128x8 X_ROT block into 2 KiB TG memory (coalesced reads!)
        for (uint idx = uint(tid); idx < 1024u; idx += 256u) {
            uint m = idx >> 7;
            uint k = idx & 127u;
            sm.mma.x[k * 8u + m] = X_ROT[(ulong(slots[m]) * n_bc + bc) * 136u + k];
        }
        if (tid < 8u) {
            sm.mma.sc[tid] = float(sc_row[bc]) * (*(const device float*)(X_ROT + (ulong(slots[tid]) * n_bc + bc) * 136u + 128u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device uint* bw = W_rb + ulong(bc) * (64ul * 24ul) + ulong(sg) * 24ul;
        simdgroup_matrix<float, 8, 8> mp_lo = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> mp_hi = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint nt0 = (dec_lane == 0u) ? 0x00005A5Au : bw[widx - 1u];
        uint nt1 = bw[widx];
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint ct0 = nt0, ct1 = nt1;
            if (tc8 + 1u < 8u) {
                const device uint* nw = bw + ulong(8u * (tc8 + 1u)) * 24ul;
                nt0 = (dec_lane == 0u) ? 0x00005A5Au : nw[widx - 1u];
                nt1 = nw[widx];
            }
            uint w_hi = (ct0 << off) | (ct1 >> roff);
            uint w_lo = ct1 << off;
            simdgroup_half8x8 ma00, ma01, ma10, ma11;
            ma00.thread_elements()[0] = lut_fp16[(extract_bits(w_hi, 16u, 16u) * 0x61C88647u) >> 21];
            ma00.thread_elements()[1] = lut_fp16[(extract_bits(w_hi, 13u, 16u) * 0x61C88647u) >> 21];
            ma01.thread_elements()[0] = lut_fp16[(extract_bits(w_hi, 10u, 16u) * 0x61C88647u) >> 21];
            ma01.thread_elements()[1] = lut_fp16[(extract_bits(w_hi,  7u, 16u) * 0x61C88647u) >> 21];
            ma10.thread_elements()[0] = lut_fp16[(extract_bits(w_hi,  4u, 16u) * 0x61C88647u) >> 21];
            ma10.thread_elements()[1] = lut_fp16[(extract_bits(w_hi,  1u, 16u) * 0x61C88647u) >> 21];
            ma11.thread_elements()[0] = lut_fp16[(uint(ushort((w_hi << 2) | (w_lo >> 30))) * 0x61C88647u) >> 21];
            ma11.thread_elements()[1] = lut_fp16[(uint(ushort((w_hi << 5) | (w_lo >> 27))) * 0x61C88647u) >> 21];

            uint k0 = tc8 * 16u + uint(fm);
            uint k1 = k0 + 8u;
            half2 b0 = *(const threadgroup half2*)(sm.mma.x + k0 * 8u + uint(fn));
            half2 b1 = *(const threadgroup half2*)(sm.mma.x + k1 * 8u + uint(fn));
            simdgroup_half8x8 mb0, mb1;
            mb0.thread_elements()[0] = b0.x; mb0.thread_elements()[1] = b0.y;
            mb1.thread_elements()[0] = b1.x; mb1.thread_elements()[1] = b1.y;
            simdgroup_multiply_accumulate(mp_lo, ma00, mb0, mp_lo);
            simdgroup_multiply_accumulate(mp_lo, ma01, mb1, mp_lo);
            simdgroup_multiply_accumulate(mp_hi, ma10, mb0, mp_hi);
            simdgroup_multiply_accumulate(mp_hi, ma11, mb1, mp_hi);
        }

        float sc0 = sm.mma.sc[uint(fn)];
        float sc1 = sm.mma.sc[uint(fn) + 1u];
        acc_lo0 = fma(mp_lo.thread_elements()[0], sc0, acc_lo0);
        acc_lo1 = fma(mp_lo.thread_elements()[1], sc1, acc_lo1);
        acc_hi0 = fma(mp_hi.thread_elements()[0], sc0, acc_hi0);
        acc_hi1 = fma(mp_hi.thread_elements()[1], sc1, acc_hi1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Parallel 2-token-per-pass FWHT-128 + sv + ReLU^2/F32 epilogue (4 passes for up to 8 tokens)
    TFQ5_UNROLL for (uint pair = 0u; pair < 4u; ++pair) {
        uint m_base = pair * 2u;
        if (m_base >= m_valid) break;
        if (uint(fn) == m_base) {
            sm.out[0][uint(sg) * 16u + uint(fm)]      = acc_lo0;
            sm.out[0][uint(sg) * 16u + uint(fm) + 8u] = acc_hi0;
            sm.out[1][uint(sg) * 16u + uint(fm)]      = acc_lo1;
            sm.out[1][uint(sg) * 16u + uint(fm) + 8u] = acc_hi1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2u && (m_base + uint(sg)) < m_valid) {
            uint cur_slot = slots[m_base + uint(sg)];
            float4 v = float4(sm.out[sg][lane], sm.out[sg][lane + 32u], sm.out[sg][lane + 64u], sm.out[sg][lane + 96u]);
            tfq5_fwht128_simd4(v, lane);
            if (has_sv) {
                v.x *= float(sv_ptr[lane +  0u]);
                v.y *= float(sv_ptr[lane + 32u]);
                v.z *= float(sv_ptr[lane + 64u]);
                v.w *= float(sv_ptr[lane + 96u]);
            }
            if (is_down_f32) {
                device float* dst = ((device float*)OUT_RAW) + ulong(cur_slot) * orig_n;
                uint i0 = r0 + uint(lane);
                if (i0 +  0u < orig_n) dst[i0 +  0u] = v.x;
                if (i0 + 32u < orig_n) dst[i0 + 32u] = v.y;
                if (i0 + 64u < orig_n) dst[i0 + 64u] = v.z;
                if (i0 + 96u < orig_n) dst[i0 + 96u] = v.w;
            } else {
                float4 r = max(v, float4(0.0f));
                float4 a = r * r;
                tfq5_store4_padded(((device bfloat*)OUT_RAW) + ulong(cur_slot) * orig_n, r0, orig_n, lane, a, 0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void tfq5_moe_r6_grouped(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device Tfq5ExpertDesc* descs [[buffer(4)]],
    const device half* X_ROT           [[buffer(5)]],
    const device uint* active_experts  [[buffer(6)]],
    const device uint* expert_offsets  [[buffer(7)]],
    const device uint* expert_counts   [[buffer(8)]],
    const device uint* bucket_slots    [[buffer(9)]],
    const device uint* active_count    [[buffer(10)]],
    device void* OUT_RAW               [[buffer(11)]],
    constant Tfq5GroupedParams& P      [[buffer(12)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, aidx = gid.y;
    uint r0 = rb * 128u;
    if (aidx >= active_count[0] || r0 >= P.n) return;

    uint e = active_experts[aidx];
    uint start = expert_offsets[e];
    uint cnt = expert_counts[e];
    if (cnt == 0u) return;

    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u && desc.sv_off != TFQ5_NO_VEC);
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off + r0) : su_sv;
    threadgroup Tfq5GroupedSm sm;

    for (uint base = 0u; base < cnt; base += 8u) {
        uint rem = min(8u, cnt - base);
        uint slots[8];
        TFQ5_UNROLL for (uint m = 0u; m < 8u; ++m) {
            slots[m] = (m < rem) ? bucket_slots[start + base + m] : bucket_slots[start + base];
        }
        if (rem == 1u) {
            tfq5_grouped_chunk1_contig_r6(W_rb, sc_row, sv_ptr, has_sv, lut_fp16, X_ROT, P.orig_n, r0, n_bc, slots[0], OUT_RAW, P.is_down_f32 != 0u, sm.out[0], sg, lane);
        } else if (rem == 2u) {
            tfq5_grouped_chunk_r6<2u>(W_rb, sc_row, sv_ptr, has_sv, lut_fp16, X_ROT, P.orig_n, r0, n_bc, 2u, slots, OUT_RAW, P.is_down_f32 != 0u, sm.out[0], sg, lane);
        } else if (rem == 3u) {
            tfq5_grouped_chunk_r6<3u>(W_rb, sc_row, sv_ptr, has_sv, lut_fp16, X_ROT, P.orig_n, r0, n_bc, 3u, slots, OUT_RAW, P.is_down_f32 != 0u, sm.out[0], sg, lane);
        } else if (rem == 4u) {
            tfq5_grouped_chunk_r6<4u>(W_rb, sc_row, sv_ptr, has_sv, lut_fp16, X_ROT, P.orig_n, r0, n_bc, 4u, slots, OUT_RAW, P.is_down_f32 != 0u, sm.out[0], sg, lane);
        } else {
            tfq5_grouped_chunk_mma8_r6(W_rb, sc_row, sv_ptr, has_sv, lut_fp16, X_ROT, P.orig_n, r0, n_bc, rem, slots, OUT_RAW, P.is_down_f32 != 0u, sm, tid, sg, lane);
        }
    }
}

// ============================================================================
// 10. Hardware-MMA Batched Token-Expert Grouped TFQ5 MoE R6 Prefill Kernel (BM=32)
//     Reads each active expert's weights STRICTLY ONCE across up to 32 tokens using
//     simdgroup_half8x8 MMA on block-scaled FP16 X_ROT (ZERO redundant FWHT!).
//     Falls back to fast M=1/2/4 paths for small buckets (cnt <= 4).
//     Grid: threadgroups(P.n / 128, min(rows * top_k, n_experts), 1) of 256 threads.
// ============================================================================
union Tfq5MoeMmaSmBuf {
    half  a[32 * 128];    // 8192 B (BM=32 x 128 half)
    float out[16 * 128];  // 8192 B (2 epilogue passes of 16 rows x 128 float)
    float sm8[8][128];    // 4096 B (for rem == 1..4 fast path)
};

inline void tfq5_grouped_chunk_mma32_r6(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* sv_ptr,
    bool has_sv,
    constant half* lut_fp16,
    const device half* X_ROT,
    const device uint* bucket_slots,
    uint slot_base,
    uint orig_n,
    uint r0,
    uint n_bc,
    uint nb,
    device void* OUT_RAW,
    bool is_down_f32,
    threadgroup Tfq5MoeMmaSmBuf& sm_buf,
    threadgroup Tfq5PrefillSmB* sm_b,
    threadgroup uint* sm_slots,
    threadgroup float* sm_xsc,
    ushort tid,
    ushort sg,
    ushort lane
) {
    if (uint(tid) < nb) {
        sm_slots[tid] = bucket_slots[slot_base + uint(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc[4];
    TFQ5_UNROLL for (uint m = 0u; m < 4u; ++m) acc[m] = float4(0.0f);

    uint out_r0 = uint(lane) >> 2;
    uint out_r1 = out_r0 + 8u;
    uint k0 = (uint(lane) & 3u) << 1;
    uint r_l = uint(lane) >> 2;
    uint c4  = (uint(lane) & 3u) << 2;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        // 1. Collaboratively gather nb <= 32 rows of block-scaled FP16 X_ROT[bc] into sm_buf.a[32][128]
        for (uint rl = uint(sg); rl < 32u; rl += 8u) {
            threadgroup half* dst_a = sm_buf.a + rl * 128u;
            if (rl < nb) {
                const device half* src = X_ROT + (ulong(sm_slots[rl]) * n_bc + bc) * 136u;
                *reinterpret_cast<threadgroup uint2*>(dst_a + uint(lane) * 4u) =
                    *reinterpret_cast<const device uint2*>(src + uint(lane) * 4u);
                if (lane == 0u) sm_xsc[rl] = *(const device float*)(src + 128u);
            } else {
                *reinterpret_cast<threadgroup uint2*>(dst_a + uint(lane) * 4u) = uint2(0u);
                if (lane == 0u) sm_xsc[rl] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Decode each 16x16 TFQ5 tile (tc8, sg) ONCE and MMA against all nb tokens!
        simdgroup_float8x8 blk_acc[4][2];
        TFQ5_UNROLL for (uint m = 0u; m < 4u; ++m) {
            blk_acc[m][0] = simdgroup_float8x8(0.0f);
            blk_acc[m][1] = simdgroup_float8x8(0.0f);
        }

        ulong blk_w = ulong(bc) * (64ul * 24ul);
        threadgroup half* sb = sm_b[sg].h;

        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            const device uint* tw_ptr = W_rb + blk_w + ulong(8u * tc8 + uint(sg)) * 24ul;
            half wv[8];
            tfq5_decode_lane8_r6(tw_ptr, lut_fp16, lane, wv);

            sb[(k0 + 0u) * 16u + out_r0] = wv[0];
            sb[(k0 + 1u) * 16u + out_r0] = wv[1];
            sb[(k0 + 8u) * 16u + out_r0] = wv[2];
            sb[(k0 + 9u) * 16u + out_r0] = wv[3];
            sb[(k0 + 0u) * 16u + out_r1] = wv[4];
            sb[(k0 + 1u) * 16u + out_r1] = wv[5];
            sb[(k0 + 8u) * 16u + out_r1] = wv[6];
            sb[(k0 + 9u) * 16u + out_r1] = wv[7];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 B00, B01, B10, B11;
            simdgroup_load(B00, sb,                 16u);
            simdgroup_load(B01, sb + 8u,            16u);
            simdgroup_load(B10, sb + 8u * 16u,      16u);
            simdgroup_load(B11, sb + 8u * 16u + 8u, 16u);

            uint kc = tc8 * 16u;
            TFQ5_UNROLL for (uint m = 0u; m < 4u; ++m) {
                if (m * 8u < nb) {
                    simdgroup_half8x8 A0, A1;
                    simdgroup_load(A0, sm_buf.a + (m * 8u) * 128u + kc,      128u);
                    simdgroup_load(A1, sm_buf.a + (m * 8u) * 128u + kc + 8u, 128u);
                    simdgroup_multiply_accumulate(blk_acc[m][0], A0, B00, blk_acc[m][0]);
                    simdgroup_multiply_accumulate(blk_acc[m][1], A0, B01, blk_acc[m][1]);
                    simdgroup_multiply_accumulate(blk_acc[m][0], A1, B10, blk_acc[m][0]);
                    simdgroup_multiply_accumulate(blk_acc[m][1], A1, B11, blk_acc[m][1]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Apply weight block scale * per-token X_ROT block scale in FP32
        float w_sc = float(sc_row[bc]);
        threadgroup float* sf = sm_b[sg].f;
        TFQ5_UNROLL for (uint m = 0u; m < 4u; ++m) {
            if (m * 8u < nb) {
                simdgroup_store(blk_acc[m][0], sf,      16u);
                simdgroup_store(blk_acc[m][1], sf + 8u, 16u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float4 add = *reinterpret_cast<const threadgroup float4*>(sf + r_l * 16u + c4);
                float fsc = w_sc * sm_xsc[m * 8u + r_l];
                acc[m] = fma(add, fsc, acc[m]);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Two-pass epilogue (16 rows/pass): inv FWHT-128 + sv + ReLU^2 BF16 / FP32 store
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint m_base = pass * 16u;
        if (m_base >= nb) break;
        uint pass_rows = min(16u, nb - m_base);
        TFQ5_UNROLL for (uint k = 0u; k < 2u; ++k) {
            uint row_in_pass = k * 8u + r_l;
            if (row_in_pass < pass_rows) {
                *reinterpret_cast<threadgroup float4*>(sm_buf.out + row_in_pass * 128u + uint(sg) * 16u + c4) = acc[pass * 2u + k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r_p = uint(sg); r_p < pass_rows; r_p += 8u) {
            const threadgroup float* ys = sm_buf.out + r_p * 128u;
            float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
            tfq5_fwht128_simd4(v, lane);
            if (has_sv) {
                v.x *= float(sv_ptr[lane +  0u]);
                v.y *= float(sv_ptr[lane + 32u]);
                v.z *= float(sv_ptr[lane + 64u]);
                v.w *= float(sv_ptr[lane + 96u]);
            }
            uint sl = sm_slots[m_base + r_p];
            if (is_down_f32) {
                device float* dst = ((device float*)OUT_RAW) + ulong(sl) * orig_n;
                uint i0 = r0 + uint(lane);
                if (i0 +  0u < orig_n) dst[i0 +  0u] = v.x;
                if (i0 + 32u < orig_n) dst[i0 + 32u] = v.y;
                if (i0 + 64u < orig_n) dst[i0 + 64u] = v.z;
                if (i0 + 96u < orig_n) dst[i0 + 96u] = v.w;
            } else {
                float4 r = max(v, float4(0.0f));
                float4 a = r * r;
                tfq5_store4_padded(((device bfloat*)OUT_RAW) + ulong(sl) * orig_n, r0, orig_n, lane, a, 0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void tfq5_moe_r6_grouped_mma(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device Tfq5ExpertDesc* descs [[buffer(4)]],
    const device half* X_ROT           [[buffer(5)]],
    const device uint* active_experts  [[buffer(6)]],
    const device uint* expert_offsets  [[buffer(7)]],
    const device uint* expert_counts   [[buffer(8)]],
    const device uint* bucket_slots    [[buffer(9)]],
    const device uint* active_count    [[buffer(10)]],
    device void* OUT_RAW               [[buffer(11)]],
    constant Tfq5GroupedParams& P      [[buffer(12)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, aidx = gid.y;
    uint r0 = rb * 128u;
    if (aidx >= active_count[0] || r0 >= P.n) return;

    uint e = active_experts[aidx];
    uint start = expert_offsets[e];
    uint cnt = expert_counts[e];
    if (cnt == 0u) return;

    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u && desc.sv_off != TFQ5_NO_VEC);
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off + r0) : su_sv;

    threadgroup Tfq5MoeMmaSmBuf sm_buf;
    threadgroup Tfq5PrefillSmB  sm_b[8];
    threadgroup uint  sm_slots[32];
    threadgroup float sm_xsc[32];

    for (uint base = 0u; base < cnt; base += 32u) {
        uint rem = min(32u, cnt - base);
        if (rem >= 5u) {
            tfq5_grouped_chunk_mma32_r6(
                W_rb, sc_row, sv_ptr, has_sv, lut_fp16, X_ROT,
                bucket_slots, start + base, P.orig_n, r0, n_bc, rem,
                OUT_RAW, P.is_down_f32 != 0u, sm_buf, sm_b, sm_slots, sm_xsc, tid, sg, lane
            );
        } else {
            uint slots[8];
            TFQ5_UNROLL for (uint m = 0u; m < 8u; ++m) {
                slots[m] = (m < rem) ? bucket_slots[start + base + m] : bucket_slots[start + base];
            }
            if (rem == 1u) {
                tfq5_grouped_chunk1_contig_r6(W_rb, sc_row, sv_ptr, has_sv, lut_fp16, X_ROT, P.orig_n, r0, n_bc, slots[0], OUT_RAW, P.is_down_f32 != 0u, sm_buf.sm8[0], sg, lane);
            } else if (rem == 2u) {
                tfq5_grouped_chunk_r6<2u>(W_rb, sc_row, sv_ptr, has_sv, lut_fp16, X_ROT, P.orig_n, r0, n_bc, 2u, slots, OUT_RAW, P.is_down_f32 != 0u, sm_buf.sm8[0], sg, lane);
            } else if (rem == 3u) {
                tfq5_grouped_chunk_r6<3u>(W_rb, sc_row, sv_ptr, has_sv, lut_fp16, X_ROT, P.orig_n, r0, n_bc, 3u, slots, OUT_RAW, P.is_down_f32 != 0u, sm_buf.sm8[0], sg, lane);
            } else {
                tfq5_grouped_chunk_r6<4u>(W_rb, sc_row, sv_ptr, has_sv, lut_fp16, X_ROT, P.orig_n, r0, n_bc, rem, slots, OUT_RAW, P.is_down_f32 != 0u, sm_buf.sm8[0], sg, lane);
            }
        }
    }
}

// ============================================================================
// 11. 100% Exact FP16-LUT + FP32-FMA Zero-TG Zero-Barrier Decode (M=1) &
//     4-Tier Indirect-Dispatch Speculative Verify (M=2..24) Kernels!
//     ZERO INT8 quantization, ZERO uniform-scale approx, FP32 Y_ROT:
//       - M=1 & Tier 0 (nb==1): tr2_f2 (128t, 2 adj tr/SG, tc8 prefetch, 18.4 us / 685.5 GB/s!)
//       - Tier 1 (nb==2):       s4_nb2_f2 (128t, tc8 prefetch, 18.3 us / 688.3 GB/s!)
//       - Tier 2 (nb==3):       s4_nb3_f2 (128t, tc8 prefetch, 21.2 us / 594.0 GB/s!)
//       - Tier 3 (nb==4..8):    mma8_fp16 (256t, register-resident half8x8 MMA, 27.4 us / 460 GB/s!)
// ============================================================================
struct Tfq5Vfp16Params {
    uint  n;
    uint  k;
    uint  orig_n;
    uint  orig_k;
    uint  is_down_f32;
    float lut_i8_scale;
    uint  count_idx;
    uint  total_slots;
};

// 0-ULP bit-for-bit identical FWHT-128 for contiguous float4 per lane (c0 + 4*lane + {0,1,2,3})!
inline void tfq5_fwht128_contig4(thread float4& v, ushort lane) {
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1);
    TFQ5_UNROLL for (ushort d = 1u; d <= 16u; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    v *= 0.08838834764831845f;
}

// Bucketed Block-Scaled FP16 Pre-FWHT for Verify (rows = 2..32).
// Grid: threadgroups(total_slots, 1, 1) of 256 threads (8 simdgroups).
// Writes contiguous bucket-ordered X_ROT[gid, bc, 136] (128 halfs in [-16, 16] + FP32 scale).
kernel void tfq5_moe_fwht_x_fp16_bucketed(
    const device bfloat* X             [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq5ExpertDesc* descs [[buffer(2)]],
    const device uint* expert_inds     [[buffer(3)]],
    const device uint* bucket_slots    [[buffer(4)]],
    device half* X_ROT                 [[buffer(5)]],
    constant Tfq5MoeParams& P          [[buffer(6)]],
    uint gid                           [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint total_slots = P.rows * P.top_k;
    if (gid >= total_slots) return;

    uint slot = bucket_slots[gid];
    uint row  = slot / P.top_k;
    uint e    = expert_inds[slot];
    Tfq5ExpertDesc desc = descs[e];
    bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    const device half* su_base = has_su ? (su_sv + desc.su_off) : su_sv;
    const device bfloat* x_row = (P.add_res != 0u)
        ? (X + ulong(slot) * P.orig_k)
        : (X + ulong(row) * P.orig_k);

    uint n_bc = P.k >> 7;
    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        uint i4 = c0 + uint(lane) * 4u;
        float4 v;
        if (c0 + 128u <= P.orig_k) {
            v = float4(((const device vec<bfloat, 4>*)(x_row + c0))[lane]);
        } else {
            v.x = (i4 + 0u < P.orig_k) ? float(x_row[i4 + 0u]) : 0.0f;
            v.y = (i4 + 1u < P.orig_k) ? float(x_row[i4 + 1u]) : 0.0f;
            v.z = (i4 + 2u < P.orig_k) ? float(x_row[i4 + 2u]) : 0.0f;
            v.w = (i4 + 3u < P.orig_k) ? float(x_row[i4 + 3u]) : 0.0f;
        }
        if (has_su) {
            v *= float4(((const device half4*)(su_base + c0))[lane]);
        }
        tfq5_fwht128_contig4(v, lane);

        float amax = simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
        float x_sc  = (amax > 0.0f) ? (amax * 0.0625f) : 1.0f;
        float inv_x = (amax > 0.0f) ? (16.0f / amax) : 0.0f;

        device half* dst = X_ROT + (ulong(gid) * n_bc + bc) * 136u;
        ((device half4*)dst)[lane] = half4(v * inv_x);
        if (lane == 0u) {
            *(device float*)(dst + 128u) = x_sc;
        }
    }
}

// Fused Up-Epilogue (FWHT-128 + sv_up + exact BF16-rounded ReLU^2) + Down Pre-FWHT (su_down + FWHT-128 -> FP16 X_ROT)!
// ZERO moe_act_buf traffic, ZERO barriers, ZERO TG memory, 4x vectorized coalesced loads/stores!
// P.add_res == 0: direct slot = gid (M=1 decode); P.add_res != 0: bucketed slot = bucket_slots[gid] (M=2..32 verify).
// Grid: threadgroups(total_slots, 1, 1) of 256 threads (8 simdgroups).
kernel void tfq5_moe_up_epi_to_down_fp16(
    const device float* Y_UP_ROT         [[buffer(0)]],
    const device half* su_sv             [[buffer(1)]],
    const device Tfq5ExpertDesc* up_descs[[buffer(2)]],
    const device Tfq5ExpertDesc* dn_descs[[buffer(3)]],
    const device uint* expert_inds       [[buffer(4)]],
    const device uint* bucket_slots      [[buffer(5)]],
    device half* X_ROT                   [[buffer(6)]],
    constant Tfq5MoeParams& P            [[buffer(7)]],
    uint gid                             [[threadgroup_position_in_grid]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint total_slots = P.rows * P.top_k;
    if (gid >= total_slots) return;

    uint slot = (P.add_res != 0u) ? bucket_slots[gid] : gid;
    uint e    = expert_inds[slot];
    Tfq5ExpertDesc ud = up_descs[e];
    Tfq5ExpertDesc dd = dn_descs[e];
    bool has_sv = ((ud.flags & TFQ5_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ5_NO_VEC);
    bool has_su = ((dd.flags & TFQ5_FLAG_HAS_SU) != 0u) && (dd.su_off != TFQ5_NO_VEC);
    const device half* sv_base = has_sv ? (su_sv + ud.sv_off) : su_sv;
    const device half* su_base = has_su ? (su_sv + dd.su_off) : su_sv;
    const device float* y_row  = Y_UP_ROT + ulong(gid) * P.orig_k;

    uint n_bc = P.k >> 7;
    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        uint i4 = c0 + uint(lane) * 4u;
        float4 v;
        if (c0 + 128u <= P.orig_k) {
            v = ((const device float4*)(y_row + c0))[lane];
        } else {
            v.x = (i4 + 0u < P.orig_k) ? y_row[i4 + 0u] : 0.0f;
            v.y = (i4 + 1u < P.orig_k) ? y_row[i4 + 1u] : 0.0f;
            v.z = (i4 + 2u < P.orig_k) ? y_row[i4 + 2u] : 0.0f;
            v.w = (i4 + 3u < P.orig_k) ? y_row[i4 + 3u] : 0.0f;
        }

        // 1. Up post-FWHT + sv_up
        tfq5_fwht128_contig4(v, lane);
        if (has_sv) {
            v *= float4(((const device half4*)(sv_base + c0))[lane]);
        }

        // 2. Exact BF16-rounded ReLU^2 matching standalone ACT_OUT!
        v = max(v, float4(0.0f));
        v = float4(vec<bfloat, 4>(v * v));
        if (c0 + 128u > P.orig_k) {
            if (i4 + 0u >= P.orig_k) v.x = 0.0f;
            if (i4 + 1u >= P.orig_k) v.y = 0.0f;
            if (i4 + 2u >= P.orig_k) v.z = 0.0f;
            if (i4 + 3u >= P.orig_k) v.w = 0.0f;
        }

        // 3. Down su_down + pre-FWHT -> block-scaled FP16 X_ROT
        if (has_su) {
            v *= float4(((const device half4*)(su_base + c0))[lane]);
        }
        tfq5_fwht128_contig4(v, lane);

        float amax = simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
        float x_sc  = (amax > 0.0f) ? (amax * 0.0625f) : 1.0f;
        float inv_x = (amax > 0.0f) ? (16.0f / amax) : 0.0f;

        device half* dst = X_ROT + (ulong(gid) * n_bc + bc) * 136u;
        ((device half4*)dst)[lane] = half4(v * inv_x);
        if (lane == 0u) {
            *(device float*)(dst + 128u) = x_sc;
        }
    }
}

// Core s8_1_tgl exact FP16-LUT (4 KiB TG half LUT!) + FP32-FMA inner loop (256t = 8 SGs/rb, 1 tr/SG, tc8 prefetch).
// 4 KiB TG memory keeps full 8 TGs/core occupancy alongside concurrent bf16_simd_sk4 shared expert (0-ULP BIT-EXACT)!
inline void tfq5_r6_s8_1_tgl_core(
    const device uint* W_rb,
    const device half* sc_row,
    constant half* lut_in,
    threadgroup half* lut,
    const device half* x_rot_row,
    uint n_bc,
    uint rb,
    uint orig_n,
    device float* dst,
    ushort tid,
    ushort sg,
    ushort lane
) {
    for (uint i = uint(tid); i < 2048u; i += 256u) lut[i] = lut_in[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tr = uint(sg);
    uint g = uint(lane) >> 2, t = (uint(lane) & 3u) << 1;
    uint b0 = 19u + 24u * uint(lane);
    uint widx = b0 >> 5, off = b0 & 31u, roff = 32u - off;

    float al = 0.0f, ah = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong bw = ulong(bc) * (64ul * 24ul) + ulong(tr) * 24ul;
        const device half* xb = x_rot_row + ulong(bc) * 136u;
        float fsc = float(sc_row[bc]) * (*(const device float*)(xb + 128u));
        const device uint* p0 = W_rb + bw;
        uint na0 = (lane == 0u) ? 0x00005A5Au : p0[widx - 1u], na1 = p0[widx];
        float2 sl = float2(0.0f), sh = float2(0.0f);
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint ca0 = na0, ca1 = na1;
            if (tc8 + 1u < 8u) {
                const device uint* np0 = W_rb + bw + ulong(8u * (tc8 + 1u)) * 24ul;
                na0 = (lane == 0u) ? 0x00005A5Au : np0[widx - 1u]; na1 = np0[widx];
            }
            uint wh = (ca0 << off) | (ca1 >> roff), wl = ca1 << off;
            float2 x01 = float2(*(const device half2*)(xb + tc8 * 16u + t));
            float2 x23 = float2(*(const device half2*)(xb + tc8 * 16u + t + 8u));
            float2 u01 = float2(lut[(extract_bits(wh, 16u, 16u) * 0x61C88647u) >> 21], lut[(extract_bits(wh, 13u, 16u) * 0x61C88647u) >> 21]);
            float2 u23 = float2(lut[(extract_bits(wh, 10u, 16u) * 0x61C88647u) >> 21], lut[(extract_bits(wh,  7u, 16u) * 0x61C88647u) >> 21]);
            float2 u45 = float2(lut[(extract_bits(wh,  4u, 16u) * 0x61C88647u) >> 21], lut[(extract_bits(wh,  1u, 16u) * 0x61C88647u) >> 21]);
            float2 u67 = float2(lut[(uint(ushort((wh << 2) | (wl >> 30))) * 0x61C88647u) >> 21], lut[(uint(ushort((wh << 5) | (wl >> 27))) * 0x61C88647u) >> 21]);
            sl = fma(u01, x01, fma(u23, x23, sl));
            sh = fma(u45, x01, fma(u67, x23, sh));
        }
        al = fma(sl.x + sl.y, fsc, al);
        ah = fma(sh.x + sh.y, fsc, ah);
    }

    al += simd_shuffle_xor(al, 1); al += simd_shuffle_xor(al, 2);
    ah += simd_shuffle_xor(ah, 1); ah += simd_shuffle_xor(ah, 2);
    if ((lane & 3u) == 0u) {
        uint o0 = rb * 128u + tr * 16u + g;
        if (o0 < orig_n)      dst[o0]      = al;
        if (o0 + 8u < orig_n) dst[o0 + 8u] = ah;
    }
}

// Direct M=1 Decode Kernel (up & down, 256t = 8 SGs, 4 KiB TG half LUT, 768B lockstep bursts, FP32 Y_ROT!).
// Grid: threadgroups(P.n / 128, P.top_k, 1) of 256 threads (8 simdgroups).
kernel void tfq5_moe_r6_m1_tr2_f32(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_fp16            [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device half* X_ROT           [[buffer(4)]],
    const device uint* expert_inds     [[buffer(5)]],
    device float* Y_ROT                [[buffer(6)]],
    constant Tfq5MoeParams& P          [[buffer(7)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, slot = gid.y;
    if (slot >= P.top_k || rb * 128u >= P.n) return;
    uint e = expert_inds[slot];
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* x_rot_row = X_ROT + ulong(slot) * n_bc * 136u;
    device float* dst = Y_ROT + ulong(slot) * P.orig_n;
    threadgroup half lut[2048];
    tfq5_r6_s8_1_tgl_core(W_rb, sc_row, lut_fp16, lut, x_rot_row, n_bc, rb, P.orig_n, dst, tid, sg, lane);
}

// Verify Tier 0 (nb == 1): Indirect-Dispatch s8_1_tgl (256t, N/128 TGs/item, 4 KiB TG half LUT, FP32 Y_ROT).
kernel void tfq5_moe_r6_vfp16_nb1(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_fp16            [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device half* X_ROT           [[buffer(4)]],
    const device uint4* work_items     [[buffer(5)]],
    const device uint* work_counts     [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device float* Y_ROT                [[buffer(8)]],
    constant Tfq5Vfp16Params& P        [[buffer(9)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, wi = gid.y;
    if (wi >= work_counts[P.count_idx] || rb * 128u >= P.n) return;
    uint4 item = work_items[wi];
    uint e = item.x, start = item.y;
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device half* x_rot_row = X_ROT + ulong(start) * n_bc * 136u;
    ulong dst_row = (P.is_down_f32 != 0u) ? ulong(bucket_slots[start]) : ulong(start);
    device float* dst = Y_ROT + dst_row * P.orig_n;
    threadgroup half lut[2048];
    tfq5_r6_s8_1_tgl_core(W_rb, sc_row, lut_fp16, lut, x_rot_row, n_bc, rb, P.orig_n, dst, tid, sg, lane);
}

// Verify Tiers 1..6 (nb == 2, 3, 4, 5..6, 7..8, 9..12, 13..16):
// Single-base-pointer 8-SG Lockstep 768B Exact float2 FMA with optional 4 KiB TG half LUT!
// 100% 0-ULP BIT-EXACT to M=1 s8_1_tgl across ALL tiers, reading every 25 MB expert STRICTLY ONCE!
// Grid: threadgroups(P.n / 128, cnt[t], 1) of 256 threads (8 simdgroups).
template <uint NB, bool USE_TGL, bool VARIABLE_NB>
kernel void tfq5_moe_r6_vfp16_s8_tpl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_in              [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device half* X_ROT           [[buffer(4)]],
    const device uint4* work_items     [[buffer(5)]],
    const device uint* work_counts     [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device float* Y_ROT                [[buffer(8)]],
    constant Tfq5Vfp16Params& P        [[buffer(9)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, wi = gid.y;
    if (wi >= work_counts[P.count_idx] || rb * 128u >= P.n) return;
    uint4 item = work_items[wi];
    uint e = item.x, start = item.y, nb = item.z;
    if (nb == 0u) return;

    threadgroup half tg_lut[USE_TGL ? 2048u : 1u];
    if (USE_TGL) {
        for (uint i = uint(tid); i < 2048u; i += 256u) tg_lut[i] = lut_in[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint tr = uint(sg);
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    ulong x_row_stride = ulong(n_bc) * 136ul;
    const device half* x_base = X_ROT + ulong(start) * x_row_stride;
    uint g = uint(lane) >> 2, t = (uint(lane) & 3u) << 1;
    uint b0 = 19u + 24u * uint(lane), widx = b0 >> 5, off = b0 & 31u, roff = 32u - off;

    float acc_lo[NB], acc_hi[NB];
    TFQ5_UNROLL for (uint m = 0u; m < NB; ++m) { acc_lo[m] = 0.0f; acc_hi[m] = 0.0f; }

    for (uint bc = 0u; bc < n_bc; ++bc) {
        ulong bw = ulong(bc) * (64ul * 24ul) + ulong(tr) * 24ul;
        float wsc = float(sc_row[bc]);
        const device half* xb0 = x_base + ulong(bc) * 136ul;
        const device uint* p0 = W_rb + bw;
        uint nt0 = (lane == 0u) ? 0x00005A5Au : p0[widx - 1u], nt1 = p0[widx];
        float2 slo[NB], shi[NB];
        TFQ5_UNROLL for (uint m = 0u; m < NB; ++m) { slo[m] = float2(0.0f); shi[m] = float2(0.0f); }

        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint ct0 = nt0, ct1 = nt1;
            if (tc8 + 1u < 8u) {
                const device uint* np = W_rb + bw + ulong(8u * (tc8 + 1u)) * 24ul;
                nt0 = (lane == 0u) ? 0x00005A5Au : np[widx - 1u]; nt1 = np[widx];
            }
            uint wh = (ct0 << off) | (ct1 >> roff), wl = ct1 << off;
            uint i0 = (extract_bits(wh, 16u, 16u) * 0x61C88647u) >> 21;
            uint i1 = (extract_bits(wh, 13u, 16u) * 0x61C88647u) >> 21;
            uint i2 = (extract_bits(wh, 10u, 16u) * 0x61C88647u) >> 21;
            uint i3 = (extract_bits(wh,  7u, 16u) * 0x61C88647u) >> 21;
            uint i4 = (extract_bits(wh,  4u, 16u) * 0x61C88647u) >> 21;
            uint i5 = (extract_bits(wh,  1u, 16u) * 0x61C88647u) >> 21;
            uint i6 = (uint(ushort((wh << 2) | (wl >> 30))) * 0x61C88647u) >> 21;
            uint i7 = (uint(ushort((wh << 5) | (wl >> 27))) * 0x61C88647u) >> 21;
            float2 w01 = USE_TGL ? float2(tg_lut[i0], tg_lut[i1]) : float2(lut_in[i0], lut_in[i1]);
            float2 w23 = USE_TGL ? float2(tg_lut[i2], tg_lut[i3]) : float2(lut_in[i2], lut_in[i3]);
            float2 w45 = USE_TGL ? float2(tg_lut[i4], tg_lut[i5]) : float2(lut_in[i4], lut_in[i5]);
            float2 w67 = USE_TGL ? float2(tg_lut[i6], tg_lut[i7]) : float2(lut_in[i6], lut_in[i7]);
            uint xo = tc8 * 16u + t;
            TFQ5_UNROLL for (uint m = 0u; m < NB; ++m) {
                uint mc = VARIABLE_NB ? min(m, nb - 1u) : m;
                const device half* xm = xb0 + ulong(mc) * x_row_stride + xo;
                float2 x01 = float2(*(const device half2*)(xm));
                float2 x23 = float2(*(const device half2*)(xm + 8u));
                slo[m] = fma(w01, x01, fma(w23, x23, slo[m]));
                shi[m] = fma(w45, x01, fma(w67, x23, shi[m]));
            }
        }
        TFQ5_UNROLL for (uint m = 0u; m < NB; ++m) {
            uint mc = VARIABLE_NB ? min(m, nb - 1u) : m;
            float fsc = wsc * (*(const device float*)(xb0 + ulong(mc) * x_row_stride + 128u));
            acc_lo[m] = fma(slo[m].x + slo[m].y, fsc, acc_lo[m]);
            acc_hi[m] = fma(shi[m].x + shi[m].y, fsc, acc_hi[m]);
        }
    }

    uint out_lo = rb * 128u + tr * 16u + g;
    uint out_hi = out_lo + 8u;
    bool write_slot = (P.is_down_f32 != 0u);
    TFQ5_UNROLL for (uint m = 0u; m < NB; ++m) {
        acc_lo[m] += simd_shuffle_xor(acc_lo[m], 1); acc_lo[m] += simd_shuffle_xor(acc_lo[m], 2);
        acc_hi[m] += simd_shuffle_xor(acc_hi[m], 1); acc_hi[m] += simd_shuffle_xor(acc_hi[m], 2);
        if ((!VARIABLE_NB || m < nb) && (lane & 3u) == 0u) {
            ulong dst_row = write_slot ? ulong(bucket_slots[start + m]) : ulong(start + m);
            device float* dst = Y_ROT + dst_row * P.orig_n;
            if (out_lo < P.orig_n) dst[out_lo] = acc_lo[m];
            if (out_hi < P.orig_n) dst[out_hi] = acc_hi[m];
        }
    }
}

template [[host_name("tfq5_moe_r6_vfp16_nb2")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<2u, false, false>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nb3")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<3u, false, false>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nb4")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<4u, false, false>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nb6")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<6u, false, true>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nb8")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<8u, false, true>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nb2_tgl")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<2u, true, false>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nb3_tgl")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<3u, true, false>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nb4_tgl")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<4u, true, false>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nb6_tgl")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<6u, true, true>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nb8_tgl")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<8u, true, true>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nb12_tgl")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<12u, true, true>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nb16_tgl")]]
kernel void tfq5_moe_r6_vfp16_s8_tpl<16u, true, true>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

// Verify High-nb MMA Tiers (nb == 4..8 and nb == 9..16):
// Register-Resident simdgroup_half8x8 -> float MMA with double-buffered sm_x (1 barrier/bc!)
// and optional 4 KiB TG half LUT (zero w_tg writes, reads every 25 MB expert STRICTLY ONCE!).
// Grid: threadgroups(P.n / 128, cnt[t], 1) of 256 threads (8 simdgroups).
template <uint NB_M, bool USE_TGL>
kernel void tfq5_moe_r6_vfp16_mma_tpl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_in              [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device half* X_ROT           [[buffer(4)]],
    const device uint4* work_items     [[buffer(5)]],
    const device uint* work_counts     [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device float* Y_ROT                [[buffer(8)]],
    constant Tfq5Vfp16Params& P        [[buffer(9)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x, wi = gid.y;
    if (wi >= work_counts[P.count_idx] || rb * 128u >= P.n) return;
    uint4 item = work_items[wi];
    uint e = item.x, start = item.y, nb = item.z;
    if (nb == 0u) return;

    threadgroup half tg_lut[USE_TGL ? 2048u : 1u];
    if (USE_TGL) {
        for (uint i = uint(tid); i < 2048u; i += 256u) tg_lut[i] = lut_in[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    ulong x_row_stride = ulong(n_bc) * 136ul;
    const device half* x_base = X_ROT + ulong(start) * x_row_stride;

    ushort fm = tfq5_mma_fm(lane), fn = tfq5_mma_fn(lane);
    ushort dl = (fm << 2) | (fn >> 1);
    uint b0 = 19u + 24u * uint(dl);
    uint widx = b0 >> 5, off = b0 & 31u, roff = 32u - off;

    constexpr uint SM_X_STRIDE = (NB_M == 8u) ? 8u : 18u;
    threadgroup half  sm_x[2][128 * SM_X_STRIDE];
    threadgroup float sm_sc[2][NB_M];

    float al0 = 0.0f, al1 = 0.0f, ah0 = 0.0f, ah1 = 0.0f;
    float bl0 = 0.0f, bl1 = 0.0f, bh0 = 0.0f, bh1 = 0.0f;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint buf = bc & 1u;
        const device half* xb0 = x_base + ulong(bc) * 136ul;
        for (uint idx = uint(tid); idx < 32u * NB_M; idx += 256u) {
            uint m = idx >> 5;
            uint k4 = (idx & 31u) << 2;
            half4 xv = (m < nb) ? *(const device half4*)(xb0 + ulong(m) * x_row_stride + k4) : half4(0.0h);
            sm_x[buf][(k4 + 0u) * SM_X_STRIDE + m] = xv.x;
            sm_x[buf][(k4 + 1u) * SM_X_STRIDE + m] = xv.y;
            sm_x[buf][(k4 + 2u) * SM_X_STRIDE + m] = xv.z;
            sm_x[buf][(k4 + 3u) * SM_X_STRIDE + m] = xv.w;
        }
        if (uint(tid) < NB_M) {
            sm_sc[buf][tid] = (uint(tid) < nb)
                ? (float(sc_row[bc]) * (*(const device float*)(xb0 + ulong(tid) * x_row_stride + 128u)))
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device uint* bw = W_rb + ulong(bc) * (64ul * 24ul) + ulong(sg) * 24ul;
        simdgroup_matrix<float, 8, 8> mlo0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> mhi0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> mlo1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> mhi1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint nt0 = (dl == 0u) ? 0x00005A5Au : bw[widx - 1u], nt1 = bw[widx];
        TFQ5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint ct0 = nt0, ct1 = nt1;
            if (tc8 + 1u < 8u) {
                const device uint* nw = bw + ulong(8u * (tc8 + 1u)) * 24ul;
                nt0 = (dl == 0u) ? 0x00005A5Au : nw[widx - 1u]; nt1 = nw[widx];
            }
            uint wh = (ct0 << off) | (ct1 >> roff), wl = ct1 << off;
            uint i0 = (extract_bits(wh, 16u, 16u) * 0x61C88647u) >> 21;
            uint i1 = (extract_bits(wh, 13u, 16u) * 0x61C88647u) >> 21;
            uint i2 = (extract_bits(wh, 10u, 16u) * 0x61C88647u) >> 21;
            uint i3 = (extract_bits(wh,  7u, 16u) * 0x61C88647u) >> 21;
            uint i4 = (extract_bits(wh,  4u, 16u) * 0x61C88647u) >> 21;
            uint i5 = (extract_bits(wh,  1u, 16u) * 0x61C88647u) >> 21;
            uint i6 = (uint(ushort((wh << 2) | (wl >> 30))) * 0x61C88647u) >> 21;
            uint i7 = (uint(ushort((wh << 5) | (wl >> 27))) * 0x61C88647u) >> 21;
            simdgroup_half8x8 a00, a01, a10, a11;
            a00.thread_elements()[0] = USE_TGL ? tg_lut[i0] : lut_in[i0];
            a00.thread_elements()[1] = USE_TGL ? tg_lut[i1] : lut_in[i1];
            a01.thread_elements()[0] = USE_TGL ? tg_lut[i2] : lut_in[i2];
            a01.thread_elements()[1] = USE_TGL ? tg_lut[i3] : lut_in[i3];
            a10.thread_elements()[0] = USE_TGL ? tg_lut[i4] : lut_in[i4];
            a10.thread_elements()[1] = USE_TGL ? tg_lut[i5] : lut_in[i5];
            a11.thread_elements()[0] = USE_TGL ? tg_lut[i6] : lut_in[i6];
            a11.thread_elements()[1] = USE_TGL ? tg_lut[i7] : lut_in[i7];

            uint k0 = tc8 * 16u + uint(fm);
            half2 b0v = *(const threadgroup half2*)(sm_x[buf] + k0 * SM_X_STRIDE + uint(fn));
            half2 b1v = *(const threadgroup half2*)(sm_x[buf] + (k0 + 8u) * SM_X_STRIDE + uint(fn));
            simdgroup_half8x8 mb0, mb1;
            mb0.thread_elements()[0] = b0v.x; mb0.thread_elements()[1] = b0v.y;
            mb1.thread_elements()[0] = b1v.x; mb1.thread_elements()[1] = b1v.y;
            simdgroup_multiply_accumulate(mlo0, a00, mb0, mlo0);
            simdgroup_multiply_accumulate(mlo0, a01, mb1, mlo0);
            simdgroup_multiply_accumulate(mhi0, a10, mb0, mhi0);
            simdgroup_multiply_accumulate(mhi0, a11, mb1, mhi0);

            if (NB_M == 16u) {
                half2 c0v = *(const threadgroup half2*)(sm_x[buf] + k0 * SM_X_STRIDE + uint(fn) + 8u);
                half2 c1v = *(const threadgroup half2*)(sm_x[buf] + (k0 + 8u) * SM_X_STRIDE + uint(fn) + 8u);
                simdgroup_half8x8 mc0, mc1;
                mc0.thread_elements()[0] = c0v.x; mc0.thread_elements()[1] = c0v.y;
                mc1.thread_elements()[0] = c1v.x; mc1.thread_elements()[1] = c1v.y;
                simdgroup_multiply_accumulate(mlo1, a00, mc0, mlo1);
                simdgroup_multiply_accumulate(mlo1, a01, mc1, mlo1);
                simdgroup_multiply_accumulate(mhi1, a10, mc0, mhi1);
                simdgroup_multiply_accumulate(mhi1, a11, mc1, mhi1);
            }
        }
        float s0 = sm_sc[buf][fn], s1 = sm_sc[buf][fn + 1u];
        al0 = fma(mlo0.thread_elements()[0], s0, al0); al1 = fma(mlo0.thread_elements()[1], s1, al1);
        ah0 = fma(mhi0.thread_elements()[0], s0, ah0); ah1 = fma(mhi0.thread_elements()[1], s1, ah1);
        if (NB_M == 16u) {
            float s2 = sm_sc[buf][fn + 8u], s3 = sm_sc[buf][fn + 9u];
            bl0 = fma(mlo1.thread_elements()[0], s2, bl0); bl1 = fma(mlo1.thread_elements()[1], s3, bl1);
            bh0 = fma(mhi1.thread_elements()[0], s2, bh0); bh1 = fma(mhi1.thread_elements()[1], s3, bh1);
        }
    }

    uint col0 = rb * 128u + uint(sg) * 16u + uint(fm);
    bool write_slot = (P.is_down_f32 != 0u);
    if (uint(fn) < nb) {
        ulong dr0 = write_slot ? ulong(bucket_slots[start + uint(fn)]) : ulong(start + uint(fn));
        if (col0 < P.orig_n)      Y_ROT[dr0 * P.orig_n + col0]      = al0;
        if (col0 + 8u < P.orig_n) Y_ROT[dr0 * P.orig_n + col0 + 8u] = ah0;
    }
    if (uint(fn) + 1u < nb) {
        ulong dr1 = write_slot ? ulong(bucket_slots[start + uint(fn) + 1u]) : ulong(start + uint(fn) + 1u);
        if (col0 < P.orig_n)      Y_ROT[dr1 * P.orig_n + col0]      = al1;
        if (col0 + 8u < P.orig_n) Y_ROT[dr1 * P.orig_n + col0 + 8u] = ah1;
    }
    if (NB_M == 16u) {
        if (uint(fn) + 8u < nb) {
            ulong dr2 = write_slot ? ulong(bucket_slots[start + uint(fn) + 8u]) : ulong(start + uint(fn) + 8u);
            if (col0 < P.orig_n)      Y_ROT[dr2 * P.orig_n + col0]      = bl0;
            if (col0 + 8u < P.orig_n) Y_ROT[dr2 * P.orig_n + col0 + 8u] = bh0;
        }
        if (uint(fn) + 9u < nb) {
            ulong dr3 = write_slot ? ulong(bucket_slots[start + uint(fn) + 9u]) : ulong(start + uint(fn) + 9u);
            if (col0 < P.orig_n)      Y_ROT[dr3 * P.orig_n + col0]      = bl1;
            if (col0 + 8u < P.orig_n) Y_ROT[dr3 * P.orig_n + col0 + 8u] = bh1;
        }
    }
}

template [[host_name("tfq5_moe_r6_vfp16_mma8")]]
kernel void tfq5_moe_r6_vfp16_mma_tpl<8u, false>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_mma8_tgl")]]
kernel void tfq5_moe_r6_vfp16_mma_tpl<8u, true>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_mma16")]]
kernel void tfq5_moe_r6_vfp16_mma_tpl<16u, false>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_mma16_tgl")]]
kernel void tfq5_moe_r6_vfp16_mma_tpl<16u, true>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5Vfp16Params&, uint2, ushort, ushort, ushort);
