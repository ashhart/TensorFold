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
//   - tfq5_moe_bucket_tokens                   : GPU-resident expert bucketing & flat work-tile emission (<= 512 experts)
//   - tfq5_moe_up_relu2_batched_bf16           : Bit-exact batched Ergo MoE up_proj + ReLU(x)^2 (M >= 16)
//   - tfq5_moe_down_batched_f32                : Bit-exact batched Ergo MoE down_proj -> FP32 (M >= 16)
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
// 9. Bit-Exact Batched Ergo MoE Prefill Kernels (M >= 16, Expert-Tiled)
//    Buckets (row, slot) assignments by expert into flat work-tiles of up to
//    TFQ5_MOE_TILE_BM = 20 tokens so each TFQ5 weight block is read and decoded
//    once per tile, while executing the exact FP32 FMA sequence, block-scale
//    accumulation, post-K 4-lane simd_shuffle_xor reduction, and FWHT-128 of
//    tfq5_rowblk_dot_fused / tfq5_eval_rowblk for 0-ULP bit-for-bit equality
//    with single-token tfq5_moe_up_relu2_bf16 and tfq5_moe_down_f32.
// ============================================================================
constant constexpr uint TFQ5_MOE_TILE_BM     = 20u;
constant constexpr uint TFQ5_MOE_TILE_STRIDE = 20u; // 40 bytes = 10 banks (conflict-free for t = 0,2,4,6)

struct Tfq5MoeBucketParams {
    uint rows;
    uint top_k;
    uint n_experts;
    uint pad0;
};

struct Tfq5MoeTile {
    uint expert;
    uint off;
    uint nb;
    uint pad0;
};

union Tfq5MoeExactSmBuf {
    half  a[128u * TFQ5_MOE_TILE_STRIDE];
    half4 a4[128u * (TFQ5_MOE_TILE_STRIDE / 4u)];
    float out[TFQ5_MOE_TILE_BM * 128u];
};

// GPU-resident expert token bucketing and flat work-tile table generation (supports n_experts <= 512).
// Grid: threadgroups(1, 1, 1) of 256 threads.
kernel void tfq5_moe_bucket_tokens(
    const device uint* expert_inds  [[buffer(0)]],
    device Tfq5MoeTile* tiles       [[buffer(1)]],
    device uint* bucket_slots       [[buffer(2)]],
    constant Tfq5MoeBucketParams& P [[buffer(3)]],
    ushort tid                      [[thread_index_in_threadgroup]]
) {
    if (P.n_experts > 512u) return;
    threadgroup uint cnt[512];
    threadgroup uint off[512];

    for (uint e = uint(tid); e < P.n_experts; e += 256u) {
        cnt[e] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = P.rows * P.top_k;
    uint max_tiles = (total + TFQ5_MOE_TILE_BM - 1u) / TFQ5_MOE_TILE_BM + P.n_experts;
    if (tid == 0u) {
        for (uint s = 0u; s < total; ++s) {
            uint e = expert_inds[s];
            if (e < P.n_experts) cnt[e]++;
        }
        uint acc = 0u;
        uint nt = 0u;
        for (uint e = 0u; e < P.n_experts; ++e) {
            off[e] = acc;
            uint c = cnt[e];
            for (uint m = 0u; m < c; m += TFQ5_MOE_TILE_BM) {
                tiles[nt++] = { e, acc + m, min(TFQ5_MOE_TILE_BM, c - m), 0u };
            }
            acc += c;
        }
        for (uint t = nt; t < max_tiles; ++t) {
            tiles[t] = { 0u, 0u, 0u, 0u };
        }
        for (uint s = 0u; s < total; ++s) {
            uint e = expert_inds[s];
            if (e < P.n_experts) {
                bucket_slots[off[e]++] = s;
            }
        }
    }
}

// Split of tfq5_decode_lane8 into word-prefetch + bit-identical Weyl LUT decode
// so global/L2 loads for tc8+1 overlap the exact FP32 FMAs of tc8.
template <uint RATE_X2>
inline uint3 tfq5_load_lane_words(const device uint* w, ushort lane) {
    constexpr uint KE = RATE_X2 >> 1;
    constexpr uint NW = 4u * RATE_X2;
    uint b0 = 16u + 4u * uint(lane) * RATE_X2 + KE;
    uint widx = b0 >> 5;
    uint t0 = (widx == 0u) ? 0x00005A5Au : ((widx <= NW) ? w[widx - 1u] : 0u);
    uint t1 = ((widx + 1u) <= NW) ? w[widx] : 0u;
    uint t2 = ((widx + 2u) <= NW) ? w[widx + 1u] : 0u;
    return uint3(t0, t1, t2);
}

template <uint RATE_X2>
inline void tfq5_decode_words8(
    uint3 tw, constant half* lut_fp16, ushort lane, thread half (&wv)[8]
) {
    constexpr uint KE = RATE_X2 >> 1;
    constexpr uint KO = (RATE_X2 + 1u) >> 1;
    uint b0 = 16u + 4u * uint(lane) * RATE_X2 + KE;
    uint off = b0 & 31u;
    ulong hi = (ulong(tw.x) << 32) | ulong(tw.y);
    ulong bits = (hi << off) | ((ulong(tw.z) << off) >> 32);
    TFQ5_UNROLL for (uint pair = 0u; pair < 4u; ++pair) {
        uint se = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
        uint so = uint((bits >> (48u - pair * RATE_X2 - KO)) & 0xFFFFul);
        wv[2u * pair + 0u] = lut_fp16[(se * 0x61C88647u) >> 21];
        wv[2u * pair + 1u] = lut_fp16[(so * 0x61C88647u) >> 21];
    }
}

template <uint RATE_X2, uint VEC_M, bool IS_UP>
inline void tfq5_moe_exact_vec(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    const device half* sv_ptr,
    constant half* lut_fp16,
    bool has_su,
    bool has_sv,
    const device bfloat* X_in,
    device bfloat* ACT_OUT,
    device float* Y_OUT,
    constant Tfq5MoeParams& P,
    threadgroup Tfq5MoeExactSmBuf& sm,
    const threadgroup uint* sm_slots,
    uint rb,
    uint nb,
    ushort sg,
    ushort lane
) {
    constexpr uint TW = 4u * RATE_X2;
    constexpr uint BM_V = VEC_M * 4u;
    constexpr uint STRIDE4 = TFQ5_MOE_TILE_STRIDE / 4u;
    uint r0 = rb * 128u;
    uint n_bc = P.k >> 7;
    uint g  = uint(lane) >> 2;
    uint t  = (uint(lane) & 3u) << 1;

    float4 acc_lo[VEC_M];
    float4 acc_hi[VEC_M];
    TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {
        acc_lo[v] = float4(0.0f);
        acc_hi[v] = float4(0.0f);
    }

    for (uint bc = 0u; bc < n_bc; ++bc) {
        uint c0 = bc * 128u;
        for (uint rl = uint(sg); rl < BM_V; rl += 8u) {
            if (rl < nb) {
                uint sl = sm_slots[rl];
                uint src_row = IS_UP ? (sl / P.top_k) : sl;
                float4 vx = tfq5_load4_padded(X_in + ulong(src_row) * P.orig_k, c0, P.orig_k, lane);
                if (has_su) {
                    vx.x *= float(su_ptr[c0 + lane +  0u]);
                    vx.y *= float(su_ptr[c0 + lane + 32u]);
                    vx.z *= float(su_ptr[c0 + lane + 64u]);
                    vx.w *= float(su_ptr[c0 + lane + 96u]);
                }
                tfq5_fwht128_simd4(vx, lane);
                sm.a[(uint(lane) +  0u) * TFQ5_MOE_TILE_STRIDE + rl] = half(clamp(vx.x, -65504.0f, 65504.0f));
                sm.a[(uint(lane) + 32u) * TFQ5_MOE_TILE_STRIDE + rl] = half(clamp(vx.y, -65504.0f, 65504.0f));
                sm.a[(uint(lane) + 64u) * TFQ5_MOE_TILE_STRIDE + rl] = half(clamp(vx.z, -65504.0f, 65504.0f));
                sm.a[(uint(lane) + 96u) * TFQ5_MOE_TILE_STRIDE + rl] = half(clamp(vx.w, -65504.0f, 65504.0f));
            } else {
                sm.a[(uint(lane) +  0u) * TFQ5_MOE_TILE_STRIDE + rl] = half(0.0h);
                sm.a[(uint(lane) + 32u) * TFQ5_MOE_TILE_STRIDE + rl] = half(0.0h);
                sm.a[(uint(lane) + 64u) * TFQ5_MOE_TILE_STRIDE + rl] = half(0.0h);
                sm.a[(uint(lane) + 96u) * TFQ5_MOE_TILE_STRIDE + rl] = half(0.0h);
            }
        }
        ulong blk_w = ulong(bc) * (64ul * TW);
        uint3 cur_tw = tfq5_load_lane_words<RATE_X2>(W_rb + blk_w + ulong(uint(sg)) * TW, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 blk_lo[VEC_M];
        float4 blk_hi[VEC_M];
        TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {
            blk_lo[v] = float4(0.0f);
            blk_hi[v] = float4(0.0f);
        }

        for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            uint3 next_tw = (tc8 + 1u < 8u)
                ? tfq5_load_lane_words<RATE_X2>(W_rb + blk_w + ulong(8u * (tc8 + 1u) + uint(sg)) * TW, lane)
                : uint3(0u);
            half wv[8];
            tfq5_decode_words8<RATE_X2>(cur_tw, lut_fp16, lane, wv);
            cur_tw = next_tw;
            uint k_base = tc8 * 16u + t;

            // Exact nested FMA order matching tfq5_rowblk_dot_fused:
            // fma(w0, x0, fma(w1, x1, fma(w2, x2, fma(w3, x3, blk)))) -> x3, x2, x1, x0.
            #define TFQ5_MOE_EXACT_FMA_STEP(KOFF, WL, WH)                                    \
                {                                                                            \
                    const threadgroup half4* xa = sm.a4 + (k_base + (KOFF)) * STRIDE4;       \
                    float4 wl = float4(float(wv[WL]));                                       \
                    float4 wh = float4(float(wv[WH]));                                       \
                    TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {                          \
                        float4 x = float4(xa[v]);                                            \
                        blk_lo[v] = fma(wl, x, blk_lo[v]);                                   \
                        blk_hi[v] = fma(wh, x, blk_hi[v]);                                   \
                    }                                                                        \
                }
            TFQ5_MOE_EXACT_FMA_STEP(9u, 3u, 7u)
            TFQ5_MOE_EXACT_FMA_STEP(8u, 2u, 6u)
            TFQ5_MOE_EXACT_FMA_STEP(1u, 1u, 5u)
            TFQ5_MOE_EXACT_FMA_STEP(0u, 0u, 4u)
            #undef TFQ5_MOE_EXACT_FMA_STEP
        }
        float4 fsc = float4(float(sc_row[bc]));
        TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {
            acc_lo[v] = fma(blk_lo[v], fsc, acc_lo[v]);
            acc_hi[v] = fma(blk_hi[v], fsc, acc_hi[v]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    TFQ5_UNROLL for (uint v = 0u; v < VEC_M; ++v) {
        acc_lo[v] += simd_shuffle_xor(acc_lo[v], 1);
        acc_lo[v] += simd_shuffle_xor(acc_lo[v], 2);
        acc_hi[v] += simd_shuffle_xor(acc_hi[v], 1);
        acc_hi[v] += simd_shuffle_xor(acc_hi[v], 2);
        if ((lane & 3u) == 0u) {
            uint mb = v * 4u;
            if (mb + 0u < nb) {
                sm.out[(mb + 0u) * 128u + uint(sg) * 16u + g]      = acc_lo[v].x;
                sm.out[(mb + 0u) * 128u + uint(sg) * 16u + g + 8u] = acc_hi[v].x;
            }
            if (mb + 1u < nb) {
                sm.out[(mb + 1u) * 128u + uint(sg) * 16u + g]      = acc_lo[v].y;
                sm.out[(mb + 1u) * 128u + uint(sg) * 16u + g + 8u] = acc_hi[v].y;
            }
            if (mb + 2u < nb) {
                sm.out[(mb + 2u) * 128u + uint(sg) * 16u + g]      = acc_lo[v].z;
                sm.out[(mb + 2u) * 128u + uint(sg) * 16u + g + 8u] = acc_hi[v].z;
            }
            if (mb + 3u < nb) {
                sm.out[(mb + 3u) * 128u + uint(sg) * 16u + g]      = acc_lo[v].w;
                sm.out[(mb + 3u) * 128u + uint(sg) * 16u + g + 8u] = acc_hi[v].w;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rl = uint(sg); rl < nb; rl += 8u) {
        const threadgroup float* ys = sm.out + rl * 128u;
        float4 v = float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq5_fwht128_simd4(v, lane);
        if (has_sv) {
            v.x *= float(sv_ptr[r0 + lane +  0u]);
            v.y *= float(sv_ptr[r0 + lane + 32u]);
            v.z *= float(sv_ptr[r0 + lane + 64u]);
            v.w *= float(sv_ptr[r0 + lane + 96u]);
        }
        uint sl = sm_slots[rl];
        if (IS_UP) {
            float4 r = max(v, float4(0.0f));
            float4 a = r * r;
            tfq5_store4_padded(ACT_OUT + ulong(sl) * P.orig_n, r0, P.orig_n, lane, a, 0u);
        } else {
            device float* dst = Y_OUT + ulong(sl) * P.orig_n;
            uint i0 = r0 + uint(lane);
            if (i0 +  0u < P.orig_n) dst[i0 +  0u] = v.x;
            if (i0 + 32u < P.orig_n) dst[i0 + 32u] = v.y;
            if (i0 + 64u < P.orig_n) dst[i0 + 64u] = v.z;
            if (i0 + 96u < P.orig_n) dst[i0 + 96u] = v.w;
        }
    }
}

template <uint RATE_X2, bool IS_UP>
inline void tfq5_moe_exact_adapt(
    const device uint* W_rb,
    const device half* sc_row,
    const device half* su_ptr,
    const device half* sv_ptr,
    constant half* lut_fp16,
    bool has_su,
    bool has_sv,
    const device bfloat* X_in,
    device bfloat* ACT_OUT,
    device float* Y_OUT,
    const device uint* bucket_slots,
    constant Tfq5MoeParams& P,
    threadgroup Tfq5MoeExactSmBuf& sm,
    threadgroup uint* sm_slots,
    uint rb,
    uint tile_off,
    uint nb,
    ushort tid,
    ushort sg,
    ushort lane
) {
    if (uint(tid) < nb) sm_slots[tid] = bucket_slots[tile_off + uint(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (nb <= 4u) {
        tfq5_moe_exact_vec<RATE_X2, 1u, IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_slots, rb, nb, sg, lane);
    } else if (nb <= 8u) {
        tfq5_moe_exact_vec<RATE_X2, 2u, IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_slots, rb, nb, sg, lane);
    } else if (nb <= 12u) {
        tfq5_moe_exact_vec<RATE_X2, 3u, IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_slots, rb, nb, sg, lane);
    } else if (nb <= 16u) {
        tfq5_moe_exact_vec<RATE_X2, 4u, IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_slots, rb, nb, sg, lane);
    } else {
        tfq5_moe_exact_vec<RATE_X2, 5u, IS_UP>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X_in, ACT_OUT, Y_OUT, P, sm, sm_slots, rb, nb, sg, lane);
    }
}

// Grid: threadgroups(max_tiles, P.n / 128, 1) of 256 threads (8 simdgroups).
// Tile-major X order co-schedules tiles of the same (rb, expert) in L2 cache.
kernel void tfq5_moe_up_relu2_batched_bf16(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* X             [[buffer(7)]],
    const device Tfq5MoeTile* tiles    [[buffer(8)]],
    const device uint* bucket_slots    [[buffer(9)]],
    device bfloat* ACT_OUT             [[buffer(10)]],
    constant Tfq5MoeParams& P          [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    if (rb * 128u >= P.n) return;
    Tfq5MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq5ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq5MoeExactSmBuf sm;
    threadgroup uint sm_slots[TFQ5_MOE_TILE_BM];
    device float* unused_y = nullptr;

    switch (r2) {
        case 3u:  tfq5_moe_exact_adapt<3u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 4u:  tfq5_moe_exact_adapt<4u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 5u:  tfq5_moe_exact_adapt<5u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 6u:  tfq5_moe_exact_adapt<6u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 7u:  tfq5_moe_exact_adapt<7u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 8u:  tfq5_moe_exact_adapt<8u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 9u:  tfq5_moe_exact_adapt<9u,  true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        default:  tfq5_moe_exact_adapt<10u, true>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, X, ACT_OUT, unused_y, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
    }
}

// Grid: threadgroups(max_tiles, P.n / 128, 1) of 256 threads (8 simdgroups).
kernel void tfq5_moe_down_batched_f32(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    const device half* su_sv           [[buffer(2)]],
    constant half* lut_fp16            [[buffer(3)]],
    const device uchar* rb_rates       [[buffer(4)]],
    const device ulong* rb_woffs       [[buffer(5)]],
    const device Tfq5ExpertDesc* descs [[buffer(6)]],
    const device bfloat* ACT_IN        [[buffer(7)]],
    const device Tfq5MoeTile* tiles    [[buffer(8)]],
    const device uint* bucket_slots    [[buffer(9)]],
    device float* Y_OUT                [[buffer(10)]],
    constant Tfq5MoeParams& P          [[buffer(11)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.y;
    if (rb * 128u >= P.n) return;
    Tfq5MoeTile tl = tiles[gid.x];
    if (tl.nb == 0u) return;

    Tfq5ExpertDesc desc = descs[tl.expert];
    uint n_bc = P.k >> 7;
    uint r2 = 6u;
    const device uint* W_rb = tfq5_resolve_expert_rb(W, rb_rates, rb_woffs, desc, rb, n_bc, r2);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    bool has_su = ((desc.flags & TFQ5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_NO_VEC);
    bool has_sv = ((desc.flags & TFQ5_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ5_NO_VEC);
    const device half* su_ptr = has_su ? (su_sv + desc.su_off) : su_sv;
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off) : su_sv;

    threadgroup Tfq5MoeExactSmBuf sm;
    threadgroup uint sm_slots[TFQ5_MOE_TILE_BM];
    device bfloat* unused_act = nullptr;

    switch (r2) {
        case 3u:  tfq5_moe_exact_adapt<3u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 4u:  tfq5_moe_exact_adapt<4u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 5u:  tfq5_moe_exact_adapt<5u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 6u:  tfq5_moe_exact_adapt<6u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 7u:  tfq5_moe_exact_adapt<7u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 8u:  tfq5_moe_exact_adapt<8u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        case 9u:  tfq5_moe_exact_adapt<9u,  false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
        default:  tfq5_moe_exact_adapt<10u, false>(W_rb, sc_row, su_ptr, sv_ptr, lut_fp16, has_su, has_sv, ACT_IN, unused_act, Y_OUT, bucket_slots, P, sm, sm_slots, rb, tl.off, tl.nb, tid, sg, lane); break;
    }
}
