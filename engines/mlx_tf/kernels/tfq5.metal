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
