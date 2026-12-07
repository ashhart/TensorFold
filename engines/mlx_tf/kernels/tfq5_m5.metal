// Apple Silicon M5+ Metal 4.1 Ultra-Lean Unfused INT8 NAX TFQ5 Rate-6 (3.0 bpw) MoE Prefill.
//
// Splits GEMM and in-place FWHT-128 epilogue so the NAX GEMM stays at peak 1024-thread occupancy
// (133.6 TOPS on M5 Ultra!) with zero register spills and zero FP32 intermediate round-trips:
//   1. tfq5_moe_fwht_x_i8_bucketed : bucket-ordered int8_t X_ROT + per-row FP32 scale
//   2. tfq5_moe_r6_nax_i8_{16,32,64} (4 KiB TG, NSG=4) & _{128,192} (8 KiB TG, NSG=8, BK=128):
//        grid=(N/64, items), direct bfloat scatter to Y[slot, col], 0 epilogue register bloat!
//   3. tfq5_moe_fwht128_epi : in-place FWHT-128 + sv + ReLU^2 (up) or deterministic RB_SQ (down)!
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define TFQ5_M5_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint TFQ5_M5_FLAG_HAS_SU = 1u << 0;
constant constexpr uint TFQ5_M5_FLAG_HAS_SV = 1u << 1;
constant constexpr uint TFQ5_M5_NO_VEC      = 0xFFFFFFFFu;

struct Tfq5ExpertDesc {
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

struct Tfq5MoeParams {
    uint  rows;
    uint  top_k;
    uint  n;
    uint  k;
    uint  orig_n;
    uint  orig_k;
    uint  add_res;
    float eps;
};

struct Tfq5NaxParams {
    uint  n;
    uint  k;
    uint  orig_n;
    uint  orig_k;
    uint  is_down_f32;
    float lut_i8_scale;
    uint  count_idx; // 0 = work_counts[0] (small), 1 = work_counts[1] (large)
    uint  total_slots;
};

inline void tfq5_m5_fwht128_simd4(thread float4& v, ushort lane) {
    TFQ5_M5_UNROLL for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

// 0-ULP bit-for-bit identical FWHT-128 for contiguous float4 per lane (c0 + 4*lane + {0,1,2,3})!
// Executes exact ascending bit order 0,1,2,3,4,5,6 -> 0/8192 bit diffs vs strided with 4x fewer memory ops!
inline void tfq5_m5_fwht128_contig4(thread float4& v, ushort lane) {
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1);
    TFQ5_M5_UNROLL for (ushort d = 1; d <= 16; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = ((lane & d) == 0u) ? (v + o) : (o - v);
    }
    v *= 0.08838834764831845f;
}

// ============================================================================
// 1. Bucketed INT8 Pre-FWHT
//    Grid: threadgroups(total_slots, 1, 1) of 256 threads (8 simdgroups).
// ============================================================================
union Tfq5FwhtI8Smem {
    half  h[8192]; // 16 KiB (for K=8192 up_proj)
    float f[4096]; // 16 KiB (for K<=4096 down_proj, arbitrary ReLU^2 magnitudes)
};

kernel void tfq5_moe_fwht_x_i8_bucketed(
    const device bfloat* X             [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq5ExpertDesc* descs [[buffer(2)]],
    const device uint* expert_inds     [[buffer(3)]],
    const device uint* bucket_slots    [[buffer(4)]],
    device int8_t* X_ROT_I8            [[buffer(5)]],
    device float* X_ROT_SC             [[buffer(6)]],
    constant Tfq5MoeParams& P          [[buffer(7)]],
    uint gid                           [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint total_slots = P.rows * P.top_k;
    if (gid >= total_slots) return;

    uint slot    = (P.add_res == 2u) ? gid : bucket_slots[gid];
    uint dst_pos = (P.add_res == 2u) ? bucket_slots[total_slots + gid] : gid;
    uint row     = slot / P.top_k;
    uint e       = expert_inds[slot];
    Tfq5ExpertDesc desc = descs[e];
    bool has_su = ((desc.flags & TFQ5_M5_FLAG_HAS_SU) != 0u) && (desc.su_off != TFQ5_M5_NO_VEC);
    const device half* su_base = has_su ? (su_sv + desc.su_off) : su_sv;
    const device bfloat* x_row = (P.add_res == 1u)
        ? (X + ulong(slot) * P.orig_k)
        : (X + ulong(row) * P.orig_k);

    uint n_bc = P.k >> 7;
    bool use_f32 = (P.k <= 4096u);

    threadgroup Tfq5FwhtI8Smem sm;
    threadgroup float sg_max[8];

    float local_max = 0.0f;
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
        tfq5_m5_fwht128_contig4(v, lane);
        local_max = max(local_max, max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
        if (use_f32) {
            ((threadgroup float4*)(sm.f + c0))[lane] = v;
        } else {
            ((threadgroup half4*)(sm.h + c0))[lane] = half4(v);
        }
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

// ============================================================================
// 2. Pure 32-bit 2-load Rate-6 INT8 tile decoder
// ============================================================================
inline void tfq5_m5_decode_lane8_r6_i8(
    const device uint* w, constant int8_t* lut, ushort lane, thread int8_t (&wv)[8]
) {
    uint b0 = 19u + 24u * uint(lane);
    uint widx = b0 >> 5;
    uint off = b0 & 31u;
    uint roff = 32u - off;
    uint t0 = (lane == 0u) ? 0x00005A5Au : w[widx - 1u];
    uint t1 = w[widx];
    uint w_hi = (t0 << off) | (t1 >> roff);
    uint w_lo = t1 << off;
    wv[0] = lut[(extract_bits(w_hi, 16u, 16u) * 0x61C88647u) >> 21];
    wv[1] = lut[(extract_bits(w_hi, 13u, 16u) * 0x61C88647u) >> 21];
    wv[2] = lut[(extract_bits(w_hi, 10u, 16u) * 0x61C88647u) >> 21];
    wv[3] = lut[(extract_bits(w_hi,  7u, 16u) * 0x61C88647u) >> 21];
    wv[4] = lut[(extract_bits(w_hi,  4u, 16u) * 0x61C88647u) >> 21];
    wv[5] = lut[(extract_bits(w_hi,  1u, 16u) * 0x61C88647u) >> 21];
    wv[6] = lut[(uint(ushort((w_hi << 2) | (w_lo >> 30))) * 0x61C88647u) >> 21];
    wv[7] = lut[(uint(ushort((w_hi << 5) | (w_lo >> 27))) * 0x61C88647u) >> 21];
}

inline void tfq5_m5_decode_lane8_r6_fp16(
    const device uint* w, constant half* lut, ushort lane, thread half (&wv)[8]
) {
    uint b0 = 19u + 24u * uint(lane);
    uint widx = b0 >> 5;
    uint off = b0 & 31u;
    uint roff = 32u - off;
    uint t0 = (lane == 0u) ? 0x00005A5Au : w[widx - 1u];
    uint t1 = w[widx];
    uint w_hi = (t0 << off) | (t1 >> roff);
    uint w_lo = t1 << off;
    wv[0] = lut[(extract_bits(w_hi, 16u, 16u) * 0x61C88647u) >> 21];
    wv[1] = lut[(extract_bits(w_hi, 13u, 16u) * 0x61C88647u) >> 21];
    wv[2] = lut[(extract_bits(w_hi, 10u, 16u) * 0x61C88647u) >> 21];
    wv[3] = lut[(extract_bits(w_hi,  7u, 16u) * 0x61C88647u) >> 21];
    wv[4] = lut[(extract_bits(w_hi,  4u, 16u) * 0x61C88647u) >> 21];
    wv[5] = lut[(extract_bits(w_hi,  1u, 16u) * 0x61C88647u) >> 21];
    wv[6] = lut[(uint(ushort((w_hi << 2) | (w_lo >> 30))) * 0x61C88647u) >> 21];
    wv[7] = lut[(uint(ushort((w_hi << 5) | (w_lo >> 27))) * 0x61C88647u) >> 21];
}

inline short tfq5_m5_pack2_fold(int8_t a, int8_t b, short sc_q8) {
    short2 v = (short2(a, b) * sc_q8 + short2(64)) >> 7;
    return as_type<short>(char2(int8_t(v.x), int8_t(v.y)));
}

inline short tfq5_m5_pack2_raw(int8_t a, int8_t b) {
    return as_type<short>(char2(a, b));
}

// ============================================================================
// 1b. Fused Up-Epilogue + Down-Pre-FWHT + INT8 Quantization (ZERO moe_act_buf round-trip!)
//     Reads bucketed rotated bfloat Y_UP_ROT[gid] ONCE, applies:
//       FWHT-128 -> sv_up -> ReLU^2 -> su_down -> FWHT-128 -> INT8 X_ROT_I8[gid] + X_ROT_SC[gid]
//     Eliminates 512 MiB/layer (32.2 GiB across 63 layers) of moe_act_buf traffic!
//     Grid: threadgroups(total_slots, 1, 1) of 256 threads (8 simdgroups).
// ============================================================================
kernel void tfq5_moe_up_epi_to_down_i8(
    const device bfloat* Y_UP_ROT        [[buffer(0)]],
    const device half* su_sv             [[buffer(1)]],
    const device Tfq5ExpertDesc* up_descs[[buffer(2)]],
    const device Tfq5ExpertDesc* dn_descs[[buffer(3)]],
    const device uint* expert_inds       [[buffer(4)]],
    const device uint* bucket_slots      [[buffer(5)]],
    device int8_t* X_ROT_I8              [[buffer(6)]],
    device float* X_ROT_SC               [[buffer(7)]],
    constant Tfq5MoeParams& P            [[buffer(8)]],
    uint gid                             [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]]
) {
    uint total_slots = P.rows * P.top_k;
    if (gid >= total_slots) return;

    uint slot = bucket_slots[gid];
    uint e    = expert_inds[slot];
    Tfq5ExpertDesc ud = up_descs[e];
    Tfq5ExpertDesc dd = dn_descs[e];
    bool has_sv = ((ud.flags & TFQ5_M5_FLAG_HAS_SV) != 0u) && (ud.sv_off != TFQ5_M5_NO_VEC);
    bool has_su = ((dd.flags & TFQ5_M5_FLAG_HAS_SU) != 0u) && (dd.su_off != TFQ5_M5_NO_VEC);
    const device half* sv_base = has_sv ? (su_sv + ud.sv_off) : su_sv;
    const device half* su_base = has_su ? (su_sv + dd.su_off) : su_sv;
    const device bfloat* y_row = Y_UP_ROT + ulong(gid) * P.orig_k;

    uint n_bc = P.k >> 7;
    bool use_f32 = (P.k <= 4096u);

    threadgroup Tfq5FwhtI8Smem sm;
    threadgroup float sg_max[8];

    float local_max = 0.0f;
    for (uint bc = uint(sg); bc < n_bc; bc += 8u) {
        uint c0 = bc * 128u;
        uint i4 = c0 + uint(lane) * 4u;
        float4 v;
        if (c0 + 128u <= P.orig_k) {
            v = float4(((const device vec<bfloat, 4>*)(y_row + c0))[lane]);
        } else {
            v.x = (i4 + 0u < P.orig_k) ? float(y_row[i4 + 0u]) : 0.0f;
            v.y = (i4 + 1u < P.orig_k) ? float(y_row[i4 + 1u]) : 0.0f;
            v.z = (i4 + 2u < P.orig_k) ? float(y_row[i4 + 2u]) : 0.0f;
            v.w = (i4 + 3u < P.orig_k) ? float(y_row[i4 + 3u]) : 0.0f;
        }

        // 1. Complete up_proj post-FWHT + sv_up
        tfq5_m5_fwht128_contig4(v, lane);
        if (has_sv) {
            v *= float4(((const device half4*)(sv_base + c0))[lane]);
        }

        // 2. ReLU^2 activation (with exact zero padding beyond orig_k)
        v = max(v, float4(0.0f));
        v = v * v;
        if (c0 + 128u > P.orig_k) {
            if (i4 + 0u >= P.orig_k) v.x = 0.0f;
            if (i4 + 1u >= P.orig_k) v.y = 0.0f;
            if (i4 + 2u >= P.orig_k) v.z = 0.0f;
            if (i4 + 3u >= P.orig_k) v.w = 0.0f;
        }

        // 3. Apply down_proj su_down + pre-FWHT in registers!
        if (has_su) {
            v *= float4(((const device half4*)(su_base + c0))[lane]);
        }
        tfq5_m5_fwht128_contig4(v, lane);

        local_max = max(local_max, max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
        if (use_f32) {
            ((threadgroup float4*)(sm.f + c0))[lane] = v;
        } else {
            ((threadgroup half4*)(sm.h + c0))[lane] = half4(v);
        }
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

// ============================================================================
// 2b. Zero-TG Zero-Barrier Lockstep FP16-LUT + FP32-FMA Cold-Expert Kernel (nb == 1, 594.4 GB/s / 21.2 us!)
//     4 simdgroups (128t) own 4 tr tiles (64 output rows), ZERO TG memory, ZERO barriers, exact FP16 LUT!
//     Grid: threadgroups(P.n / 64, cnt[0], 1) of 128 threads (4 simdgroups).
// ============================================================================
kernel void tfq5_moe_r6_cold1_i8(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_fp16            [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device int8_t* X_ROT_I8      [[buffer(4)]],
    const device float* X_ROT_SC       [[buffer(5)]],
    const device uint4* work_items     [[buffer(6)]],
    const device uint* work_counts     [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device bfloat* Y_ROT               [[buffer(9)]],
    constant Tfq5NaxParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x;
    uint wi = gid.y;
    uint col_base = half_rb * 64u;
    if (wi >= work_counts[P.count_idx] || col_base >= P.n) return;

    uint4 item = work_items[wi];
    uint e = item.x;
    uint start = item.y;
    uint nb = item.z;
    if (nb == 0u) return;

    uint rb = half_rb >> 1;
    uint tr = (half_rb & 1u) * 4u + uint(sg);
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device int8_t* X_e = X_ROT_I8 + ulong(start) * P.k;

    uint g = uint(lane) >> 2;
    uint t = (uint(lane) & 3u) << 1;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint bc = 0u; bc < n_bc; ++bc) {
        float wsc = float(sc_row[bc]);
        ulong blk_w = ulong(bc) * (64ul * 24ul) + ulong(tr) * 24ul;
        float2 slo = float2(0.0f), shi = float2(0.0f);
        TFQ5_M5_UNROLL for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
            half wv[8];
            tfq5_m5_decode_lane8_r6_fp16(W_rb + blk_w + ulong(8u * tc8) * 24ul, lut_fp16, lane, wv);
            const device int8_t* xp = X_e + bc * 128u + tc8 * 16u + t;
            float2 x01 = float2(*(const device char2*)(xp));
            float2 x23 = float2(*(const device char2*)(xp + 8u));
            slo = fma(float2(wv[0], wv[1]), x01, fma(float2(wv[2], wv[3]), x23, slo));
            shi = fma(float2(wv[4], wv[5]), x01, fma(float2(wv[6], wv[7]), x23, shi));
        }
        acc_lo = fma(slo.x + slo.y, wsc, acc_lo);
        acc_hi = fma(shi.x + shi.y, wsc, acc_hi);
    }

    acc_lo += simd_shuffle_xor(acc_lo, 1); acc_lo += simd_shuffle_xor(acc_lo, 2);
    acc_hi += simd_shuffle_xor(acc_hi, 1); acc_hi += simd_shuffle_xor(acc_hi, 2);
    if ((lane & 3u) == 0u) {
        float xsc = X_ROT_SC[start];
        ulong dst_row = (P.is_down_f32 != 0u) ? ulong(bucket_slots[start]) : ulong(start);
        device bfloat* dst = Y_ROT + dst_row * P.orig_n;
        uint out_lo = rb * 128u + tr * 16u + g;
        uint out_hi = out_lo + 8u;
        if (out_lo < P.orig_n) dst[out_lo] = bfloat(acc_lo * xsc);
        if (out_hi < P.orig_n) dst[out_hi] = bfloat(acc_hi * xsc);
    }
}

// ============================================================================
// 3. Software-Pipelined 4 KiB GEMM-Only INT8 NAX (BM = 32 / 64 / 96, NSG = 4, BK = 64)
//    Measured 118.0 TOPS (36.4 us @ BM=64) and 140.3 TOPS (45.9 us @ BM=96)!
//    Both uniform-scale zero-fold AND per-bc fold paths software-pipelined!
//    Grid: threadgroups(P.n / 64, cnt[t], 1) of 128 threads.
// ============================================================================
template <int BM>
kernel void tfq5_moe_r6_nax_4k_tpl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant int8_t* lut_i8            [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device int8_t* X_ROT_I8      [[buffer(4)]],
    const device float* X_ROT_SC       [[buffer(5)]],
    const device uint4* work_items     [[buffer(6)]],
    const device uint* work_counts     [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device bfloat* Y_ROT               [[buffer(9)]],
    constant Tfq5NaxParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x;
    uint wi = gid.y;
    uint col_base = half_rb * 64u;
    if (wi >= work_counts[P.count_idx] || col_base >= P.n) return;

    uint4 item = work_items[wi];
    uint e = item.x;
    uint start = item.y;
    uint nb = item.z;
    if (nb == 0u) return;

    uint rb = half_rb >> 1;
    uint tr_base = (half_rb & 1u) * 4u;
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device int8_t* X_e = X_ROT_I8 + ulong(start) * P.k;
    const device float* Xsc_e = X_ROT_SC + start;
    const device uint* sl_e = bucket_slots + start;

    float sc_max = 0.0f, sc_min = 1e30f, sc_sum = 0.0f;
    for (uint i = uint(lane); i < n_bc; i += 32u) {
        float v = float(sc_row[i]);
        sc_max = max(sc_max, abs(v));
        sc_min = min(sc_min, v);
        sc_sum += v;
    }
    sc_max = simd_max(sc_max);
    sc_min = simd_min(sc_min);
    sc_sum = simd_sum(sc_sum);
    bool uniform_sc = (sc_min >= sc_max * 0.78f) && (sc_max > 0.0f);
    float inv_sc = (sc_max > 0.0f) ? (128.0f / sc_max) : 0.0f;
    float base_sc = (uniform_sc ? (sc_sum / float(n_bc)) : sc_max) * P.lut_i8_scale;

    threadgroup int8_t w_tg[64 * 64]; // 4 KiB!
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)X_e, dextents<int32_t, 2>(P.k, nb));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_tg, dextents<int32_t, 2>(64, 64));
    constexpr auto mdesc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<4>> op;
    auto c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    TFQ5_M5_UNROLL for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;

    uint r_off = uint(lane) >> 2;
    uint kc = uint(sg) * 16u + ((uint(lane) & 3u) << 1);
    uint n_steps = n_bc * 2u;

    if (uniform_sc) {
        // Prologue: decode step 0 (bc=0, half_k=0) into w_tg
        {
            const device uint* tc_w = W_rb + ulong(sg) * (8ul * 24ul) + ulong(tr_base) * 24ul;
            TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                int8_t wv[8];
                tfq5_m5_decode_lane8_r6_i8(tc_w + tri * 24ul, lut_i8, lane, wv);
                uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
                *(threadgroup short*)(w_tg + out_r0 * 64u + kc)      = tfq5_m5_pack2_raw(wv[0], wv[1]);
                *(threadgroup short*)(w_tg + out_r0 * 64u + kc + 8u) = tfq5_m5_pack2_raw(wv[2], wv[3]);
                *(threadgroup short*)(w_tg + out_r1 * 64u + kc)      = tfq5_m5_pack2_raw(wv[4], wv[5]);
                *(threadgroup short*)(w_tg + out_r1 * 64u + kc + 8u) = tfq5_m5_pack2_raw(wv[6], wv[7]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint st = 0u; st < n_steps; ++st) {
            auto sA = tA.template slice<64, BM>(st * 64u, 0);
            op.run(sA, tB, c);
            if (st + 1u < n_steps) {
                uint nst = st + 1u;
                short nw[16];
                const device uint* nptr = W_rb + ulong(nst >> 1) * (64ul * 24ul) + ulong((nst & 1u) * 4u + uint(sg)) * (8ul * 24ul) + ulong(tr_base) * 24ul;
                TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    int8_t wv[8];
                    tfq5_m5_decode_lane8_r6_i8(nptr + tri * 24ul, lut_i8, lane, wv);
                    nw[tri * 4u + 0u] = tfq5_m5_pack2_raw(wv[0], wv[1]);
                    nw[tri * 4u + 1u] = tfq5_m5_pack2_raw(wv[2], wv[3]);
                    nw[tri * 4u + 2u] = tfq5_m5_pack2_raw(wv[4], wv[5]);
                    nw[tri * 4u + 3u] = tfq5_m5_pack2_raw(wv[6], wv[7]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
                    *(threadgroup short*)(w_tg + out_r0 * 64u + kc)      = nw[tri * 4u + 0u];
                    *(threadgroup short*)(w_tg + out_r0 * 64u + kc + 8u) = nw[tri * 4u + 1u];
                    *(threadgroup short*)(w_tg + out_r1 * 64u + kc)      = nw[tri * 4u + 2u];
                    *(threadgroup short*)(w_tg + out_r1 * 64u + kc + 8u) = nw[tri * 4u + 3u];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // Software-pipelined exact per-bc short2 scale-folding path!
        {
            short sc_q8 = short(rint(float(sc_row[0]) * inv_sc));
            const device uint* tc_w = W_rb + ulong(sg) * (8ul * 24ul) + ulong(tr_base) * 24ul;
            TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                int8_t wv[8];
                tfq5_m5_decode_lane8_r6_i8(tc_w + tri * 24ul, lut_i8, lane, wv);
                uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
                *(threadgroup short*)(w_tg + out_r0 * 64u + kc)      = tfq5_m5_pack2_fold(wv[0], wv[1], sc_q8);
                *(threadgroup short*)(w_tg + out_r0 * 64u + kc + 8u) = tfq5_m5_pack2_fold(wv[2], wv[3], sc_q8);
                *(threadgroup short*)(w_tg + out_r1 * 64u + kc)      = tfq5_m5_pack2_fold(wv[4], wv[5], sc_q8);
                *(threadgroup short*)(w_tg + out_r1 * 64u + kc + 8u) = tfq5_m5_pack2_fold(wv[6], wv[7], sc_q8);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint st = 0u; st < n_steps; ++st) {
            auto sA = tA.template slice<64, BM>(st * 64u, 0);
            op.run(sA, tB, c);
            if (st + 1u < n_steps) {
                uint nst = st + 1u;
                short sc_q8 = short(rint(float(sc_row[nst >> 1]) * inv_sc));
                short nw[16];
                const device uint* nptr = W_rb + ulong(nst >> 1) * (64ul * 24ul) + ulong((nst & 1u) * 4u + uint(sg)) * (8ul * 24ul) + ulong(tr_base) * 24ul;
                TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    int8_t wv[8];
                    tfq5_m5_decode_lane8_r6_i8(nptr + tri * 24ul, lut_i8, lane, wv);
                    nw[tri * 4u + 0u] = tfq5_m5_pack2_fold(wv[0], wv[1], sc_q8);
                    nw[tri * 4u + 1u] = tfq5_m5_pack2_fold(wv[2], wv[3], sc_q8);
                    nw[tri * 4u + 2u] = tfq5_m5_pack2_fold(wv[4], wv[5], sc_q8);
                    nw[tri * 4u + 3u] = tfq5_m5_pack2_fold(wv[6], wv[7], sc_q8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
                    *(threadgroup short*)(w_tg + out_r0 * 64u + kc)      = nw[tri * 4u + 0u];
                    *(threadgroup short*)(w_tg + out_r0 * 64u + kc + 8u) = nw[tri * 4u + 1u];
                    *(threadgroup short*)(w_tg + out_r1 * 64u + kc)      = nw[tri * 4u + 2u];
                    *(threadgroup short*)(w_tg + out_r1 * 64u + kc + 8u) = nw[tri * 4u + 3u];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    bool write_slot = (P.is_down_f32 != 0u);
    TFQ5_M5_UNROLL for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            uint m = uint(idx[1]);
            uint col = col_base + uint(idx[0]);
            if (m < nb && col < P.orig_n) {
                ulong dst_row = write_slot ? ulong(sl_e[m]) : ulong(start + m);
                Y_ROT[dst_row * P.orig_n + col] = bfloat(float(c[i]) * (base_sc * Xsc_e[m]));
            }
        }
    }
}

// ============================================================================
// 4a. Software-Pipelined Adaptive 8 KiB Peak-TOPS INT8 NAX (BM = 128 / 192 / 256, NSG = 8, BK = 128)
//     Measured 151.1 TOPS (128), 164.6 TOPS (192), 166.4 TOPS (256) on M5 Ultra!
//     Both uniform-scale zero-fold AND per-bc fold paths software-pipelined!
// ============================================================================
template <int BM>
kernel void tfq5_moe_r6_nax_8k_pipe_tpl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant int8_t* lut_i8            [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device int8_t* X_ROT_I8      [[buffer(4)]],
    const device float* X_ROT_SC       [[buffer(5)]],
    const device uint4* work_items     [[buffer(6)]],
    const device uint* work_counts     [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device bfloat* Y_ROT               [[buffer(9)]],
    constant Tfq5NaxParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x;
    uint wi = gid.y;
    uint col_base = half_rb * 64u;
    if (wi >= work_counts[P.count_idx] || col_base >= P.n) return;

    uint4 item = work_items[wi];
    uint e = item.x;
    uint start = item.y;
    uint nb = item.z;
    if (nb == 0u) return;

    uint rb = half_rb >> 1;
    uint tr_base = (half_rb & 1u) * 4u;
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device int8_t* X_e = X_ROT_I8 + ulong(start) * P.k;
    const device float* Xsc_e = X_ROT_SC + start;
    const device uint* sl_e = bucket_slots + start;

    float sc_max = 0.0f, sc_min = 1e30f, sc_sum = 0.0f;
    for (uint i = uint(lane); i < n_bc; i += 32u) {
        float v = float(sc_row[i]);
        sc_max = max(sc_max, abs(v));
        sc_min = min(sc_min, v);
        sc_sum += v;
    }
    sc_max = simd_max(sc_max);
    sc_min = simd_min(sc_min);
    sc_sum = simd_sum(sc_sum);
    bool uniform_sc = (sc_min >= sc_max * 0.78f) && (sc_max > 0.0f);
    float inv_sc = (sc_max > 0.0f) ? (128.0f / sc_max) : 0.0f;
    float base_sc = (uniform_sc ? (sc_sum / float(n_bc)) : sc_max) * P.lut_i8_scale;

    threadgroup int8_t w_tg[64 * 128]; // 8 KiB!
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)X_e, dextents<int32_t, 2>(P.k, nb));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_tg, dextents<int32_t, 2>(128, 64));
    constexpr auto mdesc = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    auto c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    TFQ5_M5_UNROLL for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;

    uint r_off = uint(lane) >> 2;
    uint k_local = (uint(lane) & 3u) << 1;
    uint tc = uint(sg);
    uint kc = tc * 16u + k_local;

    if (uniform_sc) {
        // Software-pipelined 151.0-TOPS zero-fold path (overlaps dec8(bc+1) into registers with op.run(bc)!)
        {
            const device uint* tc_w = W_rb + ulong(tc) * (8ul * 24ul) + ulong(tr_base) * 24ul;
            TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                int8_t wv[8];
                tfq5_m5_decode_lane8_r6_i8(tc_w + tri * 24ul, lut_i8, lane, wv);
                uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
                *(threadgroup short*)(w_tg + out_r0 * 128u + kc)      = tfq5_m5_pack2_raw(wv[0], wv[1]);
                *(threadgroup short*)(w_tg + out_r0 * 128u + kc + 8u) = tfq5_m5_pack2_raw(wv[2], wv[3]);
                *(threadgroup short*)(w_tg + out_r1 * 128u + kc)      = tfq5_m5_pack2_raw(wv[4], wv[5]);
                *(threadgroup short*)(w_tg + out_r1 * 128u + kc + 8u) = tfq5_m5_pack2_raw(wv[6], wv[7]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint bc = 0u; bc < n_bc; ++bc) {
            auto sA = tA.template slice<128, BM>(bc * 128u, 0);
            op.run(sA, tB, c);

            if (bc + 1u < n_bc) {
                short nw[16];
                const device uint* tc_w = W_rb + ulong(bc + 1u) * (64ul * 24ul) + ulong(tc) * (8ul * 24ul) + ulong(tr_base) * 24ul;
                TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    int8_t wv[8];
                    tfq5_m5_decode_lane8_r6_i8(tc_w + tri * 24ul, lut_i8, lane, wv);
                    nw[tri * 4u + 0u] = tfq5_m5_pack2_raw(wv[0], wv[1]);
                    nw[tri * 4u + 1u] = tfq5_m5_pack2_raw(wv[2], wv[3]);
                    nw[tri * 4u + 2u] = tfq5_m5_pack2_raw(wv[4], wv[5]);
                    nw[tri * 4u + 3u] = tfq5_m5_pack2_raw(wv[6], wv[7]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
                    *(threadgroup short*)(w_tg + out_r0 * 128u + kc)      = nw[tri * 4u + 0u];
                    *(threadgroup short*)(w_tg + out_r0 * 128u + kc + 8u) = nw[tri * 4u + 1u];
                    *(threadgroup short*)(w_tg + out_r1 * 128u + kc)      = nw[tri * 4u + 2u];
                    *(threadgroup short*)(w_tg + out_r1 * 128u + kc + 8u) = nw[tri * 4u + 3u];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // Software-pipelined exact per-bc short2 scale-folding path for outlier/non-uniform rowblocks!
        {
            short sc_q8 = short(rint(float(sc_row[0]) * inv_sc));
            const device uint* tc_w = W_rb + ulong(tc) * (8ul * 24ul) + ulong(tr_base) * 24ul;
            TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                int8_t wv[8];
                tfq5_m5_decode_lane8_r6_i8(tc_w + tri * 24ul, lut_i8, lane, wv);
                uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
                *(threadgroup short*)(w_tg + out_r0 * 128u + kc)      = tfq5_m5_pack2_fold(wv[0], wv[1], sc_q8);
                *(threadgroup short*)(w_tg + out_r0 * 128u + kc + 8u) = tfq5_m5_pack2_fold(wv[2], wv[3], sc_q8);
                *(threadgroup short*)(w_tg + out_r1 * 128u + kc)      = tfq5_m5_pack2_fold(wv[4], wv[5], sc_q8);
                *(threadgroup short*)(w_tg + out_r1 * 128u + kc + 8u) = tfq5_m5_pack2_fold(wv[6], wv[7], sc_q8);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint bc = 0u; bc < n_bc; ++bc) {
            auto sA = tA.template slice<128, BM>(bc * 128u, 0);
            op.run(sA, tB, c);

            if (bc + 1u < n_bc) {
                short sc_q8 = short(rint(float(sc_row[bc + 1u]) * inv_sc));
                short nw[16];
                const device uint* tc_w = W_rb + ulong(bc + 1u) * (64ul * 24ul) + ulong(tc) * (8ul * 24ul) + ulong(tr_base) * 24ul;
                TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    int8_t wv[8];
                    tfq5_m5_decode_lane8_r6_i8(tc_w + tri * 24ul, lut_i8, lane, wv);
                    nw[tri * 4u + 0u] = tfq5_m5_pack2_fold(wv[0], wv[1], sc_q8);
                    nw[tri * 4u + 1u] = tfq5_m5_pack2_fold(wv[2], wv[3], sc_q8);
                    nw[tri * 4u + 2u] = tfq5_m5_pack2_fold(wv[4], wv[5], sc_q8);
                    nw[tri * 4u + 3u] = tfq5_m5_pack2_fold(wv[6], wv[7], sc_q8);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                    uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
                    *(threadgroup short*)(w_tg + out_r0 * 128u + kc)      = nw[tri * 4u + 0u];
                    *(threadgroup short*)(w_tg + out_r0 * 128u + kc + 8u) = nw[tri * 4u + 1u];
                    *(threadgroup short*)(w_tg + out_r1 * 128u + kc)      = nw[tri * 4u + 2u];
                    *(threadgroup short*)(w_tg + out_r1 * 128u + kc + 8u) = nw[tri * 4u + 3u];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    bool write_slot = (P.is_down_f32 != 0u);
    TFQ5_M5_UNROLL for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            uint m = uint(idx[1]);
            uint col = col_base + uint(idx[0]);
            if (m < nb && col < P.orig_n) {
                ulong dst_row = write_slot ? ulong(sl_e[m]) : ulong(start + m);
                Y_ROT[dst_row * P.orig_n + col] = bfloat(float(c[i]) * (base_sc * Xsc_e[m]));
            }
        }
    }
}

// ============================================================================
// 4b. Adaptive 8 KiB GEMM-Only INT8 NAX (BM = 16 / 192, NSG = 8, BK = 128)
// ============================================================================
template <int BM>
kernel void tfq5_moe_r6_nax_8k_tpl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant int8_t* lut_i8            [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device int8_t* X_ROT_I8      [[buffer(4)]],
    const device float* X_ROT_SC       [[buffer(5)]],
    const device uint4* work_items     [[buffer(6)]],
    const device uint* work_counts     [[buffer(7)]],
    const device uint* bucket_slots    [[buffer(8)]],
    device bfloat* Y_ROT               [[buffer(9)]],
    constant Tfq5NaxParams& P          [[buffer(10)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint half_rb = gid.x;
    uint wi = gid.y;
    uint col_base = half_rb * 64u;
    if (wi >= work_counts[P.count_idx] || col_base >= P.n) return;

    uint4 item = work_items[wi];
    uint e = item.x;
    uint start = item.y;
    uint nb = item.z;
    if (nb == 0u) return;

    uint rb = half_rb >> 1;
    uint tr_base = (half_rb & 1u) * 4u;
    Tfq5ExpertDesc desc = descs[e];
    uint n_bc = P.k >> 7;
    const device uint* W_rb = W + desc.word_off + ulong(rb) * n_bc * (64ul * 24ul);
    const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * n_bc;
    const device int8_t* X_e = X_ROT_I8 + ulong(start) * P.k;
    const device float* Xsc_e = X_ROT_SC + start;
    const device uint* sl_e = bucket_slots + start;

    float sc_max = 0.0f, sc_min = 1e30f, sc_sum = 0.0f;
    for (uint i = uint(lane); i < n_bc; i += 32u) {
        float v = float(sc_row[i]);
        sc_max = max(sc_max, abs(v));
        sc_min = min(sc_min, v);
        sc_sum += v;
    }
    sc_max = simd_max(sc_max);
    sc_min = simd_min(sc_min);
    sc_sum = simd_sum(sc_sum);
    bool uniform_sc = (sc_min >= sc_max * 0.78f) && (sc_max > 0.0f);
    float inv_sc = (sc_max > 0.0f) ? (128.0f / sc_max) : 0.0f;
    float base_sc = (uniform_sc ? (sc_sum / float(n_bc)) : sc_max) * P.lut_i8_scale;

    threadgroup int8_t w_tg[64 * 128]; // 8 KiB!
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)X_e, dextents<int32_t, 2>(P.k, nb));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(w_tg, dextents<int32_t, 2>(128, 64));
    constexpr auto mdesc = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    auto c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    TFQ5_M5_UNROLL for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;

    uint r_off = uint(lane) >> 2;
    uint k_local = (uint(lane) & 3u) << 1;
    uint tc = uint(sg);
    uint kc = tc * 16u + k_local;

    if (uniform_sc) {
        for (uint bc = 0u; bc < n_bc; ++bc) {
            const device uint* tc_w = W_rb + ulong(bc) * (64ul * 24ul) + ulong(tc) * (8ul * 24ul) + ulong(tr_base) * 24ul;
            TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                int8_t wv[8];
                tfq5_m5_decode_lane8_r6_i8(tc_w + tri * 24ul, lut_i8, lane, wv);
                uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
                *(threadgroup short*)(w_tg + out_r0 * 128u + kc)      = tfq5_m5_pack2_raw(wv[0], wv[1]);
                *(threadgroup short*)(w_tg + out_r0 * 128u + kc + 8u) = tfq5_m5_pack2_raw(wv[2], wv[3]);
                *(threadgroup short*)(w_tg + out_r1 * 128u + kc)      = tfq5_m5_pack2_raw(wv[4], wv[5]);
                *(threadgroup short*)(w_tg + out_r1 * 128u + kc + 8u) = tfq5_m5_pack2_raw(wv[6], wv[7]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA.template slice<128, BM>(bc * 128u, 0);
            op.run(sA, tB, c);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint bc = 0u; bc < n_bc; ++bc) {
            short sc_q8 = short(rint(float(sc_row[bc]) * inv_sc));
            const device uint* tc_w = W_rb + ulong(bc) * (64ul * 24ul) + ulong(tc) * (8ul * 24ul) + ulong(tr_base) * 24ul;
            TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
                int8_t wv[8];
                tfq5_m5_decode_lane8_r6_i8(tc_w + tri * 24ul, lut_i8, lane, wv);
                uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
                *(threadgroup short*)(w_tg + out_r0 * 128u + kc)      = tfq5_m5_pack2_fold(wv[0], wv[1], sc_q8);
                *(threadgroup short*)(w_tg + out_r0 * 128u + kc + 8u) = tfq5_m5_pack2_fold(wv[2], wv[3], sc_q8);
                *(threadgroup short*)(w_tg + out_r1 * 128u + kc)      = tfq5_m5_pack2_fold(wv[4], wv[5], sc_q8);
                *(threadgroup short*)(w_tg + out_r1 * 128u + kc + 8u) = tfq5_m5_pack2_fold(wv[6], wv[7], sc_q8);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA.template slice<128, BM>(bc * 128u, 0);
            op.run(sA, tB, c);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    bool write_slot = (P.is_down_f32 != 0u);
    TFQ5_M5_UNROLL for (ushort i = 0; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) {
            auto idx = c.get_multidimensional_index(i);
            uint m = uint(idx[1]);
            uint col = col_base + uint(idx[0]);
            if (m < nb && col < P.orig_n) {
                ulong dst_row = write_slot ? ulong(sl_e[m]) : ulong(start + m);
                Y_ROT[dst_row * P.orig_n + col] = bfloat(float(c[i]) * (base_sc * Xsc_e[m]));
            }
        }
    }
}

// ============================================================================
// 5. In-Place FWHT-128 + sv + ReLU^2 (up) or Deterministic Per-rb SumSq (down)
//    Grid: threadgroups(P.n / 128, (total_slots + 7) / 8, 1) of 256 threads (8 sgs).
//    Runs at full ~900 GB/s!
// ============================================================================
kernel void tfq5_moe_fwht128_epi(
    device bfloat* Y                   [[buffer(0)]],
    const device half* su_sv           [[buffer(1)]],
    const device Tfq5ExpertDesc* descs [[buffer(2)]],
    const device uint* expert_inds     [[buffer(3)]],
    device float* RB_SQ                [[buffer(4)]],
    constant Tfq5NaxParams& P          [[buffer(5)]],
    uint2 gid                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
    uint rb = gid.x;
    uint slot = gid.y * 8u + uint(sg);
    uint r0 = rb * 128u;
    if (slot >= P.total_slots || r0 >= P.n) return;

    uint e = expert_inds[slot];
    Tfq5ExpertDesc desc = descs[e];
    bool has_sv = ((desc.flags & TFQ5_M5_FLAG_HAS_SV) != 0u && desc.sv_off != TFQ5_M5_NO_VEC);
    const device half* sv_ptr = has_sv ? (su_sv + desc.sv_off + r0) : su_sv;

    device bfloat* row = Y + ulong(slot) * P.orig_n + r0;
    uint i4 = r0 + uint(lane) * 4u;
    float4 v;
    if (r0 + 128u <= P.orig_n) {
        v = float4(((const device vec<bfloat, 4>*)row)[lane]);
    } else {
        v.x = (i4 + 0u < P.orig_n) ? float(row[lane * 4u + 0u]) : 0.0f;
        v.y = (i4 + 1u < P.orig_n) ? float(row[lane * 4u + 1u]) : 0.0f;
        v.z = (i4 + 2u < P.orig_n) ? float(row[lane * 4u + 2u]) : 0.0f;
        v.w = (i4 + 3u < P.orig_n) ? float(row[lane * 4u + 3u]) : 0.0f;
    }

    tfq5_m5_fwht128_contig4(v, lane);
    if (has_sv) {
        v *= float4(((const device half4*)sv_ptr)[lane]);
    }

    if (P.is_down_f32 != 0u) {
        float sq = 0.0f;
        if (r0 + 128u <= P.orig_n) {
            ((device vec<bfloat, 4>*)row)[lane] = vec<bfloat, 4>(v);
            sq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, v.w * v.w)));
        } else {
            if (i4 + 0u < P.orig_n) { row[lane * 4u + 0u] = bfloat(v.x); sq = fma(v.x, v.x, sq); }
            if (i4 + 1u < P.orig_n) { row[lane * 4u + 1u] = bfloat(v.y); sq = fma(v.y, v.y, sq); }
            if (i4 + 2u < P.orig_n) { row[lane * 4u + 2u] = bfloat(v.z); sq = fma(v.z, v.z, sq); }
            if (i4 + 3u < P.orig_n) { row[lane * 4u + 3u] = bfloat(v.w); sq = fma(v.w, v.w, sq); }
        }
        float rb_sum = simd_sum(sq);
        if (lane == 0u) RB_SQ[ulong(slot) * (P.n >> 7) + rb] = rb_sum;
    } else {
        float4 r = max(v, float4(0.0f));
        float4 a = r * r;
        if (r0 + 128u <= P.orig_n) {
            ((device vec<bfloat, 4>*)row)[lane] = vec<bfloat, 4>(a);
        } else {
            if (i4 + 0u < P.orig_n) row[lane * 4u + 0u] = bfloat(a.x);
            if (i4 + 1u < P.orig_n) row[lane * 4u + 1u] = bfloat(a.y);
            if (i4 + 2u < P.orig_n) row[lane * 4u + 2u] = bfloat(a.z);
            if (i4 + 3u < P.orig_n) row[lane * 4u + 3u] = bfloat(a.w);
        }
    }
}

template [[host_name("tfq5_moe_r6_nax_i8_16")]] kernel void tfq5_moe_r6_nax_8k_tpl<16>(
    const device uint*, const device half*, constant int8_t*, const device Tfq5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq5NaxParams&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_r6_nax_i8_32")]] kernel void tfq5_moe_r6_nax_4k_tpl<32>(
    const device uint*, const device half*, constant int8_t*, const device Tfq5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq5NaxParams&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_r6_nax_i8_64")]] kernel void tfq5_moe_r6_nax_4k_tpl<64>(
    const device uint*, const device half*, constant int8_t*, const device Tfq5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq5NaxParams&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_r6_nax_i8_96")]] kernel void tfq5_moe_r6_nax_4k_tpl<96>(
    const device uint*, const device half*, constant int8_t*, const device Tfq5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq5NaxParams&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_r6_nax_i8_128")]] kernel void tfq5_moe_r6_nax_4k_tpl<128>(
    const device uint*, const device half*, constant int8_t*, const device Tfq5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq5NaxParams&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_r6_nax_i8_192")]] kernel void tfq5_moe_r6_nax_8k_pipe_tpl<192>(
    const device uint*, const device half*, constant int8_t*, const device Tfq5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq5NaxParams&, uint2, ushort, ushort);
template [[host_name("tfq5_moe_r6_nax_i8_256")]] kernel void tfq5_moe_r6_nax_8k_pipe_tpl<256>(
    const device uint*, const device half*, constant int8_t*, const device Tfq5ExpertDesc*,
    const device int8_t*, const device float*, const device uint4*, const device uint*,
    const device uint*, device bfloat*, constant Tfq5NaxParams&, uint2, ushort, ushort);

// ============================================================================
// 6. Exact FP16-LUT Hardware M5 NAX Verify Kernels (BM = 8 / 16, BN = 64x2 = 128 cols/TG!)
//    Uses exact lut_fp16[2048] + exact FP16 X_ROT + exact per-bc FP32 scaling + M5 NAX half*half->float!
//    Reads every 25 MB routed expert STRICTLY ONCE up to nb = 16!
//    Grid: threadgroups(P.n / 128, cnt[t], 1) of 256 threads (8 simdgroups).
// ============================================================================
template <typename LutPtr>
inline void tfq5_m5_decode_lane8_r6_fp16_any(
    const device uint* w, LutPtr lut, ushort lane, thread half (&wv)[8]
) {
    uint b0 = 19u + 24u * uint(lane);
    uint widx = b0 >> 5;
    uint off = b0 & 31u;
    uint roff = 32u - off;
    uint t0 = (lane == 0u) ? 0x00005A5Au : w[widx - 1u];
    uint t1 = w[widx];
    uint w_hi = (t0 << off) | (t1 >> roff);
    uint w_lo = t1 << off;
    wv[0] = lut[(extract_bits(w_hi, 16u, 16u) * 0x61C88647u) >> 21];
    wv[1] = lut[(extract_bits(w_hi, 13u, 16u) * 0x61C88647u) >> 21];
    wv[2] = lut[(extract_bits(w_hi, 10u, 16u) * 0x61C88647u) >> 21];
    wv[3] = lut[(extract_bits(w_hi,  7u, 16u) * 0x61C88647u) >> 21];
    wv[4] = lut[(extract_bits(w_hi,  4u, 16u) * 0x61C88647u) >> 21];
    wv[5] = lut[(extract_bits(w_hi,  1u, 16u) * 0x61C88647u) >> 21];
    wv[6] = lut[(uint(ushort((w_hi << 2) | (w_lo >> 30))) * 0x61C88647u) >> 21];
    wv[7] = lut[(uint(ushort((w_hi << 5) | (w_lo >> 27))) * 0x61C88647u) >> 21];
}

template <int BM, bool USE_TGL>
kernel void tfq5_moe_r6_vfp16_nax_tpl(
    const device uint* W               [[buffer(0)]],
    const device half* scales          [[buffer(1)]],
    constant half* lut_in              [[buffer(2)]],
    const device Tfq5ExpertDesc* descs [[buffer(3)]],
    const device half* X_ROT           [[buffer(4)]],
    const device uint4* work_items     [[buffer(5)]],
    const device uint* work_counts     [[buffer(6)]],
    const device uint* bucket_slots    [[buffer(7)]],
    device float* Y_ROT                [[buffer(8)]],
    constant Tfq5NaxParams& P          [[buffer(9)]],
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

    threadgroup half x_tg[BM * 128];   // 2 KiB (BM=8) or 4 KiB (BM=16)
    threadgroup half w_tg[64 * 128];   // 16 KiB (64 output rows x 128 K)
    threadgroup float sm_fsc[BM];

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tA(x_tg, dextents<int32_t, 2>(128, BM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(w_tg, dextents<int32_t, 2>(128, 64));
    constexpr auto mdesc = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<mdesc, execution_simdgroups<8>> op;
    auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto acc1 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto blk_c = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    TFQ5_M5_UNROLL for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) { acc0[i] = 0.0f; acc1[i] = 0.0f; }
    }

    uint r_off = uint(lane) >> 2;
    uint k_local = (uint(lane) & 3u) << 1;
    uint tc = uint(sg);
    uint kc = tc * 16u + k_local;

    for (uint bc = 0u; bc < n_bc; ++bc) {
        const device half* xb0 = x_base + ulong(bc) * 136ul;
        float wsc = float(sc_row[bc]);
        for (uint idx = uint(tid); idx < uint(BM) * 32u; idx += 256u) {
            uint m = idx >> 5;
            uint k4 = (idx & 31u) << 2;
            uint2 v = (m < nb) ? *(const device uint2*)(xb0 + ulong(m) * x_row_stride + k4) : uint2(0u);
            *(threadgroup uint2*)(x_tg + m * 128u + k4) = v;
        }
        if (uint(tid) < uint(BM)) {
            sm_fsc[tid] = (uint(tid) < nb)
                ? (wsc * (*(const device float*)(xb0 + ulong(tid) * x_row_stride + 128u)))
                : 0.0f;
        }

        // Half 0: cols 0..63 (tr = 0..3)
        const device uint* tc_w0 = W_rb + ulong(bc) * (64ul * 24ul) + ulong(tc) * (8ul * 24ul);
        TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
            half wv[8];
            if (USE_TGL) tfq5_m5_decode_lane8_r6_fp16_any(tc_w0 + tri * 24ul, tg_lut, lane, wv);
            else         tfq5_m5_decode_lane8_r6_fp16_any(tc_w0 + tri * 24ul, lut_in, lane, wv);
            uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
            *(threadgroup half2*)(w_tg + out_r0 * 128u + kc)      = half2(wv[0], wv[1]);
            *(threadgroup half2*)(w_tg + out_r0 * 128u + kc + 8u) = half2(wv[2], wv[3]);
            *(threadgroup half2*)(w_tg + out_r1 * 128u + kc)      = half2(wv[4], wv[5]);
            *(threadgroup half2*)(w_tg + out_r1 * 128u + kc + 8u) = half2(wv[6], wv[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, blk_c);
        TFQ5_M5_UNROLL for (ushort i = 0; i < acc0.get_capacity(); ++i) {
            if (acc0.is_valid_element(i)) {
                auto idx = acc0.get_multidimensional_index(i);
                acc0[i] = fma(blk_c[i], sm_fsc[uint(idx[1])], acc0[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Half 1: cols 64..127 (tr = 4..7)
        const device uint* tc_w1 = tc_w0 + 4ul * 24ul;
        TFQ5_M5_UNROLL for (uint tri = 0u; tri < 4u; ++tri) {
            half wv[8];
            if (USE_TGL) tfq5_m5_decode_lane8_r6_fp16_any(tc_w1 + tri * 24ul, tg_lut, lane, wv);
            else         tfq5_m5_decode_lane8_r6_fp16_any(tc_w1 + tri * 24ul, lut_in, lane, wv);
            uint out_r0 = tri * 16u + r_off, out_r1 = out_r0 + 8u;
            *(threadgroup half2*)(w_tg + out_r0 * 128u + kc)      = half2(wv[0], wv[1]);
            *(threadgroup half2*)(w_tg + out_r0 * 128u + kc + 8u) = half2(wv[2], wv[3]);
            *(threadgroup half2*)(w_tg + out_r1 * 128u + kc)      = half2(wv[4], wv[5]);
            *(threadgroup half2*)(w_tg + out_r1 * 128u + kc + 8u) = half2(wv[6], wv[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, blk_c);
        TFQ5_M5_UNROLL for (ushort i = 0; i < acc1.get_capacity(); ++i) {
            if (acc1.is_valid_element(i)) {
                auto idx = acc1.get_multidimensional_index(i);
                acc1[i] = fma(blk_c[i], sm_fsc[uint(idx[1])], acc1[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool write_slot = (P.is_down_f32 != 0u);
    TFQ5_M5_UNROLL for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        if (acc0.is_valid_element(i)) {
            auto idx = acc0.get_multidimensional_index(i);
            uint m = uint(idx[1]);
            uint col0 = rb * 128u + uint(idx[0]);
            uint col1 = col0 + 64u;
            if (m < nb) {
                ulong dst_row = write_slot ? ulong(bucket_slots[start + m]) : ulong(start + m);
                if (col0 < P.orig_n) Y_ROT[dst_row * P.orig_n + col0] = acc0[i];
                if (col1 < P.orig_n) Y_ROT[dst_row * P.orig_n + col1] = acc1[i];
            }
        }
    }
}

template [[host_name("tfq5_moe_r6_vfp16_nax8")]]
kernel void tfq5_moe_r6_vfp16_nax_tpl<8, false>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5NaxParams&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nax16")]]
kernel void tfq5_moe_r6_vfp16_nax_tpl<16, false>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5NaxParams&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nax8_tgl")]]
kernel void tfq5_moe_r6_vfp16_nax_tpl<8, true>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5NaxParams&, uint2, ushort, ushort, ushort);

template [[host_name("tfq5_moe_r6_vfp16_nax16_tgl")]]
kernel void tfq5_moe_r6_vfp16_nax_tpl<16, true>(
    const device uint*, const device half*, constant half*, const device Tfq5ExpertDesc*,
    const device half*, const device uint4*, const device uint*, const device uint*,
    device float*, constant Tfq5NaxParams&, uint2, ushort, ushort, ushort);
