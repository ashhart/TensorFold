// Prefill Metal 4 NAX BF16 GEMM (BF16/F32) and fused clamped SwiGLU for Ling-3.1/3.2 (row-major BF16, rows > 16).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct LingBf16NaxArgs {
    uint rows;
    uint n;
    uint k;
    uint ldy;
    uint col_off;
    float limit;
    uint pad0;
    uint pad1;
};

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline uint2 ling_swizzle_tg(uint2 tg, uint2 tgs, uint gm_max) {
    const uint lin = tg.y * tgs.x + tg.x;
    const uint band_tiles = gm_max * tgs.x;
    const uint band = lin / band_tiles;
    const uint m_start = band * gm_max;
    const uint gm = min(gm_max, tgs.y - m_start);
    const uint rem = lin - band * band_tiles;
    const uint tn = rem / gm;
    const uint tm = m_start + (rem - tn * gm);
    return uint2(tn, tm);
}

// General prefill BF16 GEMM (N >= 1024): Metal 4 NAX matmul2d (BM=64, BN=128, 4 SGs, direct TG order, 0 B TG SRAM).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_nax_gemm(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant LingBf16NaxArgs& a [[buffer(3)]],
    uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]
) {
    (void)tgs;
    constexpr int BM = 64, BN = 128;
    const uint2 tg = tg_in;
    const uint m0 = tg.y * uint(BM);
    const uint n0 = tg.x * uint(BN);
    if (m0 >= a.rows || n0 >= a.n) return;

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.k), int(a.rows)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.k), int(a.n)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, int(m0));
    auto sB = tB.slice(0, int(n0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, acc);

    const ulong ldy = ulong(a.ldy), col_off = ulong(a.col_off);
    const bool interior = (m0 + uint(BM) <= a.rows) && (n0 + uint(BN) <= a.n);
    if (interior) {
        device bfloat* Yb = Y + ulong(m0) * ldy + col_off + n0;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto idx = acc.get_multidimensional_index(i);
                Yb[ulong(idx[1]) * ldy + uint(idx[0])] = bfloat(acc[i]);
            }
        }
        return;
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto idx = acc.get_multidimensional_index(i);
            const uint r = m0 + uint(idx[1]);
            const uint c = n0 + uint(idx[0]);
            if (r < a.rows && c < a.n) Y[ulong(r) * ldy + col_off + c] = bfloat(acc[i]);
        }
    }
}

// Compact small-N prefill BF16 GEMM (N <= 512): Metal 4 NAX matmul2d (BM=64, BN=64).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_nax_gemm_sn(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant LingBf16NaxArgs& a [[buffer(3)]],
    uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]
) {
    constexpr int BM = 64, BN = 64;
    const uint2 tg = ling_swizzle_tg(tg_in, tgs, 8u);
    const uint m0 = tg.y * uint(BM);
    const uint n0 = tg.x * uint(BN);
    if (m0 >= a.rows || n0 >= a.n) return;

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.k), int(a.rows)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.k), int(a.n)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, int(m0));
    auto sB = tB.slice(0, int(n0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, acc);

    const ulong ldy = ulong(a.ldy), col_off = ulong(a.col_off);
    const bool interior = (m0 + uint(BM) <= a.rows) && (n0 + uint(BN) <= a.n);
    if (interior) {
        device bfloat* Yb = Y + ulong(m0) * ldy + col_off + n0;
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                const auto idx = acc.get_multidimensional_index(i);
                Yb[ulong(idx[1]) * ldy + uint(idx[0])] = bfloat(acc[i]);
            }
        }
        return;
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto idx = acc.get_multidimensional_index(i);
            const uint r = m0 + uint(idx[1]);
            const uint c = n0 + uint(idx[0]);
            if (r < a.rows && c < a.n) Y[ulong(r) * ldy + col_off + c] = bfloat(acc[i]);
        }
    }
}

// Prefill BF16 GEMM with FP32 output (for MoE router logits): BM=64, BN=64.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_nax_gemm_f32(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant LingBf16NaxArgs& a [[buffer(3)]],
    uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]
) {
    constexpr int BM = 64, BN = 64;
    const uint2 tg = ling_swizzle_tg(tg_in, tgs, 8u);
    const uint m0 = tg.y * uint(BM);
    const uint n0 = tg.x * uint(BN);
    if (m0 >= a.rows || n0 >= a.n) return;

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.k), int(a.rows)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.k), int(a.n)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, int(m0));
    auto sB = tB.slice(0, int(n0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, acc);

    const ulong ldy = ulong(a.ldy), col_off = ulong(a.col_off);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto idx = acc.get_multidimensional_index(i);
            const uint r = m0 + uint(idx[1]);
            const uint c = n0 + uint(idx[0]);
            if (r < a.rows && c < a.n) Y[ulong(r) * ldy + col_off + c] = acc[i];
        }
    }
}

// Prefill fused Gate + Up + Ling clamped SwiGLU on Metal 4 NAX (BM=64, BN=128, 8 SGs).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_bf16_nax_gu_swiglu(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* Wg [[buffer(1)]],
    const device bfloat* Wu [[buffer(2)]],
    device bfloat* ACT [[buffer(3)]],
    constant LingBf16NaxArgs& a [[buffer(4)]],
    uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]
) {
    constexpr int BM = 64, BN = 128;
    const uint2 tg = ling_swizzle_tg(tg_in, tgs, 8u);
    const uint m0 = tg.y * uint(BM);
    const uint n0 = tg.x * uint(BN);
    if (m0 >= a.rows || n0 >= a.n) return;

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.k), int(a.rows)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tG(
        const_cast<device bfloat*>(Wg), dextents<int32_t, 2>(int(a.k), int(a.n)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tU(
        const_cast<device bfloat*>(Wu), dextents<int32_t, 2>(int(a.k), int(a.n)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto sA = tA.slice(0, int(m0));
    auto sG = tG.slice(0, int(n0));
    auto sU = tU.slice(0, int(n0));
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sG), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sU), float>();
    op.run(sA, sG, acc_g);
    op.run(sA, sU, acc_u);

    const ulong ldy = ulong(a.ldy);
    const float limit = a.limit;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            const auto idx = acc_g.get_multidimensional_index(i);
            const uint r = m0 + uint(idx[1]);
            const uint c = n0 + uint(idx[0]);
            if (r < a.rows && c < a.n) {
                const float g = float(bfloat(acc_g[i]));
                float u = float(bfloat(acc_u[i]));
                const float e = precise::exp(-abs(g));
                float silu = float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e)));
                if (limit > 0.0f) {
                    silu = min(silu, limit);
                    u = clamp(u, -limit, limit);
                }
                ACT[ulong(r) * ldy + c] = bfloat(silu * u);
            }
        }
    }
}

struct LingQuantNaxArgs {
    uint rows;
    uint n;
    uint k;
    uint ldx;
    uint ldy;
    uint col_off;
    float limit;
    uint pad;
};

inline short2 ling_ks4_frag_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// K-split=4 Metal 4 NAX BM=16, BN=32 BF16 verify GEMM (rows <= 16, N % 32 == 0, K % 256 == 0).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_nax_ks4(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant LingQuantNaxArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tg * 32u;
    if (a.rows == 0u || n0 >= a.n) return;
    const short2 hm = ling_ks4_frag_home(lane);
    const uint hx = uint(hm.x), hy = uint(hm.y);
    const uint r0 = hy, r1 = hy + 8u;
    const bool ok0 = r0 < a.rows, ok1 = r1 < a.rows;
    const uint k_per = a.k >> 2;
    const uint k0 = uint(sg) * k_per, k1 = k0 + k_per;
    const device bfloat* x0 = X + ulong(ok0 ? r0 : 0u) * a.ldx + hx;
    const device bfloat* x1 = X + ulong(ok1 ? r1 : 0u) * a.ldx + hx;
    const device bfloat* w0 = W + ulong(n0 + hy) * a.k + hx;
    const device bfloat* w1 = W + ulong(n0 + hy + 8u) * a.k + hx;
    const device bfloat* w2 = W + ulong(n0 + hy + 16u) * a.k + hx;
    const device bfloat* w3 = W + ulong(n0 + hy + 24u) * a.k + hx;

    using namespace mpp::tensor_ops;
    constexpr auto s0 = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto sa = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<s0, execution_simdgroup> op0;
    matmul2d<sa, execution_simdgroup> op;
    auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc   = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    for (uint k = k0; k < k1; k += 16u) {
        const bfloat4 lx0 = ok0 ? *(const device bfloat4*)(x0 + k) : z4;
        const bfloat4 lx1 = ok1 ? *(const device bfloat4*)(x1 + k) : z4;
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        const bfloat4 rw0 = *(const device bfloat4*)(w0 + k);
        const bfloat4 rw1 = *(const device bfloat4*)(w1 + k);
        const bfloat4 rw2 = *(const device bfloat4*)(w2 + k);
        const bfloat4 rw3 = *(const device bfloat4*)(w3 + k);
        right[0] = rw0[0]; right[1] = rw0[1]; right[2] = rw0[2]; right[3] = rw0[3];
        right[4] = rw1[0]; right[5] = rw1[1]; right[6] = rw1[2]; right[7] = rw1[3];
        right[8] = rw2[0]; right[9] = rw2[1]; right[10] = rw2[2]; right[11] = rw2[3];
        right[12] = rw3[0]; right[13] = rw3[1]; right[14] = rw3[2]; right[15] = rw3[3];
        if (k == k0) op0.run(left, right, acc);
        else op.run(left, right, acc);
    }
    threadgroup float part[4][16][32];
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
        part[sg][hy][hx + e] = acc[e]; part[sg][hy][16u + hx + e] = acc[8 + e];
        part[sg][hy + 8u][hx + e] = acc[4 + e]; part[sg][hy + 8u][16u + hx + e] = acc[12 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < a.rows; r += 4u) {
        const float v = part[0][r][lane] + part[1][r][lane] + part[2][r][lane] + part[3][r][lane];
        Y[ulong(r) * a.ldy + a.col_off + n0 + lane] = bfloat(v);
    }
}

// K-split=4 Metal 4 NAX BM=16, BN=32 Q8 (group-64 symmetric int8 + float scale) verify GEMM.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_q8_nax_ks4(
    const device bfloat* X [[buffer(0)]],
    const device char4* Wq [[buffer(1)]],
    const device float* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant LingQuantNaxArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tg * 32u;
    if (a.rows == 0u || n0 >= a.n) return;
    const short2 hm = ling_ks4_frag_home(lane);
    const uint hx = uint(hm.x), hy = uint(hm.y);
    const uint r0 = hy, r1 = hy + 8u;
    const bool ok0 = r0 < a.rows, ok1 = r1 < a.rows;
    const uint groups = a.k >> 6;
    const uint g_per = groups >> 2;
    const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
    const uint k_c4 = a.k >> 2;
    const uint w_off = hx >> 2;
    const device bfloat* x0 = X + ulong(ok0 ? r0 : 0u) * a.ldx + hx;
    const device bfloat* x1 = X + ulong(ok1 ? r1 : 0u) * a.ldx + hx;
    const device char4* w0 = Wq + ulong(n0 + hy) * k_c4 + w_off;
    const device char4* w1 = Wq + ulong(n0 + hy + 8u) * k_c4 + w_off;
    const device char4* w2 = Wq + ulong(n0 + hy + 16u) * k_c4 + w_off;
    const device char4* w3 = Wq + ulong(n0 + hy + 24u) * k_c4 + w_off;
    const device float* s0 = S + ulong(n0 + hy) * groups;
    const device float* s1 = S + ulong(n0 + hy + 8u) * groups;
    const device float* s2 = S + ulong(n0 + hy + 16u) * groups;
    const device float* s3 = S + ulong(n0 + hy + 24u) * groups;

    using namespace mpp::tensor_ops;
    constexpr auto d0 = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto da = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d0, execution_simdgroup> op0;
    matmul2d<da, execution_simdgroup> op;
    auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc   = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    for (uint g = g0; g < g1; ++g) {
        const float sc0 = s0[g], sc1 = s1[g], sc2 = s2[g], sc3 = s3[g];
        const uint kb = g << 6, wb = g << 4;
        #pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint k = kb + (sub << 4), wi = wb + (sub << 2);
            const bfloat4 lx0 = ok0 ? *(const device bfloat4*)(x0 + k) : z4;
            const bfloat4 lx1 = ok1 ? *(const device bfloat4*)(x1 + k) : z4;
            left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
            left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
            const bfloat4 rw0 = bfloat4(float4(w0[wi]) * sc0);
            const bfloat4 rw1 = bfloat4(float4(w1[wi]) * sc1);
            const bfloat4 rw2 = bfloat4(float4(w2[wi]) * sc2);
            const bfloat4 rw3 = bfloat4(float4(w3[wi]) * sc3);
            right[0] = rw0[0]; right[1] = rw0[1]; right[2] = rw0[2]; right[3] = rw0[3];
            right[4] = rw1[0]; right[5] = rw1[1]; right[6] = rw1[2]; right[7] = rw1[3];
            right[8] = rw2[0]; right[9] = rw2[1]; right[10] = rw2[2]; right[11] = rw2[3];
            right[12] = rw3[0]; right[13] = rw3[1]; right[14] = rw3[2]; right[15] = rw3[3];
            if (g == g0 && sub == 0u) op0.run(left, right, acc);
            else op.run(left, right, acc);
        }
    }
    threadgroup float part[4][16][32];
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
        part[sg][hy][hx + e] = acc[e]; part[sg][hy][16u + hx + e] = acc[8 + e];
        part[sg][hy + 8u][hx + e] = acc[4 + e]; part[sg][hy + 8u][16u + hx + e] = acc[12 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < a.rows; r += 4u) {
        const float v = part[0][r][lane] + part[1][r][lane] + part[2][r][lane] + part[3][r][lane];
        Y[ulong(r) * a.ldy + a.col_off + n0 + lane] = bfloat(v);
    }
}

// K-split=4 Metal 4 NAX BM=16, BN=32 Q4 (group-32 affine int4 + half2(scale, min)) verify GEMM.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_q4_nax_ks4(
    const device bfloat* X [[buffer(0)]],
    const device uint* Wq [[buffer(1)]],
    const device half2* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant LingQuantNaxArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tg * 32u;
    if (a.rows == 0u || n0 >= a.n) return;
    const short2 hm = ling_ks4_frag_home(lane);
    const uint hx = uint(hm.x), hy = uint(hm.y);
    const uint r0 = hy, r1 = hy + 8u;
    const bool ok0 = r0 < a.rows, ok1 = r1 < a.rows;
    const uint groups = a.k >> 5;
    const uint g_per = groups >> 2;
    const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
    const uint k_words = a.k >> 3;
    const uint w_off = hx >> 3;
    const uint nib_shift = (hx & 4u) << 2;
    const device bfloat* x0 = X + ulong(ok0 ? r0 : 0u) * a.ldx + hx;
    const device bfloat* x1 = X + ulong(ok1 ? r1 : 0u) * a.ldx + hx;
    const device uint* w0 = Wq + ulong(n0 + hy) * k_words + w_off;
    const device uint* w1 = Wq + ulong(n0 + hy + 8u) * k_words + w_off;
    const device uint* w2 = Wq + ulong(n0 + hy + 16u) * k_words + w_off;
    const device uint* w3 = Wq + ulong(n0 + hy + 24u) * k_words + w_off;
    const device half2* s0 = S + ulong(n0 + hy) * groups;
    const device half2* s1 = S + ulong(n0 + hy + 8u) * groups;
    const device half2* s2 = S + ulong(n0 + hy + 16u) * groups;
    const device half2* s3 = S + ulong(n0 + hy + 24u) * groups;

    using namespace mpp::tensor_ops;
    constexpr auto d0 = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto da = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d0, execution_simdgroup> op0;
    matmul2d<da, execution_simdgroup> op;
    auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc   = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

    auto dec4 = [&](uint word, float2 sm) -> bfloat4 {
        const uint p = word >> nib_shift;
        return bfloat4(float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u)) * sm.x + sm.y);
    };
    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    for (uint g = g0; g < g1; ++g) {
        const float2 sm0 = float2(s0[g]), sm1 = float2(s1[g]), sm2 = float2(s2[g]), sm3 = float2(s3[g]);
        const uint kb = g << 5, wb = g << 2;
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint k = kb + (sub << 4), wi = wb + (sub << 1);
            const bfloat4 lx0 = ok0 ? *(const device bfloat4*)(x0 + k) : z4;
            const bfloat4 lx1 = ok1 ? *(const device bfloat4*)(x1 + k) : z4;
            left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
            left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
            const bfloat4 rw0 = dec4(w0[wi], sm0), rw1 = dec4(w1[wi], sm1), rw2 = dec4(w2[wi], sm2), rw3 = dec4(w3[wi], sm3);
            right[0] = rw0[0]; right[1] = rw0[1]; right[2] = rw0[2]; right[3] = rw0[3];
            right[4] = rw1[0]; right[5] = rw1[1]; right[6] = rw1[2]; right[7] = rw1[3];
            right[8] = rw2[0]; right[9] = rw2[1]; right[10] = rw2[2]; right[11] = rw2[3];
            right[12] = rw3[0]; right[13] = rw3[1]; right[14] = rw3[2]; right[15] = rw3[3];
            if (g == g0 && sub == 0u) op0.run(left, right, acc);
            else op.run(left, right, acc);
        }
    }
    threadgroup float part[4][16][32];
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
        part[sg][hy][hx + e] = acc[e]; part[sg][hy][16u + hx + e] = acc[8 + e];
        part[sg][hy + 8u][hx + e] = acc[4 + e]; part[sg][hy + 8u][16u + hx + e] = acc[12 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < a.rows; r += 4u) {
        const float v = part[0][r][lane] + part[1][r][lane] + part[2][r][lane] + part[3][r][lane];
        Y[ulong(r) * a.ldy + a.col_off + n0 + lane] = bfloat(v);
    }
}

#endif
