// Prefill Metal 4 NAX BF16 GEMM (BF16/F32 output) and fused clamped SwiGLU for Ling-3.1/3.2 (row-major BF16, rows > 16).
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

// Low-register tile-coalesced packed Q4_g64 NAX BM=16, BN=16, K=32 decode/verify GEMM (NSG=4 or 8).
// Computes ws per sub-step (no extra live w_sub0/w_sub1 uint4s), 0-ULP bit-exact across any R>=1!
template <uint NSG>
static inline void ling_q4g64_nax_ks_tpl(
    const device bfloat* X,
    const device uint4* Wp,
    const device half2* Sp,
    device bfloat* Y,
    constant LingQuantNaxArgs& a,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup float (&part)[NSG][16][16]
) {
    const uint n0 = tg.x * 16u;
    const uint m0 = tg.y * 16u;
    if (m0 >= a.rows || n0 >= a.n) return;
    const uint m_rem = min(16u, a.rows - m0);
    const short2 hm = ling_ks4_frag_home(lane);
    const uint hx = uint(hm.x), hy = uint(hm.y);
    const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
    const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
    const uint groups = a.k >> 6;
    const uint g_per = groups / NSG;
    const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
    const uint nib_shift = (hx & 4u) << 2;
    const device bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.ldx + hx;
    const device bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.ldx + hx;
    const device uint4* wp = Wp + (ulong(tg.x) * groups + g0) * 32u + uint(lane);
    const device half2* sp = Sp + (ulong(tg.x) * groups + g0) * 16u;

    using namespace mpp::tensor_ops;
    constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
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
    const bool odd = (lane & 1u) != 0u;
    for (uint g = g0; g < g1; ++g) {
        const float2 sm0 = float2(sp[hy]), sm1 = float2(sp[hy + 8u]);
        sp += 16u;
        const uint4 w_my = *wp; wp += 32u;
        const uint kb = g << 6;
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint k0 = kb + (sub << 5);
            const uint4 ws = ((sub == 0u) == !odd) ? w_my : simd_shuffle_xor(w_my, 1u);
            const bfloat4 lx0a = ok0 ? *(const device bfloat4*)(x0 + k0) : z4;
            const bfloat4 lx1a = ok1 ? *(const device bfloat4*)(x1 + k0) : z4;
            const bfloat4 lx0b = ok0 ? *(const device bfloat4*)(x0 + k0 + 16u) : z4;
            const bfloat4 lx1b = ok1 ? *(const device bfloat4*)(x1 + k0 + 16u) : z4;
            left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
            left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
            left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
            left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
            const bfloat4 rw0a = dec4(ws.x, sm0), rw0b = dec4(ws.y, sm0);
            const bfloat4 rw1a = dec4(ws.z, sm1), rw1b = dec4(ws.w, sm1);
            right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
            right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
            right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
            right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
            if (g == g0 && sub == 0u) op0.run(left, right, acc);
            else op.run(left, right, acc);
        }
    }
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
        part[sg][hy][hx + e] = acc[e];
        part[sg][hy + 8u][hx + e] = acc[4 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
    for (uint r = rr; r < m_rem; r += NSG * 2u) {
        float v = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < NSG; ++i) v += part[i][r][cc];
        Y[ulong(m0 + r) * a.ldy + a.col_off + n0 + cc] = bfloat(v);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_q4g64_nax_ks4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* Wp [[buffer(1)]],
    const device half2* Sp [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant LingQuantNaxArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part[4][16][16];
    ling_q4g64_nax_ks_tpl<4u>(X, Wp, Sp, Y, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_q4g64_nax_ks8(
    const device bfloat* X [[buffer(0)]],
    const device uint4* Wp [[buffer(1)]],
    const device half2* Sp [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant LingQuantNaxArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part[8][16][16];
    ling_q4g64_nax_ks_tpl<8u>(X, Wp, Sp, Y, a, tg, sg, lane, part);
}

// K-split=4 Metal 4 NAX BM=16, BN=16, K=32 BF16 -> FP32 decode/verify GEMM (MoE router logits, N >= 256, K % 256 == 0).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_nax_ks4_f32(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant LingQuantNaxArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tg.x * 16u;
    const uint m0 = tg.y * 16u;
    if (m0 >= a.rows || n0 >= a.n) return;
    const uint m_rem = min(16u, a.rows - m0);
    const short2 hm = ling_ks4_frag_home(lane);
    const uint hx = uint(hm.x), hy = uint(hm.y);
    const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
    const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
    const uint k_per = a.k >> 2;
    const uint k0_s = uint(sg) * k_per, k1_s = k0_s + k_per;
    const device bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.ldx + hx;
    const device bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.ldx + hx;
    const device bfloat* w0 = W + ulong(n0 + hy) * a.k + hx;
    const device bfloat* w1 = W + ulong(n0 + hy + 8u) * a.k + hx;

    using namespace mpp::tensor_ops;
    constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d0, execution_simdgroup> op0;
    matmul2d<da, execution_simdgroup> op;
    auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc   = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    for (uint k = k0_s; k < k1_s; k += 32u) {
        const bfloat4 lx0a = ok0 ? *(const device bfloat4*)(x0 + k) : z4;
        const bfloat4 lx1a = ok1 ? *(const device bfloat4*)(x1 + k) : z4;
        const bfloat4 lx0b = ok0 ? *(const device bfloat4*)(x0 + k + 16u) : z4;
        const bfloat4 lx1b = ok1 ? *(const device bfloat4*)(x1 + k + 16u) : z4;
        left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
        left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
        left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
        left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
        const bfloat4 rw0a = *(const device bfloat4*)(w0 + k);
        const bfloat4 rw1a = *(const device bfloat4*)(w1 + k);
        const bfloat4 rw0b = *(const device bfloat4*)(w0 + k + 16u);
        const bfloat4 rw1b = *(const device bfloat4*)(w1 + k + 16u);
        right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
        right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
        right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
        right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
        if (k == k0_s) op0.run(left, right, acc);
        else op.run(left, right, acc);
    }
    threadgroup float part[4][16][16];
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
        part[sg][hy][hx + e] = acc[e];
        part[sg][hy + 8u][hx + e] = acc[4 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
    for (uint r = rr; r < m_rem; r += 8u) {
        const float v = part[0][r][cc] + part[1][r][cc] + part[2][r][cc] + part[3][r][cc];
        Y[ulong(m0 + r) * a.ldy + a.col_off + n0 + cc] = v;
    }
}

// Low-register fused tile-coalesced packed Q4_g64 Gate+Up+Ling-clamped-SwiGLU (NSG=4 or 8).
template <uint NSG>
static inline void ling_q4g64_nax_gu_tpl(
    const device bfloat* X,
    const device uint4* Wpg,
    const device half2* Spg,
    const device uint4* Wpu,
    const device half2* Spu,
    device bfloat* ACT,
    constant LingQuantNaxArgs& a,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup float (&pg)[NSG][16][16],
    threadgroup float (&pu)[NSG][16][16]
) {
    const uint n0 = tg.x * 16u;
    const uint m0 = tg.y * 16u;
    if (m0 >= a.rows || n0 >= a.n) return;
    const uint m_rem = min(16u, a.rows - m0);
    const short2 hm = ling_ks4_frag_home(lane);
    const uint hx = uint(hm.x), hy = uint(hm.y);
    const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
    const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
    const uint groups = a.k >> 6;
    const uint g_per = groups / NSG;
    const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
    const uint nib_shift = (hx & 4u) << 2;
    const device bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.ldx + hx;
    const device bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.ldx + hx;
    const ulong base_w = (ulong(tg.x) * groups + g0) * 32u + uint(lane);
    const ulong base_s = (ulong(tg.x) * groups + g0) * 16u;
    const device uint4* wpg = Wpg + base_w;
    const device half2* spg = Spg + base_s;
    const device uint4* wpu = Wpu + base_w;
    const device half2* spu = Spu + base_s;

    using namespace mpp::tensor_ops;
    constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d0, execution_simdgroup> op0;
    matmul2d<da, execution_simdgroup> op;
    auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc_g = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc_u = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

    auto dec4 = [&](uint word, float2 sm) -> bfloat4 {
        const uint p = word >> nib_shift;
        return bfloat4(float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u)) * sm.x + sm.y);
    };
    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    const bool odd = (lane & 1u) != 0u;
    for (uint g = g0; g < g1; ++g) {
        const float2 smg0 = float2(spg[hy]), smg1 = float2(spg[hy + 8u]); spg += 16u;
        const float2 smu0 = float2(spu[hy]), smu1 = float2(spu[hy + 8u]); spu += 16u;
        const uint4 wg_my = *wpg; wpg += 32u;
        const uint4 wu_my = *wpu; wpu += 32u;
        const uint kb = g << 6;
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint k0 = kb + (sub << 5);
            const bfloat4 lx0a = ok0 ? *(const device bfloat4*)(x0 + k0) : z4;
            const bfloat4 lx1a = ok1 ? *(const device bfloat4*)(x1 + k0) : z4;
            const bfloat4 lx0b = ok0 ? *(const device bfloat4*)(x0 + k0 + 16u) : z4;
            const bfloat4 lx1b = ok1 ? *(const device bfloat4*)(x1 + k0 + 16u) : z4;
            left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
            left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
            left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
            left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
            const uint4 wgs = ((sub == 0u) == !odd) ? wg_my : simd_shuffle_xor(wg_my, 1u);
            const bfloat4 rg0a = dec4(wgs.x, smg0), rg0b = dec4(wgs.y, smg0);
            const bfloat4 rg1a = dec4(wgs.z, smg1), rg1b = dec4(wgs.w, smg1);
            right[0] = rg0a[0]; right[1] = rg0a[1]; right[2] = rg0a[2]; right[3] = rg0a[3];
            right[4] = rg1a[0]; right[5] = rg1a[1]; right[6] = rg1a[2]; right[7] = rg1a[3];
            right[8] = rg0b[0]; right[9] = rg0b[1]; right[10] = rg0b[2]; right[11] = rg0b[3];
            right[12] = rg1b[0]; right[13] = rg1b[1]; right[14] = rg1b[2]; right[15] = rg1b[3];
            if (g == g0 && sub == 0u) op0.run(left, right, acc_g);
            else op.run(left, right, acc_g);
            const uint4 wus = ((sub == 0u) == !odd) ? wu_my : simd_shuffle_xor(wu_my, 1u);
            const bfloat4 ru0a = dec4(wus.x, smu0), ru0b = dec4(wus.y, smu0);
            const bfloat4 ru1a = dec4(wus.z, smu1), ru1b = dec4(wus.w, smu1);
            right[0] = ru0a[0]; right[1] = ru0a[1]; right[2] = ru0a[2]; right[3] = ru0a[3];
            right[4] = ru1a[0]; right[5] = ru1a[1]; right[6] = ru1a[2]; right[7] = ru1a[3];
            right[8] = ru0b[0]; right[9] = ru0b[1]; right[10] = ru0b[2]; right[11] = ru0b[3];
            right[12] = ru1b[0]; right[13] = ru1b[1]; right[14] = ru1b[2]; right[15] = ru1b[3];
            if (g == g0 && sub == 0u) op0.run(left, right, acc_u);
            else op.run(left, right, acc_u);
        }
    }
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
        pg[sg][hy][hx + e] = acc_g[e];
        pg[sg][hy + 8u][hx + e] = acc_g[4 + e];
        pu[sg][hy][hx + e] = acc_u[e];
        pu[sg][hy + 8u][hx + e] = acc_u[4 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
    for (uint r = rr; r < m_rem; r += NSG * 2u) {
        float sgv = 0.0f, suv = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < NSG; ++i) { sgv += pg[i][r][cc]; suv += pu[i][r][cc]; }
        const float gv = float(bfloat(sgv));
        float uv = float(bfloat(suv));
        const float e = precise::exp(-abs(gv));
        float silu = float(bfloat((gv < 0.0f ? gv * e : gv) / (1.0f + e)));
        if (a.limit > 0.0f) {
            silu = min(silu, a.limit);
            uv = clamp(uv, -a.limit, a.limit);
        }
        ACT[ulong(m0 + r) * a.ldy + n0 + cc] = bfloat(silu * uv);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_q4g64_nax_ks4_gu_swiglu(
    const device bfloat* X [[buffer(0)]],
    const device uint4* Wpg [[buffer(1)]],
    const device half2* Spg [[buffer(2)]],
    const device uint4* Wpu [[buffer(3)]],
    const device half2* Spu [[buffer(4)]],
    device bfloat* ACT [[buffer(5)]],
    constant LingQuantNaxArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float pg[4][16][16];
    threadgroup float pu[4][16][16];
    ling_q4g64_nax_gu_tpl<4u>(X, Wpg, Spg, Wpu, Spu, ACT, a, tg, sg, lane, pg, pu);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_q4g64_nax_ks8_gu_swiglu(
    const device bfloat* X [[buffer(0)]],
    const device uint4* Wpg [[buffer(1)]],
    const device half2* Spg [[buffer(2)]],
    const device uint4* Wpu [[buffer(3)]],
    const device half2* Spu [[buffer(4)]],
    device bfloat* ACT [[buffer(5)]],
    constant LingQuantNaxArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float pg[8][16][16];
    threadgroup float pu[8][16][16];
    ling_q4g64_nax_gu_tpl<8u>(X, Wpg, Spg, Wpu, Spu, ACT, a, tg, sg, lane, pg, pu);
}

#endif
