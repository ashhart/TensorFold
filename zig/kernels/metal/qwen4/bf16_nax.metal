// Prefill Metal 4 NAX BF16 GEMM, fused shared gate+up+SwiGLU, and fused HC up-mix/down+inject (rows >= 32).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Qwen4Bf16NaxArgs { uint rows, n, k, ldy, col_off, act_mode, streams, pad0; };
struct Qwen4HcUpMixNaxArgs { uint rows, hidden, k, streams; };
struct Qwen4HcDownInjectNaxArgs { uint rows, n_down, n_inj, k, ldy_down, ldy_inj, streams, pad0; };

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline uint2 q4_swizzle_tg(uint2 tg, uint2 tgs, uint gm_max) {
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

inline bfloat q4_bnax_post(float x, uint act_mode, uint streams) {
    if (act_mode == 0u) return bfloat(x);
    const float divided = float(bfloat(float(bfloat(x)) / float(streams)));
    const float e = metal::precise::exp(-metal::abs(divided));
    if (act_mode == 2u) {
        const float sig = float(bfloat((divided < 0.0f ? e : 1.0f) / (1.0f + e)));
        return bfloat(2.0f * sig);
    }
    const float silu = (divided < 0.0f ? divided * e : divided) / (1.0f + e);
    return bfloat(silu);
}

inline bfloat q4_bnax_swiglu(float gv_in, float uv_in) {
    const float g = float(bfloat(gv_in));
    const float u = float(bfloat(uv_in));
    const float e = metal::exp(-metal::abs(g));
    return bfloat(float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e))) * u);
}

// General prefill BF16 GEMM (N > 512): native Metal 4 tensor matmul2d (BM=64, BN=128, 2D L2 swizzle, 0 B TG SRAM).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_nax_gemm(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant Qwen4Bf16NaxArgs& a [[buffer(3)]],
    uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]
) {
    constexpr int BM = 64, BN = 128;
    const uint2 tg = q4_swizzle_tg(tg_in, tgs, 8u);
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

    const uint act_mode = a.act_mode, streams = a.streams;
    const ulong ldy = ulong(a.ldy), col_off = ulong(a.col_off);
    const bool interior = (m0 + uint(BM) <= a.rows) && (n0 + uint(BN) <= a.n);
    if (act_mode == 0u && interior) {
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
            if (r < a.rows && c < a.n) Y[ulong(r) * ldy + col_off + c] = q4_bnax_post(acc[i], act_mode, streams);
        }
    }
}

// Compact small-N prefill BF16 GEMM (N <= 512): native Metal 4 tensor matmul2d (BM=64, BN=64, 2D L2 swizzle).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_nax_gemm_sn(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant Qwen4Bf16NaxArgs& a [[buffer(3)]],
    uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]
) {
    constexpr int BM = 64, BN = 64;
    const uint2 tg = q4_swizzle_tg(tg_in, tgs, 8u);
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

    const uint act_mode = a.act_mode, streams = a.streams;
    const ulong ldy = ulong(a.ldy), col_off = ulong(a.col_off);
    const bool interior = (m0 + uint(BM) <= a.rows) && (n0 + uint(BN) <= a.n);
    if (act_mode == 0u && interior) {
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
            if (r < a.rows && c < a.n) Y[ulong(r) * ldy + col_off + c] = q4_bnax_post(acc[i], act_mode, streams);
        }
    }
}

// Prefill fused HC down + inject on native Metal 4 tensor matmul2d (BM=64, BN=64, 2D L2 swizzle, 0 B TG SRAM).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_down_inject_nax(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W_down [[buffer(1)]],
    const device bfloat* W_inj [[buffer(2)]],
    device bfloat* Y_down [[buffer(3)]],
    device bfloat* Y_inj [[buffer(4)]],
    constant Qwen4HcDownInjectNaxArgs& a [[buffer(5)]],
    uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]
) {
    constexpr int BM = 64, BN = 64;
    const uint2 tg = q4_swizzle_tg(tg_in, tgs, 8u);
    const uint n_down_blocks = (a.n_down + uint(BN) - 1u) / uint(BN);
    const bool is_inj = (tg.x >= n_down_blocks);
    const uint m0 = tg.y * uint(BM);
    const uint n0 = is_inj ? 0u : (tg.x * uint(BN));
    const uint n_lim = is_inj ? a.n_inj : a.n_down;
    if (m0 >= a.rows || n0 >= n_lim) return;
    const device bfloat* W = is_inj ? W_inj : W_down;
    device bfloat* Y = is_inj ? Y_inj : Y_down;
    const ulong ldy = ulong(is_inj ? a.ldy_inj : a.ldy_down);
    const uint act_mode = is_inj ? 2u : 1u;

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.k), int(a.rows)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.k), int(n_lim)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, int(m0));
    auto sB = tB.slice(0, int(n0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op.run(sA, sB, acc);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto idx = acc.get_multidimensional_index(i);
            const uint r = m0 + uint(idx[1]);
            const uint c = n0 + uint(idx[0]);
            if (r < a.rows && c < n_lim) Y[ulong(r) * ldy + c] = q4_bnax_post(acc[i], act_mode, a.streams);
        }
    }
}

// Prefill fused shared gate + up + SwiGLU on native Metal 4 tensor matmul2d (BM=64, BN=64, 2D L2 swizzle).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_gu_swiglu_nax(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* Wg [[buffer(1)]],
    const device bfloat* Wu [[buffer(2)]],
    device bfloat* ACT [[buffer(3)]],
    constant Qwen4Bf16NaxArgs& a [[buffer(4)]],
    uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]
) {
    constexpr int BM = 64, BN = 64;
    const uint2 tg = q4_swizzle_tg(tg_in, tgs, 8u);
    const uint m0 = tg.y * uint(BM);
    const uint n0 = tg.x * uint(BN);
    if (m0 >= a.rows || n0 >= a.n) return;

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(X), dextents<int32_t, 2>(int(a.k), int(a.rows)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tBg(
        const_cast<device bfloat*>(Wg), dextents<int32_t, 2>(int(a.k), int(a.n)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tBu(
        const_cast<device bfloat*>(Wu), dextents<int32_t, 2>(int(a.k), int(a.n)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, int(m0));
    auto sBg = tBg.slice(0, int(n0));
    auto sBu = tBu.slice(0, int(n0));
    auto gg = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sBg), float>();
    auto uu = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sBu), float>();
    op.run(sA, sBg, gg);
    op.run(sA, sBu, uu);

    const ulong ldy = ulong(a.ldy);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < gg.get_capacity(); ++i) {
        if (gg.is_valid_element(i)) {
            const auto idx = gg.get_multidimensional_index(i);
            const uint r = m0 + uint(idx[1]);
            const uint c = n0 + uint(idx[0]);
            if (r < a.rows && c < a.n) ACT[ulong(r) * ldy + c] = q4_bnax_swiglu(gg[i], uu[i]);
        }
    }
}

// Prefill fused HC up-projection + stream sigmoid mix on native Metal 4 tensor matmul2d (BM=32, BN=64, 2D L2 swizzle).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_up_mix_nax(
    const device bfloat* LOW [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    const device bfloat* NORMED [[buffer(2)]],
    device bfloat* MIXED [[buffer(3)]],
    constant Qwen4HcUpMixNaxArgs& a [[buffer(4)]],
    uint2 tg_in [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]]
) {
    constexpr int BM = 32, BN = 64;
    const uint2 tg = q4_swizzle_tg(tg_in, tgs, 8u);
    const uint m0 = tg.y * uint(BM);
    const uint n0 = tg.x * uint(BN);
    if (m0 >= a.rows || n0 >= a.hidden) return;

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device bfloat*>(LOW), dextents<int32_t, 2>(int(a.k), int(a.rows)));
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sA = tA.slice(0, int(m0));
    const ulong wide = ulong(a.streams) * a.hidden;

    if (a.streams == 4u) {
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB0(
            const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.k), int(a.hidden)));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB1(
            const_cast<device bfloat*>(W + ulong(a.hidden) * a.k), dextents<int32_t, 2>(int(a.k), int(a.hidden)));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB2(
            const_cast<device bfloat*>(W + ulong(2u * a.hidden) * a.k), dextents<int32_t, 2>(int(a.k), int(a.hidden)));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB3(
            const_cast<device bfloat*>(W + ulong(3u * a.hidden) * a.k), dextents<int32_t, 2>(int(a.k), int(a.hidden)));
        auto sB0 = tB0.slice(0, int(n0));
        auto sB1 = tB1.slice(0, int(n0));
        auto sB2 = tB2.slice(0, int(n0));
        auto sB3 = tB3.slice(0, int(n0));
        auto u0 = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB0), float>();
        auto u1 = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB1), float>();
        auto u2 = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB2), float>();
        auto u3 = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB3), float>();
        op.run(sA, sB0, u0);
        op.run(sA, sB1, u1);
        op.run(sA, sB2, u2);
        op.run(sA, sB3, u3);

        #pragma clang loop unroll(full)
        for (ushort i = 0; i < u0.get_capacity(); ++i) {
            if (u0.is_valid_element(i)) {
                const auto idx = u0.get_multidimensional_index(i);
                const uint r = m0 + uint(idx[1]);
                const uint c = n0 + uint(idx[0]);
                if (r < a.rows && c < a.hidden) {
                    const device bfloat* nr = NORMED + ulong(r) * wide + c;
                    float tot = 0.0f;
                    const float vals[4] = { u0[i], u1[i], u2[i], u3[i] };
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(vals[s]))))));
                        tot += float(bfloat(sig * float(nr[ulong(s) * a.hidden])));
                    }
                    MIXED[ulong(r) * a.hidden + c] = bfloat(tot * 0.25f);
                }
            }
        }
        return;
    }

    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tBp(
        const_cast<device bfloat*>(W), dextents<int32_t, 2>(int(a.k), int(a.hidden)));
    auto sBp = tBp.slice(0, int(n0));
    auto u0 = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sBp), float>();
    float tot[16];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < u0.get_capacity(); ++i) tot[i] = 0.0f;
    for (uint s = 0u; s < a.streams; ++s) {
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tBs(
            const_cast<device bfloat*>(W + ulong(s * a.hidden) * a.k), dextents<int32_t, 2>(int(a.k), int(a.hidden)));
        auto sBs = tBs.slice(0, int(n0));
        op.run(sA, sBs, u0);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < u0.get_capacity(); ++i) {
            if (u0.is_valid_element(i)) {
                const auto idx = u0.get_multidimensional_index(i);
                const uint r = m0 + uint(idx[1]);
                const uint c = n0 + uint(idx[0]);
                if (r < a.rows && c < a.hidden) {
                    const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(u0[i]))))));
                    tot[i] += float(bfloat(sig * float(NORMED[ulong(r) * wide + ulong(s) * a.hidden + c])));
                }
            }
        }
    }
    const float inv_s = 1.0f / float(a.streams);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < u0.get_capacity(); ++i) {
        if (u0.is_valid_element(i)) {
            const auto idx = u0.get_multidimensional_index(i);
            const uint r = m0 + uint(idx[1]);
            const uint c = n0 + uint(idx[0]);
            if (r < a.rows && c < a.hidden) MIXED[ulong(r) * a.hidden + c] = bfloat(tot[i] * inv_s);
        }
    }
}

#endif
