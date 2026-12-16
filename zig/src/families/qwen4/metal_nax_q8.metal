// Qwen4 NAX u8 HC pair and fused o_proj + HC writeback; opt-in, and fixed-point sums change bits (metal_nax_q8.zig).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct NaxHcPairArgs {
    uint M;
    uint hidden;
    uint streams;
    uint K;
    uint m_ext;
    uint has_inj;
    uint use_rv;
    float eps;
};

struct NaxOProjHcWbArgs {
    uint M;
    uint N;
    uint K;
    uint M_ext;
    uint round_mid;
};

// Sums a 64-wide row slice over the 4 lanes sharing `mb`: slot4 = (lane & 1) | ((lane >> 2) & 2).
inline float nax_warp4_xsum64(const device bfloat* X, uint m, uint K, uint kt, uint slot4) {
    const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(X + (size_t)m * K + kt * 64u + slot4 * 16u);
    float4 s = float4(xp[0]) + float4(xp[1]) + float4(xp[2]) + float4(xp[3]);
    float v = (s.x + s.y) + (s.z + s.w);
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 8);
    return v;
}

// HC activation after the fixed-point down sum: SiLU of sum/streams, or 2*sigmoid for the inject column.
inline bfloat nax_hc_exact_act(float raw_val, uint streams, bool is_inj) {
    const float divided = float(bfloat(float(bfloat(raw_val)) / float(streams)));
    const float e = metal::exp(-metal::abs(divided));
    if (is_inj) {
        const float sig = (divided < 0.0f ? e : 1.0f) / (1.0f + e);
        return bfloat(2.0f * float(bfloat(sig)));
    }
    const float silu = (divided < 0.0f ? divided * e : divided) / (1.0f + e);
    return bfloat(silu);
}

// HC down + inject, K 8192: 9 N32 tiles x 16 K-splits; SUM is int at 2^16, each partial clamped to +-1.3e8.
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void tf_nax_u8_hc_down_n32_ks16_m8(
    device bfloat* X [[buffer(0)]],
    device uint8_t* W [[buffer(1)]],
    device const uint4* SB [[buffer(2)]],
    device atomic_int* SUM [[buffer(3)]],
    device const int* HC_SS [[buffer(4)]],
    constant NaxHcPairArgs& a [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n_tile = tgid.x; // 0..8
    const uint ks = tgid.y;     // 0..15
    const uint N_pad = 288u;
    const uint n0 = n_tile * 32u;
    const uint k_tiles = a.K >> 6; // 128
    const uint kt = ks * 8u + sgi; // one K-tile per simdgroup
    const uint nb = 4u * (lane & 1u) + 8u * ((lane >> 3) & 1u);
    const uint mb = ((lane >> 1) & 3u) + 4u * ((lane >> 4) & 1u);
    const uint slot4 = (lane & 1u) | ((lane >> 2) & 2u);
    const uint m0_safe = min(mb, a.M - 1u);

    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> x_full(X, dextents<int32_t, 2>(a.K, a.m_ext));
    auto xt = x_full.slice<64, 16>(kt * 64u, 0);
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> wt(W + (size_t)n_tile * (size_t)k_tiles * 2048u + (size_t)kt * 2048u, dextents<int32_t, 2>(64, 32));
    auto P = op.template get_destination_cooperative_tensor<decltype(xt), decltype(wt), float>();
    op.run(xt, wt, P);

    const uint4 q0 = SB[((size_t)kt * N_pad + n0 + nb) >> 2];
    const uint4 q1 = SB[((size_t)kt * N_pad + n0 + 16u + nb) >> 2];
    const float xs0 = nax_warp4_xsum64(X, m0_safe, a.K, kt, slot4);
    const float rv = a.use_rv ? metal::rsqrt(float(HC_SS[m0_safe * 4u + (kt >> 5)]) * (1.0f / (1024.0f * 2048.0f)) + a.eps) : 1.0f;

    threadgroup float sm[8][256];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sc0 = as_type<float>(q0[j] << 16), bi0 = as_type<float>(q0[j] & 0xFFFF0000u);
        const float sc1 = as_type<float>(q1[j] << 16), bi1 = as_type<float>(q1[j] & 0xFFFF0000u);
        sm[sgi][j * 32u + lane]        = fma(sc0, P[j],     bi0 * xs0) * rv;
        sm[sgi][(4u + j) * 32u + lane] = fma(sc1, P[8 + j], bi1 * xs0) * rv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgi == 0u && mb < a.M) {
        device atomic_int* out = SUM + (size_t)mb * N_pad + n0 + nb;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const float a0 = sm[0][j*32u+lane]+sm[1][j*32u+lane]+sm[2][j*32u+lane]+sm[3][j*32u+lane]+sm[4][j*32u+lane]+sm[5][j*32u+lane]+sm[6][j*32u+lane]+sm[7][j*32u+lane];
            const float a1 = sm[0][(4u+j)*32u+lane]+sm[1][(4u+j)*32u+lane]+sm[2][(4u+j)*32u+lane]+sm[3][(4u+j)*32u+lane]+sm[4][(4u+j)*32u+lane]+sm[5][(4u+j)*32u+lane]+sm[6][(4u+j)*32u+lane]+sm[7][(4u+j)*32u+lane];
            atomic_fetch_add_explicit(out + j,       int(rint(clamp(a0 * 65536.0f, -1.3e8f, 1.3e8f))), memory_order_relaxed);
            atomic_fetch_add_explicit(out + 16u + j, int(rint(clamp(a1 * 65536.0f, -1.3e8f, 1.3e8f))), memory_order_relaxed);
        }
    }
}

// HC up-mix on N16 hc_up weights: reads SUM, writes MIXED and OUT_INJ, zeroes the next SUM buffer.
[[max_total_threads_per_threadgroup(512)]]
[[kernel]] void tf_nax_u8_hc_upmix_128_16sg_sum_m8(
    device const int* SUM [[buffer(0)]],
    device int* SUM_NEXT [[buffer(1)]],
    device uint8_t* W [[buffer(2)]],        // [4*hidden/16][4][16][64] uint8_t
    device const uint4* SB [[buffer(3)]],   // [4][4*hidden][2] bfloat
    device const bfloat* NORMED [[buffer(4)]],
    device bfloat* MIXED [[buffer(5)]],
    device bfloat* OUT_INJ [[buffer(6)]],
    device const int* HC_SS [[buffer(7)]],
    constant NaxHcPairArgs& a [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint lid = sgi * 32u + lane;
    const uint N_pad = 288u;
    threadgroup bfloat sm_low[8 * 256]; // 4 KB
    threadgroup float sm_xsum[8 * 4];   // 128 B

    const uint sg_m0 = sgi >> 2;  // 0..3
    const uint sg_kt = sgi & 3u;  // 0..3
    const uint col0 = sg_kt * 64u + lane * 2u;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint m = sg_m0 + pass * 4u;
        if (m < a.M) {
            const device int* p = SUM + (size_t)m * N_pad + col0;
            const bfloat b0 = nax_hc_exact_act(float(p[0]) * (1.0f / 65536.0f), a.streams, false);
            const bfloat b1 = nax_hc_exact_act(float(p[1]) * (1.0f / 65536.0f), a.streams, false);
            sm_low[m * 256u + col0]      = b0;
            sm_low[m * 256u + col0 + 1u] = b1;
            const float xs = simd_sum(float(b0) + float(b1));
            if (lane == 0u) sm_xsum[m * 4u + sg_kt] = xs;
        }
    }
    if (tgid.x == 0u) {
        if (a.has_inj != 0u && lid < a.M * 4u) {
            const uint m = lid >> 2, c = lid & 3u;
            OUT_INJ[m * 4u + c] = nax_hc_exact_act(float(SUM[(size_t)m * N_pad + 256u + c]) * (1.0f / 65536.0f), a.streams, true);
        }
        for (uint idx = lid; idx < 8u * N_pad; idx += 512u) SUM_NEXT[idx] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint h0 = tgid.x * 16u;
    const uint N_tot = 4u * a.hidden;
    const uint s = sgi >> 2, kt = sgi & 3u;
    const uint n0 = s * a.hidden + h0, n_tile = n0 >> 4;
    const uint nb = 4u * (lane & 1u) + 8u * ((lane >> 3) & 1u);
    const uint mb = ((lane >> 1) & 3u) + 4u * ((lane >> 4) & 1u);
    const float xs0 = sm_xsum[min(mb, a.M - 1u) * 4u + kt];

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> x_full(sm_low, dextents<int32_t, 2>(256, a.M));
    auto xt = x_full.slice<64, 16>(kt * 64u, 0);
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> wt(W + (size_t)n_tile * 4u * 1024u + (size_t)kt * 1024u, dextents<int32_t, 2>(64, 16));
    auto P = op.template get_destination_cooperative_tensor<decltype(xt), decltype(wt), float>();
    op.run(xt, wt, P);

    const uint4 q0 = SB[((size_t)kt * N_tot + n0 + nb) >> 2];
    threadgroup float part[4][4][128]; // 8 KB (total TGEM = 12.1 KB)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sc = as_type<float>(q0[j] << 16), bi = as_type<float>(q0[j] & 0xFFFF0000u);
        part[s][kt][j * 32u + lane] = fma(sc, P[j], bi * xs0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kt == 0u) {
        const float rv = (a.use_rv && mb < a.M) ? metal::rsqrt(float(HC_SS[mb * 4u + s]) * (1.0f / (1024.0f * 2048.0f)) + a.eps) : 1.0f;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const float u0 = part[s][0][i*32u+lane]+part[s][1][i*32u+lane]+part[s][2][i*32u+lane]+part[s][3][i*32u+lane];
            float t0 = 0.0f;
            if (mb < a.M) {
                const float ub = float(bfloat(u0));
                const float nv = float(NORMED[(size_t)mb * N_tot + n0 + nb + i]) * rv;
                t0 = float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-ub)))) * nv));
            }
            part[s][0][i*32u+lane] = t0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u && mb < a.M) {
        device bfloat* dst = MIXED + (size_t)mb * a.hidden + h0 + nb;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            dst[i] = bfloat((part[0][0][i*32u+lane]+part[1][0][i*32u+lane]+part[2][0][i*32u+lane]+part[3][0][i*32u+lane]) * 0.25f);
        }
    }
}

// o_proj fused with HC writeback and unscaled norm; next HC_SS is int at 2^10, each partial clamped to 0..1.5e7.
[[max_total_threads_per_threadgroup(512)]]
[[kernel]] void tf_nax_u8_n16_m8_s16_hcwb(
    device bfloat* X [[buffer(0)]],
    device uint8_t* W [[buffer(1)]],
    device const uint4* SB [[buffer(2)]],
    device bfloat* H [[buffer(3)]],
    device const bfloat* INJ [[buffer(4)]],
    device const float* NW [[buffer(5)]],
    device bfloat* OUT [[buffer(6)]],
    device atomic_int* HC_SS [[buffer(7)]],
    device int* HC_SS_NEXT [[buffer(8)]],
    constant NaxOProjHcWbArgs& a [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n_tile = tgid.x;
    const uint n0 = n_tile * 16u;
    if (n0 >= a.N) return;
    const uint k_tiles = a.K >> 6;
    const uint kt0 = (sgi * k_tiles) / 16u;
    const uint kt1 = ((sgi + 1u) * k_tiles) / 16u;
    const uint nb = 4u * (lane & 1u) + 8u * ((lane >> 3) & 1u);
    const uint mb = ((lane >> 1) & 3u) + 4u * ((lane >> 4) & 1u);
    const uint slot4 = (lane & 1u) | ((lane >> 2) & 2u);
    const uint m0_safe = min(mb, a.M - 1u);

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> x_full(X, dextents<int32_t, 2>(a.K, a.M_ext));
    auto x0 = x_full.slice<64, 16>(0, 0);
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> w_dummy(W, dextents<int32_t, 2>(64, 16));
    auto P = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w_dummy), float>();
    device uint8_t* w_n = W + (size_t)(n_tile >> 1) * (size_t)k_tiles * 2048u + (size_t)(n_tile & 1u) * 1024u;

    float C[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint kt = kt0; kt < kt1; ++kt) {
        auto xt = x_full.slice<64, 16>(kt * 64u, 0);
        tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> wt(w_n + (size_t)kt * 2048u, dextents<int32_t, 2>(64, 16));
        op.run(xt, wt, P);
        const uint4 q0 = SB[((size_t)kt * a.N + n0 + nb) >> 2];
        const float xs0 = nax_warp4_xsum64(X, m0_safe, a.K, kt, slot4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sc = as_type<float>(q0[j] << 16), bi = as_type<float>(q0[j] & 0xFFFF0000u);
            C[j] = fma(sc, P[j], fma(bi, xs0, C[j]));
        }
    }
    threadgroup float sm[16][128];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) sm[sgi][i * 32u + lane] = C[i];
    if (tgid.x == 0u && sgi == 4u) HC_SS_NEXT[lane] = 0; // 32 ints = 8*4
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgi < 4u && mb < a.M) {
        const uint s = sgi;
        const float iv = float(INJ[mb * 4u + s]);
        const size_t off = (size_t)mb * (4u * a.N) + (size_t)s * a.N + n0 + nb;
        float4 brv;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const float acc = (sm[0][j*32u+lane]+sm[1][j*32u+lane]+sm[2][j*32u+lane]+sm[3][j*32u+lane])
                            + (sm[4][j*32u+lane]+sm[5][j*32u+lane]+sm[6][j*32u+lane]+sm[7][j*32u+lane])
                            + (sm[8][j*32u+lane]+sm[9][j*32u+lane]+sm[10][j*32u+lane]+sm[11][j*32u+lane])
                            + (sm[12][j*32u+lane]+sm[13][j*32u+lane]+sm[14][j*32u+lane]+sm[15][j*32u+lane]);
            brv[j] = float(bfloat(acc));
        }
        device bfloat4* h4 = reinterpret_cast<device bfloat4*>(H + off);
        device bfloat4* o4 = reinterpret_cast<device bfloat4*>(OUT + off);
        const float4 nw4 = reinterpret_cast<device const float4*>(NW + (size_t)s * a.N + n0 + nb)[0];
        const float4 r0 = float4(h4[0]);
        const bfloat4 nh4 = (a.round_mid != 0u) ? bfloat4(r0 + float4(bfloat4(brv * iv))) : bfloat4(fma(brv, iv, r0));
        h4[0] = nh4;
        const float4 hv = float4(nh4);
        o4[0] = bfloat4(hv * nw4);
        float ss4 = fma(hv.x, hv.x, fma(hv.y, hv.y, fma(hv.z, hv.z, hv.w * hv.w)));
        ss4 += simd_shuffle_xor(ss4, 1);
        ss4 += simd_shuffle_xor(ss4, 8);
        if (slot4 == 0u) {
            atomic_fetch_add_explicit(HC_SS + mb * 4u + s, int(rint(clamp(ss4 * 1024.0f, 0.0f, 1.5e7f))), memory_order_relaxed);
        }
    }
}
