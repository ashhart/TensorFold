#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct NaxQ8Args {
    uint M;
    uint N;
    uint K;
    uint y_stride;
    uint M_ext;
};

struct NaxHcUpArgs {
    uint M;
    uint hidden;
    uint streams;
    uint K;
    uint M_ext;
};

// Exact 64-element row sum using the 4 lanes in a simdgroup that share the same `mb` (bits 0 and 3 vary -> slot4
inline float nax_warp4_xsum64(const device bfloat* X, uint m, uint K, uint kt, uint slot4) {
    const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(X + (size_t)m * K + kt * 64u + slot4 * 16u);
    float4 s = float4(xp[0]) + float4(xp[1]) + float4(xp[2]) + float4(xp[3]);
    float v = (s.x + s.y) + (s.z + s.w);
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 8);
    return v;
}

// Direct hardware uint8_t matmul2d(16, 32, 64) on tiled [N/32][K/64][32][64] weights + SB[K/64][N][2] bfloat. MAX
template <uint NSG, uint MAX8>
[[kernel]] void tf_nax_u8_dense(
    device bfloat* X [[buffer(0)]],
    device uint8_t* W [[buffer(1)]],
    device const uint4* SB [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant NaxQ8Args& a [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lanei [[thread_index_in_simdgroup]]
) {
    const uint n_tile = tgid.x;
    const uint n0 = n_tile * 32u;
    if (n0 >= a.N) return;
    const uint r0 = MAX8 ? 0u : (tgid.y * 16u);
    if (r0 >= a.M) return;
    const uint rows_rem = a.M - r0;
    const uint m_lim = min(rows_rem, 16u);
    const uint m_ext = (r0 + 16u <= a.M_ext) ? 16u : m_lim;

    device bfloat* Xr = X + (size_t)r0 * a.K;
    device bfloat* Yr = Y + (size_t)r0 * a.y_stride;

    const uint k_tiles = a.K >> 6;
    const uint kt0 = (sgi * k_tiles) / NSG;
    const uint kt1 = ((sgi + 1u) * k_tiles) / NSG;
    const uint lane = lanei;
    const uint nb = 4u * (lane & 1u) + 8u * ((lane >> 3) & 1u);
    const uint mb = ((lane >> 1) & 3u) + 4u * ((lane >> 4) & 1u);
    const uint slot4 = (lane & 1u) | ((lane >> 2) & 2u);
    const uint m0_safe = min(mb, m_lim - 1u);
    const uint m1_safe = min(mb + 8u, m_lim - 1u);

    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> x_full(Xr, dextents<int32_t, 2>(a.K, m_ext));
    auto x0 = x_full.slice<64, 16>(0, 0);
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> w_dummy(W, dextents<int32_t, 2>(64, 32));
    auto P = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w_dummy), float>();

    device uint8_t* w_n = W + (size_t)n_tile * (size_t)k_tiles * 2048u;

    float C[MAX8 ? 8 : 16];
    #pragma unroll
    for (int i = 0; i < (MAX8 ? 8 : 16); ++i) C[i] = 0.0f;

    for (uint kt = kt0; kt < kt1; ++kt) {
        auto xt = x_full.slice<64, 16>(kt * 64u, 0);
        tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> wt(w_n + (size_t)kt * 2048u, dextents<int32_t, 2>(64, 32));
        op.run(xt, wt, P);

        const uint4 q0 = SB[((size_t)kt * a.N + n0 + nb) >> 2];
        const uint4 q1 = SB[((size_t)kt * a.N + n0 + nb + 16u) >> 2];
        const float xs0 = nax_warp4_xsum64(Xr, m0_safe, a.K, kt, slot4);
        if constexpr (MAX8 == 1) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float s0 = as_type<float>(q0[j] << 16), b0 = as_type<float>(q0[j] & 0xFFFF0000u);
                const float s1 = as_type<float>(q1[j] << 16), b1 = as_type<float>(q1[j] & 0xFFFF0000u);
                C[j]     = fma(s0, P[j],     fma(b0, xs0, C[j]));
                C[4 + j] = fma(s1, P[8 + j], fma(b1, xs0, C[4 + j]));
            }
        } else {
            const float xs1 = nax_warp4_xsum64(Xr, m1_safe, a.K, kt, slot4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float s0 = as_type<float>(q0[j] << 16), b0 = as_type<float>(q0[j] & 0xFFFF0000u);
                const float s1 = as_type<float>(q1[j] << 16), b1 = as_type<float>(q1[j] & 0xFFFF0000u);
                C[j]      = fma(s0, P[j],      fma(b0, xs0, C[j]));
                C[4 + j]  = fma(s0, P[4 + j],  fma(b0, xs1, C[4 + j]));
                C[8 + j]  = fma(s1, P[8 + j],  fma(b1, xs0, C[8 + j]));
                C[12 + j] = fma(s1, P[12 + j], fma(b1, xs1, C[12 + j]));
            }
        }
    }

    if constexpr (MAX8 == 1) {
        if constexpr (NSG > 1) {
            threadgroup float part[(NSG - 1) * 8 * 32];
            if (sgi > 0u) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) part[((sgi - 1u) * 8u + i) * 32u + lane] = C[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                for (uint g = 1u; g < NSG; ++g) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) C[i] += part[((g - 1u) * 8u + i) * 32u + lane];
                }
            }
        }
        if (sgi == 0u && mb < m_lim) {
            device bfloat* yrow = Yr + (size_t)mb * a.y_stride + n0 + nb;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                yrow[j]       = bfloat(C[j]);
                yrow[16u + j] = bfloat(C[4 + j]);
            }
        }
    } else {
        if constexpr (NSG > 1) {
            threadgroup float part[(NSG - 1) * 16 * 32];
            if (sgi > 0u) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) part[((sgi - 1u) * 16u + i) * 32u + lane] = C[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgi == 0u) {
                for (uint g = 1u; g < NSG; ++g) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) C[i] += part[((g - 1u) * 16u + i) * 32u + lane];
                }
            }
        }
        if (sgi == 0u) {
            if (mb < m_lim) {
                device bfloat* yrow = Yr + (size_t)mb * a.y_stride + n0 + nb;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    yrow[j]       = bfloat(C[j]);
                    yrow[16u + j] = bfloat(C[8 + j]);
                }
            }
            if (mb + 8u < m_lim) {
                device bfloat* yrow = Yr + (size_t)(mb + 8u) * a.y_stride + n0 + nb;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    yrow[j]       = bfloat(C[4 + j]);
                    yrow[16u + j] = bfloat(C[12 + j]);
                }
            }
        }
    }
}

// Fused gate+up + SwiGLU for DFlash2 MLP: W holds concat [gate (N_half), up (N_half)], a.N = 2 * N_half! Grid =
template <uint NSG, uint MAX8>
[[kernel]] void tf_nax_u8_gu_swiglu(
    device bfloat* X [[buffer(0)]],
    device uint8_t* W [[buffer(1)]],
    device const uint4* SB [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant NaxQ8Args& a [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lanei [[thread_index_in_simdgroup]]
) {
    const uint n_half = a.N >> 1;
    const uint n_tile = tgid.x;
    const uint n0 = n_tile * 32u;
    if (n0 >= n_half) return;
    const uint r0 = MAX8 ? 0u : (tgid.y * 16u);
    if (r0 >= a.M) return;
    const uint rows_rem = a.M - r0;
    const uint m_lim = min(rows_rem, 16u);
    const uint m_ext = (r0 + 16u <= a.M_ext) ? 16u : m_lim;

    device bfloat* Xr = X + (size_t)r0 * a.K;
    device bfloat* Yr = Y + (size_t)r0 * a.y_stride;

    const uint k_tiles = a.K >> 6;
    const uint kt0 = (sgi * k_tiles) / NSG;
    const uint kt1 = ((sgi + 1u) * k_tiles) / NSG;
    const uint lane = lanei;
    const uint nb = 4u * (lane & 1u) + 8u * ((lane >> 3) & 1u);
    const uint mb = ((lane >> 1) & 3u) + 4u * ((lane >> 4) & 1u);
    const uint slot4 = (lane & 1u) | ((lane >> 2) & 2u);
    const uint m0_safe = min(mb, m_lim - 1u);
    const uint m1_safe = min(mb + 8u, m_lim - 1u);

    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> x_full(Xr, dextents<int32_t, 2>(a.K, m_ext));
    auto x0 = x_full.slice<64, 16>(0, 0);
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> w_dummy(W, dextents<int32_t, 2>(64, 32));
    auto P = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w_dummy), float>();

    const uint up_tile = n_tile + (n_half >> 5);
    device uint8_t* wg = W + (size_t)n_tile * (size_t)k_tiles * 2048u;
    device uint8_t* wu = W + (size_t)up_tile * (size_t)k_tiles * 2048u;

    constexpr uint ACC_N = MAX8 ? 8 : 16;
    float CG[ACC_N], CU[ACC_N];
    #pragma unroll
    for (uint i = 0; i < ACC_N; ++i) { CG[i] = 0.0f; CU[i] = 0.0f; }

    for (uint kt = kt0; kt < kt1; ++kt) {
        auto xt = x_full.slice<64, 16>(kt * 64u, 0);
        const float xs0 = nax_warp4_xsum64(Xr, m0_safe, a.K, kt, slot4);
        const float xs1 = MAX8 ? 0.0f : nax_warp4_xsum64(Xr, m1_safe, a.K, kt, slot4);

        // Gate tile
        {
            tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> wt(wg + (size_t)kt * 2048u, dextents<int32_t, 2>(64, 32));
            op.run(xt, wt, P);
            const uint4 q0 = SB[((size_t)kt * a.N + n0 + nb) >> 2];
            const uint4 q1 = SB[((size_t)kt * a.N + n0 + nb + 16u) >> 2];
            if constexpr (MAX8 == 1) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float s0 = as_type<float>(q0[j] << 16), b0 = as_type<float>(q0[j] & 0xFFFF0000u);
                    const float s1 = as_type<float>(q1[j] << 16), b1 = as_type<float>(q1[j] & 0xFFFF0000u);
                    CG[j]     = fma(s0, P[j],     fma(b0, xs0, CG[j]));
                    CG[4 + j] = fma(s1, P[8 + j], fma(b1, xs0, CG[4 + j]));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float s0 = as_type<float>(q0[j] << 16), b0 = as_type<float>(q0[j] & 0xFFFF0000u);
                    const float s1 = as_type<float>(q1[j] << 16), b1 = as_type<float>(q1[j] & 0xFFFF0000u);
                    CG[j]      = fma(s0, P[j],      fma(b0, xs0, CG[j]));
                    CG[4 + j]  = fma(s0, P[4 + j],  fma(b0, xs1, CG[4 + j]));
                    CG[8 + j]  = fma(s1, P[8 + j],  fma(b1, xs0, CG[8 + j]));
                    CG[12 + j] = fma(s1, P[12 + j], fma(b1, xs1, CG[12 + j]));
                }
            }
        }
        // Up tile
        {
            tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> wt(wu + (size_t)kt * 2048u, dextents<int32_t, 2>(64, 32));
            op.run(xt, wt, P);
            const uint u0 = n_half + n0;
            const uint4 q0 = SB[((size_t)kt * a.N + u0 + nb) >> 2];
            const uint4 q1 = SB[((size_t)kt * a.N + u0 + nb + 16u) >> 2];
            if constexpr (MAX8 == 1) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float s0 = as_type<float>(q0[j] << 16), b0 = as_type<float>(q0[j] & 0xFFFF0000u);
                    const float s1 = as_type<float>(q1[j] << 16), b1 = as_type<float>(q1[j] & 0xFFFF0000u);
                    CU[j]     = fma(s0, P[j],     fma(b0, xs0, CU[j]));
                    CU[4 + j] = fma(s1, P[8 + j], fma(b1, xs0, CU[4 + j]));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float s0 = as_type<float>(q0[j] << 16), b0 = as_type<float>(q0[j] & 0xFFFF0000u);
                    const float s1 = as_type<float>(q1[j] << 16), b1 = as_type<float>(q1[j] & 0xFFFF0000u);
                    CU[j]      = fma(s0, P[j],      fma(b0, xs0, CU[j]));
                    CU[4 + j]  = fma(s0, P[4 + j],  fma(b0, xs1, CU[4 + j]));
                    CU[8 + j]  = fma(s1, P[8 + j],  fma(b1, xs0, CU[8 + j]));
                    CU[12 + j] = fma(s1, P[12 + j], fma(b1, xs1, CU[12 + j]));
                }
            }
        }
    }

    if constexpr (NSG > 1) {
        threadgroup float part[2 * (NSG - 1) * ACC_N * 32];
        if (sgi > 0u) {
            #pragma unroll
            for (uint i = 0; i < ACC_N; ++i) {
                part[(((sgi - 1u) * 2u) * ACC_N + i) * 32u + lane] = CG[i];
                part[(((sgi - 1u) * 2u + 1u) * ACC_N + i) * 32u + lane] = CU[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            for (uint g = 1u; g < NSG; ++g) {
                #pragma unroll
                for (uint i = 0; i < ACC_N; ++i) {
                    CG[i] += part[(((g - 1u) * 2u) * ACC_N + i) * 32u + lane];
                    CU[i] += part[(((g - 1u) * 2u + 1u) * ACC_N + i) * 32u + lane];
                }
            }
        }
    }

    if (sgi == 0u) {
        if constexpr (MAX8 == 1) {
            if (mb < m_lim) {
                device bfloat* yrow = Yr + (size_t)mb * a.y_stride + n0 + nb;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g0 = float(bfloat(CG[j])), u0 = float(bfloat(CU[j]));
                    const float g1 = float(bfloat(CG[4 + j])), u1 = float(bfloat(CU[4 + j]));
                    yrow[j]       = bfloat((g0 / (1.0f + metal::exp(-g0))) * u0);
                    yrow[16u + j] = bfloat((g1 / (1.0f + metal::exp(-g1))) * u1);
                }
            }
        } else {
            if (mb < m_lim) {
                device bfloat* yrow = Yr + (size_t)mb * a.y_stride + n0 + nb;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g0 = float(bfloat(CG[j])), u0 = float(bfloat(CU[j]));
                    const float g1 = float(bfloat(CG[8 + j])), u1 = float(bfloat(CU[8 + j]));
                    yrow[j]       = bfloat((g0 / (1.0f + metal::exp(-g0))) * u0);
                    yrow[16u + j] = bfloat((g1 / (1.0f + metal::exp(-g1))) * u1);
                }
            }
            if (mb + 8u < m_lim) {
                device bfloat* yrow = Yr + (size_t)(mb + 8u) * a.y_stride + n0 + nb;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g0 = float(bfloat(CG[4 + j])), u0 = float(bfloat(CU[4 + j]));
                    const float g1 = float(bfloat(CG[12 + j])), u1 = float(bfloat(CU[12 + j]));
                    yrow[j]       = bfloat((g0 / (1.0f + metal::exp(-g0))) * u0);
                    yrow[16u + j] = bfloat((g1 / (1.0f + metal::exp(-g1))) * u1);
                }
            }
        }
    }
}

// Exact 128-TG 1-pass HC up_mix using matmul2d(16, 16, 64) with zero-barrier warp4_xsum64! Exact formula: mixed[m
template <uint MAX8>
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void tf_nax_u8_hc_upmix_128(
    device bfloat* LOW [[buffer(0)]],
    device uint8_t* W [[buffer(1)]],         // [4*hidden/16][4][16][64] uint8_t
    device const uint4* SB [[buffer(2)]],    // [4][4*hidden][2] bfloat (packed as uint4)
    device const bfloat* NORMED [[buffer(3)]],
    device bfloat* MIXED [[buffer(4)]],
    constant NaxHcUpArgs& a [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lanei [[thread_index_in_simdgroup]]
) {
    const uint h_tile = tgid.x;
    const uint h0 = h_tile * 16u;
    if (h0 >= a.hidden) return;
    const uint r0 = MAX8 ? 0u : (tgid.y * 16u);
    if (r0 >= a.M) return;
    const uint rows_rem = a.M - r0;
    const uint m_lim = min(rows_rem, 16u);
    const uint m_ext = (r0 + 16u <= a.M_ext) ? 16u : m_lim;

    device bfloat* LOWr = LOW + (size_t)r0 * 256u;
    const uint N_tot = 4u * a.hidden;
    device const bfloat* NORMr = NORMED + (size_t)r0 * N_tot;
    device bfloat* MIXr = MIXED + (size_t)r0 * a.hidden;

    const uint s = sgi >> 1; // 0..3
    const uint ks = sgi & 1u; // 0..1
    const uint kt0 = ks * 2u;
    const uint n0 = s * a.hidden + h0;
    const uint n_tile = n0 >> 4;
    const uint lane = lanei;
    const uint nb = 4u * (lane & 1u) + 8u * ((lane >> 3) & 1u);
    const uint mb = ((lane >> 1) & 3u) + 4u * ((lane >> 4) & 1u);
    const uint slot4 = (lane & 1u) | ((lane >> 2) & 2u);
    const uint m0_safe = min(mb, m_lim - 1u);
    const uint m1_safe = min(mb + 8u, m_lim - 1u);

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> x_full(LOWr, dextents<int32_t, 2>(256, m_ext));
    auto x0 = x_full.slice<64, 16>(0, 0);
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> w_dummy(W, dextents<int32_t, 2>(64, 16));
    auto P = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w_dummy), float>();

    device uint8_t* w_n = W + (size_t)n_tile * 4u * 1024u;
    constexpr uint CN = MAX8 ? 4 : 8;
    float C[CN];
    #pragma unroll
    for (uint i = 0; i < CN; ++i) C[i] = 0.0f;

    for (uint kt = kt0; kt < kt0 + 2u; ++kt) {
        auto xt = x_full.slice<64, 16>(kt * 64u, 0);
        tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> wt(w_n + (size_t)kt * 1024u, dextents<int32_t, 2>(64, 16));
        op.run(xt, wt, P);
        const uint4 q0 = SB[((size_t)kt * N_tot + n0 + nb) >> 2];
        const float xs0 = nax_warp4_xsum64(LOWr, m0_safe, 256u, kt, slot4);
        if constexpr (MAX8 == 1) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = as_type<float>(q0[j] << 16), bi = as_type<float>(q0[j] & 0xFFFF0000u);
                C[j] = fma(sc, P[j], fma(bi, xs0, C[j]));
            }
        } else {
            const float xs1 = nax_warp4_xsum64(LOWr, m1_safe, 256u, kt, slot4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = as_type<float>(q0[j] << 16), bi = as_type<float>(q0[j] & 0xFFFF0000u);
                C[j]     = fma(sc, P[j],     fma(bi, xs0, C[j]));
                C[4 + j] = fma(sc, P[4 + j], fma(bi, xs1, C[4 + j]));
            }
        }
    }

    threadgroup float part[4][CN * 32];
    if (ks == 1u) {
        #pragma unroll
        for (uint i = 0; i < CN; ++i) part[s][i * 32u + lane] = C[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0u) {
        #pragma unroll
        for (uint i = 0; i < CN; ++i) {
            const uint m = mb + 8u * (i >> 2);
            const uint hl = nb + (i & 3u);
            float term = 0.0f;
            if (m < m_lim) {
                const float u = float(bfloat(C[i] + part[s][i * 32u + lane]));
                const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-u))));
                const float nv = float(NORMr[(size_t)m * N_tot + n0 + hl]);
                term = float(bfloat(sig * nv));
            }
            C[i] = term;
            if (s > 0u) part[s][i * 32u + lane] = term;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        #pragma unroll
        for (uint i = 0; i < CN; ++i) {
            const uint m = mb + 8u * (i >> 2);
            const uint hl = nb + (i & 3u);
            if (m < m_lim) {
                const float sum = C[i] + part[1][i * 32u + lane] + part[2][i * 32u + lane] + part[3][i * 32u + lane];
                MIXr[(size_t)m * a.hidden + h0 + hl] = bfloat(sum * 0.25f);
            }
        }
    }
}

template [[host_name("tf_nax_u8_m8_s1")]]  kernel void tf_nax_u8_dense<1, 1>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_m8_s2")]]  kernel void tf_nax_u8_dense<2, 1>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_m8_s4")]]  kernel void tf_nax_u8_dense<4, 1>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_m8_s8")]]  kernel void tf_nax_u8_dense<8, 1>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_m16_s1")]] kernel void tf_nax_u8_dense<1, 0>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_m16_s2")]] kernel void tf_nax_u8_dense<2, 0>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_m16_s4")]] kernel void tf_nax_u8_dense<4, 0>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_m16_s8")]] kernel void tf_nax_u8_dense<8, 0>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);

template [[host_name("tf_nax_u8_gu_swiglu_m8_s2")]]  kernel void tf_nax_u8_gu_swiglu<2, 1>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_gu_swiglu_m8_s4")]]  kernel void tf_nax_u8_gu_swiglu<4, 1>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_gu_swiglu_m16_s2")]] kernel void tf_nax_u8_gu_swiglu<2, 0>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_gu_swiglu_m16_s4")]] kernel void tf_nax_u8_gu_swiglu<4, 0>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);

template [[host_name("tf_nax_u8_hc_upmix_128_m8")]]  kernel void tf_nax_u8_hc_upmix_128<1>(device bfloat*, device uint8_t*, device const uint4*, device const bfloat*, device bfloat*, constant NaxHcUpArgs&, uint3, uint, uint);
template [[host_name("tf_nax_u8_hc_upmix_128_m16")]] kernel void tf_nax_u8_hc_upmix_128<0>(device bfloat*, device uint8_t*, device const uint4*, device const bfloat*, device bfloat*, constant NaxHcUpArgs&, uint3, uint, uint);

// Wave 14.5: In-place N_TILE=16 hardware uint8_t matmul2d(16, 16, 64) reading directly from [N/32][K/64][32][64]
template <uint NSG, uint MAX8>
[[kernel]] void tf_nax_u8_n16_inplace(
    device bfloat* X [[buffer(0)]],
    device uint8_t* W [[buffer(1)]],
    device const uint4* SB [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant NaxQ8Args& a [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lanei [[thread_index_in_simdgroup]]
) {
    const uint n_tile = tgid.x;
    const uint n0 = n_tile * 16u;
    if (n0 >= a.N) return;
    const uint r0 = MAX8 ? 0u : (tgid.y * 16u);
    if (r0 >= a.M) return;
    const uint rows_rem = a.M - r0;
    const uint m_lim = min(rows_rem, 16u);
    const uint m_ext = (r0 + 16u <= a.M_ext) ? 16u : m_lim;

    device bfloat* Xr = X + (size_t)r0 * a.K;
    device bfloat* Yr = Y + (size_t)r0 * a.y_stride;

    const uint k_tiles = a.K >> 6;
    const uint kt0 = (sgi * k_tiles) / NSG;
    const uint kt1 = ((sgi + 1u) * k_tiles) / NSG;
    const uint lane = lanei;
    const uint nb = 4u * (lane & 1u) + 8u * ((lane >> 3) & 1u);
    const uint mb = ((lane >> 1) & 3u) + 4u * ((lane >> 4) & 1u);
    const uint slot4 = (lane & 1u) | ((lane >> 2) & 2u);
    const uint m0_safe = min(mb, m_lim - 1u);
    const uint m1_safe = min(mb + 8u, m_lim - 1u);

    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> x_full(Xr, dextents<int32_t, 2>(a.K, m_ext));
    auto x0 = x_full.slice<64, 16>(0, 0);
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> w_dummy(W, dextents<int32_t, 2>(64, 16));
    auto P = op.template get_destination_cooperative_tensor<decltype(x0), decltype(w_dummy), float>();

    device uint8_t* w_n = W + (size_t)(n_tile >> 1) * (size_t)k_tiles * 2048u + (size_t)(n_tile & 1u) * 1024u;
    constexpr uint CN = MAX8 ? 4 : 8;
    float C[CN];
    #pragma unroll
    for (uint i = 0; i < CN; ++i) C[i] = 0.0f;

    for (uint kt = kt0; kt < kt1; ++kt) {
        auto xt = x_full.slice<64, 16>(kt * 64u, 0);
        tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> wt(w_n + (size_t)kt * 2048u, dextents<int32_t, 2>(64, 16));
        op.run(xt, wt, P);
        const uint4 q0 = SB[((size_t)kt * a.N + n0 + nb) >> 2];
        const float xs0 = nax_warp4_xsum64(Xr, m0_safe, a.K, kt, slot4);
        if constexpr (MAX8 == 1) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = as_type<float>(q0[j] << 16), bi = as_type<float>(q0[j] & 0xFFFF0000u);
                C[j] = fma(sc, P[j], fma(bi, xs0, C[j]));
            }
        } else {
            const float xs1 = nax_warp4_xsum64(Xr, m1_safe, a.K, kt, slot4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = as_type<float>(q0[j] << 16), bi = as_type<float>(q0[j] & 0xFFFF0000u);
                C[j]     = fma(sc, P[j],     fma(bi, xs0, C[j]));
                C[4 + j] = fma(sc, P[4 + j], fma(bi, xs1, C[4 + j]));
            }
        }
    }

    threadgroup float sm[NSG][CN * 32];
    #pragma unroll
    for (uint i = 0; i < CN; ++i) sm[sgi][i * 32u + lane] = C[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
        if (mb < m_lim) {
            device bfloat* y0 = Yr + (size_t)mb * a.y_stride + n0 + nb;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                float acc = sm[0][j * 32u + lane];
                #pragma unroll
                for (uint s = 1u; s < NSG; ++s) acc += sm[s][j * 32u + lane];
                y0[j] = bfloat(acc);
            }
        }
        if constexpr (MAX8 == 0) {
            if (mb + 8u < m_lim) {
                device bfloat* y1 = Yr + (size_t)(mb + 8u) * a.y_stride + n0 + nb;
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    float acc = sm[0][(4u + j) * 32u + lane];
                    #pragma unroll
                    for (uint s = 1u; s < NSG; ++s) acc += sm[s][(4u + j) * 32u + lane];
                    y1[j] = bfloat(acc);
                }
            }
        }
    }
}

template [[host_name("tf_nax_u8_n16_m8_s8")]]   kernel void tf_nax_u8_n16_inplace<8, 1>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_n16_m8_s16")]]  kernel void tf_nax_u8_n16_inplace<16, 1>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_n16_m16_s8")]]  kernel void tf_nax_u8_n16_inplace<8, 0>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
template [[host_name("tf_nax_u8_n16_m16_s16")]] kernel void tf_nax_u8_n16_inplace<16, 0>(device bfloat*, device uint8_t*, device const uint4*, device bfloat*, constant NaxQ8Args&, uint3, uint, uint);
