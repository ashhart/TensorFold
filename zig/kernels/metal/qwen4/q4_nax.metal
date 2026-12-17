// Metal 4 NAX tile-major affine Q4 (group-64/32, interleaved half4 scale+bias) quant, 1..16-row matmul, and fused HC up-mix.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Qwen4Q4NaxQuantArgs { uint n, k, pad0, pad1; };
struct Qwen4Q4NaxArgs { uint rows, n, k, ldy, col_off, pad0, pad1, pad2; };
struct Qwen4Q4NaxHcUpArgs { uint rows, hidden, k, streams; };

inline short2 q4_nax_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline half q4_nax_h16(float x) {
    return isfinite(x) ? half(clamp(x, -65504.0f, 65504.0f)) : half(x);
}

// SB layout per (nt, kg) 32x64 tile:
// - g64 (16 half4 = 128 B): [0..7] Sc, [8..15] Bi
// - g32 (32 half4 = 256 B): [0..7] Sc0, [8..15] Bi0, [16..23] Sc1, [24..31] Bi1
template <bool G32>
inline void q4_nax_quant_impl(
    const device bfloat* W, device uint4* Wlo, device half4* SB,
    constant Qwen4Q4NaxQuantArgs& a, uint2 tg, uint lane,
    threadgroup float* tg_inv0, threadgroup float* tg_inv1, threadgroup float* tg_bi0, threadgroup float* tg_bi1,
    threadgroup half* tg_sc0, threadgroup half* tg_sc1, threadgroup half* tg_hb0, threadgroup half* tg_hb1
) {
    const uint kg = tg.x, nt = tg.y, k_groups = a.k >> 6, n0 = nt * 32u, k0 = kg * 64u;
    if (kg >= k_groups || n0 >= a.n) return;
    if (n0 + lane < a.n) {
        const device bfloat* wr = W + ulong(n0 + lane) * a.k + k0;
        if constexpr (!G32) {
            float mn = INFINITY, mx = -INFINITY;
            for (uint c = 0u; c < 64u; c += 4u) {
                const float4 w = float4(*(const device bfloat4*)(wr + c));
                mn = min(mn, min(min(w.x, w.y), min(w.z, w.w)));
                mx = max(mx, max(max(w.x, w.y), max(w.z, w.w)));
            }
            const half h_sc = (isfinite(mn) && isfinite(mx) && mx > mn) ? q4_nax_h16((mx - mn) / 15.0f) : half(0.0h);
            const half h_bi = isfinite(mn) ? q4_nax_h16(mn) : half(0.0h);
            const float sc = float(h_sc);
            tg_sc0[lane] = h_sc; tg_hb0[lane] = h_bi;
            tg_inv0[lane] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            tg_bi0[lane] = float(h_bi);
        } else {
            for (uint hk = 0u; hk < 2u; ++hk) {
                float mn = INFINITY, mx = -INFINITY;
                for (uint c = hk * 32u; c < hk * 32u + 32u; c += 4u) {
                    const float4 w = float4(*(const device bfloat4*)(wr + c));
                    mn = min(mn, min(min(w.x, w.y), min(w.z, w.w)));
                    mx = max(mx, max(max(w.x, w.y), max(w.z, w.w)));
                }
                const half h_sc = (isfinite(mn) && isfinite(mx) && mx > mn) ? q4_nax_h16((mx - mn) / 15.0f) : half(0.0h);
                const half h_bi = isfinite(mn) ? q4_nax_h16(mn) : half(0.0h);
                const float sc = float(h_sc);
                if (hk == 0u) {
                    tg_sc0[lane] = h_sc; tg_hb0[lane] = h_bi;
                    tg_inv0[lane] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    tg_bi0[lane] = float(h_bi);
                } else {
                    tg_sc1[lane] = h_sc; tg_hb1[lane] = h_bi;
                    tg_inv1[lane] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    tg_bi1[lane] = float(h_bi);
                }
            }
        }
    } else {
        tg_sc0[lane] = half(0.0h); tg_hb0[lane] = half(0.0h); tg_inv0[lane] = 0.0f; tg_bi0[lane] = 0.0f;
        if constexpr (G32) {
            tg_sc1[lane] = half(0.0h); tg_hb1[lane] = half(0.0h); tg_inv1[lane] = 0.0f; tg_bi1[lane] = 0.0f;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const ulong tb = ulong(nt) * k_groups + kg;
    if (lane < 8u) {
        if constexpr (!G32) {
            SB[tb * 16u + lane] = half4(tg_sc0[lane], tg_sc0[lane + 8u], tg_sc0[lane + 16u], tg_sc0[lane + 24u]);
            SB[tb * 16u + 8u + lane] = half4(tg_hb0[lane], tg_hb0[lane + 8u], tg_hb0[lane + 16u], tg_hb0[lane + 24u]);
        } else {
            SB[tb * 32u + lane] = half4(tg_sc0[lane], tg_sc0[lane + 8u], tg_sc0[lane + 16u], tg_sc0[lane + 24u]);
            SB[tb * 32u + 8u + lane] = half4(tg_hb0[lane], tg_hb0[lane + 8u], tg_hb0[lane + 16u], tg_hb0[lane + 24u]);
            SB[tb * 32u + 16u + lane] = half4(tg_sc1[lane], tg_sc1[lane + 8u], tg_sc1[lane + 16u], tg_sc1[lane + 24u]);
            SB[tb * 32u + 24u + lane] = half4(tg_hb1[lane], tg_hb1[lane + 8u], tg_hb1[lane + 16u], tg_hb1[lane + 24u]);
        }
    }
    const short2 home = q4_nax_home(ushort(lane));
    const uint hx = uint(home.x), hy = uint(home.y);
    const uint cols[4] = { hy, hy + 8u, hy + 16u, hy + 24u };
    uint lo_w[8];
    #pragma unroll
    for (uint st = 0u; st < 4u; ++st) {
        uint u0 = 0u, u1 = 0u;
        const uint kb = k0 + st * 16u + hx;
        const bool hi_k = G32 && (st >= 2u);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint col = cols[g];
            const uint row = n0 + col;
            const float inv = hi_k ? tg_inv1[col] : tg_inv0[col];
            const float bi = hi_k ? tg_bi1[col] : tg_bi0[col];
            uint lo4 = 0u;
            if (row < a.n && inv > 0.0f) {
                const float4 w = float4(*(const device bfloat4*)(W + ulong(row) * a.k + kb));
                const float4 q = clamp(rint((w - bi) * inv), 0.0f, 15.0f);
                lo4 = uint(q.x) | (uint(q.y) << 4) | (uint(q.z) << 8) | (uint(q.w) << 12);
            }
            if (g == 0u) u0 |= lo4; else if (g == 1u) u0 |= (lo4 << 16); else if (g == 2u) u1 |= lo4; else u1 |= (lo4 << 16);
        }
        lo_w[st * 2u] = u0; lo_w[st * 2u + 1u] = u1;
    }
    Wlo[tb * 64u + lane] = uint4(lo_w[0], lo_w[1], lo_w[2], lo_w[3]);
    Wlo[tb * 64u + 32u + lane] = uint4(lo_w[4], lo_w[5], lo_w[6], lo_w[7]);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_q4_quant_nax_g64(
    const device bfloat* W [[buffer(0)]], device uint4* Wlo [[buffer(1)]],
    device half4* SB [[buffer(2)]], constant Qwen4Q4NaxQuantArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_inv0[32], tg_inv1[32], tg_bi0[32], tg_bi1[32];
    threadgroup half tg_sc0[32], tg_sc1[32], tg_hb0[32], tg_hb1[32];
    q4_nax_quant_impl<false>(W, Wlo, SB, a, tg, lane, tg_inv0, tg_inv1, tg_bi0, tg_bi1, tg_sc0, tg_sc1, tg_hb0, tg_hb1);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_q4_quant_nax_g32(
    const device bfloat* W [[buffer(0)]], device uint4* Wlo [[buffer(1)]],
    device half4* SB [[buffer(2)]], constant Qwen4Q4NaxQuantArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_inv0[32], tg_inv1[32], tg_bi0[32], tg_bi1[32];
    threadgroup half tg_sc0[32], tg_sc1[32], tg_hb0[32], tg_hb1[32];
    q4_nax_quant_impl<true>(W, Wlo, SB, a, tg, lane, tg_inv0, tg_inv1, tg_bi0, tg_bi1, tg_sc0, tg_sc1, tg_hb0, tg_hb1);
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
template <typename R>
inline void q4_nax_unpack(uint u0, uint u1, half4 s4, half4 b4, thread R& right) {
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) { right[e] = fma(half(u0 & 15u), s4.x, b4.x); u0 >>= 4; }
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) { right[4 + e] = fma(half(u0 & 15u), s4.y, b4.y); u0 >>= 4; }
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) { right[8 + e] = fma(half(u1 & 15u), s4.z, b4.z); u1 >>= 4; }
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) { right[12 + e] = fma(half(u1 & 15u), s4.w, b4.w); u1 >>= 4; }
}

template <bool G32, uint SK>
inline void q4_nax_gemv_impl(
    const device bfloat* X, const device uint4* Wlo, const device half4* SB,
    device bfloat* Y, constant Qwen4Q4NaxArgs& a, uint nt, ushort sg, ushort lane,
    threadgroup float* part
) {
    using namespace mpp::tensor_ops;
    const uint n0 = nt * 32u;
    if (a.rows == 0u || n0 >= a.n) return;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

    const short2 home = q4_nax_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const bool live0 = hy < a.rows;
    const bool live1 = (hy + 8u) < a.rows;
    const bool has_hi = a.rows > 8u;
    if (!has_hi) { left[4] = half(0.0h); left[5] = half(0.0h); left[6] = half(0.0h); left[7] = half(0.0h); }

    const uint k_groups = a.k >> 6;
    const uint kg0 = (k_groups * uint(sg)) / SK;
    const uint kg1 = (k_groups * (uint(sg) + 1u)) / SK;
    const ulong tbase = ulong(nt) * k_groups;
    const device uint4* wlo = Wlo + tbase * 64u + lane;
    constexpr uint S_STRIDE = G32 ? 32u : 16u;
    const device half4* sbp = SB + tbase * S_STRIDE + hy;
    const device bfloat* xp0 = X + ulong(live0 ? hy : 0u) * a.k + hx;
    const device bfloat* xp1 = X + ulong(live1 ? (hy + 8u) : 0u) * a.k + hx;

    if (kg0 < kg1) {
        for (uint kg = kg0; kg < kg1; ++kg) {
            const uint4 lo0 = wlo[kg * 64u], lo1 = wlo[kg * 64u + 32u];
            const half4 s4_0 = sbp[kg * S_STRIDE], b4_0 = sbp[kg * S_STRIDE + 8u];
            const half4 s4_1 = G32 ? sbp[kg * S_STRIDE + 16u] : s4_0;
            const half4 b4_1 = G32 ? sbp[kg * S_STRIDE + 24u] : b4_0;
            const uint los[4][2] = { { lo0.x, lo0.y }, { lo0.z, lo0.w }, { lo1.x, lo1.y }, { lo1.z, lo1.w } };
            #pragma clang loop unroll(full)
            for (uint st = 0u; st < 4u; ++st) {
                const uint ko = kg * 64u + st * 16u;
                const half4 lx0 = live0 ? half4(clamp(float4(*(const device bfloat4*)(xp0 + ko)), -65504.0f, 65504.0f)) : half4(0.0h);
                left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
                if (has_hi) {
                    const half4 lx1 = live1 ? half4(clamp(float4(*(const device bfloat4*)(xp1 + ko)), -65504.0f, 65504.0f)) : half4(0.0h);
                    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
                }
                if (G32 && st >= 2u) q4_nax_unpack(los[st][0], los[st][1], s4_1, b4_1, right);
                else q4_nax_unpack(los[st][0], los[st][1], s4_0, b4_0, right);
                op.run(left, right, acc);
            }
        }
    }

    auto flush8 = [&](bool live, uint row_off, uint n_rows, short base_e) {
        if (live) {
            const uint p = (uint(sg) * 8u + hy) * 32u + hx;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                part[p + uint(e)] = acc[base_e + e];
                part[p + 16u + uint(e)] = acc[base_e + 8 + e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = uint(sg); r < n_rows; r += SK) {
            float v = part[r * 32u + lane];
            #pragma unroll
            for (uint o = 1u; o < SK; ++o) v += part[(o * 8u + r) * 32u + lane];
            if (n0 + lane < a.n) Y[ulong(row_off + r) * a.ldy + a.col_off + n0 + lane] = bfloat(v);
        }
    };
    flush8(live0, 0u, min(a.rows, 8u), 0);
    if (has_hi) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        flush8(live1, 8u, a.rows - 8u, 4);
    }
}

#define Q4_NAX_GEMV_K(NAME, G32, SK, THR) \
[[kernel, max_total_threads_per_threadgroup(THR)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint4* Wlo [[buffer(1)]], \
    const device half4* SB [[buffer(2)]], device bfloat* Y [[buffer(3)]], \
    constant Qwen4Q4NaxArgs& a [[buffer(4)]], uint nt [[threadgroup_position_in_grid]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float part[(SK) * 8u * 32u]; \
    q4_nax_gemv_impl<G32, SK>(X, Wlo, SB, Y, a, nt, sg, lane, part); \
}

Q4_NAX_GEMV_K(qwen4_q4_nax_g64_sk4, false, 4u, 128)
Q4_NAX_GEMV_K(qwen4_q4_nax_g64_sk8, false, 8u, 256)
Q4_NAX_GEMV_K(qwen4_q4_nax_g64_sk16, false, 16u, 512)
Q4_NAX_GEMV_K(qwen4_q4_nax_g32_sk4, true, 4u, 128)
Q4_NAX_GEMV_K(qwen4_q4_nax_g32_sk8, true, 8u, 256)
Q4_NAX_GEMV_K(qwen4_q4_nax_g32_sk16, true, 16u, 512)

// Fused NAX Q4 HC up-mix (streams=4, hidden % 32 == 0, k % 64 == 0, rows=1..16).
// Grid=(hidden/32, 1, 1), TG=(128, 1, 1): sg=0..3 owns stream s=sg on W quantized as [4*hidden, k].
template <bool G32>
inline void q4_nax_hc_up_impl(
    const device bfloat* LOW, const device uint4* Wlo, const device half4* SB,
    const device bfloat* NORMED, device bfloat* MIXED, constant Qwen4Q4NaxHcUpArgs& a,
    uint tg_x, ushort sg, ushort lane, threadgroup float* part
) {
    using namespace mpp::tensor_ops;
    const uint d0 = tg_x * 32u;
    if (a.rows == 0u || d0 >= a.hidden) return;
    const uint h_tiles = a.hidden >> 5;
    const uint nt = uint(sg) * h_tiles + tg_x;
    const uint k_groups = a.k >> 6;
    if (k_groups == 0u) return;

    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

    const short2 home = q4_nax_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const bool live0 = hy < a.rows;
    const bool live1 = (hy + 8u) < a.rows;
    const bool has_hi = a.rows > 8u;
    if (!has_hi) { left[4] = half(0.0h); left[5] = half(0.0h); left[6] = half(0.0h); left[7] = half(0.0h); }

    const ulong tbase = ulong(nt) * k_groups;
    const device uint4* wlo = Wlo + tbase * 64u + lane;
    constexpr uint S_STRIDE = G32 ? 32u : 16u;
    const device half4* sbp = SB + tbase * S_STRIDE + hy;
    const device bfloat* xp0 = LOW + ulong(live0 ? hy : 0u) * a.k + hx;
    const device bfloat* xp1 = LOW + ulong(live1 ? (hy + 8u) : 0u) * a.k + hx;

    for (uint kg = 0u; kg < k_groups; ++kg) {
        const uint4 lo0 = wlo[kg * 64u], lo1 = wlo[kg * 64u + 32u];
        const half4 s4_0 = sbp[kg * S_STRIDE], b4_0 = sbp[kg * S_STRIDE + 8u];
        const half4 s4_1 = G32 ? sbp[kg * S_STRIDE + 16u] : s4_0;
        const half4 b4_1 = G32 ? sbp[kg * S_STRIDE + 24u] : b4_0;
        const uint los[4][2] = { { lo0.x, lo0.y }, { lo0.z, lo0.w }, { lo1.x, lo1.y }, { lo1.z, lo1.w } };
        #pragma clang loop unroll(full)
        for (uint st = 0u; st < 4u; ++st) {
            const uint ko = kg * 64u + st * 16u;
            const half4 lx0 = live0 ? half4(clamp(float4(*(const device bfloat4*)(xp0 + ko)), -65504.0f, 65504.0f)) : half4(0.0h);
            left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
            if (has_hi) {
                const half4 lx1 = live1 ? half4(clamp(float4(*(const device bfloat4*)(xp1 + ko)), -65504.0f, 65504.0f)) : half4(0.0h);
                left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
            }
            if (G32 && st >= 2u) q4_nax_unpack(los[st][0], los[st][1], s4_1, b4_1, right);
            else q4_nax_unpack(los[st][0], los[st][1], s4_0, b4_0, right);
            op.run(left, right, acc);
        }
    }

    const ulong wide = 4ul * a.hidden;
    auto flush_mix8 = [&](bool live, uint row_off, uint n_rows, short base_e) {
        if (live) {
            const ulong nbase = ulong(row_off + hy) * wide + ulong(sg) * a.hidden + d0 + hx;
            const bfloat4 nv0 = *(const device bfloat4*)(NORMED + nbase);
            const bfloat4 nv1 = *(const device bfloat4*)(NORMED + nbase + 16u);
            const uint p = (uint(sg) * 8u + hy) * 32u + hx;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const float g0 = float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(acc[base_e + e]))))));
                const float g1 = float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(acc[base_e + 8 + e]))))));
                part[p + uint(e)] = float(bfloat(g0 * float(nv0[e])));
                part[p + 16u + uint(e)] = float(bfloat(g1 * float(nv1[e])));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = uint(sg); r < n_rows; r += 4u) {
            const float tot = (part[r * 32u + lane] + part[(8u + r) * 32u + lane]) +
                              (part[(16u + r) * 32u + lane] + part[(24u + r) * 32u + lane]);
            MIXED[ulong(row_off + r) * a.hidden + d0 + lane] = bfloat(tot * 0.25f);
        }
    };
    flush_mix8(live0, 0u, min(a.rows, 8u), 0);
    if (has_hi) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        flush_mix8(live1, 8u, a.rows - 8u, 4);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_q4_nax_hc_up_g64(
    const device bfloat* LOW [[buffer(0)]], const device uint4* Wlo [[buffer(1)]],
    const device half4* SB [[buffer(2)]], const device bfloat* NORMED [[buffer(3)]],
    device bfloat* MIXED [[buffer(4)]], constant Qwen4Q4NaxHcUpArgs& a [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part[4u * 8u * 32u];
    q4_nax_hc_up_impl<false>(LOW, Wlo, SB, NORMED, MIXED, a, tg_x, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_q4_nax_hc_up_g32(
    const device bfloat* LOW [[buffer(0)]], const device uint4* Wlo [[buffer(1)]],
    const device half4* SB [[buffer(2)]], const device bfloat* NORMED [[buffer(3)]],
    device bfloat* MIXED [[buffer(4)]], constant Qwen4Q4NaxHcUpArgs& a [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part[4u * 8u * 32u];
    q4_nax_hc_up_impl<true>(LOW, Wlo, SB, NORMED, MIXED, a, tg_x, sg, lane, part);
}
#endif
