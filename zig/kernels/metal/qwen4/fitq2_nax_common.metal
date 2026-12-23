// Shared Metal 4 NAX helpers and compile-time specialized FITQ 2.0 tile decoders (codes 0..15).
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Qwen4Fitq2NaxArgs {
    uint rows;
    uint hidden;
    uint num_experts;
    uint top_k;
    uint moe_inter;
    uint flags;
};

struct Qwen4Fitq2NaxExpert {
    const device uint* payload;
    const device float* s_row;
    const device uint* sign_in;
    const device uint* sign_out;
    ulong tile_n_stride;
    uint code;
    uint words;
    uint rot_in;
    uint rot_out;
    float unit;
    uint pad0;
};

struct Qwen4Fitq2Bucket {
    uint expert;
    uint offset;
    uint count;
    uint pad;
};

struct Qwen4Fitq2DenseArgs {
    const device uint* payload;
    const device float* s_row;
    const device uint* sign_in;
    const device uint* sign_out;
    ulong tile_n_stride;
    uint rows;
    uint n;
    uint k;
    uint x_stride;
    uint y_stride;
    uint code;
    uint words;
    uint rot_in;
    uint rot_out;
    uint ks_flags;
    float unit;
    uint y_col_off;
};

struct Qwen4Fitq2SharedGuArgs {
    Qwen4Fitq2DenseArgs g;
    Qwen4Fitq2DenseArgs u;
    const device uint* down_sign_in;
    uint down_rot_in;
    uint pad0;
};
static_assert(sizeof(Qwen4Fitq2NaxArgs) == 24 && sizeof(Qwen4Fitq2NaxExpert) == 64 && sizeof(Qwen4Fitq2DenseArgs) == 88 && sizeof(Qwen4Fitq2SharedGuArgs) == 192, "FITQ2 NAX ABI mismatch");

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
constant uint q4_fq2_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint q4_fq2_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
constant uint q4_fq2_wc[15] = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 16u, 12u, 16u, 20u, 16u, 12u, 16u};
constant uint q4_fq2_ks[15] = {8u, 12u, 8u, 10u, 12u, 7u, 8u, 10u, 8u, 6u, 8u, 10u, 8u, 6u, 8u};
constant uint q4_fq2_fb[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 2u, 2u, 2u, 3u, 4u, 4u};
constant uint q4_fq2_sc[15] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 4u, 3u, 3u};
constant uint q4_fq2_dl[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 8u, 4u, 4u, 4u, 7u, 4u, 4u};
constant float q4_fq2_centre[16] = {
    1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
    19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f, 128.0f
};
#endif

inline float q4_fq2_sign(const device uint* signs, uint i) {
    return ((signs[i >> 5] >> (i & 31u)) & 1u) ? -1.0f : 1.0f;
}

inline half q4_fq2_clamp_half(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

inline void q4_fq2_hadamard128(thread float (&v)[4], ushort lane) {
    #pragma unroll
    for (ushort d = 1u; d < 32u; d <<= 1) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float peer = simd_shuffle_xor(v[j], d);
            v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
        }
    }
    const float a = v[0], b = v[1], c = v[2], d = v[3];
    v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
    const float e = v[0], f = v[1], g = v[2], h = v[3];
    v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

inline bool q4_fq2_route_better(float v, int id, float best_v, int best_id) {
    if (best_id < 0) return id >= 0;
    if (id < 0) return false;
    if (isnan(v)) return !isnan(best_v) || id < best_id;
    if (isnan(best_v)) return false;
    return v > best_v || (v == best_v && id < best_id);
}

inline bool q4_fq2_last_tg(device atomic_uint* c, uint expect, uint tid, threadgroup uint* flag) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        const uint seen = atomic_fetch_add_explicit(c, 1u, memory_order_relaxed);
        const bool last = (seen + 1u == expect);
        if (last) atomic_store_explicit(c, 0u, memory_order_relaxed);
        *flag = last ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool last = (*flag != 0u);
    if (last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return last;
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 q4_fq2_frag_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline half4 q4_fq2_load_h4(const device half* p) { return *(const device half4*)p; }
inline half4 q4_fq2_load_h4(const threadgroup half* p) { return *(const threadgroup half4*)p; }

template <typename TilePtr>
inline uint q4_fq2_win_gen(TilePtr tile, uint wc, uint end) {
    const uint nbits = wc << 5;
    const uint b = (end >= 32u) ? (end - 32u) : (end + nbits - 32u);
    const uint j = b >> 5, r = b & 31u;
    const uint a = tile[j];
    if (r == 0u) return a;
    const uint j1 = (j + 1u == wc) ? 0u : (j + 1u);
    return (a << r) | (tile[j1] >> (32u - r));
}

template <typename TilePtr>
inline uint q4_fq2_fine3(TilePtr fine, uint t) {
    const uint g = 3u * (t >> 3);
    const uint u0 = fine[g], u1 = fine[g + 1u], u2 = fine[g + 2u];
    switch (t & 7u) {
        case 0u: return u0 & 0x07070707u;
        case 1u: return (u0 >> 3) & 0x07070707u;
        case 2u: return u1 & 0x07070707u;
        case 3u: return (u1 >> 3) & 0x07070707u;
        case 4u: return u2 & 0x07070707u;
        case 5u: return (u2 >> 3) & 0x07070707u;
        case 6u: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
    }
}

struct Q4Fq2V4Addr {
    uint j0, j0n, r0, sr0;
    uint j1, j1n, r1, sr1;
    uint k0, k1;
};

template <uint WC, uint KS>
inline Q4Fq2V4Addr q4_fq2_make_addr(uint hy, uint s) {
    Q4Fq2V4Addr a;
    constexpr uint NB = WC << 5;
    const uint e0 = (4u * hy + s + 1u) * KS;
    const uint b0 = (e0 >= 32u) ? (e0 - 32u) : (e0 + NB - 32u);
    a.j0 = b0 >> 5; a.j0n = (a.j0 + 1u == WC) ? 0u : (a.j0 + 1u);
    a.r0 = b0 & 31u; a.sr0 = (32u - a.r0) & 31u;
    const uint e1 = (4u * (hy + 8u) + s + 1u) * KS;
    const uint b1 = (e1 >= 32u) ? (e1 - 32u) : (e1 + NB - 32u);
    a.j1 = b1 >> 5; a.j1n = (a.j1 + 1u == WC) ? 0u : (a.j1 + 1u);
    a.r1 = b1 & 31u; a.sr1 = (32u - a.r1) & 31u;
    a.k0 = q4_fq2_k0[s];
    a.k1 = q4_fq2_k1[s];
    return a;
}

template <uint CODE, typename TilePtr>
inline uint q4_fq2_step_v4(TilePtr tile, uint rn, uint s, uint j, uint jn, uint r, uint sr, uint k0, uint k1) {
    uint x = (r == 0u) ? tile[j] : ((tile[j] << r) | (tile[jn] >> sr));
    if constexpr (CODE == 9u || CODE == 13u) x &= 0x00FFFFFFu;
    const uint a = x * k0;
    uint c = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    if constexpr (CODE == 6u || CODE == 7u || CODE == 10u || CODE == 11u || CODE == 12u || CODE == 13u) {
        c += (x * k1) & 0x0F0F0F0Fu;
    } else if constexpr (CODE == 14u) {
        const uint b = x * k1;
        c += b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    }
    if constexpr (CODE == 5u || CODE == 6u || CODE == 7u) {
        return c;
    } else if constexpr (CODE == 8u) {
        const uint t = (rn << 2) | s;
        return c + (((tile[16u + (t >> 3)] >> (t & 7u)) & 0x01010101u) << 3);
    } else if constexpr (CODE == 9u) {
        return c + (((tile[12u + rn] >> (s << 1)) & 0x03030303u) << 2);
    } else if constexpr (CODE == 10u) {
        return c + (((tile[16u + rn] >> (s << 1)) & 0x03030303u) << 2);
    } else if constexpr (CODE == 11u) {
        return c + (((tile[20u + rn] >> (s << 1)) & 0x03030303u) << 2);
    } else if constexpr (CODE == 12u) {
        return 4u * c + 7u * q4_fq2_fine3(tile + 16u, (rn << 2) | s);
    } else if constexpr (CODE == 13u) {
        return 3u * c + (((tile[12u + (rn << 1) + (s >> 1)] >> ((s & 1u) << 2)) & 0x0F0F0F0Fu) << 2);
    } else {
        return 3u * c + (((tile[16u + (rn << 1) + (s >> 1)] >> ((s & 1u) << 2)) & 0x0F0F0F0Fu) << 2);
    }
}

template <uint CODE>
inline constexpr uint q4_fq2_code_w() {
    if constexpr (CODE == 6u) return 16u;
    else if constexpr (CODE == 7u) return 20u;
    else if constexpr (CODE == 8u) return 24u;
    else if constexpr (CODE == 9u) return 28u;
    else if constexpr (CODE == 10u) return 32u;
    else if constexpr (CODE == 12u) return 40u;
    else if constexpr (CODE == 14u) return 48u;
    else return 64u;
}

template <uint CODE>
inline constexpr uint q4_fq2_code_wc() {
    if constexpr (CODE == 7u) return 20u;
    else if constexpr (CODE == 9u) return 12u;
    else return 16u;
}

template <uint CODE>
inline constexpr uint q4_fq2_code_ks() {
    if constexpr (CODE == 7u) return 10u;
    else if constexpr (CODE == 9u) return 6u;
    else return 8u;
}

template <uint CODE>
inline constexpr float q4_fq2_code_c() {
    if constexpr (CODE == 6u || CODE == 7u) return 22.5f;
    else if constexpr (CODE == 8u) return 19.0f;
    else if constexpr (CODE == 9u) return 21.0f;
    else if constexpr (CODE == 10u) return 28.5f;
    else if constexpr (CODE == 12u) return 114.5f;
    else if constexpr (CODE == 14u) return 120.0f;
    else return 128.0f;
}

template <typename R>
inline void q4_fq2_store_r4(thread R& right, short base, uint w, half4 cen) {
    const half4 h = half4(as_type<uchar4>(w)) - cen;
    right[base] = h.x; right[base + 1] = h.y; right[base + 2] = h.z; right[base + 3] = h.w;
}

// Compile-time specialized NAX 32x16 right-fragment decoder for fast V=4 codes (6,7,8,9,10,12,14) and plain8 (15).
template <uint CODE, typename TilePtr, typename R>
inline void q4_fq2_decode_nax_fast(TilePtr t0, uint hy, uint s, thread const Q4Fq2V4Addr& ad, thread R& right) {
    constexpr uint W = q4_fq2_code_w<CODE>();
    TilePtr t1 = t0 + W;
    const half4 cen = half4(half(q4_fq2_code_c<CODE>()));
    if constexpr (CODE == 15u) {
        q4_fq2_store_r4(right, 0,  t0[(hy << 2) | s], cen);
        q4_fq2_store_r4(right, 4,  t0[((hy + 8u) << 2) | s], cen);
        q4_fq2_store_r4(right, 8,  t1[(hy << 2) | s], cen);
        q4_fq2_store_r4(right, 12, t1[((hy + 8u) << 2) | s], cen);
    } else {
        q4_fq2_store_r4(right, 0,  q4_fq2_step_v4<CODE>(t0, hy,      s, ad.j0, ad.j0n, ad.r0, ad.sr0, ad.k0, ad.k1), cen);
        q4_fq2_store_r4(right, 4,  q4_fq2_step_v4<CODE>(t0, hy + 8u, s, ad.j1, ad.j1n, ad.r1, ad.sr1, ad.k0, ad.k1), cen);
        q4_fq2_store_r4(right, 8,  q4_fq2_step_v4<CODE>(t1, hy,      s, ad.j0, ad.j0n, ad.r0, ad.sr0, ad.k0, ad.k1), cen);
        q4_fq2_store_r4(right, 12, q4_fq2_step_v4<CODE>(t1, hy + 8u, s, ad.j1, ad.j1n, ad.r1, ad.sr1, ad.k0, ad.k1), cen);
    }
}

// Generic fallback decoder for remaining FITQ 2.0 codes (0..5, 11, 13).
template <typename TilePtr>
inline uint q4_fq2_step_gen(TilePtr tile, uint code, uint rn, uint s) {
    if (code == 15u) return tile[(rn << 2) | s];
    const uint wc = q4_fq2_wc[code], ks = q4_fq2_ks[code];
    if (code <= 1u) {
        const uint a = q4_fq2_win_gen(tile, wc, (rn + 1u) * ks) * q4_fq2_k0[rn & 3u];
        const uint u = (code == 0u) ? a : (a - ((a >> 1) & 0x55555555u));
        return (u >> (2u * s)) & 0x03030303u;
    }
    if (code <= 4u) {
        const uint t = (rn << 1) | (s >> 1);
        const uint x = q4_fq2_win_gen(tile, wc, (t + 1u) * ks);
        const uint a = x * q4_fq2_k0[t & 3u];
        if (code == 2u) return ((s & 1u) == 0u) ? (a & 0x0F0F0F0Fu) : ((a >> 4) & 0x0F0F0F0Fu);
        if ((s & 1u) == 0u) return a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
        const uint b = x * q4_fq2_k1[t & 3u];
        return b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    }
    const uint t = (rn << 2) | s;
    uint x = q4_fq2_win_gen(tile, wc, (t + 1u) * ks);
    if (code == 9u || code == 13u) x &= 0x00FFFFFFu;
    const uint a = x * q4_fq2_k0[s];
    uint c = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    if (code != 5u && code != 8u && code != 9u) {
        const uint b = x * q4_fq2_k1[s];
        c += (code == 14u) ? (b - 15u * ((b >> 4) & 0x0F0F0F0Fu)) : (b & 0x0F0F0F0Fu);
    }
    const uint fb = q4_fq2_fb[code];
    if (fb == 0u) return c;
    TilePtr fine = tile + wc;
    uint fv = 0u;
    if (fb == 1u) fv = (fine[t >> 3] >> (t & 7u)) & 0x01010101u;
    else if (fb == 2u) fv = (fine[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    else if (fb == 4u) fv = (fine[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    else fv = q4_fq2_fine3(fine, t);
    return q4_fq2_sc[code] * c + q4_fq2_dl[code] * fv;
}

template <typename TilePtr, typename R>
inline void q4_fq2_decode_nax_gen(TilePtr t0, uint code, uint words, uint hy, uint s, thread R& right) {
    TilePtr t1 = t0 + words;
    const half4 cen = half4(half(q4_fq2_centre[code]));
    q4_fq2_store_r4(right, 0,  q4_fq2_step_gen(t0, code, hy, s), cen);
    q4_fq2_store_r4(right, 4,  q4_fq2_step_gen(t0, code, hy + 8u, s), cen);
    q4_fq2_store_r4(right, 8,  q4_fq2_step_gen(t1, code, hy, s), cen);
    q4_fq2_store_r4(right, 12, q4_fq2_step_gen(t1, code, hy + 8u, s), cen);
}

// Software-pipelined 128-bit uint4 coalesced K-loop into NAX 16x32x16 acc (device or TG XPtr).
template <uint CODE, bool HAS_HI, typename XPtr, typename Op, typename L, typename R, typename Acc>
inline void q4_fq2_vec_kloop(
    const device uint* r0, XPtr x0, XPtr x1, uint steps, uint hy, uint s, bool live0, bool live1,
    ushort lane, threadgroup uint* st, thread Op& op, thread L& left, thread R& right, thread Acc& acc
) {
    constexpr uint PAIR_W = 2u * q4_fq2_code_w<CODE>();
    constexpr uint VEC1 = PAIR_W >> 2u;
    const Q4Fq2V4Addr ad = q4_fq2_make_addr<q4_fq2_code_wc<CODE>(), q4_fq2_code_ks<CODE>()>(hy, s);
    if constexpr (CODE == 15u) {
        for (uint step = 0u; step < steps; ++step) {
            const half4 lx0 = live0 ? q4_fq2_load_h4(x0) : half4(half(0.0h));
            x0 += 16u;
            if constexpr (HAS_HI) {
                const half4 lx1 = live1 ? q4_fq2_load_h4(x1) : half4(half(0.0h));
                x1 += 16u;
                left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
            }
            q4_fq2_decode_nax_fast<15u>(r0, hy, s, ad, right);
            r0 += PAIR_W;
            left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
            op.run(left, right, acc);
        }
        return;
    }
    if constexpr (PAIR_W <= 64u) {
        constexpr uint VEC2 = PAIR_W >> 1u;
        const uint pairs = steps & ~1u;
        if (pairs > 0u) {
            uint4 reg = (VEC2 == 32u || uint(lane) < VEC2) ? reinterpret_cast<const device uint4*>(r0)[lane] : uint4(0u);
            r0 += 2u * PAIR_W;
            for (uint step = 0u; step < pairs; step += 2u) {
                if (VEC2 == 32u || uint(lane) < VEC2) reinterpret_cast<threadgroup uint4*>(st)[lane] = reg;
                if (step + 2u < pairs) {
                    if (VEC2 == 32u || uint(lane) < VEC2) reg = reinterpret_cast<const device uint4*>(r0)[lane];
                    r0 += 2u * PAIR_W;
                }
                const half4 lx0 = live0 ? q4_fq2_load_h4(x0) : half4(half(0.0h));
                const half4 lx1 = live0 ? q4_fq2_load_h4(x0 + 16u) : half4(half(0.0h));
                x0 += 32u;
                half4 hx0 = half4(half(0.0h)), hx1 = half4(half(0.0h));
                if constexpr (HAS_HI) {
                    hx0 = live1 ? q4_fq2_load_h4(x1) : half4(half(0.0h));
                    hx1 = live1 ? q4_fq2_load_h4(x1 + 16u) : half4(half(0.0h));
                    x1 += 32u;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                q4_fq2_decode_nax_fast<CODE>(st, hy, s, ad, right);
                left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
                if constexpr (HAS_HI) { left[4] = hx0[0]; left[5] = hx0[1]; left[6] = hx0[2]; left[7] = hx0[3]; }
                op.run(left, right, acc);
                q4_fq2_decode_nax_fast<CODE>(st + PAIR_W, hy, s, ad, right);
                left[0] = lx1[0]; left[1] = lx1[1]; left[2] = lx1[2]; left[3] = lx1[3];
                if constexpr (HAS_HI) { left[4] = hx1[0]; left[5] = hx1[1]; left[6] = hx1[2]; left[7] = hx1[3]; }
                op.run(left, right, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if ((steps & 1u) != 0u) {
            if (uint(lane) < VEC1) reinterpret_cast<threadgroup uint4*>(st)[lane] = reinterpret_cast<const device uint4*>(r0)[lane];
            const half4 lx0 = live0 ? q4_fq2_load_h4(x0) : half4(half(0.0h));
            if constexpr (HAS_HI) {
                const half4 hx0 = live1 ? q4_fq2_load_h4(x1) : half4(half(0.0h));
                left[4] = hx0[0]; left[5] = hx0[1]; left[6] = hx0[2]; left[7] = hx0[3];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            q4_fq2_decode_nax_fast<CODE>(st, hy, s, ad, right);
            left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
            op.run(left, right, acc);
        }
        return;
    }
    if (steps == 0u) return;
    uint4 reg = (VEC1 == 32u || uint(lane) < VEC1) ? reinterpret_cast<const device uint4*>(r0)[lane] : uint4(0u);
    r0 += PAIR_W;
    for (uint step = 0u; step < steps; ++step) {
        if (VEC1 == 32u || uint(lane) < VEC1) reinterpret_cast<threadgroup uint4*>(st)[lane] = reg;
        if (step + 1u < steps) {
            if (VEC1 == 32u || uint(lane) < VEC1) reg = reinterpret_cast<const device uint4*>(r0)[lane];
            r0 += PAIR_W;
        }
        const half4 lx0 = live0 ? q4_fq2_load_h4(x0) : half4(half(0.0h));
        x0 += 16u;
        if constexpr (HAS_HI) {
            const half4 hx0 = live1 ? q4_fq2_load_h4(x1) : half4(half(0.0h));
            x1 += 16u;
            left[4] = hx0[0]; left[5] = hx0[1]; left[6] = hx0[2]; left[7] = hx0[3];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        q4_fq2_decode_nax_fast<CODE>(st, hy, s, ad, right);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        op.run(left, right, acc);
        if (step + 1u < steps) simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <bool HAS_HI, typename XPtr, typename Op, typename L, typename R, typename Acc>
inline void q4_fq2_vec_kloop_dispatch(
    uint code, uint words, const device uint* r0, XPtr x0, XPtr x1, uint steps,
    uint hy, uint s, bool live0, bool live1, ushort lane, threadgroup uint* st,
    thread Op& op, thread L& left, thread R& right, thread Acc& acc
) {
    switch (code) {
        case 6u:  q4_fq2_vec_kloop<6u,  HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, lane, st, op, left, right, acc); break;
        case 7u:  q4_fq2_vec_kloop<7u,  HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, lane, st, op, left, right, acc); break;
        case 8u:  q4_fq2_vec_kloop<8u,  HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, lane, st, op, left, right, acc); break;
        case 9u:  q4_fq2_vec_kloop<9u,  HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, lane, st, op, left, right, acc); break;
        case 10u: q4_fq2_vec_kloop<10u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, lane, st, op, left, right, acc); break;
        case 12u: q4_fq2_vec_kloop<12u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, lane, st, op, left, right, acc); break;
        case 14u: q4_fq2_vec_kloop<14u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, lane, st, op, left, right, acc); break;
        case 15u: q4_fq2_vec_kloop<15u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, lane, st, op, left, right, acc); break;
        default: {
            const uint pair_w = 2u * words;
            for (uint step = 0u; step < steps; ++step) {
                for (uint j = uint(lane); j < pair_w; j += 32u) st[j] = r0[j];
                const half4 lx0 = live0 ? q4_fq2_load_h4(x0) : half4(half(0.0h));
                x0 += 16u;
                if constexpr (HAS_HI) {
                    const half4 hx0 = live1 ? q4_fq2_load_h4(x1) : half4(half(0.0h));
                    x1 += 16u;
                    left[4] = hx0[0]; left[5] = hx0[1]; left[6] = hx0[2]; left[7] = hx0[3];
                }
                r0 += pair_w;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                q4_fq2_decode_nax_gen(st, code, words, hy, s, right);
                left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
                op.run(left, right, acc);
                if (step + 1u < steps) simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            break;
        }
    }
}
#endif
