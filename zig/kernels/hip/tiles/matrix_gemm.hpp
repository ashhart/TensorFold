#pragma once

// gfx11 WMMA prefill GEMM (BF16, m >= 16): codes are exact in BF16, so WMMA sums match the dot2 chain bit for bit.

#include "common/wmma.hpp"
#include "tiles/epilogue.hpp"
#include "tiles/gemm.hpp"
#include "tiles/plan.hpp"

namespace tf {
namespace rocm {

#if TF_DEVICE_WMMA_GFX11
__device__ __forceinline__ void wmma_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ uint32_t wmma_cvt_u8(uint32_t v, int b) {
    uint32_t r;
    switch (b) {
        case 0: asm("v_cvt_f32_ubyte0 %0, %1" : "=v"(r) : "v"(v)); break;
        case 1: asm("v_cvt_f32_ubyte1 %0, %1" : "=v"(r) : "v"(v)); break;
        case 2: asm("v_cvt_f32_ubyte2 %0, %1" : "=v"(r) : "v"(v)); break;
        default: asm("v_cvt_f32_ubyte3 %0, %1" : "=v"(r) : "v"(v)); break;
    }
    return r;
}

__device__ __forceinline__ uint32_t wmma_pack_bf16(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}

// Decode one 32-code chunk into 16 in-order BF16 pairs (4 x u32x4), bit-equal to Dec::pair<T>.
template <class Dec, class T>
__device__ __forceinline__ void wmma_decode_chunk(const uint32_t (&w)[Dec::kWords], u32x4* dst) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        uint32_t d[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            d[h] = __builtin_bit_cast(uint32_t, Dec::template pair<T>(w, v * 8 + h * 2));
        }
        dst[v] = u32x4{d[0], d[1], d[2], d[3]};
    }
}
#endif

// Dec reads the words and group terms, Act the rows of x, T (a matrix-core Dot) multiplies and Epi stores.
// SKEW cuts LDS for three RDNA3.5 blocks/WGP; PAIR_ROWS visits paired row bands; SLIM splits each 32x64 tile over two waves without splitting K sums.
template <class Dec, class Act, class T, class Epi, bool SKEW = false, bool PAIR_ROWS = false, bool SLIM = false>
__device__ __forceinline__ void wmma_gemm_tile(typename Dec::Args& a) {
#if TF_DEVICE_WMMA_GFX11
    if (!Dec::take_item(a, blockIdx.z)) return;
    int bx, by;
    if constexpr (SLIM) {
        bx = blockIdx.x;
        by = blockIdx.y;
    } else if constexpr (PAIR_ROWS) {
        // Visit the two row tiles sharing a weight panel together. A final odd row keeps its own columns.
        const int row = blockIdx.y & ~1;
        const int pos = (blockIdx.y & 1) * gridDim.x + blockIdx.x;
        const bool pair = row + 1 < static_cast<int>(gridDim.y);
        by = row + (pair ? (pos & 1) : 0);
        bx = pair ? pos >> 1 : pos;
    } else {
        band_tile(bx, by);
    }
    const int m0 = by * kGemmM;
    const int n0 = bx * kGemmN;
    if (m0 >= a.m || n0 >= a.n) return;
    // Rows padded to 20 words, or with SKEW unpadded, a pair 16 bytes on in 8-row groups: 8 readers on 8 bank groups.
    constexpr int kLdw = SKEW ? kGemmK / 2 : kGemmLd / 2;
    constexpr int kGroupW = SKEW ? 8 * kLdw + 12 : 8 * kLdw;
    constexpr int kLdw64 = 36;  // 64 BF16 + 8-half pad (144 B): 16B-aligned, bank-conflict-free for 128-bit LDS ops
    auto rowat = [](int r) { return SKEW ? (r >> 3) * kGroupW + (r & 7) * kLdw + (((r >> 1) & 3) << 2) : r * kLdw; };
    union Shared {
        struct {
            alignas(16) uint32_t xs[2][kGemmM / 8 * kGroupW];
            alignas(16) uint32_t ws[2][kGemmN / 8 * kGroupW];
            float sx[2][kGemmM];
            float sc[3][kGemmN];
            float bi[3][kGemmN];
        } k32;
        struct {
            alignas(16) uint32_t xs[kGemmM * kLdw64];
            alignas(16) uint32_t ws[kGemmN * kLdw64];
            float sx[kGemmM];
            float sc[kGemmN];
            float bi[kGemmN];
        } k64;
    };
    __shared__ Shared sh;

    const int tid = threadIdx.x;
    const int words_row = Dec::template row_words<int>(a);
    const int groups = a.k / a.group;
    const int rows_left = a.m - m0;
    const int line = tid & (kGemmN - 1);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int wm = wave & 3;
    const int wn = wave >> 2;
    const int rl = lane & 15;
    const int rh = lane >> 4;
    const bool live0 = wm * 32 < rows_left;
    const bool live1 = wm * 32 + 16 < rows_left;

    // Single-group K=64 fast path (group == 64): one 64-code group per iteration, register-prefetched, LDS-only sync.
    if (SLIM || a.group == 64) {
        constexpr int kNT = SLIM ? 2 : 4;
        const bool is_w = (tid >= 128);
        const bool wlive = wn * (16 * kNT) < a.n - n0;
        const int row_s = m0 + line < a.m ? m0 + line : 0;
        const int col_s = n0 + line < a.n ? n0 + line : a.n - 1;
        const u32x4* xsrc = reinterpret_cast<const u32x4*>(Act::row(a, row_s));
        const uint32_t* wsrc = Dec::words(a) + static_cast<long long>(col_s) * words_row;
        const long long sb = static_cast<long long>(col_s) * groups;
        constexpr bool kCoalW8 = (Dec::kBits == 8 && !std::is_same_v<typename T::elem, __half>);
        constexpr bool kCoalW4 = (Dec::kBits == 4 && !std::is_same_v<typename T::elem, __half>);

        // X-waves only touch pf.x and W-waves only touch pf.wt, so overlay them to stay <= 240 VGPRs (3 WGs/WGP).
        union {
            u32x4 x[8];
            struct {
                uint32_t w[2][Dec::kWords];
                typename Dec::Term term;
            } wt;
            struct {
                u32x4 w[kCoalW8 ? 4 : 2];
                typename Dec::Term term;
            } wc;
        } pf;

        // Only the original eight waves stage the tile. All waves meet both barriers and compute.
        auto fetch64 = [&](int g) {
            if constexpr (SLIM) {
                if (tid >= 256) return;
            }
            if (!is_w) {
#pragma unroll
                for (int v = 0; v < 8; ++v) pf.x[v] = xsrc[g * 8 + v];
            } else if constexpr (kCoalW8) {
                // 4 consecutive lanes load one column's 64 bytes (4 x 16B) contiguously across 4 passes of 32 columns.
                const int w_col4 = line & 3;
                const int w_c0 = line >> 2;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int c = n0 + w_c0 + p * 32;
                    const int cs = c < a.n ? c : a.n - 1;
                    const u32x4* wp = reinterpret_cast<const u32x4*>(Dec::words(a) + static_cast<long long>(cs) * words_row);
                    pf.wc.w[p] = wp[g * 4 + w_col4];
                }
                pf.wc.term = Dec::term(a, sb + g);
            } else if constexpr (kCoalW4) {
                // 2 consecutive lanes load one column's 32 bytes (2 x 16B) contiguously across 2 passes of 64 columns.
                const int w_col2 = line & 1;
                const int w_c0 = line >> 1;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int c = n0 + w_c0 + p * 64;
                    const int cs = c < a.n ? c : a.n - 1;
                    const u32x4* wp = reinterpret_cast<const u32x4*>(Dec::words(a) + static_cast<long long>(cs) * words_row);
                    pf.wc.w[p] = wp[g * 2 + w_col2];
                }
                pf.wc.term = Dec::term(a, sb + g);
            } else {
                Dec::template load<true>(wsrc + (2 * g + 0) * Dec::kWords, pf.wt.w[0]);
                Dec::template load<true>(wsrc + (2 * g + 1) * Dec::kWords, pf.wt.w[1]);
                pf.wt.term = Dec::term(a, sb + g);
            }
        };

        auto stash64 = [&]() {
            if constexpr (SLIM) {
                if (tid >= 256) return;
            }
            if (!is_w) {
                u32x4* xdst = reinterpret_cast<u32x4*>(sh.k64.xs + line * kLdw64);
                float run = 0.f;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    xdst[v] = pf.x[v];
                    const uint32_t q[4] = {pf.x[v].x, pf.x[v].y, pf.x[v].z, pf.x[v].w};
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const typename T::pair p = __builtin_bit_cast(typename T::pair, q[h]);
                        run += T::lo(p);
                        run += T::hi(p);
                    }
                }
                sh.k64.sx[line] = run;
            } else if constexpr (kCoalW8) {
                const int w_col4 = line & 3;
                const int w_c0 = line >> 2;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const uint32_t w0 = pf.wc.w[p].x, w1 = pf.wc.w[p].y, w2 = pf.wc.w[p].z, w3 = pf.wc.w[p].w;
                    u32x4* wdst = reinterpret_cast<u32x4*>(sh.k64.ws + (w_c0 + p * 32) * kLdw64);
                    wdst[w_col4 * 2 + 0] = u32x4{
                        wmma_pack_bf16(wmma_cvt_u8(w0, 0), wmma_cvt_u8(w0, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(w0, 2), wmma_cvt_u8(w0, 3)),
                        wmma_pack_bf16(wmma_cvt_u8(w1, 0), wmma_cvt_u8(w1, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(w1, 2), wmma_cvt_u8(w1, 3)),
                    };
                    wdst[w_col4 * 2 + 1] = u32x4{
                        wmma_pack_bf16(wmma_cvt_u8(w2, 0), wmma_cvt_u8(w2, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(w2, 2), wmma_cvt_u8(w2, 3)),
                        wmma_pack_bf16(wmma_cvt_u8(w3, 0), wmma_cvt_u8(w3, 1)),
                        wmma_pack_bf16(wmma_cvt_u8(w3, 2), wmma_cvt_u8(w3, 3)),
                    };
                }
                sh.k64.sc[line] = Dec::scale_value(a, pf.wc.term);
                sh.k64.bi[line] = Dec::bias_value(a, pf.wc.term);
            } else if constexpr (kCoalW4) {
                const int w_col2 = line & 1;
                const int w_c0 = line >> 1;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t words[4] = {pf.wc.w[p].x, pf.wc.w[p].y, pf.wc.w[p].z, pf.wc.w[p].w};
                    u32x4* wdst = reinterpret_cast<u32x4*>(sh.k64.ws + (w_c0 + p * 64) * kLdw64);
#pragma unroll
                    for (int wd = 0; wd < 4; ++wd) {
                        const uint32_t e = words[wd] & 0x0F0F0F0Fu;
                        const uint32_t o = (words[wd] >> 4) & 0x0F0F0F0Fu;
                        wdst[w_col2 * 4 + wd] = u32x4{
                            wmma_pack_bf16(wmma_cvt_u8(e, 0), wmma_cvt_u8(o, 0)),
                            wmma_pack_bf16(wmma_cvt_u8(e, 1), wmma_cvt_u8(o, 1)),
                            wmma_pack_bf16(wmma_cvt_u8(e, 2), wmma_cvt_u8(o, 2)),
                            wmma_pack_bf16(wmma_cvt_u8(e, 3), wmma_cvt_u8(o, 3)),
                        };
                    }
                }
                sh.k64.sc[line] = Dec::scale_value(a, pf.wc.term);
                sh.k64.bi[line] = Dec::bias_value(a, pf.wc.term);
            } else {
                u32x4* wdst = reinterpret_cast<u32x4*>(sh.k64.ws + line * kLdw64);
                wmma_decode_chunk<Dec, T>(pf.wt.w[0], wdst);
                wmma_decode_chunk<Dec, T>(pf.wt.w[1], wdst + 4);
                sh.k64.sc[line] = Dec::scale_value(a, pf.wt.term);
                sh.k64.bi[line] = Dec::bias_value(a, pf.wt.term);
            }
        };

        const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 acc[2][kNT];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) acc[mt][nt] = zero;

        fetch64(0);
        for (int g = 0; g < groups; ++g) {
            stash64();
            wmma_lds_sync();
            if (g + 1 < groups) fetch64(g + 1);
            if (live0 && wlive) {
                f32x8 d[2][kNT];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) d[mt][nt] = zero;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    bf16x16 bf[kNT];
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        bf[nt] = frag16(sh.k64.ws + (wn * (16 * kNT) + nt * 16 + rl) * kLdw64 + t * 8);
                    }
                    const bf16x16 a0 = frag16(sh.k64.xs + (wm * 32 + rl) * kLdw64 + t * 8);
                    const bf16x16 a1 = frag16(sh.k64.xs + (wm * 32 + 16 + rl) * kLdw64 + t * 8);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) d[0][nt] = T::mma(a0, bf[nt], d[0][nt]);
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) d[1][nt] = T::mma(a1, bf[nt], d[1][nt]);
                }
                float sc[kNT], bi[kNT];
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    sc[nt] = sh.k64.sc[wn * (16 * kNT) + nt * 16 + rl];
                    bi[nt] = sh.k64.bi[wn * (16 * kNT) + nt * 16 + rl];
                }
                float sx[2][8];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) sx[mt][i] = sh.k64.sx[wm * 32 + mt * 16 + 2 * i + rh];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[mt][nt][i] = Dec::fold_scale(acc[mt][nt][i], d[mt][nt][i], sc[nt]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[mt][nt][i] = Dec::fold_bias(acc[mt][nt][i], sx[mt][i], bi[nt]);
            }
            wmma_lds_sync();
        }
        if constexpr (PAIR_ROWS) {
            static_assert(std::is_same_v<Epi, GemmOut<T>>);
            // Resolve a routed row once for all four stores. The output type is uniform across the grid.
            auto store = [&](auto* dst) {
                using Out = std::remove_pointer_t<decltype(dst)>;
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = m0 + wm * 32 + mt * 16 + 2 * i + rh;
                        if (row >= a.m) continue;
                        Out* target = dst + out_row(a, row) * a.n;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int col = n0 + wn * 64 + nt * 16 + rl;
                            if (col >= a.n) continue;
                            if constexpr (std::is_same_v<Out, float>) target[col] = acc[mt][nt][i];
                            else target[col] = narrow<T>(acc[mt][nt][i]);
                        }
                    }
                }
            };
            if (a.out16) store(reinterpret_cast<typename T::elem*>(a.out16));
            else store(a.out);
            return;
        }
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m0 + wm * 32 + mt * 16 + 2 * i + rh;
                if (row >= a.m) continue;
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const int col = n0 + wn * (16 * kNT) + nt * 16 + rl;
                    if (col < a.n) Epi::store(a, row, col, acc[mt][nt][i]);
                }
            }
        }
        return;
    }

    auto& xs = sh.k32.xs;
    auto& ws = sh.k32.ws;
    auto& sx = sh.k32.sx;
    auto& sc = sh.k32.sc;
    auto& bi = sh.k32.bi;

    const int stages = a.k / kGemmK;
    const int per = a.group / kGemmK;
    const int per_log2 = __builtin_ctz(per);  // groups are 32, 64 or 128 codes: one, two or four stages
    auto group_of = [&](int st) { return st >> per_log2; };
    auto group_start = [&](int st) { return (st & (per - 1)) == 0; };
    auto group_end = [&](int st) { return (st & (per - 1)) == per - 1; };
    const int side = __builtin_amdgcn_readfirstlane(tid >> 7);

    // Staging as in gemm_tile: half a column's codes and half a row of x a thread, two stages a fetch.
    const int col_s = n0 + line < a.n ? n0 + line : a.n - 1;
    const uint32_t* wsrc = Dec::words(a) + static_cast<long long>(col_s) * words_row;
    const int xrow = tid >> 1;
    const int xhalf = tid & 1;
    const bool xlive = wave * 16 < rows_left;
    const bool sums = side == 1 && (line & ~31) < rows_left;
    const int row_s = m0 + xrow < a.m ? m0 + xrow : 0;
    const typename Act::elem* xrow_ptr = Act::row(a, row_s);
    const u32x4* xsrc = reinterpret_cast<const u32x4*>(xrow_ptr);
    uint32_t wreg[2][Dec::kWords];
    u32x4 xreg[4];
    typename Dec::Term term[2];
    float run = 0.f;
    auto fetch = [&](int st0) {
        const int st1 = st0 + 1 < stages ? st0 + 1 : stages - 1;
        const int st = st0 < stages ? st0 : stages - 1;
        Dec::template load<true>(wsrc + st * Dec::kWords, wreg[0]);
        Dec::template load<true>(wsrc + st1 * Dec::kWords, wreg[1]);
        const int sx_ = xhalf ? st1 : st;
        if (xlive) {
#pragma unroll
            for (int v = 0; v < 4; ++v) xreg[v] = xsrc[sx_ * 4 + v];
        }
        const long long base = static_cast<long long>(col_s) * groups;
        term[0] = Dec::term(a, base + group_of(st));
        term[1] = Dec::term(a, base + group_of(st1));
    };
    auto stash = [&]<int J>(std::integral_constant<int, J>, int st, int buf) {
        u32x4* dst = reinterpret_cast<u32x4*>(ws[buf] + rowat(line) + side * 8);
        auto decode = [&]<int S>(std::integral_constant<int, S>) {
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                uint32_t d[4];
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int t = S * 16 + v * 8 + h * 2;
                    d[h] = __builtin_bit_cast(uint32_t, Dec::template pair<T>(wreg[J], t));
                }
                dst[v] = u32x4{d[0], d[1], d[2], d[3]};
            }
        };
        if (side == 0) decode(std::integral_constant<int, 0>{}); else decode(std::integral_constant<int, 1>{});
        if (xhalf == J && xlive) {
            u32x4* xdst = reinterpret_cast<u32x4*>(xs[buf] + rowat(xrow));
#pragma unroll
            for (int v = 0; v < 4; ++v) xdst[v] = xreg[v];
        }
        if (side == 0 && group_end(st)) {
            sc[group_of(st) % 3][line] = Dec::scale_value(a, term[J]);
            bi[group_of(st) % 3][line] = Dec::bias_value(a, term[J]);
        }
    };
    auto sumx = [&](int st, int buf) {
        if (group_start(st)) run = 0.f;
        const u32x4* src = reinterpret_cast<const u32x4*>(xs[buf] + rowat(line));
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const u32x4 u = src[v];
            const uint32_t q[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const typename T::pair p = __builtin_bit_cast(typename T::pair, q[h]);
                run += T::lo(p);
                run += T::hi(p);
            }
        }
        if (group_end(st)) sx[group_of(st) & 1][line] = run;
    };

    // Wave (wm, wn) owns rows 32 wm.., columns 64 wn.. (2 x 4 tiles); a lane: column lane % 16, rows 2 i + lane / 16.
    f32x8 acc[2][4];
    f32x8 d[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt] = f32x8{0, 0, 0, 0, 0, 0, 0, 0};
            d[mt][nt] = acc[mt][nt];
        }
    }
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    auto apply_bias = [&](int slot, int g) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (mt == 1 && !live1) continue;
            float s_x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s_x[i] = sx[g][wm * 32 + mt * 16 + 2 * i + rh];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float bias = bi[slot][wn * 64 + nt * 16 + rl];
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = Dec::fold_bias(acc[mt][nt][i], s_x[i], bias);
            }
        }
    };
    fetch(0);
    stash(std::integral_constant<int, 0>{}, 0, 0);
    __syncthreads();
    auto step = [&]<int P>(std::integral_constant<int, P>, int s) {
        constexpr int cur = P;
        if (live0 && s > 0 && group_end(s - 1)) apply_bias(group_of(s - 1) % 3, group_of(s - 1) & 1);
        if constexpr (P == 1) fetch(s + 1);
        if (live0) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                bf16x16 bf[4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) bf[nt] = frag16(ws[cur] + (wn * 8 + nt * 2) * kGroupW + rowat(rl) + t * 8);
                // A group's first product starts from zero on a uniform branch, not a select per accumulator.
                const bool first = t == 0 && group_start(s);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (mt == 1 && !live1) continue;
                    const bf16x16 af = frag16(xs[cur] + (wm * 4 + mt * 2) * kGroupW + rowat(rl) + t * 8);
                    if (first) {
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) d[mt][nt] = T::mma(af, bf[nt], zero);
                    } else {
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) d[mt][nt] = T::mma(af, bf[nt], d[mt][nt]);
                    }
                }
            }
            if (group_end(s)) {
                const int g = group_of(s) % 3;
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (mt == 1 && !live1) continue;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float scale = sc[g][wn * 64 + nt * 16 + rl];
#pragma unroll
                        for (int i = 0; i < 8; ++i) acc[mt][nt][i] = Dec::fold_scale(acc[mt][nt][i], d[mt][nt][i], scale);
                    }
                }
            }
        }
        if (sums) sumx(s, cur);
        stash(std::integral_constant<int, P ^ 1>{}, s + 1, cur ^ 1);
        __syncthreads();
    };
    for (int s = 0; s < stages; s += 2) {
        step(std::integral_constant<int, 0>{}, s);
        if (s + 1 < stages) step(std::integral_constant<int, 1>{}, s + 1);
    }
    if (live0 && group_end(stages - 1)) apply_bias(group_of(stages - 1) % 3, group_of(stages - 1) & 1);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = m0 + wm * 32 + mt * 16 + 2 * i + rh;
            if (row >= a.m) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = n0 + wn * 64 + nt * 16 + rl;
                if (col < a.n) Epi::store(a, row, col, acc[mt][nt][i]);
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace rocm
}  // namespace tf
