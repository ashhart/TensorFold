#pragma once

// gfx12 WMMA indexer top-K selection over fp16 u16 order keys: 16 KiB LDS (8 w/SIMD), 8x-vectorized u32x4 loads, 256-bin 4-way bank-replicated histogram, exact WMMA tie-break on cut16, optional compact block-id output.

#include "idx_topk_wmma12.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12

// Load 8 consecutive fp16 order keys starting at `b0` using a single 128-bit load when aligned and in bounds.
__device__ __forceinline__ tf_fn_u32x4 fn_idx_load8_u16(const uint16_t* row, int nb, int b0) {
    if (b0 + 7 < nb) return *fn_gl<tf_fn_u32x4>(row + b0);
    if (b0 >= nb) return tf_fn_u32x4{0u, 0u, 0u, 0u};
    uint16_t tmp[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
#pragma unroll
    for (int c = 0; c < 8; ++c)
        if (b0 + c < nb) tmp[c] = row[b0 + c];
    return *reinterpret_cast<const tf_fn_u32x4*>(tmp);
}

__device__ __forceinline__ void fn_idx_store_id(int* rk, int pos, int bid, int ratio, int compact) {
    if (compact == 2) {
        reinterpret_cast<uint16_t*>(rk)[pos] = static_cast<uint16_t>(bid);
    } else if (compact == 1) {
        rk[pos] = bid;
    } else if (ratio == 4) {
        *reinterpret_cast<int4*>(rk + 4 * pos) = make_int4(4 * bid, 4 * bid + 1, 4 * bid + 2, 4 * bid + 3);
    } else {
        for (int j = 0; j < ratio; ++j) rk[pos * ratio + j] = bid * ratio + j;
    }
}

// Streaming exact FP32 WMMA fallback for rows with >128 ties at cut16, >768 collected items, or nb > 131072.
template <int kKind>
__device__ void fn_idx_select_exact_stream(const uint16_t* row, const void* q, const uint16_t* pooled, int r, int nb,
                                           int top, int ratio, int compact, int q_is_16, uint32_t cut16, int lane,
                                           uint32_t* hist, int* rk) {
    const uint32_t low = (1u << lane) - 1u;
    int n_gt = 0, n_eq = 0;
    for (int g = 0; g < nb; g += 256) {
        const int b0 = g + 8 * lane;
        const tf_fn_u32x4 kv = fn_idx_load8_u16(row, nb, b0);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t w = kv[c];
            const bool ok0 = b0 + 2 * c < nb, ok1 = b0 + 2 * c + 1 < nb;
            const uint32_t v0 = w & 0xffffu, v1 = w >> 16;
            n_gt += __popc(static_cast<uint32_t>(__ballot(ok0 && v0 > cut16)));
            n_gt += __popc(static_cast<uint32_t>(__ballot(ok1 && v1 > cut16)));
            n_eq += __popc(static_cast<uint32_t>(__ballot(ok0 && v0 == cut16)));
            n_eq += __popc(static_cast<uint32_t>(__ballot(ok1 && v1 == cut16)));
        }
    }
    const int need_eq = top - n_gt;

    // Fast exact emit when cut16 == 0 (all 0 keys have identical fn_idx_order == 0x80000000) or no tie-break needed.
    if (cut16 == 0u || need_eq <= 0 || need_eq >= n_eq) {
        int out = 0, taken = 0;
        for (int g = 0; g < nb; g += 32) {
            const int b = g + lane;
            const bool ok = b < nb;
            const uint32_t v = ok ? row[b] : 0u;
            const bool gt = ok && v > cut16;
            const bool eq = ok && v == cut16;
            const uint32_t me = static_cast<uint32_t>(__ballot(eq));
            const bool keep = gt || (eq && (taken + __popc(me & low) < need_eq));
            taken += __popc(me);
            const uint32_t mk = static_cast<uint32_t>(__ballot(keep));
            const int pos = out + __popc(mk & low);
            if (keep && pos < top) fn_idx_store_id(rk, pos, b, ratio, compact);
            out += __popc(mk);
        }
        return;
    }

    // 4-level 256-bin radix search over exact 32-bit WMMA keys of blocks with row[b] == cut16 (uses hist[0..255]). Reuse hist[256..287] for 16-block WMMA staging (16 bids + 16 keys = 32 u32s).
    int* st_b = reinterpret_cast<int*>(hist + 256);
    uint32_t* st_k = hist + 272;
    uint32_t prefix = 0u;
    int need = need_eq;
    for (int lv = 0; lv < 4; ++lv) {
        const int shift = 24 - 8 * lv;
        const int pshift = shift + 8;
        for (int i = lane; i < 256; i += 32) hist[i] = 0u;
        __builtin_amdgcn_wave_barrier();
        int batch = 0;
        auto flush_hist = [&]() __attribute__((always_inline)) {
            if (batch == 0) return;
            __builtin_amdgcn_wave_barrier();
            fn_idx_wmma_exact16<kKind>(q, pooled, r, q_is_16, st_b, batch, lane, st_k);
            __builtin_amdgcn_wave_barrier();
            if (lane < batch) {
                const uint32_t k32 = st_k[lane];
                if (lv == 0 || (k32 >> pshift) == prefix) atomicAdd(hist + ((k32 >> shift) & 0xffu), 1u);
            }
            __builtin_amdgcn_wave_barrier();
            batch = 0;
        };
        for (int g = 0; g < nb; g += 256) {
            const int b0 = g + 8 * lane;
            const tf_fn_u32x4 kv = fn_idx_load8_u16(row, nb, b0);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t v = (c & 1) ? (kv[c >> 1] >> 16) : (kv[c >> 1] & 0xffffu);
                const bool eq = (b0 + c < nb) && (v == cut16);
                uint32_t m = static_cast<uint32_t>(__ballot(eq));
                while (m != 0u) {
                    const int src = __ffs(m) - 1;
                    m &= m - 1u;
                    if (lane == src) st_b[batch] = b0 + c;
                    if (++batch == 16) flush_hist();
                }
            }
        }
        flush_hist();
        int acc = 0, above = 0;
        uint32_t bin = 0u;
        for (int base = 224; base >= 0; base -= 32) {
            const int bi = base + (31 - lane);
            const int c = static_cast<int>(hist[bi]);
            int pre = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int t = __shfl_up(pre, o, 32);
                if (lane >= o) pre += t;
            }
            const uint32_t hit = static_cast<uint32_t>(__ballot(acc + pre >= need));
            if (hit != 0u) {
                const int w = __ffs(hit) - 1;
                bin = static_cast<uint32_t>(base + (31 - w));
                above = acc + __shfl(pre - c, w, 32);
                break;
            }
            acc += __shfl(pre, 31, 32);
        }
        prefix = (prefix << 8) | bin;
        need -= above;
    }
    const uint32_t cut32 = prefix;
    const int ties32 = need;

    // Exact ascending emit pass: stream row[0..nb-1], resolving cut16 blocks in 16-block WMMA batches.
    int out = 0, taken32 = 0, batch = 0;
    int* pen_b = reinterpret_cast<int*>(hist + 288);
    uint8_t* pen_gt = reinterpret_cast<uint8_t*>(hist + 544);
    int pen_n = 0;
    auto flush_emit = [&]() __attribute__((always_inline)) {
        if (batch > 0) {
            __builtin_amdgcn_wave_barrier();
            fn_idx_wmma_exact16<kKind>(q, pooled, r, q_is_16, st_b, batch, lane, st_k);
        }
        __builtin_amdgcn_wave_barrier();
        int ei = 0;
        for (int i = 0; i < pen_n; i += 32) {
            const bool ok = (i + lane) < pen_n;
            const bool is_gt = ok && (pen_gt[i + lane] != 0u);
            const bool is_eq = ok && !is_gt;
            const uint32_t me = static_cast<uint32_t>(__ballot(is_eq));
            const int my_e = ei + __popc(me & low);
            ei += __popc(me);
            const uint32_t k32 = (is_eq && my_e < batch) ? st_k[my_e] : 0u;
            const bool tie = is_eq && (k32 == cut32);
            const uint32_t mt = static_cast<uint32_t>(__ballot(tie));
            const bool keep = is_gt || (is_eq && k32 > cut32) || (tie && (taken32 + __popc(mt & low) < ties32));
            taken32 += __popc(mt);
            const uint32_t mk = static_cast<uint32_t>(__ballot(keep));
            const int op = out + __popc(mk & low);
            if (keep && op < top) fn_idx_store_id(rk, op, pen_b[i + lane], ratio, compact);
            out += __popc(mk);
        }
        __builtin_amdgcn_wave_barrier();
        batch = 0;
        pen_n = 0;
    };

    for (int g = 0; g < nb; g += 32) {
        const int b = g + lane;
        const bool ok = b < nb;
        const uint32_t v = ok ? row[b] : 0u;
        const bool gt = ok && v > cut16;
        const bool eq = ok && v == cut16;
        uint32_t mh = static_cast<uint32_t>(__ballot(gt || eq));
        while (mh != 0u) {
            const int src = __ffs(mh) - 1;
            mh &= mh - 1u;
            const bool s_eq = __shfl(eq ? 1 : 0, src, 32) != 0;
            if (lane == src) {
                pen_b[pen_n] = b;
                pen_gt[pen_n] = s_eq ? 0u : 1u;
                if (s_eq) st_b[batch] = b;
            }
            ++pen_n;
            if (s_eq) ++batch;
            if (batch == 16 || pen_n >= 224) flush_emit();
        }
    }
    if (pen_n > 0) flush_emit();
}

// Grid: (ceil(rows / 4), 1, 1), Block: 128 threads (4 waves x 4 KiB = 16 KiB LDS -> 8 w/SIMD, 0 spills).
template <int kKind>
__device__ void fn_idx_keys_select_body(const uint16_t* __restrict__ scores, const void* __restrict__ q,
                                        const void* __restrict__ pooled, long long stride,
                                        const int* __restrict__ complete, const int* __restrict__ ends,
                                        int* __restrict__ keys, long long key_stride, int* __restrict__ count,
                                        int* __restrict__ sparse, int rows, int top, int ratio, int q_is_16,
                                        int compact) {
    constexpr int kWaves = 4, kBins = 256, kShift = 7, kRep = 4, kList = 768, kEqCap = 128;
    __shared__ __attribute__((aligned(16))) union {
        uint32_t hist[kBins * kRep];  // 1024 u32 = 4 KiB
        struct {
            uint32_t pack[kList];     // 3 KiB: (k16 << 17) | bid
            int eq_bids[kEqCap];      // 512 B
            uint32_t eq_keys[kEqCap]; // 512 B
        } st;
    } smem[kWaves];

    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int r = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * kWaves + wave;
    if (r >= rows) return;
    const int nb = __builtin_amdgcn_readfirstlane(complete[r]);
    const int en = __builtin_amdgcn_readfirstlane(ends[r]);
    if (nb <= top) {
        if (lane == 0) {
            count[r] = en;
            sparse[r] = 0;
        }
        return;
    }

    const uint16_t* row = scores + static_cast<long long>(r) * stride;
    const uint16_t* p16 = static_cast<const uint16_t*>(pooled);
    int* rk = keys + static_cast<long long>(r) * key_stride;
    uint32_t* hist = smem[wave].hist;
    const uint32_t low = (1u << lane) - 1u;
    const uint32_t rep_id = static_cast<uint32_t>(lane & (kRep - 1));

    // Pass 1: 256-bin 4-way bank-replicated histogram on (key16 >> 7) using 8x vectorized u32x4 loads.
    for (int b = lane; b < kBins * kRep; b += 32) hist[b] = 0u;
    __builtin_amdgcn_wave_barrier();
    for (int g = 0; g < nb; g += 256) {
        const int b0 = g + 8 * lane;
        const tf_fn_u32x4 kv = fn_idx_load8_u16(row, nb, b0);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t w = kv[c];
            if (b0 + 2 * c < nb) atomicAdd(hist + (((w & 0xffffu) >> kShift) * kRep + rep_id), 1u);
            if (b0 + 2 * c + 1 < nb) atomicAdd(hist + (((w >> 16) >> kShift) * kRep + rep_id), 1u);
        }
    }
    __builtin_amdgcn_wave_barrier();

    int above = 0, cnt = 0, acc = 0;
    uint32_t bin = 0u;
    for (int base = kBins - 32; base >= 0; base -= 32) {
        const int bi = base + (31 - lane);
        int c = 0;
#pragma unroll
        for (int rp = 0; rp < kRep; ++rp) c += static_cast<int>(hist[bi * kRep + rp]);
        int pre = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up(pre, o, 32);
            if (lane >= o) pre += t;
        }
        const uint32_t hit = static_cast<uint32_t>(__ballot(acc + pre >= top));
        if (hit != 0u) {
            const int w = __ffs(hit) - 1;
            bin = static_cast<uint32_t>(base + (31 - w));
            cnt = __shfl(c, w, 32);
            above = acc + __shfl(pre - c, w, 32);
            break;
        }
        acc += __shfl(pre, 31, 32);
    }

    const uint32_t cut_bin_lo = bin << kShift;
    const uint32_t cut_bin_hi = cut_bin_lo + ((1u << kShift) - 1u);
    uint32_t cut16 = cut_bin_lo;
    bool refined = false;
    int sub_tot = above + cnt;

    // If coarse bin pushes above+cnt > kList (or nb > 131072), refine exact cut16 with a 128-bin 8-way sub-histogram.
    if (sub_tot > kList || nb > 131072) {
        refined = true;
        constexpr int kSub = 1 << kShift;
        constexpr int kSubRep = 1024 / kSub;
        const uint32_t sr_id = static_cast<uint32_t>(lane & (kSubRep - 1));
        for (int i = lane; i < kSub * kSubRep; i += 32) hist[i] = 0u;
        __builtin_amdgcn_wave_barrier();
        for (int g = 0; g < nb; g += 256) {
            const int b0 = g + 8 * lane;
            const tf_fn_u32x4 kv = fn_idx_load8_u16(row, nb, b0);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t w = kv[c];
                const uint32_t v0 = w & 0xffffu, v1 = w >> 16;
                if (b0 + 2 * c < nb && v0 >= cut_bin_lo && v0 <= cut_bin_hi)
                    atomicAdd(hist + ((v0 - cut_bin_lo) * kSubRep + sr_id), 1u);
                if (b0 + 2 * c + 1 < nb && v1 >= cut_bin_lo && v1 <= cut_bin_hi)
                    atomicAdd(hist + ((v1 - cut_bin_lo) * kSubRep + sr_id), 1u);
            }
        }
        __builtin_amdgcn_wave_barrier();
        const int need = top - above;
        int sacc = 0, sabove = 0, scnt = 0;
        for (int base = kSub - 32; base >= 0; base -= 32) {
            const int si = base + (31 - lane);
            int c = 0;
#pragma unroll
            for (int rp = 0; rp < kSubRep; ++rp) c += static_cast<int>(hist[si * kSubRep + rp]);
            int pre = c;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int t = __shfl_up(pre, o, 32);
                if (lane >= o) pre += t;
            }
            const uint32_t hit = static_cast<uint32_t>(__ballot(sacc + pre >= need));
            if (hit != 0u) {
                const int w = __ffs(hit) - 1;
                cut16 = cut_bin_lo + static_cast<uint32_t>(base + (31 - w));
                scnt = __shfl(c, w, 32);
                sabove = sacc + __shfl(pre - c, w, 32);
                break;
            }
            sacc += __shfl(pre, 31, 32);
        }
        sub_tot = above + sabove + scnt;
    }
    __builtin_amdgcn_wave_barrier();

    if (nb > 131072 || sub_tot > kList) {
        fn_idx_select_exact_stream<kKind>(row, q, p16, r, nb, top, ratio, compact, q_is_16, cut16, lane, hist, rk);
    } else {
        // Fast path: collect all blocks with key16 >= cut16 into packed uint32 list[0..len-1].
        uint32_t* pk = smem[wave].st.pack;
        int len = 0;
        for (int g = 0; g < nb; g += 256) {
            const int b0 = g + 8 * lane;
            const tf_fn_u32x4 kv = fn_idx_load8_u16(row, nb, b0);
            uint32_t vals[8];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                vals[2 * c] = kv[c] & 0xffffu;
                vals[2 * c + 1] = kv[c] >> 16;
            }
            uint32_t hmask = 0u;
            int pos = len;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const bool h = (b0 + c < nb) && (vals[c] >= cut16);
                if (h) hmask |= (1u << c);
                const uint32_t m = static_cast<uint32_t>(__ballot(h));
                pos += __popc(m & low);
                len += __popc(m);
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (((hmask >> c) & 1u) != 0u) {
                    if (pos < kList) pk[pos] = (vals[c] << 17) | static_cast<uint32_t>(b0 + c);
                    ++pos;
                }
            }
        }
        len = min(len, kList);
        __builtin_amdgcn_wave_barrier();

        if (!refined) {
            auto cnt_ge16 = [&](uint32_t v) __attribute__((always_inline)) {
                int n = 0;
                for (int i = 0; i < len; i += 32)
                    n += __popc(static_cast<uint32_t>(__ballot((i + lane) < len && (pk[i + lane] >> 17) >= v)));
                return n;
            };
            for (int bit = kShift - 1; bit >= 0; --bit) {
                const uint32_t trial = cut16 | (1u << bit);
                if (cnt_ge16(trial) >= top) cut16 = trial;
            }
        }

        int* eq_b = smem[wave].st.eq_bids;
        uint32_t* eq_k = smem[wave].st.eq_keys;
        int n_gt = 0, n_eq = 0;
        for (int i = 0; i < len; i += 32) {
            const bool ok = (i + lane) < len;
            const uint32_t p = ok ? pk[i + lane] : 0u;
            const uint32_t v = p >> 17;
            const bool gt = ok && v > cut16;
            const bool eq = ok && v == cut16;
            n_gt += __popc(static_cast<uint32_t>(__ballot(gt)));
            const uint32_t me = static_cast<uint32_t>(__ballot(eq));
            const int ep = n_eq + __popc(me & low);
            if (eq && ep < kEqCap) eq_b[ep] = static_cast<int>(p & 0x1ffffu);
            n_eq += __popc(me);
        }
        const int need_eq = top - n_gt;
        if (cut16 > 0u && need_eq > 0 && need_eq < n_eq && n_eq > kEqCap) {
            __builtin_amdgcn_wave_barrier();
            fn_idx_select_exact_stream<kKind>(row, q, p16, r, nb, top, ratio, compact, q_is_16, cut16, lane, hist, rk);
        } else {
            uint32_t cut32 = 0u;
            int ties32 = need_eq;
            const bool do_wmma = (cut16 > 0u && need_eq > 0 && need_eq < n_eq);
            if (do_wmma) {
                for (int e0 = 0; e0 < n_eq; e0 += 16)
                    fn_idx_wmma_exact16<kKind>(q, p16, r, q_is_16, &eq_b[e0], min(16, n_eq - e0), lane, &eq_k[e0]);
                __builtin_amdgcn_wave_barrier();
                auto cnt_ge32 = [&](uint32_t v) __attribute__((always_inline)) {
                    int n = 0;
                    for (int i = 0; i < n_eq; i += 32)
                        n += __popc(static_cast<uint32_t>(__ballot((i + lane) < n_eq && eq_k[i + lane] >= v)));
                    return n;
                };
                for (int bit = 31; bit >= 0; --bit) {
                    const uint32_t trial = cut32 | (1u << bit);
                    if (cnt_ge32(trial) >= need_eq) cut32 = trial;
                }
                ties32 = need_eq - cnt_ge32(cut32 + 1u);
            }
            int out = 0, eq_idx = 0, taken = 0;
            for (int i = 0; i < len; i += 32) {
                const bool ok = (i + lane) < len;
                const uint32_t p = ok ? pk[i + lane] : 0u;
                const uint32_t v = p >> 17;
                const bool gt = ok && v > cut16;
                const bool eq = ok && v == cut16;
                const uint32_t me = static_cast<uint32_t>(__ballot(eq));
                const int my_ei = eq_idx + __popc(me & low);
                eq_idx += __popc(me);
                bool keep = gt;
                if (eq) {
                    if (need_eq >= n_eq) keep = true;
                    else if (do_wmma && eq_k[my_ei] > cut32) keep = true;
                }
                const bool is_tie = eq && (need_eq > 0 && need_eq < n_eq) && (!do_wmma || eq_k[my_ei] == cut32);
                const uint32_t mt = static_cast<uint32_t>(__ballot(is_tie));
                if (is_tie && taken + __popc(mt & low) < ties32) keep = true;
                taken += __popc(mt);
                const uint32_t mk = static_cast<uint32_t>(__ballot(keep));
                const int op = out + __popc(mk & low);
                if (keep && op < top) fn_idx_store_id(rk, op, static_cast<int>(p & 0x1ffffu), ratio, compact);
                out += __popc(mk);
            }
        }
    }

    const int tail0 = nb * ratio;
    const int tail_dst = (compact == 2) ? ((top + 1) >> 1) : (compact == 1 ? top : top * ratio);
    for (int k = tail0 + lane; k < en; k += 32) rk[tail_dst + k - tail0] = k;
    if (lane == 0) {
        count[r] = top * ratio + en - tail0;
        sparse[r] = 1;
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

extern "C" __global__ void __launch_bounds__(128, 8)
tf_fn_idx_keys_select_bf16(const uint16_t* __restrict__ scores, const void* __restrict__ q,
                           const void* __restrict__ pooled, long long stride, const int* __restrict__ complete,
                           const int* __restrict__ ends, int* __restrict__ keys, long long key_stride,
                           int* __restrict__ count, int* __restrict__ sparse, int rows, int top, int ratio,
                           int q_is_16, int compact) {
#if TF_DEVICE_WMMA_GFX12
    fn_idx_keys_select_body<2>(scores, q, pooled, stride, complete, ends, keys, key_stride, count, sparse, rows, top,
                               ratio, q_is_16, compact);
#else
    (void)scores; (void)q; (void)pooled; (void)stride; (void)complete; (void)ends; (void)keys; (void)key_stride;
    (void)count; (void)sparse; (void)rows; (void)top; (void)ratio; (void)q_is_16; (void)compact;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 8)
tf_fn_idx_keys_select_f16(const uint16_t* __restrict__ scores, const void* __restrict__ q,
                          const void* __restrict__ pooled, long long stride, const int* __restrict__ complete,
                          const int* __restrict__ ends, int* __restrict__ keys, long long key_stride,
                          int* __restrict__ count, int* __restrict__ sparse, int rows, int top, int ratio, int q_is_16,
                          int compact) {
#if TF_DEVICE_WMMA_GFX12
    fn_idx_keys_select_body<1>(scores, q, pooled, stride, complete, ends, keys, key_stride, count, sparse, rows, top,
                               ratio, q_is_16, compact);
#else
    (void)scores; (void)q; (void)pooled; (void)stride; (void)complete; (void)ends; (void)keys; (void)key_stride;
    (void)count; (void)sparse; (void)rows; (void)top; (void)ratio; (void)q_is_16; (void)compact;
    __builtin_trap();
#endif
}

}  // namespace
