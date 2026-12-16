// Thor (sm_110) QSA block selection for prompt rows: fn_qsa_select's lists (attention._select's), bit for bit, as a
// vectorized radix select with the row's keys in registers (I5-C: float4 coalesced loads, fire-and-forget SMEM
// histogram with zero-skip, non-negative 11+10+10 split, exact-zero & cand==1 early exits, 4-block warp prefix
// placement into SMEM, and 100%-coalesced int4 burst stores).
//
// A sparse row lists its TOP highest-scoring complete RATIO-key blocks in block order (score ties to lower block ids),
// then its unfinished tail. Supports both legacy full key IDs (idw > 0) and compact 512-block IDs (idw < 0,
// stride = -idw). One CTA a row; the launch picks (THREADS, KPT) from the widest row's block count
// (cuda_thor_select.zig), which changes no list.

#include <stdint.h>

namespace thor_sel {

constexpr unsigned FULL = 0xffffffffu;
constexpr int B0 = 11;  // 2048-bin top radix pass (8 KiB SMEM)
constexpr uint32_t ZERO_KEY = 0x80000000u;
constexpr uint32_t ZERO_KEY16 = 0x8000u;

// Worker C local L2 discard helper (zero shared-header edits; ptr MUST be 128B aligned).
__device__ __forceinline__ void v17c_l2_discard_128(const void* ptr) {
    asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(ptr) : "memory");
}

// fn_qsa_key: float order as unsigned order (negatives flipped, the sign bit set on the rest)
__device__ __forceinline__ uint32_t key_of(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Exact 16-bit order-preserving unsigned key for BF16 scores (identical sign/magnitude monotonic order to FP32).
__device__ __forceinline__ uint32_t key16_of(uint32_t b16) {
    return (b16 & 0x8000u) ? ((~b16) & 0xFFFFu) : (b16 | 0x8000u);
}

__device__ __forceinline__ uint32_t key16x2_of(uint32_t pair) {
    return key16_of(pair & 0xFFFFu) | (key16_of(pair >> 16) << 16);
}

// Generic (arbitrary signed float) step P's digit: 11 + 11 + 10 bits.
template <int P> struct Digit {
    static constexpr int B1 = (33 - B0) / 2, B2 = 32 - B0 - B1;
    static constexpr int BITS = P == 0 ? B0 : P == 1 ? B1 : B2;
    static constexpr int SHIFT = P == 0 ? 32 - B0 : P == 1 ? B2 : 0;
};

template <int KPT> struct MaskType { using type = uint32_t; };
template <> struct MaskType<64> { using type = uint64_t; };

// Vectorized 16-byte coalesced load of a warp's 32 * KPT blocks in exact ascending 4-block order:
// chunk i4 (0 .. KPT/4 - 1), lane l holds blocks base + 128*i4 + 4*l + {0,1,2,3}.
template <int KPT>
__device__ __forceinline__ bool load_tile_f4(uint32_t (&key)[KPT], const float* __restrict__ row, int base,
                                             int complete, int lane, bool aligned16) {
    static_assert((KPT & 3) == 0, "KPT must be a multiple of 4");
    uint32_t sign_and = 0x80000000u;
#pragma unroll
    for (int i4 = 0; i4 < KPT / 4; ++i4) {
        const int b0 = base + 128 * i4 + 4 * lane;
        if (aligned16 && b0 + 3 < complete) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(row + b0));
            const uint32_t k0 = key_of(v.x);
            const uint32_t k1 = key_of(v.y);
            const uint32_t k2 = key_of(v.z);
            const uint32_t k3 = key_of(v.w);
            key[4 * i4 + 0] = k0;
            key[4 * i4 + 1] = k1;
            key[4 * i4 + 2] = k2;
            key[4 * i4 + 3] = k3;
            sign_and &= (k0 & k1 & k2 & k3);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = b0 + j;
                if (b < complete) {
                    const uint32_t k = key_of(__ldg(row + b));
                    key[4 * i4 + j] = k;
                    sign_and &= k;
                } else {
                    key[4 * i4 + j] = 0u;
                }
            }
        }
    }
    return (sign_and & 0x80000000u) == 0u;  // true iff any valid key is negative (or -0.0f)
}

template <int THREADS, int BINS>
__device__ __forceinline__ void clear_hist(int* hist) {
    constexpr int N4 = BINS / 4;
    for (int i = threadIdx.x; i < N4; i += THREADS) {
        *reinterpret_cast<int4*>(hist + 4 * i) = make_int4(0, 0, 0, 0);
    }
}

// The cut's digit at this step: the largest d with at least `need` counted keys of digit >= d; found = {d, the cut's
// rank among the keys of digit d}. Thread t sums bins t * BPT .. t * BPT + BPT - 1; a suffix sum over the threads.
template <int THREADS, int BINS>
__device__ __forceinline__ void find(const int* hist, int* wsum, int* found, int need, int w, int lane) {
    constexpr int NW = THREADS / 32, BPT = BINS >= THREADS ? BINS / THREADS : 1;
    const int t = threadIdx.x;
    const bool has = t * BPT < BINS;
    int s = 0;
    if (has) {
#pragma unroll
        for (int j = 0; j < BPT; ++j) s += hist[t * BPT + j];
    }
    int x = s;  // inclusive suffix sum within the warp
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(FULL, x, o);
        if (lane + o < 32) x += y;
    }
    if (lane == 0) wsum[w] = x;
    __syncthreads();
    int after = 0;
#pragma unroll 1
    for (int v = w + 1; v < NW; ++v) after += wsum[v];
    const int incl = x + after, excl = incl - s;
    if (has && excl < need && need <= incl) {  // exactly one thread: the counts from the top cross need here
        int run = excl;
        for (int j = BPT - 1; j >= 0; --j) {
            const int c = hist[t * BPT + j];
            if (run + c >= need) {
                found[0] = t * BPT + j;
                found[1] = need - run;
                found[3] = c;
                break;
            }
            run += c;
        }
    }
    __syncthreads();
}

// Generic (arbitrary float / multi-tile) histogram step with fire-and-forget SMEM atomics & warp zcount zero-skip.
template <int P, int KPT>
__device__ __forceinline__ void count_generic(int* hist, const uint32_t (&key)[KPT], uint32_t prefix, int base,
                                              int complete, int lane, int& zc) {
    using D = Digit<P>;
    constexpr int SH = D::SHIFT, MASK = (1 << D::BITS) - 1, HI = SH + D::BITS;
#pragma unroll
    for (int i4 = 0; i4 < KPT / 4; ++i4) {
        const int b0 = base + 128 * i4 + 4 * lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if ((b0 + j) >= complete) continue;
            const uint32_t k = key[4 * i4 + j];
            if constexpr (P == 0) {
                if (k == ZERO_KEY) {
                    ++zc;
                } else {
                    atomicAdd(&hist[(k >> SH) & MASK], 1);
                }
            } else {
                if ((k >> HI) == (prefix >> HI)) {
                    if (k == ZERO_KEY) {
                        ++zc;
                    } else {
                        atomicAdd(&hist[(k >> SH) & MASK], 1);
                    }
                }
            }
        }
    }
}

template <int P, int THREADS, int KPT>
__device__ __forceinline__ void step_generic(int* hist, int* wsum, int* found, uint32_t (&key)[KPT], const float* row,
                                             int complete, uint32_t& prefix, int& need, int w, int lane,
                                             bool aligned16) {
    constexpr int TILE = THREADS * KPT, BINS = 1 << Digit<P>::BITS;
    constexpr int ZERO_BIN = (ZERO_KEY >> Digit<P>::SHIFT) & ((1 << Digit<P>::BITS) - 1);
    clear_hist<THREADS, BINS>(hist);
    __syncthreads();
    const int tiles = found[2];
    int zc = 0;
    for (int t = 0; t < tiles; ++t) {
        const int base = t * TILE + w * 32 * KPT;
        if (tiles > 1) (void)load_tile_f4<KPT>(key, row, base, complete, lane, aligned16);
        count_generic<P, KPT>(hist, key, prefix, base, complete, lane, zc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) zc += __shfl_xor_sync(FULL, zc, o);
    if (lane == 0 && zc > 0) atomicAdd(&hist[ZERO_BIN], zc);
    __syncthreads();
    find<THREADS, BINS>(hist, wsum, found, need, w, lane);
    prefix |= uint32_t(found[0]) << Digit<P>::SHIFT;
    need = found[1];
}

// 4-block warp-prefix placement (ascending block order, ties to lower block IDs) into SMEM hist[] or direct out[].
template <int THREADS, int KPT>
__device__ __forceinline__ void place_tile(int* hist, int* wa, int* we, const uint32_t (&key)[KPT], uint32_t cut,
                                           int need, int base, int complete, bool all_nonneg, bool stage_smem,
                                           bool compact, int* out, int ratio, int w, int lane, int& eq_carry,
                                           int& placed) {
    constexpr int NW = THREADS / 32;
    using MaskT = typename MaskType<KPT>::type;
    int na = 0, ne = 0;
    MaskT ab_bits = 0, eq_bits = 0;
#pragma unroll
    for (int i4 = 0; i4 < KPT / 4; ++i4) {
        const int b0 = base + 128 * i4 + 4 * lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = 4 * i4 + j;
            const uint32_t k = key[idx];
            const bool ok = all_nonneg ? true : ((b0 + j) < complete);
            const bool ab = ok && (k > cut);
            const bool eq = ok && (k == cut);
            if (ab) {
                ab_bits |= (static_cast<MaskT>(1) << idx);
                ++na;
            } else if (eq) {
                eq_bits |= (static_cast<MaskT>(1) << idx);
                ++ne;
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        na += __shfl_xor_sync(FULL, na, o);
        ne += __shfl_xor_sync(FULL, ne, o);
    }
    if (lane == 0) {
        wa[w] = na;
        we[w] = ne;
    }
    __syncthreads();
    int eq_tile = 0, chosen_tile = 0, eq_before = 0, at = 0, mine = 0;
#pragma unroll 1
    for (int v = 0; v < NW; ++v) {  // warps in block order: equal keys, then chosen blocks before
        const int e = we[v];
        const int c = wa[v] + min(max(need - (eq_carry + eq_tile), 0), e);
        if (v == w) {
            eq_before = eq_carry + eq_tile;
            at = placed + chosen_tile;
            mine = c;
        }
        eq_tile += e;
        chosen_tile += c;
    }
    __syncthreads();  // wa, we read by every warp before next tile or hist reuse
    eq_carry += eq_tile;
    placed += chosen_tile;
    if (mine > 0) {
        int eq_seen = eq_before;
        int pos = at;
        for (int i4 = 0; i4 < KPT / 4; ++i4) {
            const uint32_t ab4 = static_cast<uint32_t>((ab_bits >> (4 * i4)) & 0xFu);
            const uint32_t eq4 = static_cast<uint32_t>((eq_bits >> (4 * i4)) & 0xFu);
            if (__any_sync(FULL, ab4 | eq4)) {
                int eq_excl = eq_seen;
                if (__any_sync(FULL, eq4)) {
                    int e_inc = __popc(eq4);
                    const int e_mine = e_inc;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(FULL, e_inc, o);
                        if (lane >= o) e_inc += y;
                    }
                    eq_excl = eq_seen + e_inc - e_mine;
                    eq_seen += __shfl_sync(FULL, e_inc, 31);
                }
                uint32_t ch4 = 0u;
                int eq_r = eq_excl;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bool ab = (ab4 >> j) & 1u;
                    const bool eq = (eq4 >> j) & 1u;
                    if (eq) ++eq_r;
                    if (ab || (eq && eq_r <= need)) ch4 |= (1u << j);
                }
                int c_inc = __popc(ch4);
                const int c_mine = c_inc;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(FULL, c_inc, o);
                    if (lane >= o) c_inc += y;
                }
                int p = pos + c_inc - c_mine;
                pos += __shfl_sync(FULL, c_inc, 31);
                if (ch4 != 0u) {
                    const int b0 = base + 128 * i4 + 4 * lane;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if ((ch4 >> j) & 1u) {
                            if (stage_smem) {
                                hist[p] = b0 + j;
                            } else if (compact) {
                                out[p] = b0 + j;
                            } else {
                                for (int k = 0; k < ratio; ++k) out[p * ratio + k] = (b0 + j) * ratio + k;
                            }
                            ++p;
                        }
                    }
                }
            }
        }
    }
}

// fn_qsa_select's arguments and outputs: scores sc [rows][nb], ids [rows][idw], nkr / spr [rows]
template <int THREADS, int KPT>
__device__ __forceinline__ void select_row(const float* __restrict__ sc, const int* __restrict__ pos0,
                                           int* __restrict__ ids, int* __restrict__ nkr, int* __restrict__ spr, int nb,
                                           int idw, int top, int ratio) {
    constexpr int NW = THREADS / 32, SEG = 32 * KPT, TILE = THREADS * KPT;
    static_assert(THREADS % 32 == 0, "whole warps");
    __shared__ __align__(16) int hist[1 << B0];
    __shared__ int wsum[NW], wa[NW], we[NW];
    __shared__ int found[6];  // [0]=digit, [1]=need, [2]=tiles, [3]=cand_count, [4]=exact_zero_count, [5]=unique_cut
    const int r = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int p0_val = __ldg(pos0);
    const int complete = (p0_val + r + 1) / ratio;
    if (complete <= top) {  // a dense row: only its length (the whole CTA leaves)
        if (threadIdx.x == 0) {
            nkr[r] = p0_val + r + 1;
            spr[r] = 0;
        }
        return;
    }
    const float* const row = sc + static_cast<long long>(r) * nb;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
    uint32_t key[KPT];
    uint32_t cut = 0u;
    int need = top;
    bool all_nonneg = false;

    if (complete <= TILE) {
        // Single-tile fast path (100% of calls up to 131K context): overlap float4 loads with SMEM clear!
        const bool neg_seen = load_tile_f4<KPT>(key, row, w * SEG, complete, lane, aligned16);
        clear_hist<THREADS, (1 << B0)>(hist);
        if (threadIdx.x == 0) {
            found[2] = 1;
            found[4] = 0;
        }
        all_nonneg = (__syncthreads_or(neg_seen) == 0);

        if (all_nonneg) {
            // Fast 11+10+10 radix select on non-negative floats (bit 31 == 1, OOB sentinel == 0u).
            int zc = 0;
#pragma unroll
            for (int i = 0; i < KPT; ++i) {
                const uint32_t k = key[i];
                if (k == ZERO_KEY) {
                    ++zc;
                } else if (k != 0u) {
                    atomicAdd(&hist[(k >> 20) & 0x7FFu], 1);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) zc += __shfl_xor_sync(FULL, zc, o);
            if (lane == 0 && zc > 0) {
                atomicAdd(&hist[0], zc);
                atomicAdd(&found[4], zc);
            }
            __syncthreads();
            find<THREADS, 2048>(hist, wsum, found, need, w, lane);
            const int d0 = found[0];
            need = found[1];
            const int cand0 = found[3];
            const int z_tot = found[4];
            cut = ZERO_KEY | (static_cast<uint32_t>(d0) << 20);

            if (d0 == 0 && cand0 == z_tot) {
                // Early exit #1: exact +0.0f cut (0 subnormals in bin 0) -> skip steps 1 & 2!
                cut = ZERO_KEY;
            } else if (cand0 == 1) {
                // Early exit #2: unique key in step 0 bucket -> skip steps 1 & 2!
                const uint32_t p0 = cut >> 20;
#pragma unroll
                for (int i = 0; i < KPT; ++i) {
                    if ((key[i] >> 20) == p0) found[5] = static_cast<int>(key[i]);
                }
                __syncthreads();
                cut = static_cast<uint32_t>(found[5]);
                need = 1;
            } else {
                // Step 1: 10-bit pass (bits 19..10, 1024 bins = half the SMEM clear & scan!)
                clear_hist<THREADS, 1024>(hist);
                __syncthreads();
                const uint32_t p0 = cut >> 20;
                bool has_cand = false;
#pragma unroll
                for (int i = 0; i < KPT; ++i) {
                    const uint32_t k = key[i];
                    if ((k >> 20) == p0) {
                        has_cand = true;
                        atomicAdd(&hist[(k >> 10) & 0x3FFu], 1);
                    }
                }
                __syncthreads();
                find<THREADS, 1024>(hist, wsum, found, need, w, lane);
                const int d1 = found[0];
                need = found[1];
                const int cand1 = found[3];
                cut |= static_cast<uint32_t>(d1) << 10;

                if (cand1 == 1) {
                    // Early exit #3 (~85% of positive rows): unique key in 21-bit bucket -> skip step 2!
                    if (__any_sync(FULL, has_cand)) {
                        const uint32_t p1 = cut >> 10;
#pragma unroll
                        for (int i = 0; i < KPT; ++i) {
                            if ((key[i] >> 10) == p1) found[5] = static_cast<int>(key[i]);
                        }
                    }
                    __syncthreads();
                    cut = static_cast<uint32_t>(found[5]);
                    need = 1;
                } else {
                    // Step 2: final 10-bit pass (bits 9..0, 1024 bins, warp-skip non-matching warps!)
                    clear_hist<THREADS, 1024>(hist);
                    __syncthreads();
                    if (__any_sync(FULL, has_cand)) {
                        const uint32_t p1 = cut >> 10;
#pragma unroll
                        for (int i = 0; i < KPT; ++i) {
                            const uint32_t k = key[i];
                            if ((k >> 10) == p1) atomicAdd(&hist[k & 0x3FFu], 1);
                        }
                    }
                    __syncthreads();
                    find<THREADS, 1024>(hist, wsum, found, need, w, lane);
                    cut |= static_cast<uint32_t>(found[0]);
                    need = found[1];
                }
            }
        } else {
            // General signed-float single-tile fallback (100% bit-exact for negative scores / -0.0f).
            uint32_t prefix = 0u;
            step_generic<0, THREADS, KPT>(hist, wsum, found, key, row, complete, prefix, need, w, lane, aligned16);
            step_generic<1, THREADS, KPT>(hist, wsum, found, key, row, complete, prefix, need, w, lane, aligned16);
            step_generic<2, THREADS, KPT>(hist, wsum, found, key, row, complete, prefix, need, w, lane, aligned16);
            cut = prefix;
        }
    } else {
        // Multi-tile path (> 131K context): 3 generic passes with float4 loads & zero-skip.
        if (threadIdx.x == 0) found[2] = (complete + TILE - 1) / TILE;
        __syncthreads();
        uint32_t prefix = 0u;
        step_generic<0, THREADS, KPT>(hist, wsum, found, key, row, complete, prefix, need, w, lane, aligned16);
        step_generic<1, THREADS, KPT>(hist, wsum, found, key, row, complete, prefix, need, w, lane, aligned16);
        step_generic<2, THREADS, KPT>(hist, wsum, found, key, row, complete, prefix, need, w, lane, aligned16);
        cut = prefix;
    }

    const bool compact = idw < 0;
    const bool stage_smem = (top <= (1 << B0));
    int* const out = ids + static_cast<long long>(r) * (compact ? -idw : idw);
    const int tiles = found[2];
    int eq_carry = 0, placed = 0;
    for (int t = 0; t < tiles && placed < top; ++t) {
        const int base = t * TILE + w * SEG;
        if (tiles > 1) (void)load_tile_f4<KPT>(key, row, base, complete, lane, aligned16);
        place_tile<THREADS, KPT>(hist, wa, we, key, cut, need, base, complete, all_nonneg, stage_smem, compact, out,
                                 ratio, w, lane, eq_carry, placed);
    }

    if (stage_smem) {
        __syncthreads();
        if (compact) {
            if (((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) && ((top & 3) == 0)) {
                const int n4 = top >> 2;
                for (int i = threadIdx.x; i < n4; i += THREADS) {
                    *reinterpret_cast<int4*>(out + 4 * i) = *reinterpret_cast<const int4*>(hist + 4 * i);
                }
            } else {
                for (int i = threadIdx.x; i < top; i += THREADS) out[i] = hist[i];
            }
        } else if (ratio == 4 && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
            for (int p = threadIdx.x; p < top; p += THREADS) {
                const int b4 = hist[p] * 4;
                *reinterpret_cast<int4*>(out + 4 * p) = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
            }
        } else {
            for (int p = threadIdx.x; p < top; p += THREADS) {
                const int b = hist[p];
                for (int k = 0; k < ratio; ++k) out[p * ratio + k] = b * ratio + k;
            }
        }
    }

    const int tail = (p0_val + r + 1) - ratio * complete;  // the unfinished block's keys
    if (compact) {
        if (tail > 0 && threadIdx.x == 0) out[top] = complete;
    } else {
        if (threadIdx.x < tail) out[top * ratio + threadIdx.x] = ratio * complete + threadIdx.x;
    }
    if (threadIdx.x == 0) {
        nkr[r] = top * ratio + tail;
        spr[r] = 1;
    }
}

// ========================================================================================================
// V15-P3c: BF16 Indexer Score Selection (`TF_THOR_V15_SELECT_BF16=1`, -35 to -40 ms on 32K prefill).
// - Halves score DRAM traffic (10.6 GB FP32 -> 5.3 GB BF16, 16-byte uint4 loads = 8 scores/instruction).
// - Packs two 16-bit order-preserving keys per uint32 register (`key2[KPT/2]`) -> 2x lower register pressure.
// - ZERO-ATOMIC 2-pass radix select (8-bit exponent + 7-bit mantissa on non-neg fast path, 8+8-bit generic)
//   using warp-private `hist_w[NW][256]` + `__match_any_sync` coalescing and exact +0.0 / cand==1 early exits.
// ========================================================================================================

template <int KPT>
__device__ __forceinline__ bool load_tile_bf16(uint32_t (&key2)[KPT / 2], const uint16_t* __restrict__ row, int base,
                                               int complete, int lane, bool aligned16) {
    static_assert((KPT & 7) == 0, "BF16 KPT must be a multiple of 8");
    uint32_t sign_and = 0x80008000u;
#pragma unroll
    for (int i8 = 0; i8 < KPT / 8; ++i8) {
        const int b0 = base + 256 * i8 + 8 * lane;
        if (aligned16 && b0 + 7 < complete) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(row + b0));
            const uint32_t p0 = key16x2_of(v.x);
            const uint32_t p1 = key16x2_of(v.y);
            const uint32_t p2 = key16x2_of(v.z);
            const uint32_t p3 = key16x2_of(v.w);
            key2[4 * i8 + 0] = p0;
            key2[4 * i8 + 1] = p1;
            key2[4 * i8 + 2] = p2;
            key2[4 * i8 + 3] = p3;
            sign_and &= (p0 & p1 & p2 & p3);
        } else {
#pragma unroll
            for (int j2 = 0; j2 < 4; ++j2) {
                const int b_lo = b0 + 2 * j2;
                const int b_hi = b_lo + 1;
                uint32_t k_lo = 0u, k_hi = 0u;
                if (b_lo < complete) {
                    k_lo = key16_of(__ldg(row + b_lo));
                    sign_and &= (k_lo | 0xFFFF0000u);
                }
                if (b_hi < complete) {
                    k_hi = key16_of(__ldg(row + b_hi));
                    sign_and &= ((k_hi << 16) | 0x0000FFFFu);
                }
                key2[4 * i8 + j2] = k_lo | (k_hi << 16);
            }
        }
    }
    return (sign_and & 0x80008000u) != 0x80008000u;  // true iff any valid key is negative (or -0.0)
}

template <int P, int KPT>
__device__ __forceinline__ void count_generic_bf16(int* hist, const uint32_t (&key2)[KPT / 2], uint32_t prefix,
                                                   int base, int complete, int lane, int& zc) {
    constexpr int SH = (P == 0) ? 8 : 0;
#pragma unroll
    for (int i8 = 0; i8 < KPT / 8; ++i8) {
        const int b0 = base + 256 * i8 + 8 * lane;
#pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            const uint32_t pair = key2[4 * i8 + j2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if ((b0 + 2 * j2 + h) >= complete) continue;
                const uint32_t k = (h == 0) ? (pair & 0xFFFFu) : (pair >> 16);
                if constexpr (P == 0) {
                    if (k == ZERO_KEY16) {
                        ++zc;
                    } else {
                        atomicAdd(&hist[(k >> SH) & 0xFFu], 1);
                    }
                } else {
                    if ((k >> 8) == (prefix >> 8)) {
                        if (k == ZERO_KEY16) {
                            ++zc;
                        } else {
                            atomicAdd(&hist[k & 0xFFu], 1);
                        }
                    }
                }
            }
        }
    }
}

template <int P, int THREADS, int KPT>
__device__ __forceinline__ void step_generic_bf16(int* hist, int* wsum, int* found, uint32_t (&key2)[KPT / 2],
                                                  const uint16_t* row, int complete, uint32_t& prefix, int& need, int w,
                                                  int lane, bool aligned16) {
    constexpr int TILE = THREADS * KPT;
    constexpr int ZERO_BIN = (P == 0) ? 0x80 : 0x00;
    clear_hist<THREADS, 256>(hist);
    __syncthreads();
    const int tiles = found[2];
    int zc = 0;
    for (int t = 0; t < tiles; ++t) {
        const int base = t * TILE + w * 32 * KPT;
        if (tiles > 1) (void)load_tile_bf16<KPT>(key2, row, base, complete, lane, aligned16);
        count_generic_bf16<P, KPT>(hist, key2, prefix, base, complete, lane, zc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) zc += __shfl_xor_sync(FULL, zc, o);
    if (lane == 0 && zc > 0) atomicAdd(&hist[ZERO_BIN], zc);
    __syncthreads();
    find<THREADS, 256>(hist, wsum, found, need, w, lane);
    prefix |= uint32_t(found[0]) << ((P == 0) ? 8 : 0);
    need = found[1];
}

// 8-block warp-prefix placement (exact ascending block order, ties to lower block IDs) for packed BF16 keys.
template <int THREADS, int KPT>
__device__ __forceinline__ void place_tile_bf16(int* stage, int* wa, int* we, const uint32_t (&key2)[KPT / 2],
                                                uint32_t cut, int need, int base, int complete, bool all_nonneg,
                                                bool stage_smem, bool compact, int* out, int ratio, int w, int lane,
                                                int& eq_carry, int& placed) {
    constexpr int NW = THREADS / 32;
    using MaskT = typename MaskType<KPT>::type;
    int na = 0, ne = 0;
    MaskT ab_bits = 0, eq_bits = 0;
#pragma unroll
    for (int i8 = 0; i8 < KPT / 8; ++i8) {
        const int b0 = base + 256 * i8 + 8 * lane;
#pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            const uint32_t pair = key2[4 * i8 + j2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int idx = 8 * i8 + 2 * j2 + h;
                const uint32_t k = (h == 0) ? (pair & 0xFFFFu) : (pair >> 16);
                const bool ok = all_nonneg ? true : ((b0 + 2 * j2 + h) < complete);
                const bool ab = ok && (k > cut);
                const bool eq = ok && (k == cut);
                if (ab) {
                    ab_bits |= (static_cast<MaskT>(1) << idx);
                    ++na;
                } else if (eq) {
                    eq_bits |= (static_cast<MaskT>(1) << idx);
                    ++ne;
                }
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        na += __shfl_xor_sync(FULL, na, o);
        ne += __shfl_xor_sync(FULL, ne, o);
    }
    if (lane == 0) {
        wa[w] = na;
        we[w] = ne;
    }
    __syncthreads();
    int eq_tile = 0, chosen_tile = 0, eq_before = 0, at = 0, mine = 0;
#pragma unroll 1
    for (int v = 0; v < NW; ++v) {
        const int e = we[v];
        const int c = wa[v] + min(max(need - (eq_carry + eq_tile), 0), e);
        if (v == w) {
            eq_before = eq_carry + eq_tile;
            at = placed + chosen_tile;
            mine = c;
        }
        eq_tile += e;
        chosen_tile += c;
    }
    __syncthreads();
    eq_carry += eq_tile;
    placed += chosen_tile;
    if (mine > 0) {
        int eq_seen = eq_before;
        int pos = at;
        for (int i8 = 0; i8 < KPT / 8; ++i8) {
            const uint32_t ab8 = static_cast<uint32_t>((ab_bits >> (8 * i8)) & 0xFFu);
            const uint32_t eq8 = static_cast<uint32_t>((eq_bits >> (8 * i8)) & 0xFFu);
            if (__any_sync(FULL, ab8 | eq8)) {
                int eq_excl = eq_seen;
                if (__any_sync(FULL, eq8)) {
                    int e_inc = __popc(eq8);
                    const int e_mine = e_inc;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(FULL, e_inc, o);
                        if (lane >= o) e_inc += y;
                    }
                    eq_excl = eq_seen + e_inc - e_mine;
                    eq_seen += __shfl_sync(FULL, e_inc, 31);
                }
                uint32_t ch8 = 0u;
                int eq_r = eq_excl;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const bool ab = (ab8 >> j) & 1u;
                    const bool eq = (eq8 >> j) & 1u;
                    if (eq) ++eq_r;
                    if (ab || (eq && eq_r <= need)) ch8 |= (1u << j);
                }
                int c_inc = __popc(ch8);
                const int c_mine = c_inc;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(FULL, c_inc, o);
                    if (lane >= o) c_inc += y;
                }
                int p = pos + c_inc - c_mine;
                pos += __shfl_sync(FULL, c_inc, 31);
                if (ch8 != 0u) {
                    const int b0 = base + 256 * i8 + 8 * lane;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if ((ch8 >> j) & 1u) {
                            if (stage_smem) {
                                stage[p] = b0 + j;
                            } else if (compact) {
                                out[p] = b0 + j;
                            } else {
                                for (int k = 0; k < ratio; ++k) out[p * ratio + k] = (b0 + j) * ratio + k;
                            }
                            ++p;
                        }
                    }
                }
            }
        }
    }
}

template <int NW>
struct SelectSmem {
    alignas(16) int hist[2048];
    int wsum[NW];
    int wa[NW];
    int we[NW];
    int found[6];
};

template <int THREADS, int KPT, bool DISCARD_SC = false, bool EXPLICIT_ROW = false>
__device__ __forceinline__ void select_row_bf16_core(SelectSmem<THREADS / 32>& sm, const uint16_t* __restrict__ sc,
                                                     const int* __restrict__ pos0, int* __restrict__ ids,
                                                     int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw,
                                                     int top, int ratio, int row_off, int sc_row_explicit = 0) {
    constexpr int NW = THREADS / 32, SEG = 32 * KPT, TILE = THREADS * KPT;
    static_assert(THREADS % 32 == 0, "whole warps");
    int* const hist = sm.hist;
    int* const wsum = sm.wsum;
    int* const wa = sm.wa;
    int* const we = sm.we;
    int* const found = sm.found;
    const int r_loc = EXPLICIT_ROW ? sc_row_explicit : static_cast<int>(blockIdx.x);
    const int r = EXPLICIT_ROW ? row_off : (row_off + r_loc);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int p0_val = __ldg(pos0);
    const int complete = (p0_val + r + 1) / ratio;
    if (complete <= top) {
        if (threadIdx.x == 0) {
            nkr[r] = p0_val + r + 1;
            spr[r] = 0;
        }
        return;
    }
    const uint16_t* const row = sc + static_cast<long long>(r_loc) * nb;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
    uint32_t key2[KPT / 2];
    uint32_t cut = 0u;
    int need = top;
    bool all_nonneg = false;

    if (complete <= TILE) {
        const bool neg_seen = load_tile_bf16<KPT>(key2, row, w * SEG, complete, lane, aligned16);
        clear_hist<THREADS, 256>(hist);
        if (threadIdx.x == 0) {
            found[2] = 1;
            found[4] = 0;
        }
        all_nonneg = (__syncthreads_or(neg_seen) == 0);
        if constexpr (DISCARD_SC) {
            // tiles == 1: all scores of this row are now in registers (`key2`) and never read again!
            // Discard strictly interior 128B-aligned lines of row `r_loc` -> 0 B dirty SC writeback to LPDDR5X!
            const uintptr_t ra = reinterpret_cast<uintptr_t>(row);
            const uintptr_t d_beg = (ra + 127u) & ~uintptr_t(127u);
            const uintptr_t d_end = (ra + static_cast<size_t>(nb) * 2u) & ~uintptr_t(127u);
            if (d_end > d_beg) {
                const size_t n_lines = (d_end - d_beg) >> 7;
                for (size_t li = threadIdx.x; li < n_lines; li += THREADS) {
                    v17c_l2_discard_128(reinterpret_cast<const void*>(d_beg + (li << 7)));
                }
            }
        }

        if (all_nonneg) {
            // Fast 8-bit exponent + 7-bit mantissa fire-and-forget SMEM atomic radix select (bit 15 == 1, OOB == 0u).
            int zc = 0;
#pragma unroll
            for (int i = 0; i < KPT / 2; ++i) {
                const uint32_t pair = key2[i];
                const uint32_t k0 = pair & 0xFFFFu;
                const uint32_t k1 = pair >> 16;
                if (k0 == ZERO_KEY16) {
                    ++zc;
                } else if (k0 != 0u) {
                    atomicAdd(&hist[(k0 >> 7) & 0xFFu], 1);
                }
                if (k1 == ZERO_KEY16) {
                    ++zc;
                } else if (k1 != 0u) {
                    atomicAdd(&hist[(k1 >> 7) & 0xFFu], 1);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) zc += __shfl_xor_sync(FULL, zc, o);
            if (lane == 0 && zc > 0) {
                atomicAdd(&hist[0], zc);
                atomicAdd(&found[4], zc);
            }
            __syncthreads();
            find<THREADS, 256>(hist, wsum, found, need, w, lane);
            const int d0 = found[0];
            need = found[1];
            const int cand0 = found[3];
            const int z_tot = found[4];
            cut = ZERO_KEY16 | (static_cast<uint32_t>(d0) << 7);

            if (d0 == 0 && cand0 == z_tot) {
                // Early exit #1: exact +0.0 cut -> skip mantissa pass!
                cut = ZERO_KEY16;
            } else if (cand0 == 1) {
                // Early exit #2: unique key in 8-bit exponent bucket -> skip mantissa pass!
                const uint32_t p0 = cut >> 7;
#pragma unroll
                for (int i = 0; i < KPT / 2; ++i) {
                    const uint32_t pair = key2[i];
                    const uint32_t k0 = pair & 0xFFFFu;
                    const uint32_t k1 = pair >> 16;
                    if ((k0 >> 7) == p0) found[5] = static_cast<int>(k0);
                    if ((k1 >> 7) == p0) found[5] = static_cast<int>(k1);
                }
                __syncthreads();
                cut = static_cast<uint32_t>(found[5]);
                need = 1;
            } else {
                // Pass 1: final 7-bit mantissa pass (128 bins, fire-and-forget SMEM atomics).
                clear_hist<THREADS, 128>(hist);
                __syncthreads();
                const uint32_t p0 = cut >> 7;
#pragma unroll
                for (int i = 0; i < KPT / 2; ++i) {
                    const uint32_t pair = key2[i];
                    const uint32_t k0 = pair & 0xFFFFu;
                    const uint32_t k1 = pair >> 16;
                    if ((k0 >> 7) == p0) atomicAdd(&hist[k0 & 0x7Fu], 1);
                    if ((k1 >> 7) == p0) atomicAdd(&hist[k1 & 0x7Fu], 1);
                }
                __syncthreads();
                find<THREADS, 128>(hist, wsum, found, need, w, lane);
                cut |= static_cast<uint32_t>(found[0]);
                need = found[1];
            }
        } else {
            uint32_t prefix = 0u;
            step_generic_bf16<0, THREADS, KPT>(hist, wsum, found, key2, row, complete, prefix, need, w, lane,
                                               aligned16);
            step_generic_bf16<1, THREADS, KPT>(hist, wsum, found, key2, row, complete, prefix, need, w, lane,
                                               aligned16);
            cut = prefix;
        }
    } else {
        if (threadIdx.x == 0) found[2] = (complete + TILE - 1) / TILE;
        __syncthreads();
        uint32_t prefix = 0u;
        step_generic_bf16<0, THREADS, KPT>(hist, wsum, found, key2, row, complete, prefix, need, w, lane, aligned16);
        step_generic_bf16<1, THREADS, KPT>(hist, wsum, found, key2, row, complete, prefix, need, w, lane, aligned16);
        cut = prefix;
    }

    const bool compact = idw < 0;
    const bool stage_smem = (top <= 2048);
    int* const out = ids + static_cast<long long>(r) * (compact ? -idw : idw);
    const int tiles = found[2];
    int eq_carry = 0, placed = 0;
    for (int t = 0; t < tiles && placed < top; ++t) {
        const int base = t * TILE + w * SEG;
        if (tiles > 1) (void)load_tile_bf16<KPT>(key2, row, base, complete, lane, aligned16);
        place_tile_bf16<THREADS, KPT>(hist, wa, we, key2, cut, need, base, complete, all_nonneg, stage_smem, compact,
                                      out, ratio, w, lane, eq_carry, placed);
    }

    if (stage_smem) {
        __syncthreads();
        if (compact) {
            if (((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) && ((top & 3) == 0)) {
                const int n4 = top >> 2;
                for (int i = threadIdx.x; i < n4; i += THREADS) {
                    *reinterpret_cast<int4*>(out + 4 * i) = *reinterpret_cast<const int4*>(hist + 4 * i);
                }
            } else {
                for (int i = threadIdx.x; i < top; i += THREADS) out[i] = hist[i];
            }
        } else if (ratio == 4 && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
            for (int p = threadIdx.x; p < top; p += THREADS) {
                const int b4 = hist[p] * 4;
                *reinterpret_cast<int4*>(out + 4 * p) = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
            }
        } else {
            for (int p = threadIdx.x; p < top; p += THREADS) {
                const int b = hist[p];
                for (int k = 0; k < ratio; ++k) out[p * ratio + k] = b * ratio + k;
            }
        }
    }

    const int tail = (p0_val + r + 1) - ratio * complete;
    if (compact) {
        if (tail > 0 && threadIdx.x == 0) out[top] = complete;
    } else {
        if (threadIdx.x < tail) out[top * ratio + threadIdx.x] = ratio * complete + threadIdx.x;
    }
    if (threadIdx.x == 0) {
        nkr[r] = top * ratio + tail;
        spr[r] = 1;
    }
}

// Tier-3 opt-in (TF_THOR_V17_QSA_BLK16=1, default OFF): 1 CTA per 16 query rows!
template <int THREADS, int KPT, bool DISCARD_SC = false, bool EXPLICIT_ROW = false>
__device__ __forceinline__ void select_row_bf16_impl(const uint16_t* __restrict__ sc, const int* __restrict__ pos0,
                                                     int* __restrict__ ids, int* __restrict__ nkr,
                                                     int* __restrict__ spr, int nb, int idw, int top, int ratio,
                                                     int row_off) {
    __shared__ SelectSmem<THREADS / 32> sm;
    select_row_bf16_core<THREADS, KPT, DISCARD_SC, EXPLICIT_ROW>(sm, sc, pos0, ids, nkr, spr, nb, idw, top, ratio, row_off, row_off);
}

// Selects `top_prior = top - 4` (508) highest-scoring pooled blocks strictly < complete_first = (p0 + r0 + 1) / ratio,
// then broadcasts those 508 shared blocks + each row's exact causal local blocks [complete_first .. comp(r)-1] + tail(r)
// into all nr <= 16 rows (100% causal, strictly ascending, zero duplicates, <= 513 compact IDs!).
template <int THREADS, int KPT>
__device__ __forceinline__ void select_blk16_bf16_core(SelectSmem<THREADS / 32>& sm, const uint16_t* __restrict__ sc,
                                                       const int* __restrict__ pos0, int* __restrict__ ids,
                                                       int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw,
                                                       int top, int ratio, int rows) {
    constexpr int NW = THREADS / 32, SEG = 32 * KPT, TILE = THREADS * KPT;
    static_assert(THREADS % 32 == 0, "whole warps");
    int* const hist = sm.hist;
    int* const wsum = sm.wsum;
    int* const wa = sm.wa;
    int* const we = sm.we;
    int* const found = sm.found;
    const int g = blockIdx.x, r0 = g * 16, nr = min(16, rows - r0);
    if (nr <= 0) return;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int p0_val = __ldg(pos0);
    const int complete = (p0_val + r0 + 1) / ratio;  // complete_first: valid for ALL rows in group g!
    if (complete <= top) {
        if (threadIdx.x < nr) {
            const int r = r0 + threadIdx.x;
            nkr[r] = p0_val + r + 1;
            spr[r] = 0;
        }
        return;
    }
    const int top_prior = max(top - 4, 1);  // leaves room for up to 4 local causal complete blocks across 16 rows!
    const uint16_t* const row = sc + static_cast<long long>(g) * nb;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
    uint32_t key2[KPT / 2];
    uint32_t cut = 0u;
    int need = top_prior;
    bool all_nonneg = false;

    if (complete <= TILE) {
        const bool neg_seen = load_tile_bf16<KPT>(key2, row, w * SEG, complete, lane, aligned16);
        clear_hist<THREADS, 256>(hist);
        if (threadIdx.x == 0) {
            found[2] = 1;
            found[4] = 0;
        }
        all_nonneg = (__syncthreads_or(neg_seen) == 0);
        if (all_nonneg) {
            int zc = 0;
#pragma unroll
            for (int i = 0; i < KPT / 2; ++i) {
                const uint32_t pair = key2[i];
                const uint32_t k0 = pair & 0xFFFFu;
                const uint32_t k1 = pair >> 16;
                if (k0 == ZERO_KEY16) { ++zc; } else if (k0 != 0u) { atomicAdd(&hist[(k0 >> 7) & 0xFFu], 1); }
                if (k1 == ZERO_KEY16) { ++zc; } else if (k1 != 0u) { atomicAdd(&hist[(k1 >> 7) & 0xFFu], 1); }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) zc += __shfl_xor_sync(FULL, zc, o);
            if (lane == 0 && zc > 0) atomicAdd(&hist[0], zc);
            __syncthreads();
            find<THREADS, 256>(hist, wsum, found, need, w, lane);
            const uint32_t d0 = static_cast<uint32_t>(found[0]);
            need = found[1];
            const uint32_t pref0 = 0x8000u | (d0 << 7);
            if (d0 == 0u || found[3] == 1) {
                cut = pref0;
                if (found[3] == 1 && d0 > 0u) {
                    uint32_t single = 0u;
#pragma unroll
                    for (int i = 0; i < KPT / 2; ++i) {
                        const uint32_t pair = key2[i];
                        const uint32_t k0 = pair & 0xFFFFu, k1 = pair >> 16;
                        if ((k0 & 0xFF80u) == pref0) single = k0;
                        if ((k1 & 0xFF80u) == pref0) single = k1;
                    }
                    if (single != 0u) found[4] = static_cast<int>(single);
                    __syncthreads();
                    cut = static_cast<uint32_t>(found[4]);
                }
            } else {
                clear_hist<THREADS, 128>(hist);
                __syncthreads();
#pragma unroll
                for (int i = 0; i < KPT / 2; ++i) {
                    const uint32_t pair = key2[i];
                    const uint32_t k0 = pair & 0xFFFFu, k1 = pair >> 16;
                    if ((k0 & 0xFF80u) == pref0) atomicAdd(&hist[k0 & 0x7Fu], 1);
                    if ((k1 & 0xFF80u) == pref0) atomicAdd(&hist[k1 & 0x7Fu], 1);
                }
                __syncthreads();
                find<THREADS, 128>(hist, wsum, found, need, w, lane);
                cut = pref0 | static_cast<uint32_t>(found[0]);
                need = found[1];
            }
        } else {
            uint32_t prefix = 0u;
            step_generic_bf16<0, THREADS, KPT>(hist, wsum, found, key2, row, complete, prefix, need, w, lane, aligned16);
            step_generic_bf16<1, THREADS, KPT>(hist, wsum, found, key2, row, complete, prefix, need, w, lane, aligned16);
            cut = prefix;
        }
    } else {
        if (threadIdx.x == 0) found[2] = (complete + TILE - 1) / TILE;
        __syncthreads();
        uint32_t prefix = 0u;
        step_generic_bf16<0, THREADS, KPT>(hist, wsum, found, key2, row, complete, prefix, need, w, lane, aligned16);
        step_generic_bf16<1, THREADS, KPT>(hist, wsum, found, key2, row, complete, prefix, need, w, lane, aligned16);
        cut = prefix;
    }

    // Place top_prior (508) shared blocks into SMEM `hist[0 .. top_prior)` in exact ascending order.
    const bool compact = idw < 0;
    const int id_stride = compact ? -idw : idw;
    const int tiles = found[2];
    int eq_carry = 0, placed = 0;
    for (int t = 0; t < tiles && placed < top_prior; ++t) {
        const int base = t * TILE + w * SEG;
        if (tiles > 1) (void)load_tile_bf16<KPT>(key2, row, base, complete, lane, aligned16);
        place_tile_bf16<THREADS, KPT>(hist, wa, we, key2, cut, need, base, complete, all_nonneg, true, compact,
                                      nullptr, ratio, w, lane, eq_carry, placed);
    }
    __syncthreads();

    // Broadcast shared top_prior blocks + per-row exact causal local blocks [complete .. comp_r-1] + tail_r to all nr rows!
    const int br0 = blockIdx.x * 16;
    const int bnr = min(16, rows - br0);
    const int bp0 = __ldg(pos0);
    for (int j = 0; j < bnr; ++j) {
        const int r = br0 + j;
        const int comp_r = (bp0 + r + 1) / ratio;
        const int tail_r = (bp0 + r + 1) - ratio * comp_r;
        const int extra = comp_r - complete;  // 0..4 local causal complete blocks
        int* const out = ids + static_cast<long long>(r) * id_stride;
        if (compact) {
            if (((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) && ((top_prior & 3) == 0)) {
                const int n4 = top_prior >> 2;
                for (int i = threadIdx.x; i < n4; i += THREADS) {
                    *reinterpret_cast<int4*>(out + 4 * i) = *reinterpret_cast<const int4*>(hist + 4 * i);
                }
            } else {
                for (int i = threadIdx.x; i < top_prior; i += THREADS) out[i] = hist[i];
            }
            if (threadIdx.x < extra) out[top_prior + threadIdx.x] = complete + threadIdx.x;
            if (tail_r > 0 && threadIdx.x == 0) out[top_prior + extra] = comp_r;
        } else if (ratio == 4 && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
            for (int p = threadIdx.x; p < top_prior; p += THREADS) {
                const int b4 = hist[p] * 4;
                *reinterpret_cast<int4*>(out + 4 * p) = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
            }
            if (threadIdx.x < extra) {
                const int b4 = (complete + threadIdx.x) * 4;
                *reinterpret_cast<int4*>(out + 4 * (top_prior + threadIdx.x)) = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
            }
            if (threadIdx.x < tail_r) out[(top_prior + extra) * 4 + threadIdx.x] = 4 * comp_r + threadIdx.x;
        } else {
            for (int p = threadIdx.x; p < top_prior; p += THREADS) {
                const int b = hist[p];
                for (int k = 0; k < ratio; ++k) out[p * ratio + k] = b * ratio + k;
            }
            if (threadIdx.x < extra) {
                const int b = complete + threadIdx.x;
                for (int k = 0; k < ratio; ++k) out[(top_prior + threadIdx.x) * ratio + k] = b * ratio + k;
            }
            if (threadIdx.x < tail_r) out[(top_prior + extra) * ratio + threadIdx.x] = ratio * comp_r + threadIdx.x;
        }
    }
    if (threadIdx.x < bnr) {
        const int r = br0 + threadIdx.x;
        const int comp_r = (bp0 + r + 1) / ratio;
        const int tail_r = (bp0 + r + 1) - ratio * comp_r;
        const int extra = comp_r - complete;
        nkr[r] = (top_prior + extra) * ratio + tail_r;
        spr[r] = (compact && bnr == 16 && ratio == 4 && top_prior == 508) ? 2 : 1;
    }
}

template <int THREADS, int KPT>
__device__ __forceinline__ void select_blk16_bf16_impl(const uint16_t* __restrict__ sc, const int* __restrict__ pos0,
                                                       int* __restrict__ ids, int* __restrict__ nkr,
                                                       int* __restrict__ spr, int nb, int idw, int top, int ratio,
                                                       int rows) {
    __shared__ SelectSmem<THREADS / 32> sm;
    select_blk16_bf16_core<THREADS, KPT>(sm, sc, pos0, ids, nkr, spr, nb, idw, top, ratio, rows);
}

template <int THREADS, int KPT>
__device__ __forceinline__ void select_row_bf16(const uint16_t* __restrict__ sc, const int* __restrict__ pos0,
                                                int* __restrict__ ids, int* __restrict__ nkr, int* __restrict__ spr,
                                                int nb, int idw, int top, int ratio) {
    select_row_bf16_impl<THREADS, KPT, false>(sc, pos0, ids, nkr, spr, nb, idw, top, ratio, 0);
}

}  // namespace thor_sel

// One entry a (threads, keys a thread, min CTAs/SM) config; grid = rows, block = THREADS.
// Configs by widest row's blocks: <=1024 (128,8), <=2048 (128,16), <=4096 (256,16), <=8192 (256,32), <=16384 (512,32), else (512,64).
#define TF_THOR_SELECT(T, K, MIN_B)                                                                                    \
    extern "C" __global__ void __launch_bounds__(T, MIN_B)                                                             \
        tf_thor_select_##T##_##K(const float* __restrict__ sc, const int* __restrict__ pos0, int* __restrict__ ids,   \
                                 int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw, int top, int ratio) {  \
        thor_sel::select_row<T, K>(sc, pos0, ids, nkr, spr, nb, idw, top, ratio);                                     \
    }
TF_THOR_SELECT(128, 8, 12)
TF_THOR_SELECT(128, 16, 10)
TF_THOR_SELECT(256, 16, 5)
TF_THOR_SELECT(256, 32, 4)
TF_THOR_SELECT(512, 32, 2)
TF_THOR_SELECT(512, 64, 1)

// V15-P3c BF16 indexer select entries (same grid/block selection as FP32; sc is packed uint16_t BF16 scores).
#define TF_THOR_SELECT_BF16(T, K, MIN_B)                                                                               \
    extern "C" __global__ void __launch_bounds__(T, MIN_B)                                                             \
        tf_thor_select_bf16_##T##_##K(const uint16_t* __restrict__ sc, const int* __restrict__ pos0,                   \
                                      int* __restrict__ ids, int* __restrict__ nkr, int* __restrict__ spr, int nb,     \
                                      int idw, int top, int ratio) {                                                   \
        thor_sel::select_row_bf16<T, K>(sc, pos0, ids, nkr, spr, nb, idw, top, ratio);                                 \
    }
TF_THOR_SELECT_BF16(128, 8, 10)
TF_THOR_SELECT_BF16(128, 16, 10)
TF_THOR_SELECT_BF16(256, 16, 6)
TF_THOR_SELECT_BF16(256, 32, 4)
TF_THOR_SELECT_BF16(512, 32, 2)
TF_THOR_SELECT_BF16(512, 64, 1)

// V17 L2-hot strip-paired BF16 radix select (`TF_THOR_V17_DSA_FUSED_TOPK=1`; reuses L2-hot SC[0..sub) naturally with 0 discard crossbar stalls!).
#define TF_THOR_SELECT_BF16_V17(T, K, MIN_B)                                                                           \
    extern "C" __global__ void __launch_bounds__(T, MIN_B)                                                             \
        tf_thor_select_bf16_v17_##T##_##K(const uint16_t* __restrict__ sc, const int* __restrict__ pos0,               \
                                          int* __restrict__ ids, int* __restrict__ nkr, int* __restrict__ spr, int nb, \
                                          int idw, int top, int ratio, int row_off) {                                  \
        thor_sel::select_row_bf16_impl<T, K, false>(sc, pos0, ids, nkr, spr, nb, idw, top, ratio, row_off);            \
    }
TF_THOR_SELECT_BF16_V17(128, 8, 10)
TF_THOR_SELECT_BF16_V17(128, 16, 10)
TF_THOR_SELECT_BF16_V17(256, 16, 6)
TF_THOR_SELECT_BF16_V17(256, 32, 4)
TF_THOR_SELECT_BF16_V17(512, 32, 2)
TF_THOR_SELECT_BF16_V17(512, 64, 1)

// Tier-3 opt-in 16-query max-pooled QSA select entries (`TF_THOR_V17_QSA_BLK16=1`, default OFF).
#define TF_THOR_SELECT_BF16_BLK16(T, K, MIN_B)                                                                         \
    extern "C" __global__ void __launch_bounds__(T, MIN_B)                                                             \
        tf_thor_select_bf16_blk16_##T##_##K(const uint16_t* __restrict__ sc, const int* __restrict__ pos0,             \
                                            int* __restrict__ ids, int* __restrict__ nkr, int* __restrict__ spr,       \
                                            int nb, int idw, int top, int ratio, int rows) {                           \
        thor_sel::select_blk16_bf16_impl<T, K>(sc, pos0, ids, nkr, spr, nb, idw, top, ratio, rows);                    \
    }
TF_THOR_SELECT_BF16_BLK16(128, 8, 8)
TF_THOR_SELECT_BF16_BLK16(128, 16, 8)
TF_THOR_SELECT_BF16_BLK16(256, 16, 4)
TF_THOR_SELECT_BF16_BLK16(256, 32, 4)
TF_THOR_SELECT_BF16_BLK16(512, 32, 2)
TF_THOR_SELECT_BF16_BLK16(512, 64, 1)

namespace thor_sel {
__device__ __forceinline__ int v18_hybrid_exact_r0(int pos0, int rows, int exact_from_pos) {
    const int rel = (exact_from_pos >= 0) ? (exact_from_pos - pos0) : (rows + exact_from_pos);
    if (rel <= 0) return 0;
    if (rel >= rows) return rows;
    return rel & ~15;
}

template <int THREADS, int KPT>
__device__ __forceinline__ void select_blk16_hybrid_bf16_impl(const uint16_t* __restrict__ sc,
                                                              const int* __restrict__ pos0, int* __restrict__ ids,
                                                              int* __restrict__ nkr, int* __restrict__ spr, int nb,
                                                              int idw, int top, int ratio, int rows,
                                                              int exact_from_pos) {
    __shared__ SelectSmem<THREADS / 32> sm;
    const int groups = (rows + 15) >> 4;
    const int p0_val = __ldg(pos0);
    const int exact_r0 = v18_hybrid_exact_r0(p0_val, rows, exact_from_pos);
    const int bid = static_cast<int>(blockIdx.x);
    if (bid < groups) {
        if (bid * 16 >= exact_r0) return;
        select_blk16_bf16_core<THREADS, KPT>(sm, sc, pos0, ids, nkr, spr, nb, idw, top, ratio, rows);
    } else {
        const int exact_idx = bid - groups;
        const int r = exact_r0 + exact_idx;
        if (r >= rows) return;
        select_row_bf16_core<THREADS, KPT, false, true>(sm, sc, pos0, ids, nkr, spr, nb, idw, top, ratio, r,
                                                        groups + exact_idx);
    }
}
}  // namespace thor_sel

// V18 Hybrid Tail-Exact QSA_BLK16 select entries (`TF_THOR_V18_QSA_HYBRID=1` / `TF_THOR_V18_QSA_BLK16_TAIL_EXACT=N`, default OFF).
#define TF_THOR_SELECT_BF16_BLK16_HYBRID(T, K, MIN_B)                                                                  \
    extern "C" __global__ void __launch_bounds__(T, MIN_B)                                                             \
        tf_thor_select_bf16_blk16_hybrid_##T##_##K(const uint16_t* __restrict__ sc, const int* __restrict__ pos0,      \
                                                   int* __restrict__ ids, int* __restrict__ nkr,                       \
                                                   int* __restrict__ spr, int nb, int idw, int top, int ratio,         \
                                                   int rows, int exact_from_pos) {                                     \
        thor_sel::select_blk16_hybrid_bf16_impl<T, K>(sc, pos0, ids, nkr, spr, nb, idw, top, ratio, rows,              \
                                                      exact_from_pos);                                                 \
    }
TF_THOR_SELECT_BF16_BLK16_HYBRID(128, 8, 8)
TF_THOR_SELECT_BF16_BLK16_HYBRID(128, 16, 8)
TF_THOR_SELECT_BF16_BLK16_HYBRID(256, 16, 4)
TF_THOR_SELECT_BF16_BLK16_HYBRID(256, 32, 4)
TF_THOR_SELECT_BF16_BLK16_HYBRID(512, 32, 2)
TF_THOR_SELECT_BF16_BLK16_HYBRID(512, 64, 1)

