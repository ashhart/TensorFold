// Thor (sm_110) QSA block selection for prompt rows: fn_qsa_select's lists (attention._select's), bit for bit, as a
// radix select with the row's keys in registers (the Thor Python recipe's thor_select.cu, THOR-K4-QSA-SEL, ported).
//
// A sparse row lists its TOP highest-scoring complete RATIO-key blocks in block order (score ties to lower block ids),
// then its unfinished tail. The cut is the TOP-th largest of the row's order-preserving 32-bit keys: fn_qsa_select finds
// it in four 8-bit passes over the scores in memory; here three digit steps (11, 11 and 10 bits) count the digits of
// the keys that share the cut's bits found so far in a shared-memory histogram, the row's keys held in registers (KPT a
// thread), and keep the digit where the count from the top reaches the cut's rank. Every block above the cut and the
// first `need` blocks equal to it are then placed in block order by warp ballots and a sum over the CTA's warps. A row
// wider than THREADS x KPT blocks is read again (L2), a tile of that width at a time, for each step. One CTA a row; the
// launch picks (THREADS, KPT) from the widest row's block count (cuda_thor_select.zig), which changes no list.

#include <stdint.h>

namespace thor_sel {

constexpr unsigned FULL = 0xffffffffu;
constexpr int B0 = 11;  // the first digit's bits

// fn_qsa_key: float order as unsigned order (negatives flipped, the sign bit set on the rest)
__device__ __forceinline__ uint32_t key_of(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// step P's digit: bits [SHIFT, SHIFT + BITS) of the key; B0 bits first, then the other 32 - B0 in two digits
template <int P> struct Digit {
    static constexpr int B1 = (33 - B0) / 2, B2 = 32 - B0 - B1;
    static constexpr int BITS = P == 0 ? B0 : P == 1 ? B1 : B2;
    static constexpr int SHIFT = P == 0 ? 32 - B0 : P == 1 ? B2 : 0;
};

// a warp's 32 x KPT blocks of a tile: lane l's key i is block base + 32 i + l (coalesced loads)
template <int KPT>
__device__ __forceinline__ void load_tile(uint32_t (&key)[KPT], const float* __restrict__ row, int base, int complete,
                                          int lane) {
#pragma unroll
    for (int i = 0; i < KPT; ++i) {
        const int b = base + 32 * i + lane;
        key[i] = b < complete ? key_of(__ldg(row + b)) : 0u;
    }
}

// step P's histogram: the digits of the keys whose higher bits equal the cut's so far (every key at step 0)
template <int P, int KPT>
__device__ __forceinline__ void count(int* hist, const uint32_t (&key)[KPT], uint32_t prefix, int base, int complete,
                                      int lane) {
    using D = Digit<P>;
    constexpr int SH = D::SHIFT, MASK = (1 << D::BITS) - 1, HI = SH + D::BITS;
#pragma unroll
    for (int i = 0; i < KPT; ++i) {
        bool in = base + 32 * i + lane < complete;
        if constexpr (P > 0) in = in && (key[i] >> HI) == (prefix >> HI);
        if (in) atomicAdd(&hist[(key[i] >> SH) & MASK], 1);
    }
}

// the cut's digit at this step: the largest d with at least `need` counted keys of digit >= d; found = {d, the cut's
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
    for (int v = w + 1; v < NW; ++v) after += wsum[v];
    const int incl = x + after, excl = incl - s;
    if (has && excl < need && need <= incl) {  // exactly one thread: the counts from the top cross need here
        int run = excl;
        for (int j = BPT - 1; j >= 0; --j) {
            const int c = hist[t * BPT + j];
            if (run + c >= need) {
                found[0] = t * BPT + j;
                found[1] = need - run;
                break;
            }
            run += c;
        }
    }
    __syncthreads();
}

template <int P, int THREADS, int KPT>
__device__ __forceinline__ void step(int* hist, int* wsum, int* found, uint32_t (&key)[KPT], const float* row,
                                     int complete, int tiles, uint32_t& prefix, int& need, int w, int lane) {
    constexpr int TILE = THREADS * KPT, BINS = 1 << Digit<P>::BITS;
    for (int i = threadIdx.x; i < BINS; i += THREADS) hist[i] = 0;
    __syncthreads();
    for (int t = 0; t < tiles; ++t) {
        const int base = t * TILE + w * 32 * KPT;
        if (tiles > 1) load_tile<KPT>(key, row, base, complete, lane);
        count<P, KPT>(hist, key, prefix, base, complete, lane);
    }
    __syncthreads();
    find<THREADS, BINS>(hist, wsum, found, need, w, lane);
    prefix |= uint32_t(found[0]) << Digit<P>::SHIFT;
    need = found[1];
}

// fn_qsa_select's arguments and outputs: scores sc [rows][nb], ids [rows][idw], nkr / spr [rows]
template <int THREADS, int KPT>
__device__ __forceinline__ void select_row(const float* __restrict__ sc, const int* __restrict__ pos0,
                                           int* __restrict__ ids, int* __restrict__ nkr, int* __restrict__ spr, int nb,
                                           int idw, int top, int ratio) {
    constexpr int NW = THREADS / 32, SEG = 32 * KPT, TILE = THREADS * KPT;
    static_assert(THREADS % 32 == 0, "whole warps");
    __shared__ int hist[1 << B0];
    __shared__ int wsum[NW], wa[NW], we[NW];
    __shared__ int found[2];
    const int r = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int end = __ldg(pos0) + r + 1;
    const int complete = end / ratio;
    if (complete <= top) {  // a dense row: only its length (the whole CTA leaves)
        if (threadIdx.x == 0) {
            nkr[r] = end;
            spr[r] = 0;
        }
        return;
    }
    const float* row = sc + static_cast<long long>(r) * nb;
    int* out = ids + static_cast<long long>(r) * idw;
    const int tiles = (complete + TILE - 1) / TILE;
    uint32_t key[KPT];
    if (tiles == 1) load_tile<KPT>(key, row, w * SEG, complete, lane);
    uint32_t prefix = 0;  // the cut's bits found so far
    int need = top;       // the cut's rank among the keys that share them
    step<0, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane);
    step<1, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane);
    step<2, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane);
    const uint32_t cut = prefix;   // need: how many keys equal to the cut are taken (lowest blocks first)
    int eq_carry = 0, placed = 0;  // equal keys seen and blocks placed in earlier tiles
    for (int t = 0; t < tiles && placed < top; ++t) {
        const int base = t * TILE + w * SEG;
        if (tiles > 1) load_tile<KPT>(key, row, base, complete, lane);
        int na = 0, ne = 0;
#pragma unroll
        for (int i = 0; i < KPT; ++i) {
            const bool ok = base + 32 * i + lane < complete;
            na += __popc(__ballot_sync(FULL, ok && key[i] > cut));
            ne += __popc(__ballot_sync(FULL, ok && key[i] == cut));
        }
        if (lane == 0) {
            wa[w] = na;
            we[w] = ne;
        }
        __syncthreads();
        int eq_tile = 0, chosen_tile = 0, eq_before = 0, at = 0, mine = 0;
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
        __syncthreads();  // wa, we read by every warp before the next tile writes them
        if (mine > 0) {
            int eq_seen = eq_before;
#pragma unroll
            for (int i = 0; i < KPT; ++i) {
                const int b = base + 32 * i + lane;
                const bool ok = b < complete;
                const bool above = ok && key[i] > cut, equal = ok && key[i] == cut;
                const unsigned em = __ballot_sync(FULL, equal);
                const int rank = eq_seen + __popc(em & ((2u << lane) - 1u));  // 1-based, block order
                const bool chosen = above || (equal && rank <= need);
                const unsigned cm = __ballot_sync(FULL, chosen);
                if (chosen) {
                    const int p = at + __popc(cm & ((1u << lane) - 1u));
                    for (int k = 0; k < ratio; ++k) out[p * ratio + k] = b * ratio + k;
                }
                eq_seen += __popc(em);
                at += __popc(cm);
            }
        }
        eq_carry += eq_tile;
        placed += chosen_tile;
    }
    const int tail = end - ratio * complete;  // the unfinished block's keys
    if (threadIdx.x < tail) out[top * ratio + threadIdx.x] = ratio * complete + threadIdx.x;
    if (threadIdx.x == 0) {
        nkr[r] = top * ratio + tail;
        spr[r] = 1;
    }
}

}  // namespace thor_sel

// One entry a (threads, keys a thread) config; grid = rows, block = THREADS. Configs by the widest row's blocks:
// <= 1,024 (128, 8), <= 2,048 (128, 16), <= 4,096 (256, 16), <= 8,192 (256, 32), <= 16,384 (512, 32), else (512, 64).
#define TF_THOR_SELECT(T, K)                                                                                           \
    extern "C" __global__ void __launch_bounds__(T)                                                                    \
        tf_thor_select_##T##_##K(const float* __restrict__ sc, const int* __restrict__ pos0, int* __restrict__ ids,   \
                                 int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw, int top, int ratio) {  \
        thor_sel::select_row<T, K>(sc, pos0, ids, nkr, spr, nb, idw, top, ratio);                                     \
    }
TF_THOR_SELECT(128, 8)
TF_THOR_SELECT(128, 16)
TF_THOR_SELECT(256, 16)
TF_THOR_SELECT(256, 32)
TF_THOR_SELECT(512, 32)
TF_THOR_SELECT(512, 64)
