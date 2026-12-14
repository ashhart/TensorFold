#pragma once

#include "../common/arch.hpp"
#include "streams.hpp"

// The sparse attention's indexer: pooled block keys, each row's block scores, and the blocks a row attends.

namespace {

constexpr int kSelectThreads = 1024;
constexpr int kSelectWaves = kSelectThreads / 32;

// Block b: the mean of its ratio raw keys, RMS-normed with scale and rotated at its first position, as tf_qk_rope.
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_idx_pool(const void* raw, void* pooled, const float* scale, int kind, int first, const int* pos, int dims,
               int ratio, int rotary, float theta, float eps) {
    __shared__ float scratch[kFnWaves];
    __shared__ float normed[kFnThreads];
    // With `pos`, launch x is a row whose completed block (if any) fills slot b; else block first + x fills slot x.
    const int end = pos ? pos[blockIdx.x] + 1 : 0;
    if (pos && end % ratio != 0) return;
    const int b = pos ? end / ratio - 1 : first + blockIdx.x, d = threadIdx.x;
    const long long slot = pos ? b : blockIdx.x;
    float x = 0.f;
    if (d < dims) {
        float m = 0.f;
        for (int k = 0; k < ratio; ++k) m += load(raw, kind, (static_cast<long long>(b) * ratio + k) * dims + d);
        x = rounded(m / static_cast<float>(ratio), kind);
    }
    const float rinv = rsqrtf(fn_block_sum(x * x, scratch) / static_cast<float>(dims) + eps);
    if (d < dims) normed[d] = rounded(x * rinv * scale[d], kind);
    __syncthreads();
    if (d >= dims) return;
    const int half = rotary >> 1;
    float y = normed[d];
    if (d < rotary) {
        const int f = d < half ? d : d - half;
        const float freq = 1.f / powf(theta, static_cast<float>(f) / static_cast<float>(half));
        const float ang = static_cast<float>(b * ratio) * freq;
        const float c = cosf(ang), s = sinf(ang);
        y = d < half ? normed[f] * c - normed[f + half] * s : normed[f] * s + normed[f + half] * c;
    }
    store(pooled, kind, slot * dims + d, rounded(y, kind));
}

#if defined(__gfx1151__) && TF_WAVE == 32
// Eight lanes per key. A lane owns the generic partial sums at d, d+8, d+16 and d+24.
template <int Mask>
__device__ __forceinline__ float fn_idx_xor(float x) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x160 + Mask, 0xf, 0xf, false));
}

__device__ __forceinline__ float fn_idx_dot(const float4* q, const float4* k) {
    float part[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = 0.f;
        v += q[i].x * k[i].x;
        v += q[i].y * k[i].y;
        v += q[i].z * k[i].z;
        v += q[i].w * k[i].w;
        part[i] = v;
    }
    // Xor 16 then 8 in registers. Xor 4, 2 and 1 stay within the eight lanes, even on a partial tile.
    float x = (part[0] + part[2]) + (part[1] + part[3]);
    x += fn_idx_xor<4>(x);
    x += fn_idx_xor<2>(x);
    x += fn_idx_xor<1>(x);
    return fmaxf(x, 0.f);
}

template <int Kind>
__device__ __forceinline__ float4 fn_idx_key(const void* keys, long long block, int lane) {
    const long long i = block * 128 + lane;
    return make_float4(load(keys, Kind, i), load(keys, Kind, i + 32),
                       load(keys, Kind, i + 64), load(keys, Kind, i + 96));
}

// One query per wave. Keep its four heads across batches of eight keys and skip dead waves before loading either.
template <int Kind>
__device__ __forceinline__ void fn_idx_scores128(const float* q, const void* pooled, const int* complete, float* scores,
                                                int rows, int blocks, long long stride, int top,
                                                const void* row_pooled = nullptr, const int* pos0 = nullptr,
                                                int ratio = 1, int extra = 0) {
    const int tid = threadIdx.x, lane = tid & 7, group = (tid & 31) >> 3;
    const int tile = blocks <= 4096 ? 8 : 64;  // fp32Tile in flashnext_wmma.zig
    int x = blockIdx.x, y = blockIdx.y;
    if (rows == 64) {
        // Visit all eight row groups of a key tile together while its keys are in cache.
        const int id = y * gridDim.x + x;
        y = id % 8;
        x = id / 8;
    }
    // On short decode rows use two waves for the tile instead of leaving half the waves idle.
    const int w = tf::subwave_id(tid);
    const bool split = rows <= 4 && tile == 8;
    const int r = y * 8 + (split ? w / 2 : w), b0 = x * tile + (split ? (w % 2) * 4 : 0);
    if (r >= rows || b0 >= blocks) return;
    const int n = complete[r];
    if (n <= top || b0 >= n) return;
    const int base = pos0 ? pos0[0] / ratio : blocks;
    const int count = min(split ? 4 : tile, min(blocks, n) - b0);
    float4 query[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float* p = q + static_cast<long long>(r) * 512 + h * 128 + lane + i * 8;
            query[h][i] = make_float4(p[0], p[32], p[64], p[96]);
        }
    }

    const int prefix = min(count, base - b0);
    int j = 0;
#pragma unroll 1
    for (; j + 8 <= prefix; j += 8) {
        const int b = b0 + j + group;
        float4 a[4], z[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = fn_idx_key<Kind>(pooled, b, lane + i * 8);
            z[i] = fn_idx_key<Kind>(pooled, b + 4, lane + i * 8);
        }
        float first = 0.f, second = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            first += fn_idx_dot(query[h], a);
            second += fn_idx_dot(query[h], z);
        }
        if (lane == 0) {
            scores[r * stride + b] = first / sqrtf(128.f);
            scores[r * stride + b + 4] = second / sqrtf(128.f);
        }
    }
    // The last shared keys and the tree's per-row suffix may straddle a batch.
    for (j += group; j < count; j += 4) {
        const int b = b0 + j;
        if (b >= base && b - base >= extra) return;
        const long long slot = b < base ? b : static_cast<long long>(r) * extra + (b - base);
        float4 key[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            key[i] = fn_idx_key<Kind>(b < base ? pooled : row_pooled, slot, lane + i * 8);
        float total = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) total += fn_idx_dot(query[h], key);
        if (lane == 0) scores[r * stride + b] = total / sqrtf(128.f);
    }
}
#endif

// Generic wave w scores block 8 x + w for rows 8 y ..: the sum over heads of relu(q . key) / sqrt(dims).
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_idx_scores(const float* q, const void* pooled, const int* complete, float* scores, int kind, int rows, int heads,
                 int dims, int blocks, long long stride, int top) {
    constexpr int kMost = 8;
    // the block's rows of q, staged once for its eight waves when they fit
    constexpr int kStage = 512;
    __shared__ __align__(16) float qs[8 * kStage];
    const int lane = threadIdx.x & 31;
    const int b0 = blockIdx.x * kFnWaves, b = b0 + (threadIdx.x >> 5);
    const int r0 = blockIdx.y * 8, r1 = min(rows, r0 + 8);
#if defined(__gfx1151__) && TF_WAVE == 32
    if (heads == 4 && dims == 128 && (kind == 2 || kind == 1)) {
        if (kind == 2)
            fn_idx_scores128<2>(q, pooled, complete, scores, rows, blocks, stride, top);
        else
            fn_idx_scores128<1>(q, pooled, complete, scores, rows, blocks, stride, top);
        return;
    }
#endif
    bool tile = false;  // a graph launches over a bound of blocks: those no row scores read nothing
    if (b0 < blocks)
        for (int r = r0; r < r1; ++r) tile = tile || (complete[r] > top && b0 < complete[r]);
    if (!tile) return;
    const int width = heads * dims;
    const bool staged = width <= kStage;
    if (staged)
        for (int i = threadIdx.x; i < (r1 - r0) * width; i += kFnThreads)
            qs[i] = q[static_cast<long long>(r0) * width + i];
    __syncthreads();
    bool wanted = false;
    for (int r = r0; r < r1; ++r) wanted = wanted || (complete[r] > top && b < complete[r]);
    if (b >= blocks || !wanted) return;
    float key[kMost];
#pragma unroll
    for (int i = 0; i < kMost; ++i) {
        const int d = lane + 32 * i;
        key[i] = d < dims ? load(pooled, kind, static_cast<long long>(b) * dims + d) : 0.f;
    }
    const float norm = sqrtf(static_cast<float>(dims));
    for (int r = r0; r < r1; ++r) {
        if (complete[r] <= top || b >= complete[r]) continue;
        float total = 0.f;
        for (int h = 0; h < heads; ++h) {
            const float* qh = staged ? qs + ((r - r0) * heads + h) * dims
                                     : q + (static_cast<long long>(r) * heads + h) * dims;
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < kMost; ++i) {
                const int d = lane + 32 * i;
                if (d < dims) dot += qh[d] * key[i];
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor(dot, mask, 32);
            total += fmaxf(dot, 0.f);
        }
        if (lane == 0) scores[r * stride + b] = total / norm;
    }
}

// An order-keeping unsigned key of a float: larger floats, larger keys.
__device__ __forceinline__ unsigned fn_order(float v) {
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The block's exclusive prefix sum of one count a thread, and the total through `total`.
__device__ int fn_scan(int v, int* waves, int* total) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up(x, off, 32);
        if (lane >= off) x += y;
    }
    __syncthreads();
    if (lane == 31) waves[wave] = x;
    __syncthreads();
    if (wave == 0) {
        int w = lane < kSelectWaves ? waves[lane] : 0;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up(w, off, 32);
            if (lane >= off) w += y;
        }
        if (lane < kSelectWaves) waves[lane] = w;
    }
    __syncthreads();
    *total = waves[kSelectWaves - 1];
    return x - v + (wave > 0 ? waves[wave - 1] : 0);
}

// Keys a select thread holds in registers: covers up to 65,536 blocks (256K).
constexpr int kSelectHeld = 64;
#if defined(__gfx1151__) && TF_WAVE == 32
constexpr bool kStriped = true;
#else
constexpr bool kStriped = false;
#endif
constexpr int kHistograms = kStriped ? 8 : kSelectWaves;

__device__ __forceinline__ void fn_clear_stripes(int (*whist)[256], int t) {
    for (int i = t; i < kHistograms * 256; i += kSelectThreads) whist[i / 256][i % 256] = 0;
}

// Parallel 256-bin suffix scan over histograms `whist` to select the next radix byte of the top-k cut.
__device__ __forceinline__ void fn_suffix_cut(int (*whist)[256], int* hist, unsigned* cut_s, int* need_s,
                                              unsigned& prefix, int& need, int shift) {
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    int c = 0, x = 0;
    if (t < 256) {
#pragma unroll 4
        for (int w = 0; w < kHistograms; ++w) c += whist[w][255 - t];  // t's rank from the top bin down
        x = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up(x, off, 32);
            if (lane >= off) x += y;
        }
        if (lane == 31) hist[wave] = x;  // the 8 waves' totals
    }
    __syncthreads();
    if (t < 256) {
        int before = 0;
        for (int w = 0; w < wave; ++w) before += hist[w];
        const int incl = x + before, above = incl - c;  // blocks in bins above bin 255 - t, and with it
        if (incl >= need && above < need) {
            *cut_s = prefix | (static_cast<unsigned>(255 - t) << shift);
            *need_s = need - above;
        }
    }
    __syncthreads();
    prefix = *cut_s;
    need = *need_s;
}

// tf_fn_idx_select's held-key cut: per pass a bank of histograms, suffix-scanned over 256 bins.
__device__ __forceinline__ void fn_cut_held(const unsigned (&k)[kSelectHeld], int held, int top, int (*whist)[256],
                                            int* hist, unsigned* cut_s, int* need_s, unsigned& prefix, int& need) {
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int bank = kStriped ? wave % kHistograms : wave;
    unsigned mask = 0;
    prefix = 0;
    need = top;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if constexpr (kStriped) fn_clear_stripes(whist, t);
        else for (int i = lane; i < 256; i += 32) whist[wave][i] = 0;
        __syncthreads();
        // Skip empty groups of eight without dynamically indexing the register array.
        constexpr int batch = kStriped ? 8 : kSelectHeld;
#pragma unroll
        for (int j = 0; j < kSelectHeld; j += batch) {
            if (kStriped && j >= held) continue;
#pragma unroll
            for (int i = j; i < j + batch; ++i)
                if (i < held && (k[i] & mask) == prefix) atomicAdd(&whist[bank][(k[i] >> shift) & 255u], 1);
        }
        __syncthreads();
        fn_suffix_cut(whist, hist, cut_s, need_s, prefix, need, shift);
        mask |= 255u << shift;
    }
}

// A wave reads contiguous stripes. Each lane then owns two adjacent ballots in increasing block order.
struct FnIdxHits {
    unsigned long long above, equal;
    int start;
};

__device__ __forceinline__ FnIdxHits fn_idx_hits(const unsigned (&k)[kSelectHeld], unsigned cut, int chunk, int nb) {
    static_assert(kSelectHeld == 64);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int base = wave * 32 * chunk;
    FnIdxHits hits = {0, 0, base + lane * kSelectHeld};
#pragma unroll
    for (int j = 0; j < kSelectHeld; j += 8) {
        if (j >= chunk) continue;
#pragma unroll
        for (int i = j; i < j + 8; ++i) {
            const unsigned long long gt = tf::subwave_ballot(k[i] > cut);
            const unsigned long long eq = tf::subwave_ballot(k[i] == cut);
            if (lane == i / 2) {
                hits.above |= gt << (32 * (i % 2));
                hits.equal |= eq << (32 * (i % 2));
            }
        }
    }
    // Padded zeros must not count as ties, even when the cut itself is zero.
    const int valid = max(0, min(nb, base + 32 * chunk) - hits.start);
    const auto mask = valid >= 64 ? ~0ull : (1ull << valid) - 1;
    hits.above &= mask;
    hits.equal &= mask;
    return hits;
}

// Block r: past top complete blocks, the top best (ties: lower id) in block order, then the tail; else keys < ends.
extern "C" __global__ void __launch_bounds__(kSelectThreads)
tf_fn_idx_select(const float* scores, long long stride, const int* complete, const int* ends, int* keys,
                 long long key_stride, int* count, int* sparse, int top, int ratio) {
    __shared__ int hist[256];
    __shared__ int waves[kSelectWaves];
    __shared__ int whist[kHistograms][256];
    __shared__ unsigned cut_s;
    __shared__ int need_s;
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int nb = complete[r], end = ends[r];
    if (nb <= top) {
        if (t == 0) {
            count[r] = end;
            sparse[r] = 0;
        }
        return;
    }
    const float* sc = scores + r * stride;
    const int chunk = (nb + kSelectThreads - 1) / kSelectThreads;
    const int lo = min(nb, t * chunk), hi = min(nb, lo + chunk);
    unsigned prefix = 0;
    int need = top;
    unsigned k[kSelectHeld];
    const bool held = chunk <= kSelectHeld;
    const bool sc_aligned = (reinterpret_cast<unsigned long long>(sc) & 15ull) == 0;
    if (held && kStriped) {
        const int start = wave * 32 * chunk + lane;
        const int active = max(0, min(chunk, (nb + 31 - start) / 32));
#pragma unroll
        for (int j = 0; j < kSelectHeld; j += 8) {
            if (j >= chunk) continue;
#pragma unroll
            for (int i = j; i < j + 8; ++i) k[i] = i < active ? fn_order(sc[start + i * 32]) : 0u;
        }
        fn_cut_held(k, active, top, whist, hist, &cut_s, &need_s, prefix, need);
    } else if (held) {
        const bool vec4_ok = sc_aligned && ((lo & 3) == 0);
#pragma unroll
        for (int g = 0; g < kSelectHeld / 4; ++g) {
            const int p = lo + g * 4;
            if (vec4_ok && p + 4 <= hi) {
                const float4 v = *reinterpret_cast<const float4*>(sc + p);
                k[g * 4 + 0] = fn_order(v.x);
                k[g * 4 + 1] = fn_order(v.y);
                k[g * 4 + 2] = fn_order(v.z);
                k[g * 4 + 3] = fn_order(v.w);
            } else {
                k[g * 4 + 0] = p + 0 < hi ? fn_order(sc[p + 0]) : 0u;
                k[g * 4 + 1] = p + 1 < hi ? fn_order(sc[p + 1]) : 0u;
                k[g * 4 + 2] = p + 2 < hi ? fn_order(sc[p + 2]) : 0u;
                k[g * 4 + 3] = p + 3 < hi ? fn_order(sc[p + 3]) : 0u;
            }
        }
        fn_cut_held(k, hi - lo, top, whist, hist, &cut_s, &need_s, prefix, need);
    } else {
        unsigned mask = 0;
        const int nb4 = sc_aligned ? (nb & ~3) : 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            const int bank = kStriped ? wave % kHistograms : wave;
            if constexpr (kStriped) fn_clear_stripes(whist, t);
            else for (int i = lane; i < 256; i += 32) whist[wave][i] = 0;
            __syncthreads();
            for (int b = t * 4; b < nb4; b += kSelectThreads * 4) {
                const float4 v = *reinterpret_cast<const float4*>(sc + b);
                const unsigned k0 = fn_order(v.x), k1 = fn_order(v.y), k2 = fn_order(v.z), k3 = fn_order(v.w);
                if ((k0 & mask) == prefix) atomicAdd(&whist[bank][(k0 >> shift) & 255u], 1);
                if ((k1 & mask) == prefix) atomicAdd(&whist[bank][(k1 >> shift) & 255u], 1);
                if ((k2 & mask) == prefix) atomicAdd(&whist[bank][(k2 >> shift) & 255u], 1);
                if ((k3 & mask) == prefix) atomicAdd(&whist[bank][(k3 >> shift) & 255u], 1);
            }
            for (int b = nb4 + t; b < nb; b += kSelectThreads) {
                const unsigned kb = fn_order(sc[b]);
                if ((kb & mask) == prefix) atomicAdd(&whist[bank][(kb >> shift) & 255u], 1);
            }
            __syncthreads();
            fn_suffix_cut(whist, hist, &cut_s, &need_s, prefix, need, shift);
            mask |= 255u << shift;
        }
    }
    int above = 0, equal = 0;
    FnIdxHits hits;
    if (held && kStriped) {
        hits = fn_idx_hits(k, prefix, chunk, nb);
        above = __popcll(hits.above);
        equal = __popcll(hits.equal);
    } else if (held) {
#pragma unroll
        for (int i = 0; i < kSelectHeld; ++i)
            if (lo + i < hi) { above += k[i] > prefix; equal += k[i] == prefix; }
    } else {
        for (int b = lo; b < hi; ++b) {
            const unsigned kb = fn_order(sc[b]);
            above += kb > prefix;
            equal += kb == prefix;
        }
    }
    int above_total = 0, equal_total = 0;
    int pa = fn_scan(above, waves, &above_total);
    int pe = fn_scan(equal, waves, &equal_total);
    int out = pa + min(pe, need);
    int* row = keys + r * key_stride;
    if (held && kStriped) {
        // Keep only the lowest tied ids still needed, then consume both sets in block order.
        if (pe + equal <= need) {
            hits.above |= hits.equal;
        } else {
            while (hits.equal && pe < need) {
                hits.above |= hits.equal & -hits.equal;
                hits.equal &= hits.equal - 1;
                ++pe;
            }
        }
        while (hits.above) {
            const int b = hits.start + __ffsll(hits.above) - 1;
            for (int j = 0; j < ratio; ++j) row[out * ratio + j] = b * ratio + j;
            ++out;
            hits.above &= hits.above - 1;
        }
    } else if (held) {
#pragma unroll
        for (int i = 0; i < kSelectHeld; ++i) {
            if (lo + i >= hi) break;
            bool take = k[i] > prefix;
            if (k[i] == prefix) take = pe++ < need;
            if (!take) continue;
            for (int j = 0; j < ratio; ++j) row[out * ratio + j] = (lo + i) * ratio + j;
            ++out;
        }
    } else {
        for (int b = lo; b < hi; ++b) {
            const unsigned kb = fn_order(sc[b]);
            bool take = kb > prefix;
            if (kb == prefix) take = pe++ < need;
            if (!take) continue;
            for (int j = 0; j < ratio; ++j) row[out * ratio + j] = b * ratio + j;
            ++out;
        }
    }
    for (int kk = nb * ratio + t; kk < end; kk += kSelectThreads) row[top * ratio + kk - nb * ratio] = kk;
    if (t == 0) {
        count[r] = top * ratio + end - nb * ratio;
        sparse[r] = 1;
    }
}

}  // namespace
