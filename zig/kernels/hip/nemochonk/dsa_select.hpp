#pragma once

#include "dsa_common.hpp"

namespace tf::nc::dsa {
namespace {
// One record per score sub-batch row, with the same 9216-byte allocation stride as cuda/kernels_seq.zig.
struct Selection {
    uint32_t hist[256], gt[stripes], eq[stripes];
    Cut cut;
    uint32_t reserved[9216 / sizeof(uint32_t) - 256 - 2 * stripes - 2];
};
static_assert(sizeof(Selection) == 9216);

struct Local {
    uint32_t hist[256], counts[8];
    Cut cut;
};

// The high byte is considered first, including the sign. Masked siblings never enter a histogram.
NC_INLINE void histogram(const float* scores, Row row, Part range, Cut cut, unsigned pass,
                         uint32_t* hist, unsigned t) {
    hist[t] = 0;
    __syncthreads();
    for (size_t j = range.begin + size_t(t); j < range.end; j += 256) {
        if (!visible(row, j)) continue;
        const unsigned key = ordered(scores[j]);
        if (cut.matches(key, pass)) atomicAdd(hist + digit(key, pass), 1u);
    }
    __syncthreads();
}

// Both counts fit in separate 16-bit fields even after summing all eight waves of one tile.
NC_INLINE unsigned counts(unsigned above, unsigned equal) {
    return __popc(above) | (__popc(equal) << 16);
}

NC_INLINE void emit(const float* scores, Row row, Part range, Cut cut, unsigned above, unsigned equal,
                    uint32_t* dst, uint32_t* votes, unsigned t) {
    const unsigned wave = tf::subwave_id(t), lane = t & 31, prior = (1u << lane) - 1;
    for (size_t base = range.begin; base < range.end; base += 256) {
        const size_t j = base + t;
        const bool live = j < range.end && visible(row, j);
        const uint32_t key = live ? ordered(scores[j]) : 0;
        const unsigned gt = tf::subwave_ballot(live && key > cut.prefix);
        const unsigned eq = tf::subwave_ballot(live && key == cut.prefix);
        if (lane == 0) votes[wave] = counts(gt, eq);
        __syncthreads();
        unsigned before = counts(gt & prior, eq & prior), all = 0;
#pragma unroll
        for (unsigned w = 0; w < 8; ++w) {
            if (w < wave) before += votes[w];
            all += votes[w];
        }
        const unsigned earlier = equal + (before >> 16);
        if (live && cut.take(key, earlier))
            dst[size_t(cut.offset(above + (before & 65535u), earlier))] = uint32_t(j);
        above += all & 65535u;
        equal += all >> 16;
        __syncthreads();
    }
}

NC_INLINE void single(const float* scores, Row row, uint32_t* dst, unsigned k, Local& s, unsigned t) {
    const unsigned n = visible_count(row);
    if (n <= k) {
        for (size_t j = t; j < n; j += 256) dst[j] = key_at(row, j);
        return;
    }
    const Part range{0, row.pos + 1};
    Cut cut{0, k};
    for (unsigned pass = 0; pass < 4; ++pass) {
        histogram(scores, row, range, cut, pass, s.hist, t);
        if (t == 0) {
            cut.select(s.hist, pass);
            s.cut = cut;
        }
        __syncthreads();
        cut = s.cut;
    }
    emit(scores, row, range, cut, 0, 0, dst, s.counts, t);
}
}  // namespace

// Grid (sub_rows), block 256. Scores are sub-batch local; metadata and output use the global row.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_ix_topk(const float* scores, const Row* rows, uint32_t* idx, Args a) {
    __shared__ Local s;
    const size_t local = blockIdx.x, r = size_t(a.row_base) + local;
    if (local >= a.rows) return;
    single(scores + local * a.slot_keys, rows[r], idx + r * a.topk, a.topk, s, threadIdx.x);
}

// Long decode schedule: init, four (hist, pick) pairs in pass order 0..3, count, scatter, on one stream.
// Init and pick use (sub_rows), the other launches use (64,sub_rows). Every block has 256 threads.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_ix_topk_init(const float* scores, const Row* rows, uint32_t* idx, Selection* scratch, Args a) {
    __shared__ Local s;
    const size_t local = blockIdx.x, r = size_t(a.row_base) + local;
    if (local >= a.rows) return;
    const unsigned t = threadIdx.x;
    const Row row = rows[r];
    const bool small = visible_count(row) <= 8192;
    if (t == 0) scratch[local].cut = {0, small ? 0u : a.topk};
    if (small) single(scores + local * a.slot_keys, row, idx + r * a.topk, a.topk, s, t);
    else scratch[local].hist[size_t(t)] = 0;
}

extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_ix_topk_hist(const float* scores, const Row* rows, Selection* scratch, Args a, uint32_t pass) {
    __shared__ uint32_t bins[256];
    const size_t local = blockIdx.y;
    if (local >= a.rows || pass >= 4 || !scratch[local].cut.quota) return;
    const Row row = rows[size_t(a.row_base) + local];
    const Part range = part(row.pos + 1, blockIdx.x, stripes);
    const unsigned t = threadIdx.x;
    histogram(scores + local * a.slot_keys, row, range, scratch[local].cut, pass, bins, t);
    if (bins[t]) atomicAdd(scratch[local].hist + size_t(t), bins[t]);
}

extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_ix_topk_pick(Selection* scratch, Args a, uint32_t pass) {
    __shared__ uint32_t bins[256];
    const size_t local = blockIdx.x, t = threadIdx.x;
    if (local >= a.rows || pass >= 4 || !scratch[local].cut.quota) return;
    bins[t] = scratch[local].hist[t];
    scratch[local].hist[t] = 0;
    __syncthreads();
    if (t == 0) {
        Cut cut = scratch[local].cut;
        cut.select(bins, pass);
        scratch[local].cut = cut;
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_ix_topk_count(const float* scores, const Row* rows, Selection* scratch, Args a) {
    __shared__ uint32_t gt[8], eq[8];
    const size_t local = blockIdx.y, stripe = blockIdx.x;
    if (local >= a.rows || !scratch[local].cut.quota) return;
    const Row row = rows[size_t(a.row_base) + local];
    const Part range = part(row.pos + 1, stripe, stripes);
    const unsigned t = threadIdx.x, wave = tf::subwave_id(t), lane = t & 31;
    const unsigned kth = scratch[local].cut.prefix;
    unsigned above = 0, equal = 0;
    for (size_t j = range.begin + size_t(t); j < range.end; j += 256) {
        if (!visible(row, j)) continue;
        const uint32_t key = ordered(scores[local * a.slot_keys + j]);
        above += key > kth;
        equal += key == kth;
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        above += __shfl_xor(above, mask, 32);
        equal += __shfl_xor(equal, mask, 32);
    }
    if (lane == 0) {
        gt[wave] = above;
        eq[wave] = equal;
    }
    __syncthreads();
    if (t == 0) {
        above = equal = 0;
        for (unsigned w = 0; w < 8; ++w) {
            above += gt[w];
            equal += eq[w];
        }
        scratch[local].gt[stripe] = above;
        scratch[local].eq[stripe] = equal;
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_nc_dsa_ix_topk_scatter(const float* scores, const Row* rows, uint32_t* idx, const Selection* scratch, Args a) {
    __shared__ uint32_t votes[8];
    const size_t local = blockIdx.y, stripe = blockIdx.x, r = size_t(a.row_base) + local;
    if (local >= a.rows || !scratch[local].cut.quota) return;
    const Row row = rows[r];
    const Part range = part(row.pos + 1, stripe, stripes);
    const Cut cut = scratch[local].cut;
    unsigned above = 0, equal = 0;
    for (size_t i = 0; i < stripe; ++i) {
        above += scratch[local].gt[i];
        equal += scratch[local].eq[i];
    }
    if (cut.offset(above, equal) >= a.topk) return;
    emit(scores + local * a.slot_keys, row, range, cut, above, equal, idx + r * a.topk, votes, threadIdx.x);
}
}  // namespace tf::nc::dsa
