#pragma once

#include "indexer.hpp"
#include "sparse.hpp"
#include "sparse_lanes.hpp"

// Flash Next tree-speculative verification and non-prefix keep kernels.
// Tree table layout: [rows][19] int32 = [parent (-1 at root), depth, needs_snap, anc[0..15]].

namespace {

constexpr int kFnTreeStride = 19;
constexpr int kFnTreeAnc = 3;
constexpr int kFnTreeMaxRows = 16;

struct FnTreePath {
    int len;
    int rows[kFnTreeMaxRows];
};

// Fused RMS norm and RoPE at `pos[r]`, writing cache at `slot[r]` (distinct per sibling in a tree).
extern "C" __global__ void __launch_bounds__(256)
tf_fn_qk_rope_slot(const void* src, int kind, long long s_row, int s_head, const float* weight, float eps, int rows,
                   int heads, int width, int rotary, float theta, const int* pos, const int* slot_ptr, float* wide,
                   void* cache, int total) {
    constexpr int kMost = 512 / 32;
    __shared__ float row_v[8][512];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int g = blockIdx.x * 8 + wave;
    const bool live = g < rows * heads;
    const int r = live ? g / heads : 0, h = live ? g % heads : 0;
    const long long at = r * s_row + static_cast<long long>(h) * s_head;
    float v[kMost];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kMost; ++j) {
        const int i = lane + 32 * j;
        v[j] = live && i < width ? load(src, kind, at + i) : 0.f;
        if (i < width) sum += v[j] * v[j];
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    const float inv = rsqrtf(__shfl(sum, 0, 32) / static_cast<float>(width) + eps);
#pragma unroll
    for (int j = 0; j < kMost; ++j) {
        const int i = lane + 32 * j;
        if (i < width) row_v[wave][i] = rounded(v[j] * inv * weight[i], kind);
    }
    __syncthreads();
    if (!live) return;
    const int p = pos[r];
    const int sl = slot_ptr != nullptr ? slot_ptr[r] : p;
    const int half = rotary >> 1;
    float* out = wide ? wide + static_cast<long long>(g) * width : nullptr;
    const long long slot = (static_cast<long long>(h) * total + sl) * width;
    auto put = [&](int i, float value) {
        value = rounded(value, kind);
        if (out) out[i] = value;
        if (cache) store(cache, kind, slot + i, value);
    };
    for (int i = lane; i < half; i += 32) {
        float freq = 1.f / powf(theta, static_cast<float>(i) / static_cast<float>(half));
        float ang = static_cast<float>(p) * freq;
        float c = cosf(ang);
        float sn = sinf(ang);
        float x1 = row_v[wave][i];
        float x2 = row_v[wave][half + i];
        put(i, x1 * c - x2 * sn);
        put(half + i, x1 * sn + x2 * c);
    }
    for (int i = rotary + lane; i < width; i += 32) put(i, row_v[wave][i]);
}

// Dilated causal PLE conv over a tree window: each tap reads the tail or the row's ancestor in `cin`.
extern "C" __global__ void tf_fn_ple_conv_tree(const void* cin, const float* weight, const void* gated, const void* h,
                                               void* out, const int* tree_tab, int kind, int rows, int width, int taps,
                                               int dilation) {
    const long long i = gid();
    if (i >= static_cast<long long>(rows) * width) return;
    const int r = static_cast<int>(i / width);
    const int c = static_cast<int>(i % width);
    const int tail_rows = dilation * (taps - 1);
    const int depth = tree_tab[r * kFnTreeStride + 1];
    float y = 0.f;
    for (int j = 0; j < taps; ++j) {
        const int pos = depth - tail_rows + dilation * j;
        const int src = pos < 0 ? tail_rows + pos : tail_rows + tree_tab[r * kFnTreeStride + kFnTreeAnc + pos];
        y = fmaf(weight[c * taps + j], load(cin, kind, static_cast<long long>(src) * width + c), y);
    }
    const float yb = rounded(y, kind);
    const float act = rounded(yb * rounded(sigmoid(yb), kind), kind);
    store(out, kind, i, load(h, kind, i) + rounded(load(gated, kind, i) + act, kind));
}

// Block (e, r): pools newly completed indexer block `base_b + e` along row r's ancestor path into `row_pooled`.
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_idx_pool_tree(const void* raw, void* row_pooled, const float* scale, const int* tree_tab, const int* pos0_ptr,
                    const int* complete, int kind, int dims, int ratio, int rotary, float theta, float eps,
                    int extra_blocks) {
    __shared__ float scratch[kFnWaves];
    __shared__ float normed[kFnThreads];
    const int e = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const int t_base = pos0_ptr[0];
    const int base_b = t_base / ratio;
    const int b = base_b + e;
    if (b >= complete[r]) return;
    float x = 0.f;
    if (d < dims) {
        float m = 0.f;
        for (int k = 0; k < ratio; ++k) {
            const int p = b * ratio + k;
            const int s = p < t_base ? p : t_base + tree_tab[r * kFnTreeStride + kFnTreeAnc + (p - t_base)];
            m += load(raw, kind, static_cast<long long>(s) * dims + d);
        }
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
    const long long slot = static_cast<long long>(r) * extra_blocks + e;
    store(row_pooled, kind, slot * dims + d, rounded(y, kind));
}

// Tree indexer scores: blocks < base_b read shared `pooled`; blocks >= base_b read per-row `row_pooled`.
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_idx_scores_tree(const float* q, const void* pooled, const void* row_pooled, const int* pos0_ptr,
                      const int* complete, float* scores, int kind, int rows, int heads, int dims, int blocks,
                      long long stride, int top, int ratio, int extra_blocks) {
    constexpr int kMost = 8;
    constexpr int kStage = 512;
    __shared__ __align__(16) float qs[8 * kStage];
    const int lane = threadIdx.x & 31;
    const int b0 = blockIdx.x * kFnWaves, b = b0 + (threadIdx.x >> 5);
    const int r0 = blockIdx.y * 8, r1 = min(rows, r0 + 8);
#if defined(__gfx1151__) && TF_WAVE == 32
    if (heads == 4 && dims == 128 && (kind == 2 || kind == 1)) {
        if (kind == 2)
            fn_idx_scores128<2>(q, pooled, complete, scores, rows, blocks, stride, top,
                                 row_pooled, pos0_ptr, ratio, extra_blocks);
        else
            fn_idx_scores128<1>(q, pooled, complete, scores, rows, blocks, stride, top,
                                 row_pooled, pos0_ptr, ratio, extra_blocks);
        return;
    }
#endif
    bool tile = false;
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
    const int base_b = pos0_ptr[0] / ratio;
    const bool shared_block = b < base_b;
    const int eb = b - base_b;
    if (!shared_block && eb >= extra_blocks) return;
    float key[kMost];
    if (shared_block) {
#pragma unroll
        for (int i = 0; i < kMost; ++i) {
            const int d = lane + 32 * i;
            key[i] = d < dims ? load(pooled, kind, static_cast<long long>(b) * dims + d) : 0.f;
        }
    }
    const float norm = sqrtf(static_cast<float>(dims));
    for (int r = r0; r < r1; ++r) {
        if (complete[r] <= top || b >= complete[r]) continue;
        if (!shared_block) {
            const long long rslot = static_cast<long long>(r) * extra_blocks + eb;
#pragma unroll
            for (int i = 0; i < kMost; ++i) {
                const int d = lane + 32 * i;
                key[i] = d < dims ? load(row_pooled, kind, rslot * dims + d) : 0.f;
            }
        }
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

// Sparse attention tree entrypoints (remap window keys >= t_base via ancestor table).
#define TF_FN_SPARSE_PARTS_TREE(Name, G)                                                                           \
    extern "C" __global__ void __launch_bounds__(kSparseWaves * 32) Name(                                          \
        const float* q, const void* k, const void* v, int cache_kind, const int* ids, long long id_stride,         \
        const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads, int dims,   \
        long long cap, float scale, int parts, const int* tree_tab, const int* t_base_ptr) {                       \
        sparse_parts<G, true>(q, k, v, cache_kind, ids, id_stride, count, sparse, parts_o, parts_ms, heads,        \
                              kv_heads, dims, cap, scale, parts, tree_tab, t_base_ptr);                            \
    }
TF_FN_SPARSE_PARTS_TREE(tf_fn_sparse_parts6_tree, 6)
TF_FN_SPARSE_PARTS_TREE(tf_fn_sparse_parts8_tree, 8)
TF_FN_SPARSE_PARTS_TREE(tf_fn_sparse_parts12_tree, 12)
#undef TF_FN_SPARSE_PARTS_TREE

#if defined(__gfx942__)
#define TF_FN_TREE_LANES_BOUND(G) __launch_bounds__((G) <= 8 ? 64 : 128)
#else
#define TF_FN_TREE_LANES_BOUND(G) __launch_bounds__((G) <= 8 ? 64 : 128, 4)
#endif

#define TF_FN_SPARSE_LANES_TREE(Name, G, K)                                                                        \
    extern "C" __global__ void TF_FN_TREE_LANES_BOUND(G) Name(                                     \
        const float* q, const void* k, const void* v, const int* ids, long long id_stride, const int* count,       \
        const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads, int dims, long long cap,      \
        float scale, int parts, const int* tree_tab, const int* t_base_ptr) {                                      \
        sparse_lanes<G, K, true>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, \
                                 cap, scale, parts, tree_tab, t_base_ptr);                                         \
    }
TF_FN_SPARSE_LANES_TREE(tf_fn_sparse_lanes6_f16_tree, 6, 1)
TF_FN_SPARSE_LANES_TREE(tf_fn_sparse_lanes6_bf16_tree, 6, 2)
TF_FN_SPARSE_LANES_TREE(tf_fn_sparse_lanes8_f16_tree, 8, 1)
TF_FN_SPARSE_LANES_TREE(tf_fn_sparse_lanes8_bf16_tree, 8, 2)
TF_FN_SPARSE_LANES_TREE(tf_fn_sparse_lanes12_f16_tree, 12, 1)
TF_FN_SPARSE_LANES_TREE(tf_fn_sparse_lanes12_bf16_tree, 12, 2)
#undef TF_FN_SPARSE_LANES_TREE
#undef TF_FN_TREE_LANES_BOUND

// Compacts sparse KV and raw indexer keys across all sparse layers along ascending `path` (path.rows[i] >= i).
extern "C" __global__ void __launch_bounds__(256)
tf_fn_tree_kv_keep(void* mem_base, long long sparse_bytes, long long kv_bytes, int kv_heads, int head_dim,
                   int index_dim, long long cap, int pos0, FnTreePath path) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    const int kv_width = kv_heads * head_dim;
    if (j >= kv_width && j >= index_dim) return;
    char* base = static_cast<char*>(mem_base) + static_cast<long long>(blockIdx.y) * sparse_bytes;
    uint16_t* k = reinterpret_cast<uint16_t*>(base);
    uint16_t* v = reinterpret_cast<uint16_t*>(base + kv_bytes);
    uint16_t* raw = reinterpret_cast<uint16_t*>(base + 2 * kv_bytes);
    const int h = j / head_dim, d = j % head_dim;
    for (int i = 1; i < path.len; ++i) {
        const int src = path.rows[i];
        if (src == i) continue;
        if (j < kv_width) {
            const long long from = (static_cast<long long>(h) * cap + pos0 + src) * head_dim + d;
            const long long to = (static_cast<long long>(h) * cap + pos0 + i) * head_dim + d;
            k[to] = k[from];
            v[to] = v[from];
        }
        if (j < index_dim) {
            raw[static_cast<long long>(pos0 + i) * index_dim + j] =
                raw[static_cast<long long>(pos0 + src) * index_dim + j];
        }
    }
}

// Updates the PLE conv tail from `cin` (old tail rows, then window rows) along kept `path`.
extern "C" __global__ void __launch_bounds__(256)
tf_fn_tree_tail_keep(const uint16_t* cin, uint16_t* tail_dst, int tail_rows, int width, FnTreePath path) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= width || t >= tail_rows) return;
    const int at = path.len - tail_rows + t;
    const int src_row = at < 0 ? tail_rows + at : tail_rows + path.rows[at];
    tail_dst[static_cast<long long>(t) * width + c] = cin[static_cast<long long>(src_row) * width + c];
}

// Copies every linear layer's conv tail (and optionally GDN state when `copy_state != 0`) from snapshot `last`.
extern "C" __global__ void __launch_bounds__(256)
tf_fn_tree_linear_keep(void* mem_linear_base, const void* window_base, int linear_count, int max_window,
                       long long conv_words, long long state_words, int last, int copy_state) {
    const int layer = blockIdx.y;
    if (layer >= linear_count) return;
    const long long linear_words = conv_words + state_words;
    uint32_t* dst_conv = static_cast<uint32_t*>(mem_linear_base) + static_cast<long long>(layer) * linear_words;
    const long long snap_idx = static_cast<long long>(layer) * max_window + last;
    const uint32_t* win = static_cast<const uint32_t*>(window_base);
    const uint32_t* src_conv = win + snap_idx * conv_words;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (long long i = tid; i < conv_words; i += stride) dst_conv[i] = src_conv[i];
    if (copy_state == 0) return;
    uint32_t* dst_state = dst_conv + conv_words;
    const uint32_t* src_state = win + static_cast<long long>(linear_count) * max_window * conv_words +
                                snap_idx * state_words;
    if (((reinterpret_cast<uintptr_t>(dst_state) | reinterpret_cast<uintptr_t>(src_state)) & 15u) == 0) {
        const long long state_vec = state_words / 4;
        uint4* dst4 = reinterpret_cast<uint4*>(dst_state);
        const uint4* src4 = reinterpret_cast<const uint4*>(src_state);
        for (long long i = tid; i < state_vec; i += stride) dst4[i] = src4[i];
        for (long long i = state_vec * 4 + tid; i < state_words; i += stride) dst_state[i] = src_state[i];
    } else {
        for (long long i = tid; i < state_words; i += stride) dst_state[i] = src_state[i];
    }
}

}  // namespace
