#pragma once
#include "delta_fused_chunks.cuh"

// Fast tier: launches of the fused gated delta-net kernel and the drop-in for delta().
namespace clef {
namespace fused_delta_detail {
// CTAs a head for `count` heads: the most (1, 2 or 4) whose clusters, 3P CTAs a key head, fit the SMs one CTA each.
inline int parts_for(int count) {
    static int sms = 0;
    if (!sms) CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    int p = 1;
    while (p < 4 && count / 2 * 3 * p * 2 <= sms) p *= 2;
    return p;
}

template <int P> inline void launch_parts(const B* packed, const B* kernel, const B* b, const B* a, const B* bias,
                                          const B* log_rate, const B* weight, B* z, unsigned char* share, int n, int h0,
                                          int count) {
    static bool configured = false;
    if (!configured) {
        CUDA_TRY(cudaFuncSetAttribute(chunks<P>, cudaFuncAttributeMaxDynamicSharedMemorySize, Layout<P>::smem_bytes));
        // Clusters of 3P: 12 at P = 4, past the portable 8 (GB10 runs four at once, one a 12-SM GPC).
        if (3 * P > 8) CUDA_TRY(cudaFuncSetAttribute(chunks<P>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        configured = true;
    }
    chunks<P><<<count / 2 * 3 * P, threads, Layout<P>::smem_bytes>>>(packed, kernel, b, a, bias, log_rate, weight, z, share, n,
                                                              h0);
    CUDA_TRY(cudaGetLastError());
}

// `parts` CTAs a head (1, 2, 4; 0: by head count), a key head's 2 value heads a cluster; any `parts`, the same bytes.
inline void launch(const B* packed, const B* kernel, const B* b, const B* a, const B* bias, const B* log_rate,
                   const B* weight, B* z, unsigned char* share, int n, int h0, int count, int parts = 0) {
    // h0 and count even; `share` holds count / 2 * share_bytes.
    if (n < 1 || n > 8192) throw std::runtime_error("fused_delta: n out of range");
    if ((reinterpret_cast<uintptr_t>(packed) | reinterpret_cast<uintptr_t>(z)) & 7)
        throw std::runtime_error("fused_delta: packed and z must be 8-byte aligned");
    if (h0 < 0 || count < 1 || h0 + count > heads) throw std::runtime_error("fused_delta: heads out of range");
    if ((h0 | count) & 1) throw std::runtime_error("fused_delta: heads come in key-head pairs");
    if (!parts) parts = parts_for(count);
    if (parts == 1) launch_parts<1>(packed, kernel, b, a, bias, log_rate, weight, z, share, n, h0, count);
    else if (parts == 2) launch_parts<2>(packed, kernel, b, a, bias, log_rate, weight, z, share, n, h0, count);
    else if (parts == 4) launch_parts<4>(packed, kernel, b, a, bias, log_rate, weight, z, share, n, h0, count);
    else throw std::runtime_error("fused_delta: parts must be 1, 2 or 4");
}
} // namespace fused_delta_detail

namespace fused_delta_detail {
// The kernel reads conv weights 16 bytes at a time; copy them to aligned scratch if the checkpoint binding is not.
inline const B* aligned_conv(Ctx& c, const Weights& w) {
    const B* kernel = w("linear_attn.conv1d.weight");
    if (reinterpret_cast<uintptr_t>(kernel) % 16 == 0) return kernel;
    B* copy = c.alloc<B>(8192 * 4);
    CUDA_TRY(cudaMemcpyAsync(copy, kernel, 8192 * 4 * sizeof(B), cudaMemcpyDeviceToDevice));
    return copy;
}
} // namespace fused_delta_detail

// Replaces delta()'s chunk loop: from the four projections, gates z in place exactly where finish() writes it.
static inline void fused_delta(Ctx& c, const Weights& w, const B* packed, B* z, const B* b, const B* a, int n,
                               int h0 = 0, int count = fused_delta_detail::heads) {
    using namespace fused_delta_detail;  // one launch a layer, a little scratch, no host sync
    // Value heads [h0, h0 + count), both even; a key-head pair reads only its columns; fewer heads, more CTAs each.
    const B* kernel = aligned_conv(c, w);
    auto* share = c.alloc<unsigned char>(size_t(count / 2) * share_bytes);
    launch(packed, kernel, b, a, w("linear_attn.dt_bias"), w("linear_attn.A_log"), w("linear_attn.norm.weight"), z, share,
           n, h0, count);
}

// Drop-in for delta(): same projections and out_proj, fused chunk recurrence; with `tokens`, split by heads.
static inline void delta_fused(Ctx& c, const Weights& w, const B* x, B* out, int n, int out_row = 0, int out_rows = -1,
                               const Tokens* tokens = nullptr) {
    B *packed = c.alloc<B>(size_t(n) * 8192), *z = c.alloc<B>(size_t(n) * 4096);
    B *b = c.alloc<B>(size_t(n) * 32), *a = c.alloc<B>(size_t(n) * 32);
    if (tokens) {
        // This rank projects only its share of the value heads (and their key heads) and runs their recurrence.
        using namespace fused_delta_detail;
        const int count = heads / c.split.world, h0 = c.split.rank * count;
        const B* qkv = w("linear_attn.in_proj_qkv.weight");
        const B* zw = w("linear_attn.in_proj_z.weight");
        // Queries and keys of value heads h0.. are key heads h0/2..; then the values: three bands of packed's columns.
        const int from[3] = {h0 / 2 * dim, 2048 + h0 / 2 * dim, 4096 + h0 * dim};
        const int width[3] = {count / 2 * dim, count / 2 * dim, count * dim};
        // x holds only this rank's rows: their projections run while the other rows arrive on the gather stream.
        auto project = [&](int row, int rows) {
            if (rows <= 0) return;
            const B* xr = x + size_t(row) * 2048;
            for (int i = 0; i < 3; ++i)
                c.linear(xr, qkv + size_t(from[i]) * 2048, packed + size_t(row) * 8192 + from[i], rows, width[i], 2048, 0,
                         0, 8192);
            c.linear(xr, zw + size_t(h0) * dim * 2048, z + size_t(row) * 4096 + h0 * dim, rows, count * dim, 2048, 0, 0,
                     4096);
        };
        c.split.begin();
        c.split.all_gather(const_cast<B*>(x), size_t(tokens->shard) * 4096, c.split.stream);
        project(tokens->row, tokens->rows);
        c.split.join();
        project(0, tokens->row);
        project(tokens->row + tokens->rows, n - tokens->row - tokens->rows);
        c.linear(x, w("linear_attn.in_proj_b.weight"), b, n, 32, 2048);
        c.linear(x, w("linear_attn.in_proj_a.weight"), a, n, 32, 2048);
        fused_delta(c, w, packed, z, b, a, n, h0, count);
        // Its z columns by its out_proj slice, every row; a BF16 reduce-scatter sums those into each rank's own rows.
        auto* partial = c.alloc<B>(size_t(tokens->padded) * 2048);
        c.linear(z + h0 * dim, w("linear_attn.out_proj.weight") + h0 * dim, partial, n, 2048, count * dim, 4096, 4096, 2048);
        c.split.reduce_scatter(partial, out + size_t(tokens->row) * 2048, size_t(tokens->shard) * 2048);
        return;
    }
    // Exact split: all heads on every rank; one block walks each head's chunks in turn, so fewer would not be faster.
    c.linear(x, w("linear_attn.in_proj_qkv.weight"), packed, n, 8192, 2048);
    c.linear(x, w("linear_attn.in_proj_z.weight"), z, n, 4096, 2048);
    c.linear(x, w("linear_attn.in_proj_b.weight"), b, n, 32, 2048);
    c.linear(x, w("linear_attn.in_proj_a.weight"), a, n, 32, 2048);
    // Split ranks each run it whole: one block walks a head's chunks in turn, so fewer heads would not finish sooner.
    fused_delta(c, w, packed, z, b, a, n);
    // The output projection writes only rows [out_row, out_row + out_rows): a token split's own rows, all n by default.
    if (out_rows < 0) out_rows = n;
    c.linear(z + size_t(out_row) * 4096, w("linear_attn.out_proj.weight"), out + size_t(out_row) * 2048, out_rows, 2048,
             4096);
}
} // namespace clef
