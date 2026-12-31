#pragma once
#include "common.cuh"

namespace clef {
namespace fused_delta_detail {
// Fast tier: approximate exp and divide (a few FP32 ulp) ahead of the same BF16 roundings as the reference.
__device__ __forceinline__ float fast_silu(float u) { return __fdividef(u, 1.f + __expf(-u)); }
__device__ __forceinline__ float fast_sigmoid(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }
} // namespace fused_delta_detail
} // namespace clef

#include "delta_fused_chunks.cuh"  // uses the two above

// Fast tier: launches of the fused gated delta-net kernel and the drop-in for delta().
namespace clef {
namespace fused_delta_detail {
// The kernel at P CTAs a head, allowed its shared memory and, at P = 4, clusters of 12, past the portable 8.
template <int P> inline void configure(int device) {
    static int configured = -1;
    if (configured == device) return;
    CUDA_TRY(cudaFuncSetAttribute(chunks<P>, cudaFuncAttributeMaxDynamicSharedMemorySize, Layout<P>::smem_bytes));
    if (3 * P > 8) CUDA_TRY(cudaFuncSetAttribute(chunks<P>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    configured = device;
}

// Whether `device` (the current one) runs the clusters of `count` heads at P CTAs a head all at once, a CTA an SM.
template <int P> inline bool fits(int device, int sms, int count) {
    if (count / 2 * 3 * P > sms) return false;
    configure<P>(device);
    cudaLaunchAttribute cluster{};
    cluster.id = cudaLaunchAttributeClusterDimension;
    cluster.val.clusterDim.x = 3 * P;
    cluster.val.clusterDim.y = cluster.val.clusterDim.z = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(count / 2 * 3 * P);
    config.blockDim = dim3(threads);
    config.dynamicSmemBytes = Layout<P>::smem_bytes;
    config.attrs = &cluster;
    config.numAttrs = 1;
    int active = 0;
    const cudaError_t placed = cudaOccupancyMaxActiveClusters(&active, chunks<P>, &config);
    if (placed == cudaErrorInvalidClusterSize) {
        cudaGetLastError();  // answered here: a later launch's check must not see it
        return false;
    }
    CUDA_TRY(placed);
    return active >= count / 2;
}

// CTAs a head for `count` heads: the most (1, 2 or 4) that the current device fits.
inline int parts_for(int count) {
    static int last_device = -1, last_count = 0, parts = 0;
    int device = 0, sms = 0;
    CUDA_TRY(cudaGetDevice(&device));
    if (device == last_device && count == last_count) return parts;
    CUDA_TRY(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    parts = fits<4>(device, sms, count) ? 4 : fits<2>(device, sms, count) ? 2 : 1;
    last_device = device;
    last_count = count;
    return parts;
}

template <int P> inline void launch_parts(const B* packed, const B* kernel, const B* b, const B* a, const B* bias,
                                          const B* log_rate, const B* weight, B* z, unsigned char* share, int n, int h0,
                                          int count) {
    int device = 0;
    CUDA_TRY(cudaGetDevice(&device));
    configure<P>(device);
    chunks<P><<<count / 2 * 3 * P, threads, Layout<P>::smem_bytes>>>(packed, kernel, b, a, bias, log_rate, weight, z, share, n,
                                                              h0);
    CUDA_TRY(cudaGetLastError());
}

// parts_for(count) CTAs a head, a key head's 2 value heads a cluster; any number of parts gives the same bytes.
inline void launch(const B* packed, const B* kernel, const B* b, const B* a, const B* bias, const B* log_rate,
                   const B* weight, B* z, unsigned char* share, int n, int h0, int count) {
    // h0 and count even; `share` holds count / 2 * share_bytes.
    if (n < 1 || n > 8192) throw std::runtime_error("fused_delta: n out of range");
    if ((reinterpret_cast<uintptr_t>(packed) | reinterpret_cast<uintptr_t>(z)) & 7)
        throw std::runtime_error("fused_delta: packed and z must be 8-byte aligned");
    if (h0 < 0 || count < 1 || h0 + count > heads) throw std::runtime_error("fused_delta: heads out of range");
    if ((h0 | count) & 1) throw std::runtime_error("fused_delta: heads come in key-head pairs");
    const int parts = parts_for(count);
    if (parts == 1) launch_parts<1>(packed, kernel, b, a, bias, log_rate, weight, z, share, n, h0, count);
    else if (parts == 2) launch_parts<2>(packed, kernel, b, a, bias, log_rate, weight, z, share, n, h0, count);
    else launch_parts<4>(packed, kernel, b, a, bias, log_rate, weight, z, share, n, h0, count);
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
    // Value heads [h0, h0 + count), both even; a key-head pair reads only its columns; fewer heads take more CTAs.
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
        // Value heads h0.. take key heads h0/2..: bands of packed's columns for queries, keys and values.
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
        // Its z columns by its out_proj slice, every row; a BF16 reduce-scatter sums them into each rank's rows.
        auto* partial = c.alloc<B>(size_t(tokens->padded) * 2048);
        c.linear(z + h0 * dim, w("linear_attn.out_proj.weight") + h0 * dim, partial, n, 2048, count * dim, 4096, 4096, 2048);
        c.split.reduce_scatter(partial, out + size_t(tokens->row) * 2048, size_t(tokens->shard) * 2048);
        return;
    }
    c.linear(x, w("linear_attn.in_proj_qkv.weight"), packed, n, 8192, 2048);
    c.linear(x, w("linear_attn.in_proj_z.weight"), z, n, 4096, 2048);
    c.linear(x, w("linear_attn.in_proj_b.weight"), b, n, 32, 2048);
    c.linear(x, w("linear_attn.in_proj_a.weight"), a, n, 32, 2048);
    // Ranks of the exact split each run every head; only the token split above gives a rank its share of them.
    fused_delta(c, w, packed, z, b, a, n);
    // The output projection writes only rows [out_row, out_row + out_rows): a token split's own, by default all n.
    if (out_rows < 0) out_rows = n;
    c.linear(z + size_t(out_row) * 4096, w("linear_attn.out_proj.weight"), out + size_t(out_row) * 2048, out_rows, 2048,
             4096);
}
} // namespace clef
