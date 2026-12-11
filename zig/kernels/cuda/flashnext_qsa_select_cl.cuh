// fn_qsa_select over a cluster of CTAs a row, histograms added through DSMEM: integer counts, so its exact bytes.
#include <cooperative_groups.h>

constexpr int kQsaClMax = 8;  // CTAs a cluster (the portable maximum)

// A radix pass's histogram of the slice's keys under the cut so far: one shared add a warp a distinct bin.
__device__ __forceinline__ void fn_qsa_hist_slice(const float* row, int lo, int hi, int p, uint32_t cut, int* hist) {
    const int shift = 24 - 8 * p, lane = threadIdx.x & 31;
    constexpr int U = 8;  // a thread's keys in flight before their adds
    for (int b0 = lo; b0 < hi; b0 += U * blockDim.x) {
        float v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int b = b0 + u * blockDim.x + threadIdx.x;
            v[u] = b < hi ? row[b] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int b = b0 + u * blockDim.x + threadIdx.x;
            const uint32_t k = fn_qsa_key(v[u]);
            const bool in = b < hi && (p == 0 || (k >> (shift + 8)) == (cut >> (shift + 8)));
            const unsigned act = __ballot_sync(0xffffffffu, in);
            if (in) {
                const int d = static_cast<int>((k >> shift) & 0xFF);
                const unsigned peers = __match_any_sync(act, d);
                if (lane == __ffs(peers) - 1) atomicAdd(&hist[d], __popc(peers));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(1024) fn_qsa_select_cl(const float* sc, const int* pos0, int* ids,
                                                                    int* nkr, int* spr, int nb, int idw, int top,
                                                                    int ratio) {
    flashnext_pdl::enter();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    __shared__ int hist[2][256];
    __shared__ int tot[256];
    __shared__ int warp_sums[32];
    __shared__ int ex[2];  // this CTA's keys above the cut and equal to it, read by the cluster
    __shared__ uint32_t cut_s;
    __shared__ int need_s;
    const int CL = static_cast<int>(cl.num_blocks()), rank = static_cast<int>(cl.block_rank());
    const int r = blockIdx.y;
    const int end = *pos0 + r + 1;
    const int complete = end / ratio;
    if (complete <= top) {  // the whole cluster leaves together: no barrier waits on a CTA that left
        if (rank == 0 && threadIdx.x == 0) {
            nkr[r] = end;
            spr[r] = 0;
        }
        return;
    }
    const float* row = sc + static_cast<long long>(r) * nb;
    int* out = ids + static_cast<long long>(r) * idw;
    const int per = (complete + CL - 1) / CL;
    const int lo = min(complete, rank * per), hi = min(complete, lo + per);
    uint32_t cut = 0;
    int need = top;
    for (int p = 0; p < 4; ++p) {
        int* h = hist[p & 1];
        for (int i = threadIdx.x; i < 256; i += blockDim.x) h[i] = 0;
        __syncthreads();
        fn_qsa_hist_slice(row, lo, hi, p, cut, h);
        cl.sync();  // every slice's histogram is in; the last pass's other buffer is no longer read
        for (int i = threadIdx.x; i < 256; i += blockDim.x) {
            int sum = 0;
            for (int x = 0; x < CL; ++x) sum += cl.map_shared_rank(h, x)[i];
            tot[i] = sum;
        }
        __syncthreads();
        if (threadIdx.x < 32) fn_qsa_bin_cut(tot, need, cut, 24 - 8 * p, &cut_s, &need_s);
        __syncthreads();
        cut = cut_s;
        need = need_s;
        __syncthreads();
    }
    // the slice's warp runs, as fn_qsa_select splits a whole row
    const int lane = threadIdx.x & 31;
    const int warps = static_cast<int>(blockDim.x) >> 5, warp = threadIdx.x >> 5;
    const int steps = (hi - lo + 32 * warps - 1) / (32 * warps);
    const int w0 = lo + warp * steps * 32;
    const unsigned below = (1u << lane) - 1u;
    int na = 0, ne = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < hi ? fn_qsa_key(row[b]) : 0u;
        na += __popc(__ballot_sync(0xffffffffu, b < hi && k > cut));
        ne += __popc(__ballot_sync(0xffffffffu, b < hi && k == cut));
    }
    int ne_cta = 0, na_cta = 0;
    const int eq_in = __shfl_sync(0xffffffffu, fn_block_scan(lane == 0 ? ne : 0, warp_sums, &ne_cta), 0) - ne;
    fn_block_scan(lane == 0 ? na : 0, warp_sums, &na_cta);
    if (threadIdx.x == 0) {
        ex[0] = na_cta;
        ex[1] = ne_cta;
    }
    cl.sync();
    int eq_before = 0, place_before = 0;  // the slices before this one: equal keys, and picks
    for (int x = 0; x < rank; ++x) {
        const int* rx = cl.map_shared_rank(ex, x);
        const int xa = rx[0], xe = rx[1];
        place_before += xa + max(0, min(xe, need - eq_before));
        eq_before += xe;
    }
    cl.sync();  // no distributed shared memory read after this: CTAs may leave
    const int take = max(0, min(ne, need - (eq_before + eq_in)));
    const int mine = na + take;
    int total = 0;
    int place =
        place_before + __shfl_sync(0xffffffffu, fn_block_scan(lane == 0 ? mine : 0, warp_sums, &total), 0) - mine;
    int eq_seen = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < hi ? fn_qsa_key(row[b]) : 0u;
        const unsigned eq = __ballot_sync(0xffffffffu, b < hi && k == cut);
        const bool chosen = b < hi && (k > cut || (k == cut && eq_seen + __popc(eq & below) < take));
        const unsigned ch = __ballot_sync(0xffffffffu, chosen);
        if (chosen) {
            const int at = place + __popc(ch & below);
            for (int j = 0; j < ratio; ++j) out[at * ratio + j] = b * ratio + j;
        }
        place += __popc(ch);
        eq_seen += __popc(eq);
    }
    if (rank == 0) {
        if (threadIdx.x < ratio) {
            const int tail = ratio * complete + threadIdx.x;
            if (tail < end) out[top * ratio + threadIdx.x] = tail;
        }
        if (threadIdx.x == 0) {
            nkr[r] = top * ratio + end - ratio * complete;
            spr[r] = 1;
        }
    }
#else
    __trap();  // launched only on sm_90 and later (clusters)
#endif
}
