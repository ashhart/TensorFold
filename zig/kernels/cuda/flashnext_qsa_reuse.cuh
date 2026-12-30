// Single-row Qwen4 MTP only. Keep the ordinary score reduction and selector as the miss path.
namespace mtp_qsa {
#include "flashnext_pages.cuh"
#include "flashnext_qsa_tile.cuh"
}

extern "C" __global__ void __launch_bounds__(256) fn_qsa_reuse_guard(
        const __nv_bfloat16* iq, const __nv_bfloat16* saved, int* hit, int count, int allow) { flashnext_pdl::enter();
    const auto* q = reinterpret_cast<const uint16_t*>(iq);
    const auto* a = reinterpret_cast<const uint16_t*>(saved);
    if (!allow) {
        if (threadIdx.x == 0) *hit = 0;
        return;
    }
    int mismatch = 0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) mismatch |= q[i] != a[i];
    const int different = __syncthreads_or(mismatch);
    if (threadIdx.x == 0) *hit = !different;
}

extern "C" __global__ void __launch_bounds__(256) fn_qsa_scores_reuse(
        const __nv_bfloat16* iq, const __nv_bfloat16* pooled, const int* pos, float* scores,
        const int* hit, int nb, int allow, mtp_qsa::Pg pg) { flashnext_pdl::enter();
    if (allow && *hit) return;
    if (pg.pt) mtp_qsa::qsa_tile::scores_body<8, 4, true>(iq, pooled, pos, scores, nb, 4, 512, 1, pg);
    else mtp_qsa::qsa_tile::scores_body<8, 4, false>(iq, pooled, pos, scores, nb, 4, 512, 1, pg);
}

// Exact MTP reuse. HIT is produced on the same stream by fn_qsa_reuse_guard; hits copy only pooled IDs and rebuild the live tail.
extern "C" __global__ void __launch_bounds__(1024) fn_qsa_select_reuse(const float* sc,
                                                                         const __nv_bfloat16* IQ,
                                                                         const int* pos0, int* ids,
                                                                         int* nkr, int* spr,
                                                                         int* anchor_ids,
                                                                         __nv_bfloat16* anchor_query,
                                                                         const int* hit, int nb, int idw,
                                                                         int top, int ratio, int query_count, int allow,
                                                                         int* trace_hit) { flashnext_pdl::enter();
    const int r = blockIdx.x;
    const int end = pos0[0] + r + 1;
    const int complete = end / ratio;
    if (threadIdx.x == 0 && trace_hit) *trace_hit = 0;
    if (complete <= top) {
        if (threadIdx.x == 0) {
            nkr[r] = end;
            spr[r] = 0;
        }
        return;
    }
    int* out = ids + static_cast<long long>(r) * idw;
    // The runtime borrows spr for hit. Finish reading it before any warp overwrites spr.
    const int reuse_hit = threadIdx.x == 0 && allow && *hit != 0;
    const int reuse = __syncthreads_or(reuse_hit);
    if (threadIdx.x == 0 && trace_hit) *trace_hit = reuse;
    if (reuse) {
        for (int i = threadIdx.x; i < top * ratio; i += blockDim.x) out[i] = anchor_ids[i];
        for (int i = threadIdx.x; i < ratio; i += blockDim.x) {
            const int tail = ratio * complete + i;
            if (tail < end) out[top * ratio + i] = tail;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            nkr[r] = top * ratio + end - ratio * complete;
            spr[r] = 1;
        }
        return;
    }
    fn_qsa_select_body(sc, pos0, ids, nkr, spr, nb, idw, top, ratio);
    __syncthreads();
    for (int i = threadIdx.x; i < top * ratio; i += blockDim.x) anchor_ids[i] = out[i];
    auto* current_query = reinterpret_cast<const uint16_t*>(IQ);
    auto* saved_query = reinterpret_cast<uint16_t*>(anchor_query);
    for (int i = threadIdx.x; i < query_count; i += blockDim.x) saved_query[i] = current_query[i];
}
