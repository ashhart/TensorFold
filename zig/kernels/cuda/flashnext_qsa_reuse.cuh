// Single-row Qwen4 MTP only. Keep the ordinary score reduction and selector as the miss path.
namespace mtp_qsa {
#include "flashnext_pages.cuh"
#include "flashnext_qsa_tile.cuh"
}

extern "C" __global__ void __launch_bounds__(256) fn_qsa_reuse_guard(
        const __nv_bfloat16* iq, const __nv_bfloat16* saved, int* hit, int count, int allow, int mode) { flashnext_pdl::enter();
    const auto* q = reinterpret_cast<const uint16_t*>(iq);
    const auto* a = reinterpret_cast<const uint16_t*>(saved);
    if (!allow || mode == 1) {
        if (threadIdx.x == 0) *hit = allow && mode == 1;
        return;
    }
    if (mode == 2) {
        __shared__ float diff[256];
        __shared__ float base[256];
        __shared__ int finite_words[256];
        float scale = 0.0f;
        int finite = 1;
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            const float x = __bfloat162float(iq[i]);
            const float y = __bfloat162float(saved[i]);
            finite &= isfinite(x) && isfinite(y);
            scale = fmaxf(scale, fmaxf(fabsf(x), fabsf(y)));
        }
        diff[threadIdx.x] = scale;
        finite_words[threadIdx.x] = finite;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                diff[threadIdx.x] = fmaxf(diff[threadIdx.x], diff[threadIdx.x + stride]);
                finite_words[threadIdx.x] &= finite_words[threadIdx.x + stride];
            }
            __syncthreads();
        }
        scale = diff[0];
        float d = 0.0f;
        float b = 0.0f;
        if (finite_words[0] && scale > 0.0f) {
            for (int i = threadIdx.x; i < count; i += blockDim.x) {
                const float x = __bfloat162float(iq[i]) / scale;
                const float y = __bfloat162float(saved[i]) / scale;
                const float delta = x - y;
                d += delta * delta;
                b += y * y;
            }
        }
        diff[threadIdx.x] = d;
        base[threadIdx.x] = b;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                diff[threadIdx.x] += diff[threadIdx.x + stride];
                base[threadIdx.x] += base[threadIdx.x + stride];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            *hit = finite_words[0] && diff[0] <= 0.0004f * base[0];
        }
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

// MTP reuse policies. HIT is produced on the same stream by fn_qsa_reuse_guard; hits copy only pooled IDs and rebuild the live tail.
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
