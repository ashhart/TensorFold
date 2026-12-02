// Batched DFlash glue: stream-local convolution and rotary positions, then 256-key attention chunks.
#pragma once
struct DraftSegment { unsigned long long ring; long long begin, position; };

extern "C" __global__ void tf_q35d_dyn_conv_batch(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ DYN,
                                              const __nv_bfloat16* __restrict__ BASE, const __nv_bfloat16* __restrict__ RES,
                                              __nv_bfloat16* __restrict__ OUT, int D, int group, int branch, int block_rows) {
    const int t = blockIdx.x;
    const int groups = D / group;
    // grid (rows, channel blocks): a thread a channel, so a 16-row window fills the device instead of 16 blocks
    for (int c = blockIdx.y * blockDim.x + threadIdx.x; c < D; c += gridDim.y * blockDim.x) {
        const int g = c / group;
        float total = 0.0f;
#pragma unroll
        for (int l = 0; l < 2; l++) {
            if (t % block_rows - l < 0) continue;
            const float x = bf(X[(size_t)(t - l) * D + c]);
            total = rbf(total + rbf(bf(BASE[(branch * 2 + l) * D + c]) * x));
            total = rbf(total + rbf(bf(DYN[(size_t)t * (4 * groups) + (branch * 2 + l) * groups + g]) * x));
        }
        if (RES != nullptr) total = rbf(total + bf(RES[(size_t)t * D + c]));
        OUT[(size_t)t * D + c] = __float2bfloat16_rn(total);
    }
}

extern "C" __global__ void __launch_bounds__(32) tf_q35d_norm_rope_batch(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
                                                                     __nv_bfloat16* __restrict__ OUT, int heads, int stride, const DraftSegment* segments, int block_rows,
                                                                     float eps, float theta) {
    const int head = blockIdx.x % heads;
    const size_t m = blockIdx.x / heads;
    const int t = threadIdx.x;
    const __nv_bfloat16* x = X + m * stride + head * HD;
    float v[4], acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        v[i] = bf(x[4 * t + i]);
        acc += v[i] * v[i];
    }
    acc = warp_sum(acc);
    const float inv = rsqrtf(acc / (float)HD + eps);
    float n[4];
#pragma unroll
    for (int i = 0; i < 4; i++) n[i] = rbf(rbf(v[i] * inv) * bf(W[4 * t + i]));
    // the pair of lane element d is d + HD / 2: this lane's partner values come from the lane HD / 8 = 16 away
    const float pos = (float)(segments[m / block_rows].position + (long long)(m % block_rows));
    __nv_bfloat16* out = OUT + (m * heads + head) * HD;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int d = 4 * t + i;
        const float partner = __shfl_xor_sync(0xffffffffu, n[i], 16);
        const int j = d < HD / 2 ? d : d - HD / 2;
        const float angle = pos * powf(theta, -(float)j / (float)(HD / 2));
        float sn, cs;
        sincosf(angle, &sn, &cs);
        out[d] = __float2bfloat16_rn(d < HD / 2 ? n[i] * cs - partner * sn : n[i] * cs + partner * sn);
    }
}

// Remove each stream's pending row before the output head and selector; rows stay grouped by stream.
extern "C" __global__ void tf_q35d_mask_rows(const __nv_bfloat16* X, __nv_bfloat16* OUT, int D, int block_rows) {
    const int row = blockIdx.x, source = row / (block_rows - 1) * block_rows + 1 + row % (block_rows - 1);
    for (int c = threadIdx.x; c < D; c += blockDim.x) OUT[(size_t)row * D + c] = X[(size_t)source * D + c];
}

// 256 keys of one row, its stream's ring and block rows (causal: those up to its own) only; warp 0 merges the slices.
extern "C" __global__ void __launch_bounds__(128) tf_q35d_attn_partial(const __nv_bfloat16* Q,
        const __nv_bfloat16* KB, const __nv_bfloat16* VB, const DraftSegment* segments,
        int block_rows, int heads, int kv_heads, int W, int window, int layer, int chunks, int causal, float* PM, float* PL,
        float* PO) {
    constexpr int DPL = HD / 32, CHUNK = 256, WARPS = 4, SLICE = CHUNK / WARPS, PER = SLICE / 32, BATCH = 16;
    __shared__ float qs[HD];
    __shared__ float ps[CHUNK];
    __shared__ float wm[WARPS], wl[WARPS];
    __shared__ float wo[WARPS][HD];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m = blockIdx.x, h = blockIdx.y, chunk = blockIdx.z;
    const int stream = m / block_rows, local = m % block_rows;
    const DraftSegment sg = segments[stream];
    const int kvh = h / (heads / kv_heads), width = kv_heads * HD;
    const __nv_bfloat16* RK = reinterpret_cast<const __nv_bfloat16*>(sg.ring) + (size_t)layer * 2 * W * width;
    const __nv_bfloat16* RV = RK + (size_t)W * width;
    const long long first = max(sg.begin, sg.position + local - window + 1);
    const int ring_keys = (int)(sg.position - first), keys = ring_keys + (causal ? local + 1 : block_rows);
    const size_t slot = ((size_t)m * heads + h) * chunks + chunk;
    if (chunk * CHUNK >= keys) {  // past the stream's keys: an empty partial, which the merge skips
        if (threadIdx.x == 0) { PM[slot] = -INFINITY; PL[slot] = 0.0f; }
        return;
    }
    const int start = chunk * CHUNK + warp * SLICE, n = max(min(keys - start, SLICE), 0);  // this warp's keys
    const int ring0 = start < ring_keys ? (int)((first + start) % W) : 0;  // the slice's first ring row, then wrapping
    auto row_at = [&](int e) -> size_t {  // key start + e's element offset in the ring (RK, RV) or the block (KB, VB)
        const int index = start + e, wrapped = ring0 + e;
        const size_t row = index < ring_keys ? (size_t)(wrapped >= W ? wrapped - W : wrapped) : (size_t)(stream * block_rows + index - ring_keys);
        return (row * kv_heads + kvh) * HD;
    };
    for (int i = threadIdx.x; i < HD; i += 32 * WARPS) qs[i] = bf(Q[((size_t)m * heads + h) * HD + i]);
    __syncthreads();
    float mx = -INFINITY, score[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = lane + 32 * j;
        score[j] = -INFINITY;
        if (e >= n) continue;
        const int index = start + e;
        const uint4* k = reinterpret_cast<const uint4*>((index < ring_keys ? RK : KB) + row_at(e));
        float dot = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 kw[HD / 16];
#pragma unroll
            for (int c = 0; c < HD / 16; ++c) kw[c] = k[half * (HD / 16) + c];
#pragma unroll
            for (int c = 0; c < HD / 16; ++c) {
                const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw[c]);
#pragma unroll
                for (int i = 0; i < 8; ++i) dot = fmaf(qs[8 * (half * (HD / 16) + c) + i], bf(kb[i]), dot);
            }
        }
        score[j] = dot * rsqrtf((float)HD);
        mx = fmaxf(mx, score[j]);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const float p = lane + 32 * j < n ? __expf(score[j] - mx) : 0.0f;
        ps[warp * SLICE + lane + 32 * j] = p;
        sum += p;
    }
    sum = warp_sum(sum);
    __syncwarp();
    float o[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) o[i] = 0.0f;
    for (int e0 = 0; e0 < n; e0 += BATCH) {
        uint2 vw[BATCH];
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            const int index = start + e0 + b;
            if (e0 + b < n) vw[b] = *reinterpret_cast<const uint2*>((index < ring_keys ? RV : VB) + row_at(e0 + b) + lane * DPL);
        }
#pragma unroll
        for (int b = 0; b < BATCH; ++b) {
            if (e0 + b >= n) break;
            const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw[b]);
            const float p = ps[warp * SLICE + e0 + b];
#pragma unroll
            for (int i = 0; i < DPL; ++i) o[i] = fmaf(p, bf(vb[i]), o[i]);
        }
    }
    if (lane == 0) { wm[warp] = n > 0 ? mx : -INFINITY; wl[warp] = n > 0 ? sum : 0.0f; }
#pragma unroll
    for (int i = 0; i < DPL; ++i) wo[warp][lane * DPL + i] = o[i];
    __syncthreads();
    if (warp != 0) return;
    float top = -INFINITY;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) if (wl[w] > 0.0f) top = fmaxf(top, wm[w]);
    float total = 0.0f, out[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) out[i] = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        if (wl[w] == 0.0f) continue;
        const float scale = __expf(wm[w] - top);
        total = fmaf(wl[w], scale, total);
#pragma unroll
        for (int i = 0; i < DPL; ++i) out[i] = fmaf(wo[w][lane * DPL + i], scale, out[i]);
    }
    if (lane == 0) { PM[slot] = total > 0.0f ? top : -INFINITY; PL[slot] = total; }
#pragma unroll
    for (int i = 0; i < DPL; ++i) PO[slot * HD + lane * DPL + i] = out[i];
}

extern "C" __global__ void __launch_bounds__(32) tf_q35d_attn_merge(const float* PM, const float* PL,
        const float* PO, int heads, int chunks, __nv_bfloat16* OUT) {
    constexpr int DPL = HD / 32;
    const int lane = threadIdx.x, m = blockIdx.x, h = blockIdx.y;
    const size_t base = ((size_t)m * heads + h) * chunks;
    float mx = -INFINITY, sum = 0.0f, out[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) out[i] = 0.0f;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const size_t slot = base + chunk;
        if (PL[slot] == 0.0f) continue;
        const float next = fmaxf(mx, PM[slot]), a = __expf(mx - next), b = __expf(PM[slot] - next);
        sum = sum * a + PL[slot] * b;
#pragma unroll
        for (int i = 0; i < DPL; ++i) out[i] = fmaf(b, PO[slot * HD + lane * DPL + i], out[i] * a);
        mx = next;
    }
#pragma unroll
    for (int i = 0; i < DPL; ++i) OUT[((size_t)m * heads + h) * HD + lane * DPL + i] = __float2bfloat16_rn(out[i] / sum);
}

// TF_X_DRAFT_ATTN_KV: tf_q35d_attn_partial's partials, bit for bit, from one copy of the keys and values a block needs.
#include <cuda_pipeline_primitives.h>
namespace tf_q35d_kv {
constexpr int G = 4, TILE = 32, KPAD = HD + 8, CHUNK = 256, SLICE = 64;

template <int RG>
__device__ __forceinline__ void partial(const __nv_bfloat16* Q, const __nv_bfloat16* KB, const __nv_bfloat16* VB,
                                        const DraftSegment* segments, int block_rows, int heads, int kv_heads, int W, int window,
                                        int layer, int chunks, float* PM, float* PL, float* PO) {
    constexpr int P = RG * G, NT = 64 * RG, WARPS = NT / 32, SPAN = CHUNK + RG, DPL = HD / 32;
    static_assert(P == 2 * WARPS, "a warp owns two pairs of one row");
    __shared__ __align__(16) float qs[P][HD];
    __shared__ float ss[P][SPAN];
    __shared__ __align__(16) __nv_bfloat16 tile[2][TILE][KPAD];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int groups = block_rows / RG;
    const int stream = blockIdx.x / groups, l0 = (blockIdx.x % groups) * RG, kvh = blockIdx.y, chunk = blockIdx.z;
    const DraftSegment sg = segments[stream];
    const int width = kv_heads * HD;
    const __nv_bfloat16* RK = reinterpret_cast<const __nv_bfloat16*>(sg.ring) + (size_t)layer * 2 * W * width;
    const __nv_bfloat16* RV = RK + (size_t)W * width;
    // U: the block's first row's ring keys, then the block rows; row r's keys are U[off_r, u_len)
    const long long first0 = max(sg.begin, sg.position + l0 - window + 1);
    const int ring_u = (int)(sg.position - first0), u_len = ring_u + block_rows;
    // this warp's row (both its pairs) and the block's last row (the widest offset)
    const int r = (2 * warp) / G;
    const int off = (int)(max(sg.begin, sg.position + l0 + r - window + 1) - first0);
    const int keys = u_len - off;
    const int off_last = (int)(max(sg.begin, sg.position + l0 + RG - 1 - window + 1) - first0);
    const int lo = chunk * CHUNK, hi = min(lo + CHUNK + off_last, u_len);
    if (threadIdx.x < P) {  // rows whose chunk is past their keys: an empty partial (PM, PL only), as the old kernel
        const int rr = threadIdx.x / G;
        const int k = u_len - (int)(max(sg.begin, sg.position + l0 + rr - window + 1) - first0);
        if (chunk * CHUNK >= k) {
            const size_t slot = ((size_t)(stream * block_rows + l0 + rr) * heads + kvh * G + threadIdx.x % G) * chunks + chunk;
            PM[slot] = -INFINITY;
            PL[slot] = 0.0f;
        }
    }
    if (lo >= hi) return;
    const int n_tiles = (hi - lo + TILE - 1) / TILE;
    auto stage = [&](int t, const __nv_bfloat16* ring, const __nv_bfloat16* block) {  // async copy of tile t
        for (int i = threadIdx.x; i < TILE * (HD / 8); i += NT) {
            const int kk = i / (HD / 8), c = i % (HD / 8), u = lo + t * TILE + kk;
            if (u < hi) {
                const size_t row = u < ring_u ? (size_t)((first0 + u) % W) : (size_t)(stream * block_rows + u - ring_u);
                const __nv_bfloat16* src = (u < ring_u ? ring : block) + (row * kv_heads + kvh) * HD + 8 * c;
                __pipeline_memcpy_async(&tile[t & 1][kk][8 * c], src, 16);
            }
        }
        __pipeline_commit();
    };
    stage(0, RK, KB);
    for (int i = threadIdx.x; i < P * HD; i += NT) {
        const int p = i / HD, d = i % HD;
        const size_t m = (size_t)stream * block_rows + l0 + p / G;
        qs[p][d] = bf(Q[(m * heads + kvh * G + p % G) * HD + d]);
    }
    // scores: thread (key kk, pairs p0 and p0 + WARPS) of each tile, s = u - lo
    for (int t = 0; t < n_tiles; ++t) {
        if (t + 1 < n_tiles) stage(t + 1, RK, KB);
        else __pipeline_commit();
        __pipeline_wait_prior(1);
        __syncthreads();
        const int kk = threadIdx.x % TILE, p0 = threadIdx.x / TILE, s = t * TILE + kk;
        if (lo + s < hi) {
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
            for (int c = 0; c < HD / 8; ++c) {
                const uint4 kw = *reinterpret_cast<const uint4*>(&tile[t & 1][kk][8 * c]);
                const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d0 = fmaf(qs[p0][8 * c + i], bf(kb[i]), d0);
                    d1 = fmaf(qs[p0 + WARPS][8 * c + i], bf(kb[i]), d1);
                }
            }
            ss[p0][s] = d0 * rsqrtf((float)HD);
            ss[p0 + WARPS][s] = d1 * rsqrtf((float)HD);
        }
        __syncthreads();
    }
    stage(0, RV, VB);  // the first value tile flies while the softmax runs
    // softmax pieces: warp w owns pairs 2w, 2w + 1 (one row), each with its 4 slices, as the old block's 4 warps
    float wm[2][4], wl[2][4], o[2][4][DPL];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int p = 2 * warp + a;
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            const int start = chunk * CHUNK + sl * SLICE, n = max(min(keys - start, SLICE), 0);
            float mx = -INFINITY, score[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int e = lane + 32 * j;
                score[j] = -INFINITY;
                if (e >= n) continue;
                score[j] = ss[p][off + sl * SLICE + e];
                mx = fmaxf(mx, score[j]);
            }
#pragma unroll
            for (int q = 16; q; q >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, q));
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int e = lane + 32 * j;
                const float pe = e < n ? __expf(score[j] - mx) : 0.0f;
                if (e < n) ss[p][off + sl * SLICE + e] = pe;
                sum += pe;
            }
            sum = warp_sum(sum);
            wm[a][sl] = n > 0 ? mx : -INFINITY;
            wl[a][sl] = n > 0 ? sum : 0.0f;
#pragma unroll
            for (int i = 0; i < DPL; ++i) o[a][sl][i] = 0.0f;
        }
    }
    // values: each task adds its slice's keys in ascending order; a warp's two pairs share the row's keys
    for (int t = 0; t < n_tiles; ++t) {
        if (t + 1 < n_tiles) stage(t + 1, RV, VB);
        else __pipeline_commit();
        __pipeline_wait_prior(1);
        __syncthreads();
        const int t0 = t * TILE, t1 = min(t0 + TILE, hi - lo);
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            const int start = chunk * CHUNK + sl * SLICE, n = max(min(keys - start, SLICE), 0);
            const int b0 = max(t0, off + sl * SLICE), b1 = min(t1, off + sl * SLICE + n);
            for (int s = b0; s < b1; ++s) {
                const uint2 vw = *reinterpret_cast<const uint2*>(&tile[t & 1][s - t0][lane * DPL]);
                const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
                const float p0 = ss[2 * warp][s], p1 = ss[2 * warp + 1][s];
#pragma unroll
                for (int i = 0; i < DPL; ++i) {
                    const float v = bf(vb[i]);
                    o[0][sl][i] = fmaf(p0, v, o[0][sl][i]);
                    o[1][sl][i] = fmaf(p1, v, o[1][sl][i]);
                }
            }
        }
        __syncthreads();
    }
    if (chunk * CHUNK >= keys) return;
    // the old warp 0's merge of the 4 slices, per pair
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int p = 2 * warp + a;
        float top = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) if (wl[a][w] > 0.0f) top = fmaxf(top, wm[a][w]);
        float total = 0.0f, out[DPL];
#pragma unroll
        for (int i = 0; i < DPL; ++i) out[i] = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (wl[a][w] == 0.0f) continue;
            const float scale = __expf(wm[a][w] - top);
            total = fmaf(wl[a][w], scale, total);
#pragma unroll
            for (int i = 0; i < DPL; ++i) out[i] = fmaf(o[a][w][i], scale, out[i]);
        }
        const size_t slot = ((size_t)(stream * block_rows + l0 + r) * heads + kvh * G + p % G) * chunks + chunk;
        if (lane == 0) { PM[slot] = total > 0.0f ? top : -INFINITY; PL[slot] = total; }
#pragma unroll
        for (int i = 0; i < DPL; ++i) PO[slot * HD + lane * DPL + i] = out[i];
    }
}

// The same partials with 64-key tiles: a thread scores a key against 4 pairs; the next tile waits in registers.
template <int RG>
__device__ __forceinline__ void partial64(const __nv_bfloat16* Q, const __nv_bfloat16* KB, const __nv_bfloat16* VB,
                                          const DraftSegment* segments, int block_rows, int heads, int kv_heads, int W, int window,
                                          int layer, int chunks, float* PM, float* PL, float* PO) {
    constexpr int T64 = 64, P = RG * G, NT = 64 * RG, WARPS = NT / 32, SPAN = CHUNK + RG, DPL = HD / 32;
    constexpr int LOADS = T64 * (HD / 8) / NT, PPT = P * T64 / NT;  // uint4 a thread a tile; pairs a thread
    static_assert(P == 2 * WARPS && PPT == 4, "a warp owns two pairs of one row; a thread scores 4 pairs");
    __shared__ __align__(16) float qs[P][HD];
    __shared__ float ss[P][SPAN];
    __shared__ __align__(16) __nv_bfloat16 tile[T64][KPAD];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int groups = block_rows / RG;
    const int stream = blockIdx.x / groups, l0 = (blockIdx.x % groups) * RG, kvh = blockIdx.y, chunk = blockIdx.z;
    const DraftSegment sg = segments[stream];
    const int width = kv_heads * HD;
    const __nv_bfloat16* RK = reinterpret_cast<const __nv_bfloat16*>(sg.ring) + (size_t)layer * 2 * W * width;
    const __nv_bfloat16* RV = RK + (size_t)W * width;
    const long long first0 = max(sg.begin, sg.position + l0 - window + 1);
    const int ring_u = (int)(sg.position - first0), u_len = ring_u + block_rows;
    const int r = (2 * warp) / G;
    const int off = (int)(max(sg.begin, sg.position + l0 + r - window + 1) - first0);
    const int keys = u_len - off;
    const int off_last = (int)(max(sg.begin, sg.position + l0 + RG - 1 - window + 1) - first0);
    const int lo = chunk * CHUNK, hi = min(lo + CHUNK + off_last, u_len);
    if (threadIdx.x < P) {
        const int rr = threadIdx.x / G;
        const int k = u_len - (int)(max(sg.begin, sg.position + l0 + rr - window + 1) - first0);
        if (chunk * CHUNK >= k) {
            const size_t slot = ((size_t)(stream * block_rows + l0 + rr) * heads + kvh * G + threadIdx.x % G) * chunks + chunk;
            PM[slot] = -INFINITY;
            PL[slot] = 0.0f;
        }
    }
    if (lo >= hi) return;
    const int n_tiles = (hi - lo + T64 - 1) / T64;
    uint4 pre[LOADS];
    auto fetch = [&](int t, const __nv_bfloat16* ring, const __nv_bfloat16* block) {
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            const int i = threadIdx.x + j * NT, kk = i / (HD / 8), c = i % (HD / 8), u = lo + t * T64 + kk;
            if (u < hi) {
                const size_t row = u < ring_u ? (size_t)((first0 + u) % W) : (size_t)(stream * block_rows + u - ring_u);
                pre[j] = reinterpret_cast<const uint4*>((u < ring_u ? ring : block) + (row * kv_heads + kvh) * HD)[c];
            }
        }
    };
    auto put = [&]() {
#pragma unroll
        for (int j = 0; j < LOADS; ++j) {
            const int i = threadIdx.x + j * NT, kk = i / (HD / 8), c = i % (HD / 8);
            *reinterpret_cast<uint4*>(&tile[kk][8 * c]) = pre[j];
        }
    };
    fetch(0, RK, KB);
    for (int i = threadIdx.x; i < P * HD; i += NT) {
        const int p = i / HD, d = i % HD;
        const size_t m = (size_t)stream * block_rows + l0 + p / G;
        qs[p][d] = bf(Q[(m * heads + kvh * G + p % G) * HD + d]);
    }
    put();
    __syncthreads();
    const int kk = threadIdx.x % T64, pg = threadIdx.x / T64, pstep = NT / T64;
    for (int t = 0; t < n_tiles; ++t) {
        if (t + 1 < n_tiles) fetch(t + 1, RK, KB);
        const int s = t * T64 + kk;
        if (lo + s < hi) {
            float dd[PPT];
#pragma unroll
            for (int a = 0; a < PPT; ++a) dd[a] = 0.0f;
#pragma unroll
            for (int c = 0; c < HD / 8; ++c) {
                const uint4 kw = *reinterpret_cast<const uint4*>(&tile[kk][8 * c]);
                const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kw);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float kf = bf(kb[i]);
#pragma unroll
                    for (int a = 0; a < PPT; ++a) dd[a] = fmaf(qs[pg + a * pstep][8 * c + i], kf, dd[a]);
                }
            }
#pragma unroll
            for (int a = 0; a < PPT; ++a) ss[pg + a * pstep][s] = dd[a] * rsqrtf((float)HD);
        }
        __syncthreads();
        if (t + 1 < n_tiles) {
            put();
            __syncthreads();
        }
    }
    fetch(0, RV, VB);  // the first value tile flies while the softmax runs
    float wm[2][4], wl[2][4], o[2][4][DPL];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int p = 2 * warp + a;
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            const int start = chunk * CHUNK + sl * SLICE, n = max(min(keys - start, SLICE), 0);
            float mx = -INFINITY, score[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int e = lane + 32 * j;
                score[j] = -INFINITY;
                if (e >= n) continue;
                score[j] = ss[p][off + sl * SLICE + e];
                mx = fmaxf(mx, score[j]);
            }
#pragma unroll
            for (int q = 16; q; q >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, q));
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int e = lane + 32 * j;
                const float pe = e < n ? __expf(score[j] - mx) : 0.0f;
                if (e < n) ss[p][off + sl * SLICE + e] = pe;
                sum += pe;
            }
            sum = warp_sum(sum);
            wm[a][sl] = n > 0 ? mx : -INFINITY;
            wl[a][sl] = n > 0 ? sum : 0.0f;
#pragma unroll
            for (int i = 0; i < DPL; ++i) o[a][sl][i] = 0.0f;
        }
    }
    put();
    __syncthreads();
    for (int t = 0; t < n_tiles; ++t) {
        if (t + 1 < n_tiles) fetch(t + 1, RV, VB);
        const int t0 = t * T64, t1 = min(t0 + T64, hi - lo);
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
            const int start = chunk * CHUNK + sl * SLICE, n = max(min(keys - start, SLICE), 0);
            const int b0 = max(t0, off + sl * SLICE), b1 = min(t1, off + sl * SLICE + n);
#pragma unroll 4
            for (int s = b0; s < b1; ++s) {
                const uint2 vw = *reinterpret_cast<const uint2*>(&tile[s - t0][lane * DPL]);
                const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&vw);
                const float p0 = ss[2 * warp][s], p1 = ss[2 * warp + 1][s];
#pragma unroll
                for (int i = 0; i < DPL; ++i) {
                    const float v = bf(vb[i]);
                    o[0][sl][i] = fmaf(p0, v, o[0][sl][i]);
                    o[1][sl][i] = fmaf(p1, v, o[1][sl][i]);
                }
            }
        }
        __syncthreads();
        if (t + 1 < n_tiles) {
            put();
            __syncthreads();
        }
    }
    if (chunk * CHUNK >= keys) return;
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int p = 2 * warp + a;
        float top = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) if (wl[a][w] > 0.0f) top = fmaxf(top, wm[a][w]);
        float total = 0.0f, out[DPL];
#pragma unroll
        for (int i = 0; i < DPL; ++i) out[i] = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (wl[a][w] == 0.0f) continue;
            const float scale = __expf(wm[a][w] - top);
            total = fmaf(wl[a][w], scale, total);
#pragma unroll
            for (int i = 0; i < DPL; ++i) out[i] = fmaf(o[a][w][i], scale, out[i]);
        }
        const size_t slot = ((size_t)(stream * block_rows + l0 + r) * heads + kvh * G + p % G) * chunks + chunk;
        if (lane == 0) { PM[slot] = total > 0.0f ? top : -INFINITY; PL[slot] = total; }
#pragma unroll
        for (int i = 0; i < DPL; ++i) PO[slot * HD + lane * DPL + i] = out[i];
    }
}
}  // namespace tf_q35d_kv

#define TF_Q35D_KV_ARGS const __nv_bfloat16* Q, const __nv_bfloat16* KB, const __nv_bfloat16* VB, const DraftSegment* segments, \
    int block_rows, int heads, int kv_heads, int W, int window, int layer, int chunks, int causal, float* PM, float* PL, float* PO
// the switch's kernel: 2 rows a block (576 blocks of 128 threads for one 16-row stream)
extern "C" __global__ void __launch_bounds__(128) tf_q35d_attn_partial_kv(TF_Q35D_KV_ARGS) {
    tf_q35d_kv::partial<2>(Q, KB, VB, segments, block_rows, heads, kv_heads, W, window, layer, chunks, PM, PL, PO);
}
// 4 rows a block (288 blocks of 256 threads), for the duel
extern "C" __global__ void __launch_bounds__(256) tf_q35d_attn_partial_kv4(TF_Q35D_KV_ARGS) {
    tf_q35d_kv::partial<4>(Q, KB, VB, segments, block_rows, heads, kv_heads, W, window, layer, chunks, PM, PL, PO);
}
// 4 rows a block, 64-key tiles prefetched into registers (288 blocks of 256 threads)
extern "C" __global__ void __launch_bounds__(256) tf_q35d_attn_partial_kv64(TF_Q35D_KV_ARGS) {
    tf_q35d_kv::partial64<4>(Q, KB, VB, segments, block_rows, heads, kv_heads, W, window, layer, chunks, PM, PL, PO);
}
