// Exact FP32 Top-K (k <= 128) matching lanes/gpu_rule.zig key(v * inv_t) order (0-spill, sm_80..sm_121).
#pragma once

namespace mg_topk {

constexpr int kChunks = 32;
constexpr int kMaxChunkLen = 6400;  // 32 * 6400 = 204,800 >= 202,048 vocab
constexpr int kMaxMergeLen = 4096;  // 32 chunks * 128 max_k = 4,096
constexpr int kThreads = 256;

__device__ __forceinline__ uint32_t order_key(float v) {
    if (isnan(v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

}  // namespace mg_topk

// Pass 1: per-chunk exact top-k over FP32 logits in shared memory (grid = (chunks, rows), block = 256).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_topk_f32_p1(const float* __restrict__ logits, uint32_t* __restrict__ part_k,
                  uint32_t* __restrict__ part_i, int vocab, int rows, int chunks,
                  int k, float inv_t) {
    __shared__ uint32_t s_k[mg_topk::kMaxChunkLen];
    __shared__ uint32_t sg_k[8];
    __shared__ uint32_t sg_i[8];

    const int chunk = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (chunk >= chunks || r >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int per = (vocab + chunks - 1) / chunks;
    const int v0 = chunk * per;
    const int v1 = min(vocab, v0 + per);
    const int len = min(max(v1 - v0, 0), mg_topk::kMaxChunkLen);
    const float* row = logits + static_cast<int64_t>(r) * vocab;

    for (int off = tid; off < len; off += mg_topk::kThreads) {
        s_k[off] = mg_topk::order_key(__fmul_rn(row[v0 + off], inv_t));
    }
    __syncthreads();

    const int64_t out_base = (static_cast<int64_t>(r) * chunks + chunk) * k;
    const unsigned mask = 0xffffffffu;
    for (int m = 0; m < k; ++m) {
        uint32_t bk = 0u;
        uint32_t bi = 0xffffffffu;
        for (int off = tid; off < len; off += mg_topk::kThreads) {
            const uint32_t kv = s_k[off];
            const uint32_t id = static_cast<uint32_t>(off);
            if (kv > bk || (kv == bk && kv != 0u && id < bi)) {
                bk = kv;
                bi = id;
            }
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const uint32_t ok = __shfl_xor_sync(mask, bk, s);
            const uint32_t oi = __shfl_xor_sync(mask, bi, s);
            if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
                bk = ok;
                bi = oi;
            }
        }
        if (lane == 0) {
            sg_k[warp] = bk;
            sg_i[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t gk = sg_k[0];
            uint32_t gi = sg_i[0];
            for (int w = 1; w < 8; ++w) {
                if (sg_k[w] > gk || (sg_k[w] == gk && sg_k[w] != 0u && sg_i[w] < gi)) {
                    gk = sg_k[w];
                    gi = sg_i[w];
                }
            }
            part_k[out_base + m] = gk;
            part_i[out_base + m] = (gk != 0u && gi < static_cast<uint32_t>(len))
                                       ? static_cast<uint32_t>(v0) + gi
                                       : 0xffffffffu;
            if (gk != 0u && gi < static_cast<uint32_t>(len)) s_k[gi] = 0u;
        }
        __syncthreads();
    }
}

// Pass 2: merge chunk top-k winners into exact row top-k raw FP32 logits + token IDs (grid = (rows), block = 256).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_topk_f32_p2(const float* __restrict__ logits, const uint32_t* __restrict__ part_k,
                  const uint32_t* __restrict__ part_i, float* __restrict__ out_vals,
                  uint32_t* __restrict__ out_ids, int vocab, int rows, int n, int k) {
    __shared__ uint32_t s_k[mg_topk::kMaxMergeLen];
    __shared__ uint32_t s_i[mg_topk::kMaxMergeLen];
    __shared__ uint32_t sg_k[8];
    __shared__ uint32_t sg_i[8];
    __shared__ int sg_p[8];

    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int len = min(n, mg_topk::kMaxMergeLen);
    const int64_t base = static_cast<int64_t>(r) * n;
    const float* row = logits + static_cast<int64_t>(r) * vocab;

    for (int idx = tid; idx < len; idx += mg_topk::kThreads) {
        s_k[idx] = part_k[base + idx];
        s_i[idx] = part_i[base + idx];
    }
    __syncthreads();

    const unsigned mask = 0xffffffffu;
    for (int m = 0; m < k; ++m) {
        uint32_t bk = 0u;
        uint32_t bi = 0xffffffffu;
        int bp = -1;
        for (int idx = tid; idx < len; idx += mg_topk::kThreads) {
            const uint32_t kv = s_k[idx];
            const uint32_t id = s_i[idx];
            if (kv > bk || (kv == bk && kv != 0u && id < bi)) {
                bk = kv;
                bi = id;
                bp = idx;
            }
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const uint32_t ok = __shfl_xor_sync(mask, bk, s);
            const uint32_t oi = __shfl_xor_sync(mask, bi, s);
            const int op = __shfl_xor_sync(mask, bp, s);
            if (ok > bk || (ok == bk && ok != 0u && oi < bi)) {
                bk = ok;
                bi = oi;
                bp = op;
            }
        }
        if (lane == 0) {
            sg_k[warp] = bk;
            sg_i[warp] = bi;
            sg_p[warp] = bp;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t gk = sg_k[0];
            uint32_t gi = sg_i[0];
            int gp = sg_p[0];
            for (int w = 1; w < 8; ++w) {
                if (sg_k[w] > gk || (sg_k[w] == gk && sg_k[w] != 0u && sg_i[w] < gi)) {
                    gk = sg_k[w];
                    gi = sg_i[w];
                    gp = sg_p[w];
                }
            }
            const int64_t oidx = static_cast<int64_t>(r) * k + m;
            out_ids[oidx] = gi;
            out_vals[oidx] = (gk != 0u && gi < static_cast<uint32_t>(vocab)) ? row[gi] : -INFINITY;
            if (gp >= 0 && gp < len) s_k[gp] = 0u;
        }
        __syncthreads();
    }
}
