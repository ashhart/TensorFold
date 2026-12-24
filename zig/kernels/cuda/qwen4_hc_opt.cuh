// 0-ULP bit-exact HC norm/writeback-norm, 4-stream embed broadcast, and 128-block BF16 M=1 argmax.
#include "torch_ops/argmax_order.h"

// Fused HC RMSNorm for hidden=2048, streams=4 across any row count (0-ULP vs fn_hc_writeback0 + fn_hc_normalize_cols).
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_hc_norm_2048_4(
    const __nv_bfloat16* __restrict__ H, const float* __restrict__ SCALE,
    __nv_bfloat16* __restrict__ OUT, float eps) {
    constexpr int NC = 8, S = 4, D = 2048;
    __shared__ float red[NC][8][S];
    __shared__ float rinv[S];
    const int r = static_cast<int>(blockIdx.x), warp = threadIdx.x >> 5;
    float hv[NC][S];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int d = c * 256 + threadIdx.x;
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const long long at = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D + d;
            const float v = tf_glue::bf(H[at]);
            hv[c][s] = v;
            const float ss = tf_glue::warp_sum(__fmul_rn(v, v));
            if ((threadIdx.x & 31) == 0) red[c][warp][s] = ss;
        }
    }
    __syncthreads();
    if (threadIdx.x < S) {
        float all = 0.0f;
        for (int c = 0; c < NC; ++c) {
            float total = 0.0f;
            for (int w = 0; w < 8; ++w) total = __fadd_rn(total, red[c][w][threadIdx.x]);
            all = __fadd_rn(all, total);
        }
        rinv[threadIdx.x] = tf_common::rms_scale(all, D, eps);
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const int col = s * D + c * 256 + threadIdx.x;
            OUT[static_cast<long long>(r) * S * D + col] =
                __float2bfloat16_rn(__fmul_rn(__fmul_rn(hv[c][s], rinv[s]), SCALE[col]));
        }
}

// Fused in-place branch writeback + next boundary HC RMSNorm for hidden=2048, streams=4 (0-ULP exact).
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_hc_writeback_norm_2048_4(
    unsigned short* __restrict__ H, const unsigned short* __restrict__ BR,
    const unsigned short* __restrict__ INJ, const float* __restrict__ SCALE,
    unsigned short* __restrict__ NORM, int round_mid, float eps) {
    constexpr int NC = 8, S = 4, D = 2048;
    __shared__ float red[NC][8][S];
    __shared__ float rinv[S];
    const int r = static_cast<int>(blockIdx.x), warp = threadIdx.x >> 5;
    unsigned short inj_s[S];
#pragma unroll
    for (int s = 0; s < S; ++s) inj_s[s] = INJ[static_cast<long long>(r) * S + s];
    float hv[NC][S];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int d = c * 256 + threadIdx.x;
        const unsigned short br = BR[static_cast<long long>(r) * D + d];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const long long at = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D + d;
            const unsigned short updated = tf_hc_branch(H[at], br, inj_s[s], round_mid);
            H[at] = updated;
            const float v = tf_wo_bf(updated);
            hv[c][s] = v;
            const float ss = tf_glue::warp_sum(__fmul_rn(v, v));
            if ((threadIdx.x & 31) == 0) red[c][warp][s] = ss;
        }
    }
    __syncthreads();
    if (threadIdx.x < S) {
        float all = 0.0f;
        for (int c = 0; c < NC; ++c) {
            float total = 0.0f;
            for (int w = 0; w < 8; ++w) total = __fadd_rn(total, red[c][w][threadIdx.x]);
            all = __fadd_rn(all, total);
        }
        rinv[threadIdx.x] = tf_common::rms_scale(all, D, eps);
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const int col = s * D + c * 256 + threadIdx.x;
            NORM[static_cast<long long>(r) * S * D + col] =
                __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(hv[c][s], rinv[s]), SCALE[col])));
        }
}

// Broadcast single-stream [rows, 2048] bf16 embeddings to [rows, 4, 2048] using uint4 loads/stores.
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_embed_broadcast(
    const uint4* __restrict__ src, uint4* __restrict__ dst) {
    const size_t r = static_cast<size_t>(blockIdx.x);
    const uint4 v = src[r * 256ull + threadIdx.x];
    uint4* row = dst + r * 1024ull + threadIdx.x;
#pragma unroll
    for (int s = 0; s < 4; ++s) row[s * 256ull] = v;
}

// Warp reduction for exact NaN and lowest-column tie ordering matching tf_argmax_rows_i32_kernel.
__device__ __forceinline__ TFMaxCandidate qwen4_max_warp(TFMaxCandidate c) {
    for (int off = 16; off != 0; off >>= 1) {
        TFMaxCandidate o;
        o.key = __shfl_down_sync(0xffffffffu, c.key, off);
        o.nan = __shfl_down_sync(0xffffffffu, c.nan, off);
        const uint32_t lo = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(c.column), off);
        const uint32_t hi = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(c.column >> 32), off);
        o.column = (static_cast<uint64_t>(hi) << 32) | lo;
        c = tf_max_pick(c, o);
    }
    return c;
}

// Multi-block BF16 M=1 exact-order argmax stage 1 (0-ULP bit-exact with tf_argmax_rows_i32_kernel).
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_argmax_bf16_part(
    const unsigned short* __restrict__ input, TFMaxCandidate* __restrict__ parts, int vocab) {
    TFMaxCandidate cand = tf_max_empty();
    const int n_blocks = static_cast<int>(gridDim.x);
    const int bid = static_cast<int>(blockIdx.x);
    const int vec_n = vocab >> 3;
    const int per = (vec_n + n_blocks - 1) / n_blocks;
    const int v0 = bid * per;
    const int v1 = min(vec_n, v0 + per);
    const uint4* vecs = reinterpret_cast<const uint4*>(input);
    for (int v = v0 + threadIdx.x; v < v1; v += 256) {
        const uint4 q = vecs[v];
        const uint32_t ws[4] = {q.x, q.y, q.z, q.w};
        const uint64_t col = static_cast<uint64_t>(v) * 8ull;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            cand = tf_max_pick(cand, tf_max_bits(ws[j] << 16, col + 2 * j));
            cand = tf_max_pick(cand, tf_max_bits(ws[j] & 0xffff0000u, col + 2 * j + 1));
        }
    }
    if (bid == n_blocks - 1) {
        for (int c = (vec_n << 3) + threadIdx.x; c < vocab; c += 256)
            cand = tf_max_pick(cand, tf_max_bits(static_cast<uint32_t>(input[c]) << 16, static_cast<uint64_t>(c)));
    }
    cand = qwen4_max_warp(cand);
    __shared__ TFMaxCandidate sh[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = cand;
    __syncthreads();
    if (warp == 0) {
        cand = lane < 8 ? sh[lane] : tf_max_empty();
        cand = qwen4_max_warp(cand);
        if (lane == 0) parts[bid] = cand;
    }
}

// Multi-block BF16 M=1 exact-order argmax stage 2 (reduces up to 128 partial candidates to int32).
extern "C" __global__ void __launch_bounds__(128) tf_qwen4_argmax_bf16_final(
    const TFMaxCandidate* __restrict__ parts, int count, int32_t* __restrict__ out) {
    TFMaxCandidate cand = threadIdx.x < count ? parts[threadIdx.x] : tf_max_empty();
    cand = qwen4_max_warp(cand);
    __shared__ TFMaxCandidate sh[4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = cand;
    __syncthreads();
    if (warp == 0) {
        cand = lane < 4 ? sh[lane] : tf_max_empty();
        cand = qwen4_max_warp(cand);
        if (lane == 0) out[0] = static_cast<int32_t>(cand.column);
    }
}

// 4-block (1 CTA/stream) 256-thread 1-barrier 0-ULP bit-exact writeback + HC RMSNorm (4x SM parallelism).
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_hc_writeback_norm_2048_4_fast(
    unsigned short* __restrict__ H, const unsigned short* __restrict__ BR,
    const unsigned short* __restrict__ INJ, const float* __restrict__ SCALE,
    unsigned short* __restrict__ NORM, int round_mid, float eps) {
    constexpr int S = 4, D = 2048;
    __shared__ float red[8];
    const int s = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31);
    const unsigned short inj_s = __ldg(INJ + static_cast<long long>(r) * S + s);
    float hv[8];
    float total_c = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int d = c * 256 + w * 32 + lane;
        const unsigned short br = __ldg(BR + static_cast<long long>(r) * D + d);
        const long long at = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D + d;
        const unsigned short updated = tf_hc_branch(H[at], br, inj_s, round_mid);
        H[at] = updated;
        const float v = tf_wo_bf(updated);
        hv[w] = v;
        total_c = __fadd_rn(total_c, tf_glue::warp_sum(__fmul_rn(v, v)));
    }
    if (lane == 0) red[c] = total_c;
    __syncthreads();
    float all = 0.0f;
#pragma unroll
    for (int ci = 0; ci < 8; ++ci) all = __fadd_rn(all, red[ci]);
    const float ri = tf_common::rms_scale(all, D, eps);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int col = s * D + c * 256 + w * 32 + lane;
        NORM[static_cast<long long>(r) * S * D + col] =
            __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(hv[w], ri), __ldg(SCALE + col))));
    }
}

// Vectorized 8-bf16/thread 0-ULP HC pointwise for wide prefill (128-bit I/O, in-place safe).
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_hc_pointwise_vec(
    const unsigned short* x, const unsigned short* __restrict__ branch,
    const unsigned short* __restrict__ gate, unsigned short* out,
    int rows, int hidden, int streams, int op, int round_mid, int gate_stride, int gate_dim) {
    const int d8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int d = d8 * 8;
    if (d >= hidden) return;
    if (op == 0) {
        const int rs = static_cast<int>(blockIdx.y);
        const int row = rs / streams, s = rs - row * streams;
        if (row >= rows) return;
        const size_t xoff = (static_cast<size_t>(rs) * hidden + d) >> 3;
        const size_t boff = (static_cast<size_t>(row) * hidden + d) >> 3;
        const uint4 xq = reinterpret_cast<const uint4*>(x)[xoff];
        const uint4 bq = __ldg(reinterpret_cast<const uint4*>(branch) + boff);
        const unsigned short gv = __ldg(gate + static_cast<size_t>(row) * streams + s);
        const unsigned xs[4] = { xq.x, xq.y, xq.z, xq.w };
        const unsigned bs[4] = { bq.x, bq.y, bq.z, bq.w };
        unsigned os[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned short o0 = tf_hc_branch(static_cast<unsigned short>(xs[j] & 0xffffu), static_cast<unsigned short>(bs[j] & 0xffffu), gv, round_mid);
            const unsigned short o1 = tf_hc_branch(static_cast<unsigned short>(xs[j] >> 16), static_cast<unsigned short>(bs[j] >> 16), gv, round_mid);
            os[j] = static_cast<unsigned>(o0) | (static_cast<unsigned>(o1) << 16);
        }
        reinterpret_cast<uint4*>(out)[xoff] = make_uint4(os[0], os[1], os[2], os[3]);
    } else {
        const int row = static_cast<int>(blockIdx.y);
        if (row >= rows) return;
        const size_t xoff = (static_cast<size_t>(row) * hidden + d) >> 3;
        const uint4 xq = reinterpret_cast<const uint4*>(x)[xoff];
        const size_t at = (gate_dim > 0)
            ? static_cast<size_t>(row) * gate_stride + static_cast<size_t>(d / gate_dim) * (2 * gate_dim) + gate_dim + (d % gate_dim)
            : static_cast<size_t>(row) * hidden + d;
        const uint4 bq = __ldg(reinterpret_cast<const uint4*>(branch + at));
        const unsigned xs[4] = { xq.x, xq.y, xq.z, xq.w };
        const unsigned bs[4] = { bq.x, bq.y, bq.z, bq.w };
        unsigned os[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned short o0 = tf_hc_output_gate(static_cast<unsigned short>(xs[j] & 0xffffu), static_cast<unsigned short>(bs[j] & 0xffffu), round_mid);
            const unsigned short o1 = tf_hc_output_gate(static_cast<unsigned short>(xs[j] >> 16), static_cast<unsigned short>(bs[j] >> 16), round_mid);
            os[j] = static_cast<unsigned>(o0) | (static_cast<unsigned>(o1) << 16);
        }
        reinterpret_cast<uint4*>(out)[xoff] = make_uint4(os[0], os[1], os[2], os[3]);
    }
}
