// Fast HC norms/writeback, coalesced M=1 qmmf HC, BM=64 narrow GEMM, embed broadcast, GDN b+a, and argmax.
#include "torch_ops/argmax_order.h"

// Fused HC RMSNorm for hidden=2048, streams=4 across any prefill or decode row count (0-ULP vs 2-pass HC norm).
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

// Coalesced split-8 M=1 HC down (qmmf BF16 layout, 256x8192) -> part[256][8] + optional row-major inject (4x8192).
extern "C" __global__ void __launch_bounds__(128) tf_qwen4_hcn_downinj_qmmf_m1(
    const unsigned short* __restrict__ x, const uint2* __restrict__ w_qmmf, float* __restrict__ part,
    const unsigned short* __restrict__ gate_w, unsigned short* __restrict__ gates) {
    const int bid = static_cast<int>(blockIdx.x), w = threadIdx.x >> 5, q_lane = threadIdx.x & 31;
    __shared__ float red[4][8];
    if (bid < 256) {
        const int tile = bid >> 3, split = bid & 7;
        const int bn = tile >> 3, jj = tile & 7;
        const int r8 = q_lane >> 2, t = q_lane & 3;
        float acc = 0.0f;
#pragma unroll 4
        for (int gi = 0; gi < 16; ++gi) {
            const int g = split * 16 + gi;
            const uint2 v = w_qmmf[((((size_t)bn * 128 + g) * 8 + jj) * 4 + w) * 32 + q_lane];
            const int col0 = g * 64 + w * 16 + 2 * t;
            const uint32_t x01 = *reinterpret_cast<const uint32_t*>(x + col0);
            const uint32_t x89 = *reinterpret_cast<const uint32_t*>(x + col0 + 8);
            acc = __fmaf_rn(tf_wo_bf(v.x & 0xffffu), tf_wo_bf(x01 & 0xffffu), acc);
            acc = __fmaf_rn(tf_wo_bf(v.x >> 16), tf_wo_bf(x01 >> 16), acc);
            acc = __fmaf_rn(tf_wo_bf(v.y & 0xffffu), tf_wo_bf(x89 & 0xffffu), acc);
            acc = __fmaf_rn(tf_wo_bf(v.y >> 16), tf_wo_bf(x89 >> 16), acc);
        }
        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
        acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
        if (t == 0) red[w][r8] = acc;
        __syncthreads();
        if (threadIdx.x < 8) {
            const float sum = __fadd_rn(__fadd_rn(red[0][threadIdx.x], red[1][threadIdx.x]),
                                        __fadd_rn(red[2][threadIdx.x], red[3][threadIdx.x]));
            part[(tile * 8 + threadIdx.x) * 8 + split] = sum;
        }
        return;
    }
    const int col = bid - 256;
    const uint4* wv = reinterpret_cast<const uint4*>(gate_w) + static_cast<size_t>(col) * 1024ull;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < 1024; i += 128) {
        const uint4 ww = wv[i], xx = xv[i];
        acc = __fmaf_rn(tf_wo_bf(ww.x & 0xffffu), tf_wo_bf(xx.x & 0xffffu), acc);
        acc = __fmaf_rn(tf_wo_bf(ww.x >> 16), tf_wo_bf(xx.x >> 16), acc);
        acc = __fmaf_rn(tf_wo_bf(ww.y & 0xffffu), tf_wo_bf(xx.y & 0xffffu), acc);
        acc = __fmaf_rn(tf_wo_bf(ww.y >> 16), tf_wo_bf(xx.y >> 16), acc);
        acc = __fmaf_rn(tf_wo_bf(ww.z & 0xffffu), tf_wo_bf(xx.z & 0xffffu), acc);
        acc = __fmaf_rn(tf_wo_bf(ww.z >> 16), tf_wo_bf(xx.z >> 16), acc);
        acc = __fmaf_rn(tf_wo_bf(ww.w & 0xffffu), tf_wo_bf(xx.w & 0xffffu), acc);
        acc = __fmaf_rn(tf_wo_bf(ww.w >> 16), tf_wo_bf(xx.w >> 16), acc);
    }
    acc = tf_glue::warp_sum(acc);
    if (q_lane == 0) red[w][0] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float sum = __fadd_rn(__fadd_rn(red[0][0], red[1][0]), __fadd_rn(red[2][0], red[3][0]));
        gates[col] = tf_hc_activation(tf_wo_round(sum), 4, 1);
    }
}

// Fused M=1 HC split-8 reduce + activation + up (qmmf BF16 layout, 8192x256) + hcMix across 4 streams.
extern "C" __global__ void __launch_bounds__(128) tf_qwen4_hcn_upmix_qmmf_m1(
    const float* __restrict__ part, const uint2* __restrict__ w_qmmf,
    const unsigned short* __restrict__ normed, unsigned short* __restrict__ mixed) {
    __shared__ uint32_t sx2[128];
    __shared__ float terms[4][8];
    {
        const float* p0 = part + static_cast<size_t>(threadIdx.x * 2) * 8;
        const float* p1 = p0 + 8;
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s0 = __fadd_rn(s0, p0[k]);
            s1 = __fadd_rn(s1, p1[k]);
        }
        const uint32_t a0 = tf_hc_activation(tf_wo_round(s0), 4, 0);
        const uint32_t a1 = tf_hc_activation(tf_wo_round(s1), 4, 0);
        sx2[threadIdx.x] = a0 | (a1 << 16);
    }
    __syncthreads();
    const int bn_ch = static_cast<int>(blockIdx.x) >> 3, jj = static_cast<int>(blockIdx.x) & 7;
    const int s = threadIdx.x >> 5, q_lane = threadIdx.x & 31, r8 = q_lane >> 2, t = q_lane & 3;
    const int bn = s * 32 + bn_ch;
    float acc = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint2 v = w_qmmf[((((size_t)bn * 4 + g) * 8 + jj) * 4 + kt) * 32 + q_lane];
            const int col2 = g * 32 + kt * 8 + t;
            const uint32_t x01 = sx2[col2], x89 = sx2[col2 + 4];
            acc = __fmaf_rn(tf_wo_bf(v.x & 0xffffu), tf_wo_bf(x01 & 0xffffu), acc);
            acc = __fmaf_rn(tf_wo_bf(v.x >> 16), tf_wo_bf(x01 >> 16), acc);
            acc = __fmaf_rn(tf_wo_bf(v.y & 0xffffu), tf_wo_bf(x89 & 0xffffu), acc);
            acc = __fmaf_rn(tf_wo_bf(v.y >> 16), tf_wo_bf(x89 >> 16), acc);
        }
    }
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
    acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
    if (t == 0) {
        const int ch = static_cast<int>(blockIdx.x) * 8 + r8;
        terms[s][r8] = tf_glue::hc_mix_term(tf_wo_bf(tf_wo_round(acc)), tf_wo_bf(normed[static_cast<size_t>(s) * 2048 + ch]));
    }
    __syncthreads();
    if (threadIdx.x < 8) {
        float sum = 0.0f;
#pragma unroll
        for (int st = 0; st < 4; ++st) sum = __fadd_rn(sum, terms[st][threadIdx.x]);
        mixed[static_cast<int>(blockIdx.x) * 8 + threadIdx.x] =
            __bfloat16_as_ushort(__float2bfloat16_rn(__fdiv_rn(sum, 4.0f)));
    }
}

// BM=64 BN=32 BK=64 BF16 Tensor Core GEMM for narrow row-major matrices (1 <= N <= 64, K % 64 == 0).
extern "C" __global__ void __launch_bounds__(128) tf_qwen4_bf16_narrow_gemm(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out, int M, int N, int K) {
#if __CUDA_ARCH__ >= 800
    __shared__ __align__(16) unsigned short sx[64][72];
    __shared__ __align__(16) unsigned short sw[32][72];
    const int m0 = static_cast<int>(blockIdx.x) * 64, n0 = static_cast<int>(blockIdx.y) * 32;
    const int n_rem = min(32, N - n0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int rx = tid >> 3, cx = tid & 7, m_local = warp * 16;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 64) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = s * 16 + rx;
            *reinterpret_cast<uint4*>(&sx[r][cx * 8]) = (m0 + r < M)
                ? *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m0 + r) * K + k0 + cx * 8)
                : make_uint4(0, 0, 0, 0);
        }
        const int n_pad = (n_rem + 7) & ~7;
        for (int rw = rx; rw < n_pad; rw += 16) {
            *reinterpret_cast<uint4*>(&sw[rw][cx * 8]) = (rw < n_rem)
                ? *reinterpret_cast<const uint4*>(w + static_cast<size_t>(n0 + rw) * K + k0 + cx * 8)
                : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int koff = ks * 16 + 2 * t;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sx[m_local + g][koff]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sx[m_local + g + 8][koff]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sx[m_local + g][koff + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sx[m_local + g + 8][koff + 8]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt * 8 < n_rem) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sw[nt * 8 + g][koff]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sw[nt * 8 + g][koff + 8]);
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        __syncthreads();
    }
    const int row0 = m0 + m_local + g, row1 = row0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (nt * 8 >= n_rem) break;
        const int col0 = n0 + nt * 8 + 2 * t;
        if (row0 < M) {
            if (col0 < N) out[static_cast<size_t>(row0) * N + col0] = tf_wo_round(acc[nt][0]);
            if (col0 + 1 < N) out[static_cast<size_t>(row0) * N + col0 + 1] = tf_wo_round(acc[nt][1]);
        }
        if (row1 < M) {
            if (col0 < N) out[static_cast<size_t>(row1) * N + col0] = tf_wo_round(acc[nt][2]);
            if (col0 + 1 < N) out[static_cast<size_t>(row1) * N + col0 + 1] = tf_wo_round(acc[nt][3]);
        }
    }
#else
    (void)x; (void)w; (void)out; (void)M; (void)N; (void)K;
#endif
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

// Fused M=1 GDN b+a (32x2048 + 32x2048 BF16) into contiguous out[64]: 1 uint4 load/thread, 0 loops.
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_gdn_ba_m1(
    const uint4* __restrict__ x, const uint4* __restrict__ wb, const uint4* __restrict__ wa,
    unsigned short* __restrict__ out) {
    __shared__ float red[8];
    const int bid = static_cast<int>(blockIdx.x), tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const uint4* wrow = (bid < 32 ? wb : wa) + static_cast<size_t>(bid & 31) * 256ull;
    const uint4 xx = x[tid], ww = wrow[tid];
    float acc = 0.0f;
    acc = __fmaf_rn(tf_wo_bf(ww.x & 0xffffu), tf_wo_bf(xx.x & 0xffffu), acc);
    acc = __fmaf_rn(tf_wo_bf(ww.x >> 16), tf_wo_bf(xx.x >> 16), acc);
    acc = __fmaf_rn(tf_wo_bf(ww.y & 0xffffu), tf_wo_bf(xx.y & 0xffffu), acc);
    acc = __fmaf_rn(tf_wo_bf(ww.y >> 16), tf_wo_bf(xx.y >> 16), acc);
    acc = __fmaf_rn(tf_wo_bf(ww.z & 0xffffu), tf_wo_bf(xx.z & 0xffffu), acc);
    acc = __fmaf_rn(tf_wo_bf(ww.z >> 16), tf_wo_bf(xx.z >> 16), acc);
    acc = __fmaf_rn(tf_wo_bf(ww.w & 0xffffu), tf_wo_bf(xx.w & 0xffffu), acc);
    acc = __fmaf_rn(tf_wo_bf(ww.w >> 16), tf_wo_bf(xx.w >> 16), acc);
    acc = tf_glue::warp_sum(acc);
    if (lane == 0) red[w] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = __fadd_rn(sum, red[i]);
        out[bid] = tf_wo_round(sum);
    }
}

// 128-block BF16 M=1 exact-order argmax (matches tf_argmax_rows_i32_kernel bit for bit, ~3 us vs 45 us).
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
