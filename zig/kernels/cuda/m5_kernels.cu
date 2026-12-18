// Native CUDA kernels for Mistral 5 NemoChonk (Nano 95B-A7B & Flash 422B-A24B) on sm_121a.
// Wave 1 Optimized: vectorized uint4 MXFP4 MoE + MXFP8 GEMV + Graph-ready GPU seq_pos +
// parallel argmax/route/wide_read_rms + 0 register spills.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float sigmoidf_exact(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_exact(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf_exact(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    return (s == 0) ? 0.0f : __uint_as_float(((uint32_t)s) << 23);
}

// Fast branchless E2M1 nibble (0..15) -> float32 (exact IEEE values, zero constant-mem latency!)
// Bits: [s:1][e:2][m:1] -> 0:0, 1:0.5, 2:1, 3:1.5, 4:2, 5:3, 6:4, 7:6
__device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag = nib & 7u;
    // Branchless LUT in a single 32-bit register: 2*val packed as 4-bit ints: {0,1,2,3,4,6,8,12}
    // 0xC8643210u >> (mag * 4) & 0xF, multiplied by 0.5f!
    uint32_t doubled = (0xC8643210u >> (mag << 2)) & 0xFu;
    float v = __uint2float_rn(doubled) * 0.5f;
    return __uint_as_float(__float_as_uint(v) | sign);
}
__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t byte_pair) {
    __nv_fp4x2_e2m1 x2;
    x2.__x = byte_pair;
    return (float2)x2;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    __syncthreads();
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

// ============================================================================
// 1. Embedding + 3-stream Wide Residual Init
// ============================================================================
extern "C" __global__ void m5_embed_wide_init(
    const int* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ emb,
    __nv_bfloat16* __restrict__ streams,
    __nv_bfloat16* __restrict__ embed_out,
    int T, int D, int num_streams
) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    int id = tok_ids[t];
    __nv_bfloat16 val = emb[(size_t)id * D + d];
    if (embed_out != nullptr) embed_out[(size_t)t * D + d] = val;
    for (int s = 0; s < num_streams; ++s) {
        streams[((size_t)t * num_streams + s) * D + d] = val;
    }
}

// ============================================================================
// 2. Vectorized uint4 Wide Residual Read + RMSNorm (exact match to wide_residual.py)
// ============================================================================
extern "C" __global__ void m5_wide_read_rms(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int T, int D, int num_streams, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;

    float factors[4];
    for (int s = 0; s < num_streams; ++s) {
        factors[s] = bf16_to_f32(f32_to_bf16(sigmoidf_exact(bf16_to_f32(read_logit[s]))));
    }

    const __nv_bfloat16* row = streams + (size_t)t * num_streams * D;
    __nv_bfloat16* dst = out + (size_t)t * D;

    // Fast path: D % 8 == 0 -> uint4 vectorized (8 bf16 per thread!)
    int D8 = D >> 3;
    float sum_sq = 0.0f;
    for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
        float mix[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int s = 0; s < num_streams; ++s) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(row + (size_t)s * D) + d8);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
            float f = factors[s];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(vp[i]);
                mix[2 * i] = fmaf(f, p.x, mix[2 * i]);
                mix[2 * i + 1] = fmaf(f, p.y, mix[2 * i + 1]);
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x = bf16_to_f32(f32_to_bf16(mix[i]));
            sum_sq = fmaf(x, x, sum_sq);
        }
    }
    float inv_rms = rsqrtf(block_sum(sum_sq) / (float)D + eps);

    for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
        float mix[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int s = 0; s < num_streams; ++s) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(row + (size_t)s * D) + d8);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
            float f = factors[s];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(vp[i]);
                mix[2 * i] = fmaf(f, p.x, mix[2 * i]);
                mix[2 * i + 1] = fmaf(f, p.y, mix[2 * i + 1]);
            }
        }
        uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w) + d8);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 out_v;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w2 = __bfloat1622float2(wp[i]);
            float x0 = bf16_to_f32(f32_to_bf16(mix[2 * i]));
            float x1 = bf16_to_f32(f32_to_bf16(mix[2 * i + 1]));
            op[i] = __floats2bfloat162_rn(x0 * inv_rms * w2.x, x1 * inv_rms * w2.y);
        }
        reinterpret_cast<uint4*>(dst)[d8] = out_v;
    }
}

// ============================================================================
// 3. Wide Residual Write (in-place update of 3 streams)
// ============================================================================
extern "C" __global__ void m5_wide_write(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ upd1,
    const __nv_bfloat16* __restrict__ upd2,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    int T, int D, int num_streams, float max_forget
) {
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;

    float u = bf16_to_f32(upd1[(size_t)t * D + d]);
    if (upd2 != nullptr) u += bf16_to_f32(upd2[(size_t)t * D + d]);

    __nv_bfloat16* row = streams + (size_t)t * num_streams * D;
    for (int s = 0; s < num_streams; ++s) {
        float w = sigmoidf_exact(bf16_to_f32(write_logit[s])) * 2.0f;
        float ret = fmaf(sigmoidf_exact(-bf16_to_f32(retention_logit[s])), -max_forget, 1.0f);
        float x = bf16_to_f32(row[s * D + d]);
        row[s * D + d] = f32_to_bf16(fmaf(u, w, x * ret));
    }
}

// ============================================================================
// 4. Standalone RMSNorm & LayerNorm
// ============================================================================
extern "C" __global__ void m5_rms_norm(
    const __nv_bfloat16* __restrict__ in,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* src = in + (size_t)t * D;
    __nv_bfloat16* dst = out + (size_t)t * D;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float x = bf16_to_f32(src[d]);
        sum_sq = fmaf(x, x, sum_sq);
    }
    float inv_rms = rsqrtf(block_sum(sum_sq) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = f32_to_bf16(bf16_to_f32(src[d]) * inv_rms * bf16_to_f32(weight[d]));
    }
}

extern "C" __global__ void m5_layer_norm(
    const __nv_bfloat16* __restrict__ in,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int T, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* src = in + (size_t)t * D;
    __nv_bfloat16* dst = out + (size_t)t * D;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += bf16_to_f32(src[d]);
    float mean = block_sum(sum) / (float)D;
    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = bf16_to_f32(src[d]) - mean;
        var = fmaf(diff, diff, var);
    }
    float inv_std = rsqrtf(block_sum(var) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float y = (bf16_to_f32(src[d]) - mean) * inv_std * bf16_to_f32(weight[d]);
        if (bias != nullptr) y += bf16_to_f32(bias[d]);
        dst[d] = f32_to_bf16(y);
    }
}

// ============================================================================
// 5. Fast Vectorized BF16 GEMV (Y = X @ W^T, M=1..8, 8 warps/block)
// ============================================================================
template <bool OUT_F32>
__device__ __forceinline__ void bf16_gemv_impl(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    const __nv_bfloat16* w_row = W + (size_t)n * K;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if ((K & 7) == 0) {
        int K8 = K >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        if (M == 1) {
            const uint4* x4 = reinterpret_cast<const uint4*>(X);
            float a0 = 0.0f;
            for (int k8 = lane; k8 < K8; k8 += 32) {
                uint4 wv = __ldg(w4 + k8);
                uint4 xv = __ldg(x4 + k8);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 w2 = __bfloat1622float2(wp[i]);
                    float2 x2 = __bfloat1622float2(xp[i]);
                    a0 = fmaf(x2.x, w2.x, a0);
                    a0 = fmaf(x2.y, w2.y, a0);
                }
            }
            float s = warp_sum(a0);
            if (lane == 0) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[n] = s;
                else reinterpret_cast<__nv_bfloat16*>(Y)[n] = f32_to_bf16(s);
            }
            return;
        }
        if (M == 4) {
            const uint4* x4_0 = reinterpret_cast<const uint4*>(X);
            const uint4* x4_1 = reinterpret_cast<const uint4*>(X + (size_t)1 * K);
            const uint4* x4_2 = reinterpret_cast<const uint4*>(X + (size_t)2 * K);
            const uint4* x4_3 = reinterpret_cast<const uint4*>(X + (size_t)3 * K);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int k8 = lane; k8 < K8; k8 += 32) {
                uint4 wv = __ldg(w4 + k8);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float wf[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 p = __bfloat1622float2(wp[i]);
                    wf[2 * i] = p.x; wf[2 * i + 1] = p.y;
                }
                const uint4* xptrs[4] = { x4_0, x4_1, x4_2, x4_3 };
                float* accs[4] = { &a0, &a1, &a2, &a3 };
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    uint4 xv = __ldg(xptrs[m] + k8);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 p = __bfloat1622float2(xp[i]);
                        *(accs[m]) = fmaf(p.x, wf[2 * i], *(accs[m]));
                        *(accs[m]) = fmaf(p.y, wf[2 * i + 1], *(accs[m]));
                    }
                }
            }
            float outs[4] = { warp_sum(a0), warp_sum(a1), warp_sum(a2), warp_sum(a3) };
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * N + n] = outs[m];
                    else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + n] = f32_to_bf16(outs[m]);
                }
            }
            return;
        }
        for (int k8 = lane; k8 < K8; k8 += 32) {
            uint4 wv = __ldg(w4 + k8);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float wf[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 p = __bfloat1622float2(wp[i]);
                wf[2 * i] = p.x;
                wf[2 * i + 1] = p.y;
            }
            for (int m = 0; m < M; ++m) {
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K) + k8);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 p = __bfloat1622float2(xp[i]);
                    acc[m] = fmaf(p.x, wf[2 * i], acc[m]);
                    acc[m] = fmaf(p.y, wf[2 * i + 1], acc[m]);
                }
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            float wv = bf16_to_f32(__ldg(w_row + k));
            for (int m = 0; m < M; ++m) {
                acc[m] = fmaf(bf16_to_f32(__ldg(X + (size_t)m * K + k)), wv, acc[m]);
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * N + n] = s;
            else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + n] = f32_to_bf16(s);
        }
    }
}

template <bool OUT_F32>
__device__ __forceinline__ void bf16_gemv_m1_impl(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    int K8 = K >> 3;
    float a0 = 0.0f;
    for (int k8 = lane; k8 < K8; k8 += 32) {
        uint4 wv = __ldg(w4 + k8);
        uint4 xv = __ldg(x4 + k8);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w2 = __bfloat1622float2(wp[i]);
            float2 x2 = __bfloat1622float2(xp[i]);
            a0 = fmaf(x2.x, w2.x, a0);
            a0 = fmaf(x2.y, w2.y, a0);
        }
    }
    float s = warp_sum(a0);
    if (lane == 0) {
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[n] = s;
        else reinterpret_cast<__nv_bfloat16*>(Y)[n] = f32_to_bf16(s);
    }
}

template <bool OUT_F32>
__device__ __forceinline__ void bf16_gemv_m4_row(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_row,
    void* __restrict__ Y,
    int out_n, int out_stride, int K, int lane
) {
    const uint4* w4 = reinterpret_cast<const uint4*>(W_row);
    const uint4* x4_0 = reinterpret_cast<const uint4*>(X);
    const uint4* x4_1 = reinterpret_cast<const uint4*>(X + (size_t)1 * K);
    const uint4* x4_2 = reinterpret_cast<const uint4*>(X + (size_t)2 * K);
    const uint4* x4_3 = reinterpret_cast<const uint4*>(X + (size_t)3 * K);
    int K8 = K >> 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int k8 = lane;
    for (; k8 + 32 < K8; k8 += 64) {
        uint4 wv0 = __ldg(w4 + k8);
        uint4 wv1 = __ldg(w4 + k8 + 32);
        {
            uint4 xv0 = __ldg(x4_0 + k8);
            uint4 xv1 = __ldg(x4_1 + k8);
            uint4 xv2 = __ldg(x4_2 + k8);
            uint4 xv3 = __ldg(x4_3 + k8);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv0);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 w2 = __bfloat1622float2(wp[i]);
                float2 v0 = __bfloat1622float2(p0[i]);
                float2 v1 = __bfloat1622float2(p1[i]);
                float2 v2 = __bfloat1622float2(p2[i]);
                float2 v3 = __bfloat1622float2(p3[i]);
                a0 = fmaf(v0.x, w2.x, a0); a0 = fmaf(v0.y, w2.y, a0);
                a1 = fmaf(v1.x, w2.x, a1); a1 = fmaf(v1.y, w2.y, a1);
                a2 = fmaf(v2.x, w2.x, a2); a2 = fmaf(v2.y, w2.y, a2);
                a3 = fmaf(v3.x, w2.x, a3); a3 = fmaf(v3.y, w2.y, a3);
            }
        }
        {
            int k8b = k8 + 32;
            uint4 xv0 = __ldg(x4_0 + k8b);
            uint4 xv1 = __ldg(x4_1 + k8b);
            uint4 xv2 = __ldg(x4_2 + k8b);
            uint4 xv3 = __ldg(x4_3 + k8b);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 w2 = __bfloat1622float2(wp[i]);
                float2 v0 = __bfloat1622float2(p0[i]);
                float2 v1 = __bfloat1622float2(p1[i]);
                float2 v2 = __bfloat1622float2(p2[i]);
                float2 v3 = __bfloat1622float2(p3[i]);
                a0 = fmaf(v0.x, w2.x, a0); a0 = fmaf(v0.y, w2.y, a0);
                a1 = fmaf(v1.x, w2.x, a1); a1 = fmaf(v1.y, w2.y, a1);
                a2 = fmaf(v2.x, w2.x, a2); a2 = fmaf(v2.y, w2.y, a2);
                a3 = fmaf(v3.x, w2.x, a3); a3 = fmaf(v3.y, w2.y, a3);
            }
        }
    }
    for (; k8 < K8; k8 += 32) {
        uint4 wv = __ldg(w4 + k8);
        uint4 xv0 = __ldg(x4_0 + k8);
        uint4 xv1 = __ldg(x4_1 + k8);
        uint4 xv2 = __ldg(x4_2 + k8);
        uint4 xv3 = __ldg(x4_3 + k8);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w2 = __bfloat1622float2(wp[i]);
            float2 v0 = __bfloat1622float2(p0[i]);
            float2 v1 = __bfloat1622float2(p1[i]);
            float2 v2 = __bfloat1622float2(p2[i]);
            float2 v3 = __bfloat1622float2(p3[i]);
            a0 = fmaf(v0.x, w2.x, a0); a0 = fmaf(v0.y, w2.y, a0);
            a1 = fmaf(v1.x, w2.x, a1); a1 = fmaf(v1.y, w2.y, a1);
            a2 = fmaf(v2.x, w2.x, a2); a2 = fmaf(v2.y, w2.y, a2);
            a3 = fmaf(v3.x, w2.x, a3); a3 = fmaf(v3.y, w2.y, a3);
        }
    }
    float outs[4] = { warp_sum(a0), warp_sum(a1), warp_sum(a2), warp_sum(a3) };
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * out_stride + out_n] = outs[m];
            else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * out_stride + out_n] = f32_to_bf16(outs[m]);
        }
    }
}

template <bool OUT_F32, int MC>
__device__ __forceinline__ void bf16_gemv_mc_impl(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;
    if constexpr (MC == 4) {
        bf16_gemv_m4_row<OUT_F32>(X, W + (size_t)n * K, Y, n, N, K, lane);
        return;
    }
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)n * K);
    const uint4* xptrs[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) xptrs[m] = reinterpret_cast<const uint4*>(X + (size_t)m * K);
    int K8 = K >> 3;
    float acc[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
    for (int k8 = lane; k8 < K8; k8 += 32) {
        uint4 wv = __ldg(w4 + k8);
        uint4 xv[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) xv[m] = __ldg(xptrs[m] + k8);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 w2 = __bfloat1622float2(wp[i]);
            #pragma unroll
            for (int m = 0; m < MC; ++m) {
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[m]);
                float2 v2 = __bfloat1622float2(xp[i]);
                acc[m] = fmaf(v2.x, w2.x, acc[m]);
                acc[m] = fmaf(v2.y, w2.y, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * N + n] = s;
            else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + n] = f32_to_bf16(s);
        }
    }
}

extern "C" __global__ void m5_bf16_gemv_m4_fused6(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W0, __nv_bfloat16* __restrict__ Y0, int N0,
    const __nv_bfloat16* __restrict__ W1, __nv_bfloat16* __restrict__ Y1, int N1,
    const __nv_bfloat16* __restrict__ W2, __nv_bfloat16* __restrict__ Y2, int N2,
    const __nv_bfloat16* __restrict__ W3, __nv_bfloat16* __restrict__ Y3, int N3,
    const __nv_bfloat16* __restrict__ W4, __nv_bfloat16* __restrict__ Y4, int N4,
    const __nv_bfloat16* __restrict__ W5, __nv_bfloat16* __restrict__ Y5, int N5,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x * (blockDim.x >> 5) + warp_id;
    const __nv_bfloat16* W_sel;
    __nv_bfloat16* Y_sel;
    int n_loc, N_sel;
    if (g < N0) { W_sel = W0; Y_sel = Y0; n_loc = g; N_sel = N0; }
    else if ((g -= N0) < N1) { W_sel = W1; Y_sel = Y1; n_loc = g; N_sel = N1; }
    else if ((g -= N1) < N2) { W_sel = W2; Y_sel = Y2; n_loc = g; N_sel = N2; }
    else if ((g -= N2) < N3) { W_sel = W3; Y_sel = Y3; n_loc = g; N_sel = N3; }
    else if ((g -= N3) < N4) { W_sel = W4; Y_sel = Y4; n_loc = g; N_sel = N4; }
    else if ((g -= N4) < N5) { W_sel = W5; Y_sel = Y5; n_loc = g; N_sel = N5; }
    else return;
    bf16_gemv_m4_row<false>(X, W_sel + (size_t)n_loc * K, Y_sel, n_loc, N_sel, K, lane);
}

extern "C" __global__ void m5_bf16_gemv_m1(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ Y, int N, int K) { bf16_gemv_m1_impl<false>(X, W, Y, N, K); }
extern "C" __global__ void m5_bf16_gemv_f32_m1(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, float* __restrict__ Y, int N, int K) { bf16_gemv_m1_impl<true>(X, W, Y, N, K); }
extern "C" __global__ void m5_bf16_gemv_m4(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ Y, int N, int K) { bf16_gemv_mc_impl<false, 4>(X, W, Y, N, K); }
extern "C" __global__ void m5_bf16_gemv_f32_m4(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, float* __restrict__ Y, int N, int K) { bf16_gemv_mc_impl<true, 4>(X, W, Y, N, K); }
extern "C" __global__ void m5_bf16_gemv_m5(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ Y, int N, int K) { bf16_gemv_mc_impl<false, 5>(X, W, Y, N, K); }
extern "C" __global__ void m5_bf16_gemv_f32_m5(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, float* __restrict__ Y, int N, int K) { bf16_gemv_mc_impl<true, 5>(X, W, Y, N, K); }
extern "C" __global__ void m5_bf16_gemv_m6(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ Y, int N, int K) { bf16_gemv_mc_impl<false, 6>(X, W, Y, N, K); }
extern "C" __global__ void m5_bf16_gemv_f32_m6(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, float* __restrict__ Y, int N, int K) { bf16_gemv_mc_impl<true, 6>(X, W, Y, N, K); }

extern "C" __global__ void m5_bf16_gemv(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K
) { bf16_gemv_impl<false>(X, W, Y, M, N, K); }

extern "C" __global__ void m5_bf16_gemv_f32(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y,
    int M, int N, int K
) { bf16_gemv_impl<true>(X, W, Y, M, N, K); }

// ============================================================================
// 5b. Blazing Vectorized uint4 MXFP8 GEMV (16 FP8 weights per lane per 128-bit load!)
//     2 lanes per 32-element group -> 32 lanes read 512 contiguous bytes per iteration!
// ============================================================================
template <bool OUT_F32>
__device__ __forceinline__ void mxfp8_gemv_impl(
    const __nv_bfloat16* __restrict__ X,  // [M, K]
    const uint8_t* __restrict__ W_q,      // [N, K] e4m3
    const uint8_t* __restrict__ W_s,      // [N, K/32] ue8m0
    void* __restrict__ Y,                 // [M, N] bf16 or f32
    int M, int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    int K16 = K >> 4;  // number of 16-byte chunks (each group of 32 = 2 chunks)
    const uint4* wq16 = reinterpret_cast<const uint4*>(W_q + (size_t)n * K);
    const uint8_t* ws_row = W_s + (size_t)n * (K >> 5);

    if (M == 1) {
        const uint4* x8 = reinterpret_cast<const uint4*>(X);
        float a0 = 0.0f;
        for (int c16 = lane; c16 < K16; c16 += 32) {
            float scale = e8m0_to_f32(__ldg(ws_row + (c16 >> 1)));
            uint4 qv = __ldg(wq16 + c16);
            uint4 xv0 = __ldg(x8 + (c16 << 1));
            uint4 xv1 = __ldg(x8 + (c16 << 1) + 1);
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float local = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 x2 = __bfloat1622float2(xp0[i]);
                __nv_fp8_e4m3 f0, f1;
                f0.__x = qb[2 * i];
                f1.__x = qb[2 * i + 1];
                local = fmaf(x2.x, (float)f0, local);
                local = fmaf(x2.y, (float)f1, local);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 x2 = __bfloat1622float2(xp1[i]);
                __nv_fp8_e4m3 f0, f1;
                f0.__x = qb[8 + 2 * i];
                f1.__x = qb[8 + 2 * i + 1];
                local = fmaf(x2.x, (float)f0, local);
                local = fmaf(x2.y, (float)f1, local);
            }
            a0 = fmaf(local, scale, a0);
        }
        float s = warp_sum(a0);
        if (lane == 0) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[n] = s;
            else reinterpret_cast<__nv_bfloat16*>(Y)[n] = f32_to_bf16(s);
        }
        return;
    }

    if (M == 4) {
        const uint4* x8_0 = reinterpret_cast<const uint4*>(X);
        const uint4* x8_1 = reinterpret_cast<const uint4*>(X + (size_t)1 * K);
        const uint4* x8_2 = reinterpret_cast<const uint4*>(X + (size_t)2 * K);
        const uint4* x8_3 = reinterpret_cast<const uint4*>(X + (size_t)3 * K);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int c16 = lane; c16 < K16; c16 += 32) {
            float scale = e8m0_to_f32(__ldg(ws_row + (c16 >> 1)));
            uint4 qv = __ldg(wq16 + c16);
            uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
            float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint4 x0 = __ldg(x8_0 + (c16 << 1) + half);
                uint4 x1 = __ldg(x8_1 + (c16 << 1) + half);
                uint4 x2 = __ldg(x8_2 + (c16 << 1) + half);
                uint4 x3 = __ldg(x8_3 + (c16 << 1) + half);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
                const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t word = qw[half * 2 + (i >> 1)];
                    uint32_t pair = (word >> ((i & 1) * 16)) & 0xFFFFu;
                    __nv_fp8x2_e4m3 f2;
                    f2.__x = (uint16_t)pair;
                    float2 w2 = (float2)f2;
                    float2 v0 = __bfloat1622float2(p0[i]);
                    float2 v1 = __bfloat1622float2(p1[i]);
                    float2 v2 = __bfloat1622float2(p2[i]);
                    float2 v3 = __bfloat1622float2(p3[i]);
                    l0 = fmaf(v0.x, w2.x, l0); l0 = fmaf(v0.y, w2.y, l0);
                    l1 = fmaf(v1.x, w2.x, l1); l1 = fmaf(v1.y, w2.y, l1);
                    l2 = fmaf(v2.x, w2.x, l2); l2 = fmaf(v2.y, w2.y, l2);
                    l3 = fmaf(v3.x, w2.x, l3); l3 = fmaf(v3.y, w2.y, l3);
                }
            }
            a0 = fmaf(l0, scale, a0);
            a1 = fmaf(l1, scale, a1);
            a2 = fmaf(l2, scale, a2);
            a3 = fmaf(l3, scale, a3);
        }
        float outs[4] = { warp_sum(a0), warp_sum(a1), warp_sum(a2), warp_sum(a3) };
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * N + n] = outs[m];
                else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + n] = f32_to_bf16(outs[m]);
            }
        }
        return;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int c16 = lane; c16 < K16; c16 += 32) {
        float scale = e8m0_to_f32(__ldg(ws_row + (c16 >> 1)));
        uint4 qv = __ldg(wq16 + c16);
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(&qv);
        float wf[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            __nv_fp8_e4m3 f0;
            f0.__x = qb[i];
            wf[i] = (float)f0;
        }
        for (int m = 0; m < M; ++m) {
            const uint4* x8 = reinterpret_cast<const uint4*>(X + (size_t)m * K);
            uint4 xv0 = __ldg(x8 + (c16 << 1));
            uint4 xv1 = __ldg(x8 + (c16 << 1) + 1);
            const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float loc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 x2 = __bfloat1622float2(xp0[i]);
                loc = fmaf(x2.x, wf[2 * i], loc);
                loc = fmaf(x2.y, wf[2 * i + 1], loc);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 x2 = __bfloat1622float2(xp1[i]);
                loc = fmaf(x2.x, wf[8 + 2 * i], loc);
                loc = fmaf(x2.y, wf[8 + 2 * i + 1], loc);
            }
            acc[m] = fmaf(loc, scale, acc[m]);
        }
    }
    for (int m = 0; m < M; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * N + n] = s;
            else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + n] = f32_to_bf16(s);
        }
    }
}

template <bool OUT_F32>
__device__ __forceinline__ void mxfp8_gemv_m1_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    void* __restrict__ Y,
    int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;
    int K16 = K >> 4;
    const uint4* wq16 = reinterpret_cast<const uint4*>(W_q + (size_t)n * K);
    const uint8_t* ws_row = W_s + (size_t)n * (K >> 5);
    const uint4* x8 = reinterpret_cast<const uint4*>(X);
    float a0 = 0.0f;
    for (int c16 = lane; c16 < K16; c16 += 32) {
        float scale = e8m0_to_f32(__ldg(ws_row + (c16 >> 1)));
        uint4 qv = __ldg(wq16 + c16);
        uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
        float loc = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 xv = __ldg(x8 + (c16 << 1) + half);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                __nv_fp8x2_e4m3 f2;
                f2.__x = (uint16_t)((qw[half * 2 + (i >> 1)] >> ((i & 1) * 16)) & 0xFFFFu);
                float2 w2 = (float2)f2;
                float2 v2 = __bfloat1622float2(xp[i]);
                loc = fmaf(v2.x, w2.x, loc);
                loc = fmaf(v2.y, w2.y, loc);
            }
        }
        a0 = fmaf(loc, scale, a0);
    }
    float s = warp_sum(a0);
    if (lane == 0) {
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[n] = s;
        else reinterpret_cast<__nv_bfloat16*>(Y)[n] = f32_to_bf16(s);
    }
}

template <bool OUT_F32>
__device__ __forceinline__ void mxfp8_gemv_m4_row(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q_row,
    const uint8_t* __restrict__ W_s_row,
    void* __restrict__ Y,
    int out_n, int out_stride, int K, int lane
) {
    int K16 = K >> 4;
    const uint4* wq16 = reinterpret_cast<const uint4*>(W_q_row);
    const uint4* x8_0 = reinterpret_cast<const uint4*>(X);
    const uint4* x8_1 = reinterpret_cast<const uint4*>(X + (size_t)1 * K);
    const uint4* x8_2 = reinterpret_cast<const uint4*>(X + (size_t)2 * K);
    const uint4* x8_3 = reinterpret_cast<const uint4*>(X + (size_t)3 * K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c16 = lane; c16 < K16; c16 += 32) {
        float scale = e8m0_to_f32(__ldg(W_s_row + (c16 >> 1)));
        uint4 qv = __ldg(wq16 + c16);
        uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 x0 = __ldg(x8_0 + (c16 << 1) + half);
            uint4 x1 = __ldg(x8_1 + (c16 << 1) + half);
            uint4 x2 = __ldg(x8_2 + (c16 << 1) + half);
            uint4 x3 = __ldg(x8_3 + (c16 << 1) + half);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t word = qw[half * 2 + (i >> 1)];
                uint32_t pair = (word >> ((i & 1) * 16)) & 0xFFFFu;
                __nv_fp8x2_e4m3 f2;
                f2.__x = (uint16_t)pair;
                float2 w2 = (float2)f2;
                float2 v0 = __bfloat1622float2(p0[i]);
                float2 v1 = __bfloat1622float2(p1[i]);
                float2 v2 = __bfloat1622float2(p2[i]);
                float2 v3 = __bfloat1622float2(p3[i]);
                l0 = fmaf(v0.x, w2.x, l0); l0 = fmaf(v0.y, w2.y, l0);
                l1 = fmaf(v1.x, w2.x, l1); l1 = fmaf(v1.y, w2.y, l1);
                l2 = fmaf(v2.x, w2.x, l2); l2 = fmaf(v2.y, w2.y, l2);
                l3 = fmaf(v3.x, w2.x, l3); l3 = fmaf(v3.y, w2.y, l3);
            }
        }
        a0 = fmaf(l0, scale, a0);
        a1 = fmaf(l1, scale, a1);
        a2 = fmaf(l2, scale, a2);
        a3 = fmaf(l3, scale, a3);
    }
    float outs[4] = { warp_sum(a0), warp_sum(a1), warp_sum(a2), warp_sum(a3) };
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * out_stride + out_n] = outs[m];
            else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * out_stride + out_n] = f32_to_bf16(outs[m]);
        }
    }
}

template <bool OUT_F32, int MC>
__device__ __forceinline__ void mxfp8_gemv_mc_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    void* __restrict__ Y,
    int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;
    if constexpr (MC == 4) {
        mxfp8_gemv_m4_row<OUT_F32>(X, W_q + (size_t)n * K, W_s + (size_t)n * (K >> 5), Y, n, N, K, lane);
        return;
    }
    int K16 = K >> 4;
    const uint4* wq16 = reinterpret_cast<const uint4*>(W_q + (size_t)n * K);
    const uint8_t* ws_row = W_s + (size_t)n * (K >> 5);
    const uint4* xptrs[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) xptrs[m] = reinterpret_cast<const uint4*>(X + (size_t)m * K);
    float acc[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
    for (int c16 = lane; c16 < K16; c16 += 32) {
        float scale = e8m0_to_f32(__ldg(ws_row + (c16 >> 1)));
        uint4 qv = __ldg(wq16 + c16);
        uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
        float loc[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) loc[m] = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 xv[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) xv[m] = __ldg(xptrs[m] + (c16 << 1) + half);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t word = qw[half * 2 + (i >> 1)];
                __nv_fp8x2_e4m3 f2;
                f2.__x = (uint16_t)((word >> ((i & 1) * 16)) & 0xFFFFu);
                float2 w2 = (float2)f2;
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[m]);
                    float2 v2 = __bfloat1622float2(xp[i]);
                    loc[m] = fmaf(v2.x, w2.x, loc[m]);
                    loc[m] = fmaf(v2.y, w2.y, loc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = fmaf(loc[m], scale, acc[m]);
    }
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * N + n] = s;
            else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + n] = f32_to_bf16(s);
        }
    }
}

extern "C" __global__ void m5_mxfp8_gemv_m4_fused4(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ Wq0, const uint8_t* __restrict__ Ws0, __nv_bfloat16* __restrict__ Y0, int N0,
    const uint8_t* __restrict__ Wq1, const uint8_t* __restrict__ Ws1, __nv_bfloat16* __restrict__ Y1, int N1,
    const uint8_t* __restrict__ Wq2, const uint8_t* __restrict__ Ws2, __nv_bfloat16* __restrict__ Y2, int N2,
    const uint8_t* __restrict__ Wq3, const uint8_t* __restrict__ Ws3, __nv_bfloat16* __restrict__ Y3, int N3,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x * (blockDim.x >> 5) + warp_id;
    const uint8_t *Wq_sel, *Ws_sel;
    __nv_bfloat16* Y_sel;
    int n_loc, N_sel;
    if (g < N0) { Wq_sel = Wq0; Ws_sel = Ws0; Y_sel = Y0; n_loc = g; N_sel = N0; }
    else if ((g -= N0) < N1) { Wq_sel = Wq1; Ws_sel = Ws1; Y_sel = Y1; n_loc = g; N_sel = N1; }
    else if ((g -= N1) < N2) { Wq_sel = Wq2; Ws_sel = Ws2; Y_sel = Y2; n_loc = g; N_sel = N2; }
    else if ((g -= N2) < N3) { Wq_sel = Wq3; Ws_sel = Ws3; Y_sel = Y3; n_loc = g; N_sel = N3; }
    else return;
    mxfp8_gemv_m4_row<false>(X, Wq_sel + (size_t)n_loc * K, Ws_sel + (size_t)n_loc * (K >> 5), Y_sel, n_loc, N_sel, K, lane);
}

extern "C" __global__ void m5_mxfp8_gemv_m1(const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ W_q, const uint8_t* __restrict__ W_s, __nv_bfloat16* __restrict__ Y, int N, int K) { mxfp8_gemv_m1_impl<false>(X, W_q, W_s, Y, N, K); }
extern "C" __global__ void m5_mxfp8_gemv_f32_m1(const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ W_q, const uint8_t* __restrict__ W_s, float* __restrict__ Y, int N, int K) { mxfp8_gemv_m1_impl<true>(X, W_q, W_s, Y, N, K); }
extern "C" __global__ void m5_mxfp8_gemv_m4(const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ W_q, const uint8_t* __restrict__ W_s, __nv_bfloat16* __restrict__ Y, int N, int K) { mxfp8_gemv_mc_impl<false, 4>(X, W_q, W_s, Y, N, K); }
extern "C" __global__ void m5_mxfp8_gemv_f32_m4(const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ W_q, const uint8_t* __restrict__ W_s, float* __restrict__ Y, int N, int K) { mxfp8_gemv_mc_impl<true, 4>(X, W_q, W_s, Y, N, K); }
extern "C" __global__ void m5_mxfp8_gemv_m5(const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ W_q, const uint8_t* __restrict__ W_s, __nv_bfloat16* __restrict__ Y, int N, int K) { mxfp8_gemv_mc_impl<false, 5>(X, W_q, W_s, Y, N, K); }
extern "C" __global__ void m5_mxfp8_gemv_f32_m5(const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ W_q, const uint8_t* __restrict__ W_s, float* __restrict__ Y, int N, int K) { mxfp8_gemv_mc_impl<true, 5>(X, W_q, W_s, Y, N, K); }
extern "C" __global__ void m5_mxfp8_gemv_m6(const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ W_q, const uint8_t* __restrict__ W_s, __nv_bfloat16* __restrict__ Y, int N, int K) { mxfp8_gemv_mc_impl<false, 6>(X, W_q, W_s, Y, N, K); }
extern "C" __global__ void m5_mxfp8_gemv_f32_m6(const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ W_q, const uint8_t* __restrict__ W_s, float* __restrict__ Y, int N, int K) { mxfp8_gemv_mc_impl<true, 6>(X, W_q, W_s, Y, N, K); }

extern "C" __global__ void m5_mxfp8_gemv(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K
) { mxfp8_gemv_impl<false>(X, W_q, W_s, Y, M, N, K); }

extern "C" __global__ void m5_mxfp8_gemv_f32(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    float* __restrict__ Y,
    int M, int N, int K
) { mxfp8_gemv_impl<true>(X, W_q, W_s, Y, M, N, K); }

// ============================================================================
// 5c. On-GPU BF16 -> MXFP8 Weight Quantizer (runs once at load time in <0.2s!)
//     If qscale_f32 != nullptr: uses exact checkpoint qscale_weight (100% R08 lossless!).
//     If qscale_f32 == nullptr: computes exact power-of-2 amax/448 UE8M0 scale (R09 MXFP8-Full!).
//     Grid: (ceil(total_groups / 8)), Block: (256) [1 warp per 32-element group]
// ============================================================================
extern "C" __global__ void m5_quant_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ src,  // [N, K] bf16
    const float* __restrict__ qscale_f32,   // optional [N, K/32] f32
    uint8_t* __restrict__ dst_q,            // [N, K] fp8_e4m3
    uint8_t* __restrict__ dst_s,            // [N, K/32] ue8m0
    size_t num_groups
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    size_t g = (size_t)blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (g >= num_groups) return;

    float x = bf16_to_f32(src[g * 32 + lane]);
    uint8_t e8m0;
    float scale;
    if (qscale_f32 != nullptr) {
        scale = qscale_f32[g];
        e8m0 = (uint8_t)((__float_as_uint(scale) >> 23) & 0xFFu);
    } else {
        float ax = fabsf(x);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, off));
        float raw = ax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(raw);
        uint32_t exp = (bits >> 23) & 0xFFu;
        uint32_t mant = bits & 0x7FFFFFu;
        uint32_t rup = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
        uint32_t e = exp + rup;
        if (e > 254u) e = 254u;
        e8m0 = (uint8_t)e;
        scale = e8m0_to_f32(e8m0);
    }
    float inv_s = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    float qf = fminf(fmaxf(x * inv_s, -448.0f), 448.0f);
    __nv_fp8_e4m3 q8(qf);
    dst_q[g * 32 + lane] = q8.__x;
    if (lane == 0) dst_s[g] = e8m0;
}

// Dequantize MXFP8 -> BF16 (used only for M > 8 prefill into cuBLASLt scratch, if needed)
extern "C" __global__ void m5_dequant_mxfp8_to_bf16(
    const uint8_t* __restrict__ src_q,
    const uint8_t* __restrict__ src_s,
    __nv_bfloat16* __restrict__ dst,
    size_t num_groups
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    size_t g = (size_t)blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (g >= num_groups) return;
    float scale = e8m0_to_f32(src_s[g]);
    __nv_fp8_e4m3 q8;
    q8.__x = src_q[g * 32 + lane];
    dst[g * 32 + lane] = f32_to_bf16((float)q8 * scale);
}

// ============================================================================
// 6. Clamped Squared-ReLU (exact match to mlp.py)
// ============================================================================
extern "C" __global__ void m5_clamped_relu2(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    size_t numel, float clamp_scale
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    float x = bf16_to_f32(in[i]);
    float c = clamp_scale * tanhf(x / clamp_scale);
    float r = (c > 0.0f) ? c : 0.0f;
    out[i] = f32_to_bf16(r * r);
}

// ============================================================================
// 7. GDP Causal Depthwise Conv1D (width=4, no bias) + SiLU
// ============================================================================
extern "C" __global__ void m5_gdp_conv_silu(
    __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ weight,
    int T, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float w0 = bf16_to_f32(weight[(size_t)c * 4 + 0]);
    float w1 = bf16_to_f32(weight[(size_t)c * 4 + 1]);
    float w2 = bf16_to_f32(weight[(size_t)c * 4 + 2]);
    float w3 = bf16_to_f32(weight[(size_t)c * 4 + 3]);

    float s0 = bf16_to_f32(state[0 * (size_t)C + c]);
    float s1 = bf16_to_f32(state[1 * (size_t)C + c]);
    float s2 = bf16_to_f32(state[2 * (size_t)C + c]);

    for (int t = 0; t < T; ++t) {
        float cur = bf16_to_f32(x[(size_t)t * C + c]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        x[(size_t)t * C + c] = f32_to_bf16(siluf_exact(y));
        s0 = s1; s1 = s2; s2 = cur;
    }
    state[0 * (size_t)C + c] = f32_to_bf16(s0);
    state[1 * (size_t)C + c] = f32_to_bf16(s1);
    state[2 * (size_t)C + c] = f32_to_bf16(s2);
}

// ============================================================================
// 8. GDP Householder-3 Gated DeltaProduct Recurrence (race-free, 0 spills!)
// ============================================================================
extern "C" __global__ void m5_gdp_householder3(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    int T, int n_heads, int num_hh,
    int has_lower_bound, float lower_bound
) {
    const int head = blockIdx.x;
    const int v_half = blockIdx.y;
    const int tid = threadIdx.x;
    const int K_DIM = 128;
    const int V_DIM = 64;
    const int V_TILE = 32;
    const int v0 = v_half * V_TILE;

    float s[V_TILE];
    float* st_head = state + ((size_t)head * V_DIM + v0) * K_DIM;
    #pragma unroll
    for (int vi = 0; vi < V_TILE; ++vi) s[vi] = st_head[vi * K_DIM + tid];

    float a_val = -expf(bf16_to_f32(A_log[head]));
    float dt_b = bf16_to_f32(dt_bias[head]);
    const float q_scale = rsqrtf((float)K_DIM);

    __shared__ float s_reduce[4];
    __shared__ float s_v[V_TILE];
    __shared__ float s_mat[V_TILE][4]; // Batched warp reductions -> 32x fewer __syncthreads()!
    const int wid = tid >> 5;
    const int lane = tid & 31;

    for (int t = 0; t < T; ++t) {
        float d_in = bf16_to_f32(decay_raw[(size_t)t * n_heads + head]);
        float g = a_val * softplusf_exact(d_in + dt_b);
        if (has_lower_bound && g < lower_bound) g = lower_bound;
        float exp_g = expf(g);

        for (int hh = 0; hh < num_hh; ++hh) {
            size_t k_off = (((size_t)t * n_heads + head) * num_hh + hh) * K_DIM + tid;
            float kv = bf16_to_f32(k[k_off]);

            float wsum = warp_sum(kv * kv);
            if (lane == 0) s_reduce[wid] = wsum;
            if (tid < V_TILE) {
                size_t v_off = (((size_t)t * n_heads + head) * num_hh + hh) * V_DIM + v0 + tid;
                s_v[tid] = bf16_to_f32(v[v_off]);
            }
            __syncthreads();
            float k_norm = kv * rsqrtf(s_reduce[0] + s_reduce[1] + s_reduce[2] + s_reduce[3] + 1e-6f);

            if (hh == 0) {
                #pragma unroll
                for (int vi = 0; vi < V_TILE; ++vi) s[vi] *= exp_g;
            }
            float beta = sigmoidf_exact(bf16_to_f32(beta_raw[((size_t)t * n_heads + head) * num_hh + hh]));

            // Batched across all 32 vi rows -> ONE __syncthreads() instead of 64! (100% bit-exact!)
            #pragma unroll
            for (int vi = 0; vi < V_TILE; ++vi) {
                float p = warp_sum(s[vi] * k_norm);
                if (lane == 0) s_mat[vi][wid] = p;
            }
            __syncthreads();
            #pragma unroll
            for (int vi = 0; vi < V_TILE; ++vi) {
                float pred = s_mat[vi][0] + s_mat[vi][1] + s_mat[vi][2] + s_mat[vi][3];
                float delta = (s_v[vi] - pred) * beta;
                s[vi] = fmaf(delta, k_norm, s[vi]);
            }
            __syncthreads();
        }

        size_t q_off = ((size_t)t * n_heads + head) * K_DIM + tid;
        float qv = bf16_to_f32(q[q_off]);
        float qw = warp_sum(qv * qv);
        if (lane == 0) s_reduce[wid] = qw;
        __syncthreads();
        float q_norm = qv * rsqrtf(s_reduce[0] + s_reduce[1] + s_reduce[2] + s_reduce[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int vi = 0; vi < V_TILE; ++vi) {
            float o = warp_sum(s[vi] * q_norm);
            if (lane == 0) s_mat[vi][wid] = o;
        }
        __syncthreads();
        if (tid < V_TILE) {
            float ov = s_mat[tid][0] + s_mat[tid][1] + s_mat[tid][2] + s_mat[tid][3];
            out[((size_t)t * n_heads + head) * V_DIM + v0 + tid] = f32_to_bf16(ov);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int vi = 0; vi < V_TILE; ++vi) st_head[vi * K_DIM + tid] = s[vi];
}

// ============================================================================
// 9. GDP Gated RMSNorm (group_size=64, norm_before_gate=false, silu)
// ============================================================================
extern "C" __global__ void m5_gdp_o_norm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int T, int n_v_heads, int head_v_dim, float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    if (h >= n_v_heads || t >= T || d >= head_v_dim) return;

    int col = h * head_v_dim + d;
    size_t idx = (size_t)t * (n_v_heads * head_v_dim) + col;
    float y = bf16_to_f32(x[idx]) * siluf_exact(bf16_to_f32(gate[idx]));

    __shared__ float s_w[2];
    float sq = warp_sum(y * y);
    if ((d & 31) == 0) s_w[d >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)head_v_dim + eps);
    out[idx] = f32_to_bf16(y * inv_rms * bf16_to_f32(weight[col]));
}

// ============================================================================
// 10. DSA FP8 KV Cache Writer (Graph-ready: reads *d_start_pos from GPU!)
// ============================================================================
extern "C" __global__ void m5_dsa_kv_write_fp8(
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    uint8_t* __restrict__ kv_cache,
    const int* __restrict__ d_start_pos,
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int col = threadIdx.x;
    int start_pos = *d_start_pos;

    uint8_t* row = kv_cache + (size_t)(start_pos + t) * 528;
    float* scales = reinterpret_cast<float*>(row + 512);

    __shared__ float smax[4];
    for (int part = 0; part < 2; ++part) {
        const __nv_bfloat16* src = (part == 0 ? K : V) + (size_t)t * 256;
        for (int grp = 0; grp < 2; ++grp) {
            float x = bf16_to_f32(src[grp * 128 + col]);
            float ax = fabsf(x);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ax = fmaxf(ax, __shfl_down_sync(0xffffffffu, ax, off));
            if ((col & 31) == 0) smax[col >> 5] = ax;
            __syncthreads();
            float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
            uint32_t bits = __float_as_uint(amax / 448.0f);
            float scale = __uint_as_float((bits + 0x7FFFFFu) & 0x7F800000u);
            float inv_s = (scale == 0.0f) ? 0.0f : (1.0f / scale);
            __nv_fp8_e4m3 q8(fminf(fmaxf(x * inv_s, -448.0f), 448.0f));
            row[part * 256 + grp * 128 + col] = q8.__x;
            if (col == 0) scales[part * 2 + grp] = scale;
            __syncthreads();
        }
    }
}

// ============================================================================
// 11. DSA Causal MQA Attention over 528-byte FP8 KV Cache (Graph-ready!)
// ============================================================================
extern "C" __global__ void m5_dsa_attn_fp8(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ kv_cache,
    const int* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int T, int n_heads, const int* __restrict__ d_start_pos, int topk
) {
    // Blazing 8-warp (256-thread) zero-barrier online softmax!
    // Each warp independently processes 1 KV row per iter via coalesced 256B uint2 loads!
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    if (h >= n_heads || t >= T) return;

    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;  // 0..31 -> handles dims [lane*8 .. lane*8+7]

    int start_pos = *d_start_pos;
    const float scale = rsqrtf(256.0f);
    const __nv_bfloat16* q_ptr = Q + ((size_t)t * n_heads + h) * 256;

    // Load 8 BF16 query elements per lane into registers via 1 uint4 load
    uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_ptr) + lane);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 p2 = __bfloat1622float2(qp[i]);
        q[2 * i] = p2.x * scale;
        q[2 * i + 1] = p2.y * scale;
    }

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    int cur_pos = start_pos + t;
    int n_steps = (topk_indices != nullptr) ? topk : (cur_pos + 1);

    // Short context (< 256): exact 128-thread reference reduction (bit-exact 16/16 parity!)
    if (n_steps < 256) {
        __shared__ float s_dot[4];
        if (tid < 128) {
            float q0 = bf16_to_f32(q_ptr[tid]) * scale;
            float q1 = bf16_to_f32(q_ptr[tid + 128]) * scale;
            float m_max = -1e30f, l_sum = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
            for (int step = 0; step < n_steps; ++step) {
                int pos = (topk_indices != nullptr) ? topk_indices[(size_t)t * topk + step] : step;
                if (pos < 0 || pos > cur_pos) continue;
                const uint8_t* row = kv_cache + (size_t)pos * 528;
                const float* scales = reinterpret_cast<const float*>(row + 512);
                __nv_fp8_e4m3 k0_8, k1_8, v0_8, v1_8;
                k0_8.__x = __ldg(row + tid);
                k1_8.__x = __ldg(row + 128 + tid);
                v0_8.__x = __ldg(row + 256 + tid);
                v1_8.__x = __ldg(row + 384 + tid);
                float k0 = (float)k0_8 * __ldg(scales + 0);
                float k1 = (float)k1_8 * __ldg(scales + 1);
                float v0 = (float)v0_8 * __ldg(scales + 2);
                float v1 = (float)v1_8 * __ldg(scales + 3);
                float wsum = warp_sum(q0 * k0 + q1 * k1);
                if ((tid & 31) == 0) s_dot[tid >> 5] = wsum;
                asm volatile("bar.sync 1, 128;");
                float score = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
                asm volatile("bar.sync 1, 128;");
                float new_max = fmaxf(m_max, score);
                float alpha = expf(m_max - new_max);
                float p = expf(score - new_max);
                l_sum = l_sum * alpha + p;
                acc0 = acc0 * alpha + p * v0;
                acc1 = acc1 * alpha + p * v1;
                m_max = new_max;
            }
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            __nv_bfloat16* o_ptr = out + ((size_t)t * n_heads + h) * 256;
            o_ptr[tid] = f32_to_bf16(acc0 * inv_l);
            o_ptr[tid + 128] = f32_to_bf16(acc1 * inv_l);
        }
        return;
    }

    int half_idx = lane >> 4; // 0 for dims 0..127, 1 for dims 128..255

    for (int step = wid; step < n_steps; step += 8) {
        int pos = (topk_indices != nullptr) ? topk_indices[(size_t)t * topk + step] : step;
        if (pos < 0 || pos > cur_pos) continue;

        const uint8_t* row = kv_cache + (size_t)pos * 528;
        const float* scales = reinterpret_cast<const float*>(row + 512);
        uint2 k8 = __ldg(reinterpret_cast<const uint2*>(row) + lane);
        uint2 v8 = __ldg(reinterpret_cast<const uint2*>(row + 256) + lane);
        float ks = __ldg(scales + half_idx);
        float vs = __ldg(scales + 2 + half_idx);

        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k8);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_fp8_e4m3 fk; fk.__x = kb[i];
            dot = fmaf(q[i], (float)fk * ks, dot);
        }
        float score = warp_sum(dot);

        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        float p_vs = p * vs;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_fp8_e4m3 fv; fv.__x = vb[i];
            acc[i] = fmaf(p_vs, (float)fv, acc[i] * alpha);
        }
        m_max = new_max;
    }

    // Merge 8 warps ONCE at the end!
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) {
        s_m[wid] = m_max;
        s_l[wid] = l_sum;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[wid][lane * 8 + i] = acc[i];
    }
    __syncthreads();

    // Thread tid (0..255) reduces dim tid across all 8 warps!
    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
    }
    float gl = 0.0f;
    float ga = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            float fac = expf(s_m[w] - gm);
            gl += s_l[w] * fac;
            ga += s_acc[w][tid] * fac;
        }
    }
    float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    __nv_bfloat16* o_ptr = out + ((size_t)t * n_heads + h) * 256;
    o_ptr[tid] = f32_to_bf16(ga * inv_l);
}

// ============================================================================
// 12. Fast Parallel Warp-Tree MoE Router (512 threads, 10 parallel argmaxes -> ~4 us!)
// ============================================================================
extern "C" __global__ void m5_moe_route(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int E, int topk,
    float routed_scale, int bias_on_logits
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;  // 0..255 (each thread handles 2 experts: tid and tid+256)

    __shared__ float s_key[512];
    __shared__ float s_logit[512];
    __shared__ float w_val[8];
    __shared__ int w_idx[8];
    __shared__ float chosen_w[16];

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int e = tid + pass * 256;
        if (e < E) {
            float l = logits[(size_t)t * E + e];
            float b = bias[e];
            float k = bias_on_logits ? (l + b) : (sigmoidf_exact(l) + b);
            if (isnan(k)) k = INFINITY;
            s_key[e] = k;
            s_logit[e] = l;
        }
    }
    __syncthreads();

    int lane = tid & 31;
    int wid = tid >> 5;

    for (int ki = 0; ki < topk; ++ki) {
        float v0 = (tid < E) ? s_key[tid] : -1e38f;
        float v1 = (tid + 256 < E) ? s_key[tid + 256] : -1e38f;
        float bv = (v1 > v0) ? v1 : v0;
        int bi = (v1 > v0) ? (tid + 256) : tid;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { w_val[wid] = bv; w_idx[wid] = bi; }
        __syncthreads();

        if (wid == 0) {
            float mv = (lane < 8) ? w_val[lane] : -1e38f;
            int mi = (lane < 8) ? w_idx[lane] : 512;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, mv, off);
                int oi = __shfl_down_sync(0xffffffffu, mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0) {
                s_key[mi] = -1e38f;
                topk_ids[(size_t)t * topk + ki] = mi;
                chosen_w[ki] = sigmoidf_exact(s_logit[mi]);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int ki = 0; ki < topk; ++ki) wsum += chosen_w[ki];
        float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        for (int ki = 0; ki < topk; ++ki) {
            topk_weights[(size_t)t * topk + ki] = chosen_w[ki] * inv;
        }
    }
}

// ============================================================================
// 13. BLAZING Vectorized uint4 + Shared-X MXFP4 Routed Experts (Nano & Flash!)
//     FC1: 8 warps/block (256 threads), caches x_latent[t] (<=1536) in smem!
//          Each lane loads uint4 (16 bytes = ALL 32 FP4 nibbles of 1 group!)
//          in ONE coalesced 128-bit memory transaction!
// ============================================================================
extern "C" __global__ void m5_moe_mxfp4_fc1_act(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    __nv_bfloat16* __restrict__ mid_out,
    int T_topk, int topk, int H_exp, int D_lat, float clamp_scale
) {
    // Grid: (ceil(H_exp / 8), T_topk), Block: (256)
    int slot = blockIdx.y;
    if (slot >= T_topk) return;
    int t = slot / topk;

    __shared__ float s_x[1536];
    const __nv_bfloat16* x_row = x_latent + (size_t)t * D_lat;
    for (int i = threadIdx.x; i < D_lat; i += blockDim.x) {
        s_x[i] = bf16_to_f32(__ldg(x_row + i));
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 8 + warp_id;
    if (n >= H_exp) return;

    int KG = D_lat >> 5;  // 24 on Nano, 48 on Flash
    const uint4* w_row16 = reinterpret_cast<const uint4*>(w1_ptrs[slot] + (size_t)n * (D_lat >> 1));
    const uint8_t* s_row = s1_ptrs[slot] + (size_t)n * KG;

    float acc = 0.0f;
    for (int g = lane; g < KG; g += 32) {
        float scale = e8m0_to_f32(__ldg(s_row + g));
        uint4 packed = __ldg(w_row16 + g);
        const float* xg = s_x + (g << 5);
        float gsum = 0.0f;
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&packed);
        #pragma unroll
        for (int bi = 0; bi < 16; ++bi) {
            float2 w2 = e2m1x2_to_f32x2(wb[bi]);
            gsum = fmaf(xg[2 * bi], w2.x, gsum);
            gsum = fmaf(xg[2 * bi + 1], w2.y, gsum);
        }
        acc = fmaf(gsum, scale, acc);
    }

    float sum = warp_sum(acc);
    if (lane == 0) {
        float c = clamp_scale * tanhf(sum / clamp_scale);
        float r = (c > 0.0f) ? c : 0.0f;
        mid_out[(size_t)slot * H_exp + n] = f32_to_bf16(r * r);
    }
}

// FC2: 8 warps/block (256 threads), Grid: (ceil(D_lat / 8), T_topk) -> 960 blocks on Nano!
// Caches mid_in[slot] (4096 bf16 = 8 KB on Nano, 7168 bf16 = 14 KB on Flash) in smem!
// Writes weighted output into moe_part[slot, d] (FP32) for deterministic reduction!
extern "C" __global__ void m5_moe_mxfp4_fc2_part(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,   // [T_topk, D_lat] f32
    int T_topk, int D_lat, int H_exp
) {
    int slot = blockIdx.y;
    if (slot >= T_topk) return;

    __shared__ __nv_bfloat16 s_mid[7168];
    const uint4* m_src = reinterpret_cast<const uint4*>(mid_in + (size_t)slot * H_exp);
    uint4* m_dst = reinterpret_cast<uint4*>(s_mid);
    int H8 = H_exp >> 3;
    for (int i = threadIdx.x; i < H8; i += blockDim.x) {
        m_dst[i] = __ldg(m_src + i);
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * 8 + warp_id;
    if (d >= D_lat) return;

    int KG = H_exp >> 5;  // 128 on Nano (4 iters/lane!), 224 on Flash (7 iters/lane!)
    const uint4* w_row16 = reinterpret_cast<const uint4*>(w2_ptrs[slot] + (size_t)d * (H_exp >> 1));
    const uint8_t* s_row = s2_ptrs[slot] + (size_t)d * KG;

    float acc = 0.0f;
    for (int g = lane; g < KG; g += 32) {
        float scale = e8m0_to_f32(__ldg(s_row + g));
        uint4 packed = __ldg(w_row16 + g);
        const __nv_bfloat162* mg = reinterpret_cast<const __nv_bfloat162*>(s_mid + (g << 5));
        float gsum = 0.0f;
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&packed);
        #pragma unroll
        for (int bi = 0; bi < 16; ++bi) {
            float2 mv = __bfloat1622float2(mg[bi]);
            float2 w2 = e2m1x2_to_f32x2(wb[bi]);
            gsum = fmaf(mv.x, w2.x, gsum);
            gsum = fmaf(mv.y, w2.y, gsum);
        }
        acc = fmaf(gsum, scale, acc);
    }

    float dot = warp_sum(acc);
    if (lane == 0) {
        moe_part[(size_t)slot * D_lat + d] = dot * __ldg(topk_weights + slot);
    }
}

// Deterministic fixed-order reduction of moe_part[t, 0..topk-1, d] + routed_expert_norm -> bf16!
extern "C" __global__ void m5_moe_reduce_rms(
    const float* __restrict__ moe_part,       // [T * topk, D_lat] f32
    const __nv_bfloat16* __restrict__ norm_w, // [D_lat] bf16
    __nv_bfloat16* __restrict__ out,          // [T, D_lat] bf16
    int T, int topk, int D_lat, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_sum[1536];
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D_lat; d += blockDim.x) {
        float tot = 0.0f;
        for (int ki = 0; ki < topk; ++ki) {
            tot += moe_part[((size_t)t * topk + ki) * D_lat + d];
        }
        float x = bf16_to_f32(f32_to_bf16(tot));
        s_sum[d] = x;
        sum_sq = fmaf(x, x, sum_sq);
    }
    float inv_rms = rsqrtf(block_sum(sum_sq) / (float)D_lat + eps);
    __nv_bfloat16* dst = out + (size_t)t * D_lat;
    for (int d = threadIdx.x; d < D_lat; d += blockDim.x) {
        dst[d] = f32_to_bf16(s_sum[d] * inv_rms * bf16_to_f32(norm_w[d]));
    }
}

extern "C" __global__ void m5_moe_fill_resident_ptrs(
    const int* __restrict__ topk_ids,
    const uint8_t* __restrict__ base_w1, size_t stride_w1,
    const uint8_t* __restrict__ base_s1, size_t stride_s1,
    const uint8_t* __restrict__ base_w2, size_t stride_w2,
    const uint8_t* __restrict__ base_s2, size_t stride_s2,
    const uint8_t** __restrict__ w1_ptrs,
    const uint8_t** __restrict__ s1_ptrs,
    const uint8_t** __restrict__ w2_ptrs,
    const uint8_t** __restrict__ s2_ptrs,
    int T_topk
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T_topk) return;
    int e = topk_ids[i];
    w1_ptrs[i] = base_w1 + (size_t)e * stride_w1;
    s1_ptrs[i] = base_s1 + (size_t)e * stride_s1;
    w2_ptrs[i] = base_w2 + (size_t)e * stride_w2;
    s2_ptrs[i] = base_s2 + (size_t)e * stride_s2;
}

// ============================================================================
// 14. Fast 2-Stage Parallel Argmax (64 blocks -> 1 block -> ~18 us instead of 448 us!)
// ============================================================================
extern "C" __global__ void m5_argmax_stage1(
    const float* __restrict__ logits,
    float* __restrict__ block_vals,
    int* __restrict__ block_idxs,
    int V
) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    float bv = -1e38f;
    int bi = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < V; i += stride) {
        float v = __ldg(logits + i);
        if (v > bv) { bv = v; bi = i; }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] ||
                (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_vals[blockIdx.x] = s_val[0];
        block_idxs[blockIdx.x] = s_idx[0];
    }
}

extern "C" __global__ void m5_argmax_stage2(
    const float* __restrict__ block_vals,
    const int* __restrict__ block_idxs,
    int* __restrict__ out_id,
    int n_blocks
) {
    __shared__ float s_val[64];
    __shared__ int s_idx[64];
    int tid = threadIdx.x;
    s_val[tid] = (tid < n_blocks) ? block_vals[tid] : -1e38f;
    s_idx[tid] = (tid < n_blocks) ? block_idxs[tid] : 0;
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid] ||
                (s_val[tid + s] == s_val[tid] && s_idx[tid + s] < s_idx[tid])) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) *out_id = s_idx[0];
}

extern "C" __global__ void m5_bf16_to_f32(
    const __nv_bfloat16* __restrict__ in,
    float* __restrict__ out,
    size_t n
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16_to_f32(in[i]);
}

// ============================================================================
// 15. Wave 2: MTP + Draft-Only MXFP4 LM-Head + GDP/Conv Verify Snapshots
// ============================================================================

// Fused embed + RMSNorm(e, norm_e) + RMSNorm(h, norm_h) -> concat [T, 2*D] bf16
extern "C" __global__ void m5_mtp_embed_concat_norm(
    const int* __restrict__ tok_ids,         // [T]
    const __nv_bfloat16* __restrict__ emb,   // [V, D]
    const __nv_bfloat16* __restrict__ h_in,  // [T, D]
    const __nv_bfloat16* __restrict__ norm_e,// [D]
    const __nv_bfloat16* __restrict__ norm_h,// [D]
    __nv_bfloat16* __restrict__ out_2d,      // [T, 2*D]
    int T, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int id = tok_ids[t];
    const __nv_bfloat16* e_row = emb + (size_t)id * D;
    const __nv_bfloat16* h_row = h_in + (size_t)t * D;
    __nv_bfloat16* dst_e = out_2d + (size_t)t * (2 * D);
    __nv_bfloat16* dst_h = dst_e + D;

    float sq_e = 0.0f, sq_h = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float ev = bf16_to_f32(e_row[d]);
        float hv = bf16_to_f32(h_row[d]);
        sq_e = fmaf(ev, ev, sq_e);
        sq_h = fmaf(hv, hv, sq_h);
    }
    float inv_e = rsqrtf(block_sum(sq_e) / (float)D + eps);
    float inv_h = rsqrtf(block_sum(sq_h) / (float)D + eps);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst_e[d] = f32_to_bf16(bf16_to_f32(e_row[d]) * inv_e * bf16_to_f32(norm_e[d]));
        dst_h[d] = f32_to_bf16(bf16_to_f32(h_row[d]) * inv_h * bf16_to_f32(norm_h[d]));
    }
}

// Fused single-stream residual add + RMSNorm:
//   res_out = a + b (+ c if c != nullptr)
//   norm_out = RMSNorm(bf16(res_out), weight, eps)
extern "C" __global__ void m5_add_rms_norm(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ res_out,   // optional (may be null)
    __nv_bfloat16* __restrict__ norm_out,  // [T, D]
    int T, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const __nv_bfloat16* pa = a + (size_t)t * D;
    const __nv_bfloat16* pb = b + (size_t)t * D;
    const __nv_bfloat16* pc = (c != nullptr) ? (c + (size_t)t * D) : nullptr;
    __nv_bfloat16* pr = (res_out != nullptr) ? (res_out + (size_t)t * D) : nullptr;
    __nv_bfloat16* pn = norm_out + (size_t)t * D;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf16_to_f32(pa[d]) + bf16_to_f32(pb[d]);
        if (pc != nullptr) v += bf16_to_f32(pc[d]);
        __nv_bfloat16 bv = f32_to_bf16(v);
        if (pr != nullptr) pr[d] = bv;
        float x = bf16_to_f32(bv);
        sum_sq = fmaf(x, x, sum_sq);
    }
    float inv_rms = rsqrtf(block_sum(sum_sq) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf16_to_f32(pa[d]) + bf16_to_f32(pb[d]);
        if (pc != nullptr) v += bf16_to_f32(pc[d]);
        float x = bf16_to_f32(f32_to_bf16(v));
        pn[d] = f32_to_bf16(x * inv_rms * bf16_to_f32(weight[d]));
    }
}

// Quantize BF16 [N, K] -> OCP MXFP4 (packed E2M1 [N, K/2] + UE8M0 [N, K/32]) on GPU!
// Grid: (ceil(num_groups / 8)), Block: (256) [1 warp per 32-element group]
__device__ __forceinline__ uint8_t f32_to_e2m1_nib(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    // Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    // 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    uint8_t mag = 0u;
    if (a >= 5.0f) mag = 7u;
    else if (a >= 3.5f) mag = 6u;
    else if (a >= 2.5f) mag = 5u;
    else if (a >= 1.75f) mag = 4u;
    else if (a >= 1.25f) mag = 3u;
    else if (a >= 0.75f) mag = 2u;
    else if (a >= 0.25f) mag = 1u;
    return sign | mag;
}

extern "C" __global__ void m5_quant_bf16_to_mxfp4(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_codes,   // [num_groups * 16]
    uint8_t* __restrict__ dst_scales,  // [num_groups]
    size_t num_groups
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    size_t g = (size_t)blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (g >= num_groups) return;

    float x = bf16_to_f32(src[g * 32 + lane]);
    float ax = fabsf(x);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, off));
    float raw = ax * (1.0f / 6.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t rup = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
    uint32_t e = exp + rup;
    if (e > 254u) e = 254u;
    uint8_t e8m0 = (uint8_t)e;
    float scale = e8m0_to_f32(e8m0);
    float inv_s = (scale == 0.0f) ? 0.0f : (1.0f / scale);

    uint8_t nib = f32_to_e2m1_nib(x * inv_s);
    uint8_t odd_nib = (uint8_t)__shfl_down_sync(0xffffffffu, (uint32_t)nib, 1);
    if ((lane & 1) == 0) {
        dst_codes[g * 16 + (lane >> 1)] = (uint8_t)((odd_nib << 4) | nib);
    }
    if (lane == 0) dst_scales[g] = e8m0;
}

// Blazing 2.0 ms Draft-Only MXFP4 LM-Head GEMV (M=1, Y = X @ W_mxfp4^T -> FP32 [N])
// 8 warps/block (256 threads), caches X [K<=5632] in smem, uint4 128-bit coalesced loads!
extern "C" __global__ void m5_mxfp4_gemv_f32(
    const __nv_bfloat16* __restrict__ X,     // [K]
    const uint8_t* __restrict__ W_codes,     // [N, K/2]
    const uint8_t* __restrict__ W_scales,    // [N, K/32]
    float* __restrict__ Y,                   // [N] f32
    int N, int K
) {
    // 0 bytes static smem -> 100% occupancy (48 warps/SM); X [K<=5632 bf16 <= 11 KB] stays hot in L1!
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= N) return;

    int KG = K >> 5;
    const uint4* w_row16 = reinterpret_cast<const uint4*>(W_codes + (size_t)n * (K >> 1));
    const uint8_t* s_row = W_scales + (size_t)n * KG;
    const uint4* x8 = reinterpret_cast<const uint4*>(X);

    float acc = 0.0f;
    if (KG == 96) {
        // Nano exact shape: issue all 3 uint4 weight loads + 3 scales upfront to hide DRAM latency!
        uint4 p0 = __ldg(w_row16 + lane);
        uint4 p1 = __ldg(w_row16 + lane + 32);
        uint4 p2 = __ldg(w_row16 + lane + 64);
        float sc0 = e8m0_to_f32(__ldg(s_row + lane));
        float sc1 = e8m0_to_f32(__ldg(s_row + lane + 32));
        float sc2 = e8m0_to_f32(__ldg(s_row + lane + 64));

        uint4 pk[3] = { p0, p1, p2 };
        float sc[3] = { sc0, sc1, sc2 };
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int g = lane + (it << 5);
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&pk[it]);
            float gsum = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 xv = __ldg(x8 + (g << 2) + q);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 x2 = __bfloat1622float2(xp[p]);
                    float2 w2 = e2m1x2_to_f32x2(wb[(q << 2) + p]);
                    gsum = fmaf(x2.x, w2.x, gsum);
                    gsum = fmaf(x2.y, w2.y, gsum);
                }
            }
            acc = fmaf(gsum, sc[it], acc);
        }
    } else {
        for (int g = lane; g < KG; g += 32) {
            float scale = e8m0_to_f32(__ldg(s_row + g));
            uint4 packed = __ldg(w_row16 + g);
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&packed);
            float gsum = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 xv = __ldg(x8 + (g << 2) + q);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 x2 = __bfloat1622float2(xp[p]);
                    float2 w2 = e2m1x2_to_f32x2(wb[(q << 2) + p]);
                    gsum = fmaf(x2.x, w2.x, gsum);
                    gsum = fmaf(x2.y, w2.y, gsum);
                }
            }
            acc = fmaf(gsum, scale, acc);
        }
    }
    float s = warp_sum(acc);
    if (lane == 0) Y[n] = s;
}

// Conv1D + SiLU with per-token state snapshot for MTP verify rollback!
// snap_state: [T, 3, C] bf16 (written after each token t=0..T-1)
extern "C" __global__ void m5_gdp_conv_silu_snap(
    __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ state,      // [3, C]
    __nv_bfloat16* __restrict__ snap_state, // [T, 3, C]
    const __nv_bfloat16* __restrict__ weight,
    int T, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float w0 = bf16_to_f32(weight[(size_t)c * 4 + 0]);
    float w1 = bf16_to_f32(weight[(size_t)c * 4 + 1]);
    float w2 = bf16_to_f32(weight[(size_t)c * 4 + 2]);
    float w3 = bf16_to_f32(weight[(size_t)c * 4 + 3]);

    float s0 = bf16_to_f32(state[0 * (size_t)C + c]);
    float s1 = bf16_to_f32(state[1 * (size_t)C + c]);
    float s2 = bf16_to_f32(state[2 * (size_t)C + c]);

    for (int t = 0; t < T; ++t) {
        float cur = bf16_to_f32(x[(size_t)t * C + c]);
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        x[(size_t)t * C + c] = f32_to_bf16(siluf_exact(y));
        s0 = s1; s1 = s2; s2 = cur;
        __nv_bfloat16* dst = snap_state + (size_t)t * 3 * C;
        dst[0 * (size_t)C + c] = f32_to_bf16(s0);
        dst[1 * (size_t)C + c] = f32_to_bf16(s1);
        dst[2 * (size_t)C + c] = f32_to_bf16(s2);
    }
    state[0 * (size_t)C + c] = f32_to_bf16(s0);
    state[1 * (size_t)C + c] = f32_to_bf16(s1);
    state[2 * (size_t)C + c] = f32_to_bf16(s2);
}

// GDP Householder-3 with per-token state snapshot for MTP verify rollback!
// snap_state: [T, n_heads, 64, 128] fp32 (written after each token t=0..T-1)
extern "C" __global__ void m5_gdp_householder3_snap(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state,
    float* __restrict__ snap_state, // [T, n_heads, 64, 128]
    __nv_bfloat16* __restrict__ out,
    int T, int n_heads, int num_hh,
    int has_lower_bound, float lower_bound
) {
    const int head = blockIdx.x;
    const int v_half = blockIdx.y;
    const int tid = threadIdx.x;
    const int K_DIM = 128;
    const int V_DIM = 64;
    const int V_TILE = 32;
    const int v0 = v_half * V_TILE;
    const size_t layer_elems = (size_t)n_heads * V_DIM * K_DIM;

    float s[V_TILE];
    float* st_head = state + ((size_t)head * V_DIM + v0) * K_DIM;
    #pragma unroll
    for (int vi = 0; vi < V_TILE; ++vi) s[vi] = st_head[vi * K_DIM + tid];

    float a_val = -expf(bf16_to_f32(A_log[head]));
    float dt_b = bf16_to_f32(dt_bias[head]);
    const float q_scale = rsqrtf((float)K_DIM);

    __shared__ float s_reduce[4];
    __shared__ float s_v[V_TILE];
    __shared__ float s_mat[V_TILE][4]; // Batched warp reductions -> 32x fewer __syncthreads()!
    const int wid = tid >> 5;
    const int lane = tid & 31;

    for (int t = 0; t < T; ++t) {
        float d_in = bf16_to_f32(decay_raw[(size_t)t * n_heads + head]);
        float g = a_val * softplusf_exact(d_in + dt_b);
        if (has_lower_bound && g < lower_bound) g = lower_bound;
        float exp_g = expf(g);

        for (int hh = 0; hh < num_hh; ++hh) {
            size_t k_off = (((size_t)t * n_heads + head) * num_hh + hh) * K_DIM + tid;
            float kv = bf16_to_f32(k[k_off]);

            float wsum = warp_sum(kv * kv);
            if (lane == 0) s_reduce[wid] = wsum;
            if (tid < V_TILE) {
                size_t v_off = (((size_t)t * n_heads + head) * num_hh + hh) * V_DIM + v0 + tid;
                s_v[tid] = bf16_to_f32(v[v_off]);
            }
            __syncthreads();
            float k_norm = kv * rsqrtf(s_reduce[0] + s_reduce[1] + s_reduce[2] + s_reduce[3] + 1e-6f);

            if (hh == 0) {
                #pragma unroll
                for (int vi = 0; vi < V_TILE; ++vi) s[vi] *= exp_g;
            }
            float beta = sigmoidf_exact(bf16_to_f32(beta_raw[((size_t)t * n_heads + head) * num_hh + hh]));

            // Batched across all 32 vi rows -> ONE __syncthreads() instead of 64! (100% bit-exact!)
            #pragma unroll
            for (int vi = 0; vi < V_TILE; ++vi) {
                float p = warp_sum(s[vi] * k_norm);
                if (lane == 0) s_mat[vi][wid] = p;
            }
            __syncthreads();
            #pragma unroll
            for (int vi = 0; vi < V_TILE; ++vi) {
                float pred = s_mat[vi][0] + s_mat[vi][1] + s_mat[vi][2] + s_mat[vi][3];
                float delta = (s_v[vi] - pred) * beta;
                s[vi] = fmaf(delta, k_norm, s[vi]);
            }
            __syncthreads();
        }

        size_t q_off = ((size_t)t * n_heads + head) * K_DIM + tid;
        float qv = bf16_to_f32(q[q_off]);
        float qw = warp_sum(qv * qv);
        if (lane == 0) s_reduce[wid] = qw;
        __syncthreads();
        float q_norm = qv * rsqrtf(s_reduce[0] + s_reduce[1] + s_reduce[2] + s_reduce[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int vi = 0; vi < V_TILE; ++vi) {
            float o = warp_sum(s[vi] * q_norm);
            if (lane == 0) s_mat[vi][wid] = o;
        }
        __syncthreads();
        if (tid < V_TILE) {
            float ov = s_mat[tid][0] + s_mat[tid][1] + s_mat[tid][2] + s_mat[tid][3];
            out[((size_t)t * n_heads + head) * V_DIM + v0 + tid] = f32_to_bf16(ov);
        }
        __syncthreads();

        // Save snapshot after token t (for t < T-1; token T-1 goes straight into state!)
        if (t < T - 1) {
            float* sn = snap_state + (size_t)t * layer_elems + ((size_t)head * V_DIM + v0) * K_DIM;
            #pragma unroll
            for (int vi = 0; vi < V_TILE; ++vi) sn[vi * K_DIM + tid] = s[vi];
        }
    }

    #pragma unroll
    for (int vi = 0; vi < V_TILE; ++vi) st_head[vi * K_DIM + tid] = s[vi];
}

// Fast batched rollback kernel: copies snap[slot] -> live state for all 32 GDP layers in 1 launch!
extern "C" __global__ void m5_copy_f32_strided(
    const float* __restrict__ snap_base,  // [num_layers, T_snap, layer_elems]
    float* __restrict__ live_base,        // [num_layers, layer_elems]
    int slot, int T_snap, size_t layer_elems, int num_layers
) {
    int layer = blockIdx.y;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (layer >= num_layers || idx >= layer_elems) return;
    const float* src = snap_base + ((size_t)layer * T_snap + slot) * layer_elems;
    live_base[(size_t)layer * layer_elems + idx] = src[idx];
}

extern "C" __global__ void m5_copy_u16_strided(
    const uint16_t* __restrict__ snap_base,
    uint16_t* __restrict__ live_base,
    int slot, int T_snap, size_t layer_elems, int num_layers
) {
    int layer = blockIdx.y;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (layer >= num_layers || idx >= layer_elems) return;
    const uint16_t* src = snap_base + ((size_t)layer * T_snap + slot) * layer_elems;
    live_base[(size_t)layer * layer_elems + idx] = src[idx];
}

// ============================================================================
// 16. Wave 3: Unique-Expert Grouped M<=4 MXFP4 MoE (Zero duplicate expert reads!)
//     100% CUDA-Graph compatible (fixed grid.y = T*topk, early-exit when blockIdx.y >= *u_count).
// ============================================================================
extern "C" __global__ void m5_moe_group_unique_resident(
    const int* __restrict__ topk_ids,
    const uint8_t* __restrict__ base_w1, size_t stride_w1,
    const uint8_t* __restrict__ base_s1, size_t stride_s1,
    const uint8_t* __restrict__ base_w2, size_t stride_w2,
    const uint8_t* __restrict__ base_s2, size_t stride_s2,
    int* __restrict__ u_count,      // [2]: [0]=singleton_count, [1]=multi_count
    int* __restrict__ u_mask,       // [64] (0..39 singletons, 40..59 multi)
    int* __restrict__ u_slots,      // [64*4]
    const uint8_t** __restrict__ u_w1_ptrs,
    const uint8_t** __restrict__ u_s1_ptrs,
    const uint8_t** __restrict__ u_w2_ptrs,
    const uint8_t** __restrict__ u_s2_ptrs,
    int T, int topk
) {
    // 128-thread parallel bitmask grouping over up to 512 experts & T <= 8 (singletons 0..63, multi 64..127!)
    __shared__ uint32_t s_mask[512];
    __shared__ int16_t s_slots[512 * 8];
    __shared__ int s_scnt;
    __shared__ int s_mcnt;

    int tid = threadIdx.x;
    #pragma unroll
    for (int i = tid; i < 512; i += 128) s_mask[i] = 0u;
    if (tid == 0) { s_scnt = 0; s_mcnt = 0; }
    __syncthreads();

    int total = T * topk;
    if (tid < total) {
        int e = __ldg(topk_ids + tid);
        int t = tid / topk;
        atomicOr(&s_mask[e], 1u << t);
        s_slots[e * 8 + t] = (int16_t)tid;
    }
    __syncthreads();

    #pragma unroll
    for (int i = tid; i < 512; i += 128) {
        uint32_t m = s_mask[i];
        if (m != 0u) {
            int n_toks = __popc(m);
            int u = (n_toks == 1) ? atomicAdd(&s_scnt, 1) : (64 + atomicAdd(&s_mcnt, 1));
            u_mask[u] = (int)m;
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                u_slots[u * 8 + t] = (m & (1u << t)) ? (int)s_slots[i * 8 + t] : -1;
            }
            u_w1_ptrs[u] = base_w1 + (size_t)i * stride_w1;
            u_s1_ptrs[u] = base_s1 + (size_t)i * stride_s1;
            u_w2_ptrs[u] = base_w2 + (size_t)i * stride_w2;
            u_s2_ptrs[u] = base_s2 + (size_t)i * stride_s2;
        }
    }
    __syncthreads();
    if (tid == 0) {
        u_count[0] = s_scnt;
        u_count[1] = s_mcnt;
    }
}

template <int NT>
__device__ __forceinline__ void moe_mxfp4_fc1_grouped_nt(
    const __nv_bfloat16* __restrict__ x_latent,
    const int (&tok_ids)[4],
    const int (&slot_ids)[4],
    const uint8_t* __restrict__ w1_ptr,
    const uint8_t* __restrict__ s1_ptr,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, float clamp_scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (n >= H_exp) return;

    int KG = D_lat >> 5;
    const uint4* w_row16 = reinterpret_cast<const uint4*>(w1_ptr + (size_t)n * (D_lat >> 1));
    const uint8_t* s_row = s1_ptr + (size_t)n * KG;

    const uint4* x8[NT];
    #pragma unroll
    for (int k = 0; k < NT; ++k) {
        x8[k] = reinterpret_cast<const uint4*>(x_latent + (size_t)tok_ids[k] * D_lat);
    }

    float acc[NT];
    #pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

    for (int g = lane; g < KG; g += 32) {
        float scale = e8m0_to_f32(__ldg(s_row + g));
        uint4 packed = __ldg(w_row16 + g);
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&packed);
        float gsum[NT];
        #pragma unroll
        for (int k = 0; k < NT; ++k) gsum[k] = 0.0f;

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 xv[NT];
            #pragma unroll
            for (int k = 0; k < NT; ++k) xv[k] = __ldg(x8[k] + (g << 2) + q);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 w2 = e2m1x2_to_f32x2(wb[(q << 2) + p]);
                #pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[k]);
                    float2 x2 = __bfloat1622float2(xp[p]);
                    gsum[k] = fmaf(x2.x, w2.x, gsum[k]);
                    gsum[k] = fmaf(x2.y, w2.y, gsum[k]);
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < NT; ++k) acc[k] = fmaf(gsum[k], scale, acc[k]);
    }

    #pragma unroll
    for (int k = 0; k < NT; ++k) {
        float sum = warp_sum(acc[k]);
        if (lane == 0) {
            float c = clamp_scale * tanhf(sum / clamp_scale);
            float r = (c > 0.0f) ? c : 0.0f;
            mid_out[(size_t)slot_ids[k] * H_exp + n] = f32_to_bf16(r * r);
        }
    }
}

// Dedicated low-register (~36 reg, 100% occupancy!) singleton NT=1 FC1 kernel (75% of experts!)
extern "C" __global__ void m5_moe_mxfp4_fc1_grouped(
    const __nv_bfloat16* __restrict__ x_latent,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w1_ptrs,
    const uint8_t* const* __restrict__ u_s1_ptrs,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, float clamp_scale
) {
    int u = blockIdx.y;
    if (u >= __ldg(u_count + 0)) return;
    int mask = __ldg(u_mask + u);
    int t = __ffs(mask) - 1;
    int tok_ids[4] = { t, 0, 0, 0 };
    int slot_ids[4] = { __ldg(u_slots + u * 8 + t), 0, 0, 0 };
    moe_mxfp4_fc1_grouped_nt<1>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale);
}

// Multi-token NT=2,3,4 FC1 kernel (u = 40 + blockIdx.y)
extern "C" __global__ void m5_moe_mxfp4_fc1_multi(
    const __nv_bfloat16* __restrict__ x_latent,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w1_ptrs,
    const uint8_t* const* __restrict__ u_s1_ptrs,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, float clamp_scale
) {
    int m_idx = blockIdx.y;
    if (m_idx >= __ldg(u_count + 1)) return;
    int u = 64 + m_idx;
    int mask = __ldg(u_mask + u);
    int all_t[8], all_s[8], n_toks = 0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (mask & (1 << t)) {
            all_t[n_toks] = t;
            all_s[n_toks] = __ldg(u_slots + u * 8 + t);
            n_toks++;
        }
    }
    for (int off = 0; off < n_toks; off += 4) {
        int chunk = min(4, n_toks - off);
        int tok_ids[4] = {0,0,0,0}, slot_ids[4] = {0,0,0,0};
        for (int k = 0; k < chunk; ++k) { tok_ids[k] = all_t[off + k]; slot_ids[k] = all_s[off + k]; }
        switch (chunk) {
            case 1: moe_mxfp4_fc1_grouped_nt<1>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
            case 2: moe_mxfp4_fc1_grouped_nt<2>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
            case 3: moe_mxfp4_fc1_grouped_nt<3>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
            default: moe_mxfp4_fc1_grouped_nt<4>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
        }
    }
}

template <int NT>
__device__ __forceinline__ void moe_mxfp4_fc2_grouped_nt(
    const __nv_bfloat16* __restrict__ mid_in,
    const int (&slot_ids)[4],
    const uint8_t* __restrict__ w2_ptr,
    const uint8_t* __restrict__ s2_ptr,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (d >= D_lat) return;

    int KG = H_exp >> 5;
    const uint4* w_row16 = reinterpret_cast<const uint4*>(w2_ptr + (size_t)d * (H_exp >> 1));
    const uint8_t* s_row = s2_ptr + (size_t)d * KG;

    const uint4* m8[NT];
    #pragma unroll
    for (int k = 0; k < NT; ++k) {
        m8[k] = reinterpret_cast<const uint4*>(mid_in + (size_t)slot_ids[k] * H_exp);
    }

    float acc[NT];
    #pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

    for (int g = lane; g < KG; g += 32) {
        float scale = e8m0_to_f32(__ldg(s_row + g));
        uint4 packed = __ldg(w_row16 + g);
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&packed);
        float gsum[NT];
        #pragma unroll
        for (int k = 0; k < NT; ++k) gsum[k] = 0.0f;

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 mv[NT];
            #pragma unroll
            for (int k = 0; k < NT; ++k) mv[k] = __ldg(m8[k] + (g << 2) + q);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 w2 = e2m1x2_to_f32x2(wb[(q << 2) + p]);
                #pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&mv[k]);
                    float2 m2 = __bfloat1622float2(mp[p]);
                    gsum[k] = fmaf(m2.x, w2.x, gsum[k]);
                    gsum[k] = fmaf(m2.y, w2.y, gsum[k]);
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < NT; ++k) acc[k] = fmaf(gsum[k], scale, acc[k]);
    }

    #pragma unroll
    for (int k = 0; k < NT; ++k) {
        float dot = warp_sum(acc[k]);
        if (lane == 0) {
            int slot = slot_ids[k];
            moe_part[(size_t)slot * D_lat + d] = dot * __ldg(topk_weights + slot);
        }
    }
}

// Dedicated low-register (~36 reg, 100% occupancy!) singleton NT=1 FC2 kernel!
extern "C" __global__ void m5_moe_mxfp4_fc2_grouped(
    const __nv_bfloat16* __restrict__ mid_in,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w2_ptrs,
    const uint8_t* const* __restrict__ u_s2_ptrs,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int u = blockIdx.y;
    if (u >= __ldg(u_count + 0)) return;
    int mask = __ldg(u_mask + u);
    int t = __ffs(mask) - 1;
    int slot_ids[4] = { __ldg(u_slots + u * 8 + t), 0, 0, 0 };
    moe_mxfp4_fc2_grouped_nt<1>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp);
}

// Multi-token NT=2,3,4 FC2 kernel (u = 40 + blockIdx.y)
extern "C" __global__ void m5_moe_mxfp4_fc2_multi(
    const __nv_bfloat16* __restrict__ mid_in,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w2_ptrs,
    const uint8_t* const* __restrict__ u_s2_ptrs,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int m_idx = blockIdx.y;
    if (m_idx >= __ldg(u_count + 1)) return;
    int u = 64 + m_idx;
    int mask = __ldg(u_mask + u);
    int all_s[8], n_toks = 0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (mask & (1 << t)) all_s[n_toks++] = __ldg(u_slots + u * 8 + t);
    }
    for (int off = 0; off < n_toks; off += 4) {
        int chunk = min(4, n_toks - off);
        int slot_ids[4] = {0,0,0,0};
        for (int k = 0; k < chunk; ++k) slot_ids[k] = all_s[off + k];
        switch (chunk) {
            case 1: moe_mxfp4_fc2_grouped_nt<1>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
            case 2: moe_mxfp4_fc2_grouped_nt<2>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
            case 3: moe_mxfp4_fc2_grouped_nt<3>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
            default: moe_mxfp4_fc2_grouped_nt<4>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
        }
    }
}

// ============================================================================
// Wave 4C: Expert-Grouped Prefill MXFP4 MoE (eliminates 5-10x redundant weight reads!)
// ============================================================================
extern "C" __global__ void m5_moe_prefill_bucket(
    const int* __restrict__ topk_ids,    // [total_slots]
    int* __restrict__ exp_counts,        // [512]
    int* __restrict__ exp_offsets,       // [513]
    int* __restrict__ active_exps,       // [512]
    int* __restrict__ active_count,      // [1]
    int* __restrict__ sorted_slots,      // [total_slots]
    int total_slots
) {
    // 1 block x 256 threads: exact deterministic CSR bucketing by expert ID 0..511
    __shared__ int s_cnt[512];
    __shared__ int s_cur[512];
    int tid = threadIdx.x;
    for (int i = tid; i < 512; i += 256) s_cnt[i] = 0;
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        int e = __ldg(topk_ids + i);
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int n_act = 0;
        for (int e = 0; e < 512; ++e) {
            s_cur[e] = acc;
            exp_offsets[e] = acc;
            exp_counts[e] = s_cnt[e];
            if (s_cnt[e] > 0) active_exps[n_act++] = e;
            acc += s_cnt[e];
        }
        exp_offsets[512] = acc;
        *active_count = n_act;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        int e = __ldg(topk_ids + i);
        int dst = atomicAdd(&s_cur[e], 1);
        sorted_slots[dst] = i;
    }
}

// Wave-2C Blackwell Tensor-Core (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32) MXFP4 MoE Prefill:
// Note: E2M1 (2 sig bits) * UE8M0 (exact power of 2) is 100% EXACTLY representable in BF16 (7 mantissa bits)!
// Block: 128 threads (4 warps) -> M_BLK=64 rows x N_BLK=32 tokens per tile, 2.5 KB SMEM, 0 spills!
__device__ __forceinline__ void m5_mma_m16n8k16_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t m5_fp4x2_scaled_bf16x2(uint8_t b, float sc) {
    float2 f = e2m1x2_to_f32x2(b);
    __nv_bfloat162 h = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<const uint32_t*>(&h);
}

extern "C" __global__ void m5_moe_mxfp4_fc1_prefill(
    const __nv_bfloat16* __restrict__ x_latent,
    const int* __restrict__ active_exps,
    const int* __restrict__ active_count,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_slots,
    const uint8_t* __restrict__ base_w1, size_t stride_w1,
    const uint8_t* __restrict__ base_s1, size_t stride_s1,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, int topk, float clamp_scale
) {
    int a_idx = blockIdx.y;
    if (a_idx >= __ldg(active_count)) return;
    int e = __ldg(active_exps + a_idx);
    int beg = __ldg(exp_offsets + e);
    int end = __ldg(exp_offsets + e + 1);
    int cnt = end - beg;
    if (cnt <= 0) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int m_base = blockIdx.x * 64 + warp_id * 16;
    int r0 = m_base + gid;
    int r1 = r0 + 8;

    int KG = D_lat >> 5;
    const uint8_t* w1_ptr = base_w1 + (size_t)e * stride_w1;
    const uint8_t* s1_ptr = base_s1 + (size_t)e * stride_s1;
    const uint8_t* w0_row = (r0 < H_exp) ? (w1_ptr + (size_t)r0 * (D_lat >> 1)) : nullptr;
    const uint8_t* w1_row = (r1 < H_exp) ? (w1_ptr + (size_t)r1 * (D_lat >> 1)) : nullptr;
    const uint8_t* s0_row = (r0 < H_exp) ? (s1_ptr + (size_t)r0 * KG) : nullptr;
    const uint8_t* s1_row = (r1 < H_exp) ? (s1_ptr + (size_t)r1 * KG) : nullptr;

    __shared__ int s_tok[32];
    __shared__ int s_slot[32];
    __shared__ __align__(16) __nv_bfloat16 s_X[32][40];

    int xt = threadIdx.x >> 2;
    int xk4 = threadIdx.x & 3;

    for (int pos = 0; pos < cnt; pos += 32) {
        int nt = min(32, cnt - pos);
        if (threadIdx.x < nt) {
            int sl = __ldg(sorted_slots + beg + pos + threadIdx.x);
            s_slot[threadIdx.x] = sl;
            s_tok[threadIdx.x] = sl / topk;
        }
        __syncthreads();

        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
        float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
        float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
        float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

        for (int g = 0; g < KG; ++g) {
            uint4 xv = (xt < nt)
                ? __ldg(reinterpret_cast<const uint4*>(x_latent + (size_t)s_tok[xt] * D_lat) + (g << 2) + xk4)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_X[xt][xk4 * 8]) = xv;
            __syncthreads();

            float sc0 = s0_row ? e8m0_to_f32(__ldg(s0_row + g)) : 0.0f;
            float sc1 = s1_row ? e8m0_to_f32(__ldg(s1_row + g)) : 0.0f;
            const uint8_t* wg0 = w0_row ? (w0_row + (g << 4)) : nullptr;
            const uint8_t* wg1 = w1_row ? (w1_row + (g << 4)) : nullptr;

            // K-half 0 (k = 0..15)
            {
                uint32_t a0 = wg0 ? m5_fp4x2_scaled_bf16x2(__ldg(wg0 + tid4), sc0) : 0u;
                uint32_t a1 = wg1 ? m5_fp4x2_scaled_bf16x2(__ldg(wg1 + tid4), sc1) : 0u;
                uint32_t a2 = wg0 ? m5_fp4x2_scaled_bf16x2(__ldg(wg0 + tid4 + 4), sc0) : 0u;
                uint32_t a3 = wg1 ? m5_fp4x2_scaled_bf16x2(__ldg(wg1 + tid4 + 4), sc1) : 0u;

                const uint32_t* bx0 = reinterpret_cast<const uint32_t*>(&s_X[gid][0]);
                m5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0, a1, a2, a3, bx0[tid4], bx0[tid4 + 4]);
                if (nt > 8) {
                    const uint32_t* bx1 = reinterpret_cast<const uint32_t*>(&s_X[8 + gid][0]);
                    m5_mma_m16n8k16_bf16(c10, c11, c12, c13, a0, a1, a2, a3, bx1[tid4], bx1[tid4 + 4]);
                }
                if (nt > 16) {
                    const uint32_t* bx2 = reinterpret_cast<const uint32_t*>(&s_X[16 + gid][0]);
                    m5_mma_m16n8k16_bf16(c20, c21, c22, c23, a0, a1, a2, a3, bx2[tid4], bx2[tid4 + 4]);
                }
                if (nt > 24) {
                    const uint32_t* bx3 = reinterpret_cast<const uint32_t*>(&s_X[24 + gid][0]);
                    m5_mma_m16n8k16_bf16(c30, c31, c32, c33, a0, a1, a2, a3, bx3[tid4], bx3[tid4 + 4]);
                }
            }
            // K-half 1 (k = 16..31)
            {
                uint32_t a0 = wg0 ? m5_fp4x2_scaled_bf16x2(__ldg(wg0 + tid4 + 8), sc0) : 0u;
                uint32_t a1 = wg1 ? m5_fp4x2_scaled_bf16x2(__ldg(wg1 + tid4 + 8), sc1) : 0u;
                uint32_t a2 = wg0 ? m5_fp4x2_scaled_bf16x2(__ldg(wg0 + tid4 + 12), sc0) : 0u;
                uint32_t a3 = wg1 ? m5_fp4x2_scaled_bf16x2(__ldg(wg1 + tid4 + 12), sc1) : 0u;

                const uint32_t* bx0 = reinterpret_cast<const uint32_t*>(&s_X[gid][16]);
                m5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0, a1, a2, a3, bx0[tid4], bx0[tid4 + 4]);
                if (nt > 8) {
                    const uint32_t* bx1 = reinterpret_cast<const uint32_t*>(&s_X[8 + gid][16]);
                    m5_mma_m16n8k16_bf16(c10, c11, c12, c13, a0, a1, a2, a3, bx1[tid4], bx1[tid4 + 4]);
                }
                if (nt > 16) {
                    const uint32_t* bx2 = reinterpret_cast<const uint32_t*>(&s_X[16 + gid][16]);
                    m5_mma_m16n8k16_bf16(c20, c21, c22, c23, a0, a1, a2, a3, bx2[tid4], bx2[tid4 + 4]);
                }
                if (nt > 24) {
                    const uint32_t* bx3 = reinterpret_cast<const uint32_t*>(&s_X[24 + gid][16]);
                    m5_mma_m16n8k16_bf16(c30, c31, c32, c33, a0, a1, a2, a3, bx3[tid4], bx3[tid4 + 4]);
                }
            }
            __syncthreads();
        }

        auto store_tile = [&](int base_t, float v0, float v1, float v2, float v3) {
            int t0 = base_t + tid4 * 2;
            int t1 = t0 + 1;
            if (r0 < H_exp) {
                if (t0 < nt) { float c = clamp_scale * tanhf(v0 / clamp_scale); float r = (c > 0.0f) ? c : 0.0f; mid_out[(size_t)s_slot[t0] * H_exp + r0] = f32_to_bf16(r * r); }
                if (t1 < nt) { float c = clamp_scale * tanhf(v1 / clamp_scale); float r = (c > 0.0f) ? c : 0.0f; mid_out[(size_t)s_slot[t1] * H_exp + r0] = f32_to_bf16(r * r); }
            }
            if (r1 < H_exp) {
                if (t0 < nt) { float c = clamp_scale * tanhf(v2 / clamp_scale); float r = (c > 0.0f) ? c : 0.0f; mid_out[(size_t)s_slot[t0] * H_exp + r1] = f32_to_bf16(r * r); }
                if (t1 < nt) { float c = clamp_scale * tanhf(v3 / clamp_scale); float r = (c > 0.0f) ? c : 0.0f; mid_out[(size_t)s_slot[t1] * H_exp + r1] = f32_to_bf16(r * r); }
            }
        };
        store_tile(0, c00, c01, c02, c03);
        if (nt > 8)  store_tile(8, c10, c11, c12, c13);
        if (nt > 16) store_tile(16, c20, c21, c22, c23);
        if (nt > 24) store_tile(24, c30, c31, c32, c33);
        __syncthreads();
    }
}

extern "C" __global__ void m5_moe_mxfp4_fc2_prefill(
    const __nv_bfloat16* __restrict__ mid_in,
    const int* __restrict__ active_exps,
    const int* __restrict__ active_count,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_slots,
    const uint8_t* __restrict__ base_w2, size_t stride_w2,
    const uint8_t* __restrict__ base_s2, size_t stride_s2,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int a_idx = blockIdx.y;
    if (a_idx >= __ldg(active_count)) return;
    int e = __ldg(active_exps + a_idx);
    int beg = __ldg(exp_offsets + e);
    int end = __ldg(exp_offsets + e + 1);
    int cnt = end - beg;
    if (cnt <= 0) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int m_base = blockIdx.x * 64 + warp_id * 16;
    int r0 = m_base + gid;
    int r1 = r0 + 8;

    int KG = H_exp >> 5;
    const uint8_t* w2_ptr = base_w2 + (size_t)e * stride_w2;
    const uint8_t* s2_ptr = base_s2 + (size_t)e * stride_s2;
    const uint8_t* w0_row = (r0 < D_lat) ? (w2_ptr + (size_t)r0 * (H_exp >> 1)) : nullptr;
    const uint8_t* w1_row = (r1 < D_lat) ? (w2_ptr + (size_t)r1 * (H_exp >> 1)) : nullptr;
    const uint8_t* s0_row = (r0 < D_lat) ? (s2_ptr + (size_t)r0 * KG) : nullptr;
    const uint8_t* s1_row = (r1 < D_lat) ? (s2_ptr + (size_t)r1 * KG) : nullptr;

    __shared__ int s_slot[32];
    __shared__ __align__(16) __nv_bfloat16 s_X[32][40];

    int xt = threadIdx.x >> 2;
    int xk4 = threadIdx.x & 3;

    for (int pos = 0; pos < cnt; pos += 32) {
        int nt = min(32, cnt - pos);
        if (threadIdx.x < nt) {
            s_slot[threadIdx.x] = __ldg(sorted_slots + beg + pos + threadIdx.x);
        }
        __syncthreads();

        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
        float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
        float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
        float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

        for (int g = 0; g < KG; ++g) {
            uint4 mv = (xt < nt)
                ? __ldg(reinterpret_cast<const uint4*>(mid_in + (size_t)s_slot[xt] * H_exp) + (g << 2) + xk4)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_X[xt][xk4 * 8]) = mv;
            __syncthreads();

            float sc0 = s0_row ? e8m0_to_f32(__ldg(s0_row + g)) : 0.0f;
            float sc1 = s1_row ? e8m0_to_f32(__ldg(s1_row + g)) : 0.0f;
            const uint8_t* wg0 = w0_row ? (w0_row + (g << 4)) : nullptr;
            const uint8_t* wg1 = w1_row ? (w1_row + (g << 4)) : nullptr;

            {
                uint32_t a0 = wg0 ? m5_fp4x2_scaled_bf16x2(__ldg(wg0 + tid4), sc0) : 0u;
                uint32_t a1 = wg1 ? m5_fp4x2_scaled_bf16x2(__ldg(wg1 + tid4), sc1) : 0u;
                uint32_t a2 = wg0 ? m5_fp4x2_scaled_bf16x2(__ldg(wg0 + tid4 + 4), sc0) : 0u;
                uint32_t a3 = wg1 ? m5_fp4x2_scaled_bf16x2(__ldg(wg1 + tid4 + 4), sc1) : 0u;

                const uint32_t* bx0 = reinterpret_cast<const uint32_t*>(&s_X[gid][0]);
                m5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0, a1, a2, a3, bx0[tid4], bx0[tid4 + 4]);
                if (nt > 8) {
                    const uint32_t* bx1 = reinterpret_cast<const uint32_t*>(&s_X[8 + gid][0]);
                    m5_mma_m16n8k16_bf16(c10, c11, c12, c13, a0, a1, a2, a3, bx1[tid4], bx1[tid4 + 4]);
                }
                if (nt > 16) {
                    const uint32_t* bx2 = reinterpret_cast<const uint32_t*>(&s_X[16 + gid][0]);
                    m5_mma_m16n8k16_bf16(c20, c21, c22, c23, a0, a1, a2, a3, bx2[tid4], bx2[tid4 + 4]);
                }
                if (nt > 24) {
                    const uint32_t* bx3 = reinterpret_cast<const uint32_t*>(&s_X[24 + gid][0]);
                    m5_mma_m16n8k16_bf16(c30, c31, c32, c33, a0, a1, a2, a3, bx3[tid4], bx3[tid4 + 4]);
                }
            }
            {
                uint32_t a0 = wg0 ? m5_fp4x2_scaled_bf16x2(__ldg(wg0 + tid4 + 8), sc0) : 0u;
                uint32_t a1 = wg1 ? m5_fp4x2_scaled_bf16x2(__ldg(wg1 + tid4 + 8), sc1) : 0u;
                uint32_t a2 = wg0 ? m5_fp4x2_scaled_bf16x2(__ldg(wg0 + tid4 + 12), sc0) : 0u;
                uint32_t a3 = wg1 ? m5_fp4x2_scaled_bf16x2(__ldg(wg1 + tid4 + 12), sc1) : 0u;

                const uint32_t* bx0 = reinterpret_cast<const uint32_t*>(&s_X[gid][16]);
                m5_mma_m16n8k16_bf16(c00, c01, c02, c03, a0, a1, a2, a3, bx0[tid4], bx0[tid4 + 4]);
                if (nt > 8) {
                    const uint32_t* bx1 = reinterpret_cast<const uint32_t*>(&s_X[8 + gid][16]);
                    m5_mma_m16n8k16_bf16(c10, c11, c12, c13, a0, a1, a2, a3, bx1[tid4], bx1[tid4 + 4]);
                }
                if (nt > 16) {
                    const uint32_t* bx2 = reinterpret_cast<const uint32_t*>(&s_X[16 + gid][16]);
                    m5_mma_m16n8k16_bf16(c20, c21, c22, c23, a0, a1, a2, a3, bx2[tid4], bx2[tid4 + 4]);
                }
                if (nt > 24) {
                    const uint32_t* bx3 = reinterpret_cast<const uint32_t*>(&s_X[24 + gid][16]);
                    m5_mma_m16n8k16_bf16(c30, c31, c32, c33, a0, a1, a2, a3, bx3[tid4], bx3[tid4 + 4]);
                }
            }
            __syncthreads();
        }

        auto store_tile = [&](int base_t, float v0, float v1, float v2, float v3) {
            int t0 = base_t + tid4 * 2;
            int t1 = t0 + 1;
            int sl0 = (t0 < nt) ? s_slot[t0] : 0;
            int sl1 = (t1 < nt) ? s_slot[t1] : 0;
            float tw0 = (t0 < nt) ? __ldg(topk_weights + sl0) : 0.0f;
            float tw1 = (t1 < nt) ? __ldg(topk_weights + sl1) : 0.0f;
            if (r0 < D_lat) {
                if (t0 < nt) moe_part[(size_t)sl0 * D_lat + r0] = v0 * tw0;
                if (t1 < nt) moe_part[(size_t)sl1 * D_lat + r0] = v1 * tw1;
            }
            if (r1 < D_lat) {
                if (t0 < nt) moe_part[(size_t)sl0 * D_lat + r1] = v2 * tw0;
                if (t1 < nt) moe_part[(size_t)sl1 * D_lat + r1] = v3 * tw1;
            }
        };
        store_tile(0, c00, c01, c02, c03);
        if (nt > 8)  store_tile(8, c10, c11, c12, c13);
        if (nt > 16) store_tile(16, c20, c21, c22, c23);
        if (nt > 24) store_tile(24, c30, c31, c32, c33);
        __syncthreads();
    }
}

// ============================================================================
// H2: Signed Block-256 Walsh-Hadamard 2-Bit Gaussian Lloyd-Max MoE Kernels
// ============================================================================
// Packs 4 x 2-bit codes per byte (q0 | q1<<2 | q2<<4 | q3<<6) + 1 FP16 scale/row.
// Shrinks Flash 422B 36x target MoE from 200.81 GiB -> 94.80 GiB (100% resident in 121 GiB!).

__device__ __forceinline__ float m5_h2_code_val(uint32_t q);
__device__ __forceinline__ float m5_h3_code_val(uint32_t q);
__device__ __constant__ float M5_H2_CENTROID[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};

__device__ __constant__ float2 M5_H2_PAIR_LUT[16] = {
    {-1.5104176f, -1.5104176f}, {-0.4527800f, -1.5104176f},
    { 0.4527800f, -1.5104176f}, { 1.5104176f, -1.5104176f},
    {-1.5104176f, -0.4527800f}, {-0.4527800f, -0.4527800f},
    { 0.4527800f, -0.4527800f}, { 1.5104176f, -0.4527800f},
    {-1.5104176f,  0.4527800f}, {-0.4527800f,  0.4527800f},
    { 0.4527800f,  0.4527800f}, { 1.5104176f,  0.4527800f},
    {-1.5104176f,  1.5104176f}, {-0.4527800f,  1.5104176f},
    { 0.4527800f,  1.5104176f}, { 1.5104176f,  1.5104176f},
};

__device__ __forceinline__ float m5_h2_sign(int k) {
    uint32_t h = static_cast<uint32_t>(k) * 0x9e3779b9u + 0x7f4a7c15u;
    h = (h ^ (h >> 16)) * 0x85ebca6bu;
    h = (h ^ (h >> 13)) * 0xc2b2ae35u;
    h ^= (h >> 16);
    return (h & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float m5_fwht256_block(float v, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float peer = __shfl_xor_sync(0xFFFFFFFFu, v, s);
        v = (lane & s) ? (peer - v) : (v + peer);
    }
    smem[tid] = v;
    __syncthreads();
    #pragma unroll
    for (int s = 32; s < 256; s <<= 1) {
        float peer = smem[tid ^ s];
        v = (tid & s) ? (peer - v) : (v + peer);
        __syncthreads();
        smem[tid] = v;
        __syncthreads();
    }
    return v * 0.0625f; // 1 / sqrt(256)
}

// In-place Signed Block-256 FWHT on BF16 activation vectors [n_vecs, K], K % 256 == 0.
// Grid: (K / 256, n_vecs), Block: (256)
extern "C" __global__ void m5_signed_fwht256_bf16(
    __nv_bfloat16* __restrict__ x,
    int n_vecs, int K
) {
    int vec = blockIdx.y;
    if (vec >= n_vecs) return;
    int base_k = blockIdx.x * 256;
    int k = base_k + threadIdx.x;
    __shared__ float smem[256];
    float v = __bfloat162float(x[(size_t)vec * K + k]) * m5_h2_sign(k);
    v = m5_fwht256_block(v, smem);
    x[(size_t)vec * K + k] = __float2bfloat16(v);
}

// Online GPU MXFP4 -> H2 converter: 1 block (256 threads) per row, K <= 7168, K % 256 == 0.
// Grid: (rows), Block: (256)
extern "C" __global__ void m5_quant_mxfp4_to_h2(
    const uint8_t* __restrict__ w_mxfp4,
    const uint8_t* __restrict__ s_mxfp4,
    uint8_t* __restrict__ out_codes,
    uint16_t* __restrict__ out_scales,
    int rows, int K
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int n_chunks = K >> 8; // K / 256

    __shared__ float s_row[7168];
    __shared__ float s_fwht[256];
    __shared__ float s_red[8];

    const uint8_t* w_ptr = w_mxfp4 + (size_t)row * (K >> 1);
    const uint8_t* s_ptr = s_mxfp4 + (size_t)row * (K >> 5);

    float sum_sq = 0.0f;
    for (int ch = 0; ch < n_chunks; ++ch) {
        int k = (ch << 8) + tid;
        uint8_t byte_val = w_ptr[k >> 1];
        uint8_t nib = (k & 1) ? (byte_val >> 4) : (byte_val & 0x0Fu);
        float fp4_val = (nib & 7u) == 0 ? 0.0f :
                        (nib & 7u) == 1 ? 0.5f :
                        (nib & 7u) == 2 ? 1.0f :
                        (nib & 7u) == 3 ? 1.5f :
                        (nib & 7u) == 4 ? 2.0f :
                        (nib & 7u) == 5 ? 3.0f :
                        (nib & 7u) == 6 ? 4.0f : 6.0f;
        if (nib & 8u) fp4_val = -fp4_val;
        int e = (int)s_ptr[k >> 5] - 127;
        float w = ldexpf(fp4_val, e) * m5_h2_sign(k);
        float wr = m5_fwht256_block(w, s_fwht);
        s_row[k] = wr;
        sum_sq += wr * wr;
    }

    // Block reduce sum_sq
    sum_sq = warp_sum(sum_sq);
    if ((tid & 31) == 0) s_red[tid >> 5] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = fmaxf(sqrtf(tot / (float)K), 1e-8f);
    }
    __syncthreads();
    float scale = s_red[0];

    // 3 iterations of exact Least-Squares Lloyd-Max scale refinement
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        float inv_s = 1.0f / scale;
        float num = 0.0f;
        float den = 0.0f;
        for (int ch = 0; ch < n_chunks; ++ch) {
            float v = s_row[(ch << 8) + tid];
            float vn = v * inv_s;
            int q = (vn >= -0.9815988f) + (vn >= 0.0f) + (vn >= 0.9815988f);
            float c = M5_H2_CENTROID[q];
            num += v * c;
            den += c * c;
        }
        num = warp_sum(num);
        den = warp_sum(den);
        if ((tid & 31) == 0) {
            s_fwht[tid >> 5] = num;
            s_red[tid >> 5] = den;
        }
        __syncthreads();
        if (tid == 0) {
            float tn = 0.0f, td = 0.0f;
            for (int i = 0; i < 8; ++i) { tn += s_fwht[i]; td += s_red[i]; }
            s_red[0] = fmaxf(tn / fmaxf(td, 1e-12f), 1e-8f);
        }
        __syncthreads();
        scale = s_red[0];
    }

    // Final norm-preserving scale (prevents ReLU^2 squared energy shrinkage across 28-36 MoE layers!)
    {
        float inv_s0 = 1.0f / scale;
        float w2_acc = 0.0f, c2_acc = 0.0f;
        for (int ch = 0; ch < n_chunks; ++ch) {
            float v = s_row[(ch << 8) + tid];
            float vn = v * inv_s0;
            int q = (vn >= -0.9815988f) + (vn >= 0.0f) + (vn >= 0.9815988f);
            float c = m5_h2_code_val((uint32_t)q);
            w2_acc += v * v;
            c2_acc += c * c;
        }
        w2_acc = warp_sum(w2_acc);
        c2_acc = warp_sum(c2_acc);
        if ((tid & 31) == 0) { s_fwht[tid >> 5] = w2_acc; s_red[tid >> 5] = c2_acc; }
        __syncthreads();
        if (tid == 0) {
            float tw = 0.0f, tc = 0.0f;
            for (int i = 0; i < 8; ++i) { tw += s_fwht[i]; tc += s_red[i]; }
            s_red[0] = fmaxf(sqrtf(tw / fmaxf(tc, 1e-12f)), 1e-8f);
        }
        __syncthreads();
    }
    float out_scale_np = s_red[0];

    // Pack 4 x 2-bit codes per byte using LS-assigned thresholds, store norm-preserving scale!
    float inv_s = 1.0f / scale;
    uint8_t* dst = out_codes + (size_t)row * (K >> 2);
    int n_bytes = K >> 2;
    for (int b = tid; b < n_bytes; b += 256) {
        int k0 = b << 2;
        float v0 = s_row[k0 + 0] * inv_s;
        float v1 = s_row[k0 + 1] * inv_s;
        float v2 = s_row[k0 + 2] * inv_s;
        float v3 = s_row[k0 + 3] * inv_s;
        uint8_t q0 = (uint8_t)((v0 >= -0.9815988f) + (v0 >= 0.0f) + (v0 >= 0.9815988f));
        uint8_t q1 = (uint8_t)((v1 >= -0.9815988f) + (v1 >= 0.0f) + (v1 >= 0.9815988f));
        uint8_t q2 = (uint8_t)((v2 >= -0.9815988f) + (v2 >= 0.0f) + (v2 >= 0.9815988f));
        uint8_t q3 = (uint8_t)((v3 >= -0.9815988f) + (v3 >= 0.0f) + (v3 >= 0.9815988f));
        dst[b] = (uint8_t)(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6));
    }
    if (tid == 0) {
        out_scales[row] = __half_as_ushort(__float2half(out_scale_np));
    }
}

__device__ __forceinline__ float m5_h2_code_val(uint32_t q) {
    float mag = (((q ^ (q >> 1)) & 1u) ? 0.4527800f : 1.5104176f);
    return (q & 2u) ? mag : -mag;
}

__device__ __forceinline__ float2 m5_h2_unpack2(uint32_t nib) {
    // 1-cycle PRMT LUT for {-1.5107422, -0.4528809, +0.4528809, +1.5107422} in FP16
    uint32_t q0 = nib & 3u;
    uint32_t q1 = (nib >> 2) & 3u;
    uint32_t sel = 0x1010u + q0 * 0x22u + q1 * 0x2200u;
    uint32_t h2 = __byte_perm(0xB73FBE0Bu, 0x3E0B373Fu, sel);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float m5_h2_dot16(uint32_t w32, const __nv_bfloat162* x8) {
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 wv = m5_h2_unpack2(w32 >> (j * 4));
        float2 xv = __bfloat1622float2(x8[j]);
        acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, acc));
    }
    return acc;
}

// H2 FC1 for T=1 / MTP (unbatched slot pointers)
extern "C" __global__ void m5_moe_h2_fc1_act(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint16_t* const* __restrict__ s1_ptrs,
    __nv_bfloat16* __restrict__ mid_out,
    int T_topk, int topk, int H_exp, int D_lat, float clamp_scale
) {
    int slot = blockIdx.y;
    if (slot >= T_topk) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (h >= H_exp) return;

    int tok = slot / topk;
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w1_ptrs[slot] + (size_t)h * (D_lat >> 2));
    const __nv_bfloat162* x_row = reinterpret_cast<const __nv_bfloat162*>(x_latent + (size_t)tok * D_lat);
    int n_words = D_lat >> 4; // D_lat / 16

    float acc = 0.0f;
    for (int idx = lane; idx < n_words; idx += 32) {
        uint32_t w32 = __ldg(w_row + idx);
        const uint4* xp = reinterpret_cast<const uint4*>(x_row + idx * 8);
        uint4 xlo = __ldg(xp + 0);
        uint4 xhi = __ldg(xp + 1);
        __nv_bfloat162 x8[8];
        *reinterpret_cast<uint4*>(&x8[0]) = xlo;
        *reinterpret_cast<uint4*>(&x8[4]) = xhi;
        acc += m5_h2_dot16(w32, x8);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float v = acc * __half2float(__ushort_as_half(__ldg(s1_ptrs[slot] + h)));
        float c = clamp_scale * tanhf(v / clamp_scale);
        float r = (c > 0.0f) ? c : 0.0f;
        mid_out[(size_t)slot * H_exp + h] = __float2bfloat16(r * r);
    }
}

// H2 FC2 for T=1 / MTP
extern "C" __global__ void m5_moe_h2_fc2_part(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint16_t* const* __restrict__ s2_ptrs,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int T_topk, int D_lat, int H_exp
) {
    int slot = blockIdx.y;
    if (slot >= T_topk) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (d >= D_lat) return;

    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w2_ptrs[slot] + (size_t)d * (H_exp >> 2));
    const __nv_bfloat162* x_row = reinterpret_cast<const __nv_bfloat162*>(mid_in + (size_t)slot * H_exp);
    int n_words = H_exp >> 4;

    float acc = 0.0f;
    for (int idx = lane; idx < n_words; idx += 32) {
        uint32_t w32 = __ldg(w_row + idx);
        const uint4* xp = reinterpret_cast<const uint4*>(x_row + idx * 8);
        uint4 xlo = __ldg(xp + 0);
        uint4 xhi = __ldg(xp + 1);
        __nv_bfloat162 x8[8];
        *reinterpret_cast<uint4*>(&x8[0]) = xlo;
        *reinterpret_cast<uint4*>(&x8[4]) = xhi;
        acc += m5_h2_dot16(w32, x8);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float sc = __half2float(__ushort_as_half(__ldg(s2_ptrs[slot] + d)));
        moe_part[(size_t)slot * D_lat + d] = acc * sc * topk_weights[slot];
    }
}

template <int NT>
__device__ __forceinline__ void moe_h2_fc1_grouped_nt(
    const __nv_bfloat16* __restrict__ x_latent,
    const int (&tok_ids)[4],
    const int (&slot_ids)[4],
    const uint8_t* __restrict__ w1_ptr,
    const uint16_t* __restrict__ s1_ptr,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, float clamp_scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (h >= H_exp) return;

    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w1_ptr + (size_t)h * (D_lat >> 2));
    int n_words = D_lat >> 4;
    float acc[NT];
    #pragma unroll
    for (int i = 0; i < NT; ++i) acc[i] = 0.0f;

    for (int idx = lane; idx < n_words; idx += 32) {
        uint32_t w32 = __ldg(w_row + idx);
        // Decode 8 weights once, share across all NT tokens (low register footprint!)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t w16 = (half == 0) ? w32 : (w32 >> 16);
            float2 w0 = m5_h2_unpack2(w16);
            float2 w1 = m5_h2_unpack2(w16 >> 4);
            float2 w2 = m5_h2_unpack2(w16 >> 8);
            float2 w3 = m5_h2_unpack2(w16 >> 12);
            #pragma unroll
            for (int i = 0; i < NT; ++i) {
                const __nv_bfloat162* x_row = reinterpret_cast<const __nv_bfloat162*>(x_latent + (size_t)tok_ids[i] * D_lat);
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + idx * 8) + half);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 x0 = __bfloat1622float2(xb[0]);
                float2 x1 = __bfloat1622float2(xb[1]);
                float2 x2 = __bfloat1622float2(xb[2]);
                float2 x3 = __bfloat1622float2(xb[3]);
                acc[i] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[i]));
                acc[i] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[i]));
                acc[i] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[i]));
                acc[i] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[i]));
            }
        }
    }
    float sc = __half2float(__ushort_as_half(__ldg(s1_ptr + h)));
    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        float v = warp_sum(acc[i]) * sc;
        if (lane == 0) {
            float c = clamp_scale * tanhf(v / clamp_scale);
            float r = (c > 0.0f) ? c : 0.0f;
            mid_out[(size_t)slot_ids[i] * H_exp + h] = __float2bfloat16(r * r);
        }
    }
}

extern "C" __global__ void m5_moe_h2_fc1_grouped(
    const __nv_bfloat16* __restrict__ x_latent,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w1_ptrs,
    const uint16_t* const* __restrict__ u_s1_ptrs,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, float clamp_scale
) {
    int u = blockIdx.y;
    if (u >= __ldg(u_count + 0)) return;
    int mask = __ldg(u_mask + u);
    int t = __ffs(mask) - 1;
    int tok_ids[4] = { t, 0, 0, 0 };
    int slot_ids[4] = { __ldg(u_slots + u * 8 + t), 0, 0, 0 };
    moe_h2_fc1_grouped_nt<1>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale);
}

extern "C" __global__ void m5_moe_h2_fc1_multi(
    const __nv_bfloat16* __restrict__ x_latent,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w1_ptrs,
    const uint16_t* const* __restrict__ u_s1_ptrs,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, float clamp_scale
) {
    int m_idx = blockIdx.y;
    if (m_idx >= __ldg(u_count + 1)) return;
    int u = 64 + m_idx;
    int mask = __ldg(u_mask + u);
    int all_t[8], all_s[8], n_toks = 0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (mask & (1 << t)) {
            all_t[n_toks] = t;
            all_s[n_toks] = __ldg(u_slots + u * 8 + t);
            n_toks++;
        }
    }
    for (int off = 0; off < n_toks; off += 4) {
        int chunk = min(4, n_toks - off);
        int tok_ids[4] = {0,0,0,0}, slot_ids[4] = {0,0,0,0};
        for (int k = 0; k < chunk; ++k) { tok_ids[k] = all_t[off + k]; slot_ids[k] = all_s[off + k]; }
        switch (chunk) {
            case 1: moe_h2_fc1_grouped_nt<1>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
            case 2: moe_h2_fc1_grouped_nt<2>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
            case 3: moe_h2_fc1_grouped_nt<3>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
            default: moe_h2_fc1_grouped_nt<4>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
        }
    }
}

template <int NT>
__device__ __forceinline__ void moe_h2_fc2_grouped_nt(
    const __nv_bfloat16* __restrict__ mid_in,
    const int (&slot_ids)[4],
    const uint8_t* __restrict__ w2_ptr,
    const uint16_t* __restrict__ s2_ptr,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (d >= D_lat) return;

    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w2_ptr + (size_t)d * (H_exp >> 2));
    int n_words = H_exp >> 4;
    float acc[NT];
    #pragma unroll
    for (int i = 0; i < NT; ++i) acc[i] = 0.0f;

    for (int idx = lane; idx < n_words; idx += 32) {
        uint32_t w32 = __ldg(w_row + idx);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t w16 = (half == 0) ? w32 : (w32 >> 16);
            float2 w0 = m5_h2_unpack2(w16);
            float2 w1 = m5_h2_unpack2(w16 >> 4);
            float2 w2 = m5_h2_unpack2(w16 >> 8);
            float2 w3 = m5_h2_unpack2(w16 >> 12);
            #pragma unroll
            for (int i = 0; i < NT; ++i) {
                const __nv_bfloat162* x_row = reinterpret_cast<const __nv_bfloat162*>(mid_in + (size_t)slot_ids[i] * H_exp);
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + idx * 8) + half);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 x0 = __bfloat1622float2(xb[0]);
                float2 x1 = __bfloat1622float2(xb[1]);
                float2 x2 = __bfloat1622float2(xb[2]);
                float2 x3 = __bfloat1622float2(xb[3]);
                acc[i] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[i]));
                acc[i] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[i]));
                acc[i] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[i]));
                acc[i] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[i]));
            }
        }
    }
    float sc = __half2float(__ushort_as_half(__ldg(s2_ptr + d)));
    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        float v = warp_sum(acc[i]) * sc;
        if (lane == 0) {
            moe_part[(size_t)slot_ids[i] * D_lat + d] = v * topk_weights[slot_ids[i]];
        }
    }
}

extern "C" __global__ void m5_moe_h2_fc2_grouped(
    const __nv_bfloat16* __restrict__ mid_in,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w2_ptrs,
    const uint16_t* const* __restrict__ u_s2_ptrs,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int u = blockIdx.y;
    if (u >= __ldg(u_count + 0)) return;
    int mask = __ldg(u_mask + u);
    int t = __ffs(mask) - 1;
    int slot_ids[4] = { __ldg(u_slots + u * 8 + t), 0, 0, 0 };
    moe_h2_fc2_grouped_nt<1>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp);
}

extern "C" __global__ void m5_moe_h2_fc2_multi(
    const __nv_bfloat16* __restrict__ mid_in,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w2_ptrs,
    const uint16_t* const* __restrict__ u_s2_ptrs,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int m_idx = blockIdx.y;
    if (m_idx >= __ldg(u_count + 1)) return;
    int u = 64 + m_idx;
    int mask = __ldg(u_mask + u);
    int all_s[8], n_toks = 0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (mask & (1 << t)) all_s[n_toks++] = __ldg(u_slots + u * 8 + t);
    }
    for (int off = 0; off < n_toks; off += 4) {
        int chunk = min(4, n_toks - off);
        int slot_ids[4] = {0,0,0,0};
        for (int k = 0; k < chunk; ++k) slot_ids[k] = all_s[off + k];
        switch (chunk) {
            case 1: moe_h2_fc2_grouped_nt<1>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
            case 2: moe_h2_fc2_grouped_nt<2>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
            case 3: moe_h2_fc2_grouped_nt<3>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
            default: moe_h2_fc2_grouped_nt<4>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
        }
    }
}

// Expert-grouped H2 Prefill FC1 (T > 4)
extern "C" __global__ void m5_moe_h2_fc1_prefill(
    const __nv_bfloat16* __restrict__ x_latent,
    const int* __restrict__ active_exps,
    const int* __restrict__ active_count,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_slots,
    const uint8_t* __restrict__ base_w1, uint64_t stride_w1,
    const uint16_t* __restrict__ base_s1, uint64_t stride_s1,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, int topk, float clamp_scale
) {
    int ai = blockIdx.y;
    if (ai >= __ldg(active_count)) return;
    int e = __ldg(active_exps + ai);
    int start = __ldg(exp_offsets + e);
    int end = __ldg(exp_offsets + e + 1);
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (h >= H_exp) return;

    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(base_w1 + (uint64_t)e * stride_w1 + (size_t)h * (D_lat >> 2));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(base_s1) + (uint64_t)e * stride_s1);
    float sc = __half2float(__ushort_as_half(__ldg(s_row + h)));
    int n_words = D_lat >> 4;

    for (int p = start; p < end; p += 4) {
        int n = min(4, end - p);
        int slots[4], toks[4];
        for (int i = 0; i < n; ++i) {
            slots[i] = __ldg(sorted_slots + p + i);
            toks[i] = slots[i] / topk;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int idx = lane; idx < n_words; idx += 32) {
            uint32_t w32 = __ldg(w_row + idx);
            for (int i = 0; i < n; ++i) {
                const __nv_bfloat162* x_row = reinterpret_cast<const __nv_bfloat162*>(x_latent + (size_t)toks[i] * D_lat);
                const uint4* xp = reinterpret_cast<const uint4*>(x_row + idx * 8);
                uint4 xlo = __ldg(xp + 0);
                uint4 xhi = __ldg(xp + 1);
                __nv_bfloat162 x8[8];
                *reinterpret_cast<uint4*>(&x8[0]) = xlo;
                *reinterpret_cast<uint4*>(&x8[4]) = xhi;
                acc[i] += m5_h2_dot16(w32, x8);
            }
        }
        for (int i = 0; i < n; ++i) {
            float v = warp_sum(acc[i]) * sc;
            if (lane == 0) {
                float c = clamp_scale * tanhf(v / clamp_scale);
                float r = (c > 0.0f) ? c : 0.0f;
                mid_out[(size_t)slots[i] * H_exp + h] = __float2bfloat16(r * r);
            }
        }
    }
}

// Expert-grouped H2 Prefill FC2 (T > 4)
extern "C" __global__ void m5_moe_h2_fc2_prefill(
    const __nv_bfloat16* __restrict__ mid_in,
    const int* __restrict__ active_exps,
    const int* __restrict__ active_count,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_slots,
    const uint8_t* __restrict__ base_w2, uint64_t stride_w2,
    const uint16_t* __restrict__ base_s2, uint64_t stride_s2,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int ai = blockIdx.y;
    if (ai >= __ldg(active_count)) return;
    int e = __ldg(active_exps + ai);
    int start = __ldg(exp_offsets + e);
    int end = __ldg(exp_offsets + e + 1);
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int d = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (d >= D_lat) return;

    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(base_w2 + (uint64_t)e * stride_w2 + (size_t)d * (H_exp >> 2));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(base_s2) + (uint64_t)e * stride_s2);
    float sc = __half2float(__ushort_as_half(__ldg(s_row + d)));
    int n_words = H_exp >> 4;

    for (int p = start; p < end; p += 4) {
        int n = min(4, end - p);
        int slots[4];
        for (int i = 0; i < n; ++i) slots[i] = __ldg(sorted_slots + p + i);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int idx = lane; idx < n_words; idx += 32) {
            uint32_t w32 = __ldg(w_row + idx);
            for (int i = 0; i < n; ++i) {
                const __nv_bfloat162* x_row = reinterpret_cast<const __nv_bfloat162*>(mid_in + (size_t)slots[i] * H_exp);
                const uint4* xp = reinterpret_cast<const uint4*>(x_row + idx * 8);
                uint4 xlo = __ldg(xp + 0);
                uint4 xhi = __ldg(xp + 1);
                __nv_bfloat162 x8[8];
                *reinterpret_cast<uint4*>(&x8[0]) = xlo;
                *reinterpret_cast<uint4*>(&x8[4]) = xhi;
                acc[i] += m5_h2_dot16(w32, x8);
            }
        }
        for (int i = 0; i < n; ++i) {
            float v = warp_sum(acc[i]) * sc;
            if (lane == 0) {
                moe_part[(size_t)slots[i] * D_lat + d] = v * topk_weights[slots[i]];
            }
        }
    }
}


// ============================================================================
// H3: Signed Block-256 Walsh-Hadamard 3-Bit Gaussian Lloyd-Max (14.64 dB SQNR!)
// ============================================================================
// Exact 3.000 bpw bit-plane layout per 32 weights (12 bytes = 3 x uint32):
//   word 0 (lo0): 16 x 2-bit low bits (q[0..15] & 3)
//   word 1 (lo1): 16 x 2-bit low bits (q[16..31] & 3)
//   word 2 (hi):  32 x 1-bit high bits ((q[0..31] >> 2) & 1)
// Plus 1 FP16 scale per row -> 3.006 bpw! Zero cross-word bit splits, 0 spills!

__device__ __constant__ float M5_H3_CENTROID[8] = {
    -2.1519457f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519457f
};

// Midpoints between adjacent H3 centroids:
// t0=-1.7479275, t1=-1.0499573, t2=-0.5005497, t3=0.0, t4=0.5005497, t5=1.0499573, t6=1.7479275
__device__ __forceinline__ int m5_h3_quant_val(float vn) {
    return (vn >= -1.7479275f) + (vn >= -1.0499573f) + (vn >= -0.5005497f) +
           (vn >=  0.0f)       + (vn >=  0.5005497f) + (vn >=  1.0499573f) +
           (vn >=  1.7479275f);
}

// Online GPU MXFP4 -> H3 converter (Per-Row Norm-Preserving Sign-Magnitude Row-SoA)
// Grid: (rows), Block: (256)
extern "C" __global__ void m5_quant_mxfp4_to_h3(
    const uint8_t* __restrict__ w_mxfp4,
    const uint8_t* __restrict__ s_mxfp4,
    uint8_t* __restrict__ out_codes,
    uint16_t* __restrict__ out_scales,
    int rows, int K
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int n_chunks = K >> 8;

    __shared__ float s_row[7168];
    __shared__ float s_fwht[256];
    __shared__ float s_red[8];

    const uint8_t* w_ptr = w_mxfp4 + (size_t)row * (K >> 1);
    const uint8_t* s_ptr = s_mxfp4 + (size_t)row * (K >> 5);

    float sum_sq = 0.0f;
    for (int ch = 0; ch < n_chunks; ++ch) {
        int k = (ch << 8) + tid;
        uint8_t byte_val = w_ptr[k >> 1];
        uint8_t nib = (k & 1) ? (byte_val >> 4) : (byte_val & 0x0Fu);
        float fp4_val = (nib & 7u) == 0 ? 0.0f :
                        (nib & 7u) == 1 ? 0.5f :
                        (nib & 7u) == 2 ? 1.0f :
                        (nib & 7u) == 3 ? 1.5f :
                        (nib & 7u) == 4 ? 2.0f :
                        (nib & 7u) == 5 ? 3.0f :
                        (nib & 7u) == 6 ? 4.0f : 6.0f;
        if (nib & 8u) fp4_val = -fp4_val;
        int e = (int)s_ptr[k >> 5] - 127;
        float w = ldexpf(fp4_val, e) * m5_h2_sign(k);
        float wr = m5_fwht256_block(w, s_fwht);
        s_row[k] = wr;
        sum_sq += wr * wr;
    }

    sum_sq = warp_sum(sum_sq);
    if ((tid & 31) == 0) s_red[tid >> 5] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_red[i];
        s_red[0] = fmaxf(sqrtf(tot / (float)K), 1e-8f);
    }
    __syncthreads();
    float scale = s_red[0];

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        float inv_s = 1.0f / scale;
        float num = 0.0f, den = 0.0f;
        for (int ch = 0; ch < n_chunks; ++ch) {
            float v = s_row[(ch << 8) + tid];
            int q = m5_h3_quant_val(v * inv_s);
            float c = M5_H3_CENTROID[q];
            num += v * c;
            den += c * c;
        }
        num = warp_sum(num);
        den = warp_sum(den);
        if ((tid & 31) == 0) { s_fwht[tid >> 5] = num; s_red[tid >> 5] = den; }
        __syncthreads();
        if (tid == 0) {
            float tn = 0.0f, td = 0.0f;
            for (int i = 0; i < 8; ++i) { tn += s_fwht[i]; td += s_red[i]; }
            s_red[0] = fmaxf(tn / fmaxf(td, 1e-12f), 1e-8f);
        }
        __syncthreads();
        scale = s_red[0];
    }

    {
        float inv_s0 = 1.0f / scale;
        float w2_acc = 0.0f, c2_acc = 0.0f;
        for (int ch = 0; ch < n_chunks; ++ch) {
            float v = s_row[(ch << 8) + tid];
            int q = m5_h3_quant_val(v * inv_s0);
            float c = M5_H3_CENTROID[q];
            w2_acc += v * v;
            c2_acc += c * c;
        }
        w2_acc = warp_sum(w2_acc);
        c2_acc = warp_sum(c2_acc);
        if ((tid & 31) == 0) { s_fwht[tid >> 5] = w2_acc; s_red[tid >> 5] = c2_acc; }
        __syncthreads();
        if (tid == 0) {
            float tw = 0.0f, tc = 0.0f;
            for (int i = 0; i < 8; ++i) { tw += s_fwht[i]; tc += s_red[i]; }
            s_red[0] = fmaxf(sqrtf(tw / fmaxf(tc, 1e-12f)), 1e-8f);
        }
        __syncthreads();
    }
    float out_scale_np = s_red[0];

    float inv_s = 1.0f / scale;
    int n_groups = K >> 5;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(out_codes + (size_t)row * (n_groups * 12));
    for (int g = tid; g < n_groups; g += 256) {
        int k0 = g << 5;
        uint32_t lo0 = 0u, lo1 = 0u, hi = 0u;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t q = (uint32_t)m5_h3_quant_val(s_row[k0 + j] * inv_s);
            uint32_t neg = (q < 4u) ? 1u : 0u;
            uint32_t mag = (q >= 4u) ? (q - 4u) : (3u - q);
            lo0 |= mag << (j * 2);
            hi  |= neg << j;
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t q = (uint32_t)m5_h3_quant_val(s_row[k0 + 16 + j] * inv_s);
            uint32_t neg = (q < 4u) ? 1u : 0u;
            uint32_t mag = (q >= 4u) ? (q - 4u) : (3u - q);
            lo1 |= mag << (j * 2);
            hi  |= neg << (16 + j);
        }
        dst32[g]                = lo0;
        dst32[n_groups + g]     = lo1;
        dst32[2 * n_groups + g] = hi;
    }
    if (tid == 0) out_scales[row] = __half_as_ushort(__float2half(out_scale_np));
}

__device__ __forceinline__ float subwarp_sum_8(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
    return v;
}

__device__ __forceinline__ float subwarp_sum_16(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 4, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 16);
    return v;
}

__device__ __forceinline__ float2 m5_h3_unpack2(uint32_t m01, uint32_t s01) {
    // Sign-Magnitude 1-cycle PRMT LUT for {0.245117, 0.755859, 1.343750, 2.152344} in FP16
    uint32_t m0 = m01 & 3u;
    uint32_t m1 = (m01 >> 2) & 3u;
    uint32_t sel = 0x1010u + m0 * 0x22u + m1 * 0x2200u;
    uint32_t sign = ((s01 & 1u) << 15) | ((s01 & 2u) << 30);
    uint32_t h2 = __byte_perm(0x3A0C33D8u, 0x404E3D60u, sel) ^ sign;
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

template <int NT>
__device__ __forceinline__ void m5_h3_dot32_nt(
    uint32_t lo0, uint32_t lo1, uint32_t hi,
    const __nv_bfloat16* __restrict__ x_base,
    const int (&row_ids)[4],
    int row_stride, int g,
    float (&acc)[NT]
) {
    #pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        uint32_t m16 = (chunk == 0) ? lo0 : (chunk == 1) ? (lo0 >> 16) : (chunk == 2) ? lo1 : (lo1 >> 16);
        uint32_t s8  = hi >> (chunk * 8);
        float2 w0 = m5_h3_unpack2(m16,      s8);
        float2 w1 = m5_h3_unpack2(m16 >> 4, s8 >> 2);
        float2 w2 = m5_h3_unpack2(m16 >> 8, s8 >> 4);
        float2 w3 = m5_h3_unpack2(m16 >> 12, s8 >> 6);
        #pragma unroll
        for (int i = 0; i < NT; ++i) {
            const __nv_bfloat162* x_row = reinterpret_cast<const __nv_bfloat162*>(x_base + (size_t)row_ids[i] * row_stride);
            uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_row + g * 16) + chunk);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 x0 = __bfloat1622float2(xb[0]);
            float2 x1 = __bfloat1622float2(xb[1]);
            float2 x2 = __bfloat1622float2(xb[2]);
            float2 x3 = __bfloat1622float2(xb[3]);
            acc[i] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[i]));
            acc[i] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[i]));
            acc[i] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[i]));
            acc[i] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[i]));
        }
    }
}

// Unified GROUP=8 / GROUP=16 Act/Part so T=1 (MTP=0) and T=4 (MTP=3) have 100% IDENTICAL FP32 reduction order!
extern "C" __global__ void m5_moe_h3_fc1_act(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint16_t* const* __restrict__ s1_ptrs,
    __nv_bfloat16* __restrict__ mid_out,
    int T_topk, int topk, int H_exp, int D_lat, float clamp_scale
) {
    int slot = blockIdx.y;
    if (slot >= T_topk) return;
    int sub_id = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int h = blockIdx.x * 32 + sub_id;
    if (h >= H_exp) return;

    int tok_ids[4] = { slot / topk, 0, 0, 0 };
    int n_groups = D_lat >> 5;
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w1_ptrs[slot] + (size_t)h * (n_groups * 12));
    float acc[1] = { 0.0f };
    for (int g = lane; g < n_groups; g += 8) {
        uint32_t lo0 = __ldg(w_row + g);
        uint32_t lo1 = __ldg(w_row + n_groups + g);
        uint32_t hi  = __ldg(w_row + 2 * n_groups + g);
        m5_h3_dot32_nt<1>(lo0, lo1, hi, x_latent, tok_ids, D_lat, g, acc);
    }
    float sc = __half2float(__ushort_as_half(__ldg(s1_ptrs[slot] + h)));
    float v = subwarp_sum_8(acc[0]) * sc;
    if (lane == 0) {
        float c = clamp_scale * tanhf(v / clamp_scale);
        float r = (c > 0.0f) ? c : 0.0f;
        mid_out[(size_t)slot * H_exp + h] = __float2bfloat16(r * r);
    }
}

extern "C" __global__ void m5_moe_h3_fc2_part(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint16_t* const* __restrict__ s2_ptrs,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int T_topk, int D_lat, int H_exp
) {
    int slot = blockIdx.y;
    if (slot >= T_topk) return;
    int sub_id = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int d = blockIdx.x * 16 + sub_id;
    if (d >= D_lat) return;

    int slot_ids[4] = { slot, 0, 0, 0 };
    int n_groups = H_exp >> 5;
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w2_ptrs[slot] + (size_t)d * (n_groups * 12));
    float acc[1] = { 0.0f };
    for (int g = lane; g < n_groups; g += 16) {
        uint32_t lo0 = __ldg(w_row + g);
        uint32_t lo1 = __ldg(w_row + n_groups + g);
        uint32_t hi  = __ldg(w_row + 2 * n_groups + g);
        m5_h3_dot32_nt<1>(lo0, lo1, hi, mid_in, slot_ids, H_exp, g, acc);
    }
    float sc = __half2float(__ushort_as_half(__ldg(s2_ptrs[slot] + d)));
    float v = subwarp_sum_16(acc[0]) * sc;
    if (lane == 0) {
        moe_part[(size_t)slot * D_lat + d] = v * topk_weights[slot];
    }
}

template <int NT>
__device__ __forceinline__ void moe_h3_fc1_grouped_nt(
    const __nv_bfloat16* __restrict__ x_latent,
    const int (&tok_ids)[4],
    const int (&slot_ids)[4],
    const uint8_t* __restrict__ w1_ptr,
    const uint16_t* __restrict__ s1_ptr,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, float clamp_scale
) {
    int sub_id = threadIdx.x >> 3;
    int lane = threadIdx.x & 7;
    int h = blockIdx.x * 32 + sub_id;
    if (h >= H_exp) return;

    int n_groups = D_lat >> 5;
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w1_ptr + (size_t)h * (n_groups * 12));
    float acc[NT];
    #pragma unroll
    for (int i = 0; i < NT; ++i) acc[i] = 0.0f;

    for (int g = lane; g < n_groups; g += 8) {
        uint32_t lo0 = __ldg(w_row + g);
        uint32_t lo1 = __ldg(w_row + n_groups + g);
        uint32_t hi  = __ldg(w_row + 2 * n_groups + g);
        m5_h3_dot32_nt<NT>(lo0, lo1, hi, x_latent, tok_ids, D_lat, g, acc);
    }
    float sc = __half2float(__ushort_as_half(__ldg(s1_ptr + h)));
    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        float v = subwarp_sum_8(acc[i]) * sc;
        if (lane == 0) {
            float c = clamp_scale * tanhf(v / clamp_scale);
            float r = (c > 0.0f) ? c : 0.0f;
            mid_out[(size_t)slot_ids[i] * H_exp + h] = __float2bfloat16(r * r);
        }
    }
}

extern "C" __global__ void m5_moe_h3_fc1_grouped(
    const __nv_bfloat16* __restrict__ x_latent,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w1_ptrs,
    const uint16_t* const* __restrict__ u_s1_ptrs,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, float clamp_scale
) {
    int u = blockIdx.y;
    if (u >= __ldg(u_count + 0)) return;
    int mask = __ldg(u_mask + u);
    int t = __ffs(mask) - 1;
    int tok_ids[4] = { t, 0, 0, 0 };
    int slot_ids[4] = { __ldg(u_slots + u * 8 + t), 0, 0, 0 };
    moe_h3_fc1_grouped_nt<1>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale);
}

extern "C" __global__ void m5_moe_h3_fc1_multi(
    const __nv_bfloat16* __restrict__ x_latent,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w1_ptrs,
    const uint16_t* const* __restrict__ u_s1_ptrs,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, float clamp_scale
) {
    int m_idx = blockIdx.y;
    if (m_idx >= __ldg(u_count + 1)) return;
    int u = 64 + m_idx;
    int mask = __ldg(u_mask + u);
    int all_t[8], all_s[8], n_toks = 0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (mask & (1 << t)) {
            all_t[n_toks] = t;
            all_s[n_toks] = __ldg(u_slots + u * 8 + t);
            n_toks++;
        }
    }
    for (int off = 0; off < n_toks; off += 4) {
        int chunk = min(4, n_toks - off);
        int tok_ids[4] = {0,0,0,0}, slot_ids[4] = {0,0,0,0};
        for (int k = 0; k < chunk; ++k) { tok_ids[k] = all_t[off + k]; slot_ids[k] = all_s[off + k]; }
        switch (chunk) {
            case 1: moe_h3_fc1_grouped_nt<1>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
            case 2: moe_h3_fc1_grouped_nt<2>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
            case 3: moe_h3_fc1_grouped_nt<3>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
            default: moe_h3_fc1_grouped_nt<4>(x_latent, tok_ids, slot_ids, u_w1_ptrs[u], u_s1_ptrs[u], mid_out, H_exp, D_lat, clamp_scale); break;
        }
    }
}

template <int NT>
__device__ __forceinline__ void moe_h3_fc2_grouped_nt(
    const __nv_bfloat16* __restrict__ mid_in,
    const int (&slot_ids)[4],
    const uint8_t* __restrict__ w2_ptr,
    const uint16_t* __restrict__ s2_ptr,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int sub_id = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    int d = blockIdx.x * 16 + sub_id;
    if (d >= D_lat) return;

    int n_groups = H_exp >> 5;
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w2_ptr + (size_t)d * (n_groups * 12));
    float acc[NT];
    #pragma unroll
    for (int i = 0; i < NT; ++i) acc[i] = 0.0f;

    for (int g = lane; g < n_groups; g += 16) {
        uint32_t lo0 = __ldg(w_row + g);
        uint32_t lo1 = __ldg(w_row + n_groups + g);
        uint32_t hi  = __ldg(w_row + 2 * n_groups + g);
        m5_h3_dot32_nt<NT>(lo0, lo1, hi, mid_in, slot_ids, H_exp, g, acc);
    }
    float sc = __half2float(__ushort_as_half(__ldg(s2_ptr + d)));
    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        float v = subwarp_sum_16(acc[i]) * sc;
        if (lane == 0) {
            moe_part[(size_t)slot_ids[i] * D_lat + d] = v * topk_weights[slot_ids[i]];
        }
    }
}

extern "C" __global__ void m5_moe_h3_fc2_grouped(
    const __nv_bfloat16* __restrict__ mid_in,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w2_ptrs,
    const uint16_t* const* __restrict__ u_s2_ptrs,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int u = blockIdx.y;
    if (u >= __ldg(u_count + 0)) return;
    int mask = __ldg(u_mask + u);
    int t = __ffs(mask) - 1;
    int slot_ids[4] = { __ldg(u_slots + u * 8 + t), 0, 0, 0 };
    moe_h3_fc2_grouped_nt<1>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp);
}

extern "C" __global__ void m5_moe_h3_fc2_multi(
    const __nv_bfloat16* __restrict__ mid_in,
    const int* __restrict__ u_count,
    const int* __restrict__ u_mask,
    const int* __restrict__ u_slots,
    const uint8_t* const* __restrict__ u_w2_ptrs,
    const uint16_t* const* __restrict__ u_s2_ptrs,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int m_idx = blockIdx.y;
    if (m_idx >= __ldg(u_count + 1)) return;
    int u = 64 + m_idx;
    int mask = __ldg(u_mask + u);
    int all_s[8], n_toks = 0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (mask & (1 << t)) {
            all_s[n_toks] = __ldg(u_slots + u * 8 + t);
            n_toks++;
        }
    }
    for (int off = 0; off < n_toks; off += 4) {
        int chunk = min(4, n_toks - off);
        int slot_ids[4] = {0,0,0,0};
        for (int k = 0; k < chunk; ++k) slot_ids[k] = all_s[off + k];
        switch (chunk) {
            case 1: moe_h3_fc2_grouped_nt<1>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
            case 2: moe_h3_fc2_grouped_nt<2>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
            case 3: moe_h3_fc2_grouped_nt<3>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
            default: moe_h3_fc2_grouped_nt<4>(mid_in, slot_ids, u_w2_ptrs[u], u_s2_ptrs[u], topk_weights, moe_part, D_lat, H_exp); break;
        }
    }
}

// Wave-2C Blackwell FP16 Tensor-Core (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) H3-PRMT MoE Prefill:
// Direct 1-cycle __byte_perm PRMT -> __half2 (ZERO centroid rounding, ZERO fp16->f32->bf16 casts!)
__device__ __forceinline__ void m5_mma_m16n8k16_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t m5_h3_unpack2_f16u32(uint32_t m01, uint32_t s01) {
    uint32_t m0 = m01 & 3u;
    uint32_t m1 = (m01 >> 2) & 3u;
    uint32_t sel = 0x1010u + m0 * 0x22u + m1 * 0x2200u;
    uint32_t sign = ((s01 & 1u) << 15) | ((s01 & 2u) << 30);
    return __byte_perm(0x3A0C33D8u, 0x404E3D60u, sel) ^ sign;
}

__device__ __forceinline__ uint4 m5_bf16x8_to_f16x8(uint4 xv) {
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(&xv);
    uint4 out;
    __half2* dst = reinterpret_cast<__half2*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(src[i]);
        dst[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65500.0f), 65500.0f), fminf(fmaxf(f.y, -65500.0f), 65500.0f));
    }
    return out;
}

extern "C" __global__ void m5_moe_h3_fc1_prefill(
    const __nv_bfloat16* __restrict__ x_latent,
    const int* __restrict__ active_exps,
    const int* __restrict__ active_count,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_slots,
    const uint8_t* __restrict__ base_w1, uint64_t stride_w1,
    const uint16_t* __restrict__ base_s1, uint64_t stride_s1,
    __nv_bfloat16* __restrict__ mid_out,
    int H_exp, int D_lat, int topk, float clamp_scale
) {
    int ai = blockIdx.y;
    if (ai >= __ldg(active_count)) return;
    int e = __ldg(active_exps + ai);
    int beg = __ldg(exp_offsets + e);
    int end = __ldg(exp_offsets + e + 1);
    int cnt = end - beg;
    if (cnt <= 0) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int m_base = blockIdx.x * 64 + warp_id * 16;
    int r0 = m_base + gid;
    int r1 = r0 + 8;

    int n_groups = D_lat >> 5;
    const uint8_t* ew1 = base_w1 + (uint64_t)e * stride_w1;
    const uint16_t* es1 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(base_s1) + (uint64_t)e * stride_s1);
    const uint32_t* w0_row = (r0 < H_exp) ? reinterpret_cast<const uint32_t*>(ew1 + (size_t)r0 * (n_groups * 12)) : nullptr;
    const uint32_t* w1_row = (r1 < H_exp) ? reinterpret_cast<const uint32_t*>(ew1 + (size_t)r1 * (n_groups * 12)) : nullptr;
    float sc0 = (r0 < H_exp) ? __half2float(__ushort_as_half(__ldg(es1 + r0))) : 0.0f;
    float sc1 = (r1 < H_exp) ? __half2float(__ushort_as_half(__ldg(es1 + r1))) : 0.0f;

    __shared__ int s_tok[32];
    __shared__ int s_slot[32];
    __shared__ __align__(16) __half s_X[32][40];

    int xt = threadIdx.x >> 2;
    int xk4 = threadIdx.x & 3;

    for (int pos = 0; pos < cnt; pos += 32) {
        int nt = min(32, cnt - pos);
        if (threadIdx.x < nt) {
            int sl = __ldg(sorted_slots + beg + pos + threadIdx.x);
            s_slot[threadIdx.x] = sl;
            s_tok[threadIdx.x] = sl / topk;
        }
        __syncthreads();

        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
        float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
        float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
        float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

        for (int g = 0; g < n_groups; ++g) {
            uint4 xv = (xt < nt)
                ? m5_bf16x8_to_f16x8(__ldg(reinterpret_cast<const uint4*>(x_latent + (size_t)s_tok[xt] * D_lat) + (g << 2) + xk4))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_X[xt][xk4 * 8]) = xv;
            __syncthreads();

            uint32_t lo0_0 = w0_row ? __ldg(w0_row + g) : 0u;
            uint32_t lo1_0 = w0_row ? __ldg(w0_row + n_groups + g) : 0u;
            uint32_t hi_0  = w0_row ? __ldg(w0_row + 2 * n_groups + g) : 0u;
            uint32_t lo0_1 = w1_row ? __ldg(w1_row + g) : 0u;
            uint32_t lo1_1 = w1_row ? __ldg(w1_row + n_groups + g) : 0u;
            uint32_t hi_1  = w1_row ? __ldg(w1_row + 2 * n_groups + g) : 0u;

            {
                uint32_t a0 = m5_h3_unpack2_f16u32(lo0_0 >> (tid4 * 4), hi_0 >> (tid4 * 2));
                uint32_t a1 = m5_h3_unpack2_f16u32(lo0_1 >> (tid4 * 4), hi_1 >> (tid4 * 2));
                uint32_t a2 = m5_h3_unpack2_f16u32(lo0_0 >> (16 + tid4 * 4), hi_0 >> (8 + tid4 * 2));
                uint32_t a3 = m5_h3_unpack2_f16u32(lo0_1 >> (16 + tid4 * 4), hi_1 >> (8 + tid4 * 2));

                const uint32_t* bx0 = reinterpret_cast<const uint32_t*>(&s_X[gid][0]);
                m5_mma_m16n8k16_f16(c00, c01, c02, c03, a0, a1, a2, a3, bx0[tid4], bx0[tid4 + 4]);
                if (nt > 8) {
                    const uint32_t* bx1 = reinterpret_cast<const uint32_t*>(&s_X[8 + gid][0]);
                    m5_mma_m16n8k16_f16(c10, c11, c12, c13, a0, a1, a2, a3, bx1[tid4], bx1[tid4 + 4]);
                }
                if (nt > 16) {
                    const uint32_t* bx2 = reinterpret_cast<const uint32_t*>(&s_X[16 + gid][0]);
                    m5_mma_m16n8k16_f16(c20, c21, c22, c23, a0, a1, a2, a3, bx2[tid4], bx2[tid4 + 4]);
                }
                if (nt > 24) {
                    const uint32_t* bx3 = reinterpret_cast<const uint32_t*>(&s_X[24 + gid][0]);
                    m5_mma_m16n8k16_f16(c30, c31, c32, c33, a0, a1, a2, a3, bx3[tid4], bx3[tid4 + 4]);
                }
            }
            {
                uint32_t a0 = m5_h3_unpack2_f16u32(lo1_0 >> (tid4 * 4), hi_0 >> (16 + tid4 * 2));
                uint32_t a1 = m5_h3_unpack2_f16u32(lo1_1 >> (tid4 * 4), hi_1 >> (16 + tid4 * 2));
                uint32_t a2 = m5_h3_unpack2_f16u32(lo1_0 >> (16 + tid4 * 4), hi_0 >> (24 + tid4 * 2));
                uint32_t a3 = m5_h3_unpack2_f16u32(lo1_1 >> (16 + tid4 * 4), hi_1 >> (24 + tid4 * 2));

                const uint32_t* bx0 = reinterpret_cast<const uint32_t*>(&s_X[gid][16]);
                m5_mma_m16n8k16_f16(c00, c01, c02, c03, a0, a1, a2, a3, bx0[tid4], bx0[tid4 + 4]);
                if (nt > 8) {
                    const uint32_t* bx1 = reinterpret_cast<const uint32_t*>(&s_X[8 + gid][16]);
                    m5_mma_m16n8k16_f16(c10, c11, c12, c13, a0, a1, a2, a3, bx1[tid4], bx1[tid4 + 4]);
                }
                if (nt > 16) {
                    const uint32_t* bx2 = reinterpret_cast<const uint32_t*>(&s_X[16 + gid][16]);
                    m5_mma_m16n8k16_f16(c20, c21, c22, c23, a0, a1, a2, a3, bx2[tid4], bx2[tid4 + 4]);
                }
                if (nt > 24) {
                    const uint32_t* bx3 = reinterpret_cast<const uint32_t*>(&s_X[24 + gid][16]);
                    m5_mma_m16n8k16_f16(c30, c31, c32, c33, a0, a1, a2, a3, bx3[tid4], bx3[tid4 + 4]);
                }
            }
            __syncthreads();
        }

        auto store_tile = [&](int base_t, float v0, float v1, float v2, float v3) {
            int t0 = base_t + tid4 * 2;
            int t1 = t0 + 1;
            if (r0 < H_exp) {
                if (t0 < nt) { float c = clamp_scale * tanhf((v0 * sc0) / clamp_scale); float r = (c > 0.0f) ? c : 0.0f; mid_out[(size_t)s_slot[t0] * H_exp + r0] = __float2bfloat16(r * r); }
                if (t1 < nt) { float c = clamp_scale * tanhf((v1 * sc0) / clamp_scale); float r = (c > 0.0f) ? c : 0.0f; mid_out[(size_t)s_slot[t1] * H_exp + r0] = __float2bfloat16(r * r); }
            }
            if (r1 < H_exp) {
                if (t0 < nt) { float c = clamp_scale * tanhf((v2 * sc1) / clamp_scale); float r = (c > 0.0f) ? c : 0.0f; mid_out[(size_t)s_slot[t0] * H_exp + r1] = __float2bfloat16(r * r); }
                if (t1 < nt) { float c = clamp_scale * tanhf((v3 * sc1) / clamp_scale); float r = (c > 0.0f) ? c : 0.0f; mid_out[(size_t)s_slot[t1] * H_exp + r1] = __float2bfloat16(r * r); }
            }
        };
        store_tile(0, c00, c01, c02, c03);
        if (nt > 8)  store_tile(8, c10, c11, c12, c13);
        if (nt > 16) store_tile(16, c20, c21, c22, c23);
        if (nt > 24) store_tile(24, c30, c31, c32, c33);
        __syncthreads();
    }
}

extern "C" __global__ void m5_moe_h3_fc2_prefill(
    const __nv_bfloat16* __restrict__ mid_in,
    const int* __restrict__ active_exps,
    const int* __restrict__ active_count,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_slots,
    const uint8_t* __restrict__ base_w2, uint64_t stride_w2,
    const uint16_t* __restrict__ base_s2, uint64_t stride_s2,
    const float* __restrict__ topk_weights,
    float* __restrict__ moe_part,
    int D_lat, int H_exp
) {
    int ai = blockIdx.y;
    if (ai >= __ldg(active_count)) return;
    int e = __ldg(active_exps + ai);
    int beg = __ldg(exp_offsets + e);
    int end = __ldg(exp_offsets + e + 1);
    int cnt = end - beg;
    if (cnt <= 0) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;
    int tid4 = lane & 3;
    int m_base = blockIdx.x * 64 + warp_id * 16;
    int r0 = m_base + gid;
    int r1 = r0 + 8;

    int n_groups = H_exp >> 5;
    const uint8_t* ew2 = base_w2 + (uint64_t)e * stride_w2;
    const uint16_t* es2 = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(base_s2) + (uint64_t)e * stride_s2);
    const uint32_t* w0_row = (r0 < D_lat) ? reinterpret_cast<const uint32_t*>(ew2 + (size_t)r0 * (n_groups * 12)) : nullptr;
    const uint32_t* w1_row = (r1 < D_lat) ? reinterpret_cast<const uint32_t*>(ew2 + (size_t)r1 * (n_groups * 12)) : nullptr;
    float sc0 = (r0 < D_lat) ? __half2float(__ushort_as_half(__ldg(es2 + r0))) : 0.0f;
    float sc1 = (r1 < D_lat) ? __half2float(__ushort_as_half(__ldg(es2 + r1))) : 0.0f;

    __shared__ int s_slot[32];
    __shared__ __align__(16) __half s_X[32][40];

    int xt = threadIdx.x >> 2;
    int xk4 = threadIdx.x & 3;

    for (int pos = 0; pos < cnt; pos += 32) {
        int nt = min(32, cnt - pos);
        if (threadIdx.x < nt) {
            s_slot[threadIdx.x] = __ldg(sorted_slots + beg + pos + threadIdx.x);
        }
        __syncthreads();

        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
        float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
        float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f, c23 = 0.0f;
        float c30 = 0.0f, c31 = 0.0f, c32 = 0.0f, c33 = 0.0f;

        for (int g = 0; g < n_groups; ++g) {
            uint4 mv = (xt < nt)
                ? m5_bf16x8_to_f16x8(__ldg(reinterpret_cast<const uint4*>(mid_in + (size_t)s_slot[xt] * H_exp) + (g << 2) + xk4))
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_X[xt][xk4 * 8]) = mv;
            __syncthreads();

            uint32_t lo0_0 = w0_row ? __ldg(w0_row + g) : 0u;
            uint32_t lo1_0 = w0_row ? __ldg(w0_row + n_groups + g) : 0u;
            uint32_t hi_0  = w0_row ? __ldg(w0_row + 2 * n_groups + g) : 0u;
            uint32_t lo0_1 = w1_row ? __ldg(w1_row + g) : 0u;
            uint32_t lo1_1 = w1_row ? __ldg(w1_row + n_groups + g) : 0u;
            uint32_t hi_1  = w1_row ? __ldg(w1_row + 2 * n_groups + g) : 0u;

            {
                uint32_t a0 = m5_h3_unpack2_f16u32(lo0_0 >> (tid4 * 4), hi_0 >> (tid4 * 2));
                uint32_t a1 = m5_h3_unpack2_f16u32(lo0_1 >> (tid4 * 4), hi_1 >> (tid4 * 2));
                uint32_t a2 = m5_h3_unpack2_f16u32(lo0_0 >> (16 + tid4 * 4), hi_0 >> (8 + tid4 * 2));
                uint32_t a3 = m5_h3_unpack2_f16u32(lo0_1 >> (16 + tid4 * 4), hi_1 >> (8 + tid4 * 2));

                const uint32_t* bx0 = reinterpret_cast<const uint32_t*>(&s_X[gid][0]);
                m5_mma_m16n8k16_f16(c00, c01, c02, c03, a0, a1, a2, a3, bx0[tid4], bx0[tid4 + 4]);
                if (nt > 8) {
                    const uint32_t* bx1 = reinterpret_cast<const uint32_t*>(&s_X[8 + gid][0]);
                    m5_mma_m16n8k16_f16(c10, c11, c12, c13, a0, a1, a2, a3, bx1[tid4], bx1[tid4 + 4]);
                }
                if (nt > 16) {
                    const uint32_t* bx2 = reinterpret_cast<const uint32_t*>(&s_X[16 + gid][0]);
                    m5_mma_m16n8k16_f16(c20, c21, c22, c23, a0, a1, a2, a3, bx2[tid4], bx2[tid4 + 4]);
                }
                if (nt > 24) {
                    const uint32_t* bx3 = reinterpret_cast<const uint32_t*>(&s_X[24 + gid][0]);
                    m5_mma_m16n8k16_f16(c30, c31, c32, c33, a0, a1, a2, a3, bx3[tid4], bx3[tid4 + 4]);
                }
            }
            {
                uint32_t a0 = m5_h3_unpack2_f16u32(lo1_0 >> (tid4 * 4), hi_0 >> (16 + tid4 * 2));
                uint32_t a1 = m5_h3_unpack2_f16u32(lo1_1 >> (tid4 * 4), hi_1 >> (16 + tid4 * 2));
                uint32_t a2 = m5_h3_unpack2_f16u32(lo1_0 >> (16 + tid4 * 4), hi_0 >> (24 + tid4 * 2));
                uint32_t a3 = m5_h3_unpack2_f16u32(lo1_1 >> (16 + tid4 * 4), hi_1 >> (24 + tid4 * 2));

                const uint32_t* bx0 = reinterpret_cast<const uint32_t*>(&s_X[gid][16]);
                m5_mma_m16n8k16_f16(c00, c01, c02, c03, a0, a1, a2, a3, bx0[tid4], bx0[tid4 + 4]);
                if (nt > 8) {
                    const uint32_t* bx1 = reinterpret_cast<const uint32_t*>(&s_X[8 + gid][16]);
                    m5_mma_m16n8k16_f16(c10, c11, c12, c13, a0, a1, a2, a3, bx1[tid4], bx1[tid4 + 4]);
                }
                if (nt > 16) {
                    const uint32_t* bx2 = reinterpret_cast<const uint32_t*>(&s_X[16 + gid][16]);
                    m5_mma_m16n8k16_f16(c20, c21, c22, c23, a0, a1, a2, a3, bx2[tid4], bx2[tid4 + 4]);
                }
                if (nt > 24) {
                    const uint32_t* bx3 = reinterpret_cast<const uint32_t*>(&s_X[24 + gid][16]);
                    m5_mma_m16n8k16_f16(c30, c31, c32, c33, a0, a1, a2, a3, bx3[tid4], bx3[tid4 + 4]);
                }
            }
            __syncthreads();
        }

        auto store_tile = [&](int base_t, float v0, float v1, float v2, float v3) {
            int t0 = base_t + tid4 * 2;
            int t1 = t0 + 1;
            int sl0 = (t0 < nt) ? s_slot[t0] : 0;
            int sl1 = (t1 < nt) ? s_slot[t1] : 0;
            float tw0 = (t0 < nt) ? __ldg(topk_weights + sl0) : 0.0f;
            float tw1 = (t1 < nt) ? __ldg(topk_weights + sl1) : 0.0f;
            if (r0 < D_lat) {
                if (t0 < nt) moe_part[(size_t)sl0 * D_lat + r0] = v0 * sc0 * tw0;
                if (t1 < nt) moe_part[(size_t)sl1 * D_lat + r0] = v1 * sc0 * tw1;
            }
            if (r1 < D_lat) {
                if (t0 < nt) moe_part[(size_t)sl0 * D_lat + r1] = v2 * sc1 * tw0;
                if (t1 < nt) moe_part[(size_t)sl1 * D_lat + r1] = v3 * sc1 * tw1;
            }
        };
        store_tile(0, c00, c01, c02, c03);
        if (nt > 8)  store_tile(8, c10, c11, c12, c13);
        if (nt > 16) store_tile(16, c20, c21, c22, c23);
        if (nt > 24) store_tile(24, c30, c31, c32, c33);
        __syncthreads();
    }
}
