// Looped Flash Next adapter primitives: deterministic FP32 reductions and explicit BF16 roundings.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

static __device__ float block_sum(float value) {
    __shared__ float parts[256];
    parts[threadIdx.x] = value;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) parts[threadIdx.x] += parts[threadIdx.x + stride];
        __syncthreads();
    }
    return parts[0];
}

extern "C" __global__ void tf_loop_group_norm(const float *x, const float *weight, float *out, int hc, int d) {
    const int base = blockIdx.x * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = x[base + i];
        ss += v * v;
    }
    const float rms = rsqrtf(block_sum(ss) / (float)d + 1e-6f);
    for (int i = threadIdx.x; i < d; i += blockDim.x) out[base + i] = x[base + i] * rms * weight[base + i];
}

extern "C" __global__ void tf_loop_rms(const float *x, float *out, int d) {
    const int base = blockIdx.x * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = x[base + i];
        ss += v * v;
    }
    const float sum = block_sum(ss);
    if (threadIdx.x == 0) out[blockIdx.x] = sqrtf(sum / (float)d + 1e-6f);
}

extern "C" __global__ void tf_loop_mm_at_f32(const float *x, const float *a, float *out, int rows, int cols, int rank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * rank) return;
    const int row = i / rank;
    const int r = i - row * rank;
    float sum = 0.0f;
    for (int k = 0; k < cols; ++k) sum += x[row * cols + k] * a[r * cols + k];
    out[i] = sum;
}

extern "C" __global__ void tf_loop_mm_bt_f32(const float *h, const float *b, float *out, int rows, int rank, int out_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * out_dim) return;
    const int row = i / out_dim;
    const int n = i - row * out_dim;
    float sum = 0.0f;
    for (int r = 0; r < rank; ++r) sum += h[row * rank + r] * b[n * rank + r];
    out[i] = sum;
}

extern "C" __global__ void tf_loop_entry(const float *anchor, const float *ns, const float *delta,
    const float *ref_rms, const float *gs_base, const float *gs_pass, const float *gs_rem,
    const float *gm_base, const float *gm_pass, const float *gm_rem, float *out,
    int hc, int d, int pass, int rem, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = hc * d;
    if (i >= rows * h) return;
    const int col = i % h;
    const int row = i / h;
    const float gs = gs_base[col] + gs_pass[pass * h + col] + gs_rem[rem * h + col];
    const float gm = gm_base[col] + gm_pass[pass * h + col] + gm_rem[rem * h + col];
    const float s_hat = ns[i] * ref_rms[row * hc + col / d];
    out[i] = anchor[i] + tanhf(gs) * (s_hat - anchor[i]) + gm * delta[i];
}

extern "C" __global__ void tf_loop_mixer(const float *x, const float *delta,
    const float *g_base, const float *g_pass, const float *g_rem,
    const float *dk_base, const float *dk_pass, const float *dk_rem, float *out,
    int hc, int d, int pass, int rem, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int h = hc * d;
    if (i >= rows * h) return;
    const int col = i % h;
    const float g = g_base[col] + g_pass[pass * h + col] + g_rem[rem * h + col];
    const float dk = dk_base[col] + dk_pass[pass * h + col] + dk_rem[rem * h + col];
    out[i] = x[i] + dk * x[i] + g * delta[i];
}

extern "C" __global__ void tf_loop_mm_at_bf16(const __nv_bfloat16 *x, const __nv_bfloat16 *a, __nv_bfloat16 *out, int rows, int cols, int rank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * rank) return;
    const int row = i / rank;
    const int r = i - row * rank;
    float sum = 0.0f;
    for (int k = 0; k < cols; ++k) sum += __bfloat162float(x[row * cols + k]) * __bfloat162float(a[r * cols + k]);
    out[i] = __float2bfloat16_rn(sum);
}

extern "C" __global__ void tf_loop_mm_bt_add_bf16(const __nv_bfloat16 *h, const __nv_bfloat16 *b,
    const __nv_bfloat16 *base, __nv_bfloat16 *out, int rows, int rank, int out_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * out_dim) return;
    const int row = i / out_dim;
    const int n = i - row * out_dim;
    float sum = 0.0f;
    for (int r = 0; r < rank; ++r) sum += __bfloat162float(h[row * rank + r]) * __bfloat162float(b[n * rank + r]);
    out[i] = __float2bfloat16_rn(__bfloat162float(base[i]) + sum);
}

// Planted contract control: both low-rank reductions deliberately use fp16 instead of fp32.
extern "C" __global__ void tf_loop_ctl_mm_at_half(const __nv_bfloat16 *x, const __nv_bfloat16 *a, __nv_bfloat16 *out, int rows, int cols, int rank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * rank) return;
    const int row = i / rank;
    const int r = i - row * rank;
    __half sum = __float2half(0.0f);
    for (int k = 0; k < cols; ++k) {
        const float term = __bfloat162float(x[row * cols + k]) * __bfloat162float(a[r * cols + k]);
        sum = __hadd(sum, __float2half(term));
    }
    out[i] = __float2bfloat16_rn(__half2float(sum));
}

extern "C" __global__ void tf_loop_ctl_mm_bt_add_half(const __nv_bfloat16 *h, const __nv_bfloat16 *b,
    const __nv_bfloat16 *base, __nv_bfloat16 *out, int rows, int rank, int out_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * out_dim) return;
    const int row = i / out_dim;
    const int n = i - row * out_dim;
    __half sum = __float2half(0.0f);
    for (int r = 0; r < rank; ++r) {
        const float term = __bfloat162float(h[row * rank + r]) * __bfloat162float(b[n * rank + r]);
        sum = __hadd(sum, __float2half(term));
    }
    out[i] = __float2bfloat16_rn(__bfloat162float(base[i]) + __half2float(sum));
}
