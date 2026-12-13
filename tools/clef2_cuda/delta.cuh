#pragma once
#include "common.cuh"

namespace clef {
namespace delta_detail {
constexpr int heads = 32, rows = 64, dim = 128;
constexpr int cells = heads * rows * dim;
constexpr int pairs = heads * rows * rows;
constexpr int states = heads * dim * dim;

__device__ inline float bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ inline float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

// The reference reduces contiguous groups of four, then across the warp.
__device__ inline float squares(const float (&a)[4]) {
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) sum += a[j] * a[j];
    #pragma unroll
    for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffff, sum, s);
    return __shfl_sync(0xffffffff, sum, 0);
}

// Preserve the scan's rounding order. For multiple chunks per sequence
// each head scans two halves with the previous total added to element 32.
static __global__ void decay(const B* a, const B* bias, const B* log_rate,
                            float* cum, int start, int n) {
    __shared__ float g[rows];
    int h = blockIdx.x, i = threadIdx.x;
    int t = start + i;
    float val = 0;
    if (t < n) {
        float x = float(a[t * heads + h]) + float(bias[h]);
        val = -expf(float(log_rate[h])) * (x > 20.f ? x : log1pf(expf(x)));
    }
    g[i] = val;
    __syncthreads();
    int width = n <= rows ? rows : rows / 2;
    for (int base = 0; base < rows; base += width) {
        if (base && i == base) g[i] += g[base - 1];
        __syncthreads();
        for (int step = 1; step < width; step *= 2) {
            if (i >= base && i < base + width && (i & step)) g[i] += g[(i & -step) - 1];
            __syncthreads();
        }
    }
    cum[h * rows + i] = g[i];
}

__device__ inline float conv(const B* packed, const B* kernel, int t, int col) {
    float sum = 0.f;
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        int pos = t + tap - 3;
        if (pos >= 0) sum += float(packed[pos * 8192 + col]) * float(kernel[col * 4 + tap]);
    }
    float u = bf(sum);
    return bf(u / (1.f + expf(-u)));
}

// One warp for each (value head, token). Adjacent value heads share Q and K.
// The convolution indexes the whole sequence, including prior chunk history.
static __global__ void prepare(const B* packed, const B* kernel, const B* b, const float* cum,
                              B* q, B* k, B* kb, B* q_decay, B* k_decay,
                              float* vb, float* faded, int start, int n) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int h = row / rows, t = start + row % rows, lane = (threadIdx.x & 31) * 4;
    float beta = t < n ? bf(sigmoid(float(b[t * heads + h]))) : 0.f;
    float qs[4], ks[4], vs[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int col = h / 2 * dim + lane + j;
        qs[j] = t < n ? conv(packed, kernel, t, col) : 0.f;
        ks[j] = t < n ? conv(packed, kernel, t, col + 2048) : 0.f;
        vs[j] = t < n ? conv(packed, kernel, t, 4096 + h * dim + lane + j) : 0.f;
    }
    float q_inv = rsqrtf(squares(qs) + 1e-6f);
    float k_inv = rsqrtf(squares(ks) + 1e-6f);
    float left = expf(cum[row]), right = expf(cum[h * rows + rows - 1] - cum[row]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int p = row * dim + lane + j;
        float query = qs[j] * q_inv * 0.08838834764831845f;
        float key = ks[j] * k_inv;
        q[p] = query;
        k[p] = key;
        kb[p] = key * beta;
        q_decay[p] = query * left;
        k_decay[p] = key * right;
        vb[p] = vs[j] * beta;
        faded[p] = key * beta * left;
    }
}

static __global__ void triangular(const B* product, B* local, const float* cum, float* system,
                                  float* vb, float* faded, const float** lhs, float** rhs) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int r = p / rows, col = p % rows;
    float scale = col <= r % rows ? expf(cum[r] - cum[r / rows * rows + col]) : 0.f;
    system[p] = float(product[p]) * scale;
    local[p] = float(local[p]) * scale;
    // Both right-hand sides use the same unit lower triangular factor.
    if (p < 2 * heads) {
        int h = p % heads;
        lhs[p] = system + h * rows * rows;
        rhs[p] = (p < heads ? vb : faded) + h * rows * dim;
    }
}

static __global__ void cast_read(const float* read, B* y) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    y[p] = read[p];
}

static __global__ void correct(const float* u, B* update) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    update[p] = u[p] - float(update[p]);
}

static __global__ void accumulate(float* state, B* state_bf, const B* change, const float* cum) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int h = p / (dim * dim);
    float next = __fmul_rn(state[p], expf(cum[(h + 1) * rows - 1])) + float(change[p]);
    state[p] = next;
    state_bf[p] = next;
}

static __global__ void finish(const B* past, const B* cur, B* z, const B* weight, int start, int n) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int h = row / rows, t = start + row % rows, lane = (threadIdx.x & 31) * 4;
    if (t >= n) return;
    float y[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int p = row * dim + lane + j;
        y[j] = bf(float(past[p]) + float(cur[p]));
    }
    float inv = rsqrtf(squares(y) / dim + 1e-6f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int p = (t * heads + h) * dim + lane + j;
        float weighted = bf(float(weight[lane + j]) * bf(y[j] * inv));
        z[p] = weighted * sigmoid(float(z[p]));
    }
}

// Matmul boundaries are BF16 under autocast, including both products that
// feed the FP32 triangular solve. The recurrent state itself stays FP32.
inline void product(Ctx& c, const B* a, const B* b, B* out, int m, int n, int k,
                    bool ta = false, bool tb = false) {
    const float one = 1, zero = 0;
    BLAS_TRY(cublasGemmStridedBatchedEx(c.blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
        ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &one,
        b, CUDA_R_16BF, tb ? k : n, n * k, a, CUDA_R_16BF, ta ? m : k, m * k,
        &zero, out, CUDA_R_16BF, n, m * n, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
} // namespace delta_detail

inline void delta(Ctx& c, const Weights& w, const B* x, B* out, int n) {
    using namespace delta_detail;
    B *packed = c.alloc<B>(size_t(n) * 8192), *z = c.alloc<B>(size_t(n) * 4096);
    B *b = c.alloc<B>(size_t(n) * heads), *a = c.alloc<B>(size_t(n) * heads);
    c.linear(x, w("linear_attn.in_proj_qkv.weight"), packed, n, 8192, 2048);
    c.linear(x, w("linear_attn.in_proj_z.weight"), z, n, 4096, 2048);
    c.linear(x, w("linear_attn.in_proj_b.weight"), b, n, heads, 2048);
    c.linear(x, w("linear_attn.in_proj_a.weight"), a, n, heads, 2048);

    float *cum = c.alloc<float>(heads * rows);
    B *q = c.alloc<B>(cells), *k = c.alloc<B>(cells), *kb = c.alloc<B>(cells);
    B *qd = c.alloc<B>(cells), *kd = c.alloc<B>(cells);
    float *u = c.alloc<float>(cells), *read = c.alloc<float>(cells);
    B *gram = c.alloc<B>(pairs), *local = c.alloc<B>(pairs);
    float *system = c.alloc<float>(pairs);
    const float** lhs = c.alloc<const float*>(2 * heads);
    float** rhs = c.alloc<float*>(2 * heads);
    float* state = c.alloc<float>(states);
    B *state_bf = c.alloc<B>(states), *change = c.alloc<B>(states);
    CUDA_TRY(cudaMemsetAsync(state, 0, states * sizeof(float)));
    CUDA_TRY(cudaMemsetAsync(state_bf, 0, states * sizeof(B)));

    const float one = 1;
    for (int start = 0; start < n; start += rows) {
        decay<<<heads, rows>>>(a, w("linear_attn.dt_bias"), w("linear_attn.A_log"), cum, start, n);
        prepare<<<cells / (4 * 128), 128>>>(packed, w("linear_attn.conv1d.weight"), b,
                                            cum, q, k, kb, qd, kd, u, read, start, n);
        product(c, kb, k, gram, rows, rows, dim, false, true);
        product(c, q, k, local, rows, rows, dim, false, true);
        triangular<<<pairs / 256, 256>>>(gram, local, cum, system, u, read, lhs, rhs);
        // Row-major L X = B is X^T L^T = B^T for column-major cuBLAS.
        BLAS_TRY(cublasStrsmBatched(c.blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
            CUBLAS_OP_N, CUBLAS_DIAG_UNIT, dim, rows, &one, lhs, rows, rhs, dim, 2 * heads));

        // Q, K and K-beta are dead after the pairwise products.
        B *past = q, *update = k, *cur = kb;
        cast_read<<<cells / 256, 256>>>(read, cur);
        product(c, cur, state_bf, update, rows, dim, dim);
        correct<<<cells / 256, 256>>>(u, update);
        product(c, qd, state_bf, past, rows, dim, dim);
        product(c, local, update, cur, rows, dim, rows);
        finish<<<cells / (4 * 128), 128>>>(past, cur, z, w("linear_attn.norm.weight"), start, n);
        if (start + rows < n) {
            product(c, kd, update, change, dim, dim, rows, true);
            accumulate<<<states / 256, 256>>>(state, state_bf, change, cum);
        }
    }
    CUDA_TRY(cudaGetLastError());
    c.linear(z, w("linear_attn.out_proj.weight"), out, n, 2048, 4096);
}
} // namespace clef
