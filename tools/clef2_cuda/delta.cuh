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

// Preserve the scan order by adding the first half's total at element 32.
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

// Adjacent value heads share Q and K, and convolution includes history across chunks.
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

// Round both products to BF16 before the FP32 triangular solve and keep recurrent state in FP32.
inline void product(Ctx& c, const B* a, const B* b, B* out, int m, int n, int k,
                    bool ta = false, bool tb = false, int count = heads) {
    const float one = 1, zero = 0;
    BLAS_TRY(cublasGemmStridedBatchedEx(c.blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
        ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &one,
        b, CUDA_R_16BF, tb ? k : n, n * k, a, CUDA_R_16BF, ta ? m : k, m * k,
        &zero, out, CUDA_R_16BF, n, m * n, count, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
} // namespace delta_detail

// Split over ranks, each runs the recurrence for its share of value heads (and their key heads), then they gather z.
inline void delta(Ctx& c, const Weights& w, const B* x, B* out, int n, int out_row = 0, int out_rows = -1) {
    using namespace delta_detail;
    B *packed = c.alloc<B>(size_t(n) * 8192), *z = c.alloc<B>(size_t(n) * 4096);
    B *b = c.alloc<B>(size_t(n) * heads), *a = c.alloc<B>(size_t(n) * heads);
    auto input = c.project(x, n, 2048);
    input(w("linear_attn.in_proj_qkv.weight"), packed, 8192);
    input(w("linear_attn.in_proj_z.weight"), z, 4096);
    c.linear(x, w("linear_attn.in_proj_b.weight"), b, n, heads, 2048);
    c.linear(x, w("linear_attn.in_proj_a.weight"), a, n, heads, 2048);

    // Per-head buffers are head-major: a rank's heads are its own smaller buffers; shared inputs are read at offsets.
    const bool split = c.split.on();
    const int count = heads / c.split.world, h0 = c.split.rank * count;
    const int my_cells = count * rows * dim, my_pairs = count * rows * rows, my_states = count * dim * dim;
    const B* conv_weight = w("linear_attn.conv1d.weight");
    const B* mixed = packed;
    if (h0) {  // a rank past the first copies its heads' convolution columns to where head 0's would be
        // Queries and keys of value heads h0.. are key heads h0/2.., then the values: three column blocks.
        B* cols = c.alloc<B>(size_t(n) * 8192);
        B* kernel = c.alloc<B>(8192 * 4);
        const int from[3] = {h0 / 2 * dim, 2048 + h0 / 2 * dim, 4096 + h0 * dim}, to[3] = {0, 2048, 4096};
        const int width[3] = {count / 2 * dim, count / 2 * dim, count * dim};
        for (int i = 0; i < 3; ++i) {
            CUDA_TRY(cudaMemcpy2DAsync(cols + to[i], 16384, packed + from[i], 16384, width[i] * 2, n, cudaMemcpyDeviceToDevice));
            CUDA_TRY(cudaMemcpyAsync(kernel + to[i] * 4, conv_weight + from[i] * 4, width[i] * 8, cudaMemcpyDeviceToDevice));
        }
        mixed = cols;
        conv_weight = kernel;
    }

    float *cum = c.alloc<float>(count * rows);
    B *q = c.alloc<B>(my_cells), *k = c.alloc<B>(my_cells), *kb = c.alloc<B>(my_cells);
    B *qd = c.alloc<B>(my_cells), *kd = c.alloc<B>(my_cells);
    float *u = c.alloc<float>(my_cells), *read = c.alloc<float>(my_cells);
    B *gram = c.alloc<B>(my_pairs), *local = c.alloc<B>(my_pairs);
    float *system = c.alloc<float>(my_pairs);
    // triangular writes the 32-head solve's pointer tables; a split solve uses its own, set once here.
    const float** lhs = c.alloc<const float*>(2 * heads);
    float** rhs = c.alloc<float*>(2 * heads);
    const float** my_lhs = lhs;
    float** my_rhs = rhs;
    if (split) {
        my_lhs = c.alloc<const float*>(2 * count);
        my_rhs = c.alloc<float*>(2 * count);
        std::vector<const void*> table(4 * count);
        for (int p = 0; p < 2 * count; ++p) {
            table[p] = system + (p % count) * rows * rows;
            table[2 * count + p] = (p < count ? u : read) + (p % count) * rows * dim;
        }
        CUDA_TRY(cudaMemcpyAsync(my_lhs, table.data(), 2 * count * sizeof(void*), cudaMemcpyHostToDevice));
        CUDA_TRY(cudaMemcpyAsync(my_rhs, table.data() + 2 * count, 2 * count * sizeof(void*), cudaMemcpyHostToDevice));
    }
    float* state = c.alloc<float>(my_states);
    B *state_bf = c.alloc<B>(my_states), *change = c.alloc<B>(my_states);
    CUDA_TRY(cudaMemsetAsync(state, 0, my_states * sizeof(float)));
    CUDA_TRY(cudaMemsetAsync(state_bf, 0, my_states * sizeof(B)));

    const float one = 1;
    for (int start = 0; start < n; start += rows) {
        decay<<<count, rows>>>(a + h0, w("linear_attn.dt_bias") + h0, w("linear_attn.A_log") + h0, cum, start, n);
        prepare<<<my_cells / (4 * 128), 128>>>(mixed, conv_weight, b + h0,
                                               cum, q, k, kb, qd, kd, u, read, start, n);
        product(c, kb, k, gram, rows, rows, dim, false, true, count);
        product(c, q, k, local, rows, rows, dim, false, true, count);
        triangular<<<my_pairs / 256, 256>>>(gram, local, cum, system, u, read, lhs, rhs);
        // Row-major L X = B is X^T L^T = B^T for column-major cuBLAS.
        BLAS_TRY(cublasStrsmBatched(c.blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER,
            CUBLAS_OP_N, CUBLAS_DIAG_UNIT, dim, rows, &one, my_lhs, rows, my_rhs, dim, 2 * count));

        // Q, K and K-beta are dead after the pairwise products.
        B *past = q, *update = k, *cur = kb;
        cast_read<<<my_cells / 256, 256>>>(read, cur);
        product(c, cur, state_bf, update, rows, dim, dim, false, false, count);
        correct<<<my_cells / 256, 256>>>(u, update);
        product(c, qd, state_bf, past, rows, dim, dim, false, false, count);
        product(c, local, update, cur, rows, dim, rows, false, false, count);
        finish<<<my_cells / (4 * 128), 128>>>(past, cur, z + h0 * dim, w("linear_attn.norm.weight"), start, n);
        if (start + rows < n) {
            product(c, kd, update, change, dim, dim, rows, true, false, count);
            accumulate<<<my_states / 256, 256>>>(state, state_bf, change, cum);
        }
    }
    CUDA_TRY(cudaGetLastError());
    if (split) {
        // Each rank's gated heads are one column block of z; gather them so every rank holds every head.
        Block blocks[Split::max_world] = {};
        for (int r = 0; r < c.split.world; ++r) blocks[r] = {0, n, size_t(r) * count * dim * 2, size_t(count) * dim * 2};
        c.gather_blocks(z, 8192, blocks);
    }
    if (out_rows < 0) out_rows = n;
    c.project(z + size_t(out_row) * 4096, out_rows, 4096)(w("linear_attn.out_proj.weight"),
                                                         out + size_t(out_row) * 2048, 2048);
}
} // namespace clef
