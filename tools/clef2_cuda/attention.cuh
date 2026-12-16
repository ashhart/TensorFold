#pragma once
#include "common.cuh"
#include "flash.cuh"
#include <cub/block/block_radix_sort.cuh>

// Clef-2 pools one unpadded sequence in groups of four with a 512-group budget.
namespace clef {
namespace full_attn {

// FP32 1 / (10^7)^(2i/64) as initialized on the host by the reference.
static __device__ __constant__ unsigned inv_freq[32] = {
    0x3f800000, 0x3f1ab32b, 0x3ebaf81b, 0x3e61f835, 0x3e088d77, 0x3da50956, 0x3d47763f, 0x3cf11177,
    0x3c91ad39, 0x3c301052, 0x3bd4ca15, 0x3b80967d, 0x3b1b690d, 0x3abbd3ed, 0x3a6301e2, 0x3a092e02,
    0x39a5cb60, 0x394860c1, 0x38f22ce2, 0x3892587e, 0x3830df52, 0x37d5c441, 0x37812dab, 0x371c1fc4,
    0x36bcb0c1, 0x36640cc6, 0x3609cf4a, 0x35a68e4c, 0x35494c57, 0x34f3499d, 0x3493048e, 0x3431af44
};

static __global__ void rotary(B* cs, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 32) return;
    float angle = (i / 32) * __uint_as_float(inv_freq[i % 32]);
    cs[2*i] = B(cosf(angle));
    cs[2*i+1] = B(sinf(angle));
}

// Reduce two float4s per lane unless fewer than 16 rows require two warps per row.
template<int D>
__device__ __forceinline__ B normalize_rotate(const B* row, const B* weight, const B* cs, int row_count) {
    const int d = threadIdx.x, lane = d & 31;
    __shared__ float sq[D];
    __shared__ B norm[D];
    const float x = float(row[d]);
    sq[d] = __fmul_rn(x, x);
    __syncthreads();
    if (d < 32) {
        const int i = lane * 4;
        float sum;
        if (D == 128) {
            sum = sq[i] + sq[i+1] + sq[i+2] + sq[i+3];
        } else if (row_count < 16) {
            sum = (sq[i] + sq[i+1] + sq[i+2] + sq[i+3]) +
                  (sq[i+128] + sq[i+129] + sq[i+130] + sq[i+131]);
        } else {
            sum = (sq[i] + sq[i+128]) + (sq[i+1] + sq[i+129]) +
                  (sq[i+2] + sq[i+130]) + (sq[i+3] + sq[i+131]);
        }
        for (int step = 16; step; step /= 2) sum += __shfl_down_sync(0xffffffffu, sum, step);
        if (lane == 0) sq[0] = rsqrtf(__fmul_rn(sum, 1.0f / D) + 1e-6f);
    }
    __syncthreads();
    norm[d] = B(x * sq[0] * (1.0f + float(weight[d])));
    __syncthreads();
    if (d >= 64) return norm[d];
    const float other = float(norm[d ^ 32]) * (d < 32 ? -1.0f : 1.0f);
    return B(float(B(float(norm[d]) * float(cs[2*lane]))) +
             float(B(other * float(cs[2*lane+1]))));
}

// Batch by KV group so eight adjacent queries share the same KV rows.
static __global__ void prepare(const B* qg, const B* k0, const B* v0, const B* qw, const B* kw,
                              const B* cs, B* q, B* k, B* v, int n) {
    const int pos = blockIdx.x / 18, head = blockIdx.x % 18, d = threadIdx.x;
    if (head < 16) {
        const int dst = ((head / 8 * n + pos) * 8 + head % 8) * 256 + d;
        q[dst] = normalize_rotate<256>(qg + (pos * 16 + head) * 512, qw, cs + pos * 64, n * 16);
    } else {
        const int src = (pos * 2 + head - 16) * 256;
        const int dst = ((head - 16) * n + pos) * 256 + d;
        k[dst] = normalize_rotate<256>(k0 + src, kw, cs + pos * 64, n * 2);
        v[dst] = v0[src + d];
    }
}

static __global__ void index_vectors(const B* qk, const B* qw, const B* kw, const B* cs,
                                     B* q, B* k, int n) {
    const int i = blockIdx.x, d = threadIdx.x;
    if (i < n * 4) {
        const int pos = i / 4;
        q[i * 128 + d] = float(normalize_rotate<128>(qk + pos * 640 + i % 4 * 128, qw, cs + pos * 64, n*4));
    } else {
        const int group = i - n * 4;
        __shared__ B pool[128];
        float sum = 0;
        for (int pos = 4 * group; pos < min(4 * group + 4, n); ++pos)
            sum += float(qk[pos * 640 + 512 + d]);
        pool[d] = B(sum * .25f);
        __syncthreads();
        k[group * 128 + d] = float(normalize_rotate<128>(pool, kw, cs + 4 * group * 64, (n+3)/4));
    }
}

// Rank complete groups stably by score and always keep the unfinished tail visible.
static __global__ void select_groups(const B* scores, uint8_t* selected, int groups) {
    const int r = blockIdx.x, t = threadIdx.x, complete = (r + 1) / 4;
    if (complete <= 512) return;
    using Sort = cub::BlockRadixSort<float, 256, 8, int>;
    __shared__ typename Sort::TempStorage storage;
    float values[8];
    int indices[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = t * 8 + i;
        indices[i] = j;
        float sum = 0;
        if (j < complete) {
            for (int h = 0; h < 4; ++h)
                sum += fmaxf(0.0f, float(scores[(4 * r + h) * groups + j]));
        }
        values[i] = j < complete ? sum * 0.08838834764831844f : -1.0f;
    }
    Sort(storage).SortDescending(values, indices);
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        if (indices[i] < complete) selected[r * groups + indices[i]] = t * 8 + i < 512;
}

// `one_gemm` (fast tier): all n positions' 4 query rows in one (4n x 128) x (128 x groups) GEMM; FP32, another order.
inline uint8_t* selection(Ctx& c, const Weights& w, const B* x, const B* cs, int n, bool one_gemm = false) {
    if (n < 2052) return nullptr;
    const int groups = (n + 3) / 4;
    uint8_t* selected = c.alloc<uint8_t>(n * groups);
    size_t mark = c.mark();
    B* q = c.alloc<B>(n * 512);
    B* k = c.alloc<B>(groups * 128);
    B* qk = c.alloc<B>(n * 640);
    c.linear(x, w("self_attn.indexer.index_qk_proj.weight"), qk, n, 640, 2048);
    index_vectors<<<n * 4 + groups, 128>>>(qk, w("self_attn.indexer.q_layernorm.weight"),
        w("self_attn.indexer.k_layernorm.weight"), cs, q, k, n);
    CUDA_TRY(cudaGetLastError());
    B* scores = c.alloc<B>(size_t(n) * 4 * groups);
    const float one = 1, zero = 0;
    if (one_gemm)
        BLAS_TRY(cublasGemmEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, groups, 4 * n, 128, &one, k, CUDA_R_16BF, 128, q,
                 CUDA_R_16BF, 128, &zero, scores, CUDA_R_16BF, groups, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    else
        BLAS_TRY(cublasGemmStridedBatchedEx(c.blas, CUBLAS_OP_T, CUBLAS_OP_N, groups, 4, 128, &one,
                 k, CUDA_R_16BF, 128, 0, q, CUDA_R_16BF, 128, 512, &zero, scores, CUDA_R_16BF, groups, 4 * groups, n,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    select_groups<<<n, 256>>>(scores, selected, groups);
    CUDA_TRY(cudaGetLastError());
    c.rewind(mark);
    return selected;
}

// Keep the denominator in FP32 when rounding the probabilities for the value product to BF16.
// Only positions from `start` on take part in a chunk: earlier ones have no keys left and are already finished.
static __global__ void softmax(const float* scores, const uint8_t* selected, B* probs,
                               float4* state, int n, int start) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = i % 16, active = n - start, cr = i / 16;
    if (cr >= active * 16) return;
    const int row = ((cr / (8 * active)) * n + start) * 8 + cr % (8 * active);
    const int pos = row / 8 % n, complete = (pos + 1) / 4;
    const int base = (lane / 4) * 32 + (lane % 4) * 2;
    const float4 previous = start ? state[row] : make_float4(-INFINITY, 0, 0, 0);
    float max_logit = previous.x;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int p = base + j / 2 * 8 + j % 2;
        int key = start + p;
        bool causal = key <= pos;
        bool valid = causal && (complete <= 512 || key / 4 >= complete ||
                                  selected[pos * ((n + 3) / 4) + key / 4]);
        v[j] = valid ? scores[row * 128 + p] * (0.0625f * 1.4426950408889634f) : -INFINITY;
        max_logit = fmaxf(max_logit, v[j]);
    }
    for (int d = 8; d; d >>= 1)
        max_logit = fmaxf(max_logit, __shfl_xor_sync(0xffffffffu, max_logit, d));
    float rescale = max_logit > previous.x ? exp2f(previous.x - max_logit) : 1.0f;
    float part = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int p = base + j / 2 * 8 + j % 2;
        float pr = exp2f(v[j] - (max_logit == -INFINITY ? 0.0f : max_logit));
        part += pr;
        probs[row * 128 + p] = B(pr);
    }
    part += __shfl_xor_sync(0xffffffffu, part, 1);
    part += __shfl_xor_sync(0xffffffffu, part, 2);
    float denom = __fmul_rn(previous.y, rescale);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        denom += __shfl_sync(0xffffffffu, part, j * 4, 16);
    if (!lane) {
        const float alpha = start + 128 >= n ? 1.0f / denom : 1.0f;
        state[row] = make_float4(max_logit, denom, alpha, alpha * rescale);
    }
}

static __global__ void combine(const float* tile, const float4* state, float* running, const B* qg,
                               B* y, int n, int start) {
    const int active = n - start, cr = blockIdx.x, d = threadIdx.x;
    const int row = ((cr / (8 * active)) * n + start) * 8 + cr % (8 * active), i = row * 256 + d;
    const float4 st = state[row];
    float x;
    // Apply the final inverse denominator with a separate source multiply and a fused tile contribution.
    if (start + 128 < n) {
        const float r = start ? __fmaf_rn(st.w, running[i], tile[i]) : tile[i];
        // A position whose last keys are in this chunk finishes here, as later chunks only scale by one and add zero.
        if (row / 8 % n >= start + 128) {
            running[i] = r;
            return;
        }
        x = __fmul_rn(1.0f / st.y, r);
    } else {
        x = start ? __fmaf_rn(st.z, tile[i], __fmul_rn(st.w, running[i])) : st.z * tile[i];
    }
    int target = (row / 8 % n) * 16 + (row / (8*n)) * 8 + row % 8;
    B gate = B(1.0f / (1.0f + expf(-float(qg[target*512 + 256 + d]))));
    y[target*256 + d] = B(float(B(x)) * float(gate));
}


// Accumulate eight products per step to match the reference rounding at softmax boundaries.
template<bool score>
static __global__ void tile_mma(const B* left, const B* right, float* out, int n, int start) {
    constexpr int N = score ? 128 : 256;
    constexpr int K = score ? 256 : 128;
    const int warp = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32, q = lane / 4, j = (lane % 4) * 2;
    const int b = blockIdx.y, r = start + warp / (N / 16), col = warp % (N / 16) * 16;
    left += (b * n + r) * 8 * K;
    right += (b * n + start) * 256;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (r >= start) {
        #pragma unroll 4
        for (int k = 0; k < K; k += 8) {
            const int off = k + j;
            unsigned z = *reinterpret_cast<const unsigned*>(left + q * K + off);
            unsigned a[2];
            #pragma unroll
            for (int v = 0; v < 2; ++v) {
                int row = col + q + 8 * v;
                if constexpr (score) {
                    a[v] = (start + row < n) ? *reinterpret_cast<const unsigned*>(right + row * 256 + off) : 0;
                } else {
                    unsigned l = (start + off < n) ? __bfloat16_as_ushort(right[off * 256 + row]) : 0;
                    unsigned u = (start + off + 1 < n) ? __bfloat16_as_ushort(right[(off + 1) * 256 + row]) : 0;
                    a[v] = l | (u << 16);
                }
            }
            asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                : "+f"(a0), "+f"(a1), "+f"(a2), "+f"(a3)
                : "r"(a[0]), "r"(a[1]), "r"(z));
        }
    }
    float* p = out + ((b * n + r) * 8 + j) * N + col + q;
    p[0] = a0;
    p[N] = a1;
    p[8] = a2;
    p[8 + N] = a3;
}

// Both KV groups, or only `group`: buffers are group-major, so the kernels run unchanged on its offset views and grid.
inline void sdpa(Ctx& c, const B* q, const B* k, const B* v, const B* qg, const uint8_t* mask,
                 B* y, int n, int group = -1) {
    int m = n * 8;
    float4* state = c.alloc<float4>(2*m);
    float* running = c.alloc<float>(2*m*256);
    float* tile = c.alloc<float>(2*m*256);
    float* scores = c.alloc<float>(2*m*128);
    B* probs = c.alloc<B>(2*m*128);
    const int groups = group < 0 ? 2 : 1;
    const size_t g = group < 0 ? 0 : group;
    q += g*m*256; k += g*n*256; v += g*n*256; qg += g*4096; y += g*2048;  // its heads land in their own columns of y
    state += g*m; running += g*m*256; tile += g*m*256; scores += g*m*128; probs += g*m*128;
    for (int start = 0; start < n; start += 128) {
        const int active = n - start;
        tile_mma<true><<<dim3(active*2, groups), 128>>>(q, k, scores, n, start);
        CUDA_TRY(cudaGetLastError());
        softmax<<<active, groups*128>>>(scores, mask, probs, state, n, start);
        CUDA_TRY(cudaGetLastError());
        tile_mma<false><<<dim3(active*4, groups), 128>>>(probs, v, tile, n, start);
        CUDA_TRY(cudaGetLastError());
        combine<<<groups*8*active, 256>>>(tile, state, running, qg, y, n, start);
        CUDA_TRY(cudaGetLastError());
    }
}
} // namespace full_attn

// `fused` (fast tier) runs the flash kernel, not the exact chunked one; `tokens` runs the fast tier's token split.
inline void attention(Ctx& c, const Weights& w, const B* x, B* out, int n, bool fused = false, int out_row = 0,
                      int out_rows = -1, const Tokens* tokens = nullptr) {
    if (n <= 0 || n > 8192) throw std::runtime_error("Clef-2 CUDA attention supports 1 to 8192 tokens");
    B* cs = c.alloc<B>(n*64);
    full_attn::rotary<<<(n+7)/8, 256>>>(cs, n);
    CUDA_TRY(cudaGetLastError());
    const uint8_t* mask = full_attn::selection(c, w, x, cs, n, fused);
    B* qg = c.alloc<B>(n * 8192);
    B* q = c.alloc<B>(n * 4096);
    B* k = c.alloc<B>(n * 512);
    B* v = c.alloc<B>(n * 512);
    // A query share (clef_query_share): rank r's KV group r % 2 and query rows, maybe none; tiles run as on one rank.
    int g = 0, lo = 0, hi = n;
    if (tokens) {
        g = c.split.rank % 2;
        clef_query_share(n, c.split.rank, c.split.world, &lo, &hi);
        // Only its flash share's queries: group g's query and gate columns, q_proj rows g * 4096..; others stay unset.
        if (hi > lo)
            c.project(x + size_t(lo) * 2048, hi - lo, 2048)(w("self_attn.q_proj.weight") + size_t(g) * 4096 * 2048,
                                                            qg + size_t(lo) * 8192 + g * 4096, 4096, 0, 8192);
    } else {
        c.project(x, n, 2048)(w("self_attn.q_proj.weight"), qg, 8192);
    }
    size_t mark = c.mark();
    B* k0 = c.alloc<B>(n * 512);
    B* v0 = c.alloc<B>(n * 512);
    c.linear(x, w("self_attn.k_proj.weight"), k0, n, 512, 2048);
    c.linear(x, w("self_attn.v_proj.weight"), v0, n, 512, 2048);
    // prepare's results for the columns of qg left unset are never read.
    full_attn::prepare<<<18 * n, 256>>>(qg, k0, v0, w("self_attn.q_norm.weight"),
        w("self_attn.k_norm.weight"), cs, q, k, v, n);
    CUDA_TRY(cudaGetLastError());
    c.rewind(mark);
    B* y = c.alloc<B>(n * 4096);
    if (tokens) {
        if (hi > lo) full_attn::flash(c, q, k, v, qg, mask, y, n, g, lo, hi);
        // The output projection split by K: its heads' columns of y; the ranks reduce-scatter the BF16 partial sums.
        auto* partial = c.alloc<B>(size_t(tokens->padded) * 2048);
        // Rows outside the share add zeros; the padding past n is never read.
        if (lo) CUDA_TRY(cudaMemsetAsync(partial, 0, size_t(lo) * 4096));
        if (hi < n) CUDA_TRY(cudaMemsetAsync(partial + size_t(hi) * 2048, 0, size_t(n - hi) * 4096));
        if (hi > lo)
            c.project(y + size_t(lo) * 4096 + g * 2048, hi - lo, 2048, 4096)(
                w("self_attn.o_proj.weight") + g * 2048, partial + size_t(lo) * 2048, 2048, 4096);
        c.split.reduce_scatter(partial, out + size_t(tokens->row) * 2048, size_t(tokens->shard) * 2048);
        return;
    }
    if (c.split.on() && fused) {
        // Fast tier: rank r attends with KV group r % 2 over its query share (maybe empty); tiles run as on one rank.
        Block blocks[Split::max_world] = {};
        for (int r = 0; r < c.split.world; ++r) {
            int lo = 0, hi = 0;
            clef_query_share(n, r, c.split.world, &lo, &hi);
            blocks[r] = {lo, hi - lo, size_t(r % 2) * 4096, 4096};
        }
        const Block& mine = blocks[c.split.rank];
        full_attn::flash(c, q, k, v, qg, mask, y, n, c.split.rank % 2, mine.row, mine.row + mine.rows);
        c.gather_blocks(y, 8192, blocks);
    } else if (c.split.on()) {
        // Ranks 0 and 1 each attend with one KV group's eight heads (later ranks none), then all gather y's halves.
        const int g = c.split.rank;
        if (g < 2) full_attn::sdpa(c, q, k, v, qg, mask, y, n, g);
        Block blocks[Split::max_world] = {};
        for (int r = 0; r < 2; ++r) blocks[r] = {0, n, size_t(r) * 4096, 4096};
        c.gather_blocks(y, 8192, blocks);
    } else if (fused) {
        full_attn::flash(c, q, k, v, qg, mask, y, n);
    } else {
        full_attn::sdpa(c, q, k, v, qg, mask, y, n);
    }
    // The output projection writes only rows [out_row, out_row + out_rows): a token split's own rows, all n by default.
    if (out_rows < 0) out_rows = n;
    c.project(y + size_t(out_row) * 4096, out_rows, 4096)(w("self_attn.o_proj.weight"),
                                                         out + size_t(out_row) * 2048, 2048);
}
} // namespace clef
