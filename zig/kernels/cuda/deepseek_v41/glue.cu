// DeepSeek-V4.1 window glue: torch's CUDA arithmetic per element (fp32 opmath, bf16 / f16 rn casts, --fmad=false).

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace dsv41_glue {

__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
__device__ __forceinline__ uint16_t to_bf(float x) { return __bfloat16_as_ushort(__float2bfloat16(x)); }

// rows [n, D] = bf16_rn(f32 embed[ids - lo]) from the rank's slice [V, D], +0 off it (NaN -> 0x7FFF)
__global__ void __launch_bounds__(256) embed_send_kernel(const long long* __restrict__ ids, int n,
                                                         const uint16_t* __restrict__ embed, long long vocab_lo, int V,
                                                         int D, uint16_t* __restrict__ rows) {
    const long long total = (long long)n * D;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (long long)gridDim.x * blockDim.x) {
        const long long i = e / D, d = e - i * D;
        const long long local = ids[i] - vocab_lo;
        rows[e] = (local >= 0 && local < V) ? to_bf(bf(embed[local * D + d])) : (uint16_t)0;
    }
}

// recv [W, n, D] bf16 summed in rank order (fp32 adds) -> out [n, 4 D] bf16, the sum repeated x4
__global__ void __launch_bounds__(256) embed_sum_kernel(const uint16_t* __restrict__ recv, int W, int n, int D,
                                                        uint16_t* __restrict__ out) {
    const long long total = (long long)n * D, plane = total;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (long long)gridDim.x * blockDim.x) {
        float s = bf(recv[e]);
        for (int w = 1; w < W; ++w) s = __fadd_rn(s, bf(recv[w * plane + e]));
        const uint16_t b = to_bf(s);
        const long long i = e / D, d = e - i * D;
        uint16_t* o = out + i * 4 * D + d;
#pragma unroll
        for (int r = 0; r < 4; ++r) o[r * D] = b;
    }
}

// y = bf16_rn(x) (the MoE partial)
__global__ void __launch_bounds__(256) cast_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y,
                                                        long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        y[i] = to_bf(x[i]);
}

// y = f32(f16_rn(x))
__global__ void __launch_bounds__(256) kit_weights_kernel(const float* __restrict__ x, float* __restrict__ y,
                                                          long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        y[i] = __half2float(__float2half(x[i]));
}

// x = f32(bf16_rn(x)) in place
__global__ void __launch_bounds__(256) kit_logits_kernel(float* __restrict__ x, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        x[i] = bf(to_bf(x[i]));
}

// pos[0] = start; pos64[i] = start + i; lo[i] = 0
__global__ void __launch_bounds__(256) positions_kernel(int start, int n, int* __restrict__ pos,
                                                        long long* __restrict__ pos64, int* __restrict__ lo) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) pos[0] = start;
    if (i < n) {
        pos64[i] = (long long)start + i;
        lo[i] = 0;
    }
}

// a graphed window's positions: `start` from the window's staged statics, so one captured graph serves every window
__global__ void __launch_bounds__(256) positions_dev_kernel(const int* __restrict__ start, int n, int* __restrict__ pos,
                                                            long long* __restrict__ pos64, int* __restrict__ lo) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = *start;
    if (i == 0) pos[0] = s;
    if (i < n) {
        pos64[i] = (long long)s + i;
        lo[i] = 0;
    }
}

// recv [W, n, c] -> out [n, W c] (bf16 words, any 2-byte type)
__global__ void __launch_bounds__(256) gather_cols_kernel(const uint16_t* __restrict__ recv, int W, int n, int c,
                                                          uint16_t* __restrict__ out) {
    const long long total = (long long)W * n * c;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += (long long)gridDim.x * blockDim.x) {
        const long long i = e / ((long long)W * c), r = e - i * W * c, w = r / c, j = r - w * c;
        out[e] = recv[(w * n + i) * c + j];
    }
}

// compressor carry [cols] fp32 <- bf16 row `row` of src (row stride ld); the row from the device when `accepted` is set
__global__ void __launch_bounds__(256) carry_kernel(const uint16_t* __restrict__ src, long long ld,
                                                    const int* __restrict__ accepted, int row, int cols,
                                                    float* __restrict__ carry) {
    const int r = accepted ? *accepted : row;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < cols; j += gridDim.x * blockDim.x)
        carry[j] = bf(src[(long long)r * ld + j]);
}

// bf16 -> fp32 (exact: the bits shifted into the high half), n elements
__global__ void __launch_bounds__(256) widen_f32_kernel(const uint16_t* __restrict__ x, float* __restrict__ y,
                                                        long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        y[i] = bf(x[i]);
}

// DSpark candidates: a CTA per fp32 logit row [rows, V] (stride ld); the best k by (value desc, column asc), exact.
constexpr int DS_NT = 1024, DS_KMAX = 128;

__device__ __forceinline__ unsigned long long ds_key(float x, int col) {   // unique in a row; -0.0 == +0.0
    const unsigned int b = __float_as_uint(x + 0.0f);                      // -0.0 + 0.0 = +0.0
    const unsigned int mono = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return (static_cast<unsigned long long>(mono) << 32) | (0xFFFFFFFFull - static_cast<unsigned int>(col));
}

__global__ void __launch_bounds__(DS_NT) ds_cands_kernel(const float* __restrict__ lg, long long ld, int V, int k,
                                                         int id0, float* __restrict__ out) {
    __shared__ int hist[256];
    __shared__ unsigned long long s_prefix, s_mask;
    __shared__ int s_need, s_done, s_n;
    __shared__ unsigned long long key_sh[DS_KMAX];
    const int tid = threadIdx.x;
    const float* row = lg + (long long)blockIdx.x * ld;
    float* o = out + (long long)blockIdx.x * 2 * k;   // k values, then id0 + col as int bits; padding -inf, -1
    const int c = V < k ? V : k;
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_need = c; s_done = 0; }
    __syncthreads();
    for (int shift = 56; shift >= 0 && c > 0; shift -= 8) {   // radix select of the k-th key, 8 bits a pass
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const unsigned long long prefix = s_prefix, mask = s_mask;
        for (int i = tid; i < V; i += DS_NT) {
            const unsigned long long u = ds_key(row[i], i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int need = s_need, d = 255;
            for (; d > 0 && hist[d] < need; --d) need -= hist[d];
            s_need = need;
            s_prefix = prefix | ((unsigned long long)d << shift);
            s_mask = mask | (255ull << shift);
            s_done = hist[d] == need;                                       // the digit's keys: all winners
        }
        __syncthreads();
        if (s_done) break;
    }
    const unsigned long long prefix = s_prefix, mask = s_mask;
    if (tid == 0) s_n = 0;
    __syncthreads();
    for (int i = tid; i < V && c > 0; i += DS_NT) {
        const unsigned long long u = ds_key(row[i], i);
        if ((u & mask) >= prefix) {
            const int at = atomicAdd(&s_n, 1);
            if (at < DS_KMAX) key_sh[at] = u;
        }
    }
    __syncthreads();
    int m = 1;
    while (m < c) m <<= 1;
    for (int i = c + tid; i < m; i += DS_NT) key_sh[i] = 0;                // sorts last
    __syncthreads();
    for (int size = 2; size <= m; size <<= 1) {   // bitonic sort, descending
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < m; i += DS_NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = key_sh[i], b = key_sh[j];
                    if (desc ? a < b : a > b) { key_sh[i] = b; key_sh[j] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < k; i += DS_NT) {
        if (i < c) {
            const int col = (int)(0xFFFFFFFFull - (key_sh[i] & 0xFFFFFFFFull));
            o[i] = row[col];
            o[k + i] = __int_as_float(id0 + col);
        } else {
            o[i] = -__int_as_float(0x7F800000);
            o[k + i] = __int_as_float(-1);
        }
    }
}

// Parallel 2-stage exact DSpark candidates (bit-identical to ds_cands_kernel):
// Stage 1: grid=(parts, rows, 1), block=256 -> emits k unsorted top keys per partition into part_keys.
// Stage 2: grid=(rows, 1, 1), block=512 -> bitonic-sorts parts*k keys in SMEM and emits exact top k.
constexpr int DS_PART_NT = 256;
constexpr int DS_MERGE_MAX = 2048;

extern "C" __global__ void __launch_bounds__(DS_PART_NT)
dsv41_ds_cands_part(const float* __restrict__ lg, long long ld, int V, int k, int parts,
                    unsigned long long* __restrict__ part_keys) {
    __shared__ int hist[256];
    __shared__ unsigned long long s_prefix, s_mask;
    __shared__ int s_need, s_done, s_n;
    const int tid = threadIdx.x;
    const int part = blockIdx.x;
    const int r = blockIdx.y;
    const float* row = lg + (long long)r * ld;
    const int chunk = (V + parts - 1) / parts;
    const int c0 = part * chunk;
    const int c1 = (c0 + chunk < V) ? (c0 + chunk) : V;
    const int n_part = c1 > c0 ? (c1 - c0) : 0;
    const int c = n_part < k ? n_part : k;
    unsigned long long* o = part_keys + ((long long)r * parts + part) * k;
    if (c == 0) {
        for (int i = tid; i < k; i += DS_PART_NT) o[i] = 0ull;
        return;
    }
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_need = c; s_done = 0; }
    __syncthreads();
    for (int shift = 56; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const unsigned long long prefix = s_prefix, mask = s_mask;
        for (int i = c0 + tid; i < c1; i += DS_PART_NT) {
            const unsigned long long u = ds_key(row[i], i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int need = s_need, d = 255;
            for (; d > 0 && hist[d] < need; --d) need -= hist[d];
            s_need = need;
            s_prefix = prefix | ((unsigned long long)d << shift);
            s_mask = mask | (255ull << shift);
            s_done = hist[d] == need;
        }
        __syncthreads();
        if (s_done) break;
    }
    const unsigned long long prefix = s_prefix, mask = s_mask;
    if (tid == 0) s_n = 0;
    __syncthreads();
    for (int i = c0 + tid; i < c1; i += DS_PART_NT) {
        const unsigned long long u = ds_key(row[i], i);
        if ((u & mask) >= prefix) {
            const int at = atomicAdd(&s_n, 1);
            if (at < k) o[at] = u;
        }
    }
    for (int i = c + tid; i < k; i += DS_PART_NT) o[i] = 0ull;
}

extern "C" __global__ void __launch_bounds__(512)
dsv41_ds_cands_merge(const float* __restrict__ lg, long long ld, int V, int k, int id0, int parts,
                     const unsigned long long* __restrict__ part_keys, float* __restrict__ out) {
    __shared__ unsigned long long key_sh[DS_MERGE_MAX];
    const int tid = threadIdx.x;
    const int r = blockIdx.x;
    const float* row = lg + (long long)r * ld;
    float* o = out + (long long)r * 2 * k;
    const int total = parts * k;
    int m = 1;
    while (m < total) m <<= 1;
    const unsigned long long* pk = part_keys + (long long)r * total;
    for (int i = tid; i < m; i += blockDim.x) key_sh[i] = (i < total) ? pk[i] : 0ull;
    __syncthreads();
    for (int size = 2; size <= m; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < m; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = key_sh[i], b = key_sh[j];
                    if (desc ? a < b : a > b) { key_sh[i] = b; key_sh[j] = a; }
                }
            }
            __syncthreads();
        }
    }
    const int c = V < k ? V : k;
    for (int i = tid; i < k; i += blockDim.x) {
        if (i < c) {
            const int col = (int)(0xFFFFFFFFull - (key_sh[i] & 0xFFFFFFFFull));
            o[i] = row[col];
            o[k + i] = __int_as_float(id0 + col);
        } else {
            o[i] = -__int_as_float(0x7F800000);
            o[k + i] = __int_as_float(-1);
        }
    }
}

// Full-vocabulary exact first-position Markov anchor scoring (0044):
// Batches all n_slots <= 16 anchor rows in ONE read of W2[id0..id0+V, R_mk] (~0.13-0.21 ms on GB10).
// grid = (ceil(V / 8), 1, 1), block = (256, 1, 1) -> 8 warps/CTA, 1 warp per vocab token.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_anchor_scores(const float* __restrict__ lg, long long ld, int V, int id0,
                              const long long* __restrict__ row_ids, int width, int n_slots, int vocab,
                              const unsigned short* __restrict__ w1, const unsigned short* __restrict__ w2,
                              int R_mk, float alpha, float beta, float* __restrict__ out_scores) {
    __shared__ float s_w1[16][256];
    __shared__ int s_valid[16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slots_use = n_slots < 16 ? n_slots : 16;

    for (int s = 0; s < slots_use; ++s) {
        const long long anc = row_ids[(long long)s * width];
        const bool ok = (anc >= 0 && anc < (long long)vocab);
        if (tid == 0) s_valid[s] = ok ? 1 : 0;
        if (ok && R_mk <= 256) {
            const unsigned short* w1row = w1 + anc * R_mk;
            if (tid < R_mk) s_w1[s][tid] = __uint_as_float((unsigned int)w1row[tid] << 16);
        }
    }
    __syncthreads();

    const int col = blockIdx.x * 8 + warp;
    if (col >= V) return;
    const int cid = id0 + col;
    const bool cid_ok = (cid >= 0 && cid < vocab);
    const unsigned short* w2row = cid_ok ? (w2 + (long long)cid * R_mk) : nullptr;

    if (R_mk == 256 && cid_ok) {
        float w2r[8];
        const uint4 v4 = *reinterpret_cast<const uint4*>(w2row + lane * 8);
        const unsigned short* h8 = reinterpret_cast<const unsigned short*>(&v4);
#pragma unroll
        for (int q = 0; q < 8; ++q) w2r[q] = __uint_as_float((unsigned int)h8[q] << 16);
        const int br = lane * 8;
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[(long long)s * width * ld + col];
            if (!s_valid[s]) {
                if (lane == 0) out_scores[(long long)s * V + col] = base;
                continue;
            }
            float acc = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) acc += s_w1[s][br + q] * w2r[q];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + acc) : (alpha * base + beta * acc);
            }
        }
    } else {
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[(long long)s * width * ld + col];
            if (!s_valid[s] || !cid_ok) {
                if (lane == 0) out_scores[(long long)s * V + col] = base;
                continue;
            }
            const long long anc = row_ids[(long long)s * width];
            const unsigned short* w1row = w1 + anc * R_mk;
            float acc = 0.f;
            for (int j = lane; j < R_mk; j += 32) {
                acc += __uint_as_float((unsigned int)w1row[j] << 16) * __uint_as_float((unsigned int)w2row[j] << 16);
            }
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + acc) : (alpha * base + beta * acc);
            }
        }
    }
}

// Generalized full-vocab Markov scoring for ANY draft step step_i in [0, width) across S <= 4 slots (0048/0049 FULL3/FULL5).
// Reads W2[cid, 256] (33.1 MB) once per step across all active slots via coalesced uint4 loads, writing scores[s * V + col] into L2.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_scores_full(const float* __restrict__ lg, long long ld, int V, int id0,
                            int n_slots, int width, int logit_width, int step_i, int vocab,
                            const long long* __restrict__ row_ids,
                            const int* __restrict__ prev_toks,
                            const unsigned short* __restrict__ w1,
                            const unsigned short* __restrict__ w2,
                            int R_mk, float alpha, float beta,
                            float* __restrict__ out_scores) {
    __shared__ float s_w1[4][256];
    __shared__ int s_valid[4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slots_use = n_slots < 4 ? n_slots : 4;

    for (int s = 0; s < slots_use; ++s) {
        const long long prev = (step_i == 0)
            ? row_ids[(long long)s * width]
            : (long long)prev_toks[(long long)s * width + (step_i - 1)];
        const bool ok = (prev >= 0 && prev < (long long)vocab);
        if (tid == 0) s_valid[s] = ok ? 1 : 0;
        if (ok && R_mk <= 256) {
            const unsigned short* w1row = w1 + prev * R_mk;
            if (tid < R_mk) s_w1[s][tid] = __uint_as_float((unsigned int)w1row[tid] << 16);
        }
    }
    __syncthreads();

    const int col = blockIdx.x * 8 + warp;
    if (col >= V) return;
    const int cid = id0 + col;
    const bool cid_ok = (cid >= 0 && cid < vocab);
    const unsigned short* w2row = cid_ok ? (w2 + (long long)cid * R_mk) : nullptr;

    if (R_mk == 256 && cid_ok) {
        float w2r[8];
        const uint4 v4 = *reinterpret_cast<const uint4*>(w2row + lane * 8);
        const unsigned short* h8 = reinterpret_cast<const unsigned short*>(&v4);
#pragma unroll
        for (int q = 0; q < 8; ++q) w2r[q] = __uint_as_float((unsigned int)h8[q] << 16);
        const int br = lane * 8;
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[((long long)s * logit_width + step_i) * ld + col];
            if (!s_valid[s]) {
                if (lane == 0) out_scores[(long long)s * V + col] = base;
                continue;
            }
            float acc = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) acc += s_w1[s][br + q] * w2r[q];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + acc) : (alpha * base + beta * acc);
            }
        }
    } else {
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[((long long)s * logit_width + step_i) * ld + col];
            if (!s_valid[s] || !cid_ok) {
                if (lane == 0) out_scores[(long long)s * V + col] = base;
                continue;
            }
            const long long prev = (step_i == 0)
                ? row_ids[(long long)s * width]
                : (long long)prev_toks[(long long)s * width + (step_i - 1)];
            const unsigned short* w1row = w1 + prev * R_mk;
            float acc = 0.f;
            for (int j = lane; j < R_mk; j += 32) {
                acc += __uint_as_float((unsigned int)w1row[j] << 16) * __uint_as_float((unsigned int)w2row[j] << 16);
            }
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + acc) : (alpha * base + beta * acc);
            }
        }
    }
}

// One-time rank-local packer: BF16 W2[id0..id0+V, R_mk] -> E4M3 q[V, R_mk] + UE8M0 scales[(V+31)/32, R_mk/32] (0070).
// Two streaming passes per 32x32 block (1 warp/block) for zero register spills on sm_121.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_pack_fp8(const unsigned short* __restrict__ w2,
                         int id0, int V, int vocab, int R_mk,
                         unsigned char* __restrict__ out_q,
                         unsigned char* __restrict__ out_s) {
    const int n_kblk = R_mk >> 5;
    const int n_vblk = (V + 31) >> 5;
    const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (n_kblk <= 0 || blk >= n_vblk * n_kblk) return;

    const int vblk = blk / n_kblk;
    const int kblk = blk - vblk * n_kblk;
    const int col0 = vblk * 32;
    const int k = kblk * 32 + lane;

    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const int col = col0 + i;
        if (col < V) {
            const int cid = id0 + col;
            if (cid >= 0 && cid < vocab) {
                const float val = __uint_as_float((unsigned int)w2[(long long)cid * R_mk + k] << 16);
                amax = fmaxf(amax, fabsf(val));
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    const unsigned int b = __float_as_uint(__fmul_rn(fmaxf(amax, 1e-4f), 1.0f / 448.0f));
    const int exp_val = (int)((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0);
    const unsigned int sc_bits = (unsigned int)(exp_val + 127) << 23;
    const float inv = __uint_as_float((254u << 23) - sc_bits);
    if (lane == 0) out_s[(long long)vblk * n_kblk + kblk] = (unsigned char)(sc_bits >> 23);

    for (int i = 0; i < 32; ++i) {
        const int col = col0 + i;
        if (col < V) {
            const int cid = id0 + col;
            const float val = (cid >= 0 && cid < vocab)
                ? __uint_as_float((unsigned int)w2[(long long)cid * R_mk + k] << 16)
                : 0.0f;
            const float qf = fminf(fmaxf(__fmul_rn(val, inv), -448.0f), 448.0f);
            out_q[(long long)col * R_mk + k] = (unsigned char)__nv_cvt_float_to_fp8(qf, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

// FP8 E4M3+UE8M0 variant of dsv41_ds_markov_scores_full (0070): halves W2 read traffic (33.1 MB -> 16.56 MB/rank).
// w2_q is rank-local [V, 256] (indexed by col, NOT id0 + col); w2_s is [(V+31)/32, 8] UE8M0 scales.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_markov_scores_full_fp8(const float* __restrict__ lg, long long ld, int V, int id0,
                                int n_slots, int width, int logit_width, int step_i, int vocab,
                                const long long* __restrict__ row_ids,
                                const int* __restrict__ prev_toks,
                                const unsigned short* __restrict__ w1,
                                const unsigned char* __restrict__ w2_q,
                                const unsigned char* __restrict__ w2_s,
                                int R_mk, float alpha, float beta,
                                float* __restrict__ out_scores) {
    __shared__ float s_w1[4][256];
    __shared__ int s_valid[4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slots_use = n_slots < 4 ? n_slots : 4;

    for (int s = 0; s < slots_use; ++s) {
        const long long prev = (step_i == 0)
            ? row_ids[(long long)s * width]
            : (long long)prev_toks[(long long)s * width + (step_i - 1)];
        const bool ok = (prev >= 0 && prev < (long long)vocab);
        if (tid == 0) s_valid[s] = ok ? 1 : 0;
        if (ok && R_mk <= 256) {
            const unsigned short* w1row = w1 + prev * R_mk;
            if (tid < R_mk) s_w1[s][tid] = __uint_as_float((unsigned int)w1row[tid] << 16);
        }
    }
    __syncthreads();

    const int col = blockIdx.x * 8 + warp;
    if (col >= V) return;
    const int cid = id0 + col;
    const bool cid_ok = (cid >= 0 && cid < vocab);

    if (R_mk == 256 && cid_ok) {
        const uint2 v2 = *reinterpret_cast<const uint2*>(w2_q + (long long)col * 256 + lane * 8);
        const unsigned char sc_byte = w2_s[(long long)(col >> 5) * 8 + (lane >> 2)];
        const float sc = sc_byte ? __uint_as_float((unsigned int)sc_byte << 23) : __uint_as_float(0x00400000u);
        const unsigned short* p4 = reinterpret_cast<const unsigned short*>(&v2);
        float w2r[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)p4[q], __NV_E4M3);
            const float2 f2 = __half22float2(__half2(h2));
            w2r[2 * q] = f2.x * sc;
            w2r[2 * q + 1] = f2.y * sc;
        }
        const int br = lane * 8;
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[((long long)s * logit_width + step_i) * ld + col];
            if (!s_valid[s]) {
                if (lane == 0) out_scores[(long long)s * V + col] = base;
                continue;
            }
            float acc = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) acc += s_w1[s][br + q] * w2r[q];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                out_scores[(long long)s * V + col] = (alpha == 1.0f && beta == 1.0f) ? (base + acc) : (alpha * base + beta * acc);
            }
        }
    } else {
        for (int s = 0; s < slots_use; ++s) {
            const float base = lg[((long long)s * logit_width + step_i) * ld + col];
            if (lane == 0) out_scores[(long long)s * V + col] = base;
        }
    }
}

// Out-of-place bit-exact row compaction [S, W] -> [S, J] after final DSpark attention (0052b).
// Grid: (4, S * J, 1), block: 256 -> vectorized uint4 16-byte copies across 4 CTAs/row.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_compact_final(const unsigned short* __restrict__ src_part, unsigned short* __restrict__ dst_part,
                       const unsigned short* __restrict__ src_x, unsigned short* __restrict__ dst_x,
                       const float* __restrict__ src_pre, float* __restrict__ dst_pre,
                       const float* __restrict__ src_post, float* __restrict__ dst_post,
                       const float* __restrict__ src_comb, float* __restrict__ dst_comb,
                       int S, int W, int J, int D) {
    const int dst_row = blockIdx.y;
    if (dst_row >= S * J) return;
    const int s = dst_row / J;
    const int j = dst_row - s * J;
    const int src_row = s * W + j;
    const int tile = blockIdx.x;
    const int ntiles = gridDim.x;
    const int tid = threadIdx.x;
    const int gidx = tile * 256 + tid;
    const int gstr = ntiles * 256;

    const int part_v4 = D >> 3;
    const uint4* sp4 = reinterpret_cast<const uint4*>(src_part + (long long)src_row * D);
    uint4* dp4 = reinterpret_cast<uint4*>(dst_part + (long long)dst_row * D);
    for (int i = gidx; i < part_v4; i += gstr) dp4[i] = sp4[i];

    const int x_v4 = (4 * D) >> 3;
    const uint4* sx4 = reinterpret_cast<const uint4*>(src_x + (long long)src_row * (4 * D));
    uint4* dx4 = reinterpret_cast<uint4*>(dst_x + (long long)dst_row * (4 * D));
    for (int i = gidx; i < x_v4; i += gstr) dx4[i] = sx4[i];

    if (tile == 0) {
        if (tid < 4) {
            reinterpret_cast<unsigned int*>(dst_pre + (long long)dst_row * 4)[tid] =
                reinterpret_cast<const unsigned int*>(src_pre + (long long)src_row * 4)[tid];
            reinterpret_cast<unsigned int*>(dst_post + (long long)dst_row * 4)[tid] =
                reinterpret_cast<const unsigned int*>(src_post + (long long)src_row * 4)[tid];
        }
        if (tid < 16) {
            reinterpret_cast<unsigned int*>(dst_comb + (long long)dst_row * 16)[tid] =
                reinterpret_cast<const unsigned int*>(src_comb + (long long)src_row * 16)[tid];
        }
    }
}

// Parallel Stage-1 partition top-k reading pre-scored full-vocab anchor_scores on (r % width == 0), base logits on tail rows.
extern "C" __global__ void __launch_bounds__(DS_PART_NT)
dsv41_ds_cands_part_anchor(const float* __restrict__ lg, long long ld, int V, int k, int parts,
                           int width, const float* __restrict__ anchor_scores,
                           unsigned long long* __restrict__ part_keys) {
    __shared__ int hist[256];
    __shared__ unsigned long long s_prefix, s_mask;
    __shared__ int s_need, s_done, s_n;
    const int tid = threadIdx.x;
    const int part = blockIdx.x;
    const int r = blockIdx.y;
    const bool is_anchor = (anchor_scores != nullptr && width > 0 && (r % width) == 0);
    const float* row = is_anchor ? (anchor_scores + (long long)(r / width) * V) : (lg + (long long)r * ld);
    const int chunk = (V + parts - 1) / parts;
    const int c0 = part * chunk;
    const int c1 = (c0 + chunk < V) ? (c0 + chunk) : V;
    const int n_part = c1 > c0 ? (c1 - c0) : 0;
    const int c = n_part < k ? n_part : k;
    unsigned long long* o = part_keys + ((long long)r * parts + part) * k;
    if (c == 0) {
        for (int i = tid; i < k; i += DS_PART_NT) o[i] = 0ull;
        return;
    }
    if (tid == 0) { s_prefix = 0; s_mask = 0; s_need = c; s_done = 0; }
    __syncthreads();
    for (int shift = 56; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const unsigned long long prefix = s_prefix, mask = s_mask;
        for (int i = c0 + tid; i < c1; i += DS_PART_NT) {
            const unsigned long long u = ds_key(row[i], i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int need = s_need, d = 255;
            for (; d > 0 && hist[d] < need; --d) need -= hist[d];
            s_need = need;
            s_prefix = prefix | ((unsigned long long)d << shift);
            s_mask = mask | (255ull << shift);
            s_done = hist[d] == need;
        }
        __syncthreads();
        if (s_done) break;
    }
    const unsigned long long prefix = s_prefix, mask = s_mask;
    if (tid == 0) s_n = 0;
    __syncthreads();
    for (int i = c0 + tid; i < c1; i += DS_PART_NT) {
        const unsigned long long u = ds_key(row[i], i);
        if ((u & mask) >= prefix) {
            const int at = atomicAdd(&s_n, 1);
            if (at < k) o[at] = u;
        }
    }
    for (int i = c + tid; i < k; i += DS_PART_NT) o[i] = 0ull;
}

// First-position Markov rescue + tail-position wide candidate packing (0041 + 0044):
// Supports parts*k up to 2048, alpha/beta consistency, full-vocab skip_mk mode, and wide tail packing (tail_k <= 512).
// Always outputs original unmodified base logits row[col] (zero double-counting).
extern "C" __global__ void __launch_bounds__(512)
dsv41_ds_cands_merge_markov(const float* __restrict__ lg, long long ld, int V, int k, int id0, int parts,
                            const unsigned long long* __restrict__ part_keys, float* __restrict__ out,
                            const long long* __restrict__ row_ids, int width, int vocab,
                            const unsigned short* __restrict__ w1, const unsigned short* __restrict__ w2, int R_mk,
                            float alpha, float beta, int skip_mk, int tail_k, float* __restrict__ tail_out) {
    __shared__ unsigned long long key_sh[DS_MERGE_MAX];
    __shared__ float s_w1[512];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const float* row = lg + (long long)r * ld;
    float* o = out + (long long)r * 2 * k;
    const int total = parts * k;
    int m = 1;
    while (m < total) m <<= 1;
    const unsigned long long* pk = part_keys + (long long)r * total;
    for (int i = tid; i < m; i += blockDim.x) key_sh[i] = (i < total) ? pk[i] : 0ull;

    const bool is_anchor = (width > 0) && ((r % width) == 0);
    const long long anc64 = (is_anchor && row_ids) ? row_ids[r] : -1LL;
    const bool do_mk = (!skip_mk && is_anchor && anc64 >= 0 && anc64 < (long long)vocab &&
                        w1 != nullptr && w2 != nullptr && R_mk > 0 && R_mk <= 512);
    if (do_mk) {
        const unsigned short* w1row = w1 + anc64 * R_mk;
        for (int j = tid; j < R_mk; j += blockDim.x) {
            s_w1[j] = __uint_as_float((unsigned int)w1row[j] << 16);
        }
    }
    __syncthreads();

    // If tail_out wants ALL partition winners (tail_k >= total) on tail rows, pack directly before sorting!
    if (tail_out != nullptr && tail_k > 0 && !is_anchor && tail_k >= total) {
        float* to = tail_out + (long long)r * 2 * tail_k;
        for (int i = tid; i < tail_k; i += blockDim.x) {
            const unsigned long long kk = (i < total) ? key_sh[i] : 0ull;
            if (kk != 0ull) {
                const int col = (int)(0xFFFFFFFFull - (kk & 0xFFFFFFFFull));
                to[i] = row[col];
                to[tail_k + i] = __int_as_float(id0 + col);
            } else {
                to[i] = -__int_as_float(0x7F800000);
                to[tail_k + i] = __int_as_float(-1);
            }
        }
    }

    if (do_mk) {
        for (int i = warp; i < total; i += 16) {
            const unsigned long long kk = key_sh[i];
            if (kk == 0ull) continue;
            const int col = (int)(0xFFFFFFFFull - (kk & 0xFFFFFFFFull));
            const int cid = id0 + col;
            if (cid < 0 || cid >= vocab) continue;
            const unsigned short* w2row = w2 + (long long)cid * R_mk;
            float acc = 0.f;
            if (R_mk == 256) {
                const uint4 v4 = *reinterpret_cast<const uint4*>(w2row + lane * 8);
                const unsigned short* h8 = reinterpret_cast<const unsigned short*>(&v4);
                const int br = lane * 8;
#pragma unroll
                for (int q = 0; q < 8; ++q) acc += s_w1[br + q] * __uint_as_float((unsigned int)h8[q] << 16);
            } else {
                for (int j = lane; j < R_mk; j += 32) acc += s_w1[j] * __uint_as_float((unsigned int)w2row[j] << 16);
            }
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                const float sc = (alpha == 1.0f && beta == 1.0f) ? (row[col] + acc) : (alpha * row[col] + beta * acc);
                key_sh[i] = ds_key(sc, col);
            }
        }
        __syncthreads();
    }

    for (int size = 2; size <= m; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < m; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = key_sh[i], b = key_sh[j];
                    if (desc ? a < b : a > b) { key_sh[i] = b; key_sh[j] = a; }
                }
            }
            __syncthreads();
        }
    }
    const int c = V < k ? V : k;
    for (int i = tid; i < k; i += blockDim.x) {
        if (i < c) {
            const int col = (int)(0xFFFFFFFFull - (key_sh[i] & 0xFFFFFFFFull));
            o[i] = row[col];
            o[k + i] = __int_as_float(id0 + col);
        } else {
            o[i] = -__int_as_float(0x7F800000);
            o[k + i] = __int_as_float(-1);
        }
    }
    if (tail_out != nullptr && tail_k > 0) {
        float* to = tail_out + (long long)r * 2 * tail_k;
        if (!is_anchor && tail_k < total) {
            const int ct = V < tail_k ? V : tail_k;
            for (int i = tid; i < tail_k; i += blockDim.x) {
                const unsigned long long kk = (i < ct) ? key_sh[i] : 0ull;
                if (kk != 0ull) {
                    const int col = (int)(0xFFFFFFFFull - (kk & 0xFFFFFFFFull));
                    to[i] = row[col];
                    to[tail_k + i] = __int_as_float(id0 + col);
                } else {
                    to[i] = -__int_as_float(0x7F800000);
                    to[tail_k + i] = __int_as_float(-1);
                }
            }
        } else if (is_anchor) {
            for (int i = tid; i < tail_k; i += blockDim.x) {
                if (i < c) {
                    const int col = (int)(0xFFFFFFFFull - (key_sh[i] & 0xFFFFFFFFull));
                    to[i] = row[col];
                    to[tail_k + i] = __int_as_float(id0 + col);
                } else {
                    to[i] = -__int_as_float(0x7F800000);
                    to[tail_k + i] = __int_as_float(-1);
                }
            }
        }
    }
}

// pairs[r] = (f64 vals[r], f64 (cols[r] + id0)), a rank's best; one thread a row
__global__ void __launch_bounds__(256) pick_pack_kernel(const float* __restrict__ vals, const long long* __restrict__ cols,
                                                        int n, long long id0, double* __restrict__ pairs) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    pairs[2 * r] = static_cast<double>(vals[r]);
    pairs[2 * r + 1] = static_cast<double>(cols[r] + id0);
}

// out[r]: best id over ranks (tie / NaN: lower rank), then accepted, bonus, next position; one block, n <= 1024
__global__ void __launch_bounds__(1024) pick_merge_kernel(const double* __restrict__ all, int W, int n,
                                                          const long long* __restrict__ ids, long long start,
                                                          long long* __restrict__ out) {
    const int r = threadIdx.x;
    if (r < n) {
        int bk = 0;
        for (int k = 1; k < W; k++)
            if (all[2 * (k * n + r)] > all[2 * (bk * n + r)]) bk = k;
        out[r] = static_cast<long long>(all[2 * (bk * n + r) + 1]);
    }
    __syncthreads();
    if (r == 0) {
        int acc = 0;
        if (ids != nullptr)
            while (acc + 1 < n && ids[acc + 1] == out[acc]) acc++;
        out[n] = acc;
        out[n + 1] = out[acc];
        out[n + 2] = start + acc + 1;
    }
}

// one block: DSpark's one-slot statics from the device pick, (anchor, start) = (bonus, next position); rest as staged
__global__ void __launch_bounds__(256) ds_stage_kernel(const long long* __restrict__ pick, int nw, long long* __restrict__ s64,
                                                      int* __restrict__ s32, int n, int W, int ring, long long valid,
                                                      int noise, int o_pos, int o_tok, int o_cnt, int o_lo, int o_hi,
                                                      int o_anchor) {
    const long long A = pick[nw + 1], P = pick[nw + 2];
    const long long lo_w = P > W ? P - W : 0;                       // p -| window
    const long long first = lo_w > valid ? lo_w : valid;
    const int count = P > first ? (int)(P - first) : 0;
    const int t = threadIdx.x;
    for (int i = t; i < n; i += blockDim.x) {
        s64[i] = i == 0 ? A : (long long)noise;                     // ids (offset 0)
        s64[o_pos + i] = P + i;
        s32[o_cnt + i] = count;
        s32[o_lo + i] = (int)P;
        s32[o_hi + i] = (int)(P + n - 1);
    }
    for (int e = t; e < n * W; e += blockDim.x) {
        const int j = e % W;
        s32[o_tok + e] = j < count ? (int)((first + j) % ring) : -1;
    }
    if (t == 0) {
        s32[0] = (int)P;                                            // start (offset 0)
        s32[o_anchor] = (int)A;
    }
}

// one thread a slot (segs [k][3]: first row, rows, start): pick_merge's chain walk -> acc [k][3]
__global__ void __launch_bounds__(32) ds_accept_rows_kernel(const long long* __restrict__ picks, const long long* __restrict__ ids,
                                                           const long long* __restrict__ segs, int k, long long* __restrict__ acc) {
    const int s = threadIdx.x;
    if (s >= k) return;
    const long long a = segs[3 * s], n = segs[3 * s + 1], start = segs[3 * s + 2];
    long long c = 0;
    while (c + 1 < n && ids[a + c + 1] == picks[a + c]) c++;
    acc[3 * s] = c;
    acc[3 * s + 1] = picks[a + c];
    acc[3 * s + 2] = start + c + 1;
}

// one block: a pass's members (mem [g][3]: acc index, slot, valid), each one's n rows from its (bonus, next position)
__global__ void __launch_bounds__(256) ds_stage_rows_kernel(const long long* __restrict__ acc, const long long* __restrict__ mem,
                                                           int g, long long* __restrict__ s64, int* __restrict__ s32, int n,
                                                           int W, int ring, int noise, int o_ids, int o_pos, int o_tok,
                                                           int o_cnt, int o_lo, int o_hi) {
    const int t = threadIdx.x;
    for (int m = 0; m < g; m++) {
        const long long j = mem[3 * m], slot = mem[3 * m + 1], valid = mem[3 * m + 2];
        const long long A = acc[3 * j + 1], P = acc[3 * j + 2];
        const long long lo_w = P > W ? P - W : 0;
        const long long first = lo_w > valid ? lo_w : valid;
        const int count = P > first ? (int)(P - first) : 0;
        const int a = m * n;
        for (int i = t; i < n; i += blockDim.x) {
            s64[o_ids + a + i] = i == 0 ? A : (long long)noise;
            s64[o_pos + a + i] = P + i;
            s32[o_cnt + a + i] = count;
            s32[o_lo + a + i] = (int)P;
            s32[o_hi + a + i] = (int)(P + n - 1);
        }
        for (int e = t; e < n * W; e += blockDim.x) {
            const int jj = e % W;
            s32[o_tok + a * W + e] = jj < count ? (int)(slot * ring + (first + jj) % ring) : -1;
        }
    }
}

__device__ __forceinline__ unsigned long long vs_mix(unsigned long long x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ double vs_uniform(unsigned long long seed, unsigned long long pos, unsigned long long id) {
    unsigned long long x = vs_mix(seed + 0x9E3779B97F4A7C15ull);
    x = vs_mix(x ^ (pos * 0xD1B54A32D192ED03ull));
    x = vs_mix(x ^ id);
    return (double)(x >> 11) * 0x1p-53 + 0x1p-54;
}

__device__ __forceinline__ float vs_value(unsigned long long k) {
    const unsigned int mono = (unsigned int)(k >> 32);
    return __uint_as_float((mono & 0x80000000u) ? (mono & 0x7FFFFFFFu) : ~mono);
}

// numpy's float64 pairwise sum (leaves of 8..128, halves cut to x8); depth a template, so no runtime recursion
__device__ __forceinline__ double vs_leaf(const double* a, int n) {
    if (n < 8) {
        double r = -0.0;
        for (int i = 0; i < n; i++) r += a[i];
        return r;
    }
    double r[8];
    for (int j = 0; j < 8; j++) r[j] = a[j];
    int i = 8;
    for (; i < n - (n % 8); i += 8)
        for (int j = 0; j < 8; j++) r[j] += a[i + j];
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[i];
    return res;
}

template <int D> __device__ __forceinline__ double vs_pairwise(const double* a, int n) {
    if (n <= 128) return vs_leaf(a, n);
    int n2 = n / 2;
    n2 -= n2 % 8;
    return vs_pairwise<D - 1>(a, n2) + vs_pairwise<D - 1>(a + n2, n - n2);
}

template <> __device__ __forceinline__ double vs_pairwise<0>(const double* a, int n) { return vs_leaf(a, n); }

constexpr int VS_NT = 256, VS_MAX = 2048;

// one block a row: speculative keyed pick over g [W][n][2 k] (values, ids as int bits); the host's pick decides
__global__ void __launch_bounds__(VS_NT) vs_choose_kernel(const float* __restrict__ g, int W, int n, int k, int count,
                                                         unsigned long long seed, long long pos0, int top_k, double temp,
                                                         double top_p, double min_p, long long* __restrict__ out) {
    __shared__ unsigned long long keys[VS_MAX];
    __shared__ double work[1024];
    const int r = blockIdx.x, t = threadIdx.x, C = W * k;
    if (C > VS_MAX) { if (t == 0) out[r] = -1; return; }
    for (int i = t; i < C; i += VS_NT) {
        const int w = i / k, j = i - w * k;
        const float* row = g + ((long long)w * n + r) * 2 * k;
        const unsigned int bits = __float_as_uint(row[j] + 0.0f);
        const unsigned int mono = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        const unsigned int id = __float_as_uint(row[k + j]);
        keys[i] = ((unsigned long long)mono << 32) | (0xFFFFFFFFull - id);
    }
    int m = 1;
    while (m < C) m <<= 1;
    for (int i = C + t; i < m; i += VS_NT) keys[i] = 0;
    __syncthreads();
    for (int size = 2; size <= m; size <<= 1)
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = t; i < m; i += VS_NT) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool desc = (i & size) == 0;
                    const unsigned long long a = keys[i], b = keys[j];
                    if (desc ? a < b : a > b) { keys[i] = b; keys[j] = a; }
                }
            }
            __syncthreads();
        }
    if (t != 0) return;
    const long long id0 = (long long)(0xFFFFFFFFull - (keys[0] & 0xFFFFFFFFull));
    if (!(temp > 0.0)) { out[r] = id0; return; }                            // greedy: the first merged candidate
    if (top_k == 0 && top_p > 0.0 && top_p < 1.0) { out[r] = -1; return; }  // a nucleus row: the host's statistics
    const int width = (count > 0 && count < C) ? count : C;   // count 0: all W k
    int kk = top_k != 0 ? (top_k < width ? top_k : width) : width;
    if (kk < 1) kk = 1;
    if (kk > 1024) kk = 1024;
    const double tt = temp > 1e-6 ? temp : 1e-6;
    const double s0 = (double)vs_value(keys[0]) / tt;
    int keep = kk;
    if (top_p > 0.0 && top_p < 1.0) {
        for (int j = 0; j < kk; j++) work[j] = exp((double)vs_value(keys[j]) / tt - s0);
        const double total = vs_pairwise<3>(work, kk);   // kk <= 1024
        double cum = 0.0;
        int below = 0;
        for (int j = 0; j < kk; j++) {
            cum += work[j] / total;
            if (cum < top_p) below++;
        }
        keep = below + 1;
    }
    const double floor_ = s0 + (min_p > 0.0 ? log(min_p) : -INFINITY);
    const int lim = keep < kk ? keep : kk;
    int best = 0;
    double best_score = -INFINITY;
    for (int j = 0; j < lim; j++) {
        const double x = (double)vs_value(keys[j]) / tt;
        if (min_p > 0.0 && x < floor_) continue;
        const unsigned long long id = 0xFFFFFFFFull - (keys[j] & 0xFFFFFFFFull);
        const double score = x - log(-log(vs_uniform(seed, (unsigned long long)(pos0 + r), id)));
        if (j == 0 || score > best_score) { best = j; best_score = score; }
    }
    out[r] = (long long)(0xFFFFFFFFull - (keys[best] & 0xFFFFFFFFull));
}

// Short-context exact visible-prefix selection (0050):
// For end <= ratio * K, every visible compressed key [0, nvis) fits in K without scoring or top-k.
// grid = (rows, 1, 1), block = (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
dsv41_iota_vis(int* __restrict__ sel, int* __restrict__ cnt,
               const long long* __restrict__ pos64, int rows, int K, int ratio) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const long long q = pos64[r];
    int nvis = (q >= 0 && ratio > 0) ? (int)((q + 1LL) / (long long)ratio) : 0;
    if (nvis > K) nvis = K;
    int* row = sel + (long long)r * K;
    for (int j = tid; j < K; j += blockDim.x) {
        row[j] = (j < nvis) ? j : -1;
    }
    if (tid == 0) cnt[r] = nvis;
}

// Vision row fill on rank 0 (0074): overwrite dst_rows[i, :] with src_rows[ids[i] - vbase, :] for ids[i] >= vbase.
// grid = (n, 1, 1), block = (256, 1, 1), D multiple of 8 (5120).
extern "C" __global__ void __launch_bounds__(256)
dsv41_vision_fill(const long long* __restrict__ ids, int n, long long vbase,
                  const unsigned short* __restrict__ src_rows, int n_src, int D,
                  unsigned short* __restrict__ dst_rows) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const long long id = ids[i];
    if (id < vbase) return;
    const long long r = id - vbase;
    if (r < 0 || r >= (long long)n_src) return;
    const int n4 = D >> 3;
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src_rows + r * D);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst_rows + (long long)i * D);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) d4[j] = s4[j];
}

// Engram keep mask (0074): 1.0f on text positions (ids[i] < vbase), 0.0f on image positions.
extern "C" __global__ void __launch_bounds__(256)
dsv41_image_keep(const long long* __restrict__ ids, int n, long long vbase, float* __restrict__ keep) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) keep[i] = (ids[i] < vbase) ? 1.0f : 0.0f;
}

// MoE bias_vl row split (0074): map[i] >= 0 -> xi[map[i]], map[i] < 0 -> xt[-1 - map[i]].
extern "C" __global__ void __launch_bounds__(256)
dsv41_image_split(const unsigned short* __restrict__ x, const int* __restrict__ map, int n, int D,
                  unsigned short* __restrict__ xi, unsigned short* __restrict__ xt) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int m = map[i];
    const int n4 = D >> 3;
    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(x + (long long)i * D);
    uint4* __restrict__ d4 = (m >= 0)
        ? reinterpret_cast<uint4*>(xi + (long long)m * D)
        : reinterpret_cast<uint4*>(xt + (long long)(-1 - m) * D);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) d4[j] = s4[j];
}

// MoE bias_vl row merge (0074): map[i] >= 0 -> out[i] = pi[map[i]], map[i] < 0 -> out[i] = pt[-1 - map[i]].
extern "C" __global__ void __launch_bounds__(256)
dsv41_image_merge(const unsigned short* __restrict__ pi, const unsigned short* __restrict__ pt,
                  const int* __restrict__ map, int n, int D, unsigned short* __restrict__ out) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int m = map[i];
    const int n4 = D >> 3;
    const uint4* __restrict__ s4 = (m >= 0)
        ? reinterpret_cast<const uint4*>(pi + (long long)m * D)
        : reinterpret_cast<const uint4*>(pt + (long long)(-1 - m) * D);
    uint4* __restrict__ d4 = reinterpret_cast<uint4*>(out + (long long)i * D);
    for (int j = threadIdx.x; j < n4; j += blockDim.x) d4[j] = s4[j];
}

}  // namespace dsv41_glue
