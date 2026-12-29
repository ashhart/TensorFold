// Muse Glimmer 1.5's text decoder on HIP: NVFP4 embedding gather, sandwich norms, QK norms, RoPE, and BF16 KV helpers.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "quant/e4m3_decode.hpp"
#define TF_NV4_NO_ENTRIES
#include "quant/nvfp4_wmma.hpp"
#include "muse_glimmer/text_rms.hpp"

using B = hip_bfloat16;

namespace {

constexpr int kThreads = mg_text::kThreads;
constexpr int kHeadDim = 128;
constexpr int kKvHeads = 2;
constexpr int kHidden = mg_text::kHidden;  // the decoder's width, kept in registers by the norm tails
static_assert(kHidden % kThreads == 0);

using mg_text::block_sum_1b;
using mg_text::post_add_held;

// An e2m1 nibble's exact value: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and the sign in bit 3.
__device__ __forceinline__ float e2m1(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const float big = __uint_as_float((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    const float v = mag < 2u ? 0.5f * static_cast<float>(mag) : big;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float e4m3(uint8_t b) { return tf::rocm::e4m3_to_f32_branchless(b); }

__device__ __forceinline__ float wave_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

}  // namespace

// The embedding row of each id, dequantized (level x E4M3 scale x global) and rounded, then a weight-less RMSNorm.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_embed_norm(const int* ids, const uint8_t* codes,
                                                                        const uint8_t* scales, float global, B* h,
                                                                        int n, float eps) {
    __shared__ float red[kThreads / 32];
    const long long row = blockIdx.x;
    const long long id = ids[row];
    const uint8_t* c = codes + id * (n / 2);
    const uint8_t* s = scales + id * (n / 16);
    B* out = h + row * n;
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float v = float(B(e2m1((c[i >> 1] >> ((i & 1) * 4)) & 0xfu) * e4m3(s[i >> 4]) * global));
        out[i] = B(v);
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum_1b(sq, red) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += kThreads) out[i] = B(float(out[i]) * inv);
}

// out = x * rsqrt(mean(x^2) + eps) * w (w null: weight-less), rounded once; a block a row.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_rms(const B* x, const float* w, B* out, int n, float eps) {
    __shared__ float red[kThreads / 32];
    const B* xr = x + static_cast<long long>(blockIdx.x) * n;
    B* yr = out + static_cast<long long>(blockIdx.x) * n;
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float v = float(xr[i]);
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum_1b(sq, red) / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += kThreads) yr[i] = B(float(xr[i]) * inv * (w ? w[i] : 1.f));
}

// A sublayer's tail: r = rms(o) * pw (peps), h += r rounded, x = rms(h) * nw (neps) for the next sublayer or the head.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_post_add_rms(const B* o, B* h, const float* pw, float peps,
                                                                          const float* nw, float neps, B* x, int n) {
    __shared__ float red0[kThreads / 32], red1[kThreads / 32];
    const long long row = blockIdx.x;
    if (n == kHidden) return post_add_held<kHidden / kThreads>(o, h, pw, peps, nw, neps, x, row, red0, red1);
    const long long base = row * n;
    float sq = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) sq += float(o[base + i]) * float(o[base + i]);
    const float inv = rsqrtf(block_sum_1b(sq, red0) / static_cast<float>(n) + peps);
    float sq2 = 0.f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float v = float(B(float(h[base + i]) + float(B(float(o[base + i]) * inv * pw[i]))));
        h[base + i] = B(v);
        sq2 += v * v;
    }
    const float inv2 = rsqrtf(block_sum_1b(sq2, red1) / static_cast<float>(n) + neps);
    for (int i = threadIdx.x; i < n; i += kThreads) x[base + i] = B(float(h[base + i]) * inv2 * nw[i]);
}

// o or down with tf_mg_post_add_rms inside: after a ticket each, the last min(rows, grid) run the tail once all stored.
struct TailArgs {  // decode and verify rows only (at most 32): the 128-row tile leaves no LDS for the tail
    B* h;
    const float* pw;
    const float* nw;
    B* x;
    unsigned* ticket;  // [2], zero between launches
    float peps, neps;
};

struct SandwichTail {
    static constexpr bool on = true;
    using Args = TailArgs;
    __device__ static void run(const tf::rocm::Nv4Wmma& a, const Args& t) {
        __shared__ float red[2 * (kThreads / 32)];
        __shared__ int slot;
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            slot = static_cast<int>(atomicAdd(t.ticket, 1u));
        }
        __syncthreads();
        const int grid = static_cast<int>(gridDim.x), tails = min(a.m, grid);
        const int mine = slot - (grid - tails);
        if (mine < 0) return;
        if (threadIdx.x == 0)  // the grid (at most 64 workgroups) is resident, so the rest arrive
            while (__hip_atomic_load(t.ticket, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < static_cast<unsigned>(grid))
                __builtin_amdgcn_s_sleep(1);
        __syncthreads();
        __threadfence();
        const B* o = static_cast<const B*>(a.mem[0].out);
        for (int r = mine; r < a.m; r += tails) {
            post_add_held<kHidden / kThreads>(o, t.h, t.pw, t.peps, t.nw, t.neps, t.x, r, red, red + kThreads / 32);
            __syncthreads();
        }
        if (threadIdx.x == 0 && atomicAdd(t.ticket + 1, 1u) == static_cast<unsigned>(tails - 1)) {
            t.ticket[0] = 0;
            t.ticket[1] = 0;
        }
    }
};

// 4-wave deadlock-free tail: last arriving WG runs post_add_rms (no spin-wait), matching 8-wave sum order.
struct SandwichTail4 {
    static constexpr bool on = true;
    using Args = TailArgs;
    __device__ static void run(const tf::rocm::Nv4Wmma& a, const Args& t) {
        __shared__ float red[8];
        __shared__ int last;
        __syncthreads();
        if (threadIdx.x == 0) {
            last = __hip_atomic_fetch_add(t.ticket, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1;
        }
        __syncthreads();
        if (!last) return;
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        const int t4 = threadIdx.x, wave = t4 >> 5, lane = t4 & 31;
        const B* o = static_cast<const B*>(a.mem[0].out);
        for (int r = 0; r < a.m; ++r) {
            const long long base = static_cast<long long>(r) * kHidden;
            float sq0 = 0.f, sq1 = 0.f;
#pragma unroll 1
            for (int j = 0; j < kHidden / kThreads; ++j) {
                const int i0 = t4 + j * kThreads;
                const float v0 = float(o[base + i0]);
                const float v1 = float(o[base + i0 + 128]);
                sq0 += v0 * v0;
                sq1 += v1 * v1;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq0 += __shfl_xor(sq0, off, 32);
                sq1 += __shfl_xor(sq1, off, 32);
            }
            if (lane == 0) {
                red[wave] = sq0;
                red[4 + wave] = sq1;
            }
            __syncthreads();
            float tot = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += red[w];
            const float inv = rsqrtf(tot / static_cast<float>(kHidden) + t.peps);
            float sq20 = 0.f, sq21 = 0.f;
#pragma unroll 1
            for (int j = 0; j < kHidden / kThreads; ++j) {
                const int i0 = t4 + j * kThreads;
                const int i1 = i0 + 128;
                const float r0 = float(B(float(o[base + i0]) * inv * t.pw[i0]));
                const float v0 = float(B(float(t.h[base + i0]) + r0));
                t.h[base + i0] = B(v0);
                sq20 += v0 * v0;
                const float r1 = float(B(float(o[base + i1]) * inv * t.pw[i1]));
                const float v1 = float(B(float(t.h[base + i1]) + r1));
                t.h[base + i1] = B(v1);
                sq21 += v1 * v1;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sq20 += __shfl_xor(sq20, off, 32);
                sq21 += __shfl_xor(sq21, off, 32);
            }
            __syncthreads();
            if (lane == 0) {
                red[wave] = sq20;
                red[4 + wave] = sq21;
            }
            __syncthreads();
            float tot2 = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot2 += red[w];
            const float inv2 = rsqrtf(tot2 / static_cast<float>(kHidden) + t.neps);
#pragma unroll 1
            for (int j = 0; j < kHidden / kThreads; ++j) {
                const int i0 = t4 + j * kThreads;
                const int i1 = i0 + 128;
                t.x[base + i0] = B(float(t.h[base + i0]) * inv2 * t.nw[i0]);
                t.x[base + i1] = B(float(t.h[base + i1]) * inv2 * t.nw[i1]);
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) __hip_atomic_store(t.ticket, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
};

extern "C" __global__ void __launch_bounds__(tf::rocm::kNv4R16Waves * 32) tf_mg_nv4_tail_r16(tf::rocm::Nv4Wmma a,
                                                                                            TailArgs t) {
    tf::rocm::nv4_wmma_lds<1, 1, 1, tf::rocm::kNv4R16Waves, tf::rocm::Nv4Exact, 2, SandwichTail4>(a, t);
}
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_nv4_tail_r32(tf::rocm::Nv4Wmma a, TailArgs t) {
    tf::rocm::nv4_wmma_lds<2, 1, 1, tf::rocm::kNv4LdsWaves, tf::rocm::Nv4Exact, 2, SandwichTail>(a, t);
}

// QK norms (q x qk_scale), RoPE where inv is set, the q and k rows out (k_out may be k); grid (rows, 34).
extern "C" __global__ void __launch_bounds__(kHeadDim) tf_mg_qk(const B* q, const B* k, const int* pos,
                                                                const float* inv, float qk_scale, float eps,
                                                                B* q_out, B* k_out) {
    __shared__ float red[4];
    __shared__ float y[kHeadDim];
    const int row = blockIdx.x, head = blockIdx.y, t = threadIdx.x;
    const bool is_q = head < 32;
    const long long at = is_q ? static_cast<long long>(row) * 32 * kHeadDim + head * kHeadDim + t
                              : static_cast<long long>(row) * kKvHeads * kHeadDim + (head - 32) * kHeadDim + t;
    const float x = is_q ? float(q[at]) : float(k[at]);
    float sq = x * x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
    if ((t & 31) == 0) red[t >> 5] = sq;
    __syncthreads();
    const float total = red[0] + red[1] + red[2] + red[3];
    const float scaled = x * rsqrtf(total / kHeadDim + eps) * (is_q ? qk_scale : 1.f);
    float out = scaled;
    if (inv) {
        y[t] = scaled;
        __syncthreads();
        const float f = static_cast<float>(pos[row]) * inv[t & 63];
        const float c = cosf(f), s = sinf(f);
        out = t < 64 ? scaled * c - y[t + 64] * s : scaled * c + y[t - 64] * s;
    }
    (is_q ? q_out : k_out)[at] = B(out);
}

// Fragment-order page indexing, matching attention.hpp's mg_attn::k_at / v_at (64 keys x 128 dims).
__device__ __forceinline__ int kv_k_at(int key, int d) {
    return (((key >> 4) * 8 + (d >> 4)) * 32 + ((d >> 3) & 1) * 16 + (key & 15)) * 8 + (d & 7);
}
__device__ __forceinline__ int kv_v_at(int key, int d) {
    return (((d >> 4) * 4 + (key >> 4)) * 32 + ((key >> 3) & 1) * 16 + (d & 15)) * 8 + (key & 7);
}

// tf_mg_qk, then normed K and V into bf16 pages in attention.hpp's fragment order; 4 heads/block (0 LDS, 0 barriers).
struct QkKvArgs {
    const B* q;
    const B* k;
    const B* v;
    const int2* meta;  // (pos, seq) a row
    const float* inv;
    B* q_out;
    const unsigned* tables;
    B* kpool;
    B* vpool;
    float qk_scale, eps;
    int table_ld, wrap;
    unsigned count;
    int rows;
};

__device__ __forceinline__ void qk_head_w32(const B* q, const B* k, const int2* meta, const float* inv,
                                            float qk_scale, float eps, int rows, int& row, int& h, bool& is_q,
                                            long long& base_at, int2& mt, float& v0, float& v1, float& v2, float& v3) {
    const int lane = threadIdx.x & 31, g = blockIdx.x * 4 + (threadIdx.x >> 5), q_total = rows * 32;
    is_q = g < q_total;
    row = is_q ? (g >> 5) : ((g - q_total) >> 1);
    h = is_q ? (g & 31) : ((g - q_total) & 1);
    base_at = static_cast<long long>(row) * (is_q ? 32 : kKvHeads) * kHeadDim + h * kHeadDim;
    mt = meta[row];
    const B* src = (is_q ? q : k) + base_at;
    v0 = float(src[lane]); v1 = float(src[lane + 32]); v2 = float(src[lane + 64]); v3 = float(src[lane + 96]);
    const float total =
        ((wave_sum32(v0 * v0) + wave_sum32(v1 * v1)) + wave_sum32(v2 * v2)) + wave_sum32(v3 * v3);
    const float inv_rms = rsqrtf(total / kHeadDim + eps), qks = is_q ? qk_scale : 1.f;
    v0 = (v0 * inv_rms) * qks; v1 = (v1 * inv_rms) * qks; v2 = (v2 * inv_rms) * qks; v3 = (v3 * inv_rms) * qks;
    if (inv) {
        const float f0 = static_cast<float>(mt.x) * inv[lane], f1 = static_cast<float>(mt.x) * inv[lane + 32];
        const float c0 = cosf(f0), sn0 = sinf(f0), c1 = cosf(f1), sn1 = sinf(f1);
        const float o0 = v0 * c0 - v2 * sn0, o2 = v2 * c0 + v0 * sn0;
        const float o1 = v1 * c1 - v3 * sn1, o3 = v3 * c1 + v1 * sn1;
        v0 = o0; v1 = o1; v2 = o2; v3 = o3;
    }
}

extern "C" __global__ void __launch_bounds__(kHeadDim) tf_mg_qk_kv(QkKvArgs a) {
    const int lane = threadIdx.x & 31;
    if (blockIdx.x * 4 + (threadIdx.x >> 5) >= a.rows * (32 + kKvHeads)) return;
    int row, h; bool is_q; long long base_at; int2 mt; float v0, v1, v2, v3;
    qk_head_w32(a.q, a.k, a.meta, a.inv, a.qk_scale, a.eps, a.rows, row, h, is_q, base_at, mt, v0, v1, v2, v3);
    if (is_q) {
        B* dst = a.q_out + base_at;
        dst[lane] = B(v0); dst[lane + 32] = B(v1); dst[lane + 64] = B(v2); dst[lane + 96] = B(v3);
        return;
    }
    int page = mt.x >> 6;
    if (a.wrap > 0) page %= a.wrap;
    const unsigned pg = a.tables[static_cast<long long>(mt.y) * a.table_ld + page];
    const long long base = (static_cast<long long>(h) * a.count + pg) * (64 * kHeadDim);
    const int slot = mt.x & 63;
    a.kpool[base + kv_k_at(slot, lane)] = B(v0); a.kpool[base + kv_k_at(slot, lane + 32)] = B(v1);
    a.kpool[base + kv_k_at(slot, lane + 64)] = B(v2); a.kpool[base + kv_k_at(slot, lane + 96)] = B(v3);
    const B* vsrc = a.v + base_at;
    a.vpool[base + kv_v_at(slot, lane)] = vsrc[lane]; a.vpool[base + kv_v_at(slot, lane + 32)] = vsrc[lane + 32];
    a.vpool[base + kv_v_at(slot, lane + 64)] = vsrc[lane + 64]; a.vpool[base + kv_v_at(slot, lane + 96)] = vsrc[lane + 96];
}

// Final logits post-op in place (FP32): scale by output_multiplier, then clamped tanh softcap [-15, 15].
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_softcap(float* __restrict__ logits, long long n,
                                                                     float output_multiplier, float cap) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i >= n) return;
    const float scaled = logits[i] * output_multiplier;
    if (cap <= 0.0f || isnan(scaled)) {
        logits[i] = scaled;
        return;
    }
    float u = scaled / cap;
    if (u > 15.0f) u = 15.0f;
    if (u < -15.0f) u = -15.0f;
    logits[i] = cap * tanhf(u);
}

__device__ __forceinline__ bool argmax_better_f32(float av, int ai, float bv, int bi) {
    const bool an = isnan(av), bn = isnan(bv);
    if (an != bn) return an;
    if (an) return ai < bi;
    return av > bv || (av == bv && ai < bi);
}

// Exact FP32 greedy argmax per row: first NaN wins (as torch.argmax), else largest value with lowest-index tie-break.
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_argmax_f32(const float* __restrict__ logits,
                                                                        int* __restrict__ out, int n) {
    __shared__ float s_val[kThreads / 32];
    __shared__ int s_idx[kThreads / 32];
    const long long base = static_cast<long long>(blockIdx.x) * n;
    float bv = -INFINITY;
    int bi = n;
    if ((n & 3) == 0 && (reinterpret_cast<uintptr_t>(logits) & 15) == 0) {
        const int n4 = n >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(logits + base);
        for (int i = threadIdx.x; i < n4; i += kThreads) {
            const float4 q = row4[i];
            const int b = i << 2;
            const float vals[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (argmax_better_f32(vals[k], b + k, bv, bi)) {
                    bv = vals[k];
                    bi = b + k;
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < n; i += kThreads) {
            const float v = logits[base + i];
            if (argmax_better_f32(v, i, bv, bi)) {
                bv = v;
                bi = i;
            }
        }
    }
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off);
        const int oi = __shfl_xor(bi, off);
        if (argmax_better_f32(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int lane = threadIdx.x & (warpSize - 1);
    const int wave = threadIdx.x / warpSize;
    const int waves = kThreads / warpSize;
    if (lane == 0) {
        s_val[wave] = bv;
        s_idx[wave] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        bv = s_val[0];
        bi = s_idx[0];
        for (int w = 1; w < waves; ++w) {
            if (argmax_better_f32(s_val[w], s_idx[w], bv, bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        out[blockIdx.x] = bi < n ? bi : 0;
    }
}

extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_snap_copy(uint8_t* stage, mg_text::SnapCopyBatch b) {
    mg_text::snap_copy_block(stage, b);
}

// Exact OCP E4M3FN -> BF16 widening (3 mantissa bits fit in BF16's 7 bits without rounding).
extern "C" __global__ void __launch_bounds__(kThreads) tf_mg_e4m3_to_bf16(const uint8_t* __restrict__ src,
                                                                          uint16_t* __restrict__ dst,
                                                                          long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * kThreads + threadIdx.x;
    if (i < n) dst[i] = static_cast<uint16_t>(__float_as_uint(e4m3(src[i])) >> 16);
}

#include "muse_glimmer/text_qk_row.hpp"
