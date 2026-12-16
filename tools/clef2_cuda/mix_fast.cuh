#pragma once
#include "common.cuh"
#include <type_traits>
#include <cooperative_groups.h>

// Fast tier (TF_CLEF_FAST_MIX): a hyper-connection mix in two passes over the n x 8192 FP32 streams.
//  - down: injects the pending block output into h (the same values as expert_detail::inject_normalize), and
//    multiplies BF16(h (1 + scale)) by the down and inject weights on tensor cores, one stream a block. The stream's
//    inverse RMS scales its FP32 dots afterwards, so the normalized projections never reach memory. A cluster holds a
//    row tile's four streams: their scaled dots are added in stream order on chip, rounded to BF16 and activated as
//    expert_detail::activate does.
//  - up_combine: the up projection and the combine, so the n x 8192 `high` rows never reach memory.
// Every row's arithmetic is the same wherever it sits in a launch and however many rows the launch has.
namespace clef {
namespace mix_fast {
__device__ __forceinline__ float f(B x) { return __bfloat162float(x); }
__device__ __forceinline__ float round_bf(float x) { return f(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float sigmoid(float x) { return round_bf(1.0f / (1.0f + expf(-x))); }
__device__ __forceinline__ float silu(float x) { return round_bf(x / (1.0f + expf(-x))); }

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm2(uint32_t& r0, uint32_t& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// The streams pass through L2 once (evict first); the weights are read by every block (evict last).
__device__ __forceinline__ uint64_t policy_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint64_t policy_last() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}
__device__ __forceinline__ void cp16(unsigned dst, const void* src, uint64_t policy) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "l"(policy));
}
__device__ __forceinline__ float4 load_first(const float* p, uint64_t policy) {
    float4 v;
    asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(policy));
    return v;
}
__device__ __forceinline__ void store_first(float* p, float4 v, uint64_t policy) {
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;\n"
                 ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(policy) : "memory");
}
// Requests bytes (a multiple of 16 at a 16-byte aligned address) into L2 in one contiguous read.
__device__ __forceinline__ void prefetch_l2(const void* p, unsigned bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t pack(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Tiles are 32 BF16 (64 bytes, four 16-byte chunks) a row; chunk c of row r sits at c ^ ((r / 2) % 4), so the eight
// rows an ldmatrix reads hit distinct banks.
constexpr int KS = 32, ROW = KS * 2;
__device__ __forceinline__ unsigned swz(int row, int chunk) { return row * ROW + ((chunk ^ ((row >> 1) & 3)) << 4); }

namespace down {
// BM rows of one stream a block, eight threads a row; outputs 0-255 are the down projection, 256-259 the inject
// coefficients, 260-263 zero. A row's threads each load the same four columns of every 32-wide step, keeping DEPTH
// steps in flight; the weights stream through STAGES stages. Warps make 16 MI rows x 8 NJ outputs. A row's arithmetic
// is the same for every BM, so the launch may pick BM by its row count.
constexpr int N = 264, STEPS = 2048 / KS, DEPTH = 4, STAGES = 4, W = N * ROW;
static_assert(STEPS % DEPTH == 0 && DEPTH % 2 == 0, "whole prefetch rounds, even A stages");
template<int BM> struct Shape {
    static constexpr int THREADS = 8 * BM, MI = BM >= 32 ? 2 : 1, WARPS_M = BM / (16 * MI);
    static constexpr int WARPS_N = THREADS / 32 / WARPS_M, NJ = 256 / 8 / WARPS_N;
    static constexpr int A = BM * ROW, SMEM = 2 * A + STAGES * W;
    static_assert(BM * N * 4 <= SMEM && NJ % 2 == 0, "the scaled dots fit in the operand stages; pairs of n8 tiles");
};
}

// low (n x 256) and, with inject weights, inject (n x 4): the activated BF16 sums of the four streams' scaled dots.
template<class T, int BM>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(down::Shape<BM>::THREADS, 1)
mix_down(float* __restrict__ h, const T* __restrict__ x, const B* __restrict__ coeff, bool first_inject,
         const B* __restrict__ scale, const B* __restrict__ wdown, const B* __restrict__ winj,
         float* __restrict__ inv_out, B* __restrict__ low, B* __restrict__ inject, int n) {
    using namespace down;
    using S = Shape<BM>;
    constexpr int THREADS = S::THREADS, A = S::A, MI = S::MI, NJ = S::NJ, WARPS_N = S::WARPS_N;
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ float inv_s[BM];
    const int s = blockIdx.x % 4, r0 = blockIdx.x / 4 * BM, t = threadIdx.x, warp = t / 32, lane = t % 32;
    const unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const unsigned a_s = base, w_s = base + 2 * A;
    // Loader: thread t holds 4 values of row t / 8 at columns 4 (t % 8) of each 32-wide step.
    const int lr = t / 8, c4 = t % 8;
    const bool ok = r0 + lr < n;
    float* hp = h + size_t(ok ? r0 + lr : 0) * 8192 + s * 2048 + c4 * 4;
    const T* xp = x + size_t(ok ? r0 + lr : 0) * 2048 + c4 * 4;
    const float w = x && ok ? f(coeff[(r0 + lr) * 4 + s]) : 0.0f;
    const uint64_t stream = policy_first(), keep = policy_last();
    // The pending row is read 8 or 16 bytes a thread a step: one contiguous request brings it to L2 first.
    if (x && ok && c4 == 0) prefetch_l2(x + size_t(r0 + lr) * 2048, 2048 * sizeof(T));
    float ss[4] = {};
    // Weight rows 260-263 (and 256-259 without inject weights) stay zero in every stage.
    for (int i = t; i < STAGES * 32; i += THREADS) {
        const int stage = i / 32, row = 256 + (i % 32) / 4, ch = i % 4;
        if (row >= 260 || !winj) *reinterpret_cast<uint4*>(smem + 2 * A + stage * W + swz(row, ch)) = make_uint4(0, 0, 0, 0);
    }
    auto load_w = [&](int step) {
        if (step < STEPS) {
            const int k0 = s * 2048 + step * KS, stage = step % STAGES;
            for (int i = t; i < (winj ? 260 : 256) * 4; i += THREADS) {
                const int row = i / 4, ch = i % 4;
                const B* src = row < 256 ? wdown + size_t(row) * 8192 : winj + size_t(row - 256) * 8192;
                cp16(w_s + stage * W + swz(row, ch), src + k0 + ch * 8, keep);
            }
        }
        cp_commit();
    };
    using X = std::conditional_t<std::is_same_v<T, B>, uint2, float4>;
    // The scale values are requested with the streams', DEPTH steps ahead.
    const B* sp = scale + s * 2048 + c4 * 4;
    float4 hv[DEPTH];
    X xv[DEPTH];
    uint2 sv[DEPTH];
    #pragma unroll
    for (int p = 0; p < DEPTH; ++p) {
        hv[p] = ok ? load_first(hp + p * KS, stream) : make_float4(0, 0, 0, 0);
        if (x && ok) xv[p] = *reinterpret_cast<const X*>(xp + p * KS);
        sv[p] = *reinterpret_cast<const uint2*>(sp + p * KS);
    }
    #pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) load_w(i);
    const int wm = warp / WARPS_N, wn = warp % WARPS_N;
    float acc[MI][NJ + 1][4] = {};
    for (int s0 = 0; s0 < STEPS; s0 += DEPTH) {
        #pragma unroll
        for (int p = 0; p < DEPTH; ++p) {
            const int step = s0 + p, buf = p & 1;
            {
                const B* scb = reinterpret_cast<const B*>(&sv[p]);
                float* e = &hv[p].x;
                if (x) {
                    float xs[4];
                    if constexpr (std::is_same_v<T, B>) {
                        const B* xb = reinterpret_cast<const B*>(&xv[p]);
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) xs[q] = f(xb[q]);
                    } else {
                        xs[0] = xv[p].x; xs[1] = xv[p].y; xs[2] = xv[p].z; xs[3] = xv[p].w;
                    }
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float add = __fmul_rn(xs[q], w);
                        if constexpr (std::is_same_v<T, B>) add = round_bf(add);
                        const float sum = e[q] + add;
                        e[q] = first_inject ? round_bf(sum) : sum;
                    }
                    if (ok) store_first(hp + step * KS, hv[p], stream);
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) ss[q] += __fmul_rn(e[q], e[q]);
                uint2 u;
                u.x = pack(e[0] * (1.0f + f(scb[0])), e[1] * (1.0f + f(scb[1])));
                u.y = pack(e[2] * (1.0f + f(scb[2])), e[3] * (1.0f + f(scb[3])));
                *reinterpret_cast<uint2*>(smem + buf * A + swz(lr, c4 / 2) + (c4 & 1) * 8) = u;
            }
            if (step + DEPTH < STEPS) {
                hv[p] = ok ? load_first(hp + (step + DEPTH) * KS, stream) : make_float4(0, 0, 0, 0);
                if (x && ok) xv[p] = *reinterpret_cast<const X*>(xp + (step + DEPTH) * KS);
                sv[p] = *reinterpret_cast<const uint2*>(sp + (step + DEPTH) * KS);
            }
            // This step's weights have landed (the next two steps' may still be in flight).
            asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2) : "memory");
            __syncthreads();
            load_w(step + STAGES - 1);
            const unsigned as = a_s + buf * A, ws = w_s + (step % STAGES) * W;
            #pragma unroll
            for (int kk = 0; kk < KS / 16; ++kk) {
                uint32_t a[MI][4];
                #pragma unroll
                for (int mi = 0; mi < MI; ++mi) ldsm4(a[mi], as + swz((wm * MI + mi) * 16 + lane % 16, kk * 2 + lane / 16));
                #pragma unroll
                for (int nj = 0; nj < NJ; nj += 2) {
                    uint32_t b[4];
                    ldsm4(b, ws + swz(wn * NJ * 8 + nj * 8 + lane % 8 + (lane / 16) * 8, kk * 2 + (lane / 8) % 2));
                    #pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        mma(acc[mi][nj], a[mi], b[0], b[1]);
                        mma(acc[mi][nj + 1], a[mi], b[2], b[3]);
                    }
                }
                if (wn == 0) {
                    uint32_t b0, b1;
                    ldsm2(b0, b1, ws + swz(256 + lane % 8, kk * 2 + (lane / 8) % 2));
                    #pragma unroll
                    for (int mi = 0; mi < MI; ++mi) mma(acc[mi][NJ], a[mi], b0, b1);
                }
            }
        }
    }
    // Each row's sum of squares: its thread's four accumulators, then the row's eight threads in a fixed tree.
    {
        float v = ((ss[0] + ss[1]) + ss[2]) + ss[3];
        #pragma unroll
        for (int d = 4; d; d /= 2) v += __shfl_down_sync(0xffffffffu, v, d, 8);
        if (c4 == 0) {
            const float inv = rsqrtf(v / 2048.0f + 1e-6f);
            inv_s[lr] = inv;
            if (ok) inv_out[(r0 + lr) * 4 + s] = inv;
        }
    }
    // The stages are free once every warp's last MMAs are done: they now hold this stream's scaled dots.
    cp_wait_all();
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
    #pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = (wm * MI + mi) * 16 + lane / 4 + half * 8;
            const float inv = inv_s[row];
            float* dst = red + row * N + (lane % 4) * 2;
            #pragma unroll
            for (int nj = 0; nj < NJ; ++nj)
                *reinterpret_cast<float2*>(dst + wn * NJ * 8 + nj * 8) =
                    make_float2(acc[mi][nj][half * 2] * inv, acc[mi][nj][half * 2 + 1] * inv);
            if (wn == 0)
                *reinterpret_cast<float2*>(dst + 256) = make_float2(acc[mi][NJ][half * 2] * inv, acc[mi][NJ][half * 2 + 1] * inv);
        }
    }
    // Block s of the cluster finishes rows s BM / 4 .. (s + 1) BM / 4 - 1 of the tile from all four blocks' dots.
    auto cluster = cooperative_groups::this_cluster();
    cluster.sync();
    const float* parts[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) parts[q] = cluster.map_shared_rank(red, q);
    for (int i = t; i < BM / 4 * 260; i += THREADS) {
        const int rr = s * (BM / 4) + i / 260, o = i % 260, r = r0 + rr;
        if (r >= n || (o >= 256 && !inject)) continue;
        const int at = rr * N + o;
        const float v = round_bf(((parts[0][at] + parts[1][at]) + parts[2][at]) + parts[3][at]);
        if (o < 256) low[r * 256 + o] = __float2bfloat16_rn(silu(v * 0.25f));
        else inject[r * 4 + o - 256] = __float2bfloat16_rn(2 * sigmoid(v * 0.25f));
    }
    // No block leaves while another may still read its dots.
    cluster.sync();
}

namespace up {
// 64 rows x 64 columns a block (256 projection columns: the same 64 in each stream), 512 threads: 16 warps of
// 32 rows x 32 projection columns. K = 256 streams through STAGES stages of 32; each thread requests the h values it
// combines before the projection starts.
constexpr int M = 64, C = 64, Q = 4 * C, THREADS = 512, STEPS = 256 / KS, STAGES = 4;
constexpr int A = M * ROW, W = Q * ROW, SMEM = STAGES * (A + W), P = Q + 8;
static_assert(M * P * 2 <= SMEM, "the sigmoids fit in the operand stages");
}

// expert_detail::combine_fused of sigmoid(BF16(low . up)): `high` is made here and never stored.
template<class Out>
__global__ void __launch_bounds__(up::THREADS, 1)
mix_up_combine(const B* __restrict__ low, const B* __restrict__ wup, const float* __restrict__ h,
               const float* __restrict__ inv, const B* __restrict__ scale, Out* __restrict__ out, int n, bool first) {
    using namespace up;
    extern __shared__ __align__(16) unsigned char smem[];
    const int c0 = blockIdx.x % (2048 / C) * C, r0 = blockIdx.x / (2048 / C) * M;
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const uint64_t stream = policy_first(), keep = policy_last();
    auto load = [&](int step) {
        if (step < STEPS) {
            const unsigned at = base + step % STAGES * (A + W);
            for (int i = t; i < (M + Q) * 4; i += THREADS) {
                const int row = i / 4, ch = i % 4;
                if (row < M) {
                    // Rows from n on read row 0: their results are never stored.
                    const int r = r0 + row < n ? r0 + row : 0;
                    cp16(at + swz(row, ch), low + size_t(r) * 256 + step * KS + ch * 8, keep);
                } else {
                    const int q = row - M;
                    cp16(at + A + swz(q, ch), wup + size_t((q / C) * 2048 + c0 + q % C) * 256 + step * KS + ch * 8, keep);
                }
            }
        }
        cp_commit();
    };
    #pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) load(i);
    // Combine: thread t makes columns 4 (t % 16) .. + 3 of rows t / 16 and t / 16 + 32.
    const int cc = (t % 16) * 4;
    float4 hv[2][4], iv[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = r0 + t / 16 + 32 * i;
        if (r >= n) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) hv[i][j] = load_first(h + size_t(r) * 8192 + j * 2048 + c0 + cc, stream);
        iv[i] = *reinterpret_cast<const float4*>(inv + r * 4);
    }
    // The scale values too, so that no load waits after the projection.
    float sc[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint2 v = *reinterpret_cast<const uint2*>(scale + j * 2048 + c0 + cc);
        const B* b = reinterpret_cast<const B*>(&v);
        #pragma unroll
        for (int q = 0; q < 4; ++q) sc[j][q] = 1.0f + f(b[q]);
    }
    const int wm = warp / 8, wn = warp % 8;
    float acc[2][4][4] = {};
    for (int step = 0; step < STEPS; ++step) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2) : "memory");
        __syncthreads();
        load(step + STAGES - 1);
        const unsigned as = base + step % STAGES * (A + W), ws = as + A;
        #pragma unroll
        for (int kk = 0; kk < KS / 16; ++kk) {
            uint32_t a[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) ldsm4(a[mi], as + swz(wm * 32 + mi * 16 + lane % 16, kk * 2 + lane / 16));
            #pragma unroll
            for (int nj = 0; nj < 4; nj += 2) {
                uint32_t b[4];
                ldsm4(b, ws + swz(wn * 32 + nj * 8 + lane % 8 + (lane / 16) * 8, kk * 2 + (lane / 8) % 2));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma(acc[mi][nj], a[mi], b[0], b[1]);
                    mma(acc[mi][nj + 1], a[mi], b[2], b[3]);
                }
            }
        }
    }
    cp_wait_all();
    __syncthreads();
    // sigmoid(BF16(high)) is a BF16 value: row r, projection column q (stream q / 64) at sig[r * P + q].
    B* sig = reinterpret_cast<B*>(smem);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int row = wm * 32 + mi * 16 + lane / 4 + half * 8, q = wn * 32 + nj * 8 + (lane % 4) * 2;
                *reinterpret_cast<__nv_bfloat162*>(sig + row * P + q) =
                    __floats2bfloat162_rn(sigmoid(round_bf(acc[mi][nj][half * 2])), sigmoid(round_bf(acc[mi][nj][half * 2 + 1])));
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int rr = t / 16 + 32 * i, r = r0 + rr;
        if (r >= n) continue;
        const float ivs[4] = {iv[i].x, iv[i].y, iv[i].z, iv[i].w};
        float res[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float sum = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float a = __fmul_rn((&hv[i][j].x)[q], ivs[j]) * sc[j][q];
                const float norm = first ? round_bf(a) : a;
                const float product = __fmul_rn(f(sig[rr * P + j * C + cc + q]), norm);
                sum += first ? round_bf(product) : product;
            }
            res[q] = first ? round_bf(sum * 0.25f) : sum * 0.25f;
        }
        Out* o = out + size_t(r) * 2048 + c0 + cc;
        if constexpr (std::is_same_v<Out, B>) {
            uint2 v;
            v.x = pack(res[0], res[1]);
            v.y = pack(res[2], res[3]);
            *reinterpret_cast<uint2*>(o) = v;
        } else {
            *reinterpret_cast<float4*>(o) = make_float4(res[0], res[1], res[2], res[3]);
        }
    }
}

template<class K> inline void raise(K kernel, int bytes) {
    CUDA_TRY(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}

// The whole fast mix for n >= 4 rows. `pending` (with coeff) is the previous block's output to inject into h first.
template<class Out, class P>
inline void run(float* h, Out* out, B* inject, int n, bool first, const P* pending, const B* pending_coeff,
                bool pending_first, const B* scale, const B* wdown, const B* winj, const B* wup, float* inv, B* low) {
    static bool ready = false;
    if (!ready) {
        raise(mix_down<P, 32>, down::Shape<32>::SMEM);
        raise(mix_down<P, 64>, down::Shape<64>::SMEM);
        raise(mix_up_combine<Out>, up::SMEM);
        ready = true;
    }
    // A launch is fastest when its tiles' four streams fill the 48 SMs once (12 tiles): 32-row tiles to 384 rows,
    // 64-row tiles to 768; beyond that, waves of the smaller tile. A row's bytes do not depend on its tile.
    auto launch_down = [&](auto kernel, int bm, int threads, int bytes) {
        kernel<<<(n + bm - 1) / bm * 4, threads, bytes>>>(h, pending, pending_coeff, pending_first, scale, wdown,
                                                          inject ? winj : nullptr, inv, low, inject, n);
    };
    if (n > 384 && n <= 768) launch_down(mix_down<P, 64>, 64, down::Shape<64>::THREADS, down::Shape<64>::SMEM);
    else launch_down(mix_down<P, 32>, 32, down::Shape<32>::THREADS, down::Shape<32>::SMEM);
    mix_up_combine<Out><<<(n + up::M - 1) / up::M * (2048 / up::C), up::THREADS, up::SMEM>>>(low, wup, h, inv, scale,
                                                                                             out, n, first);
    CUDA_TRY(cudaGetLastError());
}
} // namespace mix_fast
} // namespace clef
