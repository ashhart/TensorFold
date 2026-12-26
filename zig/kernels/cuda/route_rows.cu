// Softmax top-k routing rows for every CUDA family (float64 reference: core/route_ref.zig), a row's bits its own.

// Router logits on mma tiles, K ascending from zero (a row's sums never depend on the row count), and top-k rows.

#include <cuda_bf16.h>
#include "flashnext_pdl.cuh"
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"
#define TF_ROUTER_PDL
#include "common/router_mma.cuh"
#undef TF_ROUTER_PDL
#include "route_topk_exceptional.cuh"

using namespace tf_glue;

namespace tf_route {

constexpr int NT = 128;
constexpr int MOST = 8;  // logits a thread holds: up to NT * MOST experts
constexpr int most_picks = NT;  // TOPK <= NT (route_rows.zig most_picks)

// An order-preserving key of a non-NaN float; -0 and +0 one key, as their float compare.
__device__ __forceinline__ unsigned order_key(float v) {
    const unsigned u = __float_as_uint(__fadd_rn(v, 0.0f));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The block's largest (value, index), lower index on ties (in a warp by redux); slots alternate by `parity`.
__device__ __forceinline__ void block_best(float& v, int& i, float (*sv)[NT / 32], int (*si)[NT / 32], int parity) {
    const unsigned key = order_key(v), most = __reduce_max_sync(0xffffffffu, key);  // a lane's candidate is never NaN
    const int wi = static_cast<int>(__reduce_min_sync(0xffffffffu, key == most ? static_cast<unsigned>(i) : 0xffffffffu));
    v = __shfl_sync(0xffffffffu, v, wi & 31);  // index wi is lane wi % 32's: experts lie threadIdx.x + NT j
    i = wi;
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        sv[parity][warp] = v;
        si[parity][warp] = i;
    }
    __syncthreads();
    v = sv[parity][0];
    i = si[parity][0];
    for (int w = 1; w < NT / 32; ++w)
        if (sv[parity][w] > v || (sv[parity][w] == v && si[parity][w] < i)) {
            v = sv[parity][w];
            i = si[parity][w];
        }
}

}  // namespace tf_route

using namespace tf_route;

// route_logits over 32 experts a block (prompt chunks: the input rows are read once per 32 experts).
extern "C" __global__ void __launch_bounds__(128) tf_route_logits(const __nv_bfloat16* X, int x_ld,
                                                                  const __nv_bfloat16* W, float* OUT,
                                                                  int M, int D, int E) { flashnext_pdl::enter();
    tf_router_mma::logits<4, 2, 128>(X, x_ld, W, OUT, M, D, E);
}

// route_logits over 128 rows and 64 experts a block, eight warps (from 64 rows), the same sums; EFAST block order.
extern "C" __global__ void __launch_bounds__(256) tf_route_logits_wide(const __nv_bfloat16* X, int x_ld,
                                                                       const __nv_bfloat16* W, float* OUT,
                                                                       int M, int D, int E) { flashnext_pdl::enter();
    tf_router_mma::logits<8, 2, 64, 8, true>(X, x_ld, W, OUT, M, D, E);
}

// route_logits with three stages of 256 in flight (up to 16 rows, where the router rows' reads set its time).
extern "C" __global__ void __launch_bounds__(128) tf_route_logits_few(const __nv_bfloat16* X, int x_ld,
                                                                     const __nv_bfloat16* W, float* OUT,
                                                                     int M, int D, int E) { flashnext_pdl::enter();
    tf_router_mma::logits<4, 3, 256>(X, x_ld, W, OUT, M, D, E);
}

// Mid-batch router logits (XR=32/64, EB=16, exact K-ascending MMA order, bit-identical).
template <int XR, int EB, int KC, int MMA_WARPS>
__device__ __forceinline__ void route_logits_mid(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                 const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                 int M, int D, int E) {
    constexpr int STAGES = 2, LD = KC + 8, ROWS = XR + EB, PF = 4;
    extern __shared__ __align__(16) unsigned char smem_mid[];
    auto tile = reinterpret_cast<__nv_bfloat16 (*)[ROWS][LD]>(smem_mid);
    const int m0 = blockIdx.x * XR, e0 = blockIdx.y * EB;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, we = warp & 1;
    const int stages = (D + KC - 1) / KC;
    const int xr = min(XR, M - m0);
    for (int v = threadIdx.x; v < STAGES * (XR - xr) * (KC / 8); v += 256) {
        const int per = (XR - xr) * (KC / 8);
        *reinterpret_cast<uint4*>(&tile[v / per][xr + (v % per) / (KC / 8)][8 * (v % (KC / 8))]) = make_uint4(0, 0, 0, 0);
    }
    auto stage = [&](int st) {
        const int k0 = st * KC, buf = st % STAGES;
        for (int v = threadIdx.x; v < (xr + EB) * (KC / 8); v += 256) {
            const int i = v / (KC / 8), k = k0 + 8 * (v % (KC / 8));
            const bool x_row = i < xr;
            const int row = x_row ? i : XR + i - xr;
            const int r = x_row ? m0 + i : e0 + i - xr;
            const bool read = k < D && (x_row || r < E);
            const __nv_bfloat16* src = x_row ? X + static_cast<long long>(r) * x_ld + (read ? k : 0)
                                             : W + static_cast<long long>(read ? r : 0) * D + (read ? k : 0);
            qmm_frag::cp16z(&tile[buf][row][8 * (v % (KC / 8))], src, read);
        }
    };
    float acc[4] = {};
    if (0 < stages) stage(0);
    qmm_frag::commit();
    const int a_row = wm * 16 + (lane % 16), a_col = (lane / 16) * 8;
    const int b_row = XR + we * 8 + (lane % 8), b_col = ((lane / 8) % 2) * 8;
    for (int st = 0; st < stages; ++st) {
        if (st + 1 < stages) stage(st + 1);
        qmm_frag::commit();
        qmm_frag::wait<1>();
        __syncthreads();
        if (warp < MMA_WARPS) {
            const int buf = st % STAGES;
            const int steps = min(KC, D - st * KC) / 16;
            if (steps == KC / 16) {
#pragma unroll
                for (int k4 = 0; k4 < KC / 16; k4 += PF) {
                    uint32_t b[PF][2], a[PF][4];
#pragma unroll
                    for (int j = 0; j < PF; ++j) {
                        qmm_frag::ldmatrix2(b[j], &tile[buf][b_row][(k4 + j) * 16 + b_col]);
                        qmm_frag::ldmatrix4(a[j], &tile[buf][a_row][(k4 + j) * 16 + a_col]);
                    }
#pragma unroll
                    for (int j = 0; j < PF; ++j) qmm_frag::mma(acc, a[j], b[j][0], b[j][1]);
                }
            } else {
                for (int kk = 0; kk < steps; ++kk) {
                    uint32_t b[2], a[4];
                    qmm_frag::ldmatrix2(b, &tile[buf][b_row][kk * 16 + b_col]);
                    qmm_frag::ldmatrix4(a, &tile[buf][a_row][kk * 16 + a_col]);
                    qmm_frag::mma(acc, a, b[0], b[1]);
                }
            }
        }
        __syncthreads();
    }
    if (warp >= MMA_WARPS) return;
    const int e = e0 + we * 8 + 2 * t;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = m0 + wm * 16 + g + 8 * h;
        if (r >= M) continue;
        if (e < E) OUT[static_cast<long long>(r) * E + e] = acc[2 * h];
        if (e + 1 < E) OUT[static_cast<long long>(r) * E + e + 1] = acc[2 * h + 1];
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_route_logits_m32(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                      const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                      int M, int D, int E) {
    route_logits_mid<32, 16, 512, 4>(X, x_ld, W, OUT, M, D, E);
}

extern "C" __global__ void __launch_bounds__(256) tf_route_logits_m64(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                      const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                      int M, int D, int E) {
    route_logits_mid<64, 16, 256, 8>(X, x_ld, W, OUT, M, D, E);
}

// route_logits_slice's waits: chunk c resident once at most `pending` later chunks are in flight (7 counted, then all)
template <int N>
__device__ __forceinline__ void slice_wait(int pending) {
    if constexpr (N == 0) {
        qmm_frag::wait<0>();
    } else {
        if (pending >= N) qmm_frag::wait<N>();
        else slice_wait<N - 1>(pending);
    }
}

// Up to 16 rows: 8 experts and <= 8 input rows a CTA, all its K in flight; warp 0 runs route_logits' chain (its bits)
extern "C" __global__ void __launch_bounds__(128) tf_route_logits_slice(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                       const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                       int M, int D, int E) {
    constexpr int KC = 256, MT = 8, EB = 8, PF = 4;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int LD = D + 8, m0 = blockIdx.x * MT, xr = min(MT, M - m0), chunks = (D + KC - 1) / KC;
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);  // xr input rows, then EB expert rows, LD apart
    __nv_bfloat16* ws = xs + xr * LD;
    const int e0 = blockIdx.y * EB, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    for (int c = 0; c < chunks; ++c) {
        const int k0 = c * KC, kn = min(KC, D - k0) / 8;
        for (int v = threadIdx.x; v < (xr + EB) * kn; v += blockDim.x) {
            const int i = v / kn, k = k0 + 8 * (v % kn);
            const bool x_row = i < xr;
            const int r = x_row ? m0 + i : e0 + i - xr;
            const bool read = x_row || r < E;
            const __nv_bfloat16* src = x_row ? X + static_cast<long long>(r) * x_ld + k : W + static_cast<long long>(read ? r : 0) * D + k;
            qmm_frag::cp16z((x_row ? xs + i * LD : ws + (i - xr) * LD) + k, src, read);
        }
        qmm_frag::commit();
    }
    float acc[4] = {};
    // input rows past M read row xr - 1: their outputs are never stored, and an output row reads only its own input row
    const __nv_bfloat16* arow = xs + min(lane % 16, xr - 1) * LD + (lane / 16) * 8;
    const __nv_bfloat16* brow = ws + (lane % 8) * LD + ((lane / 8) % 2) * 8;
    for (int c = 0; c < chunks; ++c) {
        slice_wait<7>(chunks - 1 - c);
        __syncthreads();
        if (warp != 0) continue;
        const int steps = min(KC, D - c * KC) / 16;
        if (steps == KC / 16) {
#pragma unroll
            for (int k4 = 0; k4 < KC / 16; k4 += PF) {
                uint32_t b[PF][2], a[PF][4];
#pragma unroll
                for (int j = 0; j < PF; ++j) {
                    qmm_frag::ldmatrix2(b[j], brow + c * KC + (k4 + j) * 16);
                    qmm_frag::ldmatrix4(a[j], arow + c * KC + (k4 + j) * 16);
                }
#pragma unroll
                for (int j = 0; j < PF; ++j) qmm_frag::mma(acc, a[j], b[j][0], b[j][1]);
            }
        } else {
            for (int kk = 0; kk < steps; ++kk) {
                uint32_t b[2], a[4];
                qmm_frag::ldmatrix2(b, brow + c * KC + kk * 16);
                qmm_frag::ldmatrix4(a, arow + c * KC + kk * 16);
                qmm_frag::mma(acc, a, b[0], b[1]);
            }
        }
    }
    if (warp != 0) return;
    const int e = e0 + 2 * t;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = g + 8 * h;
        if (r >= xr) continue;
        if (e < E) OUT[static_cast<long long>(m0 + r) * E + e] = acc[2 * h];
        if (e + 1 < E) OUT[static_cast<long long>(m0 + r) * E + e + 1] = acc[2 * h + 1];
    }
}

// A row's TOPK largest of NE logits (lower id on ties), bf16(e^(l_k - l_0) / sum); `shared`: slot TOPK gated by NE.
extern "C" __global__ void __launch_bounds__(NT) tf_route_topk(const float* L, int NL, int NE, int TOPK,
                                                               int* PICK, float* WTS, int SLOTS,
                                                               int shared) { flashnext_pdl::enter();
    __shared__ float sv[2][NT / 32];
    __shared__ int si[2][NT / 32];
    const int r = blockIdx.x;
    const float* row = L + static_cast<long long>(r) * NL;
    float v[MOST];
#pragma unroll
    for (int j = 0; j < MOST; ++j) {
        const int i = threadIdx.x + j * NT;
        v[j] = i < NE ? row[i] : -INFINITY;
    }
    __shared__ float exs[most_picks];
    float top = 0.0f, mv = 0.0f;
    int pick = 0;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = NE;  // padded sentinel: the first padded slot wins every tie anyway; NE == 1024 rows still resolve to it
#pragma unroll
        for (int j = 0; j < MOST; ++j) {
            const int i = threadIdx.x + j * NT;
            if (v[j] > bv || (v[j] == bv && i < bi)) {
                bv = v[j];
                bi = i;
            }
        }
        block_best(bv, bi, sv, si, k & 1);
        if (k == 0) top = bv;
#pragma unroll
        for (int j = 0; j < MOST; ++j)
            if (threadIdx.x + j * NT == bi) v[j] = -INFINITY;
        if (threadIdx.x == k) {
            mv = bv;
            pick = bi;
        }
    }
    // the picks' exponentials after the selection (off its chain), summed in pick order as before
    const float mine = tf_exp(__fsub_rn(mv, top));
    if (threadIdx.x < TOPK) exs[threadIdx.x] = mine;
    __syncthreads();
    if (threadIdx.x < TOPK) {
        float total = 0.0f;
        for (int k = 0; k < TOPK; ++k) total = __fadd_rn(total, exs[k]);
        PICK[static_cast<long long>(r) * SLOTS + threadIdx.x] = pick;
        WTS[static_cast<long long>(r) * SLOTS + threadIdx.x] = rbf(__fdiv_rn(mine, total));
    }
    if (shared && threadIdx.x == 0) {
        PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
        WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(row[NE])));
    }
}

// Warp-per-row top-k on integer order keys (4 rows/CTA, NE <= 512, TOPK <= 32), matching tf_route_topk bits.
extern "C" __global__ void __launch_bounds__(NT) tf_route_topk_warp(const float* __restrict__ L, int NL, int NE, int TOPK,
                                                                    int* __restrict__ PICK, float* __restrict__ WTS, int SLOTS,
                                                                    int shared, int M) {
    constexpr int WV = 16;
    const int r = blockIdx.x * (NT / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= M) return;  // (warp-uniform)
    const float* row = L + static_cast<long long>(r) * NL;
    bool exceptional = false;
    unsigned kv[WV];  // 0: no expert or taken (below every float's key)
#pragma unroll
    for (int j = 0; j < WV; ++j) {
        const int i = lane + 32 * j;
        const float v = i < NE ? row[i] : 0.0f;
        exceptional |= i < NE && topk_nonfinite(v);
        kv[j] = i < NE ? order_key(v) : 0u;
    }
    float top = 0.0f, mv = 0.0f;
    int pick = 0;
    if (__any_sync(0xffffffffu, exceptional)) {
        topk_exceptional(row, NE, TOPK, lane, top, mv, pick);
    } else {
        for (int k = 0; k < TOPK; ++k) {
            unsigned bk = 0u;
            int bj = 0;
#pragma unroll
            for (int j = 0; j < WV; ++j)  // ascending ids: the first of equal keys stays
                if (kv[j] > bk) {
                    bk = kv[j];
                    bj = j;
                }
            const int bi = bk != 0u ? lane + 32 * bj : 0x7fffffff;
            // the warp's largest key, the lower id on ties (block_best's rule within a warp)
            const unsigned most = __reduce_max_sync(0xffffffffu, bk);
            const int wi = static_cast<int>(__reduce_min_sync(0xffffffffu, bk == most ? static_cast<unsigned>(bi) : 0xffffffffu));
            const float bv = __uint_as_float((most & 0x80000000u) ? (most & 0x7fffffffu) : ~most);  // the key's float
            if (k == 0) top = bv;
#pragma unroll
            for (int j = 0; j < WV; ++j)
                if (lane + 32 * j == wi) kv[j] = 0u;
            if (lane == k) {
                mv = bv;
                pick = wi;
            }
        }
    }
    // the picks' exponentials after the selection, summed in pick order as tf_route_topk's
    const float mine = tf_exp(__fsub_rn(mv, top));
    float total = 0.0f;
    for (int k = 0; k < TOPK; ++k) total = __fadd_rn(total, __shfl_sync(0xffffffffu, mine, k));
    if (lane < TOPK) {
        PICK[static_cast<long long>(r) * SLOTS + lane] = pick;
        WTS[static_cast<long long>(r) * SLOTS + lane] = rbf(__fdiv_rn(mine, total));
    }
    if (shared && lane == 0) {
        PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
        WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(row[NE])));
    }
}

namespace tf_route {

// 32-lane descending bitonic sort on packed (order_key << 32 | ~expert_id): larger key, lower id on ties.
__device__ __forceinline__ void bitonic_sort32_desc(uint64_t& v, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = (lane & k) != 0;
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, v, j);
            const bool take_max = (((lane & j) == 0) != asc);
            v = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
}

// Warp-per-row top-k + optional strided EP remap via bitonic pruning (exact 10-round tie fallback).
__device__ __forceinline__ void topk_warp_fused(const float* row, int NE, int TOPK, int* PICK, float* WTS,
                                                int* PICK_EP, int ep_first, int ep_stride, int ep_local,
                                                int SLOTS, int shared, int r, uint64_t* sc) {
    constexpr int WV = 16;
    const int lane = threadIdx.x & 31;
    bool exceptional = false;
    unsigned kv[WV];
    unsigned lmax = 0u;
#pragma unroll
    for (int j = 0; j < WV; ++j) {
        const int i = lane + 32 * j;
        const float v = i < NE ? __ldcg(row + i) : 0.0f;
        exceptional |= i < NE && topk_nonfinite(v);
        const unsigned k = i < NE ? order_key(v) : 0u;
        kv[j] = k;
        if (k > lmax) lmax = k;
    }
    float top = 0.0f, mv = 0.0f;
    int pick = 0;
    if (__any_sync(0xffffffffu, exceptional)) {
        topk_exceptional(row, NE, TOPK, lane, top, mv, pick);
    } else {
        unsigned sm = lmax;
#pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            const bool asc = (lane & k) != 0;
#pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                const unsigned o = __shfl_xor_sync(0xffffffffu, sm, j);
                const bool take_max = (((lane & j) == 0) != asc);
                sm = take_max ? (sm > o ? sm : o) : (sm < o ? sm : o);
            }
        }
        // K-th of 32 disjoint lane maxima <= global K-th key; keeping >= thresh (with >32 fallback) never prunes top-K.
        const unsigned thresh = __shfl_sync(0xffffffffu, sm, TOPK - 1);
        int total_cands = 0;
        bool overflow = false;
#pragma unroll
        for (int j = 0; j < WV; ++j) {
            const bool hit = (kv[j] >= thresh) && (kv[j] != 0u);
            const unsigned mask = __ballot_sync(0xffffffffu, hit);
            if (mask) {
                const int cnt = __popc(mask);
                if (total_cands + cnt > 32) {
                    overflow = true;
                    break;
                }
                if (hit) {
                    const int pos = total_cands + __popc(mask & ((1u << lane) - 1u));
                    sc[pos] = (static_cast<uint64_t>(kv[j]) << 32) | static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(lane + 32 * j));
                }
                total_cands += cnt;
            }
        }
        if (!overflow && total_cands >= TOPK) {
            __syncwarp();
            // total_cands is warp-uniform; lanes >= total_cands take 0ull (below every non-NaN key) without reading sc.
            uint64_t v = (lane < total_cands) ? sc[lane] : 0ull;
            bitonic_sort32_desc(v, lane);
            const unsigned key = static_cast<unsigned>(v >> 32);
            const float bv = __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
            top = __shfl_sync(0xffffffffu, bv, 0);
            mv = bv;
            pick = static_cast<int>(0xffffffffu - static_cast<uint32_t>(v));
        } else {
            for (int k = 0; k < TOPK; ++k) {
                unsigned bk = 0u;
                int bj = 0;
#pragma unroll
                for (int j = 0; j < WV; ++j)
                    if (kv[j] > bk) {
                        bk = kv[j];
                        bj = j;
                    }
                const int bi = bk != 0u ? lane + 32 * bj : 0x7fffffff;
                const unsigned most = __reduce_max_sync(0xffffffffu, bk);
                const int wi = static_cast<int>(__reduce_min_sync(0xffffffffu, bk == most ? static_cast<unsigned>(bi) : 0xffffffffu));
                const float bv = __uint_as_float((most & 0x80000000u) ? (most & 0x7fffffffu) : ~most);
                if (k == 0) top = bv;
#pragma unroll
                for (int j = 0; j < WV; ++j)
                    if (lane + 32 * j == wi) kv[j] = 0u;
                if (lane == k) {
                    mv = bv;
                    pick = wi;
                }
            }
        }
    }
    const float mine = tf_exp(__fsub_rn(mv, top));
    float total = 0.0f;
    for (int k = 0; k < TOPK; ++k) total = __fadd_rn(total, __shfl_sync(0xffffffffu, mine, k));
    if (lane < TOPK) {
        PICK[static_cast<long long>(r) * SLOTS + lane] = pick;
        WTS[static_cast<long long>(r) * SLOTS + lane] = rbf(__fdiv_rn(mine, total));
        if (PICK_EP) {
            const int d = pick - ep_first;
            PICK_EP[static_cast<long long>(r) * SLOTS + lane] = (d >= 0 && d % ep_stride == 0 && d / ep_stride < ep_local) ? d / ep_stride : ep_local;
        }
    }
    if (shared && lane == 0) {
        PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
        WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(__ldcg(row + NE))));
        if (PICK_EP) PICK_EP[static_cast<long long>(r) * SLOTS + TOPK] = ep_local;
    }
}

}  // namespace tf_route

// Decode router logits + softmax top-k + optional strided EP remap in one launch (M <= 16, NE <= 512, TOPK <= 32).
extern "C" __global__ void __launch_bounds__(256) tf_route_fused_decode(
    const __nv_bfloat16* __restrict__ X, int x_ld, const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
    int M, int D, int E, int NE, int TOPK, int* __restrict__ PICK, float* __restrict__ WTS, int SLOTS, int shared,
    int* __restrict__ PICK_EP, int ep_first, int ep_stride, int ep_local, unsigned* __restrict__ ARRIVE) {
    constexpr int KC = 512, MT = 8, EB = 8, PF = 4, NW = 8, NT = NW * 32;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int LD = D + 8, m0 = blockIdx.x * MT, xr = min(MT, M - m0), chunks = (D + KC - 1) / KC;
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* ws = xs + xr * LD;
    const int e0 = blockIdx.y * EB, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    for (int c = 0; c < chunks; ++c) {
        const int k0 = c * KC, kn = min(KC, D - k0) / 8;
        for (int v = threadIdx.x; v < (xr + EB) * kn; v += NT) {
            const int i = v / kn, k = k0 + 8 * (v % kn);
            const bool x_row = i < xr;
            const int r = x_row ? m0 + i : e0 + i - xr;
            const bool read = x_row || r < E;
            const __nv_bfloat16* src = x_row ? X + static_cast<long long>(r) * x_ld + k : W + static_cast<long long>(read ? r : 0) * D + k;
            qmm_frag::cp16z((x_row ? xs + i * LD : ws + (i - xr) * LD) + k, src, read);
        }
        qmm_frag::commit();
    }
    float acc[4] = {};
    const __nv_bfloat16* arow = xs + min(lane % 16, xr - 1) * LD + (lane / 16) * 8;
    const __nv_bfloat16* brow = ws + (lane % 8) * LD + ((lane / 8) % 2) * 8;
    for (int c = 0; c < chunks; ++c) {
        slice_wait<7>(chunks - 1 - c);
        __syncthreads();
        if (warp != 0) continue;
        const int steps = min(KC, D - c * KC) / 16;
        if (steps == KC / 16) {
#pragma unroll
            for (int k4 = 0; k4 < KC / 16; k4 += PF) {
                uint32_t b[PF][2], a[PF][4];
#pragma unroll
                for (int j = 0; j < PF; ++j) {
                    qmm_frag::ldmatrix2(b[j], brow + c * KC + (k4 + j) * 16);
                    qmm_frag::ldmatrix4(a[j], arow + c * KC + (k4 + j) * 16);
                }
#pragma unroll
                for (int j = 0; j < PF; ++j) qmm_frag::mma(acc, a[j], b[j][0], b[j][1]);
            }
        } else {
            for (int kk = 0; kk < steps; ++kk) {
                uint32_t b[2], a[4];
                qmm_frag::ldmatrix2(b, brow + c * KC + kk * 16);
                qmm_frag::ldmatrix4(a, arow + c * KC + kk * 16);
                qmm_frag::mma(acc, a, b[0], b[1]);
            }
        }
    }
    if (warp == 0) {
        const int e = e0 + 2 * t;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = g + 8 * h;
            if (r >= xr) continue;
            if (e < E) OUT[static_cast<long long>(m0 + r) * E + e] = acc[2 * h];
            if (e + 1 < E) OUT[static_cast<long long>(m0 + r) * E + e + 1] = acc[2 * h + 1];
        }
        __threadfence();  // Release-order all 32 warp-0 threads' OUT stores before ARRIVE atomicAdd.
    }
    __shared__ unsigned last;
    qmm_frag::wait<0>();  // Drain all warps' cp.async transfers before reusing smem_raw as top-k scratch.
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = (atomicAdd(ARRIVE + blockIdx.x * 32, 1u) == gridDim.y - 1u) ? 1u : 0u;
        if (last) {
            __threadfence();
            ARRIVE[blockIdx.x * 32] = 0u;
            __threadfence();
        }
    }
    __syncthreads();
    if (!last) return;
    __threadfence();  // Acquire-order all prior CTAs' warp-0 OUT writes before any warp reads OUT.
    __syncthreads();
    uint64_t* sc = reinterpret_cast<uint64_t*>(smem_raw) + warp * 32;
    if (warp < xr)
        topk_warp_fused(OUT + static_cast<long long>(m0 + warp) * E, NE, TOPK, PICK, WTS, PICK_EP, ep_first, ep_stride, ep_local, SLOTS, shared, m0 + warp, sc);
}

// Warp-per-row softmax top-k with optional fused strided EP pick remap (4 rows/CTA, NE <= 512, TOPK <= 32).
extern "C" __global__ void __launch_bounds__(NT) tf_route_topk_warp_ep(
    const float* __restrict__ L, int NL, int NE, int TOPK, int* __restrict__ PICK, float* __restrict__ WTS, int SLOTS,
    int shared, int M, int* __restrict__ PICK_EP, int ep_first, int ep_stride, int ep_local) {
    const int r = blockIdx.x * (NT / 32) + (threadIdx.x >> 5);
    if (r >= M) return;
    __shared__ uint64_t sc[(NT / 32) * 32];
    tf_route::topk_warp_fused(L + static_cast<long long>(r) * NL, NE, TOPK, PICK, WTS, PICK_EP, ep_first, ep_stride,
                              ep_local, SLOTS, shared, r, sc + (threadIdx.x >> 5) * 32);
}

#include "route_fused_v2.cuh"
#include "route_sm121a.cuh"
