// Adapted from hackenschere's Spark kernel for a native 8-row launch. See THIRD_PARTY_NOTICES.md.

// Eight warps share one unpack of each 64-key tile. Each warp keeps its own cutoff and candidates.

// Two Sparks, four settings and eight starts: search alone improved cold input 7.88% at roughly 96K tokens.

// Only the first 512 keys per split survive. Their order can differ, so compare sorted keys including score bits.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace dsv41_stream_search {

constexpr int H = 32, D = 128, BP = 64, KB = D + 4, SPLIT = 16384, K = 512, CAP = 1024, PSH = 7, RATIO = 2;
constexpr int RB = 8, NB = 2;                                    // rows a program; key blocks of 8 an unrolled step
constexpr int64_t NONE = INT64_MIN;

struct Args {
    const uint16_t* q;       // [R, H, D] bf16
    const float* w;          // [R, ws] fp32
    long long ws;
    const uint8_t* ik;       // key rows: D e4m3 bytes, fp32 scale
    const int* pos;          // [1] the first row's position
    const int* pt;           // page table: 2^PSH keys a page
    int64_t* buf;            // [R, ns, CAP]: the first K are the split's best (score order bits << 32 | ~position), NONE-padded
    int R, ns;
};

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// step s takes the k pairs klo(s, t), khi(s, t): the order of the Triton dot, which decides the last bit of a sum
__device__ __forceinline__ constexpr int klo(int s, int t) { return 32 * (s >> 1) + 4 * t + 2 * (s & 1); }
__device__ __forceinline__ constexpr int khi(int s, int t) { return klo(s, t) + 16; }

__device__ __forceinline__ int64_t key_of(float s, int pos) {
    int b = __float_as_int(s);
    if (s == 0.f) b = 0;
    if (s != s) b = 0x7fc00000;
    if (b < 0) b ^= 0x7fffffff;
    return static_cast<int64_t>((static_cast<uint64_t>(static_cast<uint32_t>(b)) << 32) | static_cast<uint32_t>(pos ^ 0x7fffffff));
}
__device__ __forceinline__ int sum32(int v) {
    int o;
    asm("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(o) : "r"(v));
    return o;
}

// Compact this warp’s K best keys to the front and return the new cutoff. Positions break score ties.
__device__ __noinline__ int64_t keep_best(int64_t* l, int n, int lane) {
    constexpr int M = CAP / 32;
    int64_t e[M];
#pragma unroll
    for (int i = 0; i < M; ++i) e[i] = i * 32 + lane < n ? __ldcg(reinterpret_cast<const long long*>(l) + i * 32 + lane) : NONE;
    int64_t lo = NONE, hi = INT64_MAX;                           // count(> lo) >= K > count(> hi): the K-th is in (lo, hi]
    unsigned rng = 0x9e3779b9u;
    int64_t kth;
    for (;;) {
        // a pivot from the open range: the first lane (from a turning start) that has one gives its middle candidate
        int64_t mine = NONE;
        int have = 0;
#pragma unroll
        for (int i = 0; i < M; ++i) if (e[i] > lo && e[i] < hi) { mine = have == 0 || ((rng >> (i & 31)) & 1) ? e[i] : mine; have = 1; }
        const unsigned m = __ballot_sync(0xffffffffu, have);
        if (!m) { kth = hi; break; }
        const int rot = rng & 31;
        const unsigned mr = (m >> rot) | (rot ? m << (32 - rot) : 0);
        const int src = (__ffs(mr) - 1 + rot) & 31;
        rng = rng * 1664525u + 1013904223u;
        const uint32_t ph = __shfl_sync(0xffffffffu, static_cast<uint32_t>(static_cast<uint64_t>(mine) >> 32), src);
        const uint32_t pl = __shfl_sync(0xffffffffu, static_cast<uint32_t>(mine), src);
        const int64_t p = static_cast<int64_t>((static_cast<uint64_t>(ph) << 32) | pl);
        int c = 0;
#pragma unroll
        for (int i = 0; i < M; ++i) c += e[i] >= p;
        c = sum32(c);
        if (c == K) { kth = p; break; }
        if (c > K) lo = p; else hi = p;                          // p is not among the best K's end / is one of the best K
    }
    int at = 0;
#pragma unroll
    for (int i = 0; i < M; ++i) {
        const unsigned m = __ballot_sync(0xffffffffu, e[i] >= kth);
        if ((m >> lane) & 1) l[at + __popc(m & ((1u << lane) - 1))] = e[i];
        at += __popc(m);
    }
    __syncwarp();
    return kth;
}

__device__ __forceinline__ void search(const Args& a) {
    __shared__ __align__(16) uint32_t tile[BP * (D / 2)];
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3, r = blockIdx.x * RB + (tid >> 5);
    const bool live = r < a.R;
    const int row = live ? r : 0, first = blockIdx.y * SPLIT;
    const int p0 = __ldg(a.pos);
    const int lim = live ? min((p0 + r + 1) / RATIO, first + SPLIT) : 0;                                       // this row's keys end
    const int top = min((p0 + min(static_cast<int>(blockIdx.x) * RB + RB, a.R)) / RATIO, first + SPLIT);
    uint32_t qa[8][2][4];                                        // [k step][heads 0-15 / 16-31]: the A fragments
    {
        const uint16_t* Q = a.q + static_cast<size_t>(row) * H * D;
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                qa[s][i][0] = *reinterpret_cast<const uint32_t*>(Q + (i * 16 + g) * D + klo(s, t));
                qa[s][i][1] = *reinterpret_cast<const uint32_t*>(Q + (i * 16 + g + 8) * D + klo(s, t));
                qa[s][i][2] = *reinterpret_cast<const uint32_t*>(Q + (i * 16 + g) * D + khi(s, t));
                qa[s][i][3] = *reinterpret_cast<const uint32_t*>(Q + (i * 16 + g + 8) * D + khi(s, t));
            }
    }
    float wv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wv[i] = __fmul_rn(a.w[static_cast<size_t>(row) * a.ws + g + 8 * i], 0.17677669227123260498f);
    int64_t* list = a.buf + (static_cast<size_t>(row) * a.ns + blockIdx.y) * CAP;
    int n = 0;
    int64_t thr = NONE;
    constexpr int U = BP / RB;                                   // 4-byte key words a thread and tile
    uint32_t raw[U];
    float scl[U];
    auto fetch = [&](int base) {                                 // the tile's words and scales, in flight
        if (base >= top) return;
        const int page = __ldg(a.pt + (base >> PSH));
        const uint8_t* rows = a.ik + (static_cast<size_t>(page) * (1 << PSH) + (base & ((1 << PSH) - 1))) * KB;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int x = tid + u * RB * 32, key = x >> 5, d = x & 31;
            const bool ok = base + key < top;
            const uint8_t* k = rows + (ok ? static_cast<size_t>(key) * KB : 0);
            raw[u] = *reinterpret_cast<const uint32_t*>(k + d * 4);
            scl[u] = ok ? *reinterpret_cast<const float*>(k + D) : 0.f;
        }
    };
    fetch(first);
    for (int base = first; base < top; base += BP) {
        __syncthreads();                                         // the last tile is read
#pragma unroll
        for (int u = 0; u < U; ++u) {                            // 4 bytes -> 4 bf16
            const int x = tid + u * RB * 32, key = x >> 5, d = x & 31;
            uint32_t h0, h1;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(static_cast<unsigned short>(raw[u])));
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(static_cast<unsigned short>(raw[u] >> 16)));
            const __half2 f0 = *reinterpret_cast<const __half2*>(&h0), f1 = *reinterpret_cast<const __half2*>(&h1);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(__fmul_rn(__low2float(f0), scl[u]), __fmul_rn(__high2float(f0), scl[u]));
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(__fmul_rn(__low2float(f1), scl[u]), __fmul_rn(__high2float(f1), scl[u]));
            const int sw = (key & 7) << 2;                       // conflict-free: the readers of a row are 4 words apart
            *reinterpret_cast<uint2*>(tile + key * 64 + ((2 * d) ^ sw)) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
        }
        fetch(base + BP);
        __syncthreads();
        if (!live || base >= lim) continue;
        float ps[BP / 8][2][2];                                  // [key block][column of the lane][16 heads]
#pragma unroll
        for (int jb = 0; jb < BP / 8; jb += NB) {
            float c[NB][2][4] = {};
#pragma unroll
            for (int s = 0; s < 8; ++s)
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    const int key = 8 * (jb + j) + g, sw = (key & 7) << 2;
                    const uint32_t* T = tile + key * 64;
                    const uint32_t b0 = T[(klo(s, t) >> 1) ^ sw], b1 = T[(khi(s, t) >> 1) ^ sw];
                    mma(c[j][0], qa[s][0], b0, b1);
                    mma(c[j][1], qa[s][1], b0, b1);
                }
            constexpr float S = 0.08838834613561630249f;
#pragma unroll
            for (int j = 0; j < NB; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float lo = fmaxf(0.f, __fmul_rn(c[j][i][e], S)), hi = fmaxf(0.f, __fmul_rn(c[j][i][e + 2], S));
                        ps[jb + j][e][i] = __fmaf_rn(wv[2 * i], lo, __fmul_rn(wv[2 * i + 1], hi));
                    }
        }
        // Halve the live blocks after each XOR. Lane group g keeps block g in Triton reduction order.
        float sc2[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float tot[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float v4[4], v2[2];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float keep = (g & 4) ? ps[j + 4][e][i] : ps[j][e][i], give = (g & 4) ? ps[j][e][i] : ps[j + 4][e][i];
                    v4[j] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, give, 16));
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float keep = (g & 2) ? v4[j + 2] : v4[j], give = (g & 2) ? v4[j] : v4[j + 2];
                    v2[j] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, give, 8));
                }
                tot[i] = __fadd_rn((g & 1) ? v2[1] : v2[0], __shfl_xor_sync(0xffffffffu, (g & 1) ? v2[0] : v2[1], 4));
            }
            sc2[e] = __fadd_rn(tot[0], tot[1]);
        }
        const float s0 = sc2[0], s1 = sc2[1];
        const int k0 = base + 8 * g + 2 * t;
        const int64_t e0 = key_of(s0, k0), e1 = key_of(s1, k0 + 1);
        const unsigned m0 = __ballot_sync(0xffffffffu, k0 < lim && e0 > thr), m1 = __ballot_sync(0xffffffffu, k0 + 1 < lim && e1 > thr);
        if (m0 | m1) {
            const unsigned below = (1u << lane) - 1;
            const int c0 = __popc(m0);
            if ((m0 >> lane) & 1) list[n + __popc(m0 & below)] = e0;
            if ((m1 >> lane) & 1) list[n + c0 + __popc(m1 & below)] = e1;
            n += c0 + __popc(m1);
            if (n > CAP - BP) {
                __syncwarp();
                __threadfence();
                thr = keep_best(list, n, lane);
                __threadfence();
                n = K;
            }
        }
    }
    if (!live) return;
    if (n > K) {
        __syncwarp();
        __threadfence();
        keep_best(list, n, lane);
    } else {
        for (int i = n + lane; i < K; i += 32) list[i] = NONE;
    }
}


extern "C" __global__ void __launch_bounds__(256) tf_dsv41_stream_search(const uint16_t* q, const float* w, int ws,
        const uint8_t* ik, const int* pos, int R, int64_t* buf, int ns, const int* pt) {
    search(Args{q, w, ws, ik, pos, pt, buf, R, ns});
}

}  // namespace dsv41_stream_search
