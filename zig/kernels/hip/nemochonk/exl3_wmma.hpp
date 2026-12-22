#pragma once

// NemoChonk's linears for prompt rows on gfx12's matrix cores. EXL3: a tile decoded once for a slab of 128 rows,
// on the plan of exl3_rows.hip (mm_rows.hpp) of the qwen4 HIP work, 4 column groups x 2 waves interleaved over K.
// Plain fp16: a wave a 16 x 16 output tile.

#include "common/arch.hpp"
#include "exl3/exl3_core.hpp"

namespace {

typedef _Float16 w_f16x8 __attribute__((ext_vector_type(8)));
typedef float w_f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t w_u32x4 __attribute__((ext_vector_type(4)));

constexpr int kWmmaWaves = 8;
constexpr int kWmmaTiles = 8;  // 16-row tiles a workgroup: 4 are faster up to 64 rows, 8 from 128 rows
constexpr int kGroupedTiles = 4;  // an expert's rows: 4 are the fastest from 5 to 256 rows

#if TF_DEVICE_WMMA_GFX12
// A workgroup barrier that orders LDS alone, so the weight loads in flight stay in flight.
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Lane l's 8 weights of the tile at `tw` (column l % 16, k rows 8 (l / 16) + 0..7): gfx12's B fragment. Even K2.
template <int K2>
__device__ __forceinline__ w_f16x8 decode_frag(const uint32_t* tw, int s0) {
    constexpr int TW = 4 * K2, RING = 128 * K2, D = stream_end<K2>(1) - stream_end<K2>(0);
    static_assert(K2 % 2 == 0, "a lane's four windows are 4 K2 bits apart at even widths only");
    w_u32x4 own;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        int s = s0 + 4 * K2 * q;
        if (s >= RING) s -= RING;
        const int o = s & 31, hi = s >> 5;
        const int next = hi + 1 == TW ? 0 : hi + 1;
        const uint32_t u = __builtin_amdgcn_alignbit(tw[hi], tw[o ? next : hi], (32 - o) & 31);
        own[q] = decode_pair<D>(u);
    }
    return __builtin_bit_cast(w_f16x8, own);
}

// The 16-byte pieces of a slab's rows x a K chunk of xh that one thread carries from the device to LDS: 4, each a
// named member so that they stay in registers.
struct XPieces {
    uint4 p0, p1, p2, p3;
};

__device__ __forceinline__ uint4 x_piece(const __half* xh, int M, int K, int k, int per_row, int i) {
    const int idx = threadIdx.x + i * 256, r = idx / per_row, c8 = idx % per_row;
    return *gl(reinterpret_cast<const uint4*>(xh + (long long)(r < M ? r : 0) * K + k + 8 * c8));
}

__device__ __forceinline__ void x_load(XPieces& v, const __half* xh, int M, int K, int k, int per_row) {
    v.p0 = x_piece(xh, M, K, k, per_row, 0);
    v.p1 = x_piece(xh, M, K, k, per_row, 1);
    v.p2 = x_piece(xh, M, K, k, per_row, 2);
    v.p3 = x_piece(xh, M, K, k, per_row, 3);
}

__device__ __forceinline__ void x_put(uint4 u, _Float16* xs, int M, int per_row, int ldx, int i) {
    const int idx = threadIdx.x + i * 256, r = idx / per_row, c8 = idx % per_row;
    if (r < M) *reinterpret_cast<uint4*>(xs + r * ldx + 8 * c8) = u;
}

__device__ __forceinline__ void x_store(const XPieces& v, _Float16* xs, int M, int per_row, int ldx) {
    x_put(v.p0, xs, M, per_row, ldx, 0);
    x_put(v.p1, xs, M, per_row, ldx, 1);
    x_put(v.p2, xs, M, per_row, ldx, 2);
    x_put(v.p3, xs, M, per_row, ldx, 3);
}
#endif

// part [slices, M, N] fp32 = the raw sums of xh [M, K] @ W over each K slice: grid (N / 128, row slabs, K slices),
// 256 threads. tf_nc_finish_split sums the slices and rotates. A K slice is whole 128-wide blocks.
template <int K2>
__device__ __forceinline__ void linear_wmma_body(const __half* xh_, const uint32_t* T, long long stride_k,
                                                 long long stride_nb, float* part, int M_all, int K, int N) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2, WN = 4, WK = kWmmaWaves / WN, NT = 8 / WN, W = NT * TW, MT = kWmmaTiles;
    constexpr int KC = 512 / MT, LDX = KC + 8, D = KC / 16 / WK;
    static_assert(W <= 128 && W % 4 == 0 && MT * 16 * KC / 8 == 4 * 256, "wmma linear tiles a wave, 4 pieces a thread");
    const int nb = blockIdx.x, row0 = blockIdx.y * 16 * MT, split = blockIdx.z;
    const int M = min(M_all - row0, 16 * MT);
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, wn = wave / WK, wk = wave % WK;
    const int kslice = K / (int)gridDim.z, k0 = split * kslice;
    const int mine = (kslice >> 4) / WK;
    const __half* xh = xh_ + (long long)row0 * K;

    __shared__ union {
        __attribute__((aligned(16))) _Float16 xs[MT * 16 * LDX];
        __attribute__((aligned(16))) float red[WK][16][128];
    } sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[kWmmaWaves][128];

    const int m = lane & 15, h = lane >> 4;
    const int s0 = (stream_end<K2>(32 * (m & 7) + 4 * (m >> 3) + 2 * h) - 16 + 128 * K2) % (128 * K2);
    const uint32_t* strip = T + (long long)nb * stride_nb + (long long)((k0 >> 4) + wk) * stride_k + (long long)wn * W;
    int xrow[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) xrow[mt] = (mt * 16 + m < M) ? (mt * 16 + m) * LDX : 0;
    const int fetch_off = (4 * lane < W) ? (4 * lane) : 0;
    w_f32x8 acc[MT][NT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[mt][t] = w_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto fetch = [&](int jj) -> w_u32x4 {
        const uint32_t* at = strip + (long long)(jj < mine ? jj : mine - 1) * WK * stride_k + fetch_off;
        return __builtin_nontemporal_load(gl(reinterpret_cast<const w_u32x4*>(at)));
    };
    w_u32x4 pf[D];
#pragma unroll
    for (int p = 0; p < D; ++p) pf[p] = fetch(p);
    XPieces stage;
    x_load(stage, xh, M, K, k0, KC / 8);
    // a chunk of KC columns of the slab's xh in LDS at a time, the next one loaded while this one multiplies
    for (int c0 = 0; c0 < mine; c0 += D) {
        lds_barrier();
        x_store(stage, sm.xs, M, KC / 8, LDX);
        if (c0 + D < mine) x_load(stage, xh, M, K, k0 + ((c0 + D) * WK << 4), KC / 8);
        lds_barrier();
#pragma unroll
        for (int p = 0; p < D; ++p) {
            __builtin_amdgcn_wave_barrier();
            *reinterpret_cast<w_u32x4*>(&ws[wave][4 * lane]) = pf[p];
            pf[p] = fetch(c0 + p + D);
            __builtin_amdgcn_wave_barrier();
            const int kx = ((p * WK + wk) << 4) + 8 * h;
            w_f16x8 b[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) b[t] = decode_frag<K2>(&ws[wave][t * TW], s0);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const w_f16x8 xa = *reinterpret_cast<const w_f16x8*>(&sm.xs[xrow[mt] + kx]);
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    acc[mt][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b[t], acc[mt][t]);
            }
        }
    }

    // a 16-row tile at a time: the two K waves' sums meet in LDS, then a wave stores two rows' 128 columns
    const int col = nb * 128 + 4 * lane;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16;
        if (r0 >= M) break;
        lds_barrier();
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (r0 + 8 * h + i < M) sm.red[wk][8 * h + i][(wn * NT + t) * 16 + m] = acc[mt][t][i];
        lds_barrier();
        for (int r = wave; r < 16 && r0 + r < M; r += kWmmaWaves) {
            const float4 u0 = *reinterpret_cast<const float4*>(&sm.red[0][r][4 * lane]);
            const float4 u1 = *reinterpret_cast<const float4*>(&sm.red[1][r][4 * lane]);
            float* dst = part + ((long long)split * M_all + row0 + r0 + r) * N + col;
            *reinterpret_cast<float4*>(dst) = make_float4(u0.x + u1.x, u0.y + u1.y, u0.z + u1.z, u0.w + u1.w);
        }
    }
#else
    (void)xh_, (void)T, (void)stride_k, (void)stride_nb, (void)part, (void)M_all, (void)K, (void)N;
    __builtin_trap();
#endif
}

#if TF_DEVICE_WMMA_GFX12
// 8 consecutive activations at `p` as fp16: fp16 as stored, bf16 rounded to fp16 (exact but past fp16's range).
__device__ __forceinline__ w_f16x8 x_frag(const uint16_t* p, int x_kind) {
    const uint4 u = *gl(reinterpret_cast<const uint4*>(p));
    if (x_kind == 1) return __builtin_bit_cast(w_f16x8, u);
    const uint32_t q[4] = {u.x, u.y, u.z, u.w};
    w_f16x8 v;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = static_cast<_Float16>(__uint_as_float(q[i] << 16));
        v[2 * i + 1] = static_cast<_Float16>(__uint_as_float(q[i] & 0xffff0000u));
    }
    return v;
}
#endif

}  // namespace

// y [M, n] = x [M, k] (fp16 or bf16) . w [n, k] (fp16) for prompt rows on gfx12's matrix cores, k % 16 == 0: a wave
// a (16 rows, 16 columns) tile, its fragments read from the device as stored; fp32 sums.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_plain_wmma(const void* x_, int x_kind, const __half* w_, void* y, int y_kind, int M, int n, int k) {
#if TF_DEVICE_WMMA_GFX12
    const int lane = threadIdx.x & 31, m = lane & 15, h = lane >> 4;
    const int c0 = (blockIdx.x * kWmmaWaves + (threadIdx.x >> 5)) * 16, r0 = blockIdx.y * 16;
    if (c0 >= n) return;
    // a row or a column past the end reads the last one: its sums are not stored
    const uint16_t* xr = static_cast<const uint16_t*>(x_) + (long long)min(r0 + m, M - 1) * k + 8 * h;
    const uint16_t* wr = reinterpret_cast<const uint16_t*>(w_) + (long long)min(c0 + m, n - 1) * k + 8 * h;
    w_f32x8 acc = w_f32x8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int kk = 0; kk < k; kk += 16) {
        const w_f16x8 b = __builtin_bit_cast(w_f16x8, *gl(reinterpret_cast<const uint4*>(wr + kk)));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(x_frag(xr + kk, x_kind), b, acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = r0 + 8 * h + i;
        if (r < M && c0 + m < n) store(y, y_kind, (long long)r * n + c0 + m, acc[i]);
    }
#else
    (void)x_, (void)x_kind, (void)w_, (void)y, (void)y_kind, (void)M, (void)n, (void)k;
    __builtin_trap();
#endif
}

#define TF_NC_LINEAR_WMMA(K2_)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256)                                                                  \
    tf_nc_linear_wmma_k##K2_(const __half* xh, const uint32_t* T, long long stride_k, long long stride_nb,             \
                             float* part, int M, int K, int N) {                                                       \
        linear_wmma_body<K2_>(xh, T, stride_k, stride_nb, part, M, K, N);                                              \
    }
TF_NC_LINEAR_WMMA(10)
TF_NC_LINEAR_WMMA(14)
#undef TF_NC_LINEAR_WMMA
