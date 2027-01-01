// Ours: MLX affine codes on lane_gemv's tiles of their own width (2, 3, 5, 6) or 8 bits, read exactly as bf16.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "affine_codes.cuh"
#include "common/affine_group.cuh"
#include "common/qmm_frag.cuh"

namespace tf_affine8 {

using namespace qmm_frag;
using tf_common::affine_group;

struct Part {
    const uint32_t* w;
    const __nv_bfloat16* scales;
    const __nv_bfloat16* biases;
    void* out;
    int n, npad, sk, tiles;
};

// MLX's unchanged row-major code, scale and bias tables (not the tiled resident copy).
struct RawPart {
    const uint32_t* w;
    const __nv_bfloat16* scales;
    const __nv_bfloat16* biases;
    void* out;
    int n, sk, tiles;
};

// lane_gemv's tile with BITS bits a weight: 16 rows, BN columns, one GS-group a stage (PREDEQ skips xs).
template <int GS, int BN, int STAGES, int BITS = 8, bool PREDEQ = false>
struct Tile {
    static constexpr int THREADS = 128;
    static constexpr int NT = BN / 4 / 8;
    static constexpr int ROW = GS * 2;
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int X = 16 * ROW;
    static constexpr int W = BN * GS * BITS / 8;
    static constexpr int S = BN * 2;
    static constexpr int XS = PREDEQ ? 0 : 16 * 4;
    static constexpr int STAGE = X + W + 2 * S + XS;
    static constexpr int SMEM = STAGES * STAGE;
};

// lane_gemv's gemv_items over 8-bit tiles [tile][group][8][32][GS / 16] or narrow ones [tile][group][4][32][BITS].
template <int GS, int BN, int STAGES, int BITS, bool PREDEQ = false, bool RAW = false, typename Params, typename Map, typename After>
__device__ __forceinline__ void items(const __nv_bfloat16* __restrict__ x, const float* __restrict__ xs, const Params& P, int M, int K,
                                      int ldx, int count, Map map, float (&acc)[Tile<GS, BN, STAGES, BITS, PREDEQ>::NT][4], After after) {
    using T = Tile<GS, BN, STAGES, BITS, PREDEQ>;
    static_assert(BITS == 8 || (GS == 64 && BN == 64 && BITS >= 2 && BITS <= 6), "narrow tiles are 64 by 64, 2 to 6 bits");
    static_assert(!PREDEQ || BITS == 8, "pre-dequantization is instantiated for 8-bit tiles");
    constexpr int NT = T::NT;
    constexpr int KW = GS / 16;  // words a lane a group: one per k16 step
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    const int KG = K / GS;
    constexpr int TILE_BYTES = 64 * GS * BITS / 8;
    constexpr int STAGE_BYTES = T::STAGE + (RAW ? TILE_BYTES : 0);
    auto stage = [&](int s) { return buf + s * STAGE_BYTES; };
    const int rows = min(16, M);
    constexpr int XC = (16 * T::CHUNKS + T::THREADS - 1) / T::THREADS, WC = (T::W / 16 + T::THREADS - 1) / T::THREADS;
    constexpr int SC = (2 * T::S / 16 + T::THREADS - 1) / T::THREADS;
    const __nv_bfloat16* xsrc[XC];
    size_t woff[WC];
    int soff[SC], xdst[XC], wdst[WC], sdst[SC];
    bool xok[XC], wok[WC], sok[SC], sbias[SC];
#pragma unroll
    for (int j = 0; j < XC; ++j) {
        const int c = tid + j * T::THREADS, r = c / T::CHUNKS, ch = c % T::CHUNKS;
        xok[j] = c < 16 * T::CHUNKS && r < rows;
        xsrc[j] = x + static_cast<size_t>(min(r, rows - 1)) * ldx + ch * 8;
        xdst[j] = r * T::ROW + swz<T::CHUNKS>(r, ch) * 16;
    }
#pragma unroll
    for (int j = 0; j < WC; ++j) {
        const int c = tid + j * T::THREADS, t = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
        wok[j] = c < T::W / 16;
        woff[j] = static_cast<size_t>(t) * KG * TILE_BYTES + off * 16;
        wdst[j] = T::X + c * 16;
    }
#pragma unroll
    for (int j = 0; j < SC; ++j) {
        const int c = tid + j * T::THREADS, which = c / (T::S / 16), off = c % (T::S / 16);
        sok[j] = c < 2 * (T::S / 16);
        sbias[j] = which;
        soff[j] = off * 8;
        sdst[j] = T::X + T::W + which * T::S + off * 16;
    }
    const bool xsok = !PREDEQ && tid < rows;
    const float* xssrc = PREDEQ ? nullptr : xs + static_cast<size_t>(min(tid, rows - 1)) * KG;
    auto load_x = [&](int s, int i) {
        const int g = map(i).x;
        unsigned char* p = stage(s);
#pragma unroll
        for (int j = 0; j < XC; ++j)
            if (xok[j]) cp16(p + xdst[j], xsrc[j] + g * GS);
        if constexpr (!PREDEQ) {
            if (xsok) cp4(p + T::X + T::W + 2 * T::S + tid * 4, xssrc + g);
        }
    };
    auto load_w = [&](int s, int i) {
        const int2 at = map(i);
        const int g = at.x, n0 = at.y;
        unsigned char* p = stage(s);
        if constexpr (RAW) {
            static_assert(BITS == 6 || BITS == 8, "raw affine decode serves six and eight bits");
            unsigned char* raw = p + T::STAGE;
            constexpr int RAW_WORDS_PER_ROW = GS * BITS / 32;
            constexpr int RAW_WORDS = TILE_BYTES / 4;
            for (int q = tid; q < RAW_WORDS; q += T::THREADS) {
                const int r = q / RAW_WORDS_PER_ROW, word = q % RAW_WORDS_PER_ROW;
                const int col = n0 + r;
                const size_t row_words = static_cast<size_t>(K) * BITS / 32;
                reinterpret_cast<uint32_t*>(raw)[q] = col < P.n ? P.w[static_cast<size_t>(col) * row_words + static_cast<size_t>(g) * RAW_WORDS_PER_ROW + word] : 0;
            }
            __syncthreads();
            uint32_t* dst = reinterpret_cast<uint32_t*>(p + T::X);
            if constexpr (BITS == 8) {
                for (int q = tid; q < RAW_WORDS; q += T::THREADS) {
                    const int kt = q & 3, lane = (q >> 2) & 31, j = q >> 7;
                    const int row = j * 8 + (lane >> 2), c = lane & 3;
                    const unsigned char* src = raw + row * GS;
                    const int k0 = 16 * kt + 2 * c;
                    dst[q] = static_cast<uint32_t>(src[k0]) | (static_cast<uint32_t>(src[k0 + 1]) << 8) |
                             (static_cast<uint32_t>(src[k0 + 8]) << 16) | (static_cast<uint32_t>(src[k0 + 9]) << 24);
                }
            } else {
                for (int q = tid; q < RAW_WORDS; q += T::THREADS) {
                    const int v = q % BITS, rest = q / BITS, lane = rest & 31, wn = (rest >> 5) & 3;
                    const int c = lane & 3;
                    uint32_t word = 0;
#pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        const int sb = 16 * v + b, code = sb / BITS, j = code >> 3, kt = (code >> 1) & 3, h = code & 1;
                        const int row = (wn * 2 + j) * 8 + (lane >> 2);
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(raw) + row * RAW_WORDS_PER_ROW;
                        const int k0 = 16 * kt + 2 * c + 8 * h;
                        word |= ((code_at(src, k0, BITS) >> (sb % BITS)) & 1u) << b;
                        word |= ((code_at(src, k0 + 1, BITS) >> (sb % BITS)) & 1u) << (16 + b);
                    }
                    dst[q] = word;
                }
            }
            auto* ps = reinterpret_cast<__nv_bfloat16*>(p + T::X + T::W);
            for (int col = tid; col < BN; col += T::THREADS) {
                const int row = n0 + col;
                const size_t table = static_cast<size_t>(row) * KG + g;
                ps[col] = row < P.n ? P.scales[table] : __float2bfloat16_rn(0.0f);
                ps[BN + col] = row < P.n ? P.biases[table] : __float2bfloat16_rn(0.0f);
            }
            __syncthreads();
        } else {
            const unsigned char* wb = reinterpret_cast<const unsigned char*>(P.w) + static_cast<size_t>(n0 / 64) * KG * TILE_BYTES + (n0 % 64) * GS * BITS / 8;
#pragma unroll
            for (int j = 0; j < WC; ++j)
                if (wok[j]) cp16(p + wdst[j], wb + woff[j] + static_cast<size_t>(g) * TILE_BYTES);
#pragma unroll
            for (int j = 0; j < SC; ++j)
                if (sok[j]) cp16(p + sdst[j], (sbias[j] ? P.biases : P.scales) + n0 + soff[j] + static_cast<size_t>(g) * P.npad);
        }
    };

    for (int c = tid; c < 16 * T::CHUNKS; c += T::THREADS)
        if (c / T::CHUNKS >= rows)
#pragma unroll
            for (int s = 0; s < STAGES; ++s)
                *reinterpret_cast<uint4*>(stage(s) + c / T::CHUNKS * T::ROW + c % T::CHUNKS * 16) = uint4{};
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < count) load_w(s, s);
        commit();
    }
    grid_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < count) load_x(s, s);
        commit();
    }
    grid_launch();
    for (int it = 0; it < count; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < count) {
            load_x(next % STAGES, next);
            load_w(next % STAGES, next);
        }
        commit();
        const unsigned char* p = stage(it % STAGES);
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + T::X);
        const __nv_bfloat16* ps = reinterpret_cast<const __nv_bfloat16*>(p + T::X + T::W);
        constexpr int LW = BITS == 8 ? NT * KW : BITS;  // a lane's words a group
        uint32_t lw[LW];
        if constexpr (BITS == 8) {
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int v = 0; v < KW; ++v) lw[j * KW + v] = pw[((wn * NT + j) * 32 + lane) * KW + v];
        } else if constexpr (BITS % 2 == 0) {
#pragma unroll
            for (int v = 0; v < BITS; v += 2) {
                const uint2 two = *reinterpret_cast<const uint2*>(pw + (wn * 32 + lane) * BITS + v);
                lw[v] = two.x;
                lw[v + 1] = two.y;
            }
        } else {
#pragma unroll
            for (int v = 0; v < BITS; ++v) lw[v] = pw[(wn * 32 + lane) * BITS + v];
        }
        if constexpr (PREDEQ) {
            const uint16_t* ps16 = reinterpret_cast<const uint16_t*>(ps);
            uint32_t sv[NT], bv[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int col = wn * (BN / 4) + j * 8 + (lane >> 2);
                sv[j] = ps16[col] * 0x10001u;
                bv[j] = ps16[BN + col] * 0x10001u;
            }
#pragma unroll
            for (int kt = 0; kt < GS / 16; ++kt) {
                uint32_t a[4];
                const int r = (lane & 7) + ((lane >> 3) & 1) * 8, ch = kt * 2 + (lane >> 4);
                ldmatrix4(a, p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t b0 = deq2_fp32(byte_pair(lw[j * KW + kt], 0), sv[j], bv[j]);
                    const uint32_t b1 = deq2_fp32(byte_pair(lw[j * KW + kt], 16), sv[j], bv[j]);
                    mma(acc[j], a, b0, b1);
                }
            }
        } else {
            const float* px = reinterpret_cast<const float*>(p + T::X + T::W + 2 * T::S);
            float d[NT][4];
#pragma unroll
            for (int kt = 0; kt < GS / 16; ++kt) {
                uint32_t a[4];
                const int r = (lane & 7) + ((lane >> 3) & 1) * 8, ch = kt * 2 + (lane >> 4);
                ldmatrix4(a, p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    uint32_t b0, b1;
                    if constexpr (BITS == 8) {
                        b0 = byte_pair(lw[j * KW + kt], 0);
                        b1 = byte_pair(lw[j * KW + kt], 16);
                    } else {
                        b0 = pair_at<BITS>(lw, (j * 4 + kt) * 2);
                        b1 = pair_at<BITS>(lw, (j * 4 + kt) * 2 + 1);
                    }
                    if (kt == 0) mma0(d[j], a, b0, b1);
                    else mma(d[j], a, b0, b1);
                }
            }
            const int row = lane >> 2;
            const float xv[2] = {px[row], px[row + 8]};
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int col = wn * (BN / 4) + j * 8 + (lane & 3) * 2;
                const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(ps + col);
                const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(ps + BN + col);
                const float sv[2] = {__low2float(s2), __high2float(s2)};
                const float bv[2] = {__low2float(b2), __high2float(b2)};
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[j][e] = affine_group(acc[j][e], d[j][e], sv[e & 1], bv[e & 1], xv[e >> 1]);
            }
        }
        after(it);
    }
}

// Rows below M of the BN columns at n0 as bf16 (or fp32 when F32), from fp32 pairs got(j, h, row, col).
template <int BN, int NT, bool F32 = false, typename Params, typename Got>
__device__ __forceinline__ void store(const Params& P, int M, int n0, Got got) {
    const int lane = threadIdx.x & 31, wn = threadIdx.x >> 5, row = lane >> 2, N = P.n;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = n0 + wn * (BN / 4) + j * 8 + (lane & 3) * 2, r = row + h * 8;
            if (r >= M) continue;
            const float2 v = got(j, h, r, col - n0);
            if constexpr (F32) {
                auto* dst = reinterpret_cast<float*>(P.out) + static_cast<size_t>(r) * N + col;
                if (col < N) dst[0] = v.x;
                if (col + 1 < N) dst[1] = v.y;
            } else {
                auto* dst = reinterpret_cast<__nv_bfloat16*>(P.out) + static_cast<size_t>(r) * N + col;
                if (col + 1 < N && (N & 1) == 0) {
                    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v.x, v.y);
                } else {
                    if (col < N) dst[0] = __float2bfloat16_rn(v.x);
                    if (col + 1 < N) dst[1] = __float2bfloat16_rn(v.y);
                }
            }
        }
}

// lane_gemv's gemv_kernel: CTAs loop over column tiles (blockIdx.y selects a 16-row tile when M > 16).
template <int GS, int BN, int STAGES, int BITS, bool PREDEQ = false, bool F32 = false, bool RAW = false, typename Params>
__device__ __forceinline__ void gemv(const __nv_bfloat16* __restrict__ x, const float* __restrict__ xs, const Params& P, int M, int K, int ldx) {
    constexpr int NT = Tile<GS, BN, STAGES, BITS, PREDEQ>::NT;
    const int KG = K / GS, per = KG / P.sk;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (m0 >= M) return;
    const int m_rem = M - m0;
    const __nv_bfloat16* x_tile = x + static_cast<size_t>(m0) * ldx;
    const float* xs_tile = PREDEQ ? nullptr : xs + static_cast<size_t>(m0) * KG;
    auto P_tile = P;
    P_tile.out = reinterpret_cast<unsigned char*>(P.out) + static_cast<size_t>(m0) * P.n * (F32 ? 4 : 2);
    const int mine = P_tile.tiles > (int)blockIdx.x ? (P_tile.tiles - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
    auto tile_of_item = [&](int i) { return (int)blockIdx.x + (i / KG) * (int)gridDim.x; };
    float acc[NT][4], tot[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = tot[j][e] = 0.0f;
    items<GS, BN, STAGES, BITS, PREDEQ, RAW>(x_tile, xs_tile, P_tile, m_rem, K, ldx, mine * KG, [&](int i) { return make_int2(i % KG, tile_of_item(i) * BN); }, acc, [&](int it) {
        const int g = it % KG;
        if ((g + 1) % per != 0) return;
        const bool first = g + 1 == per;
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                tot[j][e] = first ? acc[j][e] : __fadd_rn(tot[j][e], acc[j][e]);
                acc[j][e] = 0.0f;
            }
        if (g != KG - 1) return;
        store<BN, NT, F32>(P_tile, m_rem, tile_of_item(it) * BN, [&](int j, int h, int, int) { return make_float2(tot[j][2 * h], tot[j][2 * h + 1]); });
    });
}

// lane_gemv's gemv_split: one CTA per K slice, summed in order (blockIdx.y selects a 16-row tile).
template <int GS, int BN, int STAGES, int BITS, bool PREDEQ = false, bool F32 = false>
__device__ __forceinline__ void split(const __nv_bfloat16* __restrict__ x, const float* __restrict__ xs, const Part& P, int M, int K, int ldx,
                                      float* __restrict__ work, unsigned* __restrict__ tickets) {
    constexpr int NT = Tile<GS, BN, STAGES, BITS, PREDEQ>::NT;
    __shared__ unsigned ticket;
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5;
    const int KG = K / GS, per = KG / P.sk;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (m0 >= M) return;
    const int m_rem = M - m0;
    const __nv_bfloat16* x_tile = x + static_cast<size_t>(m0) * ldx;
    const float* xs_tile = PREDEQ ? nullptr : xs + static_cast<size_t>(m0) * KG;
    Part P_tile = P;
    P_tile.out = reinterpret_cast<unsigned char*>(P.out) + static_cast<size_t>(m0) * P.n * (F32 ? 4 : 2);
    const int tile = (int)blockIdx.x / P.sk, slice = (int)blockIdx.x % P.sk, g0 = slice * per;
    const int slot = static_cast<int>(blockIdx.y) * P.tiles + tile;
    float acc[NT][4];
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
    items<GS, BN, STAGES, BITS, PREDEQ>(x_tile, xs_tile, P_tile, m_rem, K, ldx, per, [&](int i) { return make_int2(g0 + i, tile * BN); }, acc, [](int) {});
    const int row = lane >> 2;
    float* part = work + (static_cast<size_t>(slot) * P.sk + slice) * 16 * BN;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = wn * (BN / 4) + j * 8 + (lane & 3) * 2, r = row + h * 8;
            if (r >= m_rem) continue;
            part[r * BN + c] = acc[j][2 * h];
            part[r * BN + c + 1] = acc[j][2 * h + 1];
        }
    __threadfence();
    __syncthreads();
    if (tid == 0) ticket = atomicAdd(tickets + slot, 1u);
    __syncthreads();
    if (ticket != static_cast<unsigned>(P.sk - 1)) return;
    __threadfence();
    const float* base = work + static_cast<size_t>(slot) * P.sk * 16 * BN;
    store<BN, NT, F32>(P_tile, m_rem, tile * BN, [&](int, int, int r, int c) {
        float t0 = __ldcg(base + r * BN + c), t1 = __ldcg(base + r * BN + c + 1);
        for (int s = 1; s < P.sk; ++s) {
            t0 = __fadd_rn(t0, __ldcg(base + (s * 16 + r) * BN + c));
            t1 = __fadd_rn(t1, __ldcg(base + (s * 16 + r) * BN + c + 1));
        }
        return make_float2(t0, t1);
    });
    if (tid == 0) tickets[slot] = 0;
}

#include "affine8_wide.cuh"

}  // namespace tf_affine8

static_assert(tf_affine8::WideTile<64, 16, 64, 4, 4>::SMEM == 18432, "screen4_16 smem");
static_assert(tf_affine8::WideTile<64, 32, 64, 4, 4>::SMEM == 27136, "screen4_32 smem");
static_assert(tf_affine8::WideTile<64, 64, 64, 3, 4>::SMEM == 34304, "screen4_64 smem");
static_assert(tf_affine8::WideTile<64, 128, 64, 3, 4, 2>::SMEM == 61696, "screen4_128 smem");

extern "C" __global__ void __launch_bounds__(128) tf_affine4_screen16(
    const __nv_bfloat16* x, const float* xs, const __grid_constant__ tf_affine8::Part P, int M, int K, int ldx,
    const float* __restrict__ err_norm, const float* xnorm, float* __restrict__ bmax, float* __restrict__ ubmax) {
    tf_affine8::gemv_wide<64, 16, 64, 4, 4>(x, xs, P, M, K, ldx, err_norm, xnorm, bmax, ubmax);
}

extern "C" __global__ void __launch_bounds__(128) tf_affine4_screen32(
    const __nv_bfloat16* x, const float* xs, const __grid_constant__ tf_affine8::Part P, int M, int K, int ldx,
    const float* __restrict__ err_norm, const float* xnorm, float* __restrict__ bmax, float* __restrict__ ubmax) {
    tf_affine8::gemv_wide<64, 32, 64, 4, 4>(x, xs, P, M, K, ldx, err_norm, xnorm, bmax, ubmax);
}

extern "C" __global__ void __launch_bounds__(128) tf_affine4_screen64(
    const __nv_bfloat16* x, const float* xs, const __grid_constant__ tf_affine8::Part P, int M, int K, int ldx,
    const float* __restrict__ err_norm, const float* xnorm, float* __restrict__ bmax, float* __restrict__ ubmax) {
    tf_affine8::gemv_wide<64, 64, 64, 3, 4>(x, xs, P, M, K, ldx, err_norm, xnorm, bmax, ubmax);
}

extern "C" __global__ void __launch_bounds__(256) tf_affine4_screen128(
    const __nv_bfloat16* x, const float* xs, const __grid_constant__ tf_affine8::Part P, int M, int K, int ldx,
    const float* __restrict__ err_norm, const float* xnorm, float* __restrict__ bmax, float* __restrict__ ubmax) {
    tf_affine8::gemv_wide<64, 128, 64, 3, 4, 2>(x, xs, P, M, K, ldx, err_norm, xnorm, bmax, ubmax);
}

// Shared bytes: 6 stages for gemv, 4 for split (cuda/qlinear.zig's affine8 constants).
static_assert(tf_affine8::Tile<64, 64, 6>::SMEM == 38784, "gemv8 smem");
static_assert(tf_affine8::Tile<64, 64, 4>::SMEM == 25856, "split8 smem");
static_assert(tf_affine8::Tile<32, 64, 6, 8, true>::SMEM == 19968, "gemv8 g32 smem");
static_assert(tf_affine8::Tile<32, 64, 4, 8, true>::SMEM == 13312, "split8 g32 smem");

extern "C" __global__ void __launch_bounds__(128) tf_affine8_gemv(const __nv_bfloat16* __restrict__ x, const float* __restrict__ xs,
                                                                  const __grid_constant__ tf_affine8::Part P, int M, int K, int ldx) {
    tf_affine8::gemv<64, 64, 6, 8>(x, xs, P, M, K, ldx);
}

extern "C" __global__ void __launch_bounds__(128) tf_affine8_split(const __nv_bfloat16* __restrict__ x, const float* __restrict__ xs,
                                                                   const __grid_constant__ tf_affine8::Part P, int M, int K, int ldx,
                                                                   float* __restrict__ work, unsigned* __restrict__ tickets) {
    tf_affine8::split<64, 64, 4, 8>(x, xs, P, M, K, ldx, work, tickets);
}

extern "C" __global__ void __launch_bounds__(128) tf_affine8_g32_gemv(const __nv_bfloat16* __restrict__ x,
                                                                      const __grid_constant__ tf_affine8::Part P, int M, int K, int ldx) {
    tf_affine8::gemv<32, 64, 6, 8, true, false>(x, nullptr, P, M, K, ldx);
}

extern "C" __global__ void __launch_bounds__(128) tf_affine8_g32_gemv_f32(const __nv_bfloat16* __restrict__ x,
                                                                          const __grid_constant__ tf_affine8::Part P, int M, int K, int ldx) {
    tf_affine8::gemv<32, 64, 6, 8, true, true>(x, nullptr, P, M, K, ldx);
}

extern "C" __global__ void __launch_bounds__(128) tf_affine8_g32_split(const __nv_bfloat16* __restrict__ x,
                                                                       const __grid_constant__ tf_affine8::Part P, int M, int K, int ldx,
                                                                       float* __restrict__ work, unsigned* __restrict__ tickets) {
    tf_affine8::split<32, 64, 4, 8, true, false>(x, nullptr, P, M, K, ldx, work, tickets);
}

extern "C" __global__ void __launch_bounds__(128) tf_affine8_g32_split_f32(const __nv_bfloat16* __restrict__ x,
                                                                           const __grid_constant__ tf_affine8::Part P, int M, int K, int ldx,
                                                                           float* __restrict__ work, unsigned* __restrict__ tickets) {
    tf_affine8::split<32, 64, 4, 8, true, true>(x, nullptr, P, M, K, ldx, work, tickets);
}

// The narrow tiles' gemv and split, one pair a width; shared bytes 14208 + 3072 * BITS and 9472 + 2048 * BITS.
#define TF_AFFINE_NARROW(B)                                                                                                         \
    static_assert(tf_affine8::Tile<64, 64, 6, B>::SMEM == 14208 + 3072 * B, "narrow gemv smem");                                   \
    static_assert(tf_affine8::Tile<64, 64, 4, B>::SMEM == 9472 + 2048 * B, "narrow split smem");                                   \
    extern "C" __global__ void __launch_bounds__(128) tf_affine##B##_gemv(const __nv_bfloat16* __restrict__ x, const float* __restrict__ xs, \
                                                                       const __grid_constant__ tf_affine8::Part P, int M, int K, int ldx) { \
        tf_affine8::gemv<64, 64, 6, B>(x, xs, P, M, K, ldx);                                                                        \
    }                                                                                                                               \
    extern "C" __global__ void __launch_bounds__(128) tf_affine##B##_split(const __nv_bfloat16* __restrict__ x,                     \
                                                                        const float* __restrict__ xs,                               \
                                                                        const __grid_constant__ tf_affine8::Part P, int M, int K,   \
                                                                        int ldx, float* __restrict__ work,                          \
                                                                        unsigned* __restrict__ tickets) {                           \
        tf_affine8::split<64, 64, 4, B>(x, xs, P, M, K, ldx, work, tickets);                                                        \
    }

TF_AFFINE_NARROW(2)
TF_AFFINE_NARROW(3)
TF_AFFINE_NARROW(5)
TF_AFFINE_NARROW(6)
#undef TF_AFFINE_NARROW

// Raw heads preserve the same staged MMA bytes, but transpose one packed row-major group per stage.
#define TF_AFFINE_RAW(B)                                                                                                            \
    static_assert(tf_affine8::Tile<64, 64, 6, B>::SMEM + 6 * (64 * 64 * B / 8) == 14208 + 3072 * B + 6 * (64 * 64 * B / 8),          \
                  "raw affine gemv shared bytes");                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) tf_affine##B##_raw_gemv(const __nv_bfloat16* __restrict__ x, const float* __restrict__ xs, \
                                                                               const __grid_constant__ tf_affine8::RawPart P, int M, int K, int ldx) { \
        tf_affine8::gemv<64, 64, 6, B, false, false, true>(x, xs, P, M, K, ldx);                                                     \
    }

TF_AFFINE_RAW(6)
TF_AFFINE_RAW(8)
#undef TF_AFFINE_RAW

// MLX words of 2, 3, 5 or 6 bits -> narrow tiles: a lane's pairs' first codes in low halves, second in high.
extern "C" __global__ void tf_affinen_pack(const uint32_t* __restrict__ w, int bits, int n, int kw, int kg, uint32_t* __restrict__ out,
                                           long long total) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int v = static_cast<int>(idx % bits);
    const long long rest = idx / bits;
    const int lane = static_cast<int>(rest & 31), wn = static_cast<int>((rest >> 5) & 3);
    const long long tg = rest >> 7;
    const int g = static_cast<int>(tg % kg);
    const long long t = tg / kg;
    const int c = lane & 3;
    uint32_t word = 0;
    for (int b = 0; b < 16; ++b) {
        const int sb = 16 * v + b, i = sb / bits, at = sb % bits;
        const int j = i >> 3, kt = (i >> 1) & 3, h = i & 1;
        const long long row = t * 64 + (wn * 2 + j) * 8 + (lane >> 2);
        if (row >= n) continue;
        const uint32_t* src = w + row * kw;
        const long long k = static_cast<long long>(g) * 64 + 16 * kt + 2 * c + 8 * h;
        word |= ((tf_affine8::code_at(src, k, bits) >> at) & 1u) << b;
        word |= ((tf_affine8::code_at(src, k + 1, bits) >> at) & 1u) << (16 + b);
    }
    out[idx] = word;
}

// MLX words of 2 to 4 bits -> lane_gemv's 4-bit tiles [npad/64][kg][8][32][2], tf_pack_dense's layout.
extern "C" __global__ void tf_affine8_pack4(const uint32_t* __restrict__ w, int bits, int n, int kw, int kg, uint32_t* __restrict__ out,
                                           long long total) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int v = idx & 1, lane = (idx >> 1) & 31, j = (idx >> 6) & 7;
    const long long tg = idx >> 9;
    const int g = static_cast<int>(tg % kg);
    const long long t = tg / kg;
    const long long row = t * 64 + j * 8 + (lane >> 2);
    const int c = lane & 3;
    const int offs[8] = {0, 8, 16, 24, 1, 9, 17, 25};
    uint32_t word = 0;
    if (row < n) {
        const uint32_t* src = w + row * kw;
#pragma unroll
        for (int p = 0; p < 8; ++p) word |= tf_affine8::code_at(src, g * 64 + 32 * v + 2 * c + offs[p], bits) << (4 * p);
    }
    out[idx] = word;
}

// MLX words of 5 to 8 bits -> 8-bit tiles [npad/64][kg][8][32][4]: word kt holds inputs k0 + 2c + {0, 1, 8, 9}.
extern "C" __global__ void tf_affine8_pack8(const uint32_t* __restrict__ w, int bits, int n, int kw, int kg, uint32_t* __restrict__ out,
                                           long long total) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int kt = idx & 3, lane = (idx >> 2) & 31, j = (idx >> 7) & 7;
    const long long tg = idx >> 10;
    const int g = static_cast<int>(tg % kg);
    const long long t = tg / kg;
    const long long row = t * 64 + j * 8 + (lane >> 2);
    const int k0 = g * 64 + 16 * kt + 2 * (lane & 3);
    const int offs[4] = {0, 1, 8, 9};
    uint32_t word = 0;
    if (row < n) {
        const uint32_t* src = w + row * kw;
#pragma unroll
        for (int p = 0; p < 4; ++p) word |= tf_affine8::code_at(src, k0 + offs[p], bits) << (8 * p);
    }
    out[idx] = word;
}

// MLX words of 8-bit group-32 -> 8-bit tiles [npad/64][kg][8][32][2]: word kt holds inputs k0 + 2c + {0, 1, 8, 9}.
extern "C" __global__ void tf_affine8_pack8_g32(const uint32_t* __restrict__ w, int bits, int n, int kw, int kg, uint32_t* __restrict__ out,
                                                long long total) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int kt = idx & 1, lane = (idx >> 1) & 31, j = (idx >> 6) & 7;
    const long long tg = idx >> 9;
    const int g = static_cast<int>(tg % kg);
    const long long t = tg / kg;
    const long long row = t * 64 + j * 8 + (lane >> 2);
    const int k0 = g * 32 + 16 * kt + 2 * (lane & 3);
    const int offs[4] = {0, 1, 8, 9};
    uint32_t word = 0;
    if (row < n) {
        const uint32_t* src = w + row * kw;
#pragma unroll
        for (int p = 0; p < 4; ++p) word |= tf_affine8::code_at(src, k0 + offs[p], bits) << (8 * p);
    }
    out[idx] = word;
}

// MLX rows of `bits` codes -> MLX rows of `wide` (4 or 8) bit codes, the same values: total output words.
extern "C" __global__ void tf_affine8_widen(const uint32_t* __restrict__ w, int bits, int k, uint32_t* __restrict__ out, int wide,
                                           long long total) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int per = 32 / wide;  // codes a word out
    const long long row_words = static_cast<long long>(k) / per;
    const long long row = idx / row_words, at = idx % row_words;
    const uint32_t* src = w + row * (static_cast<long long>(k) * bits / 32);
    uint32_t word = 0;
    for (int c = 0; c < per; ++c) word |= tf_affine8::code_at(src, at * per + c, bits) << (c * wide);
    out[idx] = word;
}
