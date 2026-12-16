#pragma once
#include "experts.cuh"
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cub/block/block_scan.cuh>
#include <type_traits>

// Fast tier: routed experts in MXFP8 (E4M3, a UE8M0 scale per 32 inputs, FP32 sums); routing stays on the device.
namespace clef {
namespace mx8 {
constexpr int BN = 128, BK = 64, ROUTED_BM = 256;

// Weights by tile, a stage one 8 KiB run: E4M3 [N/128][K/64][128][64], UE8M0 [N/128][K/128][128][4] (word: 128 inputs).
struct Matrix {
    uint8_t* values = nullptr;
    uint8_t* scales = nullptr;
};
__host__ __device__ inline size_t tile_value(int row, int k, int K) {
    return ((size_t(row / 128) * (K / BK) + k / BK) * 128 + row % 128) * BK + k % BK;
}
__host__ __device__ inline size_t tile_scale(int row, int k, int K) {
    return ((size_t(row / 128) * (K / 128) + k / 128) * 128 + row % 128) * 4 + (k % 128) / 32;
}
// MXFP4: E2M1 nibbles [N/128][K/64][128][32]; a 16-byte run's word t = inputs 4t.. and 16+4t.., one load a quad lane.
__host__ __device__ inline size_t tile_value4(int row, int k, int K, int& shift) {
    const int kk = k % 32, word = kk % 16 / 4, nib = kk % 4 + (kk >= 16 ? 4 : 0);
    shift = 4 * (nib % 2);
    return ((size_t(row / 128) * (K / BK) + k / BK) * 128 + row % 128) * (BK / 2) + (k % BK) / 32 * 16 + word * 4 + nib / 2;
}
struct Experts {
    Matrix up, down;  // up rows interleave gate and up: row 2j is gate j, row 2j+1 is up j
    bool w4 = false;  // MXFP4 weights instead of MXFP8
    int first = 0, count = 256;  // the experts held (a split rank holds only its own share)
};

// The smallest power of two that brings amax within E4M3's 448, as a UE8M0 byte.
__device__ __forceinline__ int scale_exponent(float amax) {
    if (!(amax > 0)) return 0;
    int e;
    const float m = frexpf(amax / 448.0f, &e);
    if (m == 0.5f) e -= 1;
    return min(254, max(1, e + 127));
}

// A warp per (row, 32-block); `interleave`: rows j, j + rows/2 to 2j, 2j + 1; `tiled`: weight tiles, else row-major.
__global__ void quantize(const B* src, uint8_t* values, uint8_t* scales, int rows, int k, bool interleave, bool tiled) {
    const long item = (long(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32, blocks = k / 32;
    if (item >= long(rows) * blocks) return;
    const int row = int(item / blocks), blk = int(item % blocks);
    int from = row;
    if (interleave) {
        const int half = rows / 2, r = row % rows, base = row - r;
        from = base + (r % 2 ? half + r / 2 : r / 2);
    }
    const float x = __bfloat162float(src[size_t(from) * k + blk * 32 + lane]);
    float amax = fabsf(x);
    #pragma unroll
    for (int d = 16; d; d /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    const int e = scale_exponent(amax);
    const float q = x * exp2f(float(127 - e));
    const int col = blk * 32 + lane;
    values[tiled ? tile_value(row, col, k) : size_t(row) * k + col] = __nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) scales[tiled ? tile_scale(row, col, k) : size_t(row) * blocks + blk] = uint8_t(e);
}

// E2M1 code to value: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives.
__device__ __forceinline__ float e2m1_value(unsigned code) {
    const unsigned e = (code >> 1) & 3, m = code & 1;
    const float mag = e ? ldexpf(1.0f + 0.5f * float(m), int(e) - 1) : 0.5f * float(m);
    return code & 8 ? -mag : mag;
}
// As quantize, to E2M1: of the 2^k scales around amax / 6, the one with less squared error (the smaller may clip to 6).
__global__ void quantize4(const B* src, uint8_t* values, uint8_t* scales, int rows, int k, bool interleave) {
    const long item = (long(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32, blocks = k / 32;
    if (item >= long(rows) * blocks) return;
    const int row = int(item / blocks), blk = int(item % blocks);
    int from = row;
    if (interleave) {
        const int half = rows / 2, r = row % rows, base = row - r;
        from = base + (r % 2 ? half + r / 2 : r / 2);
    }
    const float x = __bfloat162float(src[size_t(from) * k + blk * 32 + lane]);
    float amax = fabsf(x);
    #pragma unroll
    for (int d = 16; d; d /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    int e = 0;
    if (amax > 0) {
        int ex;
        const float m = frexpf(amax / 6.0f, &ex);
        if (m == 0.5f) ex -= 1;
        e = min(254, max(2, ex + 127));
    }
    unsigned best = 0;
    int chosen = e;
    float best_err = INFINITY;
    for (int cand = e; cand >= e - 1 && cand >= 1; --cand) {
        const float mul = exp2f(float(127 - cand));
        const unsigned code = __nv_cvt_float_to_fp4(x * mul, __NV_E2M1, cudaRoundNearest) & 15;
        float err = x - e2m1_value(code) * exp2f(float(cand - 127));
        err *= err;
        #pragma unroll
        for (int d = 16; d; d /= 2) err += __shfl_xor_sync(0xffffffffu, err, d);
        if (err < best_err) { best_err = err; best = code; chosen = cand; }
    }
    const int col = blk * 32 + lane;
    int shift;
    const size_t at = tile_value4(row, col, k, shift);
    const unsigned other = __shfl_xor_sync(0xffffffffu, best, 1);
    if (shift == 0) values[at] = uint8_t(best | (other << 4));
    if (lane == 0) scales[tile_scale(row, col, k)] = uint8_t(chosen);
}

// Prefix sums of expert counts give each expert's first row and run of BM-row tiles; every expert gets its offset.
template<int BM>
__global__ void plan(const int* counts, int* offsets, int4* tiles, int* ntiles, int pairs, int* error, int lo = 0,
                     int hi = 256) {  // tiles for [lo, hi) only: a token split rank's own
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage s1, s2;
    const int t = threadIdx.x, count = counts[t], mine = t >= lo && t < hi ? (count + BM - 1) / BM : 0;
    int start, first, total, all;
    Scan(s1).ExclusiveSum(count, start, total);
    Scan(s2).ExclusiveSum(mine, first, all);
    offsets[t] = start;
    for (int i = 0; i < mine; ++i) tiles[first + i] = make_int4(t, start + i * BM, min(BM, count - i * BM), 0);
    if (t == 0) {
        *ntiles = all;
        if (total != pairs) atomicExch(error, 1);
    }
}

// A (row, slot) pair takes its expert's next free row and notes its token; order varies, no row's arithmetic does.
__global__ void positions(const int* ids, const int* offsets, int* fill, int* position, int* token, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const int e = ids[i];
    if (e < 0) return;
    const int p = offsets[e] + atomicAdd(fill + e, 1);
    position[i] = p;
    token[p] = i / 8;
}

__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp4(void* dst, const void* src, int bytes) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template<int N> __device__ __forceinline__ void wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(const void* p, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
// Row r's scale is lane 4r's (row r + 8: lane 4r + 1), column c's lane 4c's; BYTE picks a byte of the 32-bit word.
template<int BYTE, bool W4 = false>
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    if constexpr (W4)
        asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, 0}, %12, {%11, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "n"(BYTE), "r"(sb));
    else
        asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, 0}, %12, {%11, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "n"(BYTE), "r"(sb));
}

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// BM rows (a warp per 64 x 64 block, two across) x BN = 128 columns, BK = 64 inputs a stage of A, B and scale words.
template<int BM, bool W4 = false> struct Shape {
    static constexpr int WM = BM / 64, WN = BN / 64, THREADS = WM * WN * 32, STAGES = BM == 256 ? 3 : 4;
    // Scale words live in a two-slot ring beside the stages: one slot per 128 inputs, filled by its first stage.
    static constexpr int BBK = W4 ? BK / 2 : BK, ROWB = BK + 16, ROWW = BBK + 16;
    static constexpr int STAGE = BM * ROWB + BN * ROWW, SCALES = (BM + BN) * 4, SMEM = STAGES * STAGE + 2 * SCALES;
};

// One BM x 128 tile of an expert; `gated`: gate/up rows alternate, 64 SwiGLU outputs a row go out as MXFP8, else BF16.
template<bool gated, int BM, bool W4 = false>
__global__ void __launch_bounds__(Shape<BM, W4>::THREADS) gemm(const uint8_t* __restrict__ A, const uint8_t* __restrict__ AS,
        const int* __restrict__ token, const Matrix W, const int4* __restrict__ tiles, const int* __restrict__ ntiles,
        int N, int K, uint8_t* __restrict__ Yq, uint8_t* __restrict__ YS, B* __restrict__ Y) {
    using S = Shape<BM, W4>;
    constexpr int T = S::THREADS, MT = 4, NT = 8, ROWB = S::ROWB, ROWW = S::ROWW, CH = BK / 16, CHW = S::BBK / 16;
    constexpr int STAGES = S::STAGES, AR = BM * CH / T, BR = BN * CHW / T;
    static_assert(T == BM && AR * T == BM * CH && BR * T == BN * CHW, "one A row a thread");
    if (int(blockIdx.y) >= *ntiles) return;
    const int4 tile = tiles[blockIdx.y];
    const int e = tile.x, row0 = tile.y, count = tile.z, n0 = blockIdx.x * BN;
    extern __shared__ __align__(16) unsigned char smem[];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, wm = warp / S::WN, wn = warp % S::WN;
    const int KB = K / 32;
    const uint8_t* Wb = W.values + (size_t(e) * N * K + size_t(n0 / 128) * K * 128) / (W4 ? 2 : 1);
    const uint8_t* Wsb = W.scales + size_t(e) * N * KB + size_t(n0 / 128) * (K / 128) * 128 * 4;
    const int chunk = tid % CH;
    // Source addresses and shared offsets are fixed for the whole tile; each stage only adds its K offset.
    const uint8_t* ap[AR];
    int abytes[AR];
    #pragma unroll
    for (int t = 0; t < AR; ++t) {
        const int r = tid / CH + t * (T / CH);
        const int src = r < count ? (token ? token[row0 + r] : row0 + r) : -1;
        ap[t] = A + size_t(src >= 0 ? src : 0) * K + chunk * 16;
        abytes[t] = src >= 0 ? 16 : 0;
    }
    const int srow = tid < count ? (token ? token[row0 + tid] : row0 + tid) : -1;
    const uint8_t* asp = AS + size_t(srow >= 0 ? srow : 0) * KB;
    const int asb = srow >= 0 ? 4 : 0;
    const uint8_t* bp = Wb + (tid / CHW) * S::BBK + (tid % CHW) * 16;
    const unsigned base = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    const unsigned soff = (tid / CH) * ROWB + chunk * 16, woff = (tid / CHW) * ROWW + (tid % CHW) * 16;
    auto load = [&](int stage, int k0) {
        const unsigned a = base + stage * S::STAGE + soff, b = base + stage * S::STAGE + BM * ROWB + woff;
        const unsigned as = base + STAGES * S::STAGE + (k0 / 128 % 2) * S::SCALES, bs = as + BM * 4;
        #pragma unroll
        for (int t = 0; t < AR; ++t)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a + t * (T / CH) * ROWB), "l"(ap[t] + k0), "r"(abytes[t]));
        const uint8_t* bk = bp + size_t(k0 / BK) * 128 * S::BBK;
        #pragma unroll
        for (int t = 0; t < BR; ++t)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(b + t * (T / CHW) * ROWW), "l"(bk + t * (T / CHW) * S::BBK));
        if (k0 % 128 == 0) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(as + tid * 4), "l"(asp + k0 / 128 * 4), "r"(asb));
            // The weight tile's 128 scale words are contiguous: 32 threads copy 16 bytes each.
            if (tid < BN / 4) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(bs + tid * 16), "l"(Wsb + size_t(k0 / 128) * 128 * 4 + tid * 16));
        }
    };
    float acc[MT][NT][4] = {};
    const int KT = K / BK;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load(s, s * BK);
        commit();
    }
    // Warps whose rows are all past the tile's count skip the arithmetic.
    const int live = min(MT, max(0, (count - wm * 64 + 15) / 16));
    auto step = [&](int kt, auto half) {
        constexpr int SHIFT = decltype(half)::value * 2;
        wait<STAGES - 2>();
        __syncthreads();
        if (kt + STAGES - 1 < KT) load((kt + STAGES - 1) % STAGES, (kt + STAGES - 1) * BK);
        commit();
        if (!live) return;
        const unsigned char* a_s = smem + (kt % STAGES) * S::STAGE;
        const unsigned char* b_s = a_s + BM * ROWB;
        const uint32_t* as_s = reinterpret_cast<const uint32_t*>(smem + STAGES * S::STAGE + (kt / 2 % 2) * S::SCALES);
        const uint32_t* bs_s = as_s + BM;
        uint32_t sb[NT], sa[MT];
        #pragma unroll
        for (int j = 0; j < NT; ++j) sb[j] = bs_s[wn * 64 + j * 8 + lane / 4];
        #pragma unroll
        for (int i = 0; i < MT; ++i) sa[i] = as_s[wm * 64 + i * 16 + lane / 4 + (lane & 1) * 8];
        #pragma unroll
        for (int k32 = 0; k32 < BK / 32; ++k32) {
            uint32_t b[NT][2];
            if constexpr (W4) {
                // One word holds this lane's eight codes; E2M1 operands sit in bits 5:2 of their byte.
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t w = *reinterpret_cast<const uint32_t*>(b_s + (wn * 64 + j * 8 + lane / 4) * ROWW + k32 * 16 + (lane % 4) * 4);
                    const uint32_t lo = w & 0x0f0f0f0fu, hi = (w >> 4) & 0x0f0f0f0fu;
                    b[j][0] = __byte_perm(lo, hi, 0x5140) << 2;
                    b[j][1] = __byte_perm(lo, hi, 0x7362) << 2;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < NT; j += 2) {
                    const int r = wn * 64 + j * 8 + (lane % 8) + (lane / 16) * 8;
                    ldsm4(b_s + r * ROWB + k32 * 32 + ((lane / 8) % 2) * 16, b[j][0], b[j][1], b[j + 1][0], b[j + 1][1]);
                }
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                if (i >= live) break;
                uint32_t a[4];
                ldsm4(a_s + (wm * 64 + i * 16 + lane % 16) * ROWB + k32 * 32 + (lane / 16) * 16, a[0], a[1], a[2], a[3]);
                #pragma unroll
                for (int j = 0; j < NT; ++j) {
                    if (k32 == 0) mma<SHIFT, W4>(acc[i][j], a, b[j][0], b[j][1], sa[i], sb[j]);
                    else mma<SHIFT + 1, W4>(acc[i][j], a, b[j][0], b[j][1], sa[i], sb[j]);
                }
            }
        }
    };
    // K is a multiple of 128, so stages come in pairs that use bytes 0-1 and 2-3 of the scale words.
    for (int kt = 0; kt < KT; kt += 2) {
        step(kt, std::integral_constant<int, 0>{});
        step(kt + 1, std::integral_constant<int, 1>{});
    }
    wait<0>();
    __syncthreads();
    if constexpr (gated) {
        // SwiGLU into shared memory, then one thread a (row, 32-wide block) quantizes it.
        constexpr int H = BN / 2, P = H + 1;
        static_assert(BM * P * 4 <= S::SMEM, "staging fits");
        float* act = reinterpret_cast<float*>(smem);
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int r = wm * 64 + i * 16 + lane / 4, c = (wn * 64 + j * 8 + (lane % 4) * 2) / 2;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float g = acc[i][j][2 * h], u = acc[i][j][2 * h + 1];
                    act[(r + 8 * h) * P + c] = g / (1.0f + expf(-g)) * u;
                }
            }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < BM * (H / 32) / T; ++it) {
            const int item = tid + it * T, r = item % BM, blk = item / BM;
            if (r >= count) continue;
            float amax = 0;
            #pragma unroll
            for (int t = 0; t < 32; ++t) amax = fmaxf(amax, fabsf(act[r * P + blk * 32 + t]));
            const int ex = scale_exponent(amax);
            const float mul = exp2f(float(127 - ex));
            uint32_t packed[8];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                uint32_t word = 0;
                #pragma unroll
                for (int v = 0; v < 4; ++v)
                    word |= uint32_t(__nv_cvt_float_to_fp8(act[r * P + blk * 32 + 4 * t + v] * mul, __NV_SATFINITE, __NV_E4M3)) << (8 * v);
                packed[t] = word;
            }
            const int width = N / 2;
            uint4* dst = reinterpret_cast<uint4*>(Yq + size_t(row0 + r) * width + n0 / 2 + blk * 32);
            dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
            YS[size_t(row0 + r) * (width / 32) + n0 / 64 + blk] = uint8_t(ex);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j) {
                const int r = wm * 64 + i * 16 + lane / 4, c = n0 + wn * 64 + j * 8 + (lane % 4) * 2;
                if (r < count)
                    *reinterpret_cast<__nv_bfloat162*>(Y + size_t(row0 + r) * N + c) = __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
                if (r + 8 < count)
                    *reinterpret_cast<__nv_bfloat162*>(Y + size_t(row0 + r + 8) * N + c) = __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
            }
    }
}

template<bool gated, int BM = 256, bool W4 = false> inline void launch(const uint8_t* a, const uint8_t* as, const int* token, const Matrix& w,
                                        const int4* tiles, const int* ntiles, int max_tiles, int N, int K,
                                        uint8_t* yq, uint8_t* ys, B* y) {
    using S = Shape<BM, W4>;
    static bool ready = false;
    if (!ready) {
        CUDA_TRY(cudaFuncSetAttribute(gemm<gated, BM, W4>, cudaFuncAttributeMaxDynamicSharedMemorySize, S::SMEM));
        ready = true;
    }
    gemm<gated, BM, W4><<<dim3(N / BN, max_tiles), S::THREADS, S::SMEM>>>(a, as, token, w, tiles, ntiles, N, K, yq, ys, y);
}
} // namespace mx8

// Quantize experts [first, first + count) of [256][rows][k] (row-major or packed 32 x 32 tiles) into out[e - first].
inline void mx8_prepare(const B* src, bool packed, int rows, int k, bool interleave, mx8::Matrix& out, bool w4 = false,
                        int first = 0, int count = 256) {
    const size_t scales = size_t(count) * rows * k / 32, values = size_t(count) * rows * k / (w4 ? 2 : 1);
    CUDA_TRY(cudaMalloc(&out.values, values));
    CUDA_TRY(cudaMalloc(&out.scales, scales));
    B* plain = nullptr;
    if (packed) CUDA_TRY(cudaMalloc(&plain, size_t(rows) * k * sizeof(B)));
    for (int i = 0; i < count; ++i) {
        const B* from = src + size_t(first + i) * rows * k;
        if (packed) {
            expert_detail::unpack<<<rows * k / 1024, 256>>>(from, plain, k);
            from = plain;
        }
        const long warps = long(rows) * (k / 32);
        if (w4) mx8::quantize4<<<(warps + 7) / 8, 256>>>(from, out.values + size_t(i) * rows * k / 2, out.scales + size_t(i) * rows * (k / 32), rows, k, interleave);
        else mx8::quantize<<<(warps + 7) / 8, 256>>>(from, out.values + size_t(i) * rows * k, out.scales + size_t(i) * rows * (k / 32), rows, k, interleave, true);
    }
    CUDA_TRY(cudaGetLastError());
    CUDA_TRY(cudaDeviceSynchronize());
    if (plain) CUDA_TRY(cudaFree(plain));
}

// The routed experts of `moe` in MXFP8, with the same router, shared expert and weighted sum.
template<class Out>
inline void moe_mx8(Ctx& c, const Weights& w, const mx8::Experts& ex8, const B* x, Out* out, int n, int* error,
                    const Tokens* tokens = nullptr, bool whole = false) {  // token split (BF16 out); whole: its layer 0
    namespace ex = expert_detail;
    const bool split = c.split.on();  // rank r holds and runs experts [r * 256 / world, (r + 1) * 256 / world)
    const int pairs = n * 8, max_tiles = (pairs + mx8::ROUTED_BM - 1) / mx8::ROUTED_BM + 256;
    const int held = tokens ? tokens->padded : n;
    auto* shared = c.alloc<B>(n * 2048);
    auto* gate = c.alloc<B>(n);
    auto* logits = c.alloc<B>(size_t(held) * 256);
    auto* xq = c.alloc<uint8_t>(size_t(held) * 2048);
    auto* xs = c.alloc<uint8_t>(size_t(held) * 64);
    auto* weights = c.alloc<B>(pairs);
    auto* ids = c.alloc<int>(pairs);
    auto* position = c.alloc<int>(2 * pairs);
    auto* token = position + pairs;
    auto* counts = c.alloc<int>(512);
    auto* fill = counts + 256;
    auto* offsets = c.alloc<int>(256);
    auto* ntiles = c.alloc<int>(1 + Split::pieces);
    auto* tiles = c.alloc<int4>(max_tiles);
    CUDA_TRY(cudaMemsetAsync(counts, 0, 512 * sizeof(int)));
    // A row the router rejects keeps id -1 and position 0: nothing goes out of bounds before the error is reported.
    CUDA_TRY(cudaMemsetAsync(ids, 0xff, pairs * sizeof(int)));
    CUDA_TRY(cudaMemsetAsync(position, 0, pairs * sizeof(int)));
    if (tokens && !whole) {
        // Token split: x holds only this rank's rows; it scores and quantizes them itself, and no routed rows travel.
        const int r0 = tokens->row, m = tokens->rows;
        if (m) {
            c.linear(x + size_t(r0) * 2048, w("mlp.gate.weight"), logits + size_t(r0) * 256, m, 256, 2048);
            mx8::quantize<<<(m * 64 + 7) / 8, 256>>>(x + size_t(r0) * 2048, xq + size_t(r0) * 2048, xs + size_t(r0) * 64,
                                                      m, 2048, false, false);
        }
        // One grouped all-gather of every row's MXFP8 values, scales and logits: 2,624 bytes a row (BF16: 4,096).
        void* bases[Split::max_world] = {xq, xs, logits};
        const uint64_t bytes[Split::max_world] = {uint64_t(tokens->shard) * 2048, uint64_t(tokens->shard) * 64,
                                                  uint64_t(tokens->shard) * 512};
        // The shared expert needs only this rank's rows: it runs while the rows travel.
        c.split.begin();
        c.split.all_gather_many(bases, bytes, c.split.stream);  // exactly the bytes the experts would have quantized
        if (m) {
            const B* own = x + size_t(r0) * 2048;
            c.linear(own, w("mlp.shared_expert_gate.weight"), gate, m, 1, 2048);
            auto* a = c.alloc<B>(m * 512);
            auto* b = c.alloc<B>(m * 512);
            c.linear(own, w("mlp.shared_expert.gate_proj.weight"), a, m, 512, 2048);
            c.linear(own, w("mlp.shared_expert.up_proj.weight"), b, m, 512, 2048);
            ex::gated<<<m, 512>>>(a, b, a, 512);
            c.linear(a, w("mlp.shared_expert.down_proj.weight"), shared, m, 2048, 512);
        }
        c.split.join();
    } else {
        c.linear(x, w("mlp.gate.weight"), logits, n, 256, 2048);
    }
    ex::route<<<n, 32>>>(logits, ids, weights, counts);
    // The token split plans only this rank's experts, so its tile list needs no host round trip.
    mx8::plan<mx8::ROUTED_BM><<<1, 256>>>(counts, offsets, tiles, ntiles, pairs, error, tokens ? ex8.first : 0,
                                          tokens ? ex8.first + ex8.count : 256);
    // Exact split: rows take rank 0's places (within an expert they vary by run), broadcast so all read gathers alike.
    if (!split || tokens || c.split.rank == 0)
        mx8::positions<<<(pairs + 255) / 256, 256>>>(ids, offsets, fill, position, token, pairs);
    if (split && !tokens) {
        void* parts[Split::max_world] = {position};
        uint64_t bytes[Split::max_world] = {uint64_t(pairs) * 2 * sizeof(int)};
        c.split.gather(parts, bytes);
    }
    if (!tokens || whole) mx8::quantize<<<(n * 64 + 7) / 8, 256>>>(x, xq, xs, n, 2048, false, false);
    auto shared_expert = [&] {
        c.linear(x, w("mlp.shared_expert_gate.weight"), gate, n, 1, 2048);
        auto* a = c.alloc<B>(n * 512);
        auto* b = c.alloc<B>(n * 512);
        c.linear(x, w("mlp.shared_expert.gate_proj.weight"), a, n, 512, 2048);
        c.linear(x, w("mlp.shared_expert.up_proj.weight"), b, n, 512, 2048);
        ex::gated<<<n, 512>>>(a, b, a, 512);
        c.linear(a, w("mlp.shared_expert.down_proj.weight"), shared, n, 2048, 512);
    };
    auto* act = c.alloc<uint8_t>(size_t(pairs) * 512);
    auto* act_s = c.alloc<uint8_t>(size_t(pairs) * 16);
    auto* rows = c.alloc<B>(size_t(pairs) * 2048);
    auto project = [&](const mx8::Matrix& up, const mx8::Matrix& down, const int4* t, const int* nt, int most) {
        if (ex8.w4) mx8::launch<true, mx8::ROUTED_BM, true>(xq, xs, token, up, t, nt, most, 1024, 2048, act, act_s, nullptr);
        else mx8::launch<true>(xq, xs, token, up, t, nt, most, 1024, 2048, act, act_s, nullptr);
        if (ex8.w4) mx8::launch<false, mx8::ROUTED_BM, true>(act, act_s, nullptr, down, t, nt, most, 2048, 512, nullptr, nullptr, rows);
        else mx8::launch<false>(act, act_s, nullptr, down, t, nt, most, 2048, 512, nullptr, nullptr, rows);
    };
    if (!split) {
        if (ex8.count != 256) throw std::runtime_error("Clef-2 fast experts hold one rank's share");
        shared_expert();
        project(ex8.up, ex8.down, tiles, ntiles, max_tiles);
    } else {
        // Rank r holds and runs experts [r * 256 / world, (r + 1) * 256 / world).
        const int world = c.split.world, me = c.split.rank;
        if (ex8.first != me * 256 / world || ex8.count != 256 / world)
            throw std::runtime_error("Clef-2 fast experts were prepared for another rank");
        // This rank's weights hold expert e at e - first: the tile list names experts, so the base moves back.
        auto from_first = [&](const mx8::Matrix& m, int N, int K) {
            const size_t v = size_t(ex8.first) * N * K / (ex8.w4 ? 2 : 1), s = size_t(ex8.first) * N * (K / 32);
            return mx8::Matrix{reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(m.values) - v),
                               reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(m.scales) - s)};
        };
        const mx8::Matrix up = from_first(ex8.up, 1024, 2048), down = from_first(ex8.down, 2048, 512);
        if (tokens) {
            if constexpr (std::is_same_v<Out, B>) {
                // Refused record: plan flags it; every rank still runs each exchange (same logits); reported at end.
                project(up, down, tiles, ntiles, (pairs + mx8::ROUTED_BM - 1) / mx8::ROUTED_BM + ex8.count);
                const int m = tokens->rows;
                if (whole && m) {
                    const B* own = x + size_t(tokens->row) * 2048;
                    c.linear(own, w("mlp.shared_expert_gate.weight"), gate, m, 1, 2048);
                    auto* a = c.alloc<B>(m * 512);
                    auto* b = c.alloc<B>(m * 512);
                    c.linear(own, w("mlp.shared_expert.gate_proj.weight"), a, m, 512, 2048);
                    c.linear(own, w("mlp.shared_expert.up_proj.weight"), b, m, 512, 2048);
                    ex::gated<<<m, 512>>>(a, b, a, 512);
                    c.linear(a, w("mlp.shared_expert.down_proj.weight"), shared, m, 2048, 512);
                }
                // Its experts for every row plus its own rows' shared expert, as BF16 partial sums (whole: into out).
                auto* partial = whole ? out : c.alloc<B>(size_t(tokens->padded) * 2048);
                ex::reduce_part<<<n * 8, 256>>>(rows, weights, position, ids, ex8.first, ex8.first + ex8.count, shared,
                                                gate, tokens->row, m, partial);
                CUDA_TRY(cudaGetLastError());
                // `whole` (layer 0, before the rows shard): x holds every row and each rank needs every row's sum.
                if (whole) {
                    c.split.all_reduce(out, size_t(n) * 2048);
                    return;
                }
                // A reduce-scatter leaves each rank its own rows' sum in `out`, which holds tokens->padded rows.
                c.split.reduce_scatter(partial, out + size_t(tokens->row) * 2048, size_t(tokens->shard) * 2048);
                return;
            } else {
                throw std::runtime_error("The Clef-2 token split sums experts in BF16");
            }
        }
        // The host sizes the gathers from every rank's row runs, so the exact split reads the counts back each layer.
        int counts_h[256], start[257] = {}, tile[257] = {};
        CUDA_TRY(cudaMemcpy(counts_h, counts, sizeof(counts_h), cudaMemcpyDeviceToHost));
        for (int e = 0; e < 256; ++e) {
            start[e + 1] = start[e] + counts_h[e];
            tile[e + 1] = tile[e] + (counts_h[e] + mx8::ROUTED_BM - 1) / mx8::ROUTED_BM;
        }
        if (start[256] != pairs) {
            // Every rank refuses the record here, before its first row gather; plan has flagged it too.
            CUDA_TRY(cudaMemset(error, 0, sizeof(int)));
            throw Refused("Non-finite Clef-2 expert logits");
        }
        // Rows stay in expert order, so a rank's rows are one run, sent in pieces cut at expert boundaries as in `moe`.
        int owner[256], first[Split::max_world + 1] = {}, at[Split::max_world][Split::pieces + 1] = {};
        for (int e = 0; e < 256; ++e) owner[e] = e * world / 256;
        for (int r = 0; r <= world; ++r) first[r] = start[r * 256 / world];
        ex::cut_pieces(counts_h, owner, world, first, at);
        // A piece's tiles: pieces end at expert boundaries, so a piece's first row starts some expert's tiles.
        auto tile_at = [&](int row) {
            int e = ex8.first;
            while (e < ex8.first + ex8.count && start[e] < row) ++e;
            return tile[e];
        };
        int t0[Split::pieces + 1], piece_tiles[1 + Split::pieces] = {};
        for (int p = 0; p <= Split::pieces; ++p) t0[p] = tile_at(at[me][p]);
        for (int p = 0; p < Split::pieces; ++p) piece_tiles[1 + p] = t0[p + 1] - t0[p];
        CUDA_TRY(cudaMemcpy(ntiles, piece_tiles, sizeof(piece_tiles), cudaMemcpyHostToDevice));
        for (int p = 0; p < Split::pieces; ++p) {
            if (piece_tiles[1 + p]) project(up, down, tiles + t0[p], ntiles + 1 + p, piece_tiles[1 + p]);
            void* parts[Split::max_world] = {};
            uint64_t bytes[Split::max_world] = {};
            for (int r = 0; r < world; ++r) {
                parts[r] = rows + size_t(at[r][p]) * 2048;
                bytes[r] = uint64_t(at[r][p + 1] - at[r][p]) * 4096;
            }
            c.split.gather_after(p, parts, bytes);
        }
        shared_expert();  // runs while the last piece is in flight
        c.split.join();
    }
    ex::reduce<<<n * 8, 256>>>(rows, weights, position, shared, gate, out);
    CUDA_TRY(cudaGetLastError());
}
} // namespace clef
