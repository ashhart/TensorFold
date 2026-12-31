// Bit-Exact Page Parcels BF16 GEMV (arXiv:2612.21497) on AMD HIP / NVIDIA CUDA.
//
// Organizes BF16 weights into 2,048-element virtual pages (4 KiB raw), each split into four
// independently decodable 512-element variable-length parcels sharing one 7-entry exponent
// dictionary (packed in a single uint64_t register):
//   - Codes 0..6 (3 bits): select one of the 7 most frequent exponents in the 2,048-element page.
//   - Code 7 (3 bits): escape to a compact per-parcel outlier exponent byte stream, indexed in
//     parallel via a 5-step warp-shuffle exclusive prefix scan (zero rank-table metadata).
//   - Sign + 7-bit mantissa (8 bits): stored unmodified in a 64-byte-aligned coalesced tail block.
//   - A 64-bit chunk vector per page encodes each parcel's 64-byte line span and raw 16-line
//     fallback flag, packing variable-length parcels seamlessly across 4 KiB physical page boundaries.
//
// Guarantees:
//   1. Exhaustive 133,120-element BF16 GPU parcel round-trip: all 65,536 sequential patterns + all
//      65,536 shuffled patterns + 2,048-element normal-dominated compressed page with planted escaped
//      zeros (-0.0, +0.0), nonzero subnormals (0x0001..0x807F), +-Inf, and NaN payloads: 0 mismatches.
//   2. Exhaustive independent CPU std::fmaf reference across ALL 32,768 output rows (zero sampling gap).
//   3. 100% bit-exact GPU output parity vs raw BF16 GEMV baseline (memcmp + std::isfinite).
//
// Compile & run (AMD Radeon RX 9070 XT, gfx1201, ROCm 7.2.1):
//   hipcc -O3 --offload-arch=gfx1201 -x hip tools/page_parcels_bf16_gemv.cu -o /tmp/pp_gemv && /tmp/pp_gemv
//   Measured: 0/133120 codec, 0/32768 CPU ref, 0/32768 GPU parity, 194.00/256.00 MiB (1.32x),
//             VRAM GEMV 0.409 vs 0.507 ms (1.24x), H2D+GEMV 4.287 vs 5.547 ms (1.29x).
// Compile & run (NVIDIA GeForce RTX 3060, sm_86, nvcc):
//   nvcc -O3 -arch=sm_86 tools/page_parcels_bf16_gemv.cu -o /tmp/pp_gemv && /tmp/pp_gemv
//   Measured: 0/133120 codec, 0/32768 CPU ref, 0/32768 GPU parity, 194.00/256.00 MiB (1.32x),
//             VRAM GEMV 0.888 vs 0.792 ms (0.89x), H2D+GEMV 16.076 vs 20.919 ms (1.30x).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define GPU(fn) hip##fn
static inline hipError_t gpu_host_malloc(void **p, size_t n) { return hipHostMalloc(p, n); }
static inline hipError_t gpu_host_free(void *p) { return hipHostFree(p); }
__device__ __forceinline__ float warp_sum32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off, 32);
    return v;
}
__device__ __forceinline__ uint32_t warp_excl_scan32(uint32_t v, int lane) {
    uint32_t x = v;
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t y = __shfl_up(x, off, 32);
        if (lane >= off) x += y;
    }
    return x - v;
}
__device__ __forceinline__ uint32_t warp_bcast31(uint32_t v) { return __shfl(v, 31, 32); }
__device__ __forceinline__ bool warp_any32(bool p) { return __any(p) != 0; }
__device__ __forceinline__ uint32_t dict_byte(uint32_t d0, uint32_t d1, uint32_t code) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_perm(d1, d0, 0x0c0c0c00u | code);
#else
    return ((code < 4u) ? (d0 >> (code * 8u)) : (d1 >> ((code - 4u) * 8u))) & 0xFFu;
#endif
}
#else
#include <cuda_runtime.h>
#define GPU(fn) cuda##fn
static inline cudaError_t gpu_host_malloc(void **p, size_t n) { return cudaMallocHost(p, n); }
static inline cudaError_t gpu_host_free(void *p) { return cudaFreeHost(p); }
__device__ __forceinline__ float warp_sum32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ uint32_t warp_excl_scan32(uint32_t v, int lane) {
    uint32_t x = v;
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    return x - v;
}
__device__ __forceinline__ uint32_t warp_bcast31(uint32_t v) { return __shfl_sync(0xffffffffu, v, 31); }
__device__ __forceinline__ bool warp_any32(bool p) { return __any_sync(0xffffffffu, p) != 0; }
__device__ __forceinline__ uint32_t dict_byte(uint32_t d0, uint32_t d1, uint32_t code) {
    return __byte_perm(d0, d1, 0x7770u | code);
}
#endif

#define CHECK_GPU(call) do {                                                        \
    auto _e = (GPU(call));                                                          \
    if (_e != GPU(Success)) {                                                       \
        fprintf(stderr, "GPU error %s:%d: %s\n", __FILE__, __LINE__,                \
                GPU(GetErrorString)(_e));                                           \
        exit(1);                                                                    \
    }                                                                               \
} while (0)

constexpr int PP_PAGE    = 2048;  // Elements per virtual page (4 KiB raw BF16)
constexpr int PP_PARCEL  = 512;   // Elements per independently decodable parcel (1 KiB raw BF16)
constexpr int PP_NPARC   = 4;     // Parcels per page
constexpr int PP_LINE    = 64;    // Cache-line alignment quantum (bytes)
constexpr int PP_MAXLINE = 16;    // Raw parcel size in cache lines (16 * 64 = 1024 B)
constexpr int N_OUT      = 32768; // Output rows (256 MiB raw BF16 matrix with K_IN=4096)
constexpr int K_IN       = 4096;  // Columns per row (2 virtual pages = 8 parcels per row)

static_assert(PP_PAGE == PP_PARCEL * PP_NPARC && K_IN % PP_PAGE == 0 && N_OUT % 4 == 0,
              "Invalid Page Parcels matrix geometry");

__host__ __device__ __forceinline__ uint16_t f2bf16_rn(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u)
        return (u & 0x007FFFFFu) ? uint16_t((u >> 16) | 0x0040u) : uint16_t(u >> 16);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__host__ __device__ __forceinline__ float bf162f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16; float f; memcpy(&f, &u, 4); return f;
}
__device__ __forceinline__ int ctz64(uint64_t x) {
    return __ffsll(static_cast<unsigned long long>(x)) - 1;
}
__device__ __forceinline__ uint32_t load_u24_sh32(const uint32_t *sh_codes, int grp) {
    int off = grp * 3;
    int w = off >> 2;
    int sh = (off & 3) * 8;
#ifdef __HIPCC__
    return sh ? __builtin_amdgcn_alignbit(sh_codes[w + 1], sh_codes[w], sh) : sh_codes[w];
#else
    return __funnelshift_r(sh_codes[w], sh_codes[w + 1], sh);
#endif
}
__device__ __forceinline__ uint32_t count_esc8(uint32_t v24) {
    // Each 3-bit code is 7 (0b111) iff all 3 bits are set; mask selects bit 0 of each 3-bit lane.
    return __popc(v24 & (v24 >> 1) & (v24 >> 2) & 0x249249u);
}

struct alignas(16) ParcelPageDesc {
    uint64_t byte_start; // Byte offset of this page's packed parcels in the physical pool
    uint64_t chunk_vec;  // 64-bit line-boundary + raw-flag vector (0 => entire page stored raw)
    uint64_t exp_dict;   // 7 most frequent 8-bit exponents packed in bytes 0..6
    uint64_t pad;
};

struct PageParcelsPool {
    std::vector<ParcelPageDesc> pages;
    std::vector<uint8_t>        pool;
    size_t raw_parcels = 0;
    size_t page_crossings = 0;
};

static PageParcelsPool encode_page_parcels(const uint16_t *src, size_t n_elems) {
    size_t n_pages = n_elems / PP_PAGE;
    PageParcelsPool out;
    out.pages.reserve(n_pages);
    out.pool.reserve(size_t(double(n_elems) * 1.6));

    for (size_t pg = 0; pg < n_pages; ++pg) {
        const uint16_t *page_src = src + pg * PP_PAGE;
        uint32_t hist[256] = {};
        for (int i = 0; i < PP_PAGE; ++i) ++hist[(page_src[i] >> 7) & 0xFFu];

        uint32_t order[256];
        for (uint32_t e = 0; e < 256; ++e) order[e] = e;
        std::partial_sort(order, order + 7, order + 256, [&](uint32_t a, uint32_t b) {
            return (hist[a] == hist[b]) ? (a < b) : (hist[a] > hist[b]);
        });
        std::sort(order, order + 7);

        uint8_t exp_to_code[256];
        std::fill(exp_to_code, exp_to_code + 256, uint8_t(7));
        uint64_t dict = 0ull;
        for (int c = 0; c < 7; ++c) {
            exp_to_code[order[c]] = uint8_t(c);
            dict |= uint64_t(order[c]) << (8 * c);
        }

        uint64_t page_byte_start = uint64_t(out.pool.size());
        uint64_t cv = 0ull;
        int cur_line = 0;

        for (int p = 0; p < PP_NPARC; ++p) {
            const uint16_t *psrc = page_src + p * PP_PARCEL;
            uint8_t buf[PP_PARCEL * 2] = {};
            uint8_t sm[PP_PARCEL];
            int n_out = 0;
            for (int j = 0; j < PP_PARCEL; ++j) {
                uint8_t e = uint8_t((psrc[j] >> 7) & 0xFFu);
                uint8_t code = exp_to_code[e];
                sm[j] = uint8_t(((psrc[j] >> 8) & 0x80u) | (psrc[j] & 0x7Fu));
                int bit_pos = j * 3;
                int byte_pos = bit_pos >> 3, bit_sh = bit_pos & 7;
                buf[byte_pos] |= uint8_t(code << bit_sh);
                if (bit_sh > 5) buf[byte_pos + 1] |= uint8_t(code >> (8 - bit_sh));
                if (code == 7) buf[192 + n_out++] = e;
            }
            // Parcel bytes = 192 (3-bit codes) + n_out (outlier exponents) + 512 (sign+mantissa).
            int lines = (192 + n_out + PP_PARCEL + PP_LINE - 1) / PP_LINE;
            if (lines >= PP_MAXLINE) {
                ++out.raw_parcels;
                lines = PP_MAXLINE;
                cv |= 3ull << cur_line; // Two consecutive set bits mark a raw 16-line parcel
                const uint8_t *raw_b = reinterpret_cast<const uint8_t *>(psrc);
                out.pool.insert(out.pool.end(), raw_b, raw_b + PP_PARCEL * sizeof(uint16_t));
            } else {
                cv |= 1ull << cur_line;
                // Place sign/mantissa bytes flush at the end of the line-aligned parcel for O(1) indexing.
                memcpy(buf + lines * PP_LINE - PP_PARCEL, sm, PP_PARCEL);
                out.pool.insert(out.pool.end(), buf, buf + lines * PP_LINE);
            }
            cur_line += lines;
        }
        if (cur_line == 64) {
            cv = 0ull; // All 4 parcels fell back to raw (64 lines = 4 KiB)
        } else {
            cv |= 1ull << cur_line; // Terminal sentinel marking end of last parcel
        }
        if ((page_byte_start >> 12) != ((out.pool.size() - 1) >> 12)) ++out.page_crossings;
        out.pages.push_back({page_byte_start, cv, dict, 0ull});
    }
    return out;
}

// Decode one 512-element parcel and apply fn(off, w0..w7) directly in registers (zero w16[] spills).
template <typename Fn>
__device__ __forceinline__ void visit_parcel_warp(
    const ParcelPageDesc &desc, const uint8_t *__restrict__ pool,
    uint32_t *sh_codes, int parcel_idx, int base_off, int lane, Fn &&fn)
{
    const uint8_t *page_ptr = pool + desc.byte_start;
    if (desc.chunk_vec == 0ull) {
        const uint16_t *raw = reinterpret_cast<const uint16_t *>(page_ptr + parcel_idx * (PP_PARCEL * 2));
        for (int pass = 0; pass < 2; ++pass) {
            int off = (pass * 32 + lane) * 8;
            uint4 v = reinterpret_cast<const uint4 *>(raw + off)[0];
            fn(base_off + off,
               uint16_t(v.x & 0xFFFFu), uint16_t(v.x >> 16),
               uint16_t(v.y & 0xFFFFu), uint16_t(v.y >> 16),
               uint16_t(v.z & 0xFFFFu), uint16_t(v.z >> 16),
               uint16_t(v.w & 0xFFFFu), uint16_t(v.w >> 16));
        }
        return;
    }
    uint64_t starts = desc.chunk_vec & ~(desc.chunk_vec << 1);
    for (int k = 0; k < parcel_idx; ++k) starts &= (starts - 1ull);
    int line_start = ctz64(starts);
    const uint8_t *p = page_ptr + line_start * PP_LINE;
    if ((desc.chunk_vec >> (line_start + 1)) & 1ull) {
        const uint16_t *raw = reinterpret_cast<const uint16_t *>(p);
        for (int pass = 0; pass < 2; ++pass) {
            int off = (pass * 32 + lane) * 8;
            uint4 v = reinterpret_cast<const uint4 *>(raw + off)[0];
            fn(base_off + off,
               uint16_t(v.x & 0xFFFFu), uint16_t(v.x >> 16),
               uint16_t(v.y & 0xFFFFu), uint16_t(v.y >> 16),
               uint16_t(v.z & 0xFFFFu), uint16_t(v.z >> 16),
               uint16_t(v.w & 0xFFFFu), uint16_t(v.w >> 16));
        }
        return;
    }
    int line_end = ctz64(starts & (starts - 1ull));
    const uint8_t *sm_base = page_ptr + line_end * PP_LINE - PP_PARCEL;
    const uint8_t *esc_base = p + 192;
    // Coalesced 32-bit load of all 192 bytes (48 uint32_t) of 3-bit exponent codes into shared memory.
    const uint32_t *p32 = reinterpret_cast<const uint32_t *>(p);
    sh_codes[lane] = p32[lane];
    if (lane < 16) sh_codes[32 + lane] = p32[32 + lane];
    if (lane == 0) sh_codes[48] = 0u;
#ifndef __HIPCC__
    __syncwarp();
#endif
    const uint32_t d0 = uint32_t(desc.exp_dict);
    const uint32_t d1 = uint32_t(desc.exp_dict >> 32);
    uint32_t pass_esc_off = 0u;

    auto mk_bf = [](uint32_t sm, uint32_t exp8) -> uint16_t {
        return uint16_t(((sm & 0x80u) << 8) | (exp8 << 7) | (sm & 0x7Fu));
    };

    for (int pass = 0; pass < 2; ++pass) {
        int grp = pass * 32 + lane;
        uint32_t v24 = load_u24_sh32(sh_codes, grp);
        uint32_t my_esc = count_esc8(v24);
        uint32_t c0 = (v24 >>  0) & 7u, c1 = (v24 >>  3) & 7u, c2 = (v24 >>  6) & 7u, c3 = (v24 >>  9) & 7u;
        uint32_t c4 = (v24 >> 12) & 7u, c5 = (v24 >> 15) & 7u, c6 = (v24 >> 18) & 7u, c7 = (v24 >> 21) & 7u;
        uint32_t e0 = dict_byte(d0, d1, c0), e1 = dict_byte(d0, d1, c1);
        uint32_t e2 = dict_byte(d0, d1, c2), e3 = dict_byte(d0, d1, c3);
        uint32_t e4 = dict_byte(d0, d1, c4), e5 = dict_byte(d0, d1, c5);
        uint32_t e6 = dict_byte(d0, d1, c6), e7 = dict_byte(d0, d1, c7);
        if (warp_any32(my_esc != 0u)) {
            uint32_t lane_off = pass_esc_off + warp_excl_scan32(my_esc, lane);
            pass_esc_off = warp_bcast31(lane_off + my_esc);
            if (my_esc != 0u) {
                uint32_t ce = lane_off;
                if (c0 == 7u) e0 = esc_base[ce++];
                if (c1 == 7u) e1 = esc_base[ce++];
                if (c2 == 7u) e2 = esc_base[ce++];
                if (c3 == 7u) e3 = esc_base[ce++];
                if (c4 == 7u) e4 = esc_base[ce++];
                if (c5 == 7u) e5 = esc_base[ce++];
                if (c6 == 7u) e6 = esc_base[ce++];
                if (c7 == 7u) e7 = esc_base[ce++];
            }
        }
        uint2 sm8 = reinterpret_cast<const uint2 *>(sm_base + grp * 8)[0];
        fn(base_off + grp * 8,
           mk_bf((sm8.x >>  0) & 0xFFu, e0), mk_bf((sm8.x >>  8) & 0xFFu, e1),
           mk_bf((sm8.x >> 16) & 0xFFu, e2), mk_bf((sm8.x >> 24) & 0xFFu, e3),
           mk_bf((sm8.y >>  0) & 0xFFu, e4), mk_bf((sm8.y >>  8) & 0xFFu, e5),
           mk_bf((sm8.y >> 16) & 0xFFu, e6), mk_bf((sm8.y >> 24) & 0xFFu, e7));
    }
}

__global__ void page_parcels_roundtrip_kernel(
    const ParcelPageDesc *__restrict__ pages, const uint8_t *__restrict__ pool,
    uint16_t *__restrict__ out_bf16, int n_pages)
{
    __shared__ uint32_t sh_codes[49];
    int pg = blockIdx.x, parcel = blockIdx.y, lane = threadIdx.x & 31;
    if (pg >= n_pages) return;
    ParcelPageDesc desc = pages[pg];
    uint16_t *dst = out_bf16 + size_t(pg) * PP_PAGE + parcel * PP_PARCEL;
    visit_parcel_warp(desc, pool, sh_codes, parcel, 0, lane,
        [&](int off, uint16_t w0, uint16_t w1, uint16_t w2, uint16_t w3,
                     uint16_t w4, uint16_t w5, uint16_t w6, uint16_t w7) {
            uint4 v = make_uint4(uint32_t(w0) | (uint32_t(w1) << 16),
                                 uint32_t(w2) | (uint32_t(w3) << 16),
                                 uint32_t(w4) | (uint32_t(w5) << 16),
                                 uint32_t(w6) | (uint32_t(w7) << 16));
            reinterpret_cast<uint4 *>(dst + off)[0] = v;
        });
}

// Baseline raw BF16 GEMV matching Page Parcels' exact column walk & 16/8/4/2/1 shuffle sum tree.
__global__ void gemv_bf16_raw(
    float *__restrict__ out, const uint16_t *__restrict__ W, const float *__restrict__ x)
{
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N_OUT) return;
    const uint16_t *w_row = W + size_t(row) * K_IN;
    float acc = 0.0f;
    for (int pg = 0; pg < K_IN / PP_PAGE; ++pg) {
        for (int p = 0; p < PP_NPARC; ++p) {
            int p_off = pg * PP_PAGE + p * PP_PARCEL;
            for (int pass = 0; pass < 2; ++pass) {
                int off = p_off + (pass * 32 + lane) * 8;
                float4 x0 = reinterpret_cast<const float4 *>(x + off)[0];
                float4 x1 = reinterpret_cast<const float4 *>(x + off + 4)[0];
                uint4 wb = reinterpret_cast<const uint4 *>(w_row + off)[0];
                acc = __fmaf_rn(x0.x, bf162f(wb.x & 0xFFFFu), acc);
                acc = __fmaf_rn(x0.y, bf162f(wb.x >> 16), acc);
                acc = __fmaf_rn(x0.z, bf162f(wb.y & 0xFFFFu), acc);
                acc = __fmaf_rn(x0.w, bf162f(wb.y >> 16), acc);
                acc = __fmaf_rn(x1.x, bf162f(wb.z & 0xFFFFu), acc);
                acc = __fmaf_rn(x1.y, bf162f(wb.z >> 16), acc);
                acc = __fmaf_rn(x1.z, bf162f(wb.w & 0xFFFFu), acc);
                acc = __fmaf_rn(x1.w, bf162f(wb.w >> 16), acc);
            }
        }
    }
    float sum = warp_sum32(acc);
    if (lane == 0) out[row] = sum;
}

// Fused Page Parcels BF16 GEMV: decodes variable-length parcels directly into FMA registers with
// identical FMA order and warp reduction as gemv_bf16_raw (100% bit-exact float32 output).
__global__ void gemv_bf16_page_parcels(
    float *__restrict__ out,
    const ParcelPageDesc *__restrict__ pages, const uint8_t *__restrict__ pool,
    const float *__restrict__ x)
{
    __shared__ uint32_t sh_codes[4][49];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N_OUT) return;
    constexpr int PAGES_PER_ROW = K_IN / PP_PAGE;
    float acc = 0.0f;
    for (int pg = 0; pg < PAGES_PER_ROW; ++pg) {
        ParcelPageDesc desc = pages[size_t(row) * PAGES_PER_ROW + pg];
        for (int p = 0; p < PP_NPARC; ++p) {
            visit_parcel_warp(desc, pool, sh_codes[warp], p, pg * PP_PAGE + p * PP_PARCEL, lane,
                [&](int off, uint16_t w0, uint16_t w1, uint16_t w2, uint16_t w3,
                             uint16_t w4, uint16_t w5, uint16_t w6, uint16_t w7) {
                    float4 x0 = reinterpret_cast<const float4 *>(x + off)[0];
                    float4 x1 = reinterpret_cast<const float4 *>(x + off + 4)[0];
                    acc = __fmaf_rn(x0.x, bf162f(w0), acc);
                    acc = __fmaf_rn(x0.y, bf162f(w1), acc);
                    acc = __fmaf_rn(x0.z, bf162f(w2), acc);
                    acc = __fmaf_rn(x0.w, bf162f(w3), acc);
                    acc = __fmaf_rn(x1.x, bf162f(w4), acc);
                    acc = __fmaf_rn(x1.y, bf162f(w5), acc);
                    acc = __fmaf_rn(x1.z, bf162f(w6), acc);
                    acc = __fmaf_rn(x1.w, bf162f(w7), acc);
                });
        }
    }
    float sum = warp_sum32(acc);
    if (lane == 0) out[row] = sum;
}

static int run_exhaustive_65536_gpu_test() {
    // Test 1: sequential 0..65535 (compressed parcels with dense exponent bands + NaN/Inf/subnormals).
    // Test 2: shuffled permutation of all 65,536 patterns (raw-parcel fallback + mixed pages).
    // Test 3: normal-dominated compressed page with planted escaped subnormals/zeros/Inf/NaN.
    constexpr size_t N_ALL = 65536;
    std::vector<uint16_t> buf(N_ALL * 2 + PP_PAGE);
    for (size_t i = 0; i < N_ALL; ++i) { buf[i] = uint16_t(i); buf[N_ALL + i] = uint16_t(i); }
    std::mt19937 perm_rng(12345u);
    std::shuffle(buf.begin() + N_ALL, buf.begin() + N_ALL * 2, perm_rng);
    for (size_t i = 0; i < PP_PAGE; ++i) buf[N_ALL * 2 + i] = uint16_t(((0x78u + (i % 7u)) << 7) | (i & 0x7Fu));
    const uint16_t special[10] = {0x0000u, 0x8000u, 0x0001u, 0x007Fu, 0x8001u, 0x807Fu, 0x7F80u, 0xFF80u, 0x7FC1u, 0xFFC2u};
    for (size_t i = 0; i < 10; ++i) buf[N_ALL * 2 + i * 193] = special[i];

    PageParcelsPool pk = encode_page_parcels(buf.data(), buf.size());
    if (pk.raw_parcels == 0 || pk.raw_parcels >= pk.pages.size() * PP_NPARC) {
        fprintf(stderr, "Codec test failed to exercise both compressed and raw-fallback parcels\n");
        return -1;
    }
    ParcelPageDesc *d_pages = nullptr;
    uint8_t *d_pool = nullptr;
    uint16_t *d_out = nullptr;
    CHECK_GPU(Malloc(&d_pages, pk.pages.size() * sizeof(ParcelPageDesc)));
    CHECK_GPU(Malloc(&d_pool, pk.pool.size()));
    CHECK_GPU(Malloc(&d_out, buf.size() * sizeof(uint16_t)));
    CHECK_GPU(Memset(d_out, 0xA5, buf.size() * sizeof(uint16_t)));
    CHECK_GPU(Memcpy(d_pages, pk.pages.data(), pk.pages.size() * sizeof(ParcelPageDesc), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_pool, pk.pool.data(), pk.pool.size(), GPU(MemcpyHostToDevice)));

    dim3 grid(int(pk.pages.size()), PP_NPARC);
    page_parcels_roundtrip_kernel<<<grid, 32>>>(d_pages, d_pool, d_out, int(pk.pages.size()));
    CHECK_GPU(GetLastError());
    CHECK_GPU(DeviceSynchronize());

    std::vector<uint16_t> got(buf.size());
    CHECK_GPU(Memcpy(got.data(), d_out, buf.size() * sizeof(uint16_t), GPU(MemcpyDeviceToHost)));
    int mismatches = 0;
    for (size_t i = 0; i < buf.size(); ++i) if (got[i] != buf[i]) ++mismatches;
    CHECK_GPU(Free(d_out)); CHECK_GPU(Free(d_pool)); CHECK_GPU(Free(d_pages));
    return mismatches;
}

int main() {
    int codec_mismatches = run_exhaustive_65536_gpu_test();

    const size_t w_elems = size_t(N_OUT) * K_IN;
    const size_t raw_bytes = w_elems * sizeof(uint16_t);
    std::mt19937 rng(20261231u);
    std::normal_distribution<float> dist_w(0.0f, 0.02f);
    std::uniform_real_distribution<float> dist_x(-2.0f, 2.0f);

    std::vector<uint16_t> h_W(w_elems);
    for (size_t i = 0; i < w_elems; ++i) h_W[i] = f2bf16_rn(dist_w(rng));
    // Inject signed zero and subnormal edge values into row 0
    h_W[0] = 0x8000u; h_W[1] = 0x0000u; h_W[2] = 0x0001u; h_W[3] = 0x807Fu;
    std::vector<float> h_x(K_IN);
    for (auto &v : h_x) v = dist_x(rng);

    PageParcelsPool pk = encode_page_parcels(h_W.data(), w_elems);
    size_t pp_total_bytes = pk.pool.size() + pk.pages.size() * sizeof(ParcelPageDesc);

    uint16_t *d_W = nullptr;
    ParcelPageDesc *d_pages = nullptr;
    uint8_t *d_pool = nullptr;
    float *d_x = nullptr, *d_out_raw = nullptr, *d_out_pp = nullptr;
    CHECK_GPU(Malloc(&d_W, raw_bytes));
    CHECK_GPU(Malloc(&d_pages, pk.pages.size() * sizeof(ParcelPageDesc)));
    CHECK_GPU(Malloc(&d_pool, pk.pool.size()));
    CHECK_GPU(Malloc(&d_x, K_IN * sizeof(float)));
    CHECK_GPU(Malloc(&d_out_raw, N_OUT * sizeof(float)));
    CHECK_GPU(Malloc(&d_out_pp, N_OUT * sizeof(float)));
    CHECK_GPU(Memset(d_out_raw, 0x7F, N_OUT * sizeof(float)));
    CHECK_GPU(Memset(d_out_pp, 0xFF, N_OUT * sizeof(float)));
    CHECK_GPU(Memcpy(d_W, h_W.data(), raw_bytes, GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_pages, pk.pages.data(), pk.pages.size() * sizeof(ParcelPageDesc), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_pool, pk.pool.data(), pk.pool.size(), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_x, h_x.data(), K_IN * sizeof(float), GPU(MemcpyHostToDevice)));

    auto run_raw = [&]() {
        gemv_bf16_raw<<<N_OUT / 4, 128>>>(d_out_raw, d_W, d_x);
        CHECK_GPU(GetLastError());
        CHECK_GPU(DeviceSynchronize());
    };
    auto run_pp = [&]() {
        gemv_bf16_page_parcels<<<N_OUT / 4, 128>>>(d_out_pp, d_pages, d_pool, d_x);
        CHECK_GPU(GetLastError());
        CHECK_GPU(DeviceSynchronize());
    };

    run_raw();
    run_pp();

    std::vector<float> oraw(N_OUT), opp(N_OUT);
    CHECK_GPU(Memcpy(oraw.data(), d_out_raw, N_OUT * sizeof(float), GPU(MemcpyDeviceToHost)));
    CHECK_GPU(Memcpy(opp.data(), d_out_pp, N_OUT * sizeof(float), GPU(MemcpyDeviceToHost)));

    int gpu_mismatches = 0;
    for (int i = 0; i < N_OUT; ++i)
        if (!std::isfinite(oraw[i]) || !std::isfinite(opp[i]) || memcmp(&oraw[i], &opp[i], sizeof(float)) != 0)
            ++gpu_mismatches;

    // Exhaustive independent CPU std::fmaf reference across ALL 32,768 rows (zero sampling gap)
    int cpu_mismatches = 0;
    for (int r = 0; r < N_OUT; ++r) {
        const uint16_t *w_row = h_W.data() + size_t(r) * K_IN;
        float lane_acc[32];
        for (int lane = 0; lane < 32; ++lane) {
            float acc = 0.0f;
            for (int pg = 0; pg < K_IN / PP_PAGE; ++pg) {
                for (int p = 0; p < PP_NPARC; ++p) {
                    int p_off = pg * PP_PAGE + p * PP_PARCEL;
                    for (int pass = 0; pass < 2; ++pass) {
                        int off = p_off + (pass * 32 + lane) * 8;
                        for (int j = 0; j < 8; ++j)
                            acc = std::fmaf(h_x[off + j], bf162f(w_row[off + j]), acc);
                    }
                }
            }
            lane_acc[lane] = acc;
        }
        for (int off = 16; off > 0; off >>= 1)
            for (int lane = 0; lane < off; ++lane) lane_acc[lane] += lane_acc[lane + off];
        float ref = lane_acc[0];
        if (!std::isfinite(ref) || !std::isfinite(opp[r]) || memcmp(&ref, &opp[r], sizeof(float)) != 0)
            ++cpu_mismatches;
    }

    auto bench = [&](auto fn, int iters) {
        for (int w = 0; w < 3; ++w) fn();
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) fn();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    };
    double c1 = bench(run_raw, 40), cand = bench(run_pp, 40), c2 = bench(run_raw, 40);

    // Pinned-host PCIe H2D + GEMV offload benchmark (same bit-exact weight tensor).
    void *p_raw_h = nullptr, *p_pool_h = nullptr, *p_desc_h = nullptr;
    size_t desc_bytes = pk.pages.size() * sizeof(ParcelPageDesc);
    if (gpu_host_malloc(&p_raw_h, raw_bytes) != GPU(Success) ||
        gpu_host_malloc(&p_pool_h, pk.pool.size()) != GPU(Success) ||
        gpu_host_malloc(&p_desc_h, desc_bytes) != GPU(Success)) {
        fprintf(stderr, "Pinned host allocation failed\n"); return 1;
    }
    memcpy(p_raw_h, h_W.data(), raw_bytes);
    memcpy(p_pool_h, pk.pool.data(), pk.pool.size());
    memcpy(p_desc_h, pk.pages.data(), desc_bytes);
    auto run_h2d_raw = [&]() {
        CHECK_GPU(Memcpy(d_W, p_raw_h, raw_bytes, GPU(MemcpyHostToDevice)));
        run_raw();
    };
    auto run_h2d_pp = [&]() {
        CHECK_GPU(Memcpy(d_pages, p_desc_h, desc_bytes, GPU(MemcpyHostToDevice)));
        CHECK_GPU(Memcpy(d_pool, p_pool_h, pk.pool.size(), GPU(MemcpyHostToDevice)));
        run_pp();
    };
    double h1 = bench(run_h2d_raw, 10), hcand = bench(run_h2d_pp, 10), h2 = bench(run_h2d_raw, 10);

    printf("PAGE_PARCELS_CODEC_133120: %d/133120 GPU round-trip bit mismatches (seq+shuf 65536 + mixed-escape 2048)\n", codec_mismatches);
    printf("PAGE_PARCELS_CPU_REF: %d/%d output bit mismatches vs CPU std::fmaf reference\n", cpu_mismatches, N_OUT);
    printf("PAGE_PARCELS_GPU_BIT_EXACT: %d/%d output bit mismatches vs raw BF16 GEMV\n", gpu_mismatches, N_OUT);
    printf("PAGE_PARCELS_FOOTPRINT: raw=%.2f MiB | parcels=%.2f MiB (%.1f%% of raw, %.2fx compression, crossings=%zu, raw_fb=%zu)\n",
           double(raw_bytes) / 1048576.0, double(pp_total_bytes) / 1048576.0,
           100.0 * double(pp_total_bytes) / double(raw_bytes), double(raw_bytes) / double(pp_total_bytes),
           pk.page_crossings, pk.raw_parcels);
    printf("PAGE_PARCELS_VRAM_ABA: raw1=%.3f ms | parcels=%.3f ms | raw2=%.3f ms (%.2fx vs raw mean)\n",
           c1, cand, c2, ((c1 + c2) * 0.5) / cand);
    printf("PAGE_PARCELS_H2D_ABA: raw1=%.3f ms | parcels=%.3f ms | raw2=%.3f ms (%.2fx vs raw mean)\n",
           h1, hcand, h2, ((h1 + h2) * 0.5) / hcand);

    (void)gpu_host_free(p_desc_h); (void)gpu_host_free(p_pool_h); (void)gpu_host_free(p_raw_h);

    CHECK_GPU(Free(d_out_pp)); CHECK_GPU(Free(d_out_raw)); CHECK_GPU(Free(d_x));
    CHECK_GPU(Free(d_pool)); CHECK_GPU(Free(d_pages)); CHECK_GPU(Free(d_W));
    return (codec_mismatches || gpu_mismatches || cpu_mismatches) ? 1 : 0;
}
