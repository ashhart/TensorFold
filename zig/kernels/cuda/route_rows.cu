// Softmax top-k routing rows for every CUDA family (float64 reference: core/route_ref.zig), a row's bits its own.

// Router logits on mma tiles, K ascending from zero (a row's sums never depend on the row count), and top-k rows.

#include <cuda.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"
#include "common/router_mma.cuh"

using namespace tf_glue;

namespace tf_route {

constexpr int NT = 128;
constexpr int MOST = 8;  // logits a thread holds: up to NT * MOST experts

// The block's largest (value, index), lower index on ties; slots alternate by `parity`: one barrier an iteration.
__device__ __forceinline__ void block_best(float& v, int& i, float (*sv)[NT / 32], int (*si)[NT / 32], int parity) {
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, i, off);
        if (ov > v || (ov == v && oi < i)) {
            v = ov;
            i = oi;
        }
    }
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
extern "C" __global__ void __launch_bounds__(128) tf_route_logits(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                  const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                  int M, int D, int E) {
    tf_router_mma::logits<4, 2, 128>(X, x_ld, W, OUT, M, D, E);
}

// route_logits over 128 rows and 64 experts a block, eight warps (from 64 rows), the same sums; EFAST block order.
extern "C" __global__ void __launch_bounds__(256) tf_route_logits_wide(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                       const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                       int M, int D, int E) {
    tf_router_mma::logits<8, 2, 64, 8, true>(X, x_ld, W, OUT, M, D, E);
}

// route_logits over 64 rows and 288 experts a block (single pass over X for 256+1 routers), nine warps, bit-exact.
extern "C" __global__ void __launch_bounds__(288) tf_route_logits_wide288(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                          const __nv_bfloat16* __restrict__ W,
                                                                          float* __restrict__ OUT, int M, int D, int E) {
    tf_router_mma::logits<9, 2, 64, 4, true, false, 4>(X, x_ld, W, OUT, M, D, E);
}

// route_logits with three stages of 256 in flight (up to 16 rows, where the router rows' reads set its time).
extern "C" __global__ void __launch_bounds__(128) tf_route_logits_few(const __nv_bfloat16* __restrict__ X, int x_ld,
                                                                     const __nv_bfloat16* __restrict__ W, float* __restrict__ OUT,
                                                                     int M, int D, int E) {
    tf_router_mma::logits<4, 3, 256>(X, x_ld, W, OUT, M, D, E);
}

// V16.4-L2b: Wide 20-SM SW128 3-stage BF16->FP32 MMA router logits (`TF_THOR_V164_ROUTE_WIDE=1`).
// 32x64 tile (4 warps, 36 KiB SMEM, 6 CTAs/SM, 0 B spills): 20 CTAs @ M=128/E=257, 1.92x less L2 traffic than 16x32.
extern "C" __global__ void __launch_bounds__(128, 6)
    tf_route_logits_v164_m32n64(const __nv_bfloat16* __restrict__ X, int x_ld, const __nv_bfloat16* __restrict__ W,
                                float* __restrict__ OUT, int M, int D, int E) {
    tf_router_mma::logits_sw128<1, 4, 2, 2, 3, true>(X, x_ld, W, OUT, M, D, E);
}

// 64x64 tile (8 warps, 48 KiB SMEM, 4 CTAs/SM, 0 B spills): 20 CTAs @ M=256/E=257, 2.78x less L2 traffic than 16x32.
extern "C" __global__ void __launch_bounds__(256, 4)
    tf_route_logits_v164_m64n64(const __nv_bfloat16* __restrict__ X, int x_ld, const __nv_bfloat16* __restrict__ W,
                                float* __restrict__ OUT, int M, int D, int E) {
    tf_router_mma::logits_sw128<2, 4, 2, 2, 3, true>(X, x_ld, W, OUT, M, D, E);
}

// A row's TOPK largest of NE logits (lower id on ties), bf16(e^(l_k - l_0) / sum); `shared`: slot TOPK gated by NE.
extern "C" __global__ void __launch_bounds__(NT) tf_route_topk(const float* __restrict__ L, int NL, int NE, int TOPK,
                                                               int* __restrict__ PICK, float* __restrict__ WTS, int SLOTS,
                                                               int shared) {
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
    float top = 0.0f, total = 0.0f, mine = 0.0f;
    int pick = 0;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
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
        const float ex = tf_exp(__fsub_rn(bv, top));
        total = __fadd_rn(total, ex);
        if (threadIdx.x == k) {
            mine = ex;
            pick = bi;
        }
    }
    if (threadIdx.x < TOPK) {
        PICK[static_cast<long long>(r) * SLOTS + threadIdx.x] = pick;
        WTS[static_cast<long long>(r) * SLOTS + threadIdx.x] = rbf(__fdiv_rn(mine, total));
    }
    if (shared && threadIdx.x == 0) {
        PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
        WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(row[NE])));
    }
}

// 1 warp per row (4 rows/CTA, zero __syncthreads, zero SMEM) for NE <= 256 and TOPK <= 32, bit-exact to tf_route_topk.
extern "C" __global__ void __launch_bounds__(128) tf_route_topk_w32(const float* __restrict__ L, int R, int NL, int NE,
                                                                    int TOPK, int* __restrict__ PICK,
                                                                    float* __restrict__ WTS, int SLOTS, int shared) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= R) return;
    const float* row = L + static_cast<long long>(r) * NL;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = lane + j * 32;
        v[j] = i < NE ? row[i] : -INFINITY;
    }
    float top = 0.0f, total = 0.0f, mine = 0.0f;
    int pick = 0;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = lane + j * 32;
            if (v[j] > bv || (v[j] == bv && i < bi)) {
                bv = v[j];
                bi = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (k == 0) top = bv;
        if ((bi & 31) == lane) {
            const int j = bi >> 5;
#pragma unroll
            for (int q = 0; q < 8; ++q)
                if (q == j) v[q] = -INFINITY;
        }
        const float ex = tf_exp(__fsub_rn(bv, top));
        total = __fadd_rn(total, ex);
        if (lane == k) {
            mine = ex;
            pick = bi;
        }
    }
    if (lane < TOPK) {
        PICK[static_cast<long long>(r) * SLOTS + lane] = pick;
        WTS[static_cast<long long>(r) * SLOTS + lane] = rbf(__fdiv_rn(mine, total));
    }
    if (shared && lane == 0) {
        PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
        WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(row[NE])));
    }
}

namespace tf_route_tc {

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
#define TF_ROUTE_TC 1
#else
#define TF_ROUTE_TC 0
#endif

constexpr int BM = 128;
constexpr int BN = 256;
constexpr int BK = 64;
constexpr int A_STG = BM * BK * 2;          // 16,384 B (128 rows x 64 bf16, SW128)
constexpr int B_STG = BN * BK * 2;          // 32,768 B (256 experts x 64 bf16, SW128)
constexpr int S_A0 = 0;
constexpr int S_B0 = S_A0 + A_STG;          // 16,384 B
constexpr int S_A1 = S_B0 + B_STG;          // 49,152 B
constexpr int S_B1 = S_A1 + A_STG;          // 65,536 B
constexpr int S_BAR = S_B1 + B_STG;         // 98,304 B (96 KiB)
constexpr int NBAR = 5;                     // b_full[2], b_empty[2], b_done
constexpr int SMEM = S_BAR + NBAR * 8 + 24; // 98,368 B -> 2 CTAs/SM (2 * 99.4 KiB < 227 KiB)
constexpr int THREADS = 160;                // 4 loader/epilogue warps (128) + 1 MMA warp (32)
constexpr uint32_t TM_COLS = 256;           // 256 TMEM cols -> exact 2 CTAs/SM on Thor (512 cols/SM)
static_assert((S_A0 & 1023) == 0 && (S_B0 & 1023) == 0 && (S_A1 & 1023) == 0 && (S_B1 & 1023) == 0,
              "SW128 buffers must be 1024B aligned");
static_assert(2 * (SMEM + 1024) <= 227 * 1024, "two fused router CTAs per SM on Thor");

#if TF_ROUTE_TC
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void bar_init(uint32_t b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t b) {
    asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared::cta.b64 st, [%0];\n\t}\n" ::"r"(b) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t parity) {
    uint32_t ok;
    do {
        asm volatile(
            "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
            : "=r"(ok) : "r"(b), "r"(parity) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
__device__ __forceinline__ void proxy_fence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void tc_before() { asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void tc_after() { asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void tm_alloc(uint32_t dst, uint32_t cols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(dst), "r"(cols)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void tm_dealloc(uint32_t t, uint32_t cols) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(t), "r"(cols) : "memory");
}
__device__ __forceinline__ void ld32(uint32_t t, uint32_t (&v)[32]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
          "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=r"(v[16]),
          "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), "=r"(v[24]),
          "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
        : "r"(t) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void mma_s(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
    asm volatile(
        "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e "
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(d),
        "l"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void commit_e(uint32_t b) {
    asm volatile(
        "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t@e "
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}\n" ::"r"(b) : "memory");
}
__device__ constexpr uint32_t idesc_bf16(uint32_t n) {
    return (1u << 4) | (1u << 7) | (1u << 10) | ((n >> 3) << 17) | ((128u >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc128_km(uint32_t addr) {
    return (uint64_t)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | ((uint64_t)(1024u >> 4) << 32) | (1ull << 46) |
           (2ull << 61);
}

__device__ __forceinline__ void bar_expect(uint32_t b, uint32_t bytes) {
    asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n\t}\n" ::"r"(b),
                 "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ uint64_t evict_last_rt() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}
__device__ __forceinline__ void tma2d_hint_rt(uint32_t dst, const void* m, int x, int y, uint32_t b, uint64_t policy) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(dst),
        "l"(m), "r"(x), "r"(y), "r"(b), "l"(policy)
        : "memory");
}
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}
__device__ __forceinline__ void st_cs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ uint32_t bf16x2_absmax_rt(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a & 0x7FFF7FFFu), "r"(b & 0x7FFF7FFFu));
    return r;
}
__device__ __forceinline__ float blk16_bf16_absmax_rt(const uint4& a, const uint4& b) {
    const uint32_t m0 = bf16x2_absmax_rt(a.x, a.y);
    const uint32_t m1 = bf16x2_absmax_rt(a.z, a.w);
    const uint32_t m2 = bf16x2_absmax_rt(b.x, b.y);
    const uint32_t m3 = bf16x2_absmax_rt(b.z, b.w);
    uint32_t m01, m23, m;
    asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m01) : "r"(m0), "r"(m1));
    asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m23) : "r"(m2), "r"(m3));
    asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m) : "r"(m01), "r"(m23));
    return fmaxf(__uint_as_float(m << 16), __uint_as_float(m & 0xFFFF0000u));
}
__device__ __forceinline__ uint32_t cvt_e2m1x2_rt(float lo_val, float hi_val) {
    uint32_t out;
    asm("{\n\t.reg .b8 q;\n\tcvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n\tcvt.u32.u8 %0, q;\n\t}\n"
        : "=r"(out)
        : "f"(hi_val), "f"(lo_val));
    return out;
}
__device__ __forceinline__ uint32_t cvt_e4m3_byte_rt(float v) {
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(h) : "f"(0.0f), "f"(v));
    return static_cast<uint32_t>(h & 0xFFu);
}
__device__ __forceinline__ float e4m3_to_f32_rt(uint32_t b) {
    const uint32_t t = ((b & 0x7Fu) << 4) | ((b & 0x80u) << 8);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
    return __uint_as_float(r << 16);
}
#endif

// v12 Track M2 persistent 3-stage TMA Route+TopK+NVFP4-Quant constants (20 CTAs = 1 CTA/SM, 512 TMEM cols = 2x256 D):
//   W0..3:   EPI  (4 warps = 128 threads: Top-8 softmax -> PICK[0..TOPK-1], WTS[0..TOPK-1]; warp%4 == ew for tcgen05 TMEM!)
//   W4..7:   SHW  (4 warps = 128 threads: shared_acc directly from A_smem -> PICK[TOPK], WTS[TOPK])
//   W8..15:  QUANT (8 warps: quantizes L2-hot 128-row X tile -> XQ/XSF/XINVGS, 100% bit-exact to quant_rows_impl!)
//   W16:     TMAW (2D TMA SWIZZLE_128B box={64,128} for X + 2x box={64,128} for W, L2::evict_last)
//   W17:     MMAW (tcgen05 BF16 MMA into double-buffered TMEM D0/D1)
[[maybe_unused]] constexpr int V12_EPI0 = 0;
[[maybe_unused]] constexpr int V12_SHW0 = 4;
[[maybe_unused]] constexpr int V12_QUANT0 = 8;
[[maybe_unused]] constexpr int V12_QW = 8;
[[maybe_unused]] constexpr int V12_TMAW = 16;
[[maybe_unused]] constexpr int V12_MMAW = 17;
constexpr int V12_STAGES = 3;
constexpr int V12_STAGE_B = A_STG + B_STG;                               // 49,152 B (48 KiB)
constexpr int V12_S_BAR = V12_STAGES * V12_STAGE_B;                      // 147,456 B (144 KiB)
constexpr int V12_NBAR = 2 * V12_STAGES + 4;                             // b_full[3], b_empty[3], b_dfull[2], b_dempty[2]
constexpr int V12_SMEM = V12_S_BAR + V12_NBAR * 8 + 48;                  // 147,584 B (144.1 KiB <= 227 KiB)
constexpr int V12_THREADS = (V12_MMAW + 1) * 32;                         // 18 warps = 576 threads
[[maybe_unused]] constexpr uint32_t V12_TM_COLS = 512;                   // 2 x 256 TMEM cols (double-buffered D!)
static_assert((V12_EPI0 & 3) == 0, "tcgen05 TMEM requires EPI warp_id % 4 == quarter");
static_assert((V12_STAGE_B & 1023) == 0 && (V12_S_BAR & 1023) == 0, "v12 SW128 stages 1024B aligned");
static_assert(V12_SMEM + 1024 <= 227 * 1024, "v12 fused route+quant fits in 227 KiB");

}  // namespace tf_route_tc

// sm_110a tcgen05 fused Router GEMM (M=128, N=256, 256 TMEM cols = 2 CTAs/SM) + Top-8 Softmax + shared gate.
// Eliminates 2.34 GB router_l DRAM traffic and standalone topk_w32 launch; zero register spills via 8 x ld32 streaming.
extern "C" __global__ void __launch_bounds__(tf_route_tc::THREADS, 2)
    tf_thor_route_topk_tc(const __nv_bfloat16* __restrict__ X, int x_ld, const __nv_bfloat16* __restrict__ W,
                          int* __restrict__ PICK, float* __restrict__ WTS, int M, int D, int NE, int TOPK, int SLOTS,
                          int shared) {
    using namespace tf_route_tc;
#if TF_ROUTE_TC
    extern __shared__ __align__(1024) unsigned char sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int nstages = D / BK;
    if (nstages <= 0) return;

    const uint32_t base = su32(sm);
    const uint32_t b_full = base + S_BAR;
    const uint32_t b_empty = b_full + 16;
    const uint32_t b_done = b_empty + 16;
    uint32_t* slot = reinterpret_cast<uint32_t*>(sm + S_BAR + NBAR * 8);

    if (tid == 0) {
        bar_init(b_full + 0, 4);
        bar_init(b_full + 8, 4);
        bar_init(b_empty + 0, 1);
        bar_init(b_empty + 8, 1);
        bar_init(b_done, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == 4) tm_alloc(su32(slot), TM_COLS);
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = *slot;

    if (warp < 4) {
        const int r_in = lane >> 3, col8 = lane & 7;
        auto issue_stage = [&](int st) {
            const int buf = st & 1;
            const int k0 = st * BK;
            const uint32_t a_base = base + (buf ? S_A1 : S_A0);
            const uint32_t b_base = base + (buf ? S_B1 : S_B0);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int n = warp * 32 + i * 4 + r_in;
                const int r = m0 + n;
                const bool ok = r < M;
                cp16z(a_base + n * 128 + ((col8 ^ (n & 7)) << 4),
                      X + static_cast<long long>(ok ? r : 0) * x_ld + k0 + col8 * 8, ok);
            }
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int n = warp * 64 + i * 4 + r_in;
                const bool ok = n < NE;
                cp16z(b_base + n * 128 + ((col8 ^ (n & 7)) << 4),
                      W + static_cast<long long>(ok ? n : 0) * D + k0 + col8 * 8, ok);
            }
            cp_commit();
        };

        float shared_acc = 0.0f;
        const int row_r = m0 + tid;
        const bool row_ok = row_r < M;
        const int sw = tid & 7;

        issue_stage(0);
        for (int st = 0; st < nstages; ++st) {
            const int buf = st & 1;
            if (st + 1 < nstages) {
                const int ns = st + 1;
                if (ns >= 2) bar_wait(b_empty + 8 * (ns & 1), ((ns >> 1) & 1) ^ 1);
                issue_stage(ns);
                cp_wait1();
            } else {
                cp_wait0();
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(b_full + 8 * buf);

            // Compute shared-expert gate dot product directly from staged A_smem (hidden behind tcgen05 MMA!).
            if (shared && row_ok) {
                const unsigned char* a_row = sm + (buf ? S_A1 : S_A0) + tid * 128;
                const __nv_bfloat16* w_sh = W + static_cast<long long>(NE) * D + st * BK;
#pragma unroll
                for (int c8 = 0; c8 < 8; ++c8) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(a_row + ((c8 ^ sw) << 4));
                    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_sh + c8 * 8));
                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        shared_acc = __fmaf_rn(__uint_as_float(xw[j] << 16), __uint_as_float(ww[j] << 16), shared_acc);
                        shared_acc = __fmaf_rn(__uint_as_float(xw[j] & 0xFFFF0000u),
                                               __uint_as_float(ww[j] & 0xFFFF0000u), shared_acc);
                    }
                }
            }
        }

        // Wait for MMA completion, stream 8 x 32 logits from TMEM directly into sorted Top-8 registers (0 spills!).
        bar_wait(b_done, 0);
        tc_after();
        const uint32_t tD = tm + ((uint32_t)(32 * warp) << 16);
        float best_v[8];
        int best_i[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            best_v[k] = -INFINITY;
            best_i[k] = 0x7fffffff;
        }
#pragma unroll 1
        for (int c = 0; c < 8; ++c) {
            uint32_t raw[32];
            ld32(tD + 32 * c, raw);
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int idx = 32 * c + j;
                if (idx < NE) {
                    const float v = __uint_as_float(raw[j]);
                    if (v > best_v[7] || (v == best_v[7] && idx < best_i[7])) {
                        best_v[7] = v;
                        best_i[7] = idx;
#pragma unroll
                        for (int k = 6; k >= 0; --k) {
                            if (best_v[k + 1] > best_v[k] ||
                                (best_v[k + 1] == best_v[k] && best_i[k + 1] < best_i[k])) {
                                const float tv = best_v[k];
                                best_v[k] = best_v[k + 1];
                                best_v[k + 1] = tv;
                                const int ti = best_i[k];
                                best_i[k] = best_i[k + 1];
                                best_i[k + 1] = ti;
                            }
                        }
                    }
                }
            }
        }

        if (row_ok) {
            const float top = best_v[0];
            float ex[8];
            float total = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < TOPK) {
                    ex[k] = tf_exp(__fsub_rn(best_v[k], top));
                    total = __fadd_rn(total, ex[k]);
                }
            }
            int* pick_row = PICK + static_cast<long long>(row_r) * SLOTS;
            float* wts_row = WTS + static_cast<long long>(row_r) * SLOTS;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < TOPK) {
                    pick_row[k] = best_i[k];
                    wts_row[k] = rbf(__fdiv_rn(ex[k], total));
                }
            }
            if (shared) {
                pick_row[TOPK] = NE;
                wts_row[TOPK] = rbf(tf_sigmoid(rbf(shared_acc)));
            }
        }
    } else {
        const uint32_t id_bf16 = idesc_bf16(BN);
        for (int st = 0; st < nstages; ++st) {
            const int buf = st & 1;
            bar_wait(b_full + 8 * buf, (st >> 1) & 1);
            tc_after();
            const uint32_t a_base = base + (buf ? S_A1 : S_A0);
            const uint32_t b_base = base + (buf ? S_B1 : S_B0);
#pragma unroll
            for (int k = 0; k < BK / 16; ++k) {
                mma_s(tm, sdesc128_km(a_base + k * 32), sdesc128_km(b_base + k * 32), id_bf16,
                      (st > 0 || k > 0) ? 1u : 0u);
            }
            if (st + 1 < nstages) {
                commit_e(b_empty + 8 * buf);
            } else {
                commit_e(b_done);
            }
        }
    }

    tc_before();
    __syncthreads();
    tc_after();
    if (warp == 4) tm_dealloc(tm, TM_COLS);
#else
    // Non-sm_110a safe fallback (exact dot product + Top-8 softmax, never traps).
    const int r = static_cast<int>(blockIdx.x) * BM + static_cast<int>(threadIdx.x);
    if (threadIdx.x >= BM || r >= M) return;
    const __nv_bfloat16* xr = X + static_cast<long long>(r) * x_ld;
    float best_v[8];
    int best_i[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        best_v[k] = -INFINITY;
        best_i[k] = 0x7fffffff;
    }
    for (int e = 0; e < NE; ++e) {
        const __nv_bfloat16* wr = W + static_cast<long long>(e) * D;
        float acc = 0.0f;
        for (int k = 0; k < D; ++k) acc = __fmaf_rn(bf(xr[k]), bf(wr[k]), acc);
        if (acc > best_v[7] || (acc == best_v[7] && e < best_i[7])) {
            best_v[7] = acc;
            best_i[7] = e;
#pragma unroll
            for (int k = 6; k >= 0; --k) {
                if (best_v[k + 1] > best_v[k] || (best_v[k + 1] == best_v[k] && best_i[k + 1] < best_i[k])) {
                    const float tv = best_v[k]; best_v[k] = best_v[k + 1]; best_v[k + 1] = tv;
                    const int ti = best_i[k]; best_i[k] = best_i[k + 1]; best_i[k + 1] = ti;
                }
            }
        }
    }
    const float top = best_v[0];
    float ex[8], total = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < TOPK) {
            ex[k] = tf_exp(__fsub_rn(best_v[k], top));
            total = __fadd_rn(total, ex[k]);
        }
    }
    int* pick_row = PICK + static_cast<long long>(r) * SLOTS;
    float* wts_row = WTS + static_cast<long long>(r) * SLOTS;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < TOPK) {
            pick_row[k] = best_i[k];
            wts_row[k] = rbf(__fdiv_rn(ex[k], total));
        }
    }
    if (shared) {
        const __nv_bfloat16* wr = W + static_cast<long long>(NE) * D;
        float acc = 0.0f;
        for (int k = 0; k < D; ++k) acc = __fmaf_rn(bf(xr[k]), bf(wr[k]), acc);
        pick_row[TOPK] = NE;
        wts_row[TOPK] = rbf(tf_sigmoid(rbf(acc)));
    }
#endif
}

// v12 Track M2: Single 20-CTA Persistent 3-Stage TMA Fused Route + Top-8 Softmax + NVFP4 Activation Quantization.
// Computes exact BF16 tcgen05 router logits + Top-8 softmax + shared_acc AND immediately quantizes the L2-hot 128-row
// X tile into (XQ, XSF, XINVGS) overlapped with the next tile's TMA+MMA (100% bit-exact to route_topk_tc + quant_nvfp4_rows!).
// Pass XQ == nullptr to run routing only without quantization.
extern "C" __global__ void __launch_bounds__(tf_route_tc::V12_THREADS, 1)
    tf_thor_route_quant_v12(const __nv_bfloat16* __restrict__ X, int x_ld, const __nv_bfloat16* __restrict__ W,
                            int* __restrict__ PICK, float* __restrict__ WTS, uint8_t* __restrict__ XQ,
                            uint8_t* __restrict__ XSF, float* __restrict__ XINVGS, int M, int D, int NE, int TOPK,
                            int SLOTS, int shared, const __grid_constant__ CUtensorMap tmx_x,
                            const __grid_constant__ CUtensorMap tmx_w) {
    using namespace tf_route_tc;
#if TF_ROUTE_TC
    extern __shared__ __align__(1024) unsigned char sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nstages = D / BK;
    const int ntiles = (M + BM - 1) / BM;
    if (nstages <= 0 || ntiles <= 0) return;

    const bool do_quant = (XQ != nullptr && XSF != nullptr && XINVGS != nullptr);
    const uint32_t base = su32(sm);
    const uint32_t b_full = base + V12_S_BAR;
    const uint32_t b_empty = b_full + 8 * V12_STAGES;
    const uint32_t b_dfull = b_empty + 8 * V12_STAGES;
    const uint32_t b_dempty = b_dfull + 8 * 2;
    uint32_t* slot = reinterpret_cast<uint32_t*>(sm + V12_S_BAR + V12_NBAR * 8);

    if (tid == 0) {
        for (int i = 0; i < V12_STAGES; ++i) {
            bar_init(b_full + 8 * i, 1);
            bar_init(b_empty + 8 * i, shared ? 5 : 1);
        }
        for (int i = 0; i < 2; ++i) {
            bar_init(b_dfull + 8 * i, 1);
            bar_init(b_dempty + 8 * i, 4 + (do_quant ? V12_QW : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == V12_MMAW) tm_alloc(su32(slot), V12_TM_COLS);
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = *slot;

    if (warp == V12_TMAW) {
        // W16 (TMAW): 3-stage 2D TMA SWIZZLE_128B for X (box={64,128}) + W (2 x box={64,128}), L2::evict_last!
        if (lane == 0) {
            const uint64_t pol_keep = evict_last_rt();
            int si = 0;
            for (int t = static_cast<int>(blockIdx.x); t < ntiles; t += static_cast<int>(gridDim.x)) {
                const int m0 = t * BM;
                for (int st = 0; st < nstages; ++st, ++si) {
                    const int buf = si % V12_STAGES;
                    bar_wait(b_empty + 8 * buf, ((si / V12_STAGES) & 1) ^ 1);
                    const uint32_t fb = b_full + 8 * buf;
                    const uint32_t a_base = base + static_cast<uint32_t>(buf * V12_STAGE_B);
                    const uint32_t b_base = a_base + A_STG;
                    bar_expect(fb, static_cast<uint32_t>(A_STG + B_STG));
                    tma2d_hint_rt(a_base, &tmx_x, st * BK, m0, fb, pol_keep);
                    tma2d_hint_rt(b_base, &tmx_w, st * BK, 0, fb, pol_keep);
                    tma2d_hint_rt(b_base + 16384u, &tmx_w, st * BK, 128, fb, pol_keep);
                }
            }
        }
    } else if (warp == V12_MMAW) {
        // W17 (MMAW): tcgen05 BF16 MMA across 3-stage SMEM into double-buffered TMEM D0/D1 (512 cols)!
        const uint32_t id_bf16 = idesc_bf16(BN);
        int si = 0, ti = 0;
        for (int t = static_cast<int>(blockIdx.x); t < ntiles; t += static_cast<int>(gridDim.x), ++ti) {
            const int db = ti & 1;
            bar_wait(b_dempty + 8 * db, ((ti >> 1) & 1) ^ 1);
            const uint32_t d_tm = tm + static_cast<uint32_t>(db * 256);
            for (int st = 0; st < nstages; ++st, ++si) {
                const int buf = si % V12_STAGES;
                bar_wait(b_full + 8 * buf, (si / V12_STAGES) & 1);
                tc_after();
                const uint32_t a_base = base + static_cast<uint32_t>(buf * V12_STAGE_B);
                const uint32_t b_base = a_base + A_STG;
#pragma unroll
                for (int k = 0; k < BK / 16; ++k) {
                    mma_s(d_tm, sdesc128_km(a_base + k * 32), sdesc128_km(b_base + k * 32), id_bf16,
                          (st > 0 || k > 0) ? 1u : 0u);
                }
                commit_e(b_empty + 8 * buf);
            }
            commit_e(b_dfull + 8 * db);
        }
    } else if (warp < V12_EPI0 + 4) {
        // W0..3 (EPI): 4 warps = 128 threads (warp%4 == ew for tcgen05 TMEM!), 8 x ld32 -> exact Top-8 softmax!
        const int ew = warp - V12_EPI0;
        const int row_in_tile = ew * 32 + lane;
        const uint32_t t_lane = (static_cast<uint32_t>(32 * ew) << 16);
        int ti = 0;
        for (int t = static_cast<int>(blockIdx.x); t < ntiles; t += static_cast<int>(gridDim.x), ++ti) {
            const int db = ti & 1;
            const int row_r = t * BM + row_in_tile;
            const bool row_ok = row_r < M;
            bar_wait(b_dfull + 8 * db, (ti >> 1) & 1);
            tc_after();
            const uint32_t tD = tm + static_cast<uint32_t>(db * 256) + t_lane;
            float best_v[8];
            int best_i[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                best_v[k] = -INFINITY;
                best_i[k] = 0x7fffffff;
            }
#pragma unroll 1
            for (int c = 0; c < 8; ++c) {
                uint32_t raw[32];
                ld32(tD + 32 * c, raw);
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int idx = 32 * c + j;
                    if (idx < NE) {
                        const float v = __uint_as_float(raw[j]);
                        if (v > best_v[7] || (v == best_v[7] && idx < best_i[7])) {
                            best_v[7] = v;
                            best_i[7] = idx;
#pragma unroll
                            for (int k = 6; k >= 0; --k) {
                                if (best_v[k + 1] > best_v[k] ||
                                    (best_v[k + 1] == best_v[k] && best_i[k + 1] < best_i[k])) {
                                    const float tv = best_v[k];
                                    best_v[k] = best_v[k + 1];
                                    best_v[k + 1] = tv;
                                    const int ti_ = best_i[k];
                                    best_i[k] = best_i[k + 1];
                                    best_i[k + 1] = ti_;
                                }
                            }
                        }
                    }
                }
            }
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(b_dempty + 8 * db);

            if (row_ok) {
                const float top = best_v[0];
                float ex[8];
                float total = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < TOPK) {
                        ex[k] = tf_exp(__fsub_rn(best_v[k], top));
                        total = __fadd_rn(total, ex[k]);
                    }
                }
                int* pick_row = PICK + static_cast<long long>(row_r) * SLOTS;
                float* wts_row = WTS + static_cast<long long>(row_r) * SLOTS;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < TOPK) {
                        pick_row[k] = best_i[k];
                        wts_row[k] = rbf(__fdiv_rn(ex[k], total));
                    }
                }
            }
        }
    } else if (warp < V12_SHW0 + 4) {
        // W4..7 (SHW): 4 dedicated shared-expert gate warps (1 thread/row), overlapped with MMA on A_smem[buf]!
        if (shared) {
            const int sw_w = warp - V12_SHW0;
            const int row_in_tile = sw_w * 32 + lane;
            const int sw = row_in_tile & 7;
            const __nv_bfloat16* const w_sh_base = W + static_cast<long long>(NE) * D;
            int si = 0;
            for (int t = static_cast<int>(blockIdx.x); t < ntiles; t += static_cast<int>(gridDim.x)) {
                const int row_r = t * BM + row_in_tile;
                const bool row_ok = row_r < M;
                float shared_acc = 0.0f;
                for (int st = 0; st < nstages; ++st, ++si) {
                    const int buf = si % V12_STAGES;
                    bar_wait(b_full + 8 * buf, (si / V12_STAGES) & 1);
                    if (row_ok) {
                        const unsigned char* a_row = sm + buf * V12_STAGE_B + row_in_tile * 128;
                        const __nv_bfloat16* w_sh = w_sh_base + st * BK;
#pragma unroll
                        for (int c8 = 0; c8 < 8; ++c8) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(a_row + ((c8 ^ sw) << 4));
                            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_sh + c8 * 8));
                            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                shared_acc =
                                    __fmaf_rn(__uint_as_float(xw[j] << 16), __uint_as_float(ww[j] << 16), shared_acc);
                                shared_acc = __fmaf_rn(__uint_as_float(xw[j] & 0xFFFF0000u),
                                                       __uint_as_float(ww[j] & 0xFFFF0000u), shared_acc);
                            }
                        }
                    }
                    __syncwarp();
                    if (lane == 0) bar_arrive(b_empty + 8 * buf);
                }
                if (row_ok) {
                    PICK[static_cast<long long>(row_r) * SLOTS + TOPK] = NE;
                    WTS[static_cast<long long>(row_r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(shared_acc)));
                }
            }
        }
    } else {
        // W8..15 (QUANT): 8 warps quantizing L2-hot 128-row X tile -> (XQ, XSF, XINVGS), 100% bit-exact to quant_rows_impl!
        if (do_quant) {
            constexpr int ROWS_PER_QW = BM / V12_QW;  // 16 rows per warp
            const int qw = warp - V12_QUANT0;
            const int nblk = D >> 4;
            int ti = 0;
            for (int t = static_cast<int>(blockIdx.x); t < ntiles; t += static_cast<int>(gridDim.x), ++ti) {
                const int db = ti & 1;
                const int r_base = t * BM + qw * ROWS_PER_QW;
                bar_wait(b_dfull + 8 * db, (ti >> 1) & 1);
                if (nblk <= 128) {
#pragma unroll 1
                    for (int ri = 0; ri < ROWS_PER_QW; ++ri) {
                        const int r = r_base + ri;
                        if (r >= M) break;
                        const __nv_bfloat16* const xrow = X + static_cast<size_t>(r) * x_ld;
                        uint4 v0[4], v1[4];
                        float bmax[4];
                        float amax = 0.0f;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int blk = b * 32 + lane;
                            if (blk < nblk) {
                                const __nv_bfloat16* p = xrow + blk * 16;
                                v0[b] = ld_cs_u4(p);
                                v1[b] = ld_cs_u4(p + 8);
                                const float m = blk16_bf16_absmax_rt(v0[b], v1[b]);
                                bmax[b] = m;
                                amax = fmaxf(amax, m);
                            } else {
                                bmax[b] = 0.0f;
                            }
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                        const float gs = amax > 0.0f ? __fdividef(448.0f * 6.0f, amax) : 0.0f;
                        const float gs_div6 = gs * (1.0f / 6.0f);
                        const float inv_gs = amax > 0.0f ? (amax * (1.0f / (448.0f * 6.0f))) : 0.0f;
                        if (lane == 0) __stcs(&XINVGS[r], inv_gs);
                        uint8_t* const qrow = XQ + static_cast<size_t>(r) * (D >> 1);
                        uint8_t* const sfrow = XSF + static_cast<size_t>(r) * nblk;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int blk = b * 32 + lane;
                            if (blk < nblk) {
                                const uint32_t sf8 = cvt_e4m3_byte_rt(bmax[b] * gs_div6);
                                const float sff = e4m3_to_f32_rt(sf8);
                                const float mul = sff != 0.0f ? __fdividef(gs, sff) : 0.0f;
                                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0[b]);
                                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1[b]);
                                uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const float2 f0 = __bfloat1622float2(p0[i]);
                                    const float2 f1 = __bfloat1622float2(p1[i]);
                                    w0 |= cvt_e2m1x2_rt(f0.x * mul, f0.y * mul) << (8 * i);
                                    w1 |= cvt_e2m1x2_rt(f1.x * mul, f1.y * mul) << (8 * i);
                                }
                                st_cs_u2(qrow + blk * 8, make_uint2(w0, w1));
                                __stcs(sfrow + blk, static_cast<uint8_t>(sf8));
                            }
                        }
                    }
                } else {
#pragma unroll 1
                    for (int ri = 0; ri < ROWS_PER_QW; ++ri) {
                        const int r = r_base + ri;
                        if (r >= M) break;
                        const __nv_bfloat16* const xrow = X + static_cast<size_t>(r) * x_ld;
                        float amax = 0.0f;
                        for (int blk = lane; blk < nblk; blk += 32) {
                            const uint4 a = __ldg(reinterpret_cast<const uint4*>(xrow + blk * 16));
                            const uint4 b = __ldg(reinterpret_cast<const uint4*>(xrow + blk * 16 + 8));
                            amax = fmaxf(amax, blk16_bf16_absmax_rt(a, b));
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                        const float gs = amax > 0.0f ? __fdividef(448.0f * 6.0f, amax) : 0.0f;
                        const float gs_div6 = gs * (1.0f / 6.0f);
                        const float inv_gs = amax > 0.0f ? (amax * (1.0f / (448.0f * 6.0f))) : 0.0f;
                        if (lane == 0) __stcs(&XINVGS[r], inv_gs);
                        uint8_t* const qrow = XQ + static_cast<size_t>(r) * (D >> 1);
                        uint8_t* const sfrow = XSF + static_cast<size_t>(r) * nblk;
                        for (int blk = lane; blk < nblk; blk += 32) {
                            const uint4 a = ld_cs_u4(xrow + blk * 16);
                            const uint4 b = ld_cs_u4(xrow + blk * 16 + 8);
                            const float bm = blk16_bf16_absmax_rt(a, b);
                            const uint32_t sf8 = cvt_e4m3_byte_rt(bm * gs_div6);
                            const float sff = e4m3_to_f32_rt(sf8);
                            const float mul = sff != 0.0f ? __fdividef(gs, sff) : 0.0f;
                            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a);
                            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&b);
                            uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float2 f0 = __bfloat1622float2(p0[i]);
                                const float2 f1 = __bfloat1622float2(p1[i]);
                                w0 |= cvt_e2m1x2_rt(f0.x * mul, f0.y * mul) << (8 * i);
                                w1 |= cvt_e2m1x2_rt(f1.x * mul, f1.y * mul) << (8 * i);
                            }
                            st_cs_u2(qrow + blk * 8, make_uint2(w0, w1));
                            __stcs(sfrow + blk, static_cast<uint8_t>(sf8));
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) bar_arrive(b_dempty + 8 * db);
            }
        }
    }

    tc_before();
    __syncthreads();
    tc_after();
    if (warp == V12_MMAW) tm_dealloc(tm, V12_TM_COLS);
#else
    (void)X; (void)x_ld; (void)W; (void)PICK; (void)WTS; (void)XQ; (void)XSF; (void)XINVGS;
    (void)M; (void)D; (void)NE; (void)TOPK; (void)SLOTS; (void)shared; (void)tmx_x; (void)tmx_w;
    __trap();
#endif
}

// ==============================================================================================================
// v13 Track V13-F4: Fused Route + NVFP4 Quant + Tile Plan-Rank (`tf_thor_route_quant_plan_v13`) + Finalize
//   - Computes exact PICK, WTS, XQ, XSF, XINVGS AND intra-tile ascending-pair RANK + per-tile HIST while
//     `best_i[0..TOPK-1]` are STILL IN REGISTERS inside W0..3 (EPI, static_assert((V12_EPI0 & 3) == 0))!
//   - Eliminates the entire `plan_rank` kernel launch and global `PICK` re-read (~40 layers x 1 launch + 46 MB)!
//   - Paired with `tf_thor_plan_offsets_v13` + `tf_thor_plan_scatter_v13` -> 100% BIT-EXACT `members`/`items`/`counts`!
// ==============================================================================================================
extern "C" __global__ void __launch_bounds__(tf_route_tc::V12_THREADS, 1)
    tf_thor_route_quant_plan_v13(const __nv_bfloat16* __restrict__ X, int x_ld, const __nv_bfloat16* __restrict__ W,
                                 int* __restrict__ PICK, float* __restrict__ WTS, uint8_t* __restrict__ XQ,
                                 uint8_t* __restrict__ XSF, float* __restrict__ XINVGS, int* __restrict__ RANK,
                                 int* __restrict__ HIST, int E_plan, int M, int D, int NE, int TOPK, int SLOTS,
                                 int shared, const __grid_constant__ CUtensorMap tmx_x,
                                 const __grid_constant__ CUtensorMap tmx_w) {
    using namespace tf_route_tc;
    static_assert((V12_EPI0 & 3) == 0, "tcgen05 TMEM requires EPI warp_id % 4 == quarter");
#if TF_ROUTE_TC
    constexpr int PLAN_MAX_E = 520;
    constexpr int PLAN_MAX_SLOTS = 12;
    extern __shared__ __align__(1024) unsigned char sm[];
    __shared__ int tile_cnt[PLAN_MAX_E];
    __shared__ int tile_pk[BM * PLAN_MAX_SLOTS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nstages = D / BK;
    const int ntiles = (M + BM - 1) / BM;
    if (nstages <= 0 || ntiles <= 0) return;

    const bool do_quant = (XQ != nullptr && XSF != nullptr && XINVGS != nullptr);
    const bool do_plan =
        (RANK != nullptr && HIST != nullptr && E_plan > 0 && E_plan <= PLAN_MAX_E && SLOTS > 0 && SLOTS <= PLAN_MAX_SLOTS);
    const uint32_t base = su32(sm);
    const uint32_t b_full = base + V12_S_BAR;
    const uint32_t b_empty = b_full + 8 * V12_STAGES;
    const uint32_t b_dfull = b_empty + 8 * V12_STAGES;
    const uint32_t b_dempty = b_dfull + 8 * 2;
    uint32_t* slot = reinterpret_cast<uint32_t*>(sm + V12_S_BAR + V12_NBAR * 8);

    if (tid == 0) {
        for (int i = 0; i < V12_STAGES; ++i) {
            bar_init(b_full + 8 * i, 1);
            bar_init(b_empty + 8 * i, shared ? 5 : 1);
        }
        for (int i = 0; i < 2; ++i) {
            bar_init(b_dfull + 8 * i, 1);
            bar_init(b_dempty + 8 * i, 4 + (do_quant ? V12_QW : 0));
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == V12_MMAW) tm_alloc(su32(slot), V12_TM_COLS);
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = *slot;

    if (warp == V12_TMAW) {
        if (lane == 0) {
            const uint64_t pol_keep = evict_last_rt();
            int si = 0;
            for (int t = static_cast<int>(blockIdx.x); t < ntiles; t += static_cast<int>(gridDim.x)) {
                const int m0 = t * BM;
                for (int st = 0; st < nstages; ++st, ++si) {
                    const int buf = si % V12_STAGES;
                    bar_wait(b_empty + 8 * buf, ((si / V12_STAGES) & 1) ^ 1);
                    const uint32_t fb = b_full + 8 * buf;
                    const uint32_t a_base = base + static_cast<uint32_t>(buf * V12_STAGE_B);
                    const uint32_t b_base = a_base + A_STG;
                    bar_expect(fb, static_cast<uint32_t>(A_STG + B_STG));
                    tma2d_hint_rt(a_base, &tmx_x, st * BK, m0, fb, pol_keep);
                    tma2d_hint_rt(b_base, &tmx_w, st * BK, 0, fb, pol_keep);
                    tma2d_hint_rt(b_base + 16384u, &tmx_w, st * BK, 128, fb, pol_keep);
                }
            }
        }
    } else if (warp == V12_MMAW) {
        const uint32_t id_bf16 = idesc_bf16(BN);
        int si = 0, ti = 0;
        for (int t = static_cast<int>(blockIdx.x); t < ntiles; t += static_cast<int>(gridDim.x), ++ti) {
            const int db = ti & 1;
            bar_wait(b_dempty + 8 * db, ((ti >> 1) & 1) ^ 1);
            const uint32_t d_tm = tm + static_cast<uint32_t>(db * 256);
            for (int st = 0; st < nstages; ++st, ++si) {
                const int buf = si % V12_STAGES;
                bar_wait(b_full + 8 * buf, (si / V12_STAGES) & 1);
                tc_after();
                const uint32_t a_base = base + static_cast<uint32_t>(buf * V12_STAGE_B);
                const uint32_t b_base = a_base + A_STG;
#pragma unroll
                for (int k = 0; k < BK / 16; ++k) {
                    mma_s(d_tm, sdesc128_km(a_base + k * 32), sdesc128_km(b_base + k * 32), id_bf16,
                          (st > 0 || k > 0) ? 1u : 0u);
                }
                commit_e(b_empty + 8 * buf);
            }
            commit_e(b_dfull + 8 * db);
        }
    } else if (warp < V12_EPI0 + 4) {
        const int ew = warp - V12_EPI0;
        const int row_in_tile = ew * 32 + lane;
        const uint32_t t_lane = (static_cast<uint32_t>(32 * ew) << 16);
        int ti = 0;
        for (int t = static_cast<int>(blockIdx.x); t < ntiles; t += static_cast<int>(gridDim.x), ++ti) {
            const int db = ti & 1;
            const int row_r = t * BM + row_in_tile;
            const bool row_ok = row_r < M;
            bar_wait(b_dfull + 8 * db, (ti >> 1) & 1);
            tc_after();
            const uint32_t tD = tm + static_cast<uint32_t>(db * 256) + t_lane;
            float best_v[8];
            int best_i[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                best_v[k] = -INFINITY;
                best_i[k] = 0x7fffffff;
            }
#pragma unroll 1
            for (int c = 0; c < 8; ++c) {
                uint32_t raw[32];
                ld32(tD + 32 * c, raw);
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int idx = 32 * c + j;
                    if (idx < NE) {
                        const float v = __uint_as_float(raw[j]);
                        if (v > best_v[7] || (v == best_v[7] && idx < best_i[7])) {
                            best_v[7] = v;
                            best_i[7] = idx;
#pragma unroll
                            for (int k = 6; k >= 0; --k) {
                                if (best_v[k + 1] > best_v[k] ||
                                    (best_v[k + 1] == best_v[k] && best_i[k + 1] < best_i[k])) {
                                    const float tv = best_v[k];
                                    best_v[k] = best_v[k + 1];
                                    best_v[k + 1] = tv;
                                    const int ti_ = best_i[k];
                                    best_i[k] = best_i[k + 1];
                                    best_i[k + 1] = ti_;
                                }
                            }
                        }
                    }
                }
            }
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(b_dempty + 8 * db);

            if (row_ok) {
                const float top = best_v[0];
                float ex[8];
                float total = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < TOPK) {
                        ex[k] = tf_exp(__fsub_rn(best_v[k], top));
                        total = __fadd_rn(total, ex[k]);
                    }
                }
                int* pick_row = PICK + static_cast<long long>(row_r) * SLOTS;
                float* wts_row = WTS + static_cast<long long>(row_r) * SLOTS;
                int* pk_row = do_plan ? (tile_pk + row_in_tile * SLOTS) : nullptr;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (k < TOPK) {
                        const int bi = best_i[k];
                        pick_row[k] = bi;
                        wts_row[k] = rbf(__fdiv_rn(ex[k], total));
                        if (pk_row != nullptr) pk_row[k] = bi;
                    }
                }
                if (pk_row != nullptr) {
                    if (shared && TOPK < SLOTS) pk_row[TOPK] = NE;
                    for (int k = TOPK + (shared ? 1 : 0); k < SLOTS; ++k) pk_row[k] = -1;
                }
            }

            if (do_plan) {
#pragma unroll 1
                for (int e = row_in_tile; e < E_plan; e += 128) tile_cnt[e] = 0;
                asm volatile("bar.sync 5, 128;\n" ::: "memory");
                const int n_tp = min(BM, M - t * BM) * SLOTS;
                const int base_p = t * BM * SLOTS;
#pragma unroll 1
                for (int p0 = 0; p0 < n_tp; p0 += 128) {
                    const int p_loc = p0 + row_in_tile;
                    const bool ok = p_loc < n_tp;
                    const int e = ok ? tile_pk[p_loc] : (-1 - lane);
                    const bool valid = ok && e >= 0 && e < E_plan;
                    const unsigned same = __match_any_sync(0xffffffffu, e);
                    const int below = __popc(same & ((1u << lane) - 1u));
#pragma unroll 1
                    for (int w = 0; w < 4; ++w) {
                        if (ew == w) {
                            const int b_cnt = valid ? tile_cnt[e] : 0;
                            __syncwarp();
                            if (valid && below == 0) tile_cnt[e] = b_cnt + __popc(same);
                            if (valid) __stcs(&RANK[base_p + p_loc], b_cnt + below);
                        }
                        asm volatile("bar.sync 5, 128;\n" ::: "memory");
                    }
                }
#pragma unroll 1
                for (int e = row_in_tile; e < E_plan; e += 128) {
                    HIST[static_cast<size_t>(t) * E_plan + e] = tile_cnt[e];
                }
            }
        }
    } else if (warp < V12_SHW0 + 4) {
        if (shared) {
            const int sw_w = warp - V12_SHW0;
            const int row_in_tile = sw_w * 32 + lane;
            const int sw = row_in_tile & 7;
            const __nv_bfloat16* const w_sh_base = W + static_cast<long long>(NE) * D;
            int si = 0;
            for (int t = static_cast<int>(blockIdx.x); t < ntiles; t += static_cast<int>(gridDim.x)) {
                const int row_r = t * BM + row_in_tile;
                const bool row_ok = row_r < M;
                float shared_acc = 0.0f;
                for (int st = 0; st < nstages; ++st, ++si) {
                    const int buf = si % V12_STAGES;
                    bar_wait(b_full + 8 * buf, (si / V12_STAGES) & 1);
                    if (row_ok) {
                        const unsigned char* a_row = sm + buf * V12_STAGE_B + row_in_tile * 128;
                        const __nv_bfloat16* w_sh = w_sh_base + st * BK;
#pragma unroll
                        for (int c8 = 0; c8 < 8; ++c8) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(a_row + ((c8 ^ sw) << 4));
                            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_sh + c8 * 8));
                            const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
                            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                shared_acc =
                                    __fmaf_rn(__uint_as_float(xw[j] << 16), __uint_as_float(ww[j] << 16), shared_acc);
                                shared_acc = __fmaf_rn(__uint_as_float(xw[j] & 0xFFFF0000u),
                                                       __uint_as_float(ww[j] & 0xFFFF0000u), shared_acc);
                            }
                        }
                    }
                    __syncwarp();
                    if (lane == 0) bar_arrive(b_empty + 8 * buf);
                }
                if (row_ok) {
                    PICK[static_cast<long long>(row_r) * SLOTS + TOPK] = NE;
                    WTS[static_cast<long long>(row_r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(shared_acc)));
                }
            }
        }
    } else {
        if (do_quant) {
            constexpr int ROWS_PER_QW = BM / V12_QW;
            const int qw = warp - V12_QUANT0;
            const int nblk = D >> 4;
            int ti = 0;
            for (int t = static_cast<int>(blockIdx.x); t < ntiles; t += static_cast<int>(gridDim.x), ++ti) {
                const int db = ti & 1;
                const int r_base = t * BM + qw * ROWS_PER_QW;
                bar_wait(b_dfull + 8 * db, (ti >> 1) & 1);
                if (nblk <= 128) {
#pragma unroll 1
                    for (int ri = 0; ri < ROWS_PER_QW; ++ri) {
                        const int r = r_base + ri;
                        if (r >= M) break;
                        const __nv_bfloat16* const xrow = X + static_cast<size_t>(r) * x_ld;
                        uint4 v0[4], v1[4];
                        float bmax[4];
                        float amax = 0.0f;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int blk = b * 32 + lane;
                            if (blk < nblk) {
                                const __nv_bfloat16* p = xrow + blk * 16;
                                v0[b] = ld_cs_u4(p);
                                v1[b] = ld_cs_u4(p + 8);
                                const float m = blk16_bf16_absmax_rt(v0[b], v1[b]);
                                bmax[b] = m;
                                amax = fmaxf(amax, m);
                            } else {
                                bmax[b] = 0.0f;
                            }
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                        const float gs = amax > 0.0f ? __fdividef(448.0f * 6.0f, amax) : 0.0f;
                        const float gs_div6 = gs * (1.0f / 6.0f);
                        const float inv_gs = amax > 0.0f ? (amax * (1.0f / (448.0f * 6.0f))) : 0.0f;
                        if (lane == 0) __stcs(&XINVGS[r], inv_gs);
                        uint8_t* const qrow = XQ + static_cast<size_t>(r) * (D >> 1);
                        uint8_t* const sfrow = XSF + static_cast<size_t>(r) * nblk;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int blk = b * 32 + lane;
                            if (blk < nblk) {
                                const uint32_t sf8 = cvt_e4m3_byte_rt(bmax[b] * gs_div6);
                                const float sff = e4m3_to_f32_rt(sf8);
                                const float mul = sff != 0.0f ? __fdividef(gs, sff) : 0.0f;
                                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0[b]);
                                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1[b]);
                                uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const float2 f0 = __bfloat1622float2(p0[i]);
                                    const float2 f1 = __bfloat1622float2(p1[i]);
                                    w0 |= cvt_e2m1x2_rt(f0.x * mul, f0.y * mul) << (8 * i);
                                    w1 |= cvt_e2m1x2_rt(f1.x * mul, f1.y * mul) << (8 * i);
                                }
                                st_cs_u2(qrow + blk * 8, make_uint2(w0, w1));
                                __stcs(sfrow + blk, static_cast<uint8_t>(sf8));
                            }
                        }
                    }
                } else {
#pragma unroll 1
                    for (int ri = 0; ri < ROWS_PER_QW; ++ri) {
                        const int r = r_base + ri;
                        if (r >= M) break;
                        const __nv_bfloat16* const xrow = X + static_cast<size_t>(r) * x_ld;
                        float amax = 0.0f;
                        for (int blk = lane; blk < nblk; blk += 32) {
                            const uint4 a = __ldg(reinterpret_cast<const uint4*>(xrow + blk * 16));
                            const uint4 b = __ldg(reinterpret_cast<const uint4*>(xrow + blk * 16 + 8));
                            amax = fmaxf(amax, blk16_bf16_absmax_rt(a, b));
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                        const float gs = amax > 0.0f ? __fdividef(448.0f * 6.0f, amax) : 0.0f;
                        const float gs_div6 = gs * (1.0f / 6.0f);
                        const float inv_gs = amax > 0.0f ? (amax * (1.0f / (448.0f * 6.0f))) : 0.0f;
                        if (lane == 0) __stcs(&XINVGS[r], inv_gs);
                        uint8_t* const qrow = XQ + static_cast<size_t>(r) * (D >> 1);
                        uint8_t* const sfrow = XSF + static_cast<size_t>(r) * nblk;
                        for (int blk = lane; blk < nblk; blk += 32) {
                            const uint4 a = ld_cs_u4(xrow + blk * 16);
                            const uint4 b = ld_cs_u4(xrow + blk * 16 + 8);
                            const float bm = blk16_bf16_absmax_rt(a, b);
                            const uint32_t sf8 = cvt_e4m3_byte_rt(bm * gs_div6);
                            const float sff = e4m3_to_f32_rt(sf8);
                            const float mul = sff != 0.0f ? __fdividef(gs, sff) : 0.0f;
                            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a);
                            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&b);
                            uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float2 f0 = __bfloat1622float2(p0[i]);
                                const float2 f1 = __bfloat1622float2(p1[i]);
                                w0 |= cvt_e2m1x2_rt(f0.x * mul, f0.y * mul) << (8 * i);
                                w1 |= cvt_e2m1x2_rt(f1.x * mul, f1.y * mul) << (8 * i);
                            }
                            st_cs_u2(qrow + blk * 8, make_uint2(w0, w1));
                            __stcs(sfrow + blk, static_cast<uint8_t>(sf8));
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) bar_arrive(b_dempty + 8 * db);
            }
        }
    }

    tc_before();
    __syncthreads();
    tc_after();
    if (warp == V12_MMAW) tm_dealloc(tm, V12_TM_COLS);
#else
    (void)X; (void)x_ld; (void)W; (void)PICK; (void)WTS; (void)XQ; (void)XSF; (void)XINVGS;
    (void)RANK; (void)HIST; (void)E_plan; (void)M; (void)D; (void)NE; (void)TOPK; (void)SLOTS; (void)shared;
    (void)tmx_x; (void)tmx_w;
    __trap();
#endif
}

// 1-CTA prefix sum over `ntiles` tile histograms -> bit-exact `items`, `counts`, and per-tile `hist` base offsets.
extern "C" __global__ void __launch_bounds__(1024)
    tf_thor_plan_offsets_v13(int ntiles, int E, int T, int* __restrict__ hist, int* __restrict__ items,
                             int* __restrict__ counts) {
    __shared__ int wsum[3][32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    int c = 0;
    if (tid < E) {
        for (int b = 0; b < ntiles; ++b) {
            int* h = hist + static_cast<size_t>(b) * E + tid;
            const int v = *h;
            *h = c;
            c += v;
        }
    }
    const int tiles = c ? (c + T - 1) / T : 0;
    int a = c, b_val = tiles, u = c > 0 ? 1 : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int ua = __shfl_up_sync(0xffffffffu, a, o);
        const int ub = __shfl_up_sync(0xffffffffu, b_val, o);
        const int uu = __shfl_up_sync(0xffffffffu, u, o);
        if (lane >= o) {
            a += ua;
            b_val += ub;
            u += uu;
        }
    }
    if (lane == 31) {
        wsum[0][warp] = a;
        wsum[1][warp] = b_val;
        wsum[2][warp] = u;
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int s = 0; s < 3; ++s) {
            int v = wsum[s][lane];
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int w = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o) v += w;
            }
            wsum[s][lane] = v;
        }
    }
    __syncthreads();
    const int off = (warp ? wsum[0][warp - 1] : 0) + a - c;
    const int ioff = (warp ? wsum[1][warp - 1] : 0) + b_val - tiles;
    if (tid == 0) {
        counts[0] = wsum[1][31];
        counts[1] = wsum[2][31];
    }
    if (tid < E) {
        for (int j = 0; j < tiles; ++j) {
            int* it = items + 3 * (ioff + j);
            it[0] = tid;
            it[1] = off + T * j;
            it[2] = min(T, c - T * j);
        }
        for (int b = 0; b < ntiles; ++b) {
            hist[static_cast<size_t>(b) * E + tid] += off;
        }
    }
}

// Scatter pairs using tile-aligned `tile_pairs = 128 * SLOTS` histograms -> 100% bit-exact `members` vs experts.cu!
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_plan_scatter_v13(const int* __restrict__ picks, int P, int E, int tile_pairs,
                             const int* __restrict__ rank, const int* __restrict__ hist, int* __restrict__ members) {
    const int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= P) return;
    const int e = __ldg(picks + p);
    if (e >= 0 && e < E) {
        const int t = (tile_pairs == 1152)
                          ? static_cast<int>((static_cast<uint64_t>(static_cast<uint32_t>(p) >> 7) * 0x38E38E39ULL) >> 33)
                          : (p / tile_pairs);
        members[__ldg(hist + static_cast<size_t>(t) * E + e) + __ldg(rank + p)] = p;
    }
}

namespace tf_route_20cta {

constexpr int BM_MAX = 16;
constexpr int BN = 256;
constexpr int B_ROWS = BN + 8;                 // 256 routed + row 256 shared gate + 7 zero pad rows for ldmatrix2
constexpr int KC = 64;                         // 64 bf16 = 128 B/row (SW128: c8 ^ (row & 7))
constexpr int STAGES = 3;
constexpr int A_STG = BM_MAX * KC * 2;         // 2,048 B
constexpr int B_STG = B_ROWS * KC * 2;         // 33,792 B
constexpr int STAGE = A_STG + B_STG;           // 35,840 B (1024B aligned)
constexpr int SMEM = STAGES * STAGE;           // 107,520 B (105 KiB -> 2 CTAs/SM on Thor 227 KiB SMEM)
constexpr int NL_SM = 264;                     // padded epilogue stride (NE <= 256, shared at col NE, 8-byte aligned)

static_assert((STAGE & 1023) == 0, "stage stride must stay 1024B aligned");
static_assert(2 * (SMEM + 1024) <= 227 * 1024, "two 20-CTA router blocks must fit per SM on Thor");
static_assert(SMEM >= BM_MAX * NL_SM * static_cast<int>(sizeof(float)), "epilogue logits must fit in reused SMEM");

}  // namespace tf_route_20cta

// V15-C2a: 20-CTA fused router GEMM + Top-K softmax (M >= 16, NE <= 256, D % 16 == 0, TOPK <= 32).
// Balanced row split across gridDim.x (1..16 rows/CTA) saturates all 20 SMs on Thor (100% SM util vs 2 CTAs in tc).
// Uses ascending-K mma.sync.aligned.m16n8k16 for both routed experts and shared gate -> bit-exact to tf_route_logits_few + tf_route_topk.
extern "C" __global__ void __launch_bounds__(256, 2)
    tf_thor_route_topk_20cta(const __nv_bfloat16* __restrict__ X, int x_ld, const __nv_bfloat16* __restrict__ W,
                             int* __restrict__ PICK, float* __restrict__ WTS, int M, int D, int NE, int TOPK,
                             int SLOTS, int shared) {
    using namespace tf_route_20cta;
    const int b = static_cast<int>(blockIdx.x);
    const int nb = static_cast<int>(gridDim.x);
    const int r0 = static_cast<int>((static_cast<long long>(b) * M) / nb);
    const int r1 = static_cast<int>((static_cast<long long>(b + 1) * M) / nb);
    const int xr = r1 - r0;
    if (xr <= 0) return;

    extern __shared__ __align__(1024) unsigned char sm[];
    const uint32_t sm_base = qmm_frag::smem(sm);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c8 = tid & 7;
    const int rb0 = tid >> 3;  // 0..31 (4 consecutive rows/warp -> 128B coalesced global loads)

    const int stages = (D + KC - 1) / KC;

    auto stage = [&](int st) {
        const int k0 = st * KC;
        const int k_col = k0 + (c8 << 3);
        const bool k_ok = k_col < D;
        const uint32_t stg_base = sm_base + static_cast<uint32_t>((st % STAGES) * STAGE);
        const uint32_t a_stg = stg_base;
        const uint32_t b_stg = stg_base + A_STG;

        // 256 routed expert rows (8 chunks/thread, 100% coalesced, SW128 bank-conflict-free)
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int r_b = rb0 + it * 32;
            const bool ok = k_ok && (r_b < NE);
            const __nv_bfloat16* src = W + static_cast<long long>(ok ? r_b : 0) * D + (ok ? k_col : 0);
            const uint32_t dst = b_stg + static_cast<uint32_t>(r_b * 128 + ((c8 ^ (r_b & 7)) << 4));
            qmm_frag::cp16z(dst, src, ok);
        }

        // Up to 16 input rows (tid 0..127) and shared gate row + 7 zero pad rows (tid 128..191)
        if (tid < 128) {
            const int r_a = rb0;  // 0..15
            const bool ok = k_ok && (r_a < xr);
            const __nv_bfloat16* src = X + static_cast<long long>(r0 + (ok ? r_a : 0)) * x_ld + (ok ? k_col : 0);
            const uint32_t dst = a_stg + static_cast<uint32_t>(r_a * 128 + ((c8 ^ (r_a & 7)) << 4));
            qmm_frag::cp16z(dst, src, ok);
        } else if (shared && tid < 192) {
            const int r_sh = rb0 - 16;  // 0..7
            const bool ok = k_ok && (r_sh == 0);
            const __nv_bfloat16* src = W + static_cast<long long>(ok ? NE : 0) * D + (ok ? k_col : 0);
            const uint32_t dst = b_stg + static_cast<uint32_t>((BN + r_sh) * 128 + ((c8 ^ r_sh) << 4));
            qmm_frag::cp16z(dst, src, ok);
        }
    };

    float acc[4][4] = {};
    float acc_sh[4] = {};

    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < stages) stage(st);
        qmm_frag::commit();
    }

    const int a_row = lane & 15;
    const int a_row_sw = a_row & 7;
    const int a_half = lane >> 4;
    const int b_lane7 = lane & 7;
    const int b_half = (lane >> 3) & 1;

    for (int st = 0; st < stages; ++st) {
        if (st + STAGES - 1 < stages) stage(st + STAGES - 1);
        qmm_frag::commit();
        qmm_frag::wait<STAGES - 1>();
        __syncthreads();

        const uint32_t stg_base = sm_base + static_cast<uint32_t>((st % STAGES) * STAGE);
        const uint32_t a_base = stg_base + static_cast<uint32_t>(a_row * 128);
        const uint32_t b_base = stg_base + A_STG;
        const int steps = min(KC, D - st * KC) >> 4;

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            if (kk >= steps) break;
            uint32_t a[4];
            const int ca = kk * 2 + a_half;
            qmm_frag::ldmatrix4(a, a_base + static_cast<uint32_t>((ca ^ a_row_sw) << 4));

            const int cb = kk * 2 + b_half;
            const uint32_t b_col_off = static_cast<uint32_t>((cb ^ b_lane7) << 4);
#pragma unroll
            for (int ej = 0; ej < 4; ++ej) {
                uint32_t bv[2];
                const int er = (warp * 4 + ej) * 8 + b_lane7;
                qmm_frag::ldmatrix2(bv, b_base + static_cast<uint32_t>(er * 128) + b_col_off);
                qmm_frag::mma(acc[ej], a, bv[0], bv[1]);
            }
            if (shared && warp == 0) {
                uint32_t bsh[2];
                const int er = BN + b_lane7;
                qmm_frag::ldmatrix2(bsh, b_base + static_cast<uint32_t>(er * 128) + b_col_off);
                qmm_frag::mma(acc_sh, a, bsh[0], bsh[1]);
            }
        }
        __syncthreads();
    }
    qmm_frag::wait<0>();

    // Epilogue: scatter FP32 logits into reused SMEM [xr, NL_SM] (shared gate at column NE)
    float* const logits_sm = reinterpret_cast<float*>(sm);
    const int g = lane >> 2;
    const int t = lane & 3;
#pragma unroll
    for (int ej = 0; ej < 4; ++ej) {
        const int e = (warp * 4 + ej) * 8 + 2 * t;
        if (e < NE) {
            if (g < xr) logits_sm[g * NL_SM + e] = acc[ej][0];
            if (g + 8 < xr) logits_sm[(g + 8) * NL_SM + e] = acc[ej][2];
        }
        if (e + 1 < NE) {
            if (g < xr) logits_sm[g * NL_SM + e + 1] = acc[ej][1];
            if (g + 8 < xr) logits_sm[(g + 8) * NL_SM + e + 1] = acc[ej][3];
        }
    }
    if (shared && warp == 0 && t == 0) {
        if (g < xr) logits_sm[g * NL_SM + NE] = acc_sh[0];
        if (g + 8 < xr) logits_sm[(g + 8) * NL_SM + NE] = acc_sh[2];
    }
    __syncthreads();

    // Warp-shuffle Top-K softmax (1 warp per row, up to 2 passes for xr in 9..16) -> bit-exact to tf_route_topk_w32
    for (int ri = warp; ri < xr; ri += 8) {
        const int r = r0 + ri;
        const float* const row = logits_sm + ri * NL_SM;
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = lane + j * 32;
            v[j] = i < NE ? row[i] : -INFINITY;
        }
        float top = 0.0f, total = 0.0f, mine = 0.0f;
        int pick = 0;
        for (int k = 0; k < TOPK; ++k) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int i = lane + j * 32;
                if (v[j] > bv || (v[j] == bv && i < bi)) {
                    bv = v[j];
                    bi = i;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (k == 0) top = bv;
            if ((bi & 31) == lane) {
                const int j = bi >> 5;
#pragma unroll
                for (int q = 0; q < 8; ++q)
                    if (q == j) v[q] = -INFINITY;
            }
            const float ex = tf_exp(__fsub_rn(bv, top));
            total = __fadd_rn(total, ex);
            if (lane == k) {
                mine = ex;
                pick = bi;
            }
        }
        if (lane < TOPK) {
            PICK[static_cast<long long>(r) * SLOTS + lane] = pick;
            WTS[static_cast<long long>(r) * SLOTS + lane] = rbf(__fdiv_rn(mine, total));
        }
        if (shared && lane == 0) {
            PICK[static_cast<long long>(r) * SLOTS + TOPK] = NE;
            WTS[static_cast<long long>(r) * SLOTS + TOPK] = rbf(tf_sigmoid(rbf(row[NE])));
        }
    }
}
