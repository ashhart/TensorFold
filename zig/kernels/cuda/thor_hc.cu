// Thor (sm_110a) prompt hyper-connection read-out on tcgen05: the lane path's five passes over a pass's streams in two.
//
// The lane path (cuda_batch.zig readoutKeep with the checkpoint's bf16 hc weights) writes normed = bf16(h rinv scale)
// (fn_hc_normalize_cols), multiplies it by the down weight on qmmf.cu (qmm.split_k's K slices, each an mma chain from
// zero, the slices added in order in fp32), applies fn_hc_reduce_act's activation and inject gates, multiplies act by the
// up weight on the Thor lane (cuBLASLt, bf16 out) and mixes the up rows with normed (fn_hc_dense_mix8). Here:
//   tf_thor_hc_down   a CTA = 128 rows x 176 down columns (two CTAs a row tile): a loader thread copies the rows' raw h
//                     (one TMA box, 128-byte swizzle) and the weight's pre-tiled block into a stage, 8 warps normalize h into the MMA's
//                     A block (fn_hc_normalize's expression), one warp issues the MMAs (N 176, K 16 a step), each K slice
//                     on a fresh tensor-memory accumulator (two buffers), four warps add the slices in order and apply
//                     fn_hc_reduce_act's arithmetic: act (in the up kernel's tiled layout) and the inject gates; each
//                     row's four 1 / rms values once (RINV) for the up mix.
//   tf_thor_hc_upmix  a CTA = 128 rows x 64 dims, two CTAs a multiprocessor (16 mix warps): the four streams' up
//                     projections (K 320 ascending) on four accumulators, then fn_hc_dense_mix's mix with normed
//                     recomputed from h (as fn_hc_mix_h does) and the row's RINV: mixed and its 32-column sums; each
//                     sigmoid from a fast estimate, exact (glue_math's) wherever the estimate could round to another bf16.
//   tf_thor_hc_tile   the qmmf-packed bf16 weights (qmmf.packBf16's [npad/64][K/64][8][4][32][4]) into the two kernels'
//                     no-swizzle K-major blocks, once a call (no memory kept: the lane path's unused up rows hold them).
// Every product is summed in the lane path's order (K ascending inside a slice; slices in order) and every value rounded
// where the lane path rounds it; tools/thor/thor_hc_check.py compares the bits on the checkpoint's weights.

#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/glue_math.cuh"

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
#define TF_TH_TC 1
#else
#define TF_TH_TC 0
#endif

namespace th {
using tf_glue::rbf;
using tf_glue::tf_sigmoid;
using tf_glue::tf_silu;

constexpr int D = 2560, S = 4, W = S * D, LOW = 320, NC = D / 256;
constexpr int BM = 128, BK = 64, NKB = W / BK, PERS = D / BK;  // 160 K blocks, 40 a stream
constexpr int TN = 176;                                         // down columns a CTA (two CTAs: 352 >= 324)
constexpr int D_RAW = 0, D_A = BM * BK * 2, D_B = D_A + BM * BK * 2, D_STG = D_B + TN * BK * 2;  // 55,296 bytes a stage
constexpr int D_STAGES = 4, D_SC = D_STAGES * D_STG;            // stages 1,024-byte aligned (the TMA box's swizzle)
constexpr int SC_BLK = BK * 4;                                  // a K block's 64 norm scales (256 bytes), a stage each
constexpr int D_BAR = D_SC + D_STAGES * SC_BLK;
constexpr int D_SMEM = D_BAR + 16 * 8 + 8;                      // 12 stage + 4 accumulator barriers, the TMEM slot
constexpr int D_TILE = TN * BK * 2;                             // a pre-tiled down block (22,528 bytes)
constexpr int D_THREADS = 448;                                  // sum 0-3, norm 4-11, load 12, MMA 13
static_assert(D_STG % 1024 == 0, "a stage's raw h box at a 1,024-byte boundary");
constexpr int DB = 64, UKB = LOW / BK, NDT = D / DB;            // up: 64 dims a CTA, 5 K blocks, 40 dim tiles
constexpr int U_A = 0, U_B = BM * BK * 2, U_STG = U_B + S * DB * BK * 2;  // 49,152 bytes a stage
constexpr int U_STAGES = 2, U_BAR = U_STAGES * U_STG;
constexpr int U_HBOX = BM * DB * 2;                                       // 16 KiB per-stream H box (1024B aligned)
constexpr int U_MX = 2 * U_HBOX;                                          // 32 KiB: MIXED SMEM tile (disjoint from H!)
constexpr int U_SMEM = U_BAR + 7 * 8 + 8;                                 // 4 stage + accf + 2 hready barriers, TMEM slot
constexpr int U_THREADS = 320;                                            // mix 0-7, load 8, MMA 9
constexpr int ACT_BLK = BM * BK * 2;                            // a tiled act block (16 KiB)
constexpr int U_TILE = S * DB * BK * 2;                         // a pre-tiled up block: 4 streams' 64 x 64 (32 KiB)
constexpr int DOWN_TILES = 2 * NKB, UP_TILES = NDT * UKB;       // 320 x 22,528 and 200 x 32,768 bytes
static_assert(D_SMEM + 1024 <= 227 * 1024 && 2 * (U_SMEM + 1024) <= 228 * 1024, "one down CTA, two up CTAs an SM");

// byte of element (r, k) of an R-row operand, no-swizzle K-major: 8-row x 16-byte core matrices, 8-row groups 128 bytes
// apart (SBO), K groups R x 16 bytes apart (LBO); row r of a K group sits at r x 16
__host__ __device__ __forceinline__ uint32_t off(int R, int r, int k) {
  return (uint32_t)((k >> 3) * (R * 16) + r * 16 + (k & 7) * 2);
}
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ float lo(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float hi(uint32_t x) { return __uint_as_float(x & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t pack(float a, float b) {
  return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b)) << 16);
}
// D f32, A and B bf16, both K-major, M = 128, N = n (thor_experts.cu's idesc_bf16)
__device__ __forceinline__ uint32_t idesc_bf16(uint32_t n) {
  return (1u << 4) | (1u << 7) | (1u << 10) | ((n >> 3) << 17) | ((128u >> 4) << 24);
}
// the no-swizzle K-major descriptor of K step s (16 inputs) of an R-row operand at shared address a
__device__ __forceinline__ uint64_t kdesc(uint32_t a, int R, int s) {
  const uint32_t addr = a + (uint32_t)s * (uint32_t)(R * 32), lbo = (uint32_t)(R * 16), sbo = 128;
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32) | (1ull << 46);
}

#if TF_TH_TC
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
        : "=r"(ok)
        : "r"(b), "r"(parity)
        : "memory");
  } while (!ok);
}
__device__ __forceinline__ void bar_expect(uint32_t b, uint32_t bytes) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n\t}\n" ::"r"(b), "r"(bytes)
               : "memory");
}
// bytes (a multiple of 16) from global src to shared dst, completing on mbarrier b
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(b)
               : "memory");
}
// a [128 rows x 64 inputs] box of h at (x = input, y = row) by the tensor map, completing on mbarrier b
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t b) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
               "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(b)
               : "memory");
}
__device__ __forceinline__ void proxy_fence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void tc_before() { asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void tc_after() { asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void tm_alloc(uint32_t dst, uint32_t cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(dst), "r"(cols) : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void tm_dealloc(uint32_t t, uint32_t cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(t), "r"(cols) : "memory");
}
// 32 lanes x 32 bits x 32 (16) columns: thread i reads / writes lane i of its warp's quarter
__device__ __forceinline__ void ld32(uint32_t t, uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=r"(v[16]),
        "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), "=r"(v[24]),
        "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
      : "r"(t)
      : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void ld16(uint32_t t, uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "[%16];\n"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
      : "r"(t)
      : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void st32(uint32_t t, const uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n" ::"r"(t),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
      "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]),
      "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
      "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31])
      : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}
// D[d] (+)= A (shared, descriptor a) x B (shared, descriptor b), kind::f16, by an elected lane of a converged warp
__device__ __forceinline__ void mma_s(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(
          d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
__device__ __forceinline__ void commit_e(uint32_t b) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}\n" ::"r"(
          b)
      : "memory");
}
#endif

// fn_hc_rinv's 1 / rms of stream st of row r: the write-back's NC column-block sums in order
__device__ __forceinline__ float rinv_of(const float* PSS, int r, int st, float eps) {
  float total = 0.0f;
  for (int c = 0; c < NC; ++c) total = __fadd_rn(total, PSS[((long long)r * NC + c) * S + st]);
  return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, (float)D), eps)));
}
// glue's bsig(x) = bf16(tf_sigmoid(x)): for |x| <= 16 an estimate (ex2 and rcp approximations: within 2^-19.3 of the
// value, about 28 fp32 units, tf_sigmoid's own unit included) rounds to the same bf16 unless its low 16 bits sit within
// 64 units of the rounding tie; there, beyond |x| 16 and for NaN, tf_sigmoid itself
__device__ __forceinline__ float bsig(float x) {
  const float e = __expf(-x), s = __fdividef(1.0f, __fadd_rn(1.0f, e));
  const int low = (int)(__float_as_uint(s) & 0xFFFFu);
  if (!(fabsf(x) <= 16.0f) || abs(low - 0x8000) <= 64) return rbf(tf_sigmoid(x));
  return rbf(s);
}
// fn_hc_normalize's value: bf16(h x rinv x scale)
__device__ __forceinline__ float nrm(float h, float ri, float sc) { return __fmul_rn(__fmul_rn(h, ri), sc); }
}  // namespace th

using namespace th;

// The weights' blocks, one 16-byte chunk (8 K inputs of one row) a thread: UP = 0 the down weight ([2 column tiles][160 K
// blocks][176 rows x 64]), UP = 1 the up weight ([40 dim tiles][5 K blocks][4 streams][64 rows x 64]), K groups of a
// block R rows of 16 bytes apart (off()). Rows past the weight's are the packing's zeros.
extern "C" __global__ void __launch_bounds__(256) tf_thor_hc_tile(const uint32_t* __restrict__ P, uint4* __restrict__ OUT,
                                                                  int up) {
  const int R = up ? DB : TN, KG = up ? UKB : NKB, tiles = up ? UP_TILES * S : DOWN_TILES;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= tiles * 8 * R) return;
  const int t = c / (8 * R), q = c % (8 * R), kgrp = q / R, r = q % R;
  int n, kb;
  if (up) {  // t = (jt x 5 + kb) x 4 + stream
    const int s = t % S, jk = t / S;
    kb = jk % UKB;
    n = s * D + (jk / UKB) * DB + r;
  } else {   // t = column tile x 160 + kb
    kb = t % NKB;
    n = (t / NKB) * TN + r;
  }
  const int ntile = n >> 6, jj = (n >> 3) & 7, rr = n & 7, kt = kgrp >> 1, half = kgrp & 1;
  const uint32_t* src = P + ((((long long)(ntile * KG + kb) * 8 + jj) * 4 + kt) * 32 + rr * 4) * 2 + half;
  OUT[c] = make_uint4(src[0], src[2], src[4], src[6]);
}

// The down projection of normed rows with fn_hc_reduce_act's activation: act into ACT's tiled blocks ([row tile][5 K
// blocks][128 rows x 64], off()), the inject gates (columns LOW..N-1) into INJ [M][S], each row's four 1 / rms values
// into RINV [M]. Grid: 2 CTAs a 128-row tile.
extern "C" __global__ void __launch_bounds__(D_THREADS, 1)
    tf_thor_hc_down(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,
                    const uint4* __restrict__ WT, uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ,
                    float4* __restrict__ RINV, int M, float eps, int N, int SK, const __grid_constant__ CUtensorMap tmh) {
#if TF_TH_TC
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x >> 1, ct = blockIdx.x & 1, m0 = rt * BM, n0 = ct * TN;
  const int rows = min(BM, M - m0), NB = NKB / SK;
  const uint32_t base = su32(sm);
  const uint32_t full = base + D_BAR, aready = full + 8 * D_STAGES, empty = aready + 8 * D_STAGES;
  const uint32_t accf = empty + 8 * D_STAGES, acce = accf + 16;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + D_BAR + 16 * 8);
  if (tid == 0) {
    for (int i = 0; i < D_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(aready + 8 * i, 256);
      bar_init(empty + 8 * i, 1);
    }
    for (int i = 0; i < 2; ++i) {
      bar_init(accf + 8 * i, 1);
      bar_init(acce + 8 * i, 128);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 13) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 12) {  // loader: the rows' raw h (one box; rows past M arrive as zeros) and the weight block
    if (lane == 0)
      for (int kb = 0; kb < NKB; ++kb) {
        const int st = kb % D_STAGES;
        bar_wait(empty + 8 * st, ((kb / D_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * D_STG;
        bar_expect(full + 8 * st, BM * BK * 2 + D_TILE + SC_BLK);
        tma2d(stg + D_RAW, &tmh, kb * BK, m0, full + 8 * st);
        bulk_g2s(stg + D_B, WT + (long long)(ct * NKB + kb) * (D_TILE / 16), D_TILE, full + 8 * st);
        bulk_g2s(base + D_SC + st * SC_BLK, SCALE + kb * BK, SC_BLK, full + 8 * st);
      }
  } else if (warp == 13) {  // MMAs: each K slice (NB blocks) from zero into buffer slice & 1
    const uint32_t idesc = idesc_bf16(TN);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % D_STAGES, sl = kb / NB, j = kb % NB, b = sl & 1;
      if (j == 0) bar_wait(acce + 8 * b, ((sl >> 1) & 1) ^ 1);
      bar_wait(aready + 8 * st, (kb / D_STAGES) & 1);
      tc_after();
      const uint32_t stg = base + st * D_STG;
#pragma unroll
      for (int s = 0; s < 4; ++s)
        mma_s(tm + b * TN, kdesc(stg + D_A, BM, s), kdesc(stg + D_B, TN, s), idesc, (j > 0 || s > 0) ? 1u : 0u);
      commit_e(empty + 8 * st);
      if (j == NB - 1) commit_e(accf + 8 * b);
    }
  } else if (warp >= 4) {  // normalizers: thread p takes row p & 127, inputs 32 (p >> 7) .. + 31 of every K block
    const int p = tid - 128, r = p & 127, kh = p >> 7, row = m0 + r;
    const bool ok = row < M;
    float ri[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) ri[s] = ok ? rinv_of(PSS, row, s, eps) : 0.0f;
    if (ok && kh == 0 && ct == 0) RINV[row] = make_float4(ri[0], ri[1], ri[2], ri[3]);  // the up mix's, once a row
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % D_STAGES, sx = kb / PERS;
      const float rv = sx == 0 ? ri[0] : sx == 1 ? ri[1] : sx == 2 ? ri[2] : ri[3];
      const float4* sc = reinterpret_cast<const float4*>(sm + D_SC + st * SC_BLK) + kh * 8;  // the stage's scales
      bar_wait(full + 8 * st, (kb / D_STAGES) & 1);
      const unsigned char* raw = sm + st * D_STG + D_RAW + r * 128;  // 16-byte chunk c of row r at (c ^ (r & 7)) x 16
      unsigned char* a = sm + st * D_STG + D_A;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint4 v = ok ? *reinterpret_cast<const uint4*>(raw + (((kh * 4 + g) ^ (r & 7)) << 4)) : make_uint4(0, 0, 0, 0);
        const float4 s0 = sc[2 * g], s1 = sc[2 * g + 1];
        uint4 o;
        o.x = pack(nrm(lo(v.x), rv, s0.x), nrm(hi(v.x), rv, s0.y));
        o.y = pack(nrm(lo(v.y), rv, s0.z), nrm(hi(v.y), rv, s0.w));
        o.z = pack(nrm(lo(v.z), rv, s1.x), nrm(hi(v.z), rv, s1.y));
        o.w = pack(nrm(lo(v.w), rv, s1.z), nrm(hi(v.w), rv, s1.w));
        *reinterpret_cast<uint4*>(a + off(BM, r, kh * 32 + 8 * g)) = o;
      }
      proxy_fence();
      bar_arrive(aready + 8 * st);
    }
  } else {  // sum warps: thread = row = tensor-memory lane; slices added in order (columns 0-159 in TMEM, 160-175 here)
    const int r = tid, row = m0 + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16), tot = tl + 2 * TN;
    float t16[16];
    for (int sl = 0; sl < SK; ++sl) {
      const int b = sl & 1;
      bar_wait(accf + 8 * b, (sl >> 1) & 1);
      tc_after();
      const uint32_t acc = tl + b * TN;
      for (int c = 0; c < 5; ++c) {
        uint32_t v[32];
        ld32(acc + 32 * c, v);
        if (sl > 0) {
          uint32_t t[32];
          ld32(tot + 32 * c, t);
#pragma unroll
          for (int i = 0; i < 32; ++i) v[i] = __float_as_uint(__fadd_rn(__uint_as_float(t[i]), __uint_as_float(v[i])));
        }
        st32(tot + 32 * c, v);
      }
      uint32_t v16[16];
      ld16(acc + 160, v16);
#pragma unroll
      for (int i = 0; i < 16; ++i) t16[i] = sl == 0 ? __uint_as_float(v16[i]) : __fadd_rn(t16[i], __uint_as_float(v16[i]));
      tc_before();
      bar_arrive(acce + 8 * b);
    }
    for (int c = 0; c < 6; ++c) {
      float x[32];
      if (c < 5) {
        uint32_t t[32];
        ld32(tot + 32 * c, t);
#pragma unroll
        for (int i = 0; i < 32; ++i) x[i] = __uint_as_float(t[i]);
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = t16[i];
      }
      const int groups = c < 5 ? 4 : 2;
      for (int g = 0; g < groups; ++g) {
        const int col0 = n0 + 32 * c + 8 * g;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = rbf(__fdiv_rn(rbf(x[8 * g + i]), (float)S));
        if (col0 + 8 <= LOW) {  // act, 8 columns: one chunk of the tiled block
          uint4 o;
          o.x = pack(rbf(tf_silu(v[0])), rbf(tf_silu(v[1])));
          o.y = pack(rbf(tf_silu(v[2])), rbf(tf_silu(v[3])));
          o.z = pack(rbf(tf_silu(v[4])), rbf(tf_silu(v[5])));
          o.w = pack(rbf(tf_silu(v[6])), rbf(tf_silu(v[7])));
          ACT[((long long)(rt * UKB + col0 / BK) * ACT_BLK + off(BM, r, col0 % BK)) / 16] = o;
        } else if (row < M) {  // the inject gates (LOW is a multiple of 8: a chunk is all act or all gates)
#pragma unroll
          for (int i = 0; i < 8; ++i)
            if (col0 + i < N) INJ[(long long)row * S + (col0 + i - LOW)] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v[i]))));
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 13) tm_dealloc(tm, 512);
#endif
}

// The four streams' up projections of act and the mix: mixed [M][D] bf16 and its 32-column sums XSM [M][D / 32].
// Grid: a CTA a (128-row tile, 64-dim tile), dim tiles of a row tile adjacent; two CTAs a multiprocessor. RINV holds
// each row's four 1 / rms values (tf_thor_hc_down's rinv_of). Loader warp TMA-fetches H's 4 streams into freed stage
// SMEM (s=0,1 overlapped with kb=4 MMA, s=2,3 right after); mix warps read bank-free swizzled H and coalesce MIXED.
extern "C" __global__ void __launch_bounds__(U_THREADS, 2)
    tf_thor_hc_upmix(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                     const float4* __restrict__ RINV, const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
                     float* __restrict__ XSM, int M, const __grid_constant__ CUtensorMap tmh) {
#if TF_TH_TC
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x / NDT, jt = blockIdx.x % NDT, m0 = rt * BM;
  const uint32_t base = su32(sm);
  const uint32_t full = base + U_BAR, empty = full + 8 * U_STAGES, accf = empty + 8 * U_STAGES, hready = accf + 8;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + U_BAR + 7 * 8);
  if (tid == 0) {
    for (int i = 0; i < U_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(empty + 8 * i, 1);
      bar_init(hready + 8 * i, 1);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 9) tm_alloc(su32(slot), 256);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 8) {  // loader: act+weight blocks for kb=0..4, then TMA 2D H boxes into freed stage SMEM
    if (lane == 0) {
      for (int kb = 0; kb < UKB; ++kb) {
        const int st = kb % U_STAGES;
        bar_wait(empty + 8 * st, ((kb / U_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * U_STG;
        bar_expect(full + 8 * st, ACT_BLK + U_TILE);
        bulk_g2s(stg + U_A, ACT + (long long)(rt * UKB + kb) * (ACT_BLK / 16), ACT_BLK, full + 8 * st);
        bulk_g2s(stg + U_B, WT + (long long)(jt * UKB + kb) * (U_TILE / 16), U_TILE, full + 8 * st);
      }
      // stage 1 last used at kb=3 (parity 1): fetch H streams 0,1 into stage 1 overlapped with kb=4 MMA!
      bar_wait(empty + 8 * 1, 1);
      bar_expect(hready + 0, 2 * U_HBOX);
      tma2d(base + U_STG + 0 * U_HBOX, &tmh, 0 * D + jt * DB, m0, hready + 0);
      tma2d(base + U_STG + 1 * U_HBOX, &tmh, 1 * D + jt * DB, m0, hready + 0);
      // stage 0 last used at kb=4 (parity 0): fetch H streams 2,3 into stage 0[0..32KiB] (MIXED uses 32..48KiB)
      bar_wait(empty + 8 * 0, 0);
      bar_expect(hready + 8, 2 * U_HBOX);
      tma2d(base + 0 * U_HBOX, &tmh, 2 * D + jt * DB, m0, hready + 8);
      tma2d(base + 1 * U_HBOX, &tmh, 3 * D + jt * DB, m0, hready + 8);
    }
  } else if (warp == 9) {  // MMAs: stream s on columns 64 s .. 64 s + 63, K ascending
    const uint32_t idesc = idesc_bf16(DB);
    for (int kb = 0; kb < UKB; ++kb) {
      const int st = kb % U_STAGES;
      bar_wait(full + 8 * st, (kb / U_STAGES) & 1);
      tc_after();
      const uint32_t stg = base + st * U_STG;
#pragma unroll
      for (int s = 0; s < S; ++s)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          mma_s(tm + s * DB, kdesc(stg + U_A, BM, k), kdesc(stg + U_B + s * (DB * BK * 2), DB, k), idesc,
                (kb > 0 || k > 0) ? 1u : 0u);
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else {  // mix: warp w takes rows 32 (w & 3) .. + 31 (its tensor-memory quarter) and dims 32 (w >> 2) .. + 31
    const int q = warp & 3, g = warp >> 2, r = q * 32 + lane, row = m0 + r, d0 = jt * DB + 32 * g;
    const bool ok = row < M;
    const float4 ri4 = ok ? RINV[row] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w};
    const uint32_t tl = tm + ((uint32_t)(q * 32) << 16) + 32 * g;
    unsigned char* const mx_row = sm + U_MX + r * 128;
    bar_wait(accf, 0);
    tc_after();
    float xs = 0.0f;
    for (int half = 0; half < 2; ++half) {
      const int d = d0 + 16 * half;
      const int c0 = 2 * (2 * g + half), c1 = c0 + 1;
      const int sw0 = (c0 ^ (r & 7)) << 4, sw1 = (c1 ^ (r & 7)) << 4;
      float tot[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) tot[i] = 0.0f;
#pragma unroll
      for (int s = 0; s < S; ++s) {
        if (half == 0 && s == 0) bar_wait(hready + 0, 0);
        if (half == 0 && s == 2) bar_wait(hready + 8, 0);
        uint32_t a[16];
        ld16(tl + s * DB + 16 * half, a);
        const unsigned char* h_row = sm + (s < 2 ? U_STG + s * U_HBOX : (s - 2) * U_HBOX) + r * 128;
        const uint4 hv[2] = {*reinterpret_cast<const uint4*>(h_row + sw0),
                             *reinterpret_cast<const uint4*>(h_row + sw1)};
        const float4* sc = reinterpret_cast<const float4*>(SCALE + s * D + d);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const uint32_t w2 = (&hv[i >> 3].x)[(i & 7) >> 1];
          const float h = (i & 1) ? hi(w2) : lo(w2);
          const float4 s4 = __ldg(sc + (i >> 2));
          const float scv = (i & 3) == 0 ? s4.x : (i & 3) == 1 ? s4.y : (i & 3) == 2 ? s4.z : s4.w;
          const float nv = rbf(nrm(h, ri[s], scv));
          const float sg = bsig(rbf(__uint_as_float(a[i])));
          tot[i] = __fadd_rn(tot[i], rbf(__fmul_rn(sg, nv)));
        }
      }
      float m[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        m[i] = rbf(__fdiv_rn(tot[i], (float)S));
        xs = __fadd_rn(xs, m[i]);
      }
      *reinterpret_cast<uint4*>(mx_row + sw0) = make_uint4(pack(m[0], m[1]), pack(m[2], m[3]), pack(m[4], m[5]), pack(m[6], m[7]));
      *reinterpret_cast<uint4*>(mx_row + sw1) = make_uint4(pack(m[8], m[9]), pack(m[10], m[11]), pack(m[12], m[13]), pack(m[14], m[15]));
    }
    if (ok) XSM[(long long)row * (D / 32) + d0 / 32] = xs;
    // Coalesced 128B-line write of MIXED [128 rows x 64 bf16] from SMEM across the 8 mix warps (256 threads).
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    const int cc = tid & 7, r0 = tid >> 3;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int rr = r0 + step * 32;
      if (m0 + rr < M) {
        const uint4 v = *reinterpret_cast<const uint4*>(sm + U_MX + rr * 128 + ((cc ^ (rr & 7)) << 4));
        *reinterpret_cast<uint4*>(MIXED + (long long)(m0 + rr) * D + jt * DB + cc * 8) = v;
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 9) tm_dealloc(tm, 256);
#endif
}

// The pending branch written back into the streams before a read-out: glue._hc_writeback's arithmetic and bits
// (fn_hc_writeback_slices: MODE 4, the out projection's WORLD fp32 slices RS apart, the last of them the part's zero slice
// when ZERO, added as +0.0 without a load; fn_hc_writeback_moe: MODE 2, the TOPK + 1 slots' fp32 rows and weights),
// program (row, 256 columns). The streams are written in place, so the generic
// kernel's stores order its four streams' loads one after another; here every load is issued before the first store.
// Y16 (MODE 2): the routed slots are bf16 in the upper half of each slot's fp32 row of Y (thor_experts.cu V_Y16:
// production's formula), widened exactly to fp32 for the same products in the same order.
template <int MODE, bool Y16 = false>
__device__ __forceinline__ void thor_wb(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                        const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                        const float* __restrict__ Y, const float* __restrict__ WTS, long long RS, int WORLD,
                                        int TOPK, int SLOTS, int ZERO) {
  __shared__ float red[8][S];
  const int r = blockIdx.x, c = blockIdx.y, d = c * 256 + threadIdx.x, warp = threadIdx.x >> 5;
  const long long at0 = (long long)r * W + d;
  float hv[S], ss[S];
#pragma unroll
  for (int s = 0; s < S; ++s) hv[s] = __bfloat162float(H[at0 + s * D]);
  float acc;
  if constexpr (MODE == 4) {
    acc = BR[(long long)r * D + d];
    for (int k = 1; k < WORLD - ZERO; ++k) acc = __fadd_rn(acc, BR[k * RS + (long long)r * D + d]);
    if (ZERO) acc = __fadd_rn(acc, 0.0f);  // the zero slice's +0.0 (memset): the same sum, its bytes not read
  } else {
    // the routed slots from Y; the shared expert's slot (TOPK) from BR, its own fp32 rows [rows][D], when given (the
    // values fn_shared_scatter would have copied into Y), else from Y: the same products in the same order either way
    acc = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
      const long long at = (long long)r * SLOTS + k;
      const float yv = Y16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(Y)[at * 2 * D + D + d]) : Y[at * D + d];
      acc = __fmaf_rn(yv, WTS[at], acc);
    }
    const long long at = (long long)r * SLOTS + TOPK;
    acc = __fmaf_rn(BR != nullptr ? BR[(long long)r * D + d] : Y[at * D + d], WTS[at], acc);
  }
  const float branch = rbf(acc);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    hv[s] = rbf(__fmaf_rn(branch, __bfloat162float(INJ[r * S + s]), hv[s]));
    ss[s] = __fmul_rn(hv[s], hv[s]);
  }
#pragma unroll
  for (int s = 0; s < S; ++s) HOUT[at0 + s * D] = __float2bfloat16_rn(hv[s]);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float t = tf_glue::warp_sum(ss[s]);
    if ((threadIdx.x & 31) == 0) red[warp][s] = t;
  }
  __syncthreads();
  if (threadIdx.x < S) {
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total = __fadd_rn(total, red[w][threadIdx.x]);
    PSS[((long long)r * (D / 256) + c) * S + threadIdx.x] = total;
  }
}

extern "C" __global__ void __launch_bounds__(256) tf_thor_hc_wb_slices(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
                                                                       const float* BR, const __nv_bfloat16* INJ, long long RS,
                                                                       int WORLD, int ZERO) {
  thor_wb<4>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, RS, WORLD, 0, 1, ZERO);
}

// SH: the shared expert's fp32 rows (the batch skipped its scatter into Y's last slot), or null: that slot from Y.
extern "C" __global__ void __launch_bounds__(256) tf_thor_hc_wb_moe(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
                                                                    const __nv_bfloat16* INJ, const float* Y, const float* WTS,
                                                                    int TOPK, int SLOTS, const float* SH) {
  thor_wb<2>(H, HOUT, PSS, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0);
}

// tf_thor_hc_wb_moe with the routed slots bf16 (V_Y16's layout: slot at's values at bf16 index at * 2D + D of Y); the
// shared slot fp32 as there (SH, or Y's own fp32 row when null).
extern "C" __global__ void __launch_bounds__(256) tf_thor_hc_wb_moe16(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
                                                                      const __nv_bfloat16* INJ, const float* Y, const float* WTS,
                                                                      int TOPK, int SLOTS, const float* SH) {
  thor_wb<2, true>(H, HOUT, PSS, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0);
}

// The routed slots of rows [0, gridDim.x) widened in place from V_Y16's bf16 (the upper half of each slot's fp32 row) to
// fp32 (exact), for a reader of fp32 slots (the generic write-back, the slots' sum): program (row, slot); each block
// reads its slot's 2,560 values before the barrier and writes them after it, inside the slot's own row, so no block
// touches another's bytes. The shared slot (TOPK) is left as it is.
extern "C" __global__ void __launch_bounds__(256) tf_thor_hc_y16_widen(float* Y, int SLOTS) {
  const long long at = (long long)blockIdx.x * SLOTS + blockIdx.y;
  const __nv_bfloat16* y16 = reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D;
  float v[NC];
#pragma unroll
  for (int j = 0; j < NC; ++j) v[j] = __bfloat162float(y16[j * 256 + threadIdx.x]);
  __syncthreads();
#pragma unroll
  for (int j = 0; j < NC; ++j) Y[at * D + j * 256 + threadIdx.x] = v[j];
}

#include "thor_hc_d8.cuh"
