// Thor (sm_110a) indexer block scores for prompt rows on tcgen05: qsa_tile::scores' values (attention._scores) with the
// dot products on tensor cores.
//
// A sparse row r (more than TOP complete blocks, (P0 + r + 1) / RATIO) scores each complete block b of the pooled index
// keys: SC[r][b] = (relu(q0 . k) + relu(q1 . k) + relu(q2 . k) + relu(q3 . k)) / sqrt(128), q_h = iq[r][h], k =
// pooled[b]. qsa_tile::scores sums every dot product in a fixed tree on CUDA cores; here tcgen05 MMAs make them. A CTA
// takes 64 rows of a call (N = 256: the rows' (row, head) query vectors in iq's order) and a range of `chunk` blocks in
// steps of 128 (M = 128), K = 128 in 8 MMAs of 16, fp32 sums in tensor memory. Warps: 0 loads by TMA (the queries once,
// a step's keys into one of 4 stages; 64-input boxes, 128-byte swizzle; rows and blocks past the maps read as zeros),
// 1 issues the MMAs into one of two accumulators, 2-9 drain: thread = block (a tensor-memory lane), a warp a quarter of
// the lanes and half the rows; each 32-column load = 8 rows x 4 heads: relu, the heads added in order from 0
// (qsa_tile's sum), / sqrt(128) by __fdiv_rn, and each row's 32 consecutive blocks of a warp stored in one 128-byte line.
// One CTA a multiprocessor; the launch gives each CTA about an equal share of a row group's blocks (cuda_thor_scores.zig).
// The products are exact in fp32; the sums are the tensor cores' (not qsa_tile's tree), so the bits differ from
// qsa_tile's: tools/thor/thor_scores_check.py compares both with fp64 on synthetic and real rows.

#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include "thor_tc.cuh"

namespace thor_scores {
using namespace thor_tc;
constexpr int DI = 128, HI = 4, RATIO = 4, TOP = 512;
constexpr int ROWS = 64, N = ROWS * HI;               // a CTA's rows; the MMA's N: (row, head) in iq's order
constexpr int BM = 128;                                // blocks a step: the MMA's M
constexpr int Q_HALF = N * 128, K_HALF = BM * 128;     // a 64-input half of each operand (128-byte rows)
constexpr int K_STG = 2 * K_HALF, STAGES = 4;          // a step's keys; their stages
constexpr int S_Q = 0, S_K = 2 * Q_HALF, S_BAR = S_K + STAGES * K_STG;
constexpr int NBAR = 1 + 2 * STAGES + 2 * 2;           // queries; keys full / empty; accumulators full / empty
constexpr int SMEM = S_BAR + NBAR * 8 + 8;             // + the tensor-memory slot
constexpr int EPI = 8, THREADS = 32 * (2 + EPI);       // load, MMA, 8 draining warps
constexpr uint32_t TM_COLS = 2 * N;                    // two accumulators of [128 blocks][256 (row, head)] fp32
constexpr float INV_SQRT_DI = 0x1.6a09e6p-4f;          // 1 / sqrt(128) = 0.08838834764831845f (1-cycle FMUL vs 25-cycle __fdiv_rn)
static_assert(RATIO == 4 && DI == 128 && HI == 4, "the checkpoint's indexer shape (cuda_thor_scores.zig checks it)");
static_assert(Q_HALF % 1024 == 0 && K_HALF % 1024 == 0, "swizzled boxes at 1,024-byte boundaries");
static_assert(SMEM + 1024 <= 227 * 1024, "one CTA a multiprocessor");

template <bool USE_DIV, bool OUT_BF16 = false>
__device__ __forceinline__ void scores_impl(const int* __restrict__ POS0, void* __restrict__ SC_raw, int NB, int rows,
                                            int chunk, const CUtensorMap& tmq, const CUtensorMap& tmk) {
#if TF_THOR_TC
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = blockIdx.x * ROWS, pos0 = __ldg(POS0);
  const int last = (pos0 + min(r0 + ROWS, rows)) >> 2;  // the group's last row's complete blocks (RATIO == 4)
  const int b_begin = blockIdx.y * chunk;
  if (last <= TOP || b_begin >= last) return;           // no sparse row, or no complete block in the range
  const int steps = (min(b_begin + chunk, last) - b_begin + BM - 1) / BM;
  const uint32_t base = su32(sm), qf = base + S_BAR, kf = qf + 8, ke = kf + 8 * STAGES, af = ke + 8 * STAGES, ae = af + 16;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + S_BAR + NBAR * 8);
  if (tid == 0) {
    bar_init(qf, 1);
    for (int i = 0; i < STAGES; ++i) {
      bar_init(kf + 8 * i, 1);
      bar_init(ke + 8 * i, 1);
    }
    for (int i = 0; i < 2; ++i) {
      bar_init(af + 8 * i, 1);
      bar_init(ae + 8 * i, 32 * EPI);
    }
    bar_init_fence();
  }
  if (warp == 1) tm_alloc(su32(slot), TM_COLS);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 0) {  // loads: the queries once, then each step's keys when the MMAs have freed its stage
    if (lane == 0) {
      bar_expect(qf, 2 * Q_HALF);
      for (int h = 0; h < 2; ++h) tma2d(base + S_Q + h * Q_HALF, &tmq, 64 * h, r0 * HI, qf);
      for (int s = 0; s < steps; ++s) {
        const int st = s % STAGES;
        bar_wait(ke + 8 * st, ((s / STAGES) & 1) ^ 1);
        bar_expect(kf + 8 * st, K_STG);
        for (int h = 0; h < 2; ++h) tma2d(base + S_K + st * K_STG + h * K_HALF, &tmk, 64 * h, b_begin + s * BM, kf + 8 * st);
      }
    }
  } else if (warp == 1) {  // MMAs: step s into accumulator s & 1 once the drain has emptied it
    bar_wait(qf, 0);
    for (int s = 0; s < steps; ++s) {
      const int st = s % STAGES, b = s & 1;
      bar_wait(ae + 8 * b, ((s >> 1) & 1) ^ 1);
      bar_wait(kf + 8 * st, (s / STAGES) & 1);
      tc_after();
      const uint32_t ks = base + S_K + st * K_STG;
#pragma unroll
      for (int k = 0; k < DI / 16; ++k)
        mma_s(tm + b * N, sdesc128(ks + (k >> 2) * K_HALF + (k & 3) * 32),
              sdesc128(base + S_Q + (k >> 2) * Q_HALF + (k & 3) * 32), idesc_bf16(N), k > 0 ? 1u : 0u);
      commit_e(ke + 8 * st);
      commit_e(af + 8 * b);
    }
  } else {  // drain: the warp's lane quarter (warp % 4) = 32 blocks, its half ((warp - 2) / 4) = 32 rows (128 columns)
    const int q = warp & 3, half = (warp - 2) >> 2;
    const float scale = USE_DIV ? __fsqrt_rn(static_cast<float>(DI)) : INV_SQRT_DI;
    for (int s = 0; s < steps; ++s) {
      const int b = s & 1, blk = b_begin + s * BM + 32 * q + lane;
      bar_wait(af + 8 * b, (s >> 1) & 1);
      tc_after();
      const uint32_t tl = tm + b * N + ((uint32_t)(32 * q) << 16) + 128 * half;
      float* out_f32 = OUT_BF16 ? nullptr : (reinterpret_cast<float*>(SC_raw) + static_cast<long long>(r0 + 32 * half) * NB + blk);
      uint16_t* out_bf16 = OUT_BF16 ? (reinterpret_cast<uint16_t*>(SC_raw) + static_cast<long long>(r0 + 32 * half) * NB + blk) : nullptr;
#pragma unroll 1
      for (int c = 0; c < 4; ++c) {
        uint32_t v[32];
        ld32(tl + 32 * c, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rl = 8 * c + i, r = r0 + 32 * half + rl;
          const int complete = (pos0 + r + 1) >> 2;
          float total = 0.0f;
#pragma unroll
          for (int h = 0; h < HI; ++h) total = __fadd_rn(total, fmaxf(__uint_as_float(v[HI * i + h]), 0.0f));
          if (r < rows && complete > TOP && blk < complete) {
            const float score = USE_DIV ? __fdiv_rn(total, scale) : __fmul_rn(total, scale);
            if constexpr (OUT_BF16) {
              out_bf16[static_cast<long long>(rl) * NB] = __bfloat16_as_ushort(__float2bfloat16_rn(score));
            } else {
              out_f32[static_cast<long long>(rl) * NB] = score;
            }
          }
        }
      }
      tc_before();
      bar_arrive(ae + 8 * b);
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 1) tm_dealloc(tm, TM_COLS);
#endif
}

}  // namespace thor_scores

// Grid: (64-row groups of the call's `rows`, `chunk`-block ranges of its blocks); thor_scores::THREADS threads;
// thor_scores::SMEM bytes. tmq: iq [rows x 4][128] bf16, boxes of 64 inputs x 256 query vectors; tmk: pooled
// [blocks][128] bf16, boxes of 64 inputs x 128 blocks; both 128-byte swizzle. SC [rows][NB] fp32: only sparse rows'
// complete blocks are written.
extern "C" __global__ void __launch_bounds__(thor_scores::THREADS, 1)
    tf_thor_scores(const int* __restrict__ POS0, float* __restrict__ SC, int NB, int rows, int chunk,
                   const __grid_constant__ CUtensorMap tmq, const __grid_constant__ CUtensorMap tmk) {
  thor_scores::scores_impl<false>(POS0, SC, NB, rows, chunk, tmq, tmk);
}

// Legacy IEEE __fdiv_rn path for instant A/B via TF_THOR_SCORES_DIV=1.
extern "C" __global__ void __launch_bounds__(thor_scores::THREADS, 1)
    tf_thor_scores_div(const int* __restrict__ POS0, float* __restrict__ SC, int NB, int rows, int chunk,
                       const __grid_constant__ CUtensorMap tmq, const __grid_constant__ CUtensorMap tmk) {
  thor_scores::scores_impl<true, false>(POS0, SC, NB, rows, chunk, tmq, tmk);
}

// V15-P3c BF16 packed score writer (2x lower DRAM score traffic paired with tf_thor_select_bf16_*; gated by TF_THOR_V15_SELECT_BF16=1).
extern "C" __global__ void __launch_bounds__(thor_scores::THREADS, 1)
    tf_thor_scores_bf16(const int* __restrict__ POS0, uint16_t* __restrict__ SC, int NB, int rows, int chunk,
                        const __grid_constant__ CUtensorMap tmq, const __grid_constant__ CUtensorMap tmk) {
  thor_scores::scores_impl<false, true>(POS0, SC, NB, rows, chunk, tmq, tmk);
}
