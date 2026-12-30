// Opt-in Thor (sm_110a) tcgen05 BF16 QSA block-score kernel: ReLU dot sums over 4 index heads scaled by 1/sqrt(128).
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/thor_tc.cuh"

namespace tf_thor_scores {

using namespace tf_thor_tc;

constexpr int DI = 128, HI = 4, RATIO = 4, TOP = 512;
constexpr int ROWS = 64, N_COLS = ROWS * HI, BM = 128;
constexpr int Q_HALF = N_COLS * 128, K_HALF = BM * 128;
constexpr int K_STAGE = 2 * K_HALF, STAGES = 4;
constexpr int OFF_Q = 0, OFF_K = 2 * Q_HALF, OFF_BAR = OFF_K + STAGES * K_STAGE;
constexpr int NBAR = 1 + 2 * STAGES + 4;
constexpr int SMEM_BYTES = OFF_BAR + NBAR * 8 + 8;
constexpr int DRAIN_WARPS = 8, THREADS = 32 * (2 + DRAIN_WARPS);
constexpr uint32_t TMEM_COLS = 2 * N_COLS;
constexpr float INV_SQRT_DI = 0x1.6a09e6p-4f;

static_assert(RATIO == 4 && DI == 128 && HI == 4, "fixed QSA indexer geometry");
static_assert(Q_HALF % 1024 == 0 && K_HALF % 1024 == 0, "128B swizzle boxes require 1,024-byte alignment");
static_assert(SMEM_BYTES + 1024 <= 227 * 1024, "one CTA must fit sm_110 opt-in shared memory");

__device__ __forceinline__ void score_tile(const int* __restrict__ pos0_ptr, float* __restrict__ scores_out, int nb,
                                           int rows, int chunk_blocks, const CUtensorMap& q_map,
                                           const CUtensorMap& k_map) {
#if TF_THOR_TC
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int r0 = static_cast<int>(blockIdx.x) * ROWS, pos0 = __ldg(pos0_ptr);
  const int tail_span = pos0 + min(r0 + ROWS, rows);
  const int last = tail_span > 0 ? (tail_span >> 2) : 0;
  const int b_begin = static_cast<int>(blockIdx.y) * chunk_blocks;
  const int limit = min(last, nb);
  if (nb <= 0 || rows <= 0 || chunk_blocks <= 0 || last <= TOP || b_begin >= limit) return;

  const int steps = (min(b_begin + chunk_blocks, limit) - b_begin + BM - 1) / BM;
  const uint32_t base = shared_u32(smem), q_full = base + OFF_BAR, k_full = q_full + 8;
  const uint32_t k_empty = k_full + 8 * STAGES, a_full = k_empty + 8 * STAGES, a_empty = a_full + 16;
  uint32_t* const tm_slot = reinterpret_cast<uint32_t*>(smem + OFF_BAR + NBAR * 8);

  if (tid == 0) {
    mbar_init(q_full, 1);
    for (int i = 0; i < STAGES; ++i) {
      mbar_init(k_full + 8 * i, 1);
      mbar_init(k_empty + 8 * i, 1);
    }
    for (int i = 0; i < 2; ++i) {
      mbar_init(a_full + 8 * i, 1);
      mbar_init(a_empty + 8 * i, 32 * DRAIN_WARPS);
    }
    mbar_init_fence();
  }
  if (warp == 1) tmem_alloc(shared_u32(tm_slot), TMEM_COLS);
  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  const uint32_t tm = *tm_slot;

  if (warp == 0) {
    if (lane == 0) {
      mbar_expect_tx(q_full, 2 * Q_HALF);
      for (int h = 0; h < 2; ++h) tma_load_2d(base + OFF_Q + h * Q_HALF, &q_map, 64 * h, r0 * HI, q_full);
      for (int s = 0; s < steps; ++s) {
        const int st = s % STAGES;
        mbar_wait(k_empty + 8 * st, ((s / STAGES) & 1) ^ 1);
        mbar_expect_tx(k_full + 8 * st, K_STAGE);
        for (int h = 0; h < 2; ++h) {
          tma_load_2d(base + OFF_K + st * K_STAGE + h * K_HALF, &k_map, 64 * h, b_begin + s * BM, k_full + 8 * st);
        }
      }
    }
  } else if (warp == 1) {
    mbar_wait(q_full, 0);
    for (int s = 0; s < steps; ++s) {
      const int st = s % STAGES, buf = s & 1;
      mbar_wait(a_empty + 8 * buf, ((s >> 1) & 1) ^ 1);
      mbar_wait(k_full + 8 * st, (s / STAGES) & 1);
      tc_fence_after();
      const uint32_t k_stage = base + OFF_K + st * K_STAGE;
#pragma unroll
      for (int k = 0; k < DI / 16; ++k) {
        const uint64_t da = swizzle128_desc(k_stage + (k >> 2) * K_HALF + (k & 3) * 32);
        const uint64_t db = swizzle128_desc(base + OFF_Q + (k >> 2) * Q_HALF + (k & 3) * 32);
        tc_mma_bf16(tm + buf * N_COLS, da, db, bf16_idesc(N_COLS), k > 0 ? 1u : 0u);
      }
      tc_commit_mbar(k_empty + 8 * st);
      tc_commit_mbar(a_full + 8 * buf);
    }
  } else {
    const int quarter = warp & 3, half = (warp - 2) >> 2;
    for (int s = 0; s < steps; ++s) {
      const int buf = s & 1, blk = b_begin + s * BM + 32 * quarter + lane;
      mbar_wait(a_full + 8 * buf, (s >> 1) & 1);
      tc_fence_after();
      const uint32_t tl = tm + buf * N_COLS + (static_cast<uint32_t>(32 * quarter) << 16) + 128 * half;
      float* const out_base = scores_out + static_cast<long long>(r0 + 32 * half) * nb + blk;
#pragma unroll 1
      for (int c = 0; c < 4; ++c) {
        uint32_t vals[32];
        tmem_load_32x32(tl + 32 * c, vals);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rl = 8 * c + i, r = r0 + 32 * half + rl;
          const int span = (r < rows) ? (pos0 + r + 1) : 0;
          const int complete = span > 0 ? (span >> 2) : 0;
          float total = 0.0f;
#pragma unroll
          for (int h = 0; h < HI; ++h) {
            const float dot = __uint_as_float(vals[HI * i + h]);
            total = __fadd_rn(total, (dot <= 0.0f) ? 0.0f : dot);
          }
          if (r < rows && complete > TOP && blk < complete && blk < nb) {
            out_base[static_cast<long long>(rl) * nb] = __fmul_rn(total, INV_SQRT_DI);
          }
        }
      }
      tc_fence_before();
      mbar_arrive(a_empty + 8 * buf);
    }
  }

  tc_fence_before();
  __syncthreads();
  tc_fence_after();
  if (warp == 1) tmem_dealloc(tm, TMEM_COLS);
#else
  (void)pos0_ptr; (void)scores_out; (void)nb; (void)rows; (void)chunk_blocks; (void)q_map; (void)k_map;
  (void)TOP; (void)OFF_Q; (void)TMEM_COLS; (void)INV_SQRT_DI;
#endif
}

}  // namespace tf_thor_scores

// Grid: (ceil(rows/64), ceil(blocks/chunk_blocks)), 320 threads, 196,720 B dynamic SMEM on sm_110a.
extern "C" __global__ void __launch_bounds__(tf_thor_scores::THREADS, 1)
    tf_thor_qsa_scores(const int* __restrict__ pos0_ptr, float* __restrict__ scores_out, int nb, int rows,
                       int chunk_blocks, const __grid_constant__ CUtensorMap q_map,
                       const __grid_constant__ CUtensorMap k_map) {
  tf_thor_scores::score_tile(pos0_ptr, scores_out, nb, rows, chunk_blocks, q_map, k_map);
}
