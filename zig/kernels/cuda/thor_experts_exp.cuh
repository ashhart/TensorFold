// Thor (sm_110a) expert-persistent W4A16 routed NVFP4 experts on tcgen05 (100% lossless):
// Minimizes BOTH W and X DRAM traffic simultaneously on Thor's 32 MiB L2:
//   - UP   (GATED=true):  TPU=4 (4 tiles = 256 gate + 256 up = 512 ch/CTA, only 2 CTAs/expert!), N=96 rows/chunk,
//                         G=2 (64 bf16/stage, 24 gather4 lanes). All 4 tiles share 1 load of B in SMEM (2x fewer X
//                         gathers than ekp, 4x fewer than TPU=1), while W (0.56 MiB/CTA -> 11.2 MiB across 20 SMs)
//                         stays 100% hot in Thor's 32 MiB L2 via L2::evict_last across all chunks of expert e!
//   - DOWN (GATED=false): TPU=8 (8 tiles = 1024 out ch/CTA, only 2 CTAs/expert!), N=128 rows/chunk, G=2.
//                         All K=512 of chunk c's B (128 KiB) is loaded ONCE into SMEM and reused across all 8 tiles!
//                         W (0.28 MiB/CTA -> 5.6 MiB across 20 SMs) stays 100% hot in Thor's 32 MiB L2 via L2::evict_last!
// Zero spills (LOCAL:0 STACK:0), 608 threads/CTA (8 decode + 8 epi + W + B + MMA), exact FP32 K-accumulation.
#pragma once

namespace tf_thor_exp {

using namespace tf_thor;

constexpr int EXP_DW = 8;             // 4 quarters x NS=2 (1 warp per k32 group of G=2)
constexpr int EXP_EW = 8;             // 4 quarters x 2 epilogue warps
constexpr int EXP_WPROD = 16;         // weight bulk-copy producer warp
constexpr int EXP_BPROD = 17;         // activation TMA gather4 producer warp
constexpr int EXP_MMAW = 18;          // tcgen05 MMA warp
constexpr int EXP_THREADS = 19 * 32;  // 608 threads/CTA
constexpr int EXP_G = 2;              // 64 bf16 inputs per K-stage
constexpr int EXP_BLK = 576;
constexpr int EXP_WTILE = 4 * EXP_G * EXP_BLK;  // 4,608 bytes per tile per K-stage
constexpr int EXP_NA = 4;             // 4 TMEM A buffers x 32 cols = 128 cols
constexpr int EXP_ACOLS = EXP_G * 16; // 32 TMEM cols per A buffer
constexpr int EXP_DCOL = EXP_NA * EXP_ACOLS;  // 128

// UP config: TPU=4, N=96 -> 4 * 96 = 384 D cols (+ 128 A = 512 TCOLS exact!)
// SMEM: SB=8 x (96*128 = 12 KiB) = 96 KiB + SW=16 x 4608 = 73,728 B (72 KiB) = 168 KiB
constexpr int UP_TPU = 4;
constexpr int UP_N = 96;
constexpr int UP_SB = 8;
constexpr int UP_SW = 16;
constexpr int UP_BSTAGE = UP_N * EXP_G * 32 * 2;  // 12,288 bytes (12 KiB, 1024B aligned)
constexpr int EXP_UP_SMEM = UP_SB * UP_BSTAGE + UP_SW * EXP_WTILE;  // 98304 + 73728 = 172,032 B (168 KiB)

// DOWN config: TPU=8, N=128, ND=3 (3 * 128 = 384 D cols + 128 A = 512 TCOLS exact!)
// SMEM: B_ALL = 8 stages x 16 KiB = 128 KiB (for KG <= 16, K <= 512) + SW=16 x 4608 = 72 KiB = 200 KiB
constexpr int DN_TPU = 8;
constexpr int DN_N = 128;
constexpr int DN_ND = 3;
constexpr int DN_SW = 16;
constexpr int DN_MAX_ST = 8;          // KG <= 16 (K <= 512)
constexpr int DN_BSTAGE = DN_N * EXP_G * 32 * 2;  // 16,384 bytes (16 KiB, 1024B aligned)
constexpr int EXP_DN_SMEM = DN_MAX_ST * DN_BSTAGE + DN_SW * EXP_WTILE;  // 131072 + 73728 = 204,800 B (200 KiB)

static_assert(EXP_UP_SMEM + 4096 <= 232448, "UP smem fits in 227 KiB");
static_assert(EXP_DN_SMEM + 4096 <= 232448, "DOWN smem fits in 227 KiB");

#if TF_THOR_TC
__device__ __forceinline__ uint64_t evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}

__device__ __forceinline__ uint64_t bdesc_exp(uint32_t bs, int j) {
  return sdesc128(bs + (uint32_t)j * 32u);
}

__device__ __forceinline__ int member_at4(const int (&mr)[4], int col) {
  const int blk = col >> 5;
  const int v = blk == 0 ? mr[0] : blk == 1 ? mr[1] : blk == 2 ? mr[2] : mr[3];
  return __shfl_sync(FULL, v, col & 31);
}

// Paired SwiGLU epilogue for 16 columns on chunk size <= 128
template <int COLS>
__device__ __forceinline__ void epi_gpairs_wide(const uint32_t (&v)[COLS], float alpha, int n0, int cnt,
                                                const int (&mr)[4], int lane, int ch, void* __restrict__ out, int N,
                                                float limit) {
  static_assert(COLS % 4 == 0, "column groups of four");
  const bool hi = lane >= 16, odd = (lane & 1) != 0;
  uint8_t* const row0 = reinterpret_cast<uint8_t*>(out) + 2 * (size_t)(ch & ~1);
  const uint32_t rowb = 2u * (uint32_t)N;
#pragma unroll
  for (int i = 0; i < COLS; i += 4) {
    if (n0 + i >= cnt) break;
    float y[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float a0 = __uint_as_float(v[i + 2 * j]) * alpha;
      const float a1 = __uint_as_float(v[i + 2 * j + 1]) * alpha;
      const float o = __shfl_xor_sync(FULL, hi ? a0 : a1, 16);
      float g = hi ? o : a0, up = hi ? a1 : o;
      if (limit > 0.f) {
        g = fminf(g, limit);
        up = fminf(fmaxf(up, -limit), limit);
      }
      y[j] = g / (1.f + expf(-g)) * up;
    }
    const float p = __shfl_xor_sync(FULL, odd ? y[0] : y[1], 1);
    const int n = n0 + i + (hi ? 1 : 0) + (odd ? 2 : 0);
    const int pr = member_at4(mr, n);
    const __nv_bfloat162 w = __floats2bfloat162_rn(odd ? p : y[0], odd ? y[1] : p);
    st_if_b32(row0 + (uint64_t)(uint32_t)pr * rowb, *reinterpret_cast<const uint32_t*>(&w), n < cnt);
  }
}

template <int COLS, bool Y16>
__device__ __forceinline__ void epi_down_wide(const uint32_t (&v)[COLS], float alpha, int n0, int cnt,
                                              const int (&mr)[4], int lane, int ch, void* __restrict__ out, int N) {
  if constexpr (Y16) {
    static_assert(COLS % 2 == 0, "column pairs");
    const bool odd = (lane & 1) != 0;
    uint8_t* const row0 = reinterpret_cast<uint8_t*>(out) + 2 * ((size_t)N + (size_t)(ch & ~1));
    const uint32_t rowb = 4u * (uint32_t)N;
#pragma unroll
    for (int i = 0; i < COLS; i += 2) {
      if (n0 + i >= cnt) break;
      const float a0 = __uint_as_float(v[i]) * alpha;
      const float a1 = __uint_as_float(v[i + 1]) * alpha;
      const float o = __shfl_xor_sync(FULL, odd ? a0 : a1, 1);
      const int n = n0 + i + (odd ? 1 : 0);
      const int pr = member_at4(mr, n);
      const __nv_bfloat162 w = __floats2bfloat162_rn(odd ? o : a0, odd ? a1 : o);
      st_if_b32(row0 + (uint64_t)(uint32_t)pr * rowb, *reinterpret_cast<const uint32_t*>(&w), n < cnt);
    }
  } else {
#pragma unroll
    for (int i = 0; i < COLS; ++i) {
      const int n = n0 + i;
      if (n >= cnt) break;
      const int pr = member_at4(mr, n);
      reinterpret_cast<float*>(out)[(size_t)pr * N + ch] = __uint_as_float(v[i]) * alpha;
    }
  }
}
#endif

// UP expert-persistent W4A16: TPU=4 (512 ch/CTA), N=96 rows/chunk, W L2-cached across chunks via evict_last!
__device__ __forceinline__ void body_up_exp(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                            const uint8_t* __restrict__ W, const float* __restrict__ scale, int KG,
                                            int NB, const int* __restrict__ items, const int* __restrict__ counts,
                                            const int* __restrict__ members, void* __restrict__ out, int N, float limit,
                                            int skip, int n_items, const CUtensorMap* tmx) {
#if TF_THOR_TC
  constexpr int NS = EXP_DW / 4;
  constexpr int CW = UP_N / 2;  // 48 cols/epilogue warp (3 x 16)
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * UP_SB + 2 * UP_SW + 2 * EXP_NA + 2 * UP_TPU];
  __shared__ uint32_t tslot;
  __shared__ int xrows[UP_N];

  uint8_t* bring = smem;
  uint8_t* wring = smem + UP_SB * UP_BSTAGE;
  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * UP_SB;
  const uint32_t wfull = bempty + 8 * UP_SB;
  const uint32_t wempty = wfull + 8 * UP_SW;
  const uint32_t afull = wempty + 8 * UP_SW;
  const uint32_t aempty = afull + 8 * EXP_NA;
  const uint32_t dfull = aempty + 8 * EXP_NA;   // 1 barrier per tile k=0..UP_TPU-1!
  const uint32_t dempty = dfull + 8 * UP_TPU;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 2;
  const int TU = (T + UP_TPU - 1) / UP_TPU;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * TU;
  const int nst = (KG + EXP_G - 1) / EXP_G;

  if (threadIdx.x == 0) {
    for (int i = 0; i < UP_SB; ++i) {
      bar_init(bfull + 8 * i, 1);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < UP_SW; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, EXP_DW);
    }
    for (int i = 0; i < EXP_NA; ++i) {
      bar_init(afull + 8 * i, EXP_DW);
      bar_init(aempty + 8 * i, 1);
    }
    for (int i = 0; i < UP_TPU; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, EXP_EW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == EXP_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = tslot;

  if (warp < EXP_DW) {
    const int q = warp & 3, sub = warp >> 2, gq = lane >> 2;
    const uint32_t sel = (gq & 1) ? 0x4341u : 0x4240u;
    const uint32_t sel2 = (gq & 1) ? 0x4431u : 0x4420u;
    int ih = 0;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, UP_TPU, un_)) continue;
      const int nt = un_.nt;
      const int nchunks = (un_.im.cnt + UP_N - 1) / UP_N;
      for (int c = 0; c < nchunks; ++c) {
        for (int st = 0; st < nst; ++st) {
          const int gc = min(EXP_G, KG - st * EXP_G);
          for (int k = 0; k < nt; ++k, ++ih) {
            const int wslot = ih % UP_SW;
            const int abuf = ih % EXP_NA;
            bar_wait(wfull + 8 * wslot, (ih / UP_SW) & 1);
            bar_wait(aempty + 8 * abuf, ((ih / EXP_NA) & 1) ^ 1);
            tc_after();
            decode_tile<true, V_CVT, EXP_G, NS>(wring + wslot * EXP_WTILE, tb + (uint32_t)(abuf * EXP_ACOLS),
                                                gc, q, sub, lane, gq, sel, sel2);
            st_wait();
            tc_before();
            __syncwarp();
            if (lane == 0) {
              bar_arrive(wempty + 8 * wslot);
              bar_arrive(afull + 8 * abuf);
            }
          }
        }
      }
    }
  } else if (warp < EXP_DW + EXP_EW) {
    const int w = warp - EXP_DW, q = w & 3, sub = w >> 2;
    const uint32_t dlane = tb + ((uint32_t)(32 * q) << 16) + (uint32_t)EXP_DCOL;
    const int c0 = sub * CW;
    int ch_idx = 0;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, UP_TPU, un_)) continue;
      const Item im = un_.im;
      const int t0 = un_.t0, nt = un_.nt;
      const float alpha = __ldg(scale + 2 * im.e + (lane >> 4));
      const int nchunks = (im.cnt + UP_N - 1) / UP_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int c_first = im.first + c * UP_N;
        const int c_cnt = min(UP_N, im.cnt - c * UP_N);
        const int nm = max(16, (c_cnt + 15) & ~15);
        int mr[4];
        mr[0] = lane < c_cnt ? __ldg(members + c_first + lane) : 0;
        mr[1] = 32 + lane < c_cnt ? __ldg(members + c_first + 32 + lane) : 0;
        mr[2] = 64 + lane < c_cnt ? __ldg(members + c_first + 64 + lane) : 0;
        mr[3] = 0;
        const uint32_t par = ch_idx & 1;
        for (int k = 0; k < nt; ++k) {
          bar_wait(dfull + 8 * k, par);
          tc_after();
          if (c0 < nm) {
            const int ch = (t0 + k) * 64 + q * 16 + (lane & 15);
#pragma unroll
            for (int h = 0; h < CW / 16; ++h) {
              uint32_t v[16];
              ld32x32x16(dlane + (uint32_t)(k * UP_N + c0 + 16 * h), v);
              if (h + 1 == CW / 16) {
                tc_before();
                __syncwarp();
                if (lane == 0) bar_arrive(dempty + 8 * k);
              }
              epi_gpairs_wide<16>(v, alpha, c0 + 16 * h, c_cnt, mr, lane, ch, out, N, limit);
            }
          } else {
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(dempty + 8 * k);
          }
        }
      }
    }
  } else if (warp == EXP_WPROD) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      const uint64_t pol_drop = evict_first();
      int ih = 0;
      for (int u = blockIdx.x; u < units; u += gridDim.x) {
        Unit un_;
        if (!unit_at(items, skip, u, T, TU, UP_TPU, un_)) continue;
        const Item im = un_.im;
        const int tile = un_.t0, nt = un_.nt;
        const int nchunks = (im.cnt + UP_N - 1) / UP_N;
        for (int c = 0; c < nchunks; ++c) {
          // Keep W in L2 while more chunks of this expert remain; evict on the final chunk!
          const uint64_t pol = (c + 1 < nchunks) ? pol_keep : pol_drop;
          for (int st = 0; st < nst; ++st) {
            const int g0 = st * EXP_G, gc = min(EXP_G, KG - g0);
            for (int k = 0; k < nt; ++k, ++ih) {
              const int wslot = ih % UP_SW;
              bar_wait(wempty + 8 * wslot, ((ih / UP_SW) & 1) ^ 1);
              const uint32_t ws = su32(wring + wslot * EXP_WTILE);
              const uint32_t fb = wfull + 8 * wslot;
              bar_expect(fb, (uint32_t)(2 * gc * 2 * BLK));
              for (int blk = 0; blk < 2; ++blk) {
                const size_t cb = (size_t)im.e * NB + (tile + k) * 2 + blk;
                bulk(ws + blk * EXP_G * 2 * BLK, W + (cb * KG + g0) * (2 * BLK),
                     (uint32_t)(gc * 2 * BLK), fb, pol);
              }
            }
          }
        }
      }
    }
  } else if (warp == EXP_BPROD) {
    int it = 0;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, UP_TPU, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + UP_N - 1) / UP_N;
      for (int c = 0; c < nchunks; ++c) {
        const int c_first = im.first + c * UP_N;
        const int c_cnt = min(UP_N, im.cnt - c * UP_N);
        __syncwarp();
        for (int n = lane; n < c_cnt; n += 32) {
          const int m = __ldg(members + c_first + n);
          xrows[n] = slots ? m / slots : m;
        }
        __syncwarp();
        const int ng = (c_cnt + 3) >> 2;
        int r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = xrows[min(4 * lane + i, c_cnt - 1)];
        const uint32_t bytes = (uint32_t)ng * 512u;
        for (int st = 0; st < nst; ++st, ++it) {
          const int slot = it % UP_SB;
          bar_wait(bempty + 8 * slot, ((it / UP_SB) & 1) ^ 1);
          if (lane == 0) bar_expect(bfull + 8 * slot, bytes);
          __syncwarp();
          if (lane < ng) {
            const uint32_t dst = su32(bring + slot * UP_BSTAGE) + (uint32_t)lane * 512u;
            gather4(dst, tmx, st * EXP_G * 32, r[0], r[1], r[2], r[3], bfull + 8 * slot);
          }
        }
      }
    }
  } else {
    int it = 0, ih = 0, ch_idx = 0;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, UP_TPU, un_)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + UP_N - 1) / UP_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int c_cnt = min(UP_N, im.cnt - c * UP_N);
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_bf16(nm, 24);
        const uint32_t epar = (ch_idx & 1) ^ 1;
        for (int st = 0; st < nst; ++st, ++it) {
          const int slot = it % UP_SB;
          const int gc = min(EXP_G, KG - st * EXP_G);
          bar_wait(bfull + 8 * slot, (it / UP_SB) & 1);
          const uint32_t bs = su32(bring + slot * UP_BSTAGE);
          for (int k = 0; k < nt; ++k, ++ih) {
            const int abuf = ih % EXP_NA;
            if (st == 0) bar_wait(dempty + 8 * k, epar);
            bar_wait(afull + 8 * abuf, (ih / EXP_NA) & 1);
            tc_after();
            const uint32_t dcol = tb + (uint32_t)(EXP_DCOL + k * UP_N);
            const uint32_t acol = tb + (uint32_t)(abuf * EXP_ACOLS);
            for (int j = 0; j < 2 * gc; ++j) {
              mma_e(dcol, acol + j * 8, bdesc_exp(bs, j), idesc, (st | j) != 0);
            }
            commit_e(aempty + 8 * abuf);
            if (st + 1 == nst) commit_e(dfull + 8 * k);
          }
          commit_e(bempty + 8 * slot);
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  if (warp == EXP_MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
#else
  __trap();
#endif
}

// DOWN expert-persistent W4A16: TPU=8 (1024 out ch/CTA, only 2 CTAs/expert!), N=128 rows/chunk,
// ALL K<=512 of chunk c's B (128 KiB) loaded ONCE into SMEM and reused across all 8 tiles!
// W (0.28 MiB/CTA) stays 100% hot in Thor's 32 MiB L2 via evict_last across all chunks of expert e!
template <bool Y16>
__device__ __forceinline__ void body_down_exp(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                              const uint8_t* __restrict__ W, const float* __restrict__ scale, int KG,
                                              int NB, const int* __restrict__ items, const int* __restrict__ counts,
                                              const int* __restrict__ members, void* __restrict__ out, int N,
                                              float limit, int skip, int n_items, const CUtensorMap* tmx) {
#if TF_THOR_TC
  (void)X; (void)x_stride; (void)slots; (void)limit;
  constexpr int NS = EXP_DW / 4;
  constexpr int CW = DN_N / 2;  // 64 cols/epilogue warp
  extern __shared__ __align__(1024) uint8_t smem[];
  // Barriers: bfull[DN_MAX_ST] (each K-stage ready for chunk c), bdone (all nt tiles finished reading B of chunk c),
  //           wfull[DN_SW], wempty[DN_SW], afull[EXP_NA], aempty[EXP_NA], dfull[DN_ND], dempty[DN_ND]
  __shared__ __align__(8) uint64_t bars[DN_MAX_ST + 1 + 2 * DN_SW + 2 * EXP_NA + 2 * DN_ND];
  __shared__ uint32_t tslot;
  __shared__ int xrows[DN_N];

  uint8_t* bmem = smem;                                 // 128 KiB (DN_MAX_ST x 16 KiB)
  uint8_t* wring = smem + DN_MAX_ST * DN_BSTAGE;        // 72 KiB (DN_SW x 4608)
  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bdone = bfull + 8 * DN_MAX_ST;
  const uint32_t wfull = bdone + 8;
  const uint32_t wempty = wfull + 8 * DN_SW;
  const uint32_t afull = wempty + 8 * DN_SW;
  const uint32_t aempty = afull + 8 * EXP_NA;
  const uint32_t dfull = aempty + 8 * EXP_NA;
  const uint32_t dempty = dfull + 8 * DN_ND;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 4;
  const int TU = (T + DN_TPU - 1) / DN_TPU;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * TU;
  const int nst = (KG + EXP_G - 1) / EXP_G;

  if (threadIdx.x == 0) {
    for (int i = 0; i < DN_MAX_ST; ++i) bar_init(bfull + 8 * i, 1);
    bar_init(bdone, 1);
    for (int i = 0; i < DN_SW; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, EXP_DW);
    }
    for (int i = 0; i < EXP_NA; ++i) {
      bar_init(afull + 8 * i, EXP_DW);
      bar_init(aempty + 8 * i, 1);
    }
    for (int i = 0; i < DN_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, EXP_EW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == EXP_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = tslot;

  if (warp < EXP_DW) {
    const int q = warp & 3, sub = warp >> 2, gq = lane >> 2;
    const uint32_t sel = (gq & 1) ? 0x4341u : 0x4240u;
    const uint32_t sel2 = (gq & 1) ? 0x4431u : 0x4420u;
    int ih = 0;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, DN_TPU, un_)) continue;
      const int nt = un_.nt;
      const int nchunks = (un_.im.cnt + DN_N - 1) / DN_N;
      for (int c = 0; c < nchunks; ++c) {
        // Tile outer, K-stage inner: finishes each tile in 8 stages -> fires epilogue immediately!
        for (int k = 0; k < nt; ++k) {
          for (int st = 0; st < nst; ++st, ++ih) {
            const int wslot = ih % DN_SW;
            const int abuf = ih % EXP_NA;
            const int gc = min(EXP_G, KG - st * EXP_G);
            bar_wait(wfull + 8 * wslot, (ih / DN_SW) & 1);
            bar_wait(aempty + 8 * abuf, ((ih / EXP_NA) & 1) ^ 1);
            tc_after();
            decode_tile<false, V_CVT, EXP_G, NS>(wring + wslot * EXP_WTILE, tb + (uint32_t)(abuf * EXP_ACOLS),
                                                 gc, q, sub, lane, gq, sel, sel2);
            st_wait();
            tc_before();
            __syncwarp();
            if (lane == 0) {
              bar_arrive(wempty + 8 * wslot);
              bar_arrive(afull + 8 * abuf);
            }
          }
        }
      }
    }
  } else if (warp < EXP_DW + EXP_EW) {
    const int w = warp - EXP_DW, q = w & 3, sub = w >> 2;
    const uint32_t dlane = tb + ((uint32_t)(32 * q) << 16) + (uint32_t)EXP_DCOL;
    const int c0 = sub * CW;
    int di = 0;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, DN_TPU, un_)) continue;
      const Item im = un_.im;
      const int t0 = un_.t0, nt = un_.nt;
      const float alpha = __ldg(scale + im.e);
      const int nchunks = (im.cnt + DN_N - 1) / DN_N;
      for (int c = 0; c < nchunks; ++c) {
        const int c_first = im.first + c * DN_N;
        const int c_cnt = min(DN_N, im.cnt - c * DN_N);
        const int nm = max(16, (c_cnt + 15) & ~15);
        int mr[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int idx = b * 32 + lane;
          mr[b] = idx < c_cnt ? __ldg(members + c_first + idx) : 0;
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN_ND;
          bar_wait(dfull + 8 * db, (di / DN_ND) & 1);
          tc_after();
          if (c0 < nm) {
            const int ch = (t0 + k) * 128 + q * 32 + lane;
#pragma unroll
            for (int h = 0; h < CW / 16; ++h) {
              uint32_t v[16];
              ld32x32x16(dlane + (uint32_t)(db * DN_N + c0 + 16 * h), v);
              if (h + 1 == CW / 16) {
                tc_before();
                __syncwarp();
                if (lane == 0) bar_arrive(dempty + 8 * db);
              }
              epi_down_wide<16, Y16>(v, alpha, c0 + 16 * h, c_cnt, mr, lane, ch, out, N);
            }
          } else {
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(dempty + 8 * db);
          }
        }
      }
    }
  } else if (warp == EXP_WPROD) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      const uint64_t pol_drop = evict_first();
      int ih = 0;
      for (int u = blockIdx.x; u < units; u += gridDim.x) {
        Unit un_;
        if (!unit_at(items, skip, u, T, TU, DN_TPU, un_)) continue;
        const Item im = un_.im;
        const int tile = un_.t0, nt = un_.nt;
        const int nchunks = (im.cnt + DN_N - 1) / DN_N;
        for (int c = 0; c < nchunks; ++c) {
          const uint64_t pol = (c + 1 < nchunks) ? pol_keep : pol_drop;
          for (int k = 0; k < nt; ++k) {
            for (int st = 0; st < nst; ++st, ++ih) {
              const int wslot = ih % DN_SW;
              const int g0 = st * EXP_G, gc = min(EXP_G, KG - g0);
              bar_wait(wempty + 8 * wslot, ((ih / DN_SW) & 1) ^ 1);
              const uint32_t ws = su32(wring + wslot * EXP_WTILE);
              const uint32_t fb = wfull + 8 * wslot;
              bar_expect(fb, (uint32_t)(4 * gc * BLK));
              for (int blk = 0; blk < 4; ++blk) {
                const size_t cb = (size_t)im.e * NB + (tile + k) * 4 + blk;
                bulk(ws + blk * EXP_G * BLK, W + (cb * KG + g0) * BLK, (uint32_t)(gc * BLK), fb, pol);
              }
            }
          }
        }
      }
    }
  } else if (warp == EXP_BPROD) {
    int ch_idx = 0;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, DN_TPU, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + DN_N - 1) / DN_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        // Wait until previous chunk's all nt tiles finished reading bmem
        bar_wait(bdone, (ch_idx & 1) ^ 1);
        const int c_first = im.first + c * DN_N;
        const int c_cnt = min(DN_N, im.cnt - c * DN_N);
        __syncwarp();
        for (int n = lane; n < c_cnt; n += 32) {
          xrows[n] = __ldg(members + c_first + n);
        }
        __syncwarp();
        const int ng = (c_cnt + 3) >> 2;
        int r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = xrows[min(4 * lane + i, c_cnt - 1)];
        const uint32_t bytes = (uint32_t)ng * 512u;
        for (int st = 0; st < nst; ++st) {
          if (lane == 0) bar_expect(bfull + 8 * st, bytes);
          __syncwarp();
          if (lane < ng) {
            const uint32_t dst = su32(bmem + st * DN_BSTAGE) + (uint32_t)lane * 512u;
            gather4(dst, tmx, st * EXP_G * 32, r[0], r[1], r[2], r[3], bfull + 8 * st);
          }
        }
      }
    }
  } else {
    int ih = 0, di = 0, ch_idx = 0;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, DN_TPU, un_)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + DN_N - 1) / DN_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int c_cnt = min(DN_N, im.cnt - c * DN_N);
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_bf16(nm, 24);
        const uint32_t bpar = ch_idx & 1;
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN_ND;
          bar_wait(dempty + 8 * db, ((di / DN_ND) & 1) ^ 1);
          const uint32_t dcol = tb + (uint32_t)(EXP_DCOL + db * DN_N);
          for (int st = 0; st < nst; ++st, ++ih) {
            const int abuf = ih % EXP_NA;
            const int gc = min(EXP_G, KG - st * EXP_G);
            if (k == 0) bar_wait(bfull + 8 * st, bpar);
            bar_wait(afull + 8 * abuf, (ih / EXP_NA) & 1);
            tc_after();
            const uint32_t bs = su32(bmem + st * DN_BSTAGE);
            const uint32_t acol = tb + (uint32_t)(abuf * EXP_ACOLS);
            for (int j = 0; j < 2 * gc; ++j) {
              mma_e(dcol, acol + j * 8, bdesc_exp(bs, j), idesc, (st | j) != 0);
            }
            commit_e(aempty + 8 * abuf);
          }
          commit_e(dfull + 8 * db);
        }
        commit_e(bdone);
      }
    }
  }
  tc_before();
  __syncthreads();
  if (warp == EXP_MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
#else
  __trap();
#endif
}

}  // namespace tf_thor_exp
