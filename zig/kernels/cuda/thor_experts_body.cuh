// Persistent CTA body for Thor W4A16 routed NVFP4 experts (dead _ekc/V_CL and probes stripped).
namespace tf_thor {
// One persistent CTA an SM; units = (item, 128-lane channel tile); every role walks the same units and stages. V_T2: units =
// (item, two channel tiles) on prompt plans; the A buffers and D parts then ring by tile (ih), the rows and weights by stage.
template <bool GATED, int NMAX, int S, int PARTS, int VAR, int DWT = DW>
__device__ __forceinline__ void body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                     const uint8_t* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                                     const int* __restrict__ items, const int* __restrict__ counts,
                                     const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip,
                                     int n_items, const CUtensorMap* tmx = nullptr) {
#if TF_THOR_TC
  // DWT decode warps (16, or 8 taking two k32 groups a stage each); the other roles follow them
  constexpr bool M2 = (VAR & V_M2) != 0 && NMAX == 16;
  constexpr bool TMA = (VAR & V_TMA) != 0 && NMAX == 64;  // rows by TMA: tmx maps X (columns K, rows its rows)
  constexpr int RW = M2 ? 1 : 2, MWN = M2 ? 2 : 1;  // row-gather warps, MMA warps
  constexpr int DW = DWT, NS = DW / 4, WPROD = DW + EW, BPROD = WPROD + 1, MMAW = BPROD + RW;
  constexpr int G = ((VAR & V_G8) != 0 && NMAX == 16) ? 8 : tf_thor::G;  // k32 groups a stage
  constexpr bool TWO = (VAR & V_T2) != 0 && NMAX == 64;  // V_T2: a unit takes two channel tiles of an item
  constexpr int TPU = TWO ? 2 : 1;                       // channel tiles a unit
  constexpr bool KA = (VAR & V_KA) != 0 && TWO;          // V_KA: all of K in the unit's D set (ds = unit & 1)
  constexpr bool Y16 = (VAR & V_Y16) != 0 && !GATED;     // V_Y16: the down sums stored as bf16 (epi_col)
  constexpr bool P2 = Y16 && (VAR & V_P2) != 0;          // V_P2: Y16's stores two channels a lane (epi_pairs)
  constexpr bool GP = GATED && KA && (VAR & V_P2) != 0;  // V_P2 on the gate-up: SwiGLU four columns a group (epi_gpairs)
  static_assert(!GATED || KA || (VAR & V_P2) == 0, "V_P2 on the gate-up: the V_KA epilogue only");
  constexpr int WTILE = 4 * G * BLK;                     // a stage's weight blocks of one tile
  constexpr int WSTAGE = TPU * WTILE;
  constexpr int NA = G == 8 ? 3 : tf_thor::NA;
  constexpr int ACOLS = G * 16;
  constexpr int DCOL = NA * ACOLS;
  constexpr int BSTAGE = NMAX * G * 32 * 2;  // a stage's rows: [K/8][NMAX/8][8 rows][16 bytes]
  constexpr int LAG = S - 2 < 3 ? S - 2 : 3;  // row stages issued past the oldest unpublished one (small: an MMA
                                               // must not wait on slots that only recent MMAs free)
  constexpr int KPP = 2 * G / PARTS;         // K-steps a D part sums in the tensor core
  constexpr int ND = TWO ? 2  // D buffers in flight (V_T2: tile D parts, so one a tile)
                         : ((TCOLS - DCOL) / (PARTS * NMAX)) < 4 ? (TCOLS - DCOL) / (PARTS * NMAX) : 4;
  static_assert(ND >= 1 && DCOL + ND * PARTS * NMAX <= TCOLS, "tensor memory: A buffers and D parts");
  constexpr int SCOL = DCOL + ND * PARTS * NMAX;  // V_T2: the unit's running sums (fp32), NMAX columns a tile
  static_assert(!TWO || (PARTS == 1 && SCOL + TPU * NMAX <= TCOLS), "tensor memory: V_T2's A buffers, D parts and sums");
  static_assert(!KA || (ND == 2 && DCOL + 2 * TPU * NMAX <= TCOLS), "tensor memory: V_KA's A buffers and two D sets");
  constexpr int CW = NMAX / 2;               // columns a sum + epilogue warp owns: 8 on decode plans, 32 on prompts
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[3 * S + 2 * NA + 2 * ND];
  __shared__ uint32_t tslot;
  __shared__ int xrows[2][NMAX];
  uint8_t* wring = smem;
  uint8_t* bring = smem + S * WSTAGE;
  const uint32_t wfull = su32(&bars[0]), bfull = wfull + 8 * S, empty = wfull + 16 * S;
  const uint32_t afull = wfull + 24 * S, aempty = afull + 8 * NA, dfull = aempty + 8 * NA, dempty = dfull + 8 * ND;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = GATED ? NB / 2 : NB / 4;  // channel tiles an item
  const int TU = TWO ? (T + 1) >> 1 : T;  // units an item (V_T2: an odd T leaves its last unit one tile)
  const int ni = min(n_items, __ldg(counts));  // the plan's items (counts[0]); past them the buffer is stale
  const int units = ni * TU;
  const int nst = (KG + G - 1) / G;

  if (threadIdx.x == 0) {
    for (int i = 0; i < S; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(bfull + 8 * i, TMA ? 1 : RW);
      bar_init(empty + 8 * i, DW + 1);
    }
    for (int i = 0; i < NA; ++i) {
      bar_init(afull + 8 * i, DW);
      bar_init(aempty + 8 * i, 1);
    }
    for (int i = 0; i < ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, EW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = tslot;

  if (warp < DW) {
    // decode: warp (q, sub) owns lanes 32q..32q+31 and decodes the stage's k32 groups g = sub (mod NS)
    const int q = warp & 3, sub = warp >> 2, gq = lane >> 2;
    const uint32_t sel = (gq & 1) ? 0x4341u : 0x4240u;
    const uint32_t sel2 = (gq & 1) ? 0x4431u : 0x4420u;
    int it = 0;
    if constexpr (TWO) {
      // V_T2: tile k of a stage decodes into the tile ring's next A buffer (ih); the stage's weight slot is released
      // once the unit's tiles are read
      int ih = 0;
      for (int u = blockIdx.x; u < units; u += gridDim.x) {
        Unit un_;
        if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
        const int nt = un_.nt;
        for (int st = 0; st < nst; ++st, ++it) {
          const int slot = it % S;
          const int gc = min(G, KG - st * G);
          bar_wait(wfull + 8 * slot, (it / S) & 1);
          for (int k = 0; k < nt; ++k, ++ih) {
            const int abuf = ih % NA;
            bar_wait(aempty + 8 * abuf, ((ih / NA) & 1) ^ 1);
            tc_after();
              decode_tile<GATED, VAR, G, NS>(wring + slot * WSTAGE + k * WTILE, tb + (uint32_t)(abuf * ACOLS),
                                                     gc, q, sub, lane, gq, sel, sel2);
            st_wait();
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(afull + 8 * abuf);
          }
          if (lane == 0) bar_arrive(empty + 8 * slot);
        }
      }
    } else {
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      const int iu = u / T;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      for (int st = 0; st < nst; ++st, ++it) {
        const int slot = it % S, abuf = it % NA;
        const int gc = min(G, KG - st * G);
        bar_wait(wfull + 8 * slot, (it / S) & 1);
        bar_wait(aempty + 8 * abuf, ((it / NA) & 1) ^ 1);
        tc_after();
        decode_tile<GATED, VAR, G, NS>(wring + slot * WSTAGE, tb + (uint32_t)(abuf * ACOLS), gc, q, sub, lane, gq, sel,
                                       sel2);
        st_wait();
        tc_before();
        __syncwarp();
        if (lane == 0) {
          bar_arrive(empty + 8 * slot);
          bar_arrive(afull + 8 * abuf);
        }
      }
    }
    }
  } else if (warp < DW + EW) {
    // sums + epilogue: warp (q, e) owns lanes 32q..32q+31 and the item's columns e*CW..e*CW+CW-1. Each stage's MMAs sum
    // into fresh D parts of KPP K-steps; the parts are added to fp32 registers in a fixed order (parts, then stages), so
    // a column's bits never depend on another column, the tile or the call.
    const int w = warp - DW, q = w & 3, sub = w >> 2;
    const uint32_t dlane = tb + ((uint32_t)(32 * q) << 16) + (uint32_t)DCOL;
    const int c0 = sub * CW;
    int it = 0;
    if constexpr (KA) {
      // V_KA: the unit's D set holds each tile's sums over all of K; read 16 columns at a time, the set is free once
      // the last 16 are in registers, and the epilogue runs on them (trace: lap 1 holds the reads and the epilogue)
      int un = 0;
      for (int u = blockIdx.x; u < units; u += gridDim.x) {
        Unit un_;
        if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
        const Item im = un_.im;
        const int t0 = un_.t0, nt = un_.nt;
        const int nm = max(16, (im.cnt + 15) & ~15);
        const int m0 = lane < im.cnt ? __ldg(members + im.first + lane) : 0;
        const int m1 = lane + 32 < im.cnt ? __ldg(members + im.first + 32 + lane) : 0;
        const float alpha = GATED ? __ldg(scale + 2 * im.e + (lane >> 4)) : __ldg(scale + im.e);
        const int ds = un & 1;
        bar_wait(dfull + 8 * ds, (un >> 1) & 1);
        tc_after();
        if (c0 < nm) {
          for (int k = 0; k < nt; ++k) {
            const int ch = GATED ? (t0 + k) * 64 + q * 16 + (lane & 15) : (t0 + k) * 128 + q * 32 + lane;
#pragma unroll
            for (int h = 0; h < CW / 16; ++h) {
              uint32_t v[16];
              ld32x32x16(dlane + (uint32_t)((ds * TPU + k) * NMAX + c0 + 16 * h), v);
              if (k + 1 == nt && h + 1 == CW / 16) {  // the set is in registers: free it for the unit after next
                tc_before();
                __syncwarp();
                if (lane == 0) bar_arrive(dempty + 8 * ds);
              }
              if constexpr (GP)
                epi_gpairs<16>(v, alpha, c0 + 16 * h, im.cnt, m0, m1, lane, ch, out, N, limit);
              else
#pragma unroll
                for (int i = 0; i < 16; ++i)
                  epi_col<GATED, Y16>(__uint_as_float(v[i]), alpha, c0 + 16 * h + i, im.cnt, m0, m1, lane, ch, out, N, limit);
            }
          }
        } else {
          tc_before();
          __syncwarp();
          if (lane == 0) bar_arrive(dempty + 8 * ds);
        }
        it += nst;
        ++un;
      }
    } else if constexpr (TWO) {
      // V_T2: tile k's D part of a stage is read 16 columns at a time (its buffer is free once the last 16 are in
      // registers), each added to the tile's running sums in tensor memory in the base's order (+0, then the stages'
      // parts in turn, fp32 adds); the last stage's sums run the epilogue (trace: lap 1 holds it)
      const uint32_t slane = tb + ((uint32_t)(32 * q) << 16) + (uint32_t)SCOL;
      int ih = 0;
      for (int u = blockIdx.x; u < units; u += gridDim.x) {
        const int iu = u / TU, t0 = (u - iu * TU) * TPU, nt = min(TPU, T - t0);
        const Item im = item_of(items, iu, skip);
        if (im.cnt <= 0) continue;
        const int nm = max(16, (im.cnt + 15) & ~15);
        const int m0 = lane < im.cnt ? __ldg(members + im.first + lane) : 0;
        const int m1 = lane + 32 < im.cnt ? __ldg(members + im.first + 32 + lane) : 0;
        const float alpha = GATED ? __ldg(scale + 2 * im.e + (lane >> 4)) : __ldg(scale + im.e);
        for (int st = 0; st < nst; ++st, ++it) {
          for (int k = 0; k < nt; ++k, ++ih) {
            const int db = ih % ND;
            bar_wait(dfull + 8 * db, (ih / ND) & 1);
            tc_after();
            if (c0 < nm) {
              const uint32_t sc = slane + (uint32_t)(k * NMAX + c0);
              const int ch = GATED ? (t0 + k) * 64 + q * 16 + (lane & 15) : (t0 + k) * 128 + q * 32 + lane;
              if (st > 0) st_wait();  // the previous stage's sums are in tensor memory before they are read back
#pragma unroll
              for (int h = 0; h < CW / 16; ++h) {
                uint32_t v[16], sm[16];
                ld32x32x16(dlane + (uint32_t)(db * NMAX + c0 + 16 * h), v);
                if (h + 1 == CW / 16) {  // the D part is in registers: its buffer is free
                  tc_before();
                  __syncwarp();
                  if (lane == 0) bar_arrive(dempty + 8 * db);
                }
                if (st > 0)
                  ld32x32x16(sc + 16 * h, sm);
                else
#pragma unroll
                  for (int i = 0; i < 16; ++i) sm[i] = 0u;  // +0, the base's acc before its first add
#pragma unroll
                for (int i = 0; i < 16; ++i)
                  sm[i] = __float_as_uint(__fadd_rn(__uint_as_float(sm[i]), __uint_as_float(v[i])));
                if (st + 1 < nst)
                  st32x32x16(sc + 16 * h, sm);
                else if constexpr (P2)
                  epi_pairs<16>(sm, alpha, c0 + 16 * h, im.cnt, m0, m1, lane, ch, out, N);
                else
#pragma unroll
                  for (int i = 0; i < 16; ++i)
                    epi_col<GATED, Y16>(__uint_as_float(sm[i]), alpha, c0 + 16 * h + i, im.cnt, m0, m1, lane, ch, out, N, limit);
              }
            } else {
              tc_before();
              __syncwarp();
              if (lane == 0) bar_arrive(dempty + 8 * db);
            }
          }
        }
      }
    } else {
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      const int iu = u / T, tile = u - iu * T;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      const int nm = max(16, (im.cnt + 15) & ~15);
      // the epilogue's operands: lane 32q + lane's channel, one column a row of the item (V_EPI: loaded before the stages)
      int m0 = 0, m1 = 0, ch;
      float alpha = 0.f;
      if constexpr ((VAR & V_EPI) != 0) {
        m0 = lane < im.cnt ? __ldg(members + im.first + lane) : 0;
        m1 = lane + 32 < im.cnt ? __ldg(members + im.first + 32 + lane) : 0;
        alpha = GATED ? __ldg(scale + 2 * im.e + (lane >> 4)) : __ldg(scale + im.e);
      }
      float acc[CW];
#pragma unroll
      for (int i = 0; i < CW; ++i) acc[i] = 0.f;
      for (int st = 0; st < nst; ++st, ++it) {
        const int db = it % ND, np = (2 * min(G, KG - st * G) + KPP - 1) / KPP;
        bar_wait(dfull + 8 * db, (it / ND) & 1);
        tc_after();
        if (c0 < nm)
          for (int pp = 0; pp < np; ++pp) {
            uint32_t v[CW];
            ldcols<CW, (VAR & V_EPI) != 0>(dlane + (uint32_t)((db * PARTS + pp) * NMAX + c0), v);
#pragma unroll
            for (int i = 0; i < CW; ++i) acc[i] += __uint_as_float(v[i]);
          }
        tc_before();
        __syncwarp();
        if (lane == 0) bar_arrive(dempty + 8 * db);
      }
      if constexpr ((VAR & V_EPI) == 0) {
        m0 = lane < im.cnt ? __ldg(members + im.first + lane) : 0;
        m1 = lane + 32 < im.cnt ? __ldg(members + im.first + 32 + lane) : 0;
        alpha = GATED ? __ldg(scale + 2 * im.e + (lane >> 4)) : __ldg(scale + im.e);
      }
      ch = GATED ? tile * 64 + q * 16 + (lane & 15) : tile * 128 + q * 32 + lane;
      if constexpr (P2) {
        if (c0 < nm) epi_pairs<CW>(acc, alpha, c0, im.cnt, m0, m1, lane, ch, out, N);
      } else if (c0 < nm)
#pragma unroll
        for (int i = 0; i < CW; ++i) epi_col<GATED, Y16>(acc[i], alpha, c0 + i, im.cnt, m0, m1, lane, ch, out, N, limit);
    }
    }
  } else if (warp == WPROD) {
    // weight blocks: one bulk copy a block row of a stage, evict-first
    if (lane == 0) {
      const uint64_t pol = evict_first();
      int it = 0;
      for (int u = blockIdx.x; u < units; u += gridDim.x) {
        Unit un_;
        if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
        const Item im = un_.im;
        const int tile = un_.t0, nt = TWO ? un_.nt : 1;
        for (int st = 0; st < nst; ++st, ++it) {
          const int slot = it % S;
          const int g0 = st * G, gc = min(G, KG - g0);
          bar_wait(empty + 8 * slot, ((it / S) & 1) ^ 1);
          const uint32_t ws = su32(wring + slot * WSTAGE);
          const uint32_t fb = wfull + 8 * slot;
          if (GATED) {
            bar_expect(fb, (uint32_t)(nt * 2 * gc * 2 * BLK));
            for (int k = 0; k < nt; ++k)
              for (int blk = 0; blk < 2; ++blk) {
                const size_t cb = (size_t)im.e * NB + (tile + k) * 2 + blk;
                bulk(ws + k * WTILE + blk * G * 2 * BLK, W + (cb * KG + g0) * (2 * BLK), (uint32_t)(gc * 2 * BLK), fb, pol);
              }
          } else {
            bar_expect(fb, (uint32_t)(nt * 4 * gc * BLK));
            for (int k = 0; k < nt; ++k)
              for (int blk = 0; blk < 4; ++blk) {
                const size_t cb = (size_t)im.e * NB + (tile + k) * 4 + blk;
                bulk(ws + k * WTILE + blk * G * BLK, W + (cb * KG + g0) * BLK, (uint32_t)(gc * BLK), fb, pol);
              }
          }
        }
      }
    }
  } else if (warp < MMAW) {
    if constexpr (TMA) {
      // rows by TMA (one warp; the second idles): the unit's row indices once, then each stage's rows land as [2 K halves]
      // [NMAX rows][128 bytes] in 128-byte swizzled atoms, one tile::gather4 a lane (lane: K half h, rows 4g..4g+3); a
      // short last group repeats the item's last row (MMA columns past its rows are never read back)
      if (warp == BPROD) {
        int* xr = xrows[0];
        if (lane == 0 && (su32(bring) & 1023u) != 0) __trap();
        const int h = lane >> 4, g = lane & 15;
        int it = 0;
        for (int u = blockIdx.x; u < units; u += gridDim.x) {
          Unit un_;
          if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
          const Item im = un_.im;
          if (im.cnt > NMAX) __trap();
          __syncwarp();
          for (int n = lane; n < im.cnt; n += 32) {
            const int m = __ldg(members + im.first + n);
            xr[n] = (GATED && slots) ? m / slots : m;
          }
          __syncwarp();
          const int ng = (im.cnt + 3) >> 2;
          int r[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) r[i] = xr[min(4 * g + i, im.cnt - 1)];
          const uint32_t bytes = (uint32_t)ng * 2u * 512u;
          for (int st = 0; st < nst; ++st, ++it) {
            const int slot = it % S;
            bar_wait(empty + 8 * slot, ((it / S) & 1) ^ 1);
            if (lane == 0) bar_expect(bfull + 8 * slot, bytes);
            __syncwarp();
            if (g < ng) {
              const uint32_t dst = su32(bring + slot * BSTAGE) + (uint32_t)h * (NMAX * 128) + (uint32_t)g * 512u;
              gather4(dst, tmx, st * G * 32 + h * 64, r[0], r[1], r[2], r[3], bfull + 8 * slot);
            }
          }
        }
      }
    } else {
    // rows (two warps): 16-byte pieces of each row's stage inputs into [K/8][rows/8][8][16]; published LAG stages later
    const int bw = warp - BPROD;
    int* xr = xrows[bw];
    int it = 0;
    for (int u = blockIdx.x; u < units; u += gridDim.x) {
      const int iu = u / TU;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      if (im.cnt > NMAX) __trap();
      __syncwarp();
      for (int n = lane; n < im.cnt; n += 32) {
        const int m = __ldg(members + im.first + n);
        xr[n] = (GATED && slots) ? m / slots : m;
      }
      __syncwarp();
      for (int st = 0; st < nst; ++st, ++it) {
        const int slot = it % S;
        const int g0 = st * G, gc = min(G, KG - g0);
        bar_wait(empty + 8 * slot, ((it / S) & 1) ^ 1);
        const uint32_t bs = su32(bring + slot * BSTAGE);
        const int pieces = gc * 4, total = im.cnt * pieces;
        for (int id = lane + 32 * bw; id < total; id += 32 * RW) {
          const int n = id / pieces, c = id - n * pieces;
          cp16(bs + c * (NMAX * 16) + (n >> 3) * 128 + (n & 7) * 16, X + (size_t)xr[n] * x_stride + g0 * 32 + c * 8);
        }
        cp_commit();
        if (it >= LAG) {
          cp_wait<LAG>();
          proxy_fence();
          __syncwarp();
          if (lane == 0) bar_arrive(bfull + 8 * ((it - LAG) % S));
        }
      }
    }
    cp_wait<0>();
    proxy_fence();
    __syncwarp();
    if (lane == 0)
      for (int j = max(0, it - LAG); j < it; ++j) bar_arrive(bfull + 8 * (j % S));
    }
  } else {
    // MMAs: one thread a MMA warp (MWN warps take stages in turn); a stage's K-steps into D parts of KPP steps (the
    // stage's D buffer), A buffer and row stage a stage
    const int mw = warp - MMAW;
    constexpr bool EL = (VAR & V_ELECT) != 0;
    if (EL || lane == 0) {
      int it = 0;
      if constexpr (TWO) {
        // V_T2: a row stage serves the unit's tiles; tile k's K-steps read the tile ring's A buffer and sum into its D
        // part (ih); the row stage is released after the last tile's MMAs
        // V_KA: tile k of unit un sums every K-step into D set ds = un & 1 (fresh at the unit's first K-step); the set
        // is committed full after the unit's last stage and waited empty once, before the unit's first MMA
        int ih = 0, un = 0;
        for (int u = blockIdx.x; u < units; u += gridDim.x) {
          Unit un_;
          if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
          const Item im = un_.im;
          const int nt = un_.nt;
          const uint32_t nm = (uint32_t)max(16, (im.cnt + 15) & ~15);
          const uint32_t idesc = idesc_bf16(nm, 24);
          const int ds = un & 1;
          if constexpr (KA) {
            bar_wait(dempty + 8 * ds, ((un >> 1) & 1) ^ 1);
          }
          for (int st = 0; st < nst; ++st, ++it) {
            const int slot = it % S;
            const int gc = min(G, KG - st * G);
            bar_wait(bfull + 8 * slot, (it / S) & 1);
            const uint32_t bs = su32(bring + slot * BSTAGE);
            for (int k = 0; k < nt; ++k, ++ih) {
              const int abuf = ih % NA, db = ih % ND;
              bar_wait(afull + 8 * abuf, (ih / NA) & 1);
              if constexpr (!KA) {
                bar_wait(dempty + 8 * db, ((ih / ND) & 1) ^ 1);
              }
              tc_after();
              const uint32_t dcol = tb + (uint32_t)(DCOL + (KA ? ds * TPU + k : db) * NMAX), acol = tb + (uint32_t)(abuf * ACOLS);
              if constexpr (EL) {
                  for (int j = 0; j < 2 * gc; ++j)
                    mma_e(dcol, acol + j * 8, bdesc<TMA, NMAX>(bs, j), idesc, KA ? (st | j) != 0 : (j % KPP) != 0);
                commit_e(aempty + 8 * abuf);
                if constexpr (!KA) commit_e(dfull + 8 * db);
              } else {
                for (int j = 0; j < 2 * gc; ++j)
                  mma(dcol, acol + j * 8, bdesc<TMA, NMAX>(bs, j), idesc, KA ? (st | j) != 0 : (j % KPP) != 0);
                commit(aempty + 8 * abuf);
                if constexpr (!KA) commit(dfull + 8 * db);
              }
            }
            if constexpr (KA)
              if (st + 1 == nst) {
                if constexpr (EL)
                  commit_e(dfull + 8 * ds);
                else
                  commit(dfull + 8 * ds);
              }
            if constexpr (EL)
              commit_e(empty + 8 * slot);
            else
              commit(empty + 8 * slot);
          }
          ++un;
        }
      } else {
      for (int u = blockIdx.x; u < units; u += gridDim.x) {
        const int iu = u / T;
        const Item im = item_of(items, iu, skip);
        if (im.cnt <= 0) continue;
        const uint32_t nm = (uint32_t)max(16, (im.cnt + 15) & ~15);
        const uint32_t idesc = idesc_bf16(nm, 24);
        for (int st = 0; st < nst; ++st, ++it) {
          if (MWN > 1 && it % MWN != mw) continue;
          const int slot = it % S, abuf = it % NA, db = it % ND;
          const int gc = min(G, KG - st * G);
          bar_wait(afull + 8 * abuf, (it / NA) & 1);
          bar_wait(bfull + 8 * slot, (it / S) & 1);
          bar_wait(dempty + 8 * db, ((it / ND) & 1) ^ 1);
          tc_after();
          const uint32_t bs = su32(bring + slot * BSTAGE);
          if constexpr (EL) {
            for (int j = 0; j < 2 * gc; ++j)
              mma_e(tb + (uint32_t)(DCOL + (db * PARTS + j / KPP) * NMAX), tb + (uint32_t)(abuf * ACOLS + j * 8),
                    bdesc<TMA, NMAX>(bs, j), idesc, (j % KPP) != 0);
            commit_e(empty + 8 * slot);
            commit_e(aempty + 8 * abuf);
            commit_e(dfull + 8 * db);
          } else {
            for (int j = 0; j < 2 * gc; ++j)
              mma(tb + (uint32_t)(DCOL + (db * PARTS + j / KPP) * NMAX), tb + (uint32_t)(abuf * ACOLS + j * 8),
                  bdesc<TMA, NMAX>(bs, j), idesc, (j % KPP) != 0);
            commit(empty + 8 * slot);
            commit(aempty + 8 * abuf);
            commit(dfull + 8 * db);
          }
        }
      }
      }
    }
  }
  tc_before();
  __syncthreads();
  if (warp == MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
#else
  __trap();
#endif
}

#if TF_THOR_TC
template <int UQ>
__device__ __forceinline__ int next_dyn_u(const int* __restrict__ u_ring, uint32_t ufull, int& seq) {
  const int idx = seq & (UQ - 1);
  bar_wait(ufull + 8 * idx, (seq / UQ) & 1);
  ++seq;
  return u_ring[idx];
}

template <int UQ>
__device__ __forceinline__ void push_dyn_u(int* __restrict__ u_ring, uint32_t ufull, int& seq, int u) {
  const int idx = seq & (UQ - 1);
  u_ring[idx] = u;
  asm volatile("fence.sc.cta;\n" ::: "memory");
  bar_arrive(ufull + 8 * idx);
  ++seq;
}

__device__ __forceinline__ int fetch_active_u(const int* __restrict__ items, int skip, int T, int units,
                                              int* __restrict__ dyn_ctr, int& s_static, Item& im) {
  for (;;) {
    const int u = dyn_ctr ? atomicAdd(&dyn_ctr[0], 1) : (int)(blockIdx.x + (s_static++) * gridDim.x);
    if (u >= units) return u;
    im = item_of(items, u / T, skip);
    if (im.cnt > 0) return u;
  }
}

__device__ __forceinline__ void finish_dyn_ctr(int* __restrict__ dyn_ctr) {
  if (dyn_ctr && threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(&dyn_ctr[1], 1) == (int)gridDim.x - 1) {
      dyn_ctr[0] = 0;
      dyn_ctr[1] = 0;
    }
  }
}

template <int G, int NMAX, int SB, int BSTAGE>
__device__ __forceinline__ void bprod_gather_g8(const Item& im, int slots, bool gated, const int* __restrict__ members,
                                                int* __restrict__ xr, uint8_t* __restrict__ bring, uint32_t bfull,
                                                uint32_t bempty, const CUtensorMap* tmx, int nst, int lane, int& it) {
  const int h = lane >> 4, g = lane & 15;
  __syncwarp();
  for (int n = lane; n < im.cnt; n += 32) {
    const int m = __ldg(members + im.first + n);
    xr[n] = (gated && slots) ? m / slots : m;
  }
  __syncwarp();
  const int ng = (im.cnt + 3) >> 2;
  const int khalves = G / 2;
  const uint32_t bytes = (uint32_t)ng * (uint32_t)khalves * 512u;
  int r0[4], r1[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) r0[i] = xr[min(4 * g + i, im.cnt - 1)];
  if constexpr (NMAX > 32) {
#pragma unroll
    for (int i = 0; i < 4; ++i) r1[i] = xr[min(4 * (16 + g) + i, im.cnt - 1)];
  }
  for (int st = 0; st < nst; ++st, ++it) {
    const int bslot = it % SB;
    bar_wait(bempty + 8 * bslot, ((it / SB) & 1) ^ 1);
    if (lane == 0) bar_expect(bfull + 8 * bslot, bytes);
    __syncwarp();
    for (int kh = h; kh < khalves; kh += 2) {
      if (g < ng) {
        const uint32_t dst = su32(bring + bslot * BSTAGE) + (uint32_t)kh * (NMAX * 128) + (uint32_t)g * 512u;
        gather4(dst, tmx, st * G * 32 + kh * 64, r0[0], r0[1], r0[2], r0[3], bfull + 8 * bslot);
      }
      if constexpr (NMAX > 32) {
        if (16 + g < ng) {
          const uint32_t dst = su32(bring + bslot * BSTAGE) + (uint32_t)kh * (NMAX * 128) + (uint32_t)(16 + g) * 512u;
          gather4(dst, tmx, st * G * 32 + kh * 64, r1[0], r1[1], r1[2], r1[3], bfull + 8 * bslot);
        }
      }
    }
  }
}
#endif

// High-batch G=8, PARTS=2 (KPP=8, bit-exact with _me/_ea) UP with 36 KiB quad-stage bulk copies & dynamic work-stealing.
template <int NMAX, int SW_QUADS, int SB, int ND_U, int EW_>
__device__ __forceinline__ void body_up_b36(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                            const uint8_t* __restrict__ W, const float* __restrict__ scale, int KG,
                                            int NB, const int* __restrict__ items, const int* __restrict__ counts,
                                            const int* __restrict__ members, void* __restrict__ out, int N, float limit,
                                            int skip, int n_items, const CUtensorMap* tmx, int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  (void)X; (void)x_stride;
  constexpr int G = 8, PARTS = 2, KPP = 8, NS = DW / 4, ST_PER_BULK = 4;
  constexpr int WPROD_ = DW + EW_, BPROD_ = WPROD_ + 1, MMAW_ = BPROD_ + 1;
  constexpr int WTILE_B = ST_PER_BULK * 4 * G * BLK;
  constexpr int NA = 2, ACOLS = G * 16, DCOL = NA * ACOLS;
  static_assert(DCOL + ND_U * PARTS * NMAX <= TCOLS, "b36 tensor memory fits in 512 cols");
  constexpr int BSTAGE = NMAX * G * 32 * 2, CW = NMAX / (EW_ / 4), UQ = 128;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * SW_QUADS + 2 * SB + 2 * NA + 2 * ND_U + UQ];
  __shared__ uint32_t tslot;
  __shared__ int xrows[NMAX];
  __shared__ int u_ring[UQ];
  uint8_t* wring = smem;
  uint8_t* bring = smem + SW_QUADS * WTILE_B;
  const uint32_t wfull = su32(&bars[0]), wempty = wfull + 8 * SW_QUADS;
  const uint32_t bfull = wempty + 8 * SW_QUADS, bempty = bfull + 8 * SB;
  const uint32_t afull = bempty + 8 * SB, aempty = afull + 8 * NA;
  const uint32_t dfull = aempty + 8 * NA, dempty = dfull + 8 * ND_U;
  const uint32_t ufull = dempty + 8 * ND_U;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 2;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * T;
  const int nst = (KG + G - 1) / G;
  const int nbulks = (nst + ST_PER_BULK - 1) / ST_PER_BULK;

  if (threadIdx.x == 0) {
    for (int i = 0; i < SW_QUADS; ++i) { bar_init(wfull + 8 * i, 1); bar_init(wempty + 8 * i, DW); }
    for (int i = 0; i < SB; ++i) { bar_init(bfull + 8 * i, 1); bar_init(bempty + 8 * i, 1); }
    for (int i = 0; i < NA; ++i) { bar_init(afull + 8 * i, DW); bar_init(aempty + 8 * i, 1); }
    for (int i = 0; i < ND_U; ++i) { bar_init(dfull + 8 * i, 1); bar_init(dempty + 8 * i, EW_); }
    for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == MMAW_) { tm_alloc(su32(&tslot), TCOLS); tm_relinquish(); }
  tc_before(); __syncthreads(); tc_after();
  const uint32_t tb = tslot;

  if (warp == WPROD_) {
    if (lane == 0) {
      const uint64_t pol = evict_first();
      int ibk = 0, seq = 0, s_static = 0;
      for (;;) {
        Item im;
        const int u = fetch_active_u(items, skip, T, units, dyn_ctr, s_static, im);
        push_dyn_u<UQ>(u_ring, ufull, seq, u);
        if (u >= units) break;
        const int iu = u / T, tile = u - iu * T;
        for (int bk = 0; bk < nbulks; ++bk, ++ibk) {
          const int wslot = ibk % SW_QUADS;
          const int g0 = bk * (ST_PER_BULK * G), gc = min(ST_PER_BULK * G, KG - g0);
          bar_wait(wempty + 8 * wslot, ((ibk / SW_QUADS) & 1) ^ 1);
          const uint32_t ws = su32(wring + wslot * WTILE_B), fb = wfull + 8 * wslot;
          bar_expect(fb, (uint32_t)(2 * gc * 2 * BLK));
          for (int blk = 0; blk < 2; ++blk) {
            const size_t cb = (size_t)im.e * NB + tile * 2 + blk;
            bulk(ws + blk * (ST_PER_BULK * G) * 2 * BLK, W + (cb * KG + g0) * (2 * BLK), (uint32_t)(gc * 2 * BLK), fb, pol);
          }
        }
      }
    }
  } else if (warp < DW) {
    const int q = warp & 3, sub = warp >> 2, gq = lane >> 2;
    const uint32_t sel2 = (gq & 1) ? 0x4431u : 0x4420u;
    int ibk = 0, ia = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const Item im = item_of(items, u / T, skip);
      if (im.cnt <= 0) continue;
      for (int bk = 0; bk < nbulks; ++bk, ++ibk) {
        const int wslot = ibk % SW_QUADS;
        bar_wait(wfull + 8 * wslot, (ibk / SW_QUADS) & 1);
        const uint8_t* wblk = wring + wslot * WTILE_B;
        for (int sb = 0; sb < ST_PER_BULK; ++sb) {
          const int st = bk * ST_PER_BULK + sb;
          if (st >= nst) break;
          const int abuf = ia % NA, gc = min(G, KG - st * G);
          bar_wait(aempty + 8 * abuf, ((ia / NA) & 1) ^ 1);
          tc_after();
          const uint32_t acol = tb + (uint32_t)(abuf * ACOLS);
          for (int g = sub; g < gc; g += NS) {
            uint32_t r0[8], r1[8];
            const int blk = q >> 1, part = q & 1;
            const uint8_t* b0 = wblk + (blk * ST_PER_BULK * G + sb * G + g) * 2 * BLK;
            const uint8_t* b1 = b0 + BLK;
            const uint2 c0 = *reinterpret_cast<const uint2*>(b0 + lane * 16 + part * 8);
            const uint2 c1 = *reinterpret_cast<const uint2*>(b1 + lane * 16 + part * 8);
            const uint8_t* sp0 = b0 + 512 + (gq >> 1) * 16 + part * 4;
            const uint8_t* sp1 = b1 + 512 + (gq >> 1) * 16 + part * 4;
            frag_cvt(r0, c0.x, c0.y, *reinterpret_cast<const uint32_t*>(sp0), *reinterpret_cast<const uint32_t*>(sp0 + 8), sel2);
            frag_cvt(r1, c1.x, c1.y, *reinterpret_cast<const uint32_t*>(sp1), *reinterpret_cast<const uint32_t*>(sp1 + 8), sel2);
            st16x256x2(acol + ((uint32_t)(32 * q) << 16) + g * 16, r0);
            st16x256x2(acol + ((uint32_t)(32 * q + 16) << 16) + g * 16, r1);
          }
          st_wait(); tc_before(); __syncwarp();
          if (lane == 0) bar_arrive(afull + 8 * abuf);
          ++ia;
        }
        __syncwarp();
        if (lane == 0) bar_arrive(wempty + 8 * wslot);
      }
    }
  } else if (warp < DW + EW_) {
    const int w = warp - DW, q = w & 3, sub = w >> 2;
    const uint32_t dlane = tb + ((uint32_t)(32 * q) << 16) + (uint32_t)DCOL;
    const int c0 = sub * CW;
    int it = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const int iu = u / T, tile = u - iu * T;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      const int nm = max(16, (im.cnt + 15) & ~15);
      const int m0 = lane < im.cnt ? __ldg(members + im.first + lane) : 0;
      const int m1 = (NMAX > 32 && lane + 32 < im.cnt) ? __ldg(members + im.first + 32 + lane) : 0;
      const float alpha = __ldg(scale + 2 * im.e + (lane >> 4));
      float acc[CW];
#pragma unroll
      for (int i = 0; i < CW; ++i) acc[i] = 0.f;
      for (int st = 0; st < nst; ++st, ++it) {
        const int db = it % ND_U, np = (2 * min(G, KG - st * G) + KPP - 1) / KPP;
        bar_wait(dfull + 8 * db, (it / ND_U) & 1);
        tc_after();
        if (c0 < nm) {
          for (int pp = 0; pp < np; ++pp) {
#pragma unroll
            for (int hc = 0; hc < CW; hc += 16) {
              if (hc == 0 || nm > c0 + hc) {
                uint32_t v[16];
                ldcols<16, true>(dlane + (uint32_t)((db * PARTS + pp) * NMAX + c0 + hc), v);
#pragma unroll
                for (int i = 0; i < 16; ++i) acc[hc + i] += __uint_as_float(v[i]);
              }
            }
          }
        }
        tc_before(); __syncwarp();
        if (lane == 0) bar_arrive(dempty + 8 * db);
      }
      const int ch = tile * 64 + q * 16 + (lane & 15);
      if (c0 < im.cnt) {
#pragma unroll
        for (int hc = 0; hc < CW; hc += 16) {
          if (c0 + hc < im.cnt)
            epi_gpairs<16>(*reinterpret_cast<const float(*)[16]>(&acc[hc]), alpha, c0 + hc, im.cnt, m0, m1, lane, ch, out, N, limit);
        }
      }
    }
  } else if (warp == BPROD_) {
    int it = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const Item im = item_of(items, u / T, skip);
      if (im.cnt <= 0) continue;
      bprod_gather_g8<G, NMAX, SB, BSTAGE>(im, slots, true, members, xrows, bring, bfull, bempty, tmx, nst, lane, it);
    }
  } else {
    int it = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const Item im = item_of(items, u / T, skip);
      if (im.cnt <= 0) continue;
      const uint32_t nm = (uint32_t)max(16, (im.cnt + 15) & ~15);
      const uint32_t idesc = idesc_bf16(nm, 24);
      for (int st = 0; st < nst; ++st, ++it) {
        const int bslot = it % SB, abuf = it % NA, db = it % ND_U;
        const int gc = min(G, KG - st * G);
        bar_wait(afull + 8 * abuf, (it / NA) & 1);
        bar_wait(bfull + 8 * bslot, (it / SB) & 1);
        bar_wait(dempty + 8 * db, ((it / ND_U) & 1) ^ 1);
        tc_after();
        const uint32_t bs = su32(bring + bslot * BSTAGE);
        for (int j = 0; j < 2 * gc; ++j)
          mma_e(tb + (uint32_t)(DCOL + (db * PARTS + j / KPP) * NMAX), tb + (uint32_t)(abuf * ACOLS + j * 8),
                bdesc<true, NMAX>(bs, j), idesc, (j % KPP) != 0);
        commit_e(bempty + 8 * bslot);
        commit_e(aempty + 8 * abuf);
        commit_e(dfull + 8 * db);
      }
    }
  }
  tc_before(); __syncthreads();
  if (warp == MMAW_) { __syncwarp(); tc_after(); tm_dealloc(tb, TCOLS); }
  finish_dyn_ctr(dyn_ctr);
#else
  __trap();
#endif
}

// High-batch G=8, PARTS=2 (KPP=8, bit-exact with _me/_ea) DOWN with contiguous 36 KiB single bulk per tile & dynamic work-stealing.
template <int NMAX, int SW, int SB, int ND_D, int EW_, bool Y16>
__device__ __forceinline__ void body_down_c36(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                              const uint8_t* __restrict__ W, const float* __restrict__ scale, int KG,
                                              int NB, const int* __restrict__ items, const int* __restrict__ counts,
                                              const int* __restrict__ members, void* __restrict__ out, int N, float limit,
                                              int skip, int n_items, const CUtensorMap* tmx, int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  (void)X; (void)x_stride; (void)slots; (void)limit;
  constexpr int G = 8, PARTS = 2, KPP = 8, NS = DW / 4;
  constexpr int WPROD_ = DW + EW_, BPROD_ = WPROD_ + 1, MMAW_ = BPROD_ + 1;
  constexpr int WTILE_FULL = 4 * 16 * BLK;
  constexpr int NA = 2, ACOLS = G * 16, DCOL = NA * ACOLS;
  static_assert(DCOL + ND_D * PARTS * NMAX <= TCOLS, "c36 tensor memory fits in 512 cols");
  constexpr int BSTAGE = NMAX * G * 32 * 2, CW = NMAX / (EW_ / 4), UQ = 128;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * SW + 2 * SB + 2 * NA + 2 * ND_D + UQ];
  __shared__ uint32_t tslot;
  __shared__ int xrows[NMAX];
  __shared__ int u_ring[UQ];
  uint8_t* wring = smem;
  uint8_t* bring = smem + SW * WTILE_FULL;
  const uint32_t wfull = su32(&bars[0]), wempty = wfull + 8 * SW;
  const uint32_t bfull = wempty + 8 * SW, bempty = bfull + 8 * SB;
  const uint32_t afull = bempty + 8 * SB, aempty = afull + 8 * NA;
  const uint32_t dfull = aempty + 8 * NA, dempty = dfull + 8 * ND_D;
  const uint32_t ufull = dempty + 8 * ND_D;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 4;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * T;
  const int nst = (KG + G - 1) / G;

  if (threadIdx.x == 0) {
    for (int i = 0; i < SW; ++i) { bar_init(wfull + 8 * i, 1); bar_init(wempty + 8 * i, DW); }
    for (int i = 0; i < SB; ++i) { bar_init(bfull + 8 * i, 1); bar_init(bempty + 8 * i, 1); }
    for (int i = 0; i < NA; ++i) { bar_init(afull + 8 * i, DW); bar_init(aempty + 8 * i, 1); }
    for (int i = 0; i < ND_D; ++i) { bar_init(dfull + 8 * i, 1); bar_init(dempty + 8 * i, EW_); }
    for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == MMAW_) { tm_alloc(su32(&tslot), TCOLS); tm_relinquish(); }
  tc_before(); __syncthreads(); tc_after();
  const uint32_t tb = tslot;

  if (warp == WPROD_) {
    if (lane == 0) {
      const uint64_t pol = evict_first();
      int iw = 0, seq = 0, s_static = 0;
      for (;;) {
        Item im;
        const int u = fetch_active_u(items, skip, T, units, dyn_ctr, s_static, im);
        push_dyn_u<UQ>(u_ring, ufull, seq, u);
        if (u >= units) break;
        const int iu = u / T, tile = u - iu * T;
        const int wslot = iw % SW;
        bar_wait(wempty + 8 * wslot, ((iw / SW) & 1) ^ 1);
        const uint32_t ws = su32(wring + wslot * WTILE_FULL), fb = wfull + 8 * wslot;
        const size_t cb0 = (size_t)im.e * NB + tile * 4;
        const uint32_t total_b = (uint32_t)(4 * KG * BLK);
        bar_expect(fb, total_b);
        bulk(ws, W + cb0 * KG * BLK, total_b, fb, pol);
        ++iw;
      }
    }
  } else if (warp < DW) {
    const int q = warp & 3, sub = warp >> 2, gq = lane >> 2;
    const uint32_t sel2 = (gq & 1) ? 0x4431u : 0x4420u;
    int iw = 0, ia = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const Item im = item_of(items, u / T, skip);
      if (im.cnt <= 0) continue;
      const int wslot = iw % SW;
      bar_wait(wfull + 8 * wslot, (iw / SW) & 1);
      const uint8_t* wbase = wring + wslot * WTILE_FULL;
      for (int st = 0; st < nst; ++st, ++ia) {
        const int abuf = ia % NA, g0 = st * G, gc = min(G, KG - g0);
        bar_wait(aempty + 8 * abuf, ((ia / NA) & 1) ^ 1);
        tc_after();
        const uint32_t acol = tb + (uint32_t)(abuf * ACOLS);
        for (int g = sub; g < gc; g += NS) {
          uint32_t r0[8], r1[8];
          const uint8_t* b0 = wbase + (q * KG + g0 + g) * BLK;
          const uint4 c = *reinterpret_cast<const uint4*>(b0 + lane * 16);
          const uint4 s = *reinterpret_cast<const uint4*>(b0 + 512 + (gq >> 1) * 16);
          frag_cvt(r0, c.x, c.y, s.x, s.z, sel2);
          frag_cvt(r1, c.z, c.w, s.y, s.w, sel2);
          st16x256x2(acol + ((uint32_t)(32 * q) << 16) + g * 16, r0);
          st16x256x2(acol + ((uint32_t)(32 * q + 16) << 16) + g * 16, r1);
        }
        st_wait(); tc_before(); __syncwarp();
        if (lane == 0) bar_arrive(afull + 8 * abuf);
      }
      __syncwarp();
      if (lane == 0) bar_arrive(wempty + 8 * wslot);
      ++iw;
    }
  } else if (warp < DW + EW_) {
    const int w = warp - DW, q = w & 3, sub = w >> 2;
    const uint32_t dlane = tb + ((uint32_t)(32 * q) << 16) + (uint32_t)DCOL;
    const int c0 = sub * CW;
    int it = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const int iu = u / T, tile = u - iu * T;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      const int nm = max(16, (im.cnt + 15) & ~15);
      const int m0 = lane < im.cnt ? __ldg(members + im.first + lane) : 0;
      const int m1 = (NMAX > 32 && lane + 32 < im.cnt) ? __ldg(members + im.first + 32 + lane) : 0;
      const float alpha = __ldg(scale + im.e);
      float acc[CW];
#pragma unroll
      for (int i = 0; i < CW; ++i) acc[i] = 0.f;
      for (int st = 0; st < nst; ++st, ++it) {
        const int db = it % ND_D, np = (2 * min(G, KG - st * G) + KPP - 1) / KPP;
        bar_wait(dfull + 8 * db, (it / ND_D) & 1);
        tc_after();
        if (c0 < nm) {
          for (int pp = 0; pp < np; ++pp) {
#pragma unroll
            for (int hc = 0; hc < CW; hc += 16) {
              if (hc == 0 || nm > c0 + hc) {
                uint32_t v[16];
                ldcols<16, true>(dlane + (uint32_t)((db * PARTS + pp) * NMAX + c0 + hc), v);
#pragma unroll
                for (int i = 0; i < 16; ++i) acc[hc + i] += __uint_as_float(v[i]);
              }
            }
          }
        }
        tc_before(); __syncwarp();
        if (lane == 0) bar_arrive(dempty + 8 * db);
      }
      const int ch = tile * 128 + q * 32 + lane;
      if (c0 < im.cnt) {
        if constexpr (Y16) {
#pragma unroll
          for (int hc = 0; hc < CW; hc += 16) {
            if (c0 + hc < im.cnt)
              epi_pairs<16>(*reinterpret_cast<const float(*)[16]>(&acc[hc]), alpha, c0 + hc, im.cnt, m0, m1, lane, ch, out, N);
          }
        } else {
#pragma unroll
          for (int i = 0; i < CW; ++i) {
            if (c0 + i >= im.cnt) break;
            epi_col<false, false>(acc[i], alpha, c0 + i, im.cnt, m0, m1, lane, ch, out, N, limit);
          }
        }
      }
    }
  } else if (warp == BPROD_) {
    int it = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const Item im = item_of(items, u / T, skip);
      if (im.cnt <= 0) continue;
      bprod_gather_g8<G, NMAX, SB, BSTAGE>(im, slots, false, members, xrows, bring, bfull, bempty, tmx, nst, lane, it);
    }
  } else {
    int it = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const Item im = item_of(items, u / T, skip);
      if (im.cnt <= 0) continue;
      const uint32_t nm = (uint32_t)max(16, (im.cnt + 15) & ~15);
      const uint32_t idesc = idesc_bf16(nm, 24);
      for (int st = 0; st < nst; ++st, ++it) {
        const int bslot = it % SB, abuf = it % NA, db = it % ND_D;
        const int gc = min(G, KG - st * G);
        bar_wait(afull + 8 * abuf, (it / NA) & 1);
        bar_wait(bfull + 8 * bslot, (it / SB) & 1);
        bar_wait(dempty + 8 * db, ((it / ND_D) & 1) ^ 1);
        tc_after();
        const uint32_t bs = su32(bring + bslot * BSTAGE);
        for (int j = 0; j < 2 * gc; ++j)
          mma_e(tb + (uint32_t)(DCOL + (db * PARTS + j / KPP) * NMAX), tb + (uint32_t)(abuf * ACOLS + j * 8),
                bdesc<true, NMAX>(bs, j), idesc, (j % KPP) != 0);
        commit_e(bempty + 8 * bslot);
        commit_e(aempty + 8 * abuf);
        commit_e(dfull + 8 * db);
      }
    }
  }
  tc_before(); __syncthreads();
  if (warp == MMAW_) { __syncwarp(); tc_after(); tm_dealloc(tb, TCOLS); }
  finish_dyn_ctr(dyn_ctr);
#else
  __trap();
#endif
}

#if TF_THOR_TC
__device__ __forceinline__ void tma2d_hint_body(uint32_t dst, const void* m, int x, int y, uint32_t b, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(dst),
      "l"(m), "r"(x), "r"(y), "r"(b), "l"(policy)
      : "memory");
}

__device__ __forceinline__ uint32_t e2m1b1(uint32_t x) {
  uint32_t r;
  asm("{\n\t.reg .b8 s;\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tmov.b16 {_, s}, l;\n\tcvt.rn.bf16x2.e2m1x2 %0, s;\n\t}\n"
      : "=r"(r)
      : "r"(x));
  return r;
}

__device__ __forceinline__ uint32_t e2m1b3(uint32_t x) {
  uint32_t r;
  asm("{\n\t.reg .b8 s;\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tmov.b16 {_, s}, h;\n\tcvt.rn.bf16x2.e2m1x2 %0, s;\n\t}\n"
      : "=r"(r)
      : "r"(x));
  return r;
}

// Zero-kpairs native pre-packed W4 -> BF16 TMEM decode (100% bit-exact to BLK=576 decode_tile for BOTH UP & DOWN!).
// Reads SWIZZLE_128B W_fp4 [128 ch, 128 B] + tcgen05-order W_sfa [4 steps x 512 B] -> st32x32x16 into TMEM.
__device__ __forceinline__ void decode_stage_nat(const uint8_t* __restrict__ wfp4_stage,
                                                 const uint8_t* __restrict__ sfa_stage, uint32_t acol, int gc, int q,
                                                 int step, int lane) {
  const int r_out = 32 * q + lane;
  const int row_sw = r_out & 7;
  const uint32_t s_word = *reinterpret_cast<const uint32_t*>(sfa_stage + step * 512 + lane * 16 + q * 4);
#pragma unroll
  for (int sb = 0; sb < 2; ++sb) {
    const int g = step * 2 + sb;
    if (g >= gc) break;
    const uint4 q4 = *reinterpret_cast<const uint4*>(wfp4_stage + r_out * 128 + ((g ^ row_sw) << 4));
    const uint32_t sc = e4m3x2(sb ? (s_word >> 16) : s_word);
    uint32_t r[16];
    r[0] = bmul_lo(e2m1b0(q4.x), sc);
    r[1] = bmul_lo(e2m1b1(q4.x), sc);
    r[2] = bmul_lo(e2m1b2(q4.x), sc);
    r[3] = bmul_lo(e2m1b3(q4.x), sc);
    r[4] = bmul_lo(e2m1b0(q4.y), sc);
    r[5] = bmul_lo(e2m1b1(q4.y), sc);
    r[6] = bmul_lo(e2m1b2(q4.y), sc);
    r[7] = bmul_lo(e2m1b3(q4.y), sc);
    r[8] = bmul_hi(e2m1b0(q4.z), sc);
    r[9] = bmul_hi(e2m1b1(q4.z), sc);
    r[10] = bmul_hi(e2m1b2(q4.z), sc);
    r[11] = bmul_hi(e2m1b3(q4.z), sc);
    r[12] = bmul_hi(e2m1b0(q4.w), sc);
    r[13] = bmul_hi(e2m1b1(q4.w), sc);
    r[14] = bmul_hi(e2m1b2(q4.w), sc);
    r[15] = bmul_hi(e2m1b3(q4.w), sc);
    st32x32x16(acol + ((uint32_t)(32 * q) << 16) + g * 16, r);
  }
}

template <int G, int NMAX, int SB, int BSTAGE>
__device__ __forceinline__ void bprod_cp16_g8(const __nv_bfloat16* __restrict__ X, int x_stride, const Item& im,
                                              int slots, bool gated, const int* __restrict__ members,
                                              int* __restrict__ xr, uint8_t* __restrict__ bring, uint32_t bfull,
                                              uint32_t bempty, int KG, int nst, int lane, int& it) {
  __syncwarp();
  for (int n = lane; n < im.cnt; n += 32) {
    const int m = __ldg(members + im.first + n);
    xr[n] = (gated && slots) ? m / slots : m;
  }
  __syncwarp();
  for (int st = 0; st < nst; ++st, ++it) {
    const int bslot = it % SB;
    const int g0 = st * G, gc = min(G, KG - g0);
    bar_wait(bempty + 8 * bslot, ((it / SB) & 1) ^ 1);
    const uint32_t bs = su32(bring + bslot * BSTAGE);
    const int pieces = gc * 4, total = im.cnt * pieces;
    for (int id = lane; id < total; id += 32) {
      const int n = id / pieces, c = id - n * pieces;
      cp16(bs + c * (NMAX * 16) + (n >> 3) * 128 + (n & 7) * 16, X + (size_t)xr[n] * x_stride + g0 * 32 + c * 8);
    }
    cp_commit();
    cp_wait<0>();
    proxy_fence();
    __syncwarp();
    if (lane == 0) bar_arrive(bfull + 8 * bslot);
  }
}
#endif

// ==============================================================================================================
// V13-F4 Unified Native Pre-Packed W4A16 Decode & Medium-Batch Experts (ELIMINATES +17.3 GiB Duplicate BLK=576!)
//   - Reads the EXACT SAME pre-packed (tmx_w_fp4, W_sfa) weights as prefill UP-v13/DN-v13 (ZERO BLK=576 reads!).
//   - G=8, PARTS=2, KPP=8 -> 100% BIT-EXACT W4A16 parity vs legacy up16/down16/b36_32/b36_64!
//   - Covers ALL n < 1024: NMAX=16 (B=1..31, cp16), NMAX=32 (C32/C64, TMA gather4), NMAX=64 (257..1023, TMA gather4).
// ==============================================================================================================
template <bool GATED, int NMAX, int SW, int SB, int ND_U, int EW_, bool Y16, bool USE_TMA_X>
__device__ __forceinline__ void body_nat_w4a16(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                               const uint8_t* __restrict__ W_sfa, const float* __restrict__ scale,
                                               int KG, int NB, const int* __restrict__ items,
                                               const int* __restrict__ counts, const int* __restrict__ members,
                                               void* __restrict__ out, int N, float limit, int skip, int n_items,
                                               const CUtensorMap* tmx_w_fp4, const CUtensorMap* tmx_x,
                                               int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  static_assert((DW & 3) == 0, "tcgen05 TMEM requires DW & EPI0 warp_id % 4 == quarter");
  constexpr int G = 8, PARTS = 2, KPP = 8;
  constexpr int WPROD_ = DW + EW_, BPROD_ = WPROD_ + 1, MMAW_ = BPROD_ + 1;
  constexpr int WFP4_ST = 128 * 128;  // 16,384 B (1024B aligned)
  constexpr int WSFA_ST = 4 * 512;    //  2,048 B (1024B aligned)
  constexpr int NA = 2, ACOLS = G * 16, DCOL = NA * ACOLS;
  static_assert(DCOL + ND_U * PARTS * NMAX <= TCOLS, "nat_w4a16 tensor memory fits in 512 cols");
  constexpr int BSTAGE = NMAX * G * 32 * 2;
  constexpr int CW = NMAX / (EW_ / 4);
  constexpr int UQ = 128;
  static_assert(CW == 8 || (CW % 16 == 0), "CW must be 8 or multiple of 16");
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * SW + 2 * SB + 2 * NA + 2 * ND_U + UQ];
  __shared__ uint32_t tslot;
  __shared__ int xrows[NMAX];
  __shared__ int u_ring[UQ];

  uint8_t* wfp4 = smem;
  uint8_t* bring = wfp4 + SW * WFP4_ST;
  uint8_t* sfa_sm = bring + SB * BSTAGE;
  const uint32_t wfull = su32(&bars[0]), wempty = wfull + 8 * SW;
  const uint32_t bfull = wempty + 8 * SW, bempty = bfull + 8 * SB;
  const uint32_t afull = bempty + 8 * SB, aempty = afull + 8 * NA;
  const uint32_t dfull = aempty + 8 * NA, dempty = dfull + 8 * ND_U;
  const uint32_t ufull = dempty + 8 * ND_U;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = GATED ? (NB / 2) : (NB / 4);
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * T;
  const int nst = (KG + G - 1) / G;

  if (threadIdx.x == 0) {
    for (int i = 0; i < SW; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, DW);
    }
    for (int i = 0; i < SB; ++i) {
      bar_init(bfull + 8 * i, 1);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < NA; ++i) {
      bar_init(afull + 8 * i, DW);
      bar_init(aempty + 8 * i, 1);
    }
    for (int i = 0; i < ND_U; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, EW_);
    }
    for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == MMAW_) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = tslot;

  if (warp == WPROD_) {
    if (lane == 0) {
      const uint64_t pol = evict_first();
      int iw = 0, seq = 0, s_static = 0;
      for (;;) {
        Item im;
        const int u = fetch_active_u(items, skip, T, units, dyn_ctr, s_static, im);
        push_dyn_u<UQ>(u_ring, ufull, seq, u);
        if (u >= units) break;
        const int iu = u / T, tile = u - iu * T;
        const int w_row0 = (im.e * T + tile) * 128;
        const size_t sfa_tile = ((size_t)im.e * T + tile) * nst;
        for (int st = 0; st < nst; ++st, ++iw) {
          const int wslot = iw % SW;
          bar_wait(wempty + 8 * wslot, ((iw / SW) & 1) ^ 1);
          const uint32_t fb = wfull + 8 * wslot;
          bar_expect(fb, (uint32_t)(WFP4_ST + WSFA_ST));
          tma2d_hint_body(su32(wfp4 + wslot * WFP4_ST), tmx_w_fp4, st * 128, w_row0, fb, pol);
          bulk(su32(sfa_sm + wslot * WSFA_ST), W_sfa + (sfa_tile + st) * WSFA_ST, (uint32_t)WSFA_ST, fb, pol);
        }
      }
    }
  } else if (warp < DW) {
    const int q = warp & 3, step = warp >> 2;
    int iw = 0, ia = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const Item im = item_of(items, u / T, skip);
      if (im.cnt <= 0) continue;
      for (int st = 0; st < nst; ++st, ++iw, ++ia) {
        const int wslot = iw % SW, abuf = ia % NA, gc = min(G, KG - st * G);
        bar_wait(wfull + 8 * wslot, (iw / SW) & 1);
        bar_wait(aempty + 8 * abuf, ((ia / NA) & 1) ^ 1);
        tc_after();
        decode_stage_nat(wfp4 + wslot * WFP4_ST, sfa_sm + wslot * WSFA_ST, tb + (uint32_t)(abuf * ACOLS), gc, q, step,
                         lane);
        st_wait();
        tc_before();
        __syncwarp();
        if (lane == 0) {
          bar_arrive(wempty + 8 * wslot);
          bar_arrive(afull + 8 * abuf);
        }
      }
    }
  } else if (warp < DW + EW_) {
    const int w = warp - DW, q = w & 3, sub = w >> 2;
    const uint32_t dlane = tb + ((uint32_t)(32 * q) << 16) + (uint32_t)DCOL;
    const int c0 = sub * CW;
    int it = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const int iu = u / T, tile = u - iu * T;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      const int nm = max(16, (im.cnt + 15) & ~15);
      const int m0 = lane < im.cnt ? __ldg(members + im.first + lane) : 0;
      const int m1 = (NMAX > 32 && lane + 32 < im.cnt) ? __ldg(members + im.first + 32 + lane) : 0;
      const float alpha = GATED ? __ldg(scale + 2 * im.e + (lane >> 4)) : __ldg(scale + im.e);
      float acc[CW];
#pragma unroll
      for (int i = 0; i < CW; ++i) acc[i] = 0.f;
      for (int st = 0; st < nst; ++st, ++it) {
        const int db = it % ND_U, np = (2 * min(G, KG - st * G) + KPP - 1) / KPP;
        bar_wait(dfull + 8 * db, (it / ND_U) & 1);
        tc_after();
        if (c0 < nm) {
          for (int pp = 0; pp < np; ++pp) {
            if constexpr (CW == 8) {
              uint32_t v[8];
              ldcols<8, true>(dlane + (uint32_t)((db * PARTS + pp) * NMAX + c0), v);
#pragma unroll
              for (int i = 0; i < 8; ++i) acc[i] += __uint_as_float(v[i]);
            } else {
#pragma unroll
              for (int hc = 0; hc < CW; hc += 16) {
                if (hc == 0 || nm > c0 + hc) {
                  uint32_t v[16];
                  ldcols<16, true>(dlane + (uint32_t)((db * PARTS + pp) * NMAX + c0 + hc), v);
#pragma unroll
                  for (int i = 0; i < 16; ++i) acc[hc + i] += __uint_as_float(v[i]);
                }
              }
            }
          }
        }
        tc_before();
        __syncwarp();
        if (lane == 0) bar_arrive(dempty + 8 * db);
      }
      const int ch = GATED ? (tile * 64 + q * 16 + (lane & 15)) : (tile * 128 + q * 32 + lane);
      if (c0 < im.cnt) {
        if constexpr (GATED) {
          if constexpr (CW == 8) {
            epi_gpairs<8>(acc, alpha, c0, im.cnt, m0, m1, lane, ch, out, N, limit);
          } else {
#pragma unroll
            for (int hc = 0; hc < CW; hc += 16) {
              if (c0 + hc < im.cnt)
                epi_gpairs<16>(*reinterpret_cast<const float(*)[16]>(&acc[hc]), alpha, c0 + hc, im.cnt, m0, m1, lane,
                               ch, out, N, limit);
            }
          }
        } else if constexpr (Y16) {
          if constexpr (CW == 8) {
            epi_pairs<8>(acc, alpha, c0, im.cnt, m0, m1, lane, ch, out, N);
          } else {
#pragma unroll
            for (int hc = 0; hc < CW; hc += 16) {
              if (c0 + hc < im.cnt)
                epi_pairs<16>(*reinterpret_cast<const float(*)[16]>(&acc[hc]), alpha, c0 + hc, im.cnt, m0, m1, lane,
                              ch, out, N);
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < CW; ++i) {
            if (c0 + i >= im.cnt) break;
            epi_col<false, false>(acc[i], alpha, c0 + i, im.cnt, m0, m1, lane, ch, out, N, limit);
          }
        }
      }
    }
  } else if (warp == BPROD_) {
    int it = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const Item im = item_of(items, u / T, skip);
      if (im.cnt <= 0) continue;
      if constexpr (USE_TMA_X) {
        bprod_gather_g8<G, NMAX, SB, BSTAGE>(im, slots, GATED, members, xrows, bring, bfull, bempty, tmx_x, nst, lane,
                                             it);
      } else {
        bprod_cp16_g8<G, NMAX, SB, BSTAGE>(X, x_stride, im, slots, GATED, members, xrows, bring, bfull, bempty, KG, nst,
                                           lane, it);
      }
    }
  } else {
    int it = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
      if (u >= units) break;
      const Item im = item_of(items, u / T, skip);
      if (im.cnt <= 0) continue;
      const uint32_t nm = (uint32_t)max(16, (im.cnt + 15) & ~15);
      const uint32_t idesc = idesc_bf16(nm, 24);
      for (int st = 0; st < nst; ++st, ++it) {
        const int bslot = it % SB, abuf = it % NA, db = it % ND_U;
        const int gc = min(G, KG - st * G);
        bar_wait(afull + 8 * abuf, (it / NA) & 1);
        bar_wait(bfull + 8 * bslot, (it / SB) & 1);
        bar_wait(dempty + 8 * db, ((it / ND_U) & 1) ^ 1);
        tc_after();
        const uint32_t bs = su32(bring + bslot * BSTAGE);
        for (int j = 0; j < 2 * gc; ++j)
          mma_e(tb + (uint32_t)(DCOL + (db * PARTS + j / KPP) * NMAX), tb + (uint32_t)(abuf * ACOLS + j * 8),
                bdesc<USE_TMA_X, NMAX>(bs, j), idesc, (j % KPP) != 0);
        commit_e(bempty + 8 * bslot);
        commit_e(aempty + 8 * abuf);
        commit_e(dfull + 8 * db);
      }
    }
  }
  tc_before();
  __syncthreads();
  if (warp == MMAW_) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
  finish_dyn_ctr(dyn_ctr);
#else
  __trap();
#endif
}

}  // namespace tf_thor
