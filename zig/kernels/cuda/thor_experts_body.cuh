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

}  // namespace tf_thor
