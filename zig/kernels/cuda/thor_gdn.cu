// Thor (sm_110a) prompt Gated DeltaNet: chunked delta rule on tcgen05.
#include "thor_gdn_ops.cuh"
#include "thor_gdn_prep.cuh"
namespace tg {
#if TF_TG_TC
template <bool SERVED, bool TR, int NV_ = NV>
__device__ __forceinline__ void run(const Args& A) {
  constexpr int PW_ = Dim<NV_>::PW;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int hv = blockIdx.x, tid = threadIdx.x, warp = tid >> 5;
  const int rows = A.rows, nc = (rows + CH - 1) / CH;
  float* g63 = reinterpret_cast<float*>(sm + SM) + 256;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + SM + 4 * 64 * 4 + 16);
  const uint32_t full0 = su32(&bars[0]), empty0 = su32(&bars[2]), g1 = su32(&bars[4]), g2 = su32(&bars[5]),
                 inqk = su32(&bars[6]), inv = su32(&bars[8]);  // inv + 8 s: stage s's v window
  uint32_t* slot = reinterpret_cast<uint32_t*>(&bars[10]);
  if (tid == 0) {
    bar_init(full0, 1);
    bar_init(full0 + 8, 1);
    bar_init(empty0, 1);
    bar_init(empty0 + 8, 1);
    bar_init(g1, 1);
    bar_init(g2, 1);
    bar_init(inqk, 1);
    bar_init(inv, 1);
    bar_init(inv + 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(su32(slot)), "r"(512) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = *slot;
  uint64_t* hdr = nullptr;
  if constexpr (TR) {
    hdr = A.trace + (size_t)gridDim.x * (nc + 1) * (THREADS / 32) * NS + 4 * blockIdx.x;
    if (tid == 0) {
      hdr[0] = gclk();
      hdr[1] = clk();
    }
  }
  Ts<TR> ts;
  if (tid >= NCHAIN) {
    // ---------------- prep warps: chunk c's operands ----------------
    const int p = tid - NCHAIN;
    uint32_t gab = SERVED && p < CH ? gates_load<NV_>(A, 0, p, hv) : 0u;
    const float ea = SERVED ? expf(A.a_log[hv]) : 0.0f, dtb = SERVED ? A.dt_bias[hv] : 0.0f;
    if (SERVED && p == 0 && nc > 0) issue_qk<NV_>(A, sm, 0, hv, inqk);
    for (int c = 0; c < nc; ++c) {
      const int s = c & 1;
      ts.row(A.trace, nc, c);
      ts.at(0);
      if (c >= 2) bar_wait(empty0 + 8 * s, ((c >> 1) - 1) & 1);
      ts.at(1);
      prep_chunk<SERVED, TR, NV_>(A, sm, s, c * CH, min(CH, rows - c * CH), hv, p, ts, gab, ea, dtb);
      if (p == 0) bar_arrive(full0 + 8 * s);
      if (SERVED && c + 1 < nc && p == 0) issue_qk<NV_>(A, sm, c + 1, hv, inqk);  // AM / KR are free now
    }
  } else {
    // ---------------- chain warps: thread = dv = tensor-memory lane ----------------
    const int dv = tid;
    const uint32_t lane_off = (uint32_t)(32 * warp) << 16;
    const uint32_t tD1 = tb + lane_off + T_D1, tSF = tb + lane_off + T_SF, tSHI = tb + lane_off + T_SHI,
                   tSLO = tb + lane_off + T_SLO, tUHI = tb + lane_off + T_UHI, tULO = tb + lane_off + T_ULO;
    if (SERVED && warp == 0)  // chunks 0 and 1's v windows (both stages are free)
      for (int c = 0; c < 2 && c < nc; ++c) issue_v<NV_>(A, sm, c, hv, dv, inv + 8 * c);
    {
      uint32_t v[32];
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (int e = 0; e < 32; ++e) v[e] = __float_as_uint(A.state_in[((size_t)hv * DV + dv) * DK + 32 * q + e]);
        st32(tSF + 32 * q, v);
      }
      st_wait();
    }
    const uint32_t i128 = idesc_f16(128), i64 = idesc_f16(64);
    for (int c = 0; c < nc; ++c) {
      const int s = c & 1, n = min(CH, rows - c * CH);
      unsigned char* st = sm + s * STG;
      ts.row(A.trace, nc, c);
      ts.at(0);
      bar_wait(full0 + 8 * s, (c >> 1) & 1);
      tc_after();
      if (SERVED && dv == 0 && c + 2 < nc)  // chunk c + 2's v window (below) completes this phase of stage s's barrier
        bar_expect(inv + 8 * s, (uint32_t)(min(CH, rows - (c + 2) * CH) + TAPS - 1) * 256);
      uint32_t z2[CH / 2];
      if constexpr (SERVED) back_z<NV_>(A, c * CH, n, hv, dv, z2);
      ts.at(1);
      // S pass: S0 -> fp16 hi / lo (the MMAs' A), and gam_63 S0 back (group 2 adds U^T K~ onto it)
      const float gl = g63[s];
#pragma unroll 1
      for (int q = 0; q < 4; ++q) {
        uint32_t v[32], hi[16], lo[16];
        ld32(tSF + 32 * q, v);
#pragma unroll
        for (int m = 0; m < 16; ++m) split2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]), hi[m], lo[m]);
        st16(tSHI + 16 * q, hi);
        st16(tSLO + 16 * q, lo);
#pragma unroll
        for (int e = 0; e < 32; ++e) v[e] = __float_as_uint(__uint_as_float(v[e]) * gl);
        st32(tSF + 32 * q, v);
      }
      st_wait();
      ts.at(2);
      tc_before();
      chain_bar();
      ts.at(3);
      if (warp == 0) {  // group 1: D1[0:64] = -S W^T + V^T Tb^T (= U^T), D1[64:128] = S Q~^T
        tc_after();
        const uint32_t b1 = su32(st + B1), vt = su32(st + VT), tbm = su32(st + TB);
#pragma unroll
        for (int k = 0; k < 8; ++k) mma_t(tb + T_D1, tb + T_SHI + 8 * k, kdesc(b1, 128, k), i128, k > 0);
#pragma unroll
        for (int k = 0; k < 8; ++k) mma_t(tb + T_D1, tb + T_SLO + 8 * k, kdesc(b1, 128, k), i128, 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) mma_s(tb + T_D1, kdesc(vt, 128, k), kdesc(tbm, 64, k), i64, 1);
        commit_e(g1);
      }
      bar_wait(g1, c & 1);
      tc_after();
      ts.at(4);
      {  // U pass: U^T (fp32) -> fp16 hi / lo
        uint32_t v[32], hi[16], lo[16];
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
          ld32(tD1 + 32 * h, v);
#pragma unroll
          for (int m = 0; m < 16; ++m) split2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]), hi[m], lo[m]);
          st16(tUHI + 16 * h, hi);
          st16(tULO + 16 * h, lo);
        }
      }
      st_wait();
      ts.at(5);
      tc_before();
      chain_bar();
      ts.at(6);
      if (warp == 0) {  // group 2: D1[64:128] += U^T P^T, SF += U^T K~
        tc_after();
        const uint32_t pm = su32(st + PM), kt = su32(st + KT);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mma_t(tb + T_D1 + 64, tb + T_UHI + 8 * k, kdesc(pm, 64, k), i64, 1);
          mma_t(tb + T_D1 + 64, tb + T_ULO + 8 * k, kdesc(pm, 64, k), i64, 1);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mma_t(tb + T_SF, tb + T_UHI + 8 * k, kdesc(kt, 128, k), i128, 1);
          mma_t(tb + T_SF, tb + T_ULO + 8 * k, kdesc(kt, 128, k), i128, 1);
        }
        commit_e(g2);
        commit_e(empty0 + 8 * s);
      }
      if (SERVED && c + 2 < nc) {  // chunk c + 2's v window rows (P rows r2 - 3 ..) into stage s's WIN, row 4 lane + warp
        const int w = 4 * (dv & 31) + warp, r2 = (c + 2) * CH;
        if (w < min(CH, rows - r2) + TAPS - 1) {
          proxy_fence();
          bulk_g2s(su32(st + WIN) + (uint32_t)w * 256, A.P + (size_t)(r2 - (TAPS - 1) + w) * PW_ + 2 * NK * DK + hv * DV,
                   256, inv + 8 * s);
        }
      }
      bar_wait(g2, c & 1);
      tc_after();
      ts.at(13);
      ts.at(7);
      // Y pass: Y^T[dv][j] -> fp16 read-outs (the back's input; tests: y)
      ts.at(8);
      {
        uint32_t v[32];
        __half* yb = reinterpret_cast<__half*>(sm + YB);
        for (int h = 0; h < 2; ++h) {
          ld32(tD1 + 64 + 32 * h, v);
#pragma unroll
          for (int e = 0; e < 32; ++e) {
            const int j = 32 * h + e;
            const __half y = __float2half_rn(__uint_as_float(v[e]));
            if constexpr (SERVED) {
              yb[j * DV + dv] = y;
            } else if (j < n) {
              A.y[((size_t)(c * CH + j) * NV_ + hv) * DV + dv] = __half2float(y);
            }
          }
        }
      }
      ts.at(9);
      tc_before();
      if constexpr (SERVED) {  // the back: every read-out in YB, then 1 / rms a row, then the gated norm
        chain_bar();
        ts.at(10);
        if (n == CH) back_rinv<true>(A, sm, n, warp, dv & 31); else back_rinv<false>(A, sm, n, warp, dv & 31);
        chain_bar();
        ts.at(11);
        if (n == CH) back_norm<true, NV_>(A, sm, c * CH, n, hv, dv, z2); else back_norm<false, NV_>(A, sm, c * CH, n, hv, dv, z2);
        ts.at(12);
      }
    }
    tc_after();
    {
      uint32_t v[32];
      for (int q = 0; q < 4; ++q) {
        ld32(tSF + 32 * q, v);
#pragma unroll
        for (int e = 0; e < 32; ++e) A.state_out[((size_t)hv * DV + dv) * DK + 32 * q + e] = __uint_as_float(v[e]);
      }
    }
  }
  tc_before();
  __syncthreads();
  if constexpr (TR)
    if (tid == 0) {
      hdr[2] = clk();
      hdr[3] = gclk();
    }
  if (warp == 0) {
    tc_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(tb), "r"(512) : "memory");
  }
}
#endif
}  // namespace tg
// The served prompt block (fn_gdn_fused's arguments but its fp32 read-outs): rows of one stream from state_in to
// state_out (may be the same buffer), out and xs as fn_gdn_norm writes them.
extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, const unsigned char* __restrict__ qk) {
#if TF_TG_TC
  tg::Args a{P, cs, cw, a_log, dt_bias, norm_w, eps, out, xs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
             state_in, state_out, rows, nullptr, qk};
  tg::run<true, false>(a);
#else
  __trap();
#endif
}

// Tests (TEST-ONLY): the served entry with the per-warp trace (tg::Ts) into trace, same bits.
extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_trace(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, const unsigned char* __restrict__ qk, uint64_t* __restrict__ trace) {
#if TF_TG_TC
  tg::Args a{P, cs, cw, a_log, dt_bias, norm_w, eps, out, xs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
             state_in, state_out, rows, trace, qk};
  tg::run<true, true>(a);
#else
  __trap();
#endif
}

// Tests (TEST-ONLY): the chain alone on caught inputs (q, k fp32 normed; v fp32; g linear; beta), y fp32 (fp16 values).
extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_chain(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, const float* state_in, float* state_out, int rows, float* __restrict__ y) {
#if TF_TG_TC
  tg::Args a{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, nullptr, nullptr, q, k, v, g, beta, y,
             state_in, state_out, rows, nullptr, nullptr};
  tg::run<false, false>(a);
#else
  __trap();
#endif
}

// The served pre-pass (before tf_thor_gdn, same stream): q and k of every key head once. Block (x, y) = rows 32 (x & 1) ..
// + 31 of chunk x >> 1, key head y; thread t: channels 2 (t & 63) and + 1 of q (t < 64) or k. fn_gdn_front's conv, SiLU and
// bf16 (front_conv: the bits tf_thor_gdn made for itself before), into qk [q | k][NK][rows] 256-byte rows swizzled as AM /
// KR (rsw), so a chunk's 64 rows are one contiguous copy. Rows of a short chunk from its n are not written.
namespace tg {
#if TF_TG_TC
template <int NV_ = NV>
__device__ __forceinline__ void qk_body(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                                        const __nv_bfloat16* __restrict__ cw, int rows, unsigned char* __restrict__ qk) {
  constexpr int C_ = Dim<NV_>::C, PW_ = Dim<NV_>::PW;
  const int r0 = (blockIdx.x >> 1) * CH, j0 = (blockIdx.x & 1) * 32, hk = blockIdx.y, n = min(CH, rows - r0);
  if (j0 >= n) return;
  const int isk = threadIdx.x >> 6, c = 2 * (threadIdx.x & 63), ch = isk * NK * DK + hk * DK + c;
  const uint4 w4 = *reinterpret_cast<const uint4*>(cw + ch * TAPS);  // the taps of ch (x, y) and ch + 1 (z, w)
  uint32_t raw2[32 + TAPS - 1];
  if (r0 + j0 >= TAPS - 1 && j0 + 32 <= n) {
    const uint32_t* pr = reinterpret_cast<const uint32_t*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch);
#pragma unroll
    for (int k = 0; k < 32 + TAPS - 1; ++k) raw2[k] = __ldg(pr + (size_t)k * (PW_ / 2));
  } else {
#pragma unroll
    for (int k = 0; k < 32 + TAPS - 1; ++k) {
      const int at = r0 + j0 + k;  // conv_act's row: before TAPS - 1 the conv state cs, P row at - 3 otherwise
      raw2[k] = j0 + k < n + TAPS - 1
                    ? (at < TAPS - 1 ? __ldg(reinterpret_cast<const uint32_t*>(cs + (size_t)at * C_ + ch))
                                     : __ldg(reinterpret_cast<const uint32_t*>(P + (size_t)(at - (TAPS - 1)) * PW_ + ch)))
                    : 0u;
    }
  }
  float o[2][32];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    unsigned short raw[32 + TAPS - 1];
#pragma unroll
    for (int k = 0; k < 32 + TAPS - 1; ++k) raw[k] = (unsigned short)(h ? raw2[k] >> 16 : raw2[k] & 0xFFFFu);
    front_conv<32>(j0, n, raw, h ? make_uint2(w4.z, w4.w) : make_uint2(w4.x, w4.y), o[h]);
  }
  unsigned char* base = qk + ((size_t)(isk * NK + hk) * rows + r0) * 256;
#pragma unroll
  for (int j = 0; j < 32; ++j)
    if (j0 + j < n)
      *reinterpret_cast<uint32_t*>(base + rsw(j0 + j, c)) = (__float_as_uint(o[0][j]) >> 16) | (__float_as_uint(o[1][j]) & 0xFFFF0000u);
}
#endif
}  // namespace tg

extern "C" __global__ void __launch_bounds__(128) tf_thor_gdn_qk(const __nv_bfloat16* __restrict__ P,
                                                                const __nv_bfloat16* __restrict__ cs,
                                                                const __nv_bfloat16* __restrict__ cw, int rows,
                                                                unsigned char* __restrict__ qk) {
#if TF_TG_TC
  tg::qk_body<48>(P, cs, cw, rows, qk);
#else
  __trap();
#endif
}

// 16 key / 32 value head (Qwen4-35B-A3B) served prompt DeltaNet entries.
extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v32(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, const unsigned char* __restrict__ qk) {
#if TF_TG_TC
  tg::Args a{P, cs, cw, a_log, dt_bias, norm_w, eps, out, xs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
             state_in, state_out, rows, nullptr, qk};
  tg::run<true, false, 32>(a);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128) tf_thor_gdn_qk_v32(const __nv_bfloat16* __restrict__ P,
                                                                    const __nv_bfloat16* __restrict__ cs,
                                                                    const __nv_bfloat16* __restrict__ cw, int rows,
                                                                    unsigned char* __restrict__ qk) {
#if TF_TG_TC
  tg::qk_body<32>(P, cs, cw, rows, qk);
#else
  __trap();
#endif
}

// -----------------------------------------------------------------------------
// V13-F2 Persistent 16-CTA GDN (1 K-head + 2 V-heads/CTA, 1 CTA/SM, S in TMEM).
// Replaces legacy qk-prepass v32_2h AND eliminates 103x strip launches + S DRAM
// reloads (12.96 GB/30L) + qk pre-pass (16.11 GB/30L) + strip_buf L2 traffic!
//   - TMEM: 448 / 512 cols (TP_S0=0..127, TP_S1=128..255, TP_D1=256..383, TP_S16/U=384..447)
//   - SMEM: 225,280 B (exact 220.00 KiB <= 227 KiB Thor opt-in cap)
//   - S_FP16 single-pass MMA (FP32 state accumulation), opt-in U_FP16 / 1-term TF32 T,
//     and direct fused 32-elem MXFP8 (E4M3 + 128x4 swizzled UE8M0) back_norm epilogue!
// -----------------------------------------------------------------------------
namespace tg {
#if TF_TG_TC
__device__ __forceinline__ void back_z_half(const __nv_bfloat16* __restrict__ P, int r0, int n, int row_base, int hv,
                                            int dv, uint4 (&z)[4]) {
  constexpr int NV_ = 32;
  constexpr int C_ = Dim<NV_>::C, PW_ = Dim<NV_>::PW;
  const int g16 = dv & 15, rb = dv >> 4;
  const __nv_bfloat16* base = P + (size_t)r0 * PW_ + C_ + hv * DV + 8 * g16;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int j = row_base + rb + 8 * q;
    z[q] = (j < n) ? ld_cs_u4(base + (size_t)j * PW_) : make_uint4(0u, 0u, 0u, 0u);
  }
}

__device__ __forceinline__ void back_rinv_32(unsigned char* sm, float eps, int warp, int lane) {
  const unsigned char* yb = sm + V13_PYB;
  float* rinv = reinterpret_cast<float*>(sm + V13_O_RINV);
  float ss[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int j = 8 * warp + i;
    const uint2 y4 = *reinterpret_cast<const uint2*>(yb + rsw(j, lane * 4));
    const __half2 h0 = *reinterpret_cast<const __half2*>(&y4.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&y4.y);
    const float y0 = __low2float(h0), y1 = __high2float(h0), y2 = __low2float(h1), y3 = __high2float(h1);
    float s = y0 * y0;
    s = s + y1 * y1;
    s = s + y2 * y2;
    s = s + y3 * y3;
    ss[i] = s;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1)
#pragma unroll
    for (int i = 0; i < 8; ++i) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], o);
  float mine = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float r = rcp_(sqrt_(ss[i] / (float)DV + eps));
    mine = (lane == i) ? r : mine;
  }
  if (lane < 8) rinv[8 * warp + lane] = mine;
}

template <bool EMIT_MXFP8>
__device__ __forceinline__ void back_norm_32(unsigned char* sm, int r0, int n, int row_base, int hv, int dv,
                                             const float (&nw)[8], uint4 (&z)[4],
                                             __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
                                             uint8_t* __restrict__ out_mx8_q, uint8_t* __restrict__ out_mx8_sf) {
  constexpr int NV_ = 32;
  constexpr int K_OUT = NV_ * DV;      // 4096
  constexpr int CP_MX8 = K_OUT >> 5;   // 128 (multiple of 4)
  const unsigned char* yb = sm + V13_PYB;
  const float* rinv = reinterpret_cast<const float*>(sm + V13_O_RINV);
  const int g16 = dv & 15, rb = dv >> 4;
  const bool write_xs = (!EMIT_MXFP8) && (xs != nullptr);

  auto norm_pair = [&](__half2 h, float ri, float w0, float w1, float g0, float g1) -> uint32_t {
    const uint32_t p1 = bf2_pack(__low2float(h) * ri, __high2float(h) * ri);
    const uint32_t p2 = bf2_pack(blo(p1) * w0, bhi(p1) * w1);
    return bf2_pack(blo(p2) * g0, bhi(p2) * g1);
  };

  // Rolled 4-row pass with uint4 register shift keeps back_norm hot in L1 I-cache & guarantees 0 spills!
#pragma unroll 1
  for (int q = 0; q < 4; ++q) {
    const uint4 zv = z[0];
    z[0] = z[1];
    z[1] = z[2];
    z[2] = z[3];
    const int j_loc = rb + 8 * q;
    const int j = row_base + j_loc;
    const uint4 y8 = *reinterpret_cast<const uint4*>(yb + rsw(j_loc, 8 * g16));
    const __half2 h0 = *reinterpret_cast<const __half2*>(&y8.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&y8.y);
    const __half2 h2_ = *reinterpret_cast<const __half2*>(&y8.z);
    const __half2 h3 = *reinterpret_cast<const __half2*>(&y8.w);
    const float ri = rinv[j_loc];
    const uint32_t u0 = norm_pair(h0, ri, nw[0], nw[1], fast_sigmoid_(blo(zv.x)), fast_sigmoid_(bhi(zv.x)));
    const uint32_t u1 = norm_pair(h1, ri, nw[2], nw[3], fast_sigmoid_(blo(zv.y)), fast_sigmoid_(bhi(zv.y)));
    const uint32_t u2 = norm_pair(h2_, ri, nw[4], nw[5], fast_sigmoid_(blo(zv.z)), fast_sigmoid_(bhi(zv.z)));
    const uint32_t u3 = norm_pair(h3, ri, nw[6], nw[7], fast_sigmoid_(blo(zv.w)), fast_sigmoid_(bhi(zv.w)));

    if constexpr (EMIT_MXFP8) {
      // 4 consecutive lanes (g16 & 3 == 0..3) hold an exact 32-elem MXFP8 block on row (r0 + j).
      // 100% local per 32-elem group, zero cross-head sync, bit-exact with thor_lane.cu:tf_thor_lane_quant_mxfp8!
      float amax = blk8_bf16_absmax(u0, u1, u2, u3);
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      uint32_t e = 127u;
      float inv_scale = 1.0f;
      if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
        if (e < 1u) e = 1u;
        if (e > 254u) e = 254u;
        inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
      }
      const uint16_t p0 = f2_to_e4m3x2(blo(u0) * inv_scale, bhi(u0) * inv_scale);
      const uint16_t p1 = f2_to_e4m3x2(blo(u1) * inv_scale, bhi(u1) * inv_scale);
      const uint16_t p2 = f2_to_e4m3x2(blo(u2) * inv_scale, bhi(u2) * inv_scale);
      const uint16_t p3 = f2_to_e4m3x2(blo(u3) * inv_scale, bhi(u3) * inv_scale);
      const uint32_t e_1 = __shfl_xor_sync(0xffffffffu, e, 4);
      const uint32_t e_01 = e | (e_1 << 8);
      const uint32_t e_23 = __shfl_xor_sync(0xffffffffu, e_01, 8);
      const uint32_t sf4 = e_01 | (e_23 << 16);
      if (j < n) {
        const long long row = (long long)(r0 + j);
        st_cs_u2(out_mx8_q + (size_t)row * K_OUT + hv * DV + 8 * g16,
                 make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16)));
        if (g16 == 0) {
          st_cs_u32(out_mx8_sf + sf_swizzle_128x4(row, hv * 4, CP_MX8), sf4);
        }
      }
    } else {
      if (j < n) {
        st_cs_u4(out + (size_t)(r0 + j) * K_OUT + hv * DV + 8 * g16, make_uint4(u0, u1, u2, u3));
      }
      if (write_xs) {
        float s0 = (blo(u0) + blo(u1)) + (blo(u2) + blo(u3));
        float s1 = (bhi(u0) + bhi(u1)) + (bhi(u2) + bhi(u3));
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        if (j < n && (g16 & 3) == 0) {
          xs[(size_t)(r0 + j) * (K_OUT / 32) + hv * (DV / 32) + (g16 >> 2)] = s0 + s1;
        }
      }
    }
  }
}

template <bool FAST_U, bool TF32_1TERM, bool EMIT_MXFP8>
__device__ __forceinline__ void run_v13_persist(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, uint8_t* __restrict__ out_mx8_q, uint8_t* __restrict__ out_mx8_sf) {
  constexpr int NV_ = 32;
  constexpr int EPI0 = V13_CHAIN_WARP0;
  static_assert((EPI0 & 3) == 0, "Blackwell tcgen05 TMEM requires EPI0 % 4 == 0 (warpgroup quarter_id invariant)");
  if (rows <= 0) return;

  extern __shared__ __align__(1024) unsigned char sm[];
  const int hk = blockIdx.x, hv0 = 2 * hk, hv1 = hv0 + 1;
  const int tid = threadIdx.x, warp = tid >> 5;
  const int nc = (rows + CH - 1) / CH;

  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + V13_O_BARS);
  const uint32_t full0 = su32(&bars[0]), empty0 = su32(&bars[2]), g1 = su32(&bars[4]), g2 = su32(&bars[5]);
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + V13_O_SLOT);
  if (tid == 0) {
    bar_init(full0, 1);
    bar_init(full0 + 8, 1);
    bar_init(empty0, 1);
    bar_init(empty0 + 8, 1);
    bar_init(g1, 1);
    bar_init(g2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == EPI0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(su32(slot)),
                 "r"(V13_TMEM_ALLOC)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = *slot;

  if (tid >= NCHAIN) {
    // ---------------- Prep warps 4..11 (256T): fused Q/K/V conv + norm + WY + W directly into SMEM ----------------
    const int p = tid - NCHAIN;
    const float ea0 = expf(a_log[hv0]), ea1 = expf(a_log[hv1]);
    const float dtb0 = dt_bias[hv0], dtb1 = dt_bias[hv1];
    for (int c = 0; c < nc; ++c) {
      prep_v13_chunk<TF32_1TERM>(P, cs, cw, sm, rows, c, hk, p, ea0, ea1, dtb0, dtb1, full0, empty0);
    }
  } else {
    // ---------------- Chain warps 0..3 (128T): S0 & S1 permanently resident in TMEM across ALL chunks -------------
    const int dv = tid;
    const uint32_t lane_off = (uint32_t)(32 * (warp - EPI0)) << 16;
    const uint32_t tD1 = tb + lane_off + TP_D1;
    const uint32_t tS16 = tb + lane_off + TP_S16;
    const uint32_t tUHI = tb + lane_off + TP_UHI;
    const uint32_t tULO = tb + lane_off + TP_ULO;
    const float* g63 = reinterpret_cast<const float*>(sm + V13_O_G63);

    // Hoist loop-invariant norm_w (8 channels per thread) once per CTA.
    float nw[8];
    {
      const uint4 nw_raw = __ldg(reinterpret_cast<const uint4*>(norm_w + 8 * (dv & 15)));
      nw[0] = blo(nw_raw.x);
      nw[1] = bhi(nw_raw.x);
      nw[2] = blo(nw_raw.y);
      nw[3] = bhi(nw_raw.y);
      nw[4] = blo(nw_raw.z);
      nw[5] = bhi(nw_raw.z);
      nw[6] = blo(nw_raw.w);
      nw[7] = bhi(nw_raw.w);
    }

    // Load initial FP32 states S0 & S1 ONCE into TMEM (TP_S0, TP_S1) via coalesced 8 KiB V13_PYB staging,
    // running 100% in parallel with Prep computing chunk 0!
    {
      uint32_t* st_sm = reinterpret_cast<uint32_t*>(sm + V13_PYB);
      const int r_sub = dv >> 2, c4 = dv & 3;
#pragma unroll 1
      for (int hd = 0; hd < 2; ++hd) {
        const int hv = hv0 + hd;
        const uint32_t tSF = tb + lane_off + (hd ? TP_S1 : TP_S0);
        const float* st_base = state_in + (size_t)hv * DV * DK;
#pragma unroll 1
        for (int q = 0; q < 8; ++q) {
#pragma unroll
          for (int rb = 0; rb < 4; ++rb) {
            const int row = 32 * rb + r_sub;
            *reinterpret_cast<uint4*>(st_sm + (row << 4) + ((4 * c4) ^ ((row & 3) << 2))) =
                ld_cs_u4(st_base + (size_t)row * DK + 16 * q + 4 * c4);
          }
          chain_bar();
          uint32_t v16[16];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const uint4 f4 = *reinterpret_cast<const uint4*>(st_sm + (dv << 4) + ((4 * e) ^ ((dv & 3) << 2)));
            v16[4 * e + 0] = f4.x;
            v16[4 * e + 1] = f4.y;
            v16[4 * e + 2] = f4.z;
            v16[4 * e + 3] = f4.w;
          }
          st16(tSF + 16 * q, v16);
          chain_bar();
        }
      }
      st_wait();
    }

    const uint32_t i128 = idesc_f16(128), i64 = idesc_f16(64);
    for (int c = 0; c < nc; ++c) {
      const int r0 = c * CH, n = min(CH, rows - r0);
#pragma unroll 1
      for (int hd = 0; hd < 2; ++hd) {
        const int hv = hv0 + hd;
        unsigned char* st = sm + (hd ? V13_STG1 : V13_STG0);
        const uint32_t sf_col = hd ? TP_S1 : TP_S0;
        const uint32_t tSF = tb + lane_off + sf_col;

        // Hoist coalesced streaming z_lo loads BEFORE waiting on full[hd] so DRAM latency hides behind Prep!
        // Defer z_hi until after Group 2 so it isn't live across S_pass / U_pass (-16 peak regs -> 0 spills!).
        uint4 z_lo[4];
        back_z_half(P, r0, n, 0, hv, dv, z_lo);

        bar_wait(full0 + 8 * hd, (uint32_t)c & 1u);
        tc_after();

        // S_FP16 single-pass TMEM conversion + FP32 state decay (ZERO split2, ZERO SMEM SBUF, 448/512 TMEM cols!).
        const float gl = g63[hd];
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
          uint32_t v[32], hi[16];
          ld32(tSF + 32 * q, v);
#pragma unroll
          for (int m = 0; m < 16; ++m) hi[m] = h2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]));
          st16(tS16 + 16 * q, hi);
#pragma unroll
          for (int e = 0; e < 32; ++e) v[e] = __float_as_uint(__uint_as_float(v[e]) * gl);
          st32(tSF + 32 * q, v);
        }
        st_wait();
        tc_before();
        chain_bar();

        // Group 1: D1[0:64] = -S W^T + V^T TB^T (= U^T), D1[64:128] = S Q~^T (12 tcgen05 MMAs!).
        if (warp == EPI0) {
          tc_after();
          const uint32_t b1 = su32(st + V13_B1), vt = su32(st + V13_VT), tbm = su32(st + V13_TB);
#pragma unroll
          for (int k = 0; k < 8; ++k) mma_t(tb + TP_D1, tb + TP_S16 + 8 * k, kdesc(b1, 128, k), i128, k > 0);
#pragma unroll
          for (int k = 0; k < 4; ++k) mma_s(tb + TP_D1, kdesc(vt, 128, k), kdesc(tbm, 64, k), i64, 1);
          commit_e(g1);
        }
        bar_wait(g1, (uint32_t)hd);
        tc_after();

        // U pass: U^T (TP_D1[0:64] FP32) -> TP_UHI (single FP16 when FAST_U, else hi+lo in TP_UHI/TP_ULO).
        {
          uint32_t v[32], hi[16], lo[16];
#pragma unroll 1
          for (int h = 0; h < 2; ++h) {
            ld32(tD1 + 32 * h, v);
            if constexpr (FAST_U) {
#pragma unroll
              for (int m = 0; m < 16; ++m) hi[m] = h2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]));
              st16(tUHI + 16 * h, hi);
            } else {
#pragma unroll
              for (int m = 0; m < 16; ++m) split2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]), hi[m], lo[m]);
              st16(tUHI + 16 * h, hi);
              st16(tULO + 16 * h, lo);
            }
          }
        }
        st_wait();
        tc_before();
        chain_bar();

        // Group 2: D1[64:128] += U^T P^T, S[hd] += U^T K~; immediately commit empty[hd] so Prep starts next chunk!
        if (warp == EPI0) {
          tc_after();
          const uint32_t pm = su32(st + V13_PM), kt = su32(st + V13_KT);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            mma_t(tb + TP_D1 + 64, tb + TP_UHI + 8 * k, kdesc(pm, 64, k), i64, 1);
            if constexpr (!FAST_U) mma_t(tb + TP_D1 + 64, tb + TP_ULO + 8 * k, kdesc(pm, 64, k), i64, 1);
          }
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            mma_t(tb + sf_col, tb + TP_UHI + 8 * k, kdesc(kt, 128, k), i128, 1);
            if constexpr (!FAST_U) mma_t(tb + sf_col, tb + TP_ULO + 8 * k, kdesc(kt, 128, k), i128, 1);
          }
          commit_e(g2);
          commit_e(empty0 + 8 * hd);
        }

        bar_wait(g2, (uint32_t)hd);
        tc_after();

        // Rolled 2-half Y-readout + back_rinv_32 + back_norm_32 using 8 KiB bank-free V13_PYB.
        // Keeps SASS compact in L1 I-cache, overlaps z_hi loads with half==0, and guarantees 0 register spills!
        uint4 z_nxt[4];
        const int n_halves = (n > 32) ? 2 : 1;
#pragma unroll 1
        for (int half = 0; half < n_halves; ++half) {
          if (half == 1) chain_bar();  // complete half==0 V13_PYB reads before half==1 overwrites V13_PYB
          {
            uint32_t v[32];
            ld32(tD1 + 64 + 32 * half, v);
            unsigned char* yb = sm + V13_PYB;
#pragma unroll
            for (int e = 0; e < 32; ++e)
              *reinterpret_cast<__half*>(yb + rsw(e, dv)) = __float2half_rn(__uint_as_float(v[e]));
          }
          if (half == 0 && n_halves == 2) back_z_half(P, r0, n, 32, hv, dv, z_nxt);
          chain_bar();
          back_rinv_32(sm, eps, warp, dv & 31);
          chain_bar();
          back_norm_32<EMIT_MXFP8>(sm, r0, n, 32 * half, hv, dv, nw, z_lo, out, xs, out_mx8_q, out_mx8_sf);
          if (half == 0 && n_halves == 2) {
#pragma unroll
            for (int q = 0; q < 4; ++q) z_lo[q] = z_nxt[q];
          }
        }
      }
    }

    // Fill 128-row aligned MXFP8 scale padding rows [rows, (rows+127)&~127) with 127 (2^0) to match cuBLASLt/thor_lane.
    if constexpr (EMIT_MXFP8) {
      const int rp = (rows + 127) & ~127;
      constexpr int CP_MX8 = (NV_ * DV) >> 5;  // 128
      for (int row = rows + dv; row < rp; row += NCHAIN) {
        st_cs_u32(out_mx8_sf + sf_swizzle_128x4(row, hv0 * 4, CP_MX8), 0x7F7F7F7Fu);
        st_cs_u32(out_mx8_sf + sf_swizzle_128x4(row, hv1 * 4, CP_MX8), 0x7F7F7F7Fu);
      }
    }
  }

  // Wait for Prep to finish, then write final FP32 states S0 & S1 ONCE via coalesced SMEM-staged transpose!
  tc_before();
  __syncthreads();
  if (tid < NCHAIN) {
    tc_after();
    const int dv = tid;
    const uint32_t lane_off = (uint32_t)(32 * (warp - EPI0)) << 16;
    constexpr int ST_STRIDE = 36;  // 128 x 36 u32 = 18,432 B <= 80 KiB (V13_STG0 idle), 0 bank conflicts!
    uint32_t* st_sm = reinterpret_cast<uint32_t*>(sm + V13_STG0);
    const int r_sub = dv >> 3, c8 = dv & 7;
#pragma unroll 1
    for (int hd = 0; hd < 2; ++hd) {
      const int hv = hv0 + hd;
      const uint32_t tSF = tb + lane_off + (hd ? TP_S1 : TP_S0);
      float* dst_base = state_out + (size_t)hv * DV * DK;
#pragma unroll 1
      for (int q = 0; q < 4; ++q) {
        uint32_t v[32];
        ld32(tSF + 32 * q, v);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          *reinterpret_cast<uint4*>(st_sm + dv * ST_STRIDE + 4 * e) =
              make_uint4(v[4 * e + 0], v[4 * e + 1], v[4 * e + 2], v[4 * e + 3]);
        }
        chain_bar();
#pragma unroll
        for (int rb = 0; rb < 8; ++rb) {
          const int row = 16 * rb + r_sub;
          const uint4 f4 = *reinterpret_cast<const uint4*>(st_sm + row * ST_STRIDE + 4 * c8);
          st_cs_u4(dst_base + (size_t)row * DK + 32 * q + 4 * c8, f4);
        }
        chain_bar();
      }
    }
  }
  tc_before();
  __syncthreads();
  if (warp == EPI0) {
    tc_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(tb), "r"(V13_TMEM_ALLOC) : "memory");
  }
}
#endif
}  // namespace tg

// V13-F2 Persistent 16-CTA GDN entries (BF16 output + optional xs; zero qk pre-pass, zero strip scratch!):
extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v13_persist(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs) {
#if TF_TG_TC
  tg::run_v13_persist<false, false, false>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, out, xs,
                                           nullptr, nullptr);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v13_persist_fastu(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs) {
#if TF_TG_TC
  tg::run_v13_persist<true, false, false>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, out, xs,
                                          nullptr, nullptr);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v13_persist_fasttu(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs) {
#if TF_TG_TC
  tg::run_v13_persist<true, true, false>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, out, xs,
                                         nullptr, nullptr);
#else
  __trap();
#endif
}

// V13-F2 Persistent 16-CTA GDN entries with direct fused 32-elem MXFP8 output emission (zero BF16 gout round-trip!):
extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v13_persist_mx8(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf) {
#if TF_TG_TC
  tg::run_v13_persist<false, false, true>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, nullptr,
                                          nullptr, out_mx8_q, out_mx8_sf);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v13_persist_mx8_fastu(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf) {
#if TF_TG_TC
  tg::run_v13_persist<true, false, true>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, nullptr,
                                         nullptr, out_mx8_q, out_mx8_sf);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v13_persist_mx8_fasttu(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf) {
#if TF_TG_TC
  tg::run_v13_persist<true, true, true>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, nullptr,
                                        nullptr, out_mx8_q, out_mx8_sf);
#else
  __trap();
#endif
}

// -----------------------------------------------------------------------------
// Stage 1 & Stage 2: 2-Stage L2-Hot Macro-Strip WY + Pure tcgen05 Scan (NV=32).
// Stage 1: grid=(strip_chunks, 16), block=256, SMEM=54.5 KiB -> 4 CTAs/SM (80 CTAs/wave across all 20 SMs!).
// Stage 2: grid=(32, 1, 1), block=128, SMEM=112.125 KiB, TMEM=256 cols -> 2 CTAs/SM (1 wave), K=64 MMA bursts!
// -----------------------------------------------------------------------------
namespace tg {
#if TF_TG_TC
__device__ __forceinline__ void back_z_vec(const __nv_bfloat16* __restrict__ P, int r0, int n, int hv, int dv,
                                           uint4 (&z_lo)[4], uint4 (&z_hi)[4]) {
  constexpr int NV_ = 32;
  constexpr int C_ = Dim<NV_>::C, PW_ = Dim<NV_>::PW;
  const int g16 = dv & 15, rb = dv >> 4;
  const __nv_bfloat16* base = P + (size_t)r0 * PW_ + C_ + hv * DV + 8 * g16;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int j0 = rb + 8 * q;
    const int j1 = rb + 32 + 8 * q;
    z_lo[q] = (j0 < n) ? ld_cs_u4(base + (size_t)j0 * PW_) : make_uint4(0u, 0u, 0u, 0u);
    z_hi[q] = (j1 < n) ? ld_cs_u4(base + (size_t)j1 * PW_) : make_uint4(0u, 0u, 0u, 0u);
  }
}

__device__ __forceinline__ void back_rinv_vec(unsigned char* sm, float eps, int warp, int lane) {
  const __half* yb = reinterpret_cast<const __half*>(sm + S2_YB);
  float* rinv = reinterpret_cast<float*>(sm + S2_RINV);
  float ss[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int j = 16 * warp + i;
    const uint2 y4 = *reinterpret_cast<const uint2*>(yb + j * DV + lane * 4);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&y4.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&y4.y);
    const float y0 = __low2float(h0), y1 = __high2float(h0), y2 = __low2float(h1), y3 = __high2float(h1);
    float s = y0 * y0;
    s = s + y1 * y1;
    s = s + y2 * y2;
    s = s + y3 * y3;
    ss[i] = s;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1)
#pragma unroll
    for (int i = 0; i < 16; ++i) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], o);
  float mine = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float r = rcp_(sqrt_(ss[i] / (float)DV + eps));
    mine = (lane == i) ? r : mine;
  }
  if (lane < 16) rinv[16 * warp + lane] = mine;
}

__device__ __forceinline__ void back_norm_vec(unsigned char* sm, int r0, int n, int hv, int dv, const float (&nw)[8],
                                              const float (&sg)[4][8], const uint4 (&z_hi)[4],
                                              __nv_bfloat16* __restrict__ out, float* __restrict__ xs) {
  constexpr int NV_ = 32;
  const __half* yb = reinterpret_cast<const __half*>(sm + S2_YB);
  const float* rinv = reinterpret_cast<const float*>(sm + S2_RINV);
  const int g16 = dv & 15, rb = dv >> 4;
  const bool write_xs = (xs != nullptr);

  auto norm_pair = [&](__half2 h, float ri, float w0, float w1, float g0, float g1) -> uint32_t {
    const uint32_t p1 = bf2_pack(__low2float(h) * ri, __high2float(h) * ri);
    const uint32_t p2 = bf2_pack(blo(p1) * w0, bhi(p1) * w1);
    return bf2_pack(blo(p2) * g0, bhi(p2) * g1);
  };

  auto emit_row = [&](int j, float g0, float g1, float g2, float g3, float g4, float g5, float g6, float g7) {
    const uint4 y8 = *reinterpret_cast<const uint4*>(yb + j * DV + 8 * g16);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&y8.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&y8.y);
    const __half2 h2_ = *reinterpret_cast<const __half2*>(&y8.z);
    const __half2 h3 = *reinterpret_cast<const __half2*>(&y8.w);
    const float ri = rinv[j];
    const uint32_t u0 = norm_pair(h0, ri, nw[0], nw[1], g0, g1);
    const uint32_t u1 = norm_pair(h1, ri, nw[2], nw[3], g2, g3);
    const uint32_t u2 = norm_pair(h2_, ri, nw[4], nw[5], g4, g5);
    const uint32_t u3 = norm_pair(h3, ri, nw[6], nw[7], g6, g7);
    if (j < n) {
      st_cs_u4(out + (size_t)(r0 + j) * NV_ * DV + hv * DV + 8 * g16, make_uint4(u0, u1, u2, u3));
    }
    if (write_xs) {
      float s0 = (blo(u0) + blo(u1)) + (blo(u2) + blo(u3));
      float s1 = (bhi(u0) + bhi(u1)) + (bhi(u2) + bhi(u3));
      s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
      if (j < n && (g16 & 3) == 0) {
        xs[(size_t)(r0 + j) * (NV_ * DV / 32) + hv * (DV / 32) + (g16 >> 2)] = s0 + s1;
      }
    }
  };

#pragma unroll
  for (int q = 0; q < 4; ++q) {
    emit_row(rb + 8 * q, sg[q][0], sg[q][1], sg[q][2], sg[q][3], sg[q][4], sg[q][5], sg[q][6], sg[q][7]);
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint4 zv = z_hi[q];
    emit_row(rb + 32 + 8 * q, fast_sigmoid_(blo(zv.x)), fast_sigmoid_(bhi(zv.x)), fast_sigmoid_(blo(zv.y)),
             fast_sigmoid_(bhi(zv.y)), fast_sigmoid_(blo(zv.z)), fast_sigmoid_(bhi(zv.z)), fast_sigmoid_(blo(zv.w)),
             fast_sigmoid_(bhi(zv.w)));
  }
}

template <bool FAST_U, bool S_FP16>
__device__ __forceinline__ void tc_scan_strip_body(const __nv_bfloat16* __restrict__ P, const float* state_in,
                                                   float* state_out, int rows, int strip_c0, int strip_chunks,
                                                   const __nv_bfloat16* __restrict__ norm_w, float eps,
                                                   __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
                                                   const unsigned char* __restrict__ strip_buf,
                                                   const float* __restrict__ strip_g63) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int hv = blockIdx.x, dv = threadIdx.x, warp = dv >> 5;
  if (strip_chunks <= 0) return;

  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + S2_META);
  const uint32_t bar_g1_in = su32(&bars[0]), bar_g2_in = su32(&bars[1]), g1_hi = su32(&bars[2]),
                 g1_lo = su32(&bars[3]), g2 = su32(&bars[4]);
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + S2_META + 40);

  if (dv == 0) {
    bar_init(bar_g1_in, 1);
    bar_init(bar_g2_in, 1);
    bar_init(g1_hi, 1);
    bar_init(g1_lo, 1);
    bar_init(g2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(su32(slot)), "r"(256)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
  }
  tc_before();
  __syncthreads();
  tc_after();

  const uint32_t tb = *slot;
  const uint32_t lane_off = (uint32_t)(32 * warp) << 16;
  const uint32_t tSF = tb + lane_off + TS_SF;
  const uint32_t tD1 = tb + lane_off + TS_D1;
  const uint32_t tUHI = tb + lane_off + TS_D1;
  const uint32_t tULO = tb + lane_off + TS_D1 + 32;
  const uint64_t pol_first = l2_policy_evict_first();
  const uint64_t pol_last = l2_policy_evict_last();
  float* g63_sm = reinterpret_cast<float*>(sm + S2_META + 48);

  // Prefetch chunk 0's Group-1 slab (56 KiB: B1 + VT + TB) and all strip_g63 floats (<= 40 B) once at prologue!
  if (dv == 0) {
    const unsigned char* slot0 = strip_buf + ((size_t)hv * strip_chunks) * S_SLOT_BYTES;
    proxy_fence();
    bar_expect(bar_g1_in, S_G1_BYTES);
    bulk_g2s_hint(su32(sm + S2_B1), slot0, S_G1_BYTES, bar_g1_in, pol_first);
  }
  if (dv < strip_chunks) {
    g63_sm[dv] = __ldg(strip_g63 + (size_t)hv * strip_chunks + dv);
  }

  // Hoist loop-invariant norm_w (8 channels per thread) and load FP32 state_in -> TMEM TS_SF via
  // 100%-coalesced 128 B cache-line SMEM-staged transpose (32/32 B/sector, L2::evict_last, 0 bank conflicts!).
  float nw[8];
  {
    const uint4 nw_raw = __ldg(reinterpret_cast<const uint4*>(norm_w + 8 * (dv & 15)));
    nw[0] = blo(nw_raw.x);
    nw[1] = bhi(nw_raw.x);
    nw[2] = blo(nw_raw.y);
    nw[3] = bhi(nw_raw.y);
    nw[4] = blo(nw_raw.z);
    nw[5] = bhi(nw_raw.z);
    nw[6] = blo(nw_raw.w);
    nw[7] = bhi(nw_raw.w);
  }
  {
    constexpr int ST_STRIDE = 36;  // 128 x 36 u32 = 18,432 B <= 56 KiB (S2_KT..S2_SBUF1), 0 bank conflicts!
    uint32_t* st_sm = reinterpret_cast<uint32_t*>(sm + S2_KT);
    const int r_sub = dv >> 3, c8 = dv & 7;
    const float* st_base = state_in + (size_t)hv * DV * DK;
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int rb = 0; rb < 8; ++rb) {
        const int row = 16 * rb + r_sub;
        *reinterpret_cast<uint4*>(st_sm + row * ST_STRIDE + 4 * c8) =
            ld_l2_last_u4(st_base + (size_t)row * DK + 32 * q + 4 * c8, pol_last);
      }
      chain_bar();
      uint32_t v[32];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const uint4 f4 = *reinterpret_cast<const uint4*>(st_sm + dv * ST_STRIDE + 4 * e);
        v[4 * e + 0] = f4.x;
        v[4 * e + 1] = f4.y;
        v[4 * e + 2] = f4.z;
        v[4 * e + 3] = f4.w;
      }
      st32(tSF + 32 * q, v);
      chain_bar();
    }
    st_wait();
  }

  const uint32_t i128 = idesc_f16(128), i64 = idesc_f16(64);
  uint32_t p_g1_in = 0, p_g2_in = 0, p_hi = 0, p_lo = 0, p_g2 = 0;

  for (int c_local = 0; c_local < strip_chunks; ++c_local) {
    const int r0 = (strip_c0 + c_local) * CH;
    const int n = min(CH, rows - r0);

    // Issue current chunk's Group-2 slab (24 KiB: KT + PM) from L2-hot scratch AND hoist back_z_vec BEFORE bar_wait!
    if (dv == 0) {
      const unsigned char* cur_slot = strip_buf + ((size_t)hv * strip_chunks + c_local) * S_SLOT_BYTES;
      proxy_fence();
      bar_expect(bar_g2_in, S_G2_BYTES);
      bulk_g2s_hint(su32(sm + S2_KT), cur_slot + S_G1_BYTES, S_G2_BYTES, bar_g2_in, pol_first);
    }
    uint4 z_lo[4], z_hi[4];
    back_z_vec(P, r0, n, hv, dv, z_lo, z_hi);

    const float gl = g63_sm[c_local];
    bar_wait(bar_g1_in, p_g1_in);
    p_g1_in ^= 1u;
    tc_after();

    // Group 1: D1[0:64] = -S W^T + V^T TB^T (= U^T), D1[64:128] = S Q~^T; T_SF *= g63.
    // K = 64 slabs (16 KiB SBUF0 + 16 KiB SBUF1 -> 4x fewer barriers & 8+12 UTCHMMA bursts at 2 CTAs/SM!).
    if constexpr (!S_FP16) {
#pragma unroll 1
      for (int h = 0; h < 2; ++h) {
#pragma unroll 1
        for (int q2 = 0; q2 < 2; ++q2) {
          const int q = 2 * h + q2;
          uint32_t v[32], hi[16], lo[16];
          ld32(tSF + 32 * q, v);
#pragma unroll
          for (int m = 0; m < 16; ++m) split2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]), hi[m], lo[m]);
#pragma unroll
          for (int e = 0; e < 32; ++e) v[e] = __float_as_uint(__uint_as_float(v[e]) * gl);
          st32(tSF + 32 * q, v);

          if (h == 1 && q2 == 0) {
            bar_wait(g1_hi, p_hi);
            p_hi ^= 1u;
          }
#pragma unroll
          for (int c4 = 0; c4 < 4; ++c4) {
            *reinterpret_cast<uint4*>(sm + S2_SBUF0 + off(128, dv, 32 * q2 + 8 * c4)) =
                make_uint4(hi[4 * c4], hi[4 * c4 + 1], hi[4 * c4 + 2], hi[4 * c4 + 3]);
          }
          if (h == 1 && q2 == 0) {
            bar_wait(g1_lo, p_lo);
            p_lo ^= 1u;
          }
#pragma unroll
          for (int c4 = 0; c4 < 4; ++c4) {
            *reinterpret_cast<uint4*>(sm + S2_SBUF1 + off(128, dv, 32 * q2 + 8 * c4)) =
                make_uint4(lo[4 * c4], lo[4 * c4 + 1], lo[4 * c4 + 2], lo[4 * c4 + 3]);
          }
        }
        proxy_fence();
        chain_bar();
        if (warp == 0) {
          tc_after();
          const uint32_t b1 = su32(sm + S2_B1), sb0 = su32(sm + S2_SBUF0), sb1 = su32(sm + S2_SBUF1);
#pragma unroll
          for (int k = 0; k < 4; ++k)
            mma_s(tb + TS_D1, kdesc(sb0, 128, k), kdesc(b1, 128, 4 * h + k), i128, (h > 0 || k > 0) ? 1u : 0u);
          if (h == 0) commit_e(g1_hi);
#pragma unroll
          for (int k = 0; k < 4; ++k) mma_s(tb + TS_D1, kdesc(sb1, 128, k), kdesc(b1, 128, 4 * h + k), i128, 1u);
          if (h == 1) {
            const uint32_t vt = su32(sm + S2_VT), tbm = su32(sm + S2_TB);
#pragma unroll
            for (int k = 0; k < 4; ++k) mma_s(tb + TS_D1, kdesc(vt, 128, k), kdesc(tbm, 64, k), i64, 1u);
          }
          commit_e(g1_lo);
        }
      }
      st_wait();
      bar_wait(g1_lo, p_lo);
      p_lo ^= 1u;
    } else {
      // Optional single-FP16 S path (TF_THOR_GDN_S_FP16=1): 0 mid-loop waits, 1 commit total!
#pragma unroll 1
      for (int h = 0; h < 2; ++h) {
        unsigned char* sbuf = sm + (h ? S2_SBUF1 : S2_SBUF0);
#pragma unroll 1
        for (int q2 = 0; q2 < 2; ++q2) {
          const int q = 2 * h + q2;
          uint32_t v[32], hi[16];
          ld32(tSF + 32 * q, v);
#pragma unroll
          for (int m = 0; m < 16; ++m) hi[m] = h2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]));
#pragma unroll
          for (int e = 0; e < 32; ++e) v[e] = __float_as_uint(__uint_as_float(v[e]) * gl);
          st32(tSF + 32 * q, v);
#pragma unroll
          for (int c4 = 0; c4 < 4; ++c4) {
            *reinterpret_cast<uint4*>(sbuf + off(128, dv, 32 * q2 + 8 * c4)) =
                make_uint4(hi[4 * c4], hi[4 * c4 + 1], hi[4 * c4 + 2], hi[4 * c4 + 3]);
          }
        }
        proxy_fence();
        chain_bar();
        if (warp == 0) {
          tc_after();
          const uint32_t b1 = su32(sm + S2_B1), sb = su32(sbuf);
#pragma unroll
          for (int k = 0; k < 4; ++k)
            mma_s(tb + TS_D1, kdesc(sb, 128, k), kdesc(b1, 128, 4 * h + k), i128, (h > 0 || k > 0) ? 1u : 0u);
          if (h == 1) {
            const uint32_t vt = su32(sm + S2_VT), tbm = su32(sm + S2_TB);
#pragma unroll
            for (int k = 0; k < 4; ++k) mma_s(tb + TS_D1, kdesc(vt, 128, k), kdesc(tbm, 64, k), i64, 1u);
            commit_e(g1_lo);
          }
        }
      }
      st_wait();
      bar_wait(g1_lo, p_lo);
      p_lo ^= 1u;
    }
    tc_after();

    // S2_B1..S2_TB (56 KiB) is now free! Prefetch next chunk's Group-1 slab in 100% overlap with Group 2 + back_norm!
    if (dv == 0 && c_local + 1 < strip_chunks) {
      const unsigned char* next_slot = strip_buf + ((size_t)hv * strip_chunks + (c_local + 1)) * S_SLOT_BYTES;
      proxy_fence();
      bar_expect(bar_g1_in, S_G1_BYTES);
      bulk_g2s_hint(su32(sm + S2_B1), next_slot, S_G1_BYTES, bar_g1_in, pol_first);
    }

    // U-pass: read BOTH halves of T_D1[0:64] before writing aliased U_hi (0..31) & U_lo (32..63)!
    {
      uint32_t v[32], hi[16], lo[16];
      ld32(tD1, v);
      if constexpr (FAST_U) {
#pragma unroll
        for (int m = 0; m < 16; ++m) hi[m] = h2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]));
      } else {
#pragma unroll
        for (int m = 0; m < 16; ++m) split2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]), hi[m], lo[m]);
      }
      ld32(tD1 + 32, v);  // finishes reading all of T_D1[0:64] before any write into T_D1[32:64]
      st16(tUHI, hi);
      if constexpr (!FAST_U) st16(tULO, lo);
      if constexpr (FAST_U) {
#pragma unroll
        for (int m = 0; m < 16; ++m) hi[m] = h2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]));
        st16(tUHI + 16, hi);
      } else {
#pragma unroll
        for (int m = 0; m < 16; ++m) split2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]), hi[m], lo[m]);
        st16(tUHI + 16, hi);
        st16(tULO + 16, lo);
      }
    }
    st_wait();
    tc_before();
    chain_bar();

    // Group 2: D1[64:128] += U^T P^T, TS_SF += U^T K~.
    if (warp == 0) {
      bar_wait(bar_g2_in, p_g2_in);
      p_g2_in ^= 1u;
      tc_after();
      const uint32_t pm = su32(sm + S2_PM), kt = su32(sm + S2_KT);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        mma_t(tb + TS_D1 + 64, tb + TS_D1 + 8 * k, kdesc(pm, 64, k), i64, 1u);
        if constexpr (!FAST_U) mma_t(tb + TS_D1 + 64, tb + TS_D1 + 32 + 8 * k, kdesc(pm, 64, k), i64, 1u);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        mma_t(tb + TS_SF, tb + TS_D1 + 8 * k, kdesc(kt, 128, k), i128, 1u);
        if constexpr (!FAST_U) mma_t(tb + TS_SF, tb + TS_D1 + 32 + 8 * k, kdesc(kt, 128, k), i128, 1u);
      }
      commit_e(g2);
    }

    // Hide 32 fast_sigmoid_(z) evaluations (first 4 rows) behind Group-2 tcgen05 MMAs!
    float sg[4][8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 zv = z_lo[q];
      sg[q][0] = fast_sigmoid_(blo(zv.x));
      sg[q][1] = fast_sigmoid_(bhi(zv.x));
      sg[q][2] = fast_sigmoid_(blo(zv.y));
      sg[q][3] = fast_sigmoid_(bhi(zv.y));
      sg[q][4] = fast_sigmoid_(blo(zv.z));
      sg[q][5] = fast_sigmoid_(bhi(zv.z));
      sg[q][6] = fast_sigmoid_(blo(zv.w));
      sg[q][7] = fast_sigmoid_(bhi(zv.w));
    }

    bar_wait(g2, p_g2);
    p_g2 ^= 1u;
    tc_after();

    // Y read-out from T_D1[64:128] -> S2_YB (16 KiB, aliases idle SBUF0).
    {
      uint32_t v[32];
      __half* yb = reinterpret_cast<__half*>(sm + S2_YB);
      for (int h = 0; h < 2; ++h) {
        ld32(tD1 + 64 + 32 * h, v);
#pragma unroll
        for (int e = 0; e < 32; ++e) yb[(32 * h + e) * DV + dv] = __float2half_rn(__uint_as_float(v[e]));
      }
    }
    tc_before();
    chain_bar();
    back_rinv_vec(sm, eps, warp, dv & 31);
    chain_bar();
    back_norm_vec(sm, r0, n, hv, dv, nw, sg, z_hi, out, xs);
    chain_bar();  // finish all S2_YB & S2_RINV reads before next chunk writes S2_SBUF0 / S2_SBUF1
  }

  // Write final FP32 state back via 100%-coalesced 128 B cache-line SMEM-staged transpose (L2::evict_last!).
  tc_after();
  {
    constexpr int ST_STRIDE = 36;
    uint32_t* st_sm = reinterpret_cast<uint32_t*>(sm + S2_B1);  // all 112 KiB SMEM idle after chunk loop
    const int r_sub = dv >> 3, c8 = dv & 7;
    float* dst_base = state_out + (size_t)hv * DV * DK;
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
      uint32_t v[32];
      ld32(tSF + 32 * q, v);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        *reinterpret_cast<uint4*>(st_sm + dv * ST_STRIDE + 4 * e) =
            make_uint4(v[4 * e + 0], v[4 * e + 1], v[4 * e + 2], v[4 * e + 3]);
      }
      chain_bar();
#pragma unroll
      for (int rb = 0; rb < 8; ++rb) {
        const int row = 16 * rb + r_sub;
        const uint4 f4 = *reinterpret_cast<const uint4*>(st_sm + row * ST_STRIDE + 4 * c8);
        st_l2_last_u4(dst_base + (size_t)row * DK + 32 * q + 4 * c8, f4, pol_last);
      }
      chain_bar();
    }
  }
  tc_before();
  __syncthreads();
  if (warp == 0) {
    tc_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(tb), "r"(256) : "memory");
  }
}
#endif
}  // namespace tg

extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_gdn_wy_prep_strip_v32(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, int rows, int strip_c0, int strip_chunks,
    unsigned char* __restrict__ strip_buf, float* __restrict__ strip_g63) {
#if TF_TG_TC
  tg::wy_prep_strip_body<false>(P, cs, cw, a_log, dt_bias, rows, strip_c0, strip_chunks, strip_buf, strip_g63);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_gdn_wy_prep_strip_v32_tf1(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, int rows, int strip_c0, int strip_chunks,
    unsigned char* __restrict__ strip_buf, float* __restrict__ strip_g63) {
#if TF_TG_TC
  tg::wy_prep_strip_body<true>(P, cs, cw, a_log, dt_bias, rows, strip_c0, strip_chunks, strip_buf, strip_g63);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_thor_gdn_tc_scan_strip_v32(
    const __nv_bfloat16* __restrict__ P, const float* state_in, float* state_out, int rows, int strip_c0,
    int strip_chunks, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, const unsigned char* __restrict__ strip_buf, const float* __restrict__ strip_g63) {
#if TF_TG_TC
  tg::tc_scan_strip_body<false, false>(P, state_in, state_out, rows, strip_c0, strip_chunks, norm_w, eps, out, xs,
                                       strip_buf, strip_g63);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_thor_gdn_tc_scan_strip_v32_fastu(
    const __nv_bfloat16* __restrict__ P, const float* state_in, float* state_out, int rows, int strip_c0,
    int strip_chunks, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, const unsigned char* __restrict__ strip_buf, const float* __restrict__ strip_g63) {
#if TF_TG_TC
  tg::tc_scan_strip_body<true, false>(P, state_in, state_out, rows, strip_c0, strip_chunks, norm_w, eps, out, xs,
                                      strip_buf, strip_g63);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_thor_gdn_tc_scan_strip_v32_sfp16(
    const __nv_bfloat16* __restrict__ P, const float* state_in, float* state_out, int rows, int strip_c0,
    int strip_chunks, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, const unsigned char* __restrict__ strip_buf, const float* __restrict__ strip_g63) {
#if TF_TG_TC
  tg::tc_scan_strip_body<true, true>(P, state_in, state_out, rows, strip_c0, strip_chunks, norm_w, eps, out, xs,
                                     strip_buf, strip_g63);
#else
  __trap();
#endif
}
