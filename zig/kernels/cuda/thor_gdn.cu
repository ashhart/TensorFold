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

template <int YB_OFF = V13_PYB, int RINV_OFF = V13_O_RINV>
__device__ __forceinline__ void back_rinv_32(unsigned char* sm, float eps, int warp, int lane) {
  const unsigned char* yb = sm + YB_OFF;
  float* rinv = reinterpret_cast<float*>(sm + RINV_OFF);
  float ss[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int j = 8 * warp + i;
    const uint2 y4 = *reinterpret_cast<const uint2*>(yb + rsw(j, lane * 4));
    const __half2 h0 = *reinterpret_cast<const __half2*>(&y4.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&y4.y);
    const float y0 = __low2float(h0), y1 = __high2float(h0), y2 = __low2float(h1), y3 = __high2float(h1);
    float s = __fmul_rn(y0, y0);
    s = __fmaf_rn(y1, y1, s);
    s = __fmaf_rn(y2, y2, s);
    s = __fmaf_rn(y3, y3, s);
    ss[i] = s;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1)
#pragma unroll
    for (int i = 0; i < 8; ++i) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], o);
  // Select lane's row sum BEFORE rsqrt_ -> 1 MUFU.RSQ per warp instead of 16 MUFU ops (8x rcp_(sqrt_)).
  float ss_mine = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss_mine = (lane == i) ? ss[i] : ss_mine;
  if (lane < 8) rinv[8 * warp + lane] = rsqrt_(__fmaf_rn(ss_mine, 1.0f / (float)DV, eps));
}

template <bool EMIT_MXFP8, int YB_OFF = V13_PYB, int RINV_OFF = V13_O_RINV>
__device__ __forceinline__ void back_norm_32(unsigned char* sm, int r0, int n, int row_base, int hv, int dv,
                                             const float (&nw)[8], uint4 (&z)[4],
                                             __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
                                             uint8_t* __restrict__ out_mx8_q, uint8_t* __restrict__ out_mx8_sf) {
  constexpr int NV_ = 32;
  constexpr int K_OUT = NV_ * DV;      // 4096
  const unsigned char* yb = sm + YB_OFF;
  const float* rinv = reinterpret_cast<const float*>(sm + RINV_OFF);
  const int g16 = dv & 15, rb = dv >> 4;
  const bool write_xs = (!EMIT_MXFP8) && (xs != nullptr);

  // Single FP32 register chain: y * nw * fast_sigmoid_(z) (eliminates 3x BF16 pack/unpack round-trips while
  // avoiding tanh.approx negative-tail catastrophic cancellation).
  auto gate_f32 = [](float y, float w, float zval) -> float {
    return __fmul_rn(__fmul_rn(y, w), fast_sigmoid_(zval));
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
    const float t[8] = {
        gate_f32(__low2float(h0), nw[0], blo(zv.x)),
        gate_f32(__high2float(h0), nw[1], bhi(zv.x)),
        gate_f32(__low2float(h1), nw[2], blo(zv.y)),
        gate_f32(__high2float(h1), nw[3], bhi(zv.y)),
        gate_f32(__low2float(h2_), nw[4], blo(zv.z)),
        gate_f32(__high2float(h2_), nw[5], bhi(zv.z)),
        gate_f32(__low2float(h3), nw[6], blo(zv.w)),
        gate_f32(__high2float(h3), nw[7], bhi(zv.w)),
    };

    if constexpr (EMIT_MXFP8) {
      // 4 consecutive lanes (g16 & 3 == 0..3) quantize & emit an exact 32-elem MXFP8 block directly from FP32 regs!
      mxfp8_quant_emit_row_4lane<K_OUT>(t, ri, j < n, (long long)(r0 + j), hv, g16, out_mx8_q, out_mx8_sf);
    } else {
      const uint32_t u0 = bf2_pack(__fmul_rn(t[0], ri), __fmul_rn(t[1], ri));
      const uint32_t u1 = bf2_pack(__fmul_rn(t[2], ri), __fmul_rn(t[3], ri));
      const uint32_t u2 = bf2_pack(__fmul_rn(t[4], ri), __fmul_rn(t[5], ri));
      const uint32_t u3 = bf2_pack(__fmul_rn(t[6], ri), __fmul_rn(t[7], ri));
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
            // Bank-free 2-lane packed STS.32 transpose into V13_PYB (eliminates 3.71M 2-way STS.U16 bank conflicts!):
            // Pairing rows (e0, e0+4) flips bit 2 of (r & 7), giving 32 distinct SMEM banks across all 32 lanes (0 conflicts),
            // halving F2F->F2FP (32->16) and STS.U16->STS.32 (32->16) with 100% bit-identical V13_PYB bytes!
            const int col_even = dv & ~1;
            const int row_off = (dv & 1) ? 4 : 0;
            const uint32_t perm_sel = (dv & 1) ? 0x3276u : 0x5410u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              unsigned char* yb_t = yb + rsw(t + row_off, col_even);
#pragma unroll
              for (int g = 0; g < 4; ++g) {
                const int e0 = (g << 3) + t;
                const uint32_t p = h2(__uint_as_float(v[e0]), __uint_as_float(v[e0 + 4]));
                const uint32_t q = __shfl_xor_sync(0xffffffffu, p, 1);
                *reinterpret_cast<uint32_t*>(yb_t + (g << 11)) = __byte_perm(p, q, perm_sel);
              }
            }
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
    float s = __fmul_rn(y0, y0);
    s = __fmaf_rn(y1, y1, s);
    s = __fmaf_rn(y2, y2, s);
    s = __fmaf_rn(y3, y3, s);
    ss[i] = s;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1)
#pragma unroll
    for (int i = 0; i < 16; ++i) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], o);
  float ss_mine = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss_mine = (lane == i) ? ss[i] : ss_mine;
  if (lane < 16) rinv[16 * warp + lane] = rsqrt_(__fmaf_rn(ss_mine, 1.0f / (float)DV, eps));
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
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t v16[16];
        ld16(tSF + 32 * q + 16 * h, v16);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          *reinterpret_cast<uint4*>(st_sm + dv * ST_STRIDE + 16 * h + 4 * e) =
              make_uint4(v16[4 * e + 0], v16[4 * e + 1], v16[4 * e + 2], v16[4 * e + 3]);
        }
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

// -----------------------------------------------------------------------------
// V15-P4: 1-V-Head/CTA Persistent TMEM-Resident GDN at 2 CTAs/SM (`TF_THOR_V15_GDN_2CTA=1`, -60 to -80 ms!).
//   - Grid: (32, 1, 1) -> 32 CTAs execute in ONE single wave across all 20 Thor SMs (0% idle SMs vs 20% idle @ 16 CTAs!)
//   - Block: 256 threads (8 warps), __launch_bounds__(256, 2) -> 512T/SM (128 regs/thread budget, 0 B spills)
//   - TMEM: 256 cols exact (TS_SF=0..127 persistent FP32 state S, TS_D1=128..255 Group 1 / aliased U_hi, U_lo) -> 2 CTAs/SM
//   - SMEM: 108,544 B (106.00 KiB): 2 * (108,544 + 1,024) = 219,136 B <= 227 KiB (13 KiB headroom!) -> 2 CTAs/SM
//   - Overlapped pipeline: Warps 4..7 compute Chunk c+1 Front (gates + Q/K/V conv) concurrently behind Chain Group 2 + Y-back!
//   - Exact 0.0000 dNLL vs V13/V14 persist (identical FP32 state, identical conv/norm/WY/T/U/back_norm + MXFP8 epilogue).
// -----------------------------------------------------------------------------
namespace tg {
constexpr int V15_THREADS = 256;
constexpr int V15_TMEM_ALLOC = 256;
constexpr int V15_B1 = 0;                  // 32,768 B: [-W ; Q~] (128x128 FP16, 1024B aligned); [0..16K) = V15_PQ during Front
constexpr int V15_PQ = 0;                  // 16,384 B: raw Q conv (64x128 rsw, aliases B1[0..16K) during Front + Phase 3 read)
constexpr int V15_KT = 32768;              // 16,384 B: K~^T (128x64 FP16, 1024B aligned)
constexpr int V15_VT = 49152;              // 16,384 B: V^T (128x64 FP16, 1024B aligned)
constexpr int V15_PM = 65536;              //  8,192 B: P (64x64 FP16, 1024B aligned)
constexpr int V15_TB = 73728;              //  8,192 B: T diag(beta) (64x64 FP16, 1024B aligned)
constexpr int V15_TG = 81920;              //  8,192 B: T diag(beta gam); aliases V15_YB (32x128 rsw readout + state_in load)
constexpr int V15_YB = 81920;              //  8,192 B: 32x128 rsw FP16 readout half-buffer
constexpr int V15_QNORM = V15_TB;          // 16,384 B (TB + TG contiguous!): plain FP16 Q during Phase 3..4a; then A(10K)+M(5K)
constexpr int V15_A = V15_TB;              // 10,240 B: 10 lower-tri 16x16 FP32 m_off2 blocks (during Phase 4b..6a)
constexpr int V15_M = V15_TB + 10240;      //  5,120 B: 5 temp 16x16 FP32 m_off2 blocks (end = 89,088 <= V15_PK = 90,112)
constexpr int V15_PK = 90112;              // 16,384 B: K rows (64x128 rsw); aliases V15_SBUF0 (8K) + V15_SBUF1 (8K) in Group 1
constexpr int V15_SBUF0 = 90112;           //  8,192 B: K=32 FP16 S ping-pong slab 0 (1024B aligned)
constexpr int V15_SBUF1 = 98304;           //  8,192 B: K=32 FP16 S ping-pong slab 1 (1024B aligned)
constexpr int V15_META = 106496;           //  2,048 B:
constexpr int V15_O_CUM = V15_META;        //    256 B (64 f32)
constexpr int V15_O_BET = V15_META + 256;  //    256 B (64 f32)
constexpr int V15_O_BG = V15_META + 512;   //    256 B (64 f32)
constexpr int V15_O_RINV = V15_META + 768; //    128 B (32 f32)
constexpr int V15_O_CARRY = V15_META + 896;//     16 B
constexpr int V15_O_G63 = V15_META + 912;  //     16 B (g63[2]: double-buffered for c & c+1)
constexpr int V15_O_SLOT = V15_META + 928; //     16 B
constexpr int V15_O_BARS = V15_META + 944; //     64 B (5 mbarriers used)
constexpr int V15_SMEM = 108544;           // exact 106.00 KiB

static_assert((V15_B1 & 1023) == 0 && (V15_KT & 1023) == 0 && (V15_VT & 1023) == 0, "V15 tcgen05 SMEM 1024B aligned");
static_assert((V15_PM & 1023) == 0 && (V15_TB & 1023) == 0 && (V15_TG & 1023) == 0, "V15 WY SMEM 1024B aligned");
static_assert((V15_SBUF0 & 1023) == 0 && (V15_SBUF1 & 1023) == 0, "V15 SBUF ping-pong 1024B aligned");
static_assert(V15_M + 5 * 1024 <= V15_PK, "V15 A+M must fit cleanly inside TB+TG without touching PK");
static_assert(2 * (V15_SMEM + 1024) <= 227 * 1024, "two V15 GDN CTAs must fit per Thor SM");
static_assert(V15_TMEM_ALLOC * 2 <= 512, "two V15 GDN CTAs must fit in 512 TMEM cols per SM");

#if TF_TG_TC
// Overlapped 4-warp Front helper (128T, p = 0..127): gates + Hillis-Steele cumsum + Q/K/V 4-tap causal conv
// for single V-head `hv` (K-head `hk = hv >> 1`) at chunk `c_idx`, writing ONLY disjoint (V15_PQ, V15_PK, V15_VT, META).
__device__ __forceinline__ void v15_front_chunk(const __nv_bfloat16* __restrict__ P,
                                                const __nv_bfloat16* __restrict__ cs,
                                                const __nv_bfloat16* __restrict__ cw,
                                                const float* __restrict__ a_log,
                                                const float* __restrict__ dt_bias, unsigned char* sm, int rows,
                                                int c_idx, int hk, int hv, int p) {
  constexpr int NV_ = 32;
  constexpr int C_ = Dim<NV_>::C, PW_ = Dim<NV_>::PW;
  const int r0 = c_idx * CH, n = min(CH, rows - r0);
  const int lane = p & 31;
  auto sm_f = [&](int byte_off) -> float* { return reinterpret_cast<float*>(sm + byte_off); };

  // Phase 1: Single-head gates + Hillis-Steele cumsum (p < 64, bar.sync 3, 64).
  if (p < 64) {
    const float ea = expf(__ldg(a_log + hv));
    const float dtb = __ldg(dt_bias + hv);
    float l0 = 0.0f, b0 = 0.0f;
    if (p < n) {
      const unsigned short* pr =
          reinterpret_cast<const unsigned short*>(P) + (size_t)(r0 + p) * PW_ + C_ + NV_ * DV + hv;
      const uint32_t b_raw = static_cast<uint32_t>(__ldg(pr));
      const uint32_t a_raw = static_cast<uint32_t>(__ldg(pr + NV_));
      l0 = -ea * softplusf_(blo(a_raw) + dtb);
      b0 = blo(bf2_pack(sigmoidf_(blo(b_raw)), 0.0f));
    }
    float c0 = l0;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
      const float u0 = __shfl_up_sync(0xffffffffu, c0, step);
      if (lane >= step) c0 += u0;
    }
    if (p == 31) sm_f(V15_O_CARRY)[0] = c0;
    asm volatile("bar.sync 3, 64;\n" ::: "memory");
    if (p >= 32) c0 += sm_f(V15_O_CARRY)[0];
    sm_f(V15_O_CUM)[p] = c0;
    sm_f(V15_O_BET)[p] = b0;
    sm_f(V15_O_BG)[p] = b0 * fast_expf_(c0);
    if (p == 63) sm_f(V15_O_G63)[c_idx & 1] = expf(c0);
  }

  auto load_conv_pair = [&](int row_abs, int ch) -> uint32_t {
    if (row_abs >= rows) return 0u;
    if (row_abs < 0) return ld_cs_u32(cs + (size_t)(row_abs + TAPS - 1) * C_ + ch);
    return ld_cs_u32(P + (size_t)row_abs * PW_ + ch);
  };

  // Phase 2a: Q & K 4-tap causal conv + SiLU + bf2_pack -> V15_PQ / V15_PK (128T: isk = p>>6, 64 channel pairs x 2 halves).
  {
    const int isk = p >> 6, c_idx2 = p & 63, c2 = 2 * c_idx2;
    const int ch = isk * NK * DK + hk * DK + c2;
    unsigned char* qk_dst = sm + (isk ? V15_PK : V15_PQ);
    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(cw + ch * TAPS));
    const float w00 = blo(w4.x), w01 = bhi(w4.x), w02 = blo(w4.y), w03 = bhi(w4.y);
    const float w10 = blo(w4.z), w11 = bhi(w4.z), w12 = blo(w4.w), w13 = bhi(w4.w);
#pragma unroll 1
    for (int rh = 0; rh < 2; ++rh) {
      const int j0 = 32 * rh;
      if (r0 + j0 >= TAPS - 1 && j0 + 32 <= n) {
        const uint32_t* pr = reinterpret_cast<const uint32_t*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch);
        uint32_t raw[11];
#pragma unroll
        for (int k = 0; k < 11; ++k) raw[k] = ld_cs_u32(pr + (size_t)k * (PW_ / 2));
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
          uint32_t nxt[8];
          if (b < 3) {
#pragma unroll
            for (int j = 0; j < 8; ++j) nxt[j] = ld_cs_u32(pr + (size_t)(3 + 8 * (b + 1) + j) * (PW_ / 2));
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float y0 = conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01,
                                            w02, w03, true);
            const float y1 = conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11,
                                            w12, w13, true);
            *reinterpret_cast<uint32_t*>(qk_dst + rsw(j0 + 8 * b + j, c2)) = bf2_pack(y0, y1);
          }
          if (b < 3) {
            raw[0] = raw[8];
            raw[1] = raw[9];
            raw[2] = raw[10];
#pragma unroll
            for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
          }
        }
      } else if (j0 >= n) {
#pragma unroll
        for (int j = 0; j < 32; ++j) *reinterpret_cast<uint32_t*>(qk_dst + rsw(j0 + j, c2)) = 0u;
      } else {
        uint32_t raw[11];
        raw[0] = (j0 - 3 < n) ? load_conv_pair(r0 + j0 - 3, ch) : 0u;
        raw[1] = (j0 - 2 < n) ? load_conv_pair(r0 + j0 - 2, ch) : 0u;
        raw[2] = (j0 - 1 < n) ? load_conv_pair(r0 + j0 - 1, ch) : 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) raw[3 + j] = (j0 + j < n) ? load_conv_pair(r0 + j0 + j, ch) : 0u;
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
          uint32_t nxt[8];
          if (b < 3) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int at_nxt = j0 + 8 * (b + 1) + j;
              nxt[j] = (at_nxt < n) ? load_conv_pair(r0 + at_nxt, ch) : 0u;
            }
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int at = j0 + 8 * b + j;
            const bool ok = at < n;
            const float y0 =
                conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01, w02, w03, ok);
            const float y1 =
                conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11, w12, w13, ok);
            *reinterpret_cast<uint32_t*>(qk_dst + rsw(at, c2)) = bf2_pack(y0, y1);
          }
          if (b < 3) {
            raw[0] = raw[8];
            raw[1] = raw[9];
            raw[2] = raw[10];
#pragma unroll
            for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
          }
        }
      }
    }
  }

  // Phase 2b: V 4-tap causal conv + SiLU + bf2_pack -> V15_VT (128T: rh = p>>6, 64 channel pairs x 2 16-row blocks).
  {
    const int c_idx2 = p & 63, dv0 = 2 * c_idx2, dv1 = dv0 + 1;
    const int rh = p >> 6;
    const int ch = 2 * NK * DK + hv * DV + dv0;
    unsigned char* dst_vt = sm + V15_VT;
    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(cw + ch * TAPS));
    const float w00 = blo(w4.x), w01 = bhi(w4.x), w02 = blo(w4.y), w03 = bhi(w4.y);
    const float w10 = blo(w4.z), w11 = bhi(w4.z), w12 = blo(w4.w), w13 = bhi(w4.w);
#pragma unroll 1
    for (int rq2 = 0; rq2 < 2; ++rq2) {
      const int j0 = 32 * rh + 16 * rq2;
      if (r0 + j0 >= TAPS - 1 && j0 + 16 <= n) {
        const uint32_t* pr = reinterpret_cast<const uint32_t*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch);
        uint32_t raw[11];
#pragma unroll
        for (int k = 0; k < 11; ++k) raw[k] = ld_cs_u32(pr + (size_t)k * (PW_ / 2));
#pragma unroll 1
        for (int b = 0; b < 2; ++b) {
          uint32_t nxt[8];
          if (b == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) nxt[j] = ld_cs_u32(pr + (size_t)(11 + j) * (PW_ / 2));
          }
          uint32_t out0[4], out1[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int j = 2 * k;
            const float y0a = conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01,
                                             w02, w03, true);
            const float y1a = conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11,
                                             w12, w13, true);
            const float y0b = conv4_silu_f32(blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), blo(raw[j + 4]), w00,
                                             w01, w02, w03, true);
            const float y1b = conv4_silu_f32(bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), bhi(raw[j + 4]), w10,
                                             w11, w12, w13, true);
            const uint32_t bpa = bf2_pack(y0a, y1a);
            const uint32_t bpb = bf2_pack(y0b, y1b);
            out0[k] = h2(blo(bpa), blo(bpb));
            out1[k] = h2(bhi(bpa), bhi(bpb));
          }
          *reinterpret_cast<uint4*>(dst_vt + off(128, dv0, j0 + 8 * b)) = make_uint4(out0[0], out0[1], out0[2], out0[3]);
          *reinterpret_cast<uint4*>(dst_vt + off(128, dv1, j0 + 8 * b)) = make_uint4(out1[0], out1[1], out1[2], out1[3]);
          if (b == 0) {
            raw[0] = raw[8];
            raw[1] = raw[9];
            raw[2] = raw[10];
#pragma unroll
            for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
          }
        }
      } else if (j0 >= n) {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(dst_vt + off(128, dv0, j0)) = z4;
        *reinterpret_cast<uint4*>(dst_vt + off(128, dv1, j0)) = z4;
        *reinterpret_cast<uint4*>(dst_vt + off(128, dv0, j0 + 8)) = z4;
        *reinterpret_cast<uint4*>(dst_vt + off(128, dv1, j0 + 8)) = z4;
      } else {
        uint32_t raw[11];
        raw[0] = (j0 - 3 < n) ? load_conv_pair(r0 + j0 - 3, ch) : 0u;
        raw[1] = (j0 - 2 < n) ? load_conv_pair(r0 + j0 - 2, ch) : 0u;
        raw[2] = (j0 - 1 < n) ? load_conv_pair(r0 + j0 - 1, ch) : 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) raw[3 + j] = (j0 + j < n) ? load_conv_pair(r0 + j0 + j, ch) : 0u;
#pragma unroll 1
        for (int b = 0; b < 2; ++b) {
          uint32_t nxt[8];
          if (b == 0) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int at_nxt = j0 + 8 + j;
              nxt[j] = (at_nxt < n) ? load_conv_pair(r0 + at_nxt, ch) : 0u;
            }
          }
          uint32_t out0[4], out1[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int j = 2 * k;
            const bool oka = (j0 + 8 * b + j) < n;
            const bool okb = (j0 + 8 * b + j + 1) < n;
            const float y0a = conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01,
                                             w02, w03, oka);
            const float y1a = conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11,
                                             w12, w13, oka);
            const float y0b = conv4_silu_f32(blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), blo(raw[j + 4]), w00,
                                             w01, w02, w03, okb);
            const float y1b = conv4_silu_f32(bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), bhi(raw[j + 4]), w10,
                                             w11, w12, w13, okb);
            const uint32_t bpa = bf2_pack(y0a, y1a);
            const uint32_t bpb = bf2_pack(y0b, y1b);
            out0[k] = h2(blo(bpa), blo(bpb));
            out1[k] = h2(bhi(bpa), bhi(bpb));
          }
          *reinterpret_cast<uint4*>(dst_vt + off(128, dv0, j0 + 8 * b)) = make_uint4(out0[0], out0[1], out0[2], out0[3]);
          *reinterpret_cast<uint4*>(dst_vt + off(128, dv1, j0 + 8 * b)) = make_uint4(out1[0], out1[1], out1[2], out1[3]);
          if (b == 0) {
            raw[0] = raw[8];
            raw[1] = raw[9];
            raw[2] = raw[10];
#pragma unroll
            for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
          }
        }
      }
    }
  }
}

// V15 streaming back_norm_32: loads z[q] on-demand per q=0..3 (-12 live regs vs preloaded uint4 z[4] -> 0 B spills!).
template <bool EMIT_MXFP8, int YB_OFF, int RINV_OFF>
__device__ __forceinline__ void back_norm_32_v15(const __nv_bfloat16* __restrict__ P, unsigned char* sm, int r0, int n,
                                                 int row_base, int hv, int dv, const __nv_bfloat16* __restrict__ norm_w,
                                                 __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
                                                 uint8_t* __restrict__ out_mx8_q, uint8_t* __restrict__ out_mx8_sf) {
  constexpr int NV_ = 32;
  constexpr int C_ = Dim<NV_>::C, PW_ = Dim<NV_>::PW, K_OUT = NV_ * DV;
  const unsigned char* yb = sm + YB_OFF;
  const float* rinv = reinterpret_cast<const float*>(sm + RINV_OFF);
  const int g16 = dv & 15, rb = dv >> 4;
  const bool write_xs = (!EMIT_MXFP8) && (xs != nullptr);
  const __nv_bfloat16* z_base = P + (size_t)r0 * PW_ + C_ + hv * DV + 8 * g16;
  const uint4 nw_raw = __ldg(reinterpret_cast<const uint4*>(norm_w + 8 * g16));
  auto gate_f32 = [](float y, float w, float zval) -> float {
    return __fmul_rn(__fmul_rn(y, w), fast_sigmoid_(zval));
  };
#pragma unroll 1
  for (int q = 0; q < 4; ++q) {
    const int j_loc = rb + 8 * q;
    const int j = row_base + j_loc;
    const uint4 zv = (j < n) ? ld_cs_u4(z_base + (size_t)j * PW_) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 y8 = *reinterpret_cast<const uint4*>(yb + rsw(j_loc, 8 * g16));
    const __half2 h0 = *reinterpret_cast<const __half2*>(&y8.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&y8.y);
    const __half2 h2_ = *reinterpret_cast<const __half2*>(&y8.z);
    const __half2 h3 = *reinterpret_cast<const __half2*>(&y8.w);
    const float ri = rinv[j_loc];
    const float t[8] = {
        gate_f32(__low2float(h0), blo(nw_raw.x), blo(zv.x)),
        gate_f32(__high2float(h0), bhi(nw_raw.x), bhi(zv.x)),
        gate_f32(__low2float(h1), blo(nw_raw.y), blo(zv.y)),
        gate_f32(__high2float(h1), bhi(nw_raw.y), bhi(zv.y)),
        gate_f32(__low2float(h2_), blo(nw_raw.z), blo(zv.z)),
        gate_f32(__high2float(h2_), bhi(nw_raw.z), bhi(zv.z)),
        gate_f32(__low2float(h3), blo(nw_raw.w), blo(zv.w)),
        gate_f32(__high2float(h3), bhi(nw_raw.w), bhi(zv.w)),
    };
    if constexpr (EMIT_MXFP8) {
      mxfp8_quant_emit_row_4lane<K_OUT>(t, ri, j < n, (long long)(r0 + j), hv, g16, out_mx8_q, out_mx8_sf);
    } else {
      const uint32_t u0 = bf2_pack(__fmul_rn(t[0], ri), __fmul_rn(t[1], ri));
      const uint32_t u1 = bf2_pack(__fmul_rn(t[2], ri), __fmul_rn(t[3], ri));
      const uint32_t u2 = bf2_pack(__fmul_rn(t[4], ri), __fmul_rn(t[5], ri));
      const uint32_t u3 = bf2_pack(__fmul_rn(t[6], ri), __fmul_rn(t[7], ri));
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
__device__ __forceinline__ void run_v15_2cta(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, uint8_t* __restrict__ out_mx8_q, uint8_t* __restrict__ out_mx8_sf) {
  constexpr int NV_ = 32;
  if (rows <= 0) return;

  extern __shared__ __align__(1024) unsigned char sm[];
  const int hv = blockIdx.x, hk = hv >> 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nc = (rows + CH - 1) / CH;
  auto sm_f = [&](int byte_off) -> float* { return reinterpret_cast<float*>(sm + byte_off); };

  auto bar_u32 = [&](int idx) -> uint32_t { return su32(sm + V15_O_BARS) + (uint32_t)(idx * 8); };
  if (tid == 0) {
    for (int i = 0; i < 5; ++i) bar_init(bar_u32(i), 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(su32(sm + V15_O_SLOT)),
                 "r"(V15_TMEM_ALLOC)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
  }
  tc_before();
  __syncthreads();
  tc_after();

  // Prologue: Warps 0..3 load initial FP32 state S[hv] -> TS_SF (via V15_YB) in 100% overlap with Warps 4..7 Chunk 0 Front!
  if (tid < NCHAIN) {
    const uint32_t tSF_init =
        (*reinterpret_cast<const uint32_t*>(sm + V15_O_SLOT)) + ((uint32_t)(32 * (warp & 3)) << 16) + TS_SF;
    const int dv = tid;
    uint32_t* st_sm = reinterpret_cast<uint32_t*>(sm + V15_YB);
    const int r_sub = dv >> 2, c4 = dv & 3;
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
      st16(tSF_init + 16 * q, v16);
      chain_bar();
    }
    st_wait();
  } else {
    v15_front_chunk(P, cs, cw, a_log, dt_bias, sm, rows, 0, hk, hv, tid - NCHAIN);
  }
  __syncthreads();

  constexpr uint32_t i128 = (1u << 4) | ((128u >> 3) << 17) | ((128u >> 4) << 24);
  constexpr uint32_t i64 = (1u << 4) | ((64u >> 3) << 17) | ((128u >> 4) << 24);
  for (int c = 0; c < nc; ++c) {
    const int pw = warp;

    // ---- All 8 warps (256T): Phase 3 (L2 norm K & Q) ----
    {
      const int jr = 8 * pw + (lane >> 2);
      // 3a: K L2 norm in-place in V15_PK + K~^T -> V15_KT (two #pragma unroll 1 passes -> 0 r[16] register pressure!).
      {
        const uint32_t pk_u = su32(sm + V15_PK), kt_u = su32(sm + V15_KT);
        const float rj = fast_expf_(sm_f(V15_O_CUM)[CH - 1] - sm_f(V15_O_CUM)[jr]);
        float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll 1
        for (int t4 = 0; t4 < 4; ++t4) {
          uint32_t q4[4];
          ldsm4(q4, pk_u + rsw(8 * pw + (lane & 7), 8 * (4 * t4 + (lane >> 3))));
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const float a = blo(q4[m]), b = bhi(q4[m]);
            if (m & 1) {
              ss1 = __fmaf_rn(a, a, ss1);
              ss1 = __fmaf_rn(b, b, ss1);
            } else {
              ss0 = __fmaf_rn(a, a, ss0);
              ss0 = __fmaf_rn(b, b, ss0);
            }
          }
        }
        float ss = __fadd_rn(ss0, ss1);
        ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
        ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
        const float inv = rcp_(sqrt_(ss + 1e-6f));
#pragma unroll 1
        for (int t4 = 0; t4 < 4; ++t4) {
          const int row = 8 * pw + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
          uint32_t q4[4], pl4[4], sc4[4];
          ldsm4(q4, pk_u + rsw(row, ch));
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const float a = blo(q4[m]) * inv, b = bhi(q4[m]) * inv;
            pl4[m] = h2(a, b);
            sc4[m] = h2(a * rj, b * rj);
          }
          stsm4(pk_u + rsw(row, ch), pl4[0], pl4[1], pl4[2], pl4[3]);
          stsm4t(kt_u + off(128, ch + (lane & 7), 8 * pw), sc4[0], sc4[1], sc4[2], sc4[3]);
        }
      }
      // 3b: Q L2 norm from V15_PQ -> plain Q to V15_QNORM immediately, stage only sc[16] across __syncthreads() -> V15_B1!
      {
        const uint32_t pq_u = su32(sm + V15_PQ), qn_u = su32(sm + V15_QNORM), b1_u = su32(sm + V15_B1);
        const float gj = fast_expf_(sm_f(V15_O_CUM)[jr]);
        float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll 1
        for (int t4 = 0; t4 < 4; ++t4) {
          uint32_t q4[4];
          ldsm4(q4, pq_u + rsw(8 * pw + (lane & 7), 8 * (4 * t4 + (lane >> 3))));
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const float a = blo(q4[m]), b = bhi(q4[m]);
            if (m & 1) {
              ss1 = __fmaf_rn(a, a, ss1);
              ss1 = __fmaf_rn(b, b, ss1);
            } else {
              ss0 = __fmaf_rn(a, a, ss0);
              ss0 = __fmaf_rn(b, b, ss0);
            }
          }
        }
        float ss = __fadd_rn(ss0, ss1);
        ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
        ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
        const float inv = rcp_(sqrt_(ss + 1e-6f)) * (1.0f / sqrtf((float)DK));
        uint32_t sc[16];
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
          const int row = 8 * pw + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
          uint32_t q4[4], pl4[4];
          ldsm4(q4, pq_u + rsw(row, ch));
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const float a = blo(q4[m]) * inv, b = bhi(q4[m]) * inv;
            pl4[m] = h2(a, b);
            sc[4 * t4 + m] = h2(a * gj, b * gj);
          }
          stsm4(qn_u + rsw(row, ch), pl4[0], pl4[1], pl4[2], pl4[3]);
        }
        __syncthreads();  // all warps finished reading V15_PQ before writing Q~ into V15_B1
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
          const int row = 8 * pw + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
          stsm4(b1_u + off(128, 64 + row, ch), sc[4 * t4 + 0], sc[4 * t4 + 1], sc[4 * t4 + 2], sc[4 * t4 + 3]);
        }
      }
    }
    __syncthreads();

    // ---- Phase 4a+4b split into Q@K^T -> V15_PM then K@K^T -> V15_A (-24 peak regs, 0 extra barriers, 0 B spills!) ----
    {
      // 4.1: Q@K^T HMMA (reading V15_QNORM & V15_PK) -> P -> V15_PM (disjoint from V15_QNORM & V15_PK).
      const int blk_I = pw & 3, blk_J0 = 2 * (pw >> 2);
      const int j0 = 16 * blk_I, i0 = 16 * blk_J0;
      const bool act0 = blk_J0 <= blk_I;
      const bool act1 = (blk_J0 + 1) <= blk_I;
      const uint32_t kbase = su32(sm + V15_PK);
      const int mi = lane >> 3, mr = lane & 7;
      const int g = lane >> 2, t4 = lane & 3;
      unsigned char* pm_dst = sm + V15_PM;
      if (!act0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int hl = 0; hl < 2; ++hl) {
            const int j = j0 + g + 8 * hl, i = i0 + 8 * nt + 2 * t4;
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j, i)) = 0u;
          }
      } else {
        float acq[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) acq[nt][e] = 0.0f;
        const uint32_t qbase = su32(sm + V15_QNORM);
#pragma unroll 1
        for (int ks = 0; ks < 8; ++ks) {
          uint32_t aq[4], b[4];
          ldsm4(aq, qbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
          ldsm4(b, kbase + rsw(i0 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
          hmma(acq[0], aq, b[0], b[1]);
          hmma(acq[1], aq, b[2], b[3]);
          if (act1) {
            ldsm4(b, kbase + rsw(i0 + 16 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
            hmma(acq[2], aq, b[0], b[1]);
            hmma(acq[3], aq, b[2], b[3]);
          }
        }
        const float* cumh = sm_f(V15_O_CUM);
        const float cj0 = cumh[j0 + g];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j0 + g, i)) = 0u;
          } else {
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            const int j = j0 + g;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj0 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj0 - ci2.y, 0.0f)) : 0.0f;
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j, i)) = h2(rt0 * acq[nt][0], rt1 * acq[nt][1]);
          }
        }
        const float cj1 = cumh[j0 + g + 8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j0 + g + 8, i)) = 0u;
          } else {
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            const int j = j0 + g + 8;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj1 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj1 - ci2.y, 0.0f)) : 0.0f;
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j, i)) = h2(rt0 * acq[nt][2], rt1 * acq[nt][3]);
          }
        }
      }
    }
    __syncthreads();  // all V15_QNORM reads done before V15_A overwrites V15_QNORM

    // 4.2: K@K^T HMMA (reading V15_PK only) -> packed lower-tri A -> V15_A.
    {
      const int blk_I = pw & 3, blk_J0 = 2 * (pw >> 2);
      const bool act0 = blk_J0 <= blk_I;
      if (act0) {
        const int j0 = 16 * blk_I, i0 = 16 * blk_J0;
        const bool act1 = (blk_J0 + 1) <= blk_I;
        const uint32_t kbase = su32(sm + V15_PK);
        const int mi = lane >> 3, mr = lane & 7;
        float ack[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) ack[nt][e] = 0.0f;
#pragma unroll 1
        for (int ks = 0; ks < 8; ++ks) {
          uint32_t ak[4], b[4];
          ldsm4(ak, kbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
          ldsm4(b, kbase + rsw(i0 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
          hmma(ack[0], ak, b[0], b[1]);
          hmma(ack[1], ak, b[2], b[3]);
          if (act1) {
            ldsm4(b, kbase + rsw(i0 + 16 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
            hmma(ack[2], ak, b[0], b[1]);
            hmma(ack[3], ak, b[2], b[3]);
          }
        }
        const int g = lane >> 2, t4 = lane & 3;
        const float* cumh = sm_f(V15_O_CUM);
        const float* beth = sm_f(V15_O_BET);
        float* amh = reinterpret_cast<float*>(sm + V15_A);
        const float cj0 = cumh[j0 + g], bj0 = beth[j0 + g];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          if (nt < 2 || act1) {
            const int i = i0 + 8 * nt + 2 * t4;
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            float* blk_a = amh + tri_blk(blk_I, blk_J0 + (nt >> 1)) * 256;
            const int c_loc = 8 * (nt & 1) + 2 * t4;
            const int j = j0 + g;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj0 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj0 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj0 * rt0 * ack[nt][0] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj0 * rt1 * ack[nt][1] : 0.0f;
            *reinterpret_cast<float2*>(blk_a + m_off2(g, c_loc)) = make_float2(a0, a1);
          }
        }
        const float cj1 = cumh[j0 + g + 8], bj1 = beth[j0 + g + 8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          if (nt < 2 || act1) {
            const int i = i0 + 8 * nt + 2 * t4;
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            float* blk_a = amh + tri_blk(blk_I, blk_J0 + (nt >> 1)) * 256;
            const int c_loc = 8 * (nt & 1) + 2 * t4;
            const int j = j0 + g + 8;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj1 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj1 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj1 * rt0 * ack[nt][2] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj1 * rt1 * ack[nt][3] : 0.0f;
            *reinterpret_cast<float2*>(blk_a + m_off2(g + 8, c_loc)) = make_float2(a0, a1);
          }
        }
      }
    }
    __syncthreads();

    // ---- Phase 5: Single-head T = (I + A)^-1 in V15_A (10 KiB) + V15_M[0..4] (5 KiB) ----
    {
      if (tid < 64) {
        const int I = tid >> 4, ci = tid & 15;
        float* blk = reinterpret_cast<float*>(sm + V15_A) + tri_blk(I, I) * 256;
        float x[16];
#pragma unroll
        for (int l = 0; l < 16; ++l) x[l] = (l == ci) ? 1.0f : 0.0f;
#pragma unroll
        for (int j = 1; j < 16; ++j) {
          float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
          for (int l = 0; l + 3 < j; l += 4) {
            const float4 a4 = *reinterpret_cast<const float4*>(blk + m_off2(j, l));
            s0 = fmaf(a4.x, x[l], s0);
            s1 = fmaf(a4.y, x[l + 1], s1);
            s2 = fmaf(a4.z, x[l + 2], s2);
            s3 = fmaf(a4.w, x[l + 3], s3);
          }
#pragma unroll
          for (int l = j & ~3; l < j; ++l) s0 = fmaf(blk[m_off2(j, l)], x[l], s0);
          const float sum = (s0 + s1) + (s2 + s3);
          if (j > ci) x[j] = -sum;
        }
        asm volatile("bar.sync 3, 64;\n" ::: "memory");
#pragma unroll
        for (int j = 0; j < 16; ++j) blk[m_off2(j, ci)] = x[j];
      }
      __syncthreads();

      // Table-driven Waves 1..3 (1 single inlined matmul instead of 16 -> -40 peak regs, 0 B spills, 100% bit-exact!).
      // Block indices 0..9 = tri_blk(I,J) in V15_A, 10..14 = m_slot(0..4) in V15_M (contiguous at sm + V15_A).
      static constexpr int8_t OPS[3][3][2][6] = {
          // {dst, load_acc, A, B0, B1, neg_sign}
          {
              {{10, 0, 1, 0, -1, 0}, {1, 0, 2, 10, -1, 1}},   // Wave 1, pw 0
              {{11, 0, 4, 2, -1, 0}, {12, 0, 5, 11, -1, 1}},  // Wave 1, pw 1
              {{13, 0, 3, 0, -1, 0}, {14, 0, 6, 0, -1, 0}},   // Wave 1, pw 2
          },
          {
              {{13, 1, 4, 1, -1, 0}, {3, 0, 5, 13, -1, 1}},   // Wave 2, pw 0
              {{14, 1, 7, 1, -1, 0}, {11, 0, 7, 2, -1, 0}},   // Wave 2, pw 1
              {{10, 0, 8, 12, -1, 0}, {-1, 0, 0, 0, -1, 0}},  // Wave 2, pw 2
          },
          {
              {{14, 1, 8, 3, -1, 0}, {6, 0, 9, 14, -1, 1}},   // Wave 3, pw 0
              {{7, 0, 9, 11, 10, 1}, {-1, 0, 0, 0, -1, 0}},   // Wave 3, pw 1
              {{12, 0, 8, 5, -1, 0}, {13, 0, 9, 12, -1, 1}},  // Wave 3, pw 2
          },
      };
      float* const base_am = reinterpret_cast<float*>(sm + V15_A);
      const int g5 = lane >> 2, t4_5 = lane & 3;
#pragma unroll 1
      for (int wave = 0; wave < 3; ++wave) {
        if (pw < 3) {
#pragma unroll 1
          for (int op = 0; op < 2; ++op) {
            const int dst_i = OPS[wave][pw][op][0];
            if (dst_i < 0) continue;
            const int load_acc = OPS[wave][pw][op][1];
            const float* const A_p = base_am + OPS[wave][pw][op][2] * 256;
            const float* const B0_p = base_am + OPS[wave][pw][op][3] * 256;
            const int b1_i = OPS[wave][pw][op][4];
            const float* const B1_p = (b1_i >= 0) ? (base_am + b1_i * 256) : nullptr;
            const float sign = OPS[wave][pw][op][5] ? -1.0f : 1.0f;
            float* const D_p = base_am + dst_i * 256;
            float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            if (load_acc) load16x16_m2(acc, D_p, lane);
#pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
              const int k0 = 8 * ks;
              const float af0 = A_p[m_off2(g5, k0 + t4_5)];
              const float af1 = A_p[m_off2(g5 + 8, k0 + t4_5)];
              const float af2 = A_p[m_off2(g5, k0 + t4_5 + 4)];
              const float af3 = A_p[m_off2(g5 + 8, k0 + t4_5 + 4)];
              if constexpr (TF32_1TERM) {
                const uint32_t a0 = to_tf32(af0), a1 = to_tf32(af1), a2 = to_tf32(af2), a3 = to_tf32(af3);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                  const int n0 = 8 * nt;
                  const int o0 = m_off2(k0 + t4_5, n0 + g5), o1 = m_off2(k0 + t4_5 + 4, n0 + g5);
                  const float bv0 = (B1_p != nullptr) ? (B0_p[o0] + B1_p[o0]) : B0_p[o0];
                  const float bv1 = (B1_p != nullptr) ? (B0_p[o1] + B1_p[o1]) : B0_p[o1];
                  mma_tf32(acc[nt], a0, a1, a2, a3, to_tf32(bv0), to_tf32(bv1));
                }
              } else {
                uint32_t ah[4], al[4];
                split_tf32(af0, ah[0], al[0]);
                split_tf32(af1, ah[1], al[1]);
                split_tf32(af2, ah[2], al[2]);
                split_tf32(af3, ah[3], al[3]);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                  const int n0 = 8 * nt;
                  const int o0 = m_off2(k0 + t4_5, n0 + g5), o1 = m_off2(k0 + t4_5 + 4, n0 + g5);
                  const float bv0 = (B1_p != nullptr) ? (B0_p[o0] + B1_p[o0]) : B0_p[o0];
                  const float bv1 = (B1_p != nullptr) ? (B0_p[o1] + B1_p[o1]) : B0_p[o1];
                  uint32_t bh0, bl0, bh1, bl1;
                  split_tf32(bv0, bh0, bl0);
                  split_tf32(bv1, bh1, bl1);
                  mma_tf32(acc[nt], ah[0], ah[1], ah[2], ah[3], bh0, bh1);
                  mma_tf32(acc[nt], ah[0], ah[1], ah[2], ah[3], bl0, bl1);
                  mma_tf32(acc[nt], al[0], al[1], al[2], al[3], bh0, bh1);
                }
              }
            }
            store16x16_m2(D_p, acc, sign, lane);
            __syncwarp();
          }
          if (wave == 1 && pw == 0) copy_m2(base_am + 4 * 256, base_am + 12 * 256, lane);
        }
        __syncthreads();
      }
      if (pw == 2) copy_m2(base_am + 8 * 256, base_am + 13 * 256, lane);
      __syncthreads();
    }

    // ---- Phase 6a: Emit TB -> V15_TB & TG -> V15_TG (stage 16 regs across __syncthreads so V15_A isn't clobbered) ----
    {
      const float* am = reinterpret_cast<const float*>(sm + V15_A);
      const float* beth = sm_f(V15_O_BET);
      const float* bgh = sm_f(V15_O_BG);
      const int I = pw >> 1, r_in = ((pw & 1) << 3) + (lane >> 2), i_sub = 2 * (lane & 3);
      const uint32_t lane_off_b = (uint32_t)(pw * 128 + lane * 4);
      uint32_t tb_r[8], tg_r[8];
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        uint32_t tb_u32 = 0u, tg_u32 = 0u;
        if (kb <= pw) {
          const int J = kb >> 1, c_in = ((kb & 1) << 3) + i_sub, i = 8 * kb + i_sub;
          const float* blk = am + tri_blk(I, J) * 256;
          const float2 tv = *reinterpret_cast<const float2*>(blk + m_off2(r_in, c_in));
          const float2 b2 = *reinterpret_cast<const float2*>(beth + i);
          const float2 bg2 = *reinterpret_cast<const float2*>(bgh + i);
          tb_u32 = h2(tv.x * b2.x, tv.y * b2.y);
          tg_u32 = h2(tv.x * bg2.x, tv.y * bg2.y);
        }
        tb_r[kb] = tb_u32;
        tg_r[kb] = tg_u32;
      }
      __syncthreads();  // all warps finished reading V15_A before overwriting V15_TB & V15_TG
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t dst_off = (uint32_t)(kb * 1024) + lane_off_b;
        *reinterpret_cast<uint32_t*>(sm + V15_TB + dst_off) = tb_r[kb];
        *reinterpret_cast<uint32_t*>(sm + V15_TG + dst_off) = tg_r[kb];
      }
    }
    __syncthreads();

    // ---- Phase 6b: Lower-tri W = TG @ K -> -W in V15_B1[0:64] (two 32-col halves: w[4][4] = -16 regs -> 0 B spills!) ----
    {
      const int j0 = 16 * (pw & 3);
      const int dk_base = 64 * (pw >> 2);
      const uint32_t tbase = su32(sm + V15_TG), kbase = su32(sm + V15_PK);
      const int mi = lane >> 3, mr = lane & 7;
      const int ks_max = (pw & 3) + 1;
      const int g = lane >> 2, t4 = lane & 3;
#pragma unroll 1
      for (int nh = 0; nh < 2; ++nh) {
        const int dk0 = dk_base + 32 * nh;
        float w[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) w[nt][e] = 0.0f;
#pragma unroll 1
        for (int ks = 0; ks < ks_max; ++ks) {
          uint32_t a[4];
          ldsm4(a, tbase + off(64, j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t b[4];
            ldsm4t(b, kbase + rsw(16 * ks + (mi & 1) * 8 + mr, dk0 + 16 * np + (mi >> 1) * 8));
            hmma(w[2 * np], a, b[0], b[1]);
            hmma(w[2 * np + 1], a, b[2], b[3]);
          }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int j = j0 + g + 8 * h, dk = dk0 + 8 * nt + 2 * t4;
            *reinterpret_cast<uint32_t*>(sm + V15_B1 + off(128, j, dk)) = h2(-w[nt][2 * h], -w[nt][2 * h + 1]);
          }
      }
    }
    proxy_fence();
    __syncthreads();

    // ---- Split: Warps 0..3 run Chain (Group 1 -> U-pass -> Group 2 -> Y-back) while Warps 4..7 run Chunk c+1 Front! ----
    if (tid < NCHAIN) {
      const int dv = tid;
      const float gl = sm_f(V15_O_G63)[c & 1];
      const uint32_t par = (uint32_t)c & 1u;
      auto get_tb = [&]() -> uint32_t { return *reinterpret_cast<const uint32_t*>(sm + V15_O_SLOT); };
      auto get_tSF = [&]() -> uint32_t { return get_tb() + ((uint32_t)(32 * (warp & 3)) << 16) + TS_SF; };
      auto get_tD1 = [&]() -> uint32_t { return get_tb() + ((uint32_t)(32 * (warp & 3)) << 16) + TS_D1; };

      // Group 1: K=32 ping-pong via V15_SBUF0 / V15_SBUF1 (aliases idle V15_PK) + 4x VT @ TB!
      tc_after();
#pragma unroll 1
      for (int q = 0; q < 4; ++q) {
        if (q == 2) bar_wait(bar_u32(0), par);
        if (q == 3) bar_wait(bar_u32(1), par);
        unsigned char* sbuf = sm + ((q & 1) ? V15_SBUF1 : V15_SBUF0);
        const uint32_t tSF_q = get_tSF() + 32 * q;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t v16[16], hi8[8];
          ld16(tSF_q + 16 * h, v16);
#pragma unroll
          for (int m = 0; m < 8; ++m) hi8[m] = h2(__uint_as_float(v16[2 * m]), __uint_as_float(v16[2 * m + 1]));
#pragma unroll
          for (int e = 0; e < 16; ++e) v16[e] = __float_as_uint(__uint_as_float(v16[e]) * gl);
          st16(tSF_q + 16 * h, v16);
          *reinterpret_cast<uint4*>(sbuf + off(128, dv, 16 * h + 0)) = make_uint4(hi8[0], hi8[1], hi8[2], hi8[3]);
          *reinterpret_cast<uint4*>(sbuf + off(128, dv, 16 * h + 8)) = make_uint4(hi8[4], hi8[5], hi8[6], hi8[7]);
        }
        proxy_fence();
        chain_bar();
        if (warp == 0) {
          tc_after();
          const uint32_t tb0 = get_tb(), b1 = su32(sm + V15_B1), sb = su32(sbuf);
          mma_s(tb0 + TS_D1, kdesc(sb, 128, 0), kdesc(b1, 128, 2 * q + 0), i128, (q > 0) ? 1u : 0u);
          mma_s(tb0 + TS_D1, kdesc(sb, 128, 1), kdesc(b1, 128, 2 * q + 1), i128, 1u);
          if (q == 0) commit_e(bar_u32(0));
          if (q == 1) commit_e(bar_u32(1));
          if (q == 3) {
            const uint32_t vt = su32(sm + V15_VT), tbm = su32(sm + V15_TB);
#pragma unroll
            for (int k = 0; k < 4; ++k) mma_s(tb0 + TS_D1, kdesc(vt, 128, k), kdesc(tbm, 64, k), i64, 1u);
            commit_e(bar_u32(2));
          }
        }
      }
      st_wait();
      bar_wait(bar_u32(2), par);
      tc_after();
      // Release V15_B1, V15_VT, V15_PK (SBUF0/1), CUM/BET/BG so Warps 4..7 immediately prefetch Chunk c+1 Front!
      if (dv == 0) bar_arrive(bar_u32(4));

      // U-pass: read BOTH halves of TS_D1[0:64] before writing aliased U_hi (0..31) & U_lo (32..63)!
      {
        const uint32_t tD1 = get_tD1();
        if constexpr (FAST_U) {
          uint32_t hi[16];
          {
            uint32_t v16[16];
            ld16(tD1 + 0, v16);
#pragma unroll
            for (int m = 0; m < 8; ++m) hi[m] = h2(__uint_as_float(v16[2 * m]), __uint_as_float(v16[2 * m + 1]));
            ld16(tD1 + 16, v16);
#pragma unroll
            for (int m = 0; m < 8; ++m) hi[8 + m] = h2(__uint_as_float(v16[2 * m]), __uint_as_float(v16[2 * m + 1]));
          }
          st16(tD1, hi);
          {
            uint32_t v16[16];
            ld16(tD1 + 32, v16);
#pragma unroll
            for (int m = 0; m < 8; ++m) hi[m] = h2(__uint_as_float(v16[2 * m]), __uint_as_float(v16[2 * m + 1]));
            ld16(tD1 + 48, v16);
#pragma unroll
            for (int m = 0; m < 8; ++m) hi[8 + m] = h2(__uint_as_float(v16[2 * m]), __uint_as_float(v16[2 * m + 1]));
          }
          st16(tD1 + 16, hi);
        } else {
          uint32_t hi[16], lo[16];
          {
            uint32_t v16[16];
            ld16(tD1 + 0, v16);
#pragma unroll
            for (int m = 0; m < 8; ++m) split2(__uint_as_float(v16[2 * m]), __uint_as_float(v16[2 * m + 1]), hi[m], lo[m]);
            ld16(tD1 + 16, v16);
#pragma unroll
            for (int m = 0; m < 8; ++m)
              split2(__uint_as_float(v16[2 * m]), __uint_as_float(v16[2 * m + 1]), hi[8 + m], lo[8 + m]);
          }
          st16(tD1, hi);
          {
            uint32_t v16[16];
            ld16(tD1 + 32, v16);
            st16(tD1 + 32, lo);
#pragma unroll
            for (int m = 0; m < 8; ++m) split2(__uint_as_float(v16[2 * m]), __uint_as_float(v16[2 * m + 1]), hi[m], lo[m]);
            ld16(tD1 + 48, v16);
#pragma unroll
            for (int m = 0; m < 8; ++m)
              split2(__uint_as_float(v16[2 * m]), __uint_as_float(v16[2 * m + 1]), hi[8 + m], lo[8 + m]);
            st16(tD1 + 16, hi);
            st16(tD1 + 48, lo);
          }
        }
      }
      st_wait();
      tc_before();
      chain_bar();

      // Group 2: D1[64:128] += U^T P^T, TS_SF += U^T K~.
      if (warp == 0) {
        tc_after();
        const uint32_t tb0 = get_tb(), pm = su32(sm + V15_PM), kt = su32(sm + V15_KT);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mma_t(tb0 + TS_D1 + 64, tb0 + TS_D1 + 8 * k, kdesc(pm, 64, k), i64, 1u);
          if constexpr (!FAST_U) mma_t(tb0 + TS_D1 + 64, tb0 + TS_D1 + 32 + 8 * k, kdesc(pm, 64, k), i64, 1u);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mma_t(tb0 + TS_SF, tb0 + TS_D1 + 8 * k, kdesc(kt, 128, k), i128, 1u);
          if constexpr (!FAST_U) mma_t(tb0 + TS_SF, tb0 + TS_D1 + 32 + 8 * k, kdesc(kt, 128, k), i128, 1u);
        }
        commit_e(bar_u32(3));
      }
      bar_wait(bar_u32(3), par);
      tc_after();

      // Rolled 2-half Y-readout + back_rinv_32 + back_norm_32_v15 using 8 KiB bank-free V15_YB (aliases V15_TG).
      const int r0 = c * CH, n = min(CH, rows - r0);
      const int n_halves = (n > 32) ? 2 : 1;
#pragma unroll 1
      for (int half = 0; half < n_halves; ++half) {
        if (half == 1) chain_bar();
        {
          const uint32_t tD1_h = get_tD1() + 64 + 32 * half;
          unsigned char* yb = sm + V15_YB;
          const int col_even = dv & ~1;
          const int row_off = (dv & 1) ? 4 : 0;
          const uint32_t perm_sel = (dv & 1) ? 0x3276u : 0x5410u;
#pragma unroll
          for (int g2h = 0; g2h < 2; ++g2h) {
            uint32_t v16[16];
            ld16(tD1_h + 16 * g2h, v16);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              unsigned char* yb_t = yb + rsw(t + row_off, col_even);
#pragma unroll
              for (int gl2 = 0; gl2 < 2; ++gl2) {
                const int e0 = (gl2 << 3) + t;
                const uint32_t p = h2(__uint_as_float(v16[e0]), __uint_as_float(v16[e0 + 4]));
                const uint32_t qv = __shfl_xor_sync(0xffffffffu, p, 1);
                *reinterpret_cast<uint32_t*>(yb_t + ((2 * g2h + gl2) << 11)) = __byte_perm(p, qv, perm_sel);
              }
            }
          }
        }
        chain_bar();
        back_rinv_32<V15_YB, V15_O_RINV>(sm, eps, warp, dv & 31);
        chain_bar();
        back_norm_32_v15<EMIT_MXFP8, V15_YB, V15_O_RINV>(P, sm, r0, n, 32 * half, hv, dv, norm_w, out, xs, out_mx8_q,
                                                         out_mx8_sf);
      }
    } else {
      if (c + 1 < nc) {
        bar_wait(bar_u32(4), (uint32_t)c & 1u);
        v15_front_chunk(P, cs, cw, a_log, dt_bias, sm, rows, c + 1, hk, hv, tid - NCHAIN);
      }
    }
    __syncthreads();
  }

  // Fill 128-row aligned MXFP8 scale padding rows [rows, (rows+127)&~127) with 127 (2^0).
  if constexpr (EMIT_MXFP8) {
    if (tid < NCHAIN) {
      const int rp = (rows + 127) & ~127;
      constexpr int CP_MX8 = (NV_ * DV) >> 5;  // 128
      for (int row = rows + tid; row < rp; row += NCHAIN) {
        st_cs_u32(out_mx8_sf + sf_swizzle_128x4(row, hv * 4, CP_MX8), 0x7F7F7F7Fu);
      }
    }
  }

  // Write final FP32 state S[hv] ONCE via coalesced SMEM-staged transpose reusing dead V15_B1 (32 KiB)!
  tc_before();
  __syncthreads();
  if (tid < NCHAIN) {
    tc_after();
    const uint32_t tSF =
        (*reinterpret_cast<const uint32_t*>(sm + V15_O_SLOT)) + ((uint32_t)(32 * (warp & 3)) << 16) + TS_SF;
    const int dv = tid;
    constexpr int ST_STRIDE = 36;  // 128 x 36 u32 = 18,432 B <= 32 KiB (V15_B1), 0 bank conflicts
    uint32_t* st_sm = reinterpret_cast<uint32_t*>(sm + V15_B1);
    const int r_sub = dv >> 3, c8 = dv & 7;
    float* dst_base = state_out + (size_t)hv * DV * DK;
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t v16[16];
        ld16(tSF + 32 * q + 16 * h, v16);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          *reinterpret_cast<uint4*>(st_sm + dv * ST_STRIDE + 16 * h + 4 * e) =
              make_uint4(v16[4 * e + 0], v16[4 * e + 1], v16[4 * e + 2], v16[4 * e + 3]);
        }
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
  tc_before();
  __syncthreads();
  if (warp == 0) {
    tc_after();
    const uint32_t tb = *reinterpret_cast<const uint32_t*>(sm + V15_O_SLOT);
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(tb), "r"(V15_TMEM_ALLOC) : "memory");
  }
}
#endif
}  // namespace tg

// V15-P4 32-CTA 2-CTA/SM Persistent GDN entries (grid=(32,1,1), block=256, smem=108544, carveout=100; same ABI as v13_persist).
extern "C" __global__ void __launch_bounds__(tg::V15_THREADS, 2) tf_thor_gdn_v15_2cta(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs) {
#if TF_TG_TC
  tg::run_v15_2cta<false, false, false>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, out, xs,
                                        nullptr, nullptr);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::V15_THREADS, 2) tf_thor_gdn_v15_2cta_fastu(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs) {
#if TF_TG_TC
  tg::run_v15_2cta<true, false, false>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, out, xs,
                                       nullptr, nullptr);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::V15_THREADS, 2) tf_thor_gdn_v15_2cta_fasttu(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs) {
#if TF_TG_TC
  tg::run_v15_2cta<true, true, false>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, out, xs,
                                      nullptr, nullptr);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::V15_THREADS, 2) tf_thor_gdn_v15_2cta_mx8(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf) {
#if TF_TG_TC
  tg::run_v15_2cta<false, false, true>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, nullptr,
                                       nullptr, out_mx8_q, out_mx8_sf);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::V15_THREADS, 2) tf_thor_gdn_v15_2cta_mx8_fastu(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf) {
#if TF_TG_TC
  tg::run_v15_2cta<true, false, true>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, nullptr,
                                      nullptr, out_mx8_q, out_mx8_sf);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::V15_THREADS, 2) tf_thor_gdn_v15_2cta_mx8_fasttu(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf) {
#if TF_TG_TC
  tg::run_v15_2cta<true, true, true>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, nullptr,
                                     nullptr, out_mx8_q, out_mx8_sf);
#else
  __trap();
#endif
}


// -----------------------------------------------------------------------------
// Thor V17 Worker C — GDN Wall Breakthrough Kernels:
//   1. `back_rinv_32_v17`: 16-lane uint4 LDS.128 (0 bank conflicts, 40 -> 16 SHFL.BFLY!).
//   2. `tf_thor_gdn_v17_persist_*`: Interleaved dual-head (kills 29.8K empty1+full0 stalls)
//      + bank-free conv_v & T-diag (kills 2.62M excessive SMEM wavefronts) + optional DISCARD_P.
//   3. `tf_thor_gdn_v17_strip_prep_tf1_discardp` (80/128 CTAs = 4 CTAs/SM x 20/20 SMs)
//      + `tf_thor_gdn_v17_strip_scan_mx8[_discardp]` (32 CTAs = 2 CTAs/SM x 20/20 SMs,
//      S_FP16 + FAST_U + direct MXFP8 + `discard.global.L2` on strip_buf & optional P!).
// -----------------------------------------------------------------------------
namespace tg {
#if TF_TG_TC

template <int YB_OFF = V13_PYB, int RINV_OFF = V13_O_RINV>
__device__ __forceinline__ void back_rinv_32_v17(unsigned char* sm, float eps, int warp, int lane) {
  const unsigned char* yb = sm + YB_OFF;
  float* rinv = reinterpret_cast<float*>(sm + RINV_OFF);
  const int sub_r = lane >> 4;
  const int c16 = (lane & 15) ^ (sub_r << 2);
  float ss[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int j = 8 * warp + 2 * p + sub_r;
    const uint4 y8 = *reinterpret_cast<const uint4*>(yb + rsw(j, 8 * c16));
    const __half2 h0 = *reinterpret_cast<const __half2*>(&y8.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&y8.y);
    const __half2 h2_ = *reinterpret_cast<const __half2*>(&y8.z);
    const __half2 h3 = *reinterpret_cast<const __half2*>(&y8.w);
    float s0 = __fmul_rn(__low2float(h0), __low2float(h0));
    float s1 = __fmul_rn(__high2float(h0), __high2float(h0));
    s0 = __fmaf_rn(__low2float(h1), __low2float(h1), s0);
    s1 = __fmaf_rn(__high2float(h1), __high2float(h1), s1);
    s0 = __fmaf_rn(__low2float(h2_), __low2float(h2_), s0);
    s1 = __fmaf_rn(__high2float(h2_), __high2float(h2_), s1);
    s0 = __fmaf_rn(__low2float(h3), __low2float(h3), s0);
    s1 = __fmaf_rn(__high2float(h3), __high2float(h3), s1);
    ss[p] = __fadd_rn(s0, s1);
  }
#pragma unroll
  for (int o = 8; o; o >>= 1) {
#pragma unroll
    for (int p = 0; p < 4; ++p) ss[p] += __shfl_xor_sync(0xffffffffu, ss[p], o);
  }
  const int l16 = lane & 15;
  float ss_mine = 0.0f;
#pragma unroll
  for (int p = 0; p < 4; ++p) ss_mine = (l16 == p) ? ss[p] : ss_mine;
  if (l16 < 4) rinv[8 * warp + 2 * l16 + sub_r] = rsqrt_(__fmaf_rn(ss_mine, 1.0f / (float)DV, eps));
}

template <bool DISCARD_P, int V19_GROUPS = 0>
__device__ __forceinline__ void back_z_half_v17(const __nv_bfloat16* __restrict__ P, int r0, int n, int row_base,
                                                int hv, int dv, uint4 (&z)[4], bool p_aligned128) {
  constexpr int NV_ = 32;
  constexpr int C_ = (V19_GROUPS == 2) ? V19_G2_CG : ((V19_GROUPS == 4) ? V19_G4_CG : Dim<NV_>::C);
  constexpr int PW_ = (V19_GROUPS == 2) ? V19_G2_PW : ((V19_GROUPS == 4) ? V19_G4_PW : Dim<NV_>::PW);
  const int g16 = dv & 15, rb = dv >> 4;
  const __nv_bfloat16* base = P + (size_t)r0 * PW_ + C_ + hv * DV + 8 * g16;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int j = row_base + rb + 8 * q;
    z[q] = (j < n) ? ld_cs_u4(base + (size_t)j * PW_) : make_uint4(0u, 0u, 0u, 0u);
  }
  if constexpr (DISCARD_P) {
    chain_bar();
    if (p_aligned128 && dv < 64) {
      const int j_loc = dv & 31, line_z = dv >> 5;
      if (row_base + j_loc < n) {
        v17c_l2_discard_128(P + (size_t)(r0 + row_base + j_loc) * PW_ + C_ + hv * DV + line_z * 64);
      }
    }
  }
}

template <bool FAST_U, bool TF32_1TERM, bool EMIT_MXFP8, bool DISCARD_P>
__device__ __forceinline__ void run_v17_persist(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, uint8_t* __restrict__ out_mx8_q, uint8_t* __restrict__ out_mx8_sf,
    int out_row_off = 0, int pad_total_rows = -1) {
  constexpr int NV_ = 32;
  constexpr int EPI0 = V13_CHAIN_WARP0;
  if (rows <= 0) return;

  extern __shared__ __align__(1024) unsigned char sm[];
  const int hk = blockIdx.x, hv0 = 2 * hk, hv1 = hv0 + 1;
  const int tid = threadIdx.x, warp = tid >> 5;
  const int nc = (rows + CH - 1) / CH;
  const bool p_aligned128 = DISCARD_P && ((reinterpret_cast<uintptr_t>(P) & 127u) == 0u);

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
    const int p = tid - NCHAIN;
    const float ea0 = expf(a_log[hv0]), ea1 = expf(a_log[hv1]);
    const float dtb0 = dt_bias[hv0], dtb1 = dt_bias[hv1];
    for (int c = 0; c < nc; ++c) {
      prep_v17_chunk<TF32_1TERM, DISCARD_P>(P, cs, cw, sm, rows, c, hk, p, ea0, ea1, dtb0, dtb1, full0, empty0);
    }
  } else {
    const int dv = tid;
    const uint32_t lane_off = (uint32_t)(32 * (warp - EPI0)) << 16;
    const uint32_t tD1 = tb + lane_off + TP_D1;
    const uint32_t tS16 = tb + lane_off + TP_S16;
    const uint32_t tUHI = tb + lane_off + TP_UHI;
    const uint32_t tULO = tb + lane_off + TP_ULO;
    const float* g63 = reinterpret_cast<const float*>(sm + V13_O_G63);

    float nw[8];
    {
      const uint4 nw_raw = __ldg(reinterpret_cast<const uint4*>(norm_w + 8 * (dv & 15)));
      nw[0] = blo(nw_raw.x); nw[1] = bhi(nw_raw.x);
      nw[2] = blo(nw_raw.y); nw[3] = bhi(nw_raw.y);
      nw[4] = blo(nw_raw.z); nw[5] = bhi(nw_raw.z);
      nw[6] = blo(nw_raw.w); nw[7] = bhi(nw_raw.w);
    }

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
            v16[4 * e + 0] = f4.x; v16[4 * e + 1] = f4.y; v16[4 * e + 2] = f4.z; v16[4 * e + 3] = f4.w;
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

        uint4 z_lo[4];
        back_z_half_v17<DISCARD_P>(P, r0, n, 0, hv, dv, z_lo, p_aligned128);

        bar_wait(full0 + 8 * hd, (uint32_t)c & 1u);
        tc_after();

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

        {
          uint32_t v[32], hi[16], lo[16];
#pragma unroll 1
          for (int q = 0; q < 2; ++q) {
            ld32(tD1 + 32 * q, v);
            if constexpr (FAST_U) {
#pragma unroll
              for (int m = 0; m < 16; ++m) hi[m] = h2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]));
              st16(tUHI + 16 * q, hi);
            } else {
#pragma unroll
              for (int m = 0; m < 16; ++m) split2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]), hi[m], lo[m]);
              st16(tUHI + 16 * q, hi);
              st16(tULO + 16 * q, lo);
            }
          }
          st_wait();
        }
        tc_before();
        chain_bar();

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

        uint4 z_nxt[4];
        const int n_halves = (n > 32) ? 2 : 1;
#pragma unroll 1
        for (int half = 0; half < n_halves; ++half) {
          if (half == 1) chain_bar();
          {
            uint32_t v[32];
            ld32(tD1 + 64 + 32 * half, v);
            unsigned char* yb = sm + V13_PYB;
            const int col_even = dv & ~1;
            const int row_off = (dv & 1) ? 4 : 0;
            const uint32_t perm_sel = (dv & 1) ? 0x3276u : 0x5410u;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
              unsigned char* yb_t = yb + rsw(t + row_off, col_even);
#pragma unroll
              for (int g = 0; g < 4; ++g) {
                const int e0 = (g << 3) + t;
                const uint32_t p_h = h2(__uint_as_float(v[e0]), __uint_as_float(v[e0 + 4]));
                const uint32_t q_h = __shfl_xor_sync(0xffffffffu, p_h, 1);
                *reinterpret_cast<uint32_t*>(yb_t + (g << 11)) = __byte_perm(p_h, q_h, perm_sel);
              }
            }
          }
          if (half == 0 && n_halves == 2) back_z_half_v17<DISCARD_P>(P, r0, n, 32, hv, dv, z_nxt, p_aligned128);
          chain_bar();
          back_rinv_32<V13_PYB, V13_O_RINV>(sm, eps, warp, dv & 31);
          chain_bar();
          back_norm_32<EMIT_MXFP8, V13_PYB, V13_O_RINV>(sm, out_row_off + r0, n, 32 * half, hv, dv, nw, z_lo, out, xs,
                                                        out_mx8_q, out_mx8_sf);
          if (half == 0 && n_halves == 2) {
#pragma unroll
            for (int q = 0; q < 4; ++q) z_lo[q] = z_nxt[q];
          }
        }
      }
    }

    if constexpr (EMIT_MXFP8) {
      const int eff_total = (pad_total_rows >= 0) ? pad_total_rows : rows;
      if (eff_total > 0) {
        const int rp = (eff_total + 127) & ~127;
        constexpr int CP_MX8 = (NV_ * DV) >> 5;
        for (int row = eff_total + dv; row < rp; row += NCHAIN) {
          st_cs_u32(out_mx8_sf + sf_swizzle_128x4(row, hv0 * 4, CP_MX8), 0x7F7F7F7Fu);
          st_cs_u32(out_mx8_sf + sf_swizzle_128x4(row, hv1 * 4, CP_MX8), 0x7F7F7F7Fu);
        }
      }
    }
  }

  tc_before();
  __syncthreads();
  if (tid < NCHAIN) {
    tc_after();
    const int dv = tid;
    const uint32_t lane_off = (uint32_t)(32 * (warp - EPI0)) << 16;
    constexpr int ST_STRIDE = 36;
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

template <bool EMIT_MXFP8, bool DISCARD_P>
__device__ __forceinline__ void tc_scan_strip_v17_body(
    const __nv_bfloat16* __restrict__ P, const float* state_in, float* state_out, int rows, int strip_c0,
    int strip_chunks, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, uint8_t* __restrict__ out_mx8_q, uint8_t* __restrict__ out_mx8_sf,
    const unsigned char* __restrict__ strip_buf, const float* __restrict__ strip_g63,
    int out_row_off = 0, int pad_total_rows = -1) {
  constexpr int NV_ = 32;
  constexpr int PW_ = Dim<NV_>::PW;
  if (rows <= 0 || strip_chunks <= 0) return;

  extern __shared__ __align__(1024) unsigned char sm[];
  const int hv = blockIdx.x, dv = threadIdx.x, warp = dv >> 5;
  const uint64_t pol_last = l2_policy_evict_last();
  const uint64_t pol_first = l2_policy_evict_first();
  const bool p_aligned128 = DISCARD_P && ((reinterpret_cast<uintptr_t>(P) & 127u) == 0u);
  const bool sb_aligned128 = ((reinterpret_cast<uintptr_t>(strip_buf) & 127u) == 0u);

  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + S2_META);
  const uint32_t bar_g1_in = su32(&bars[0]), bar_g2_in = su32(&bars[1]);
  const uint32_t g1_lo = su32(&bars[3]), g2 = su32(&bars[4]);
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + S2_META + 40);
  float* g63_sm = reinterpret_cast<float*>(sm + S2_META + 48);

  if (dv == 0) {
    bar_init(bar_g1_in, 1);
    bar_init(bar_g2_in, 1);
    bar_init(g1_lo, 1);
    bar_init(g2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;\n" ::"r"(su32(slot)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
  }
  if (dv < strip_chunks) g63_sm[dv] = __ldg(strip_g63 + (size_t)hv * strip_chunks + dv);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = *slot;
  const uint32_t lane_off = (uint32_t)(32 * warp) << 16;
  const uint32_t tSF = tb + lane_off + TS_SF;
  const uint32_t tD1 = tb + lane_off + TS_D1;
  const uint32_t tUHI = tD1;

  if (dv == 0) {
    const unsigned char* slot0 = strip_buf + (size_t)hv * strip_chunks * S_SLOT_BYTES;
    proxy_fence();
    bar_expect(bar_g1_in, S_G1_BYTES);
    bulk_g2s_hint(su32(sm + S2_B1), slot0, S_G1_BYTES, bar_g1_in, pol_first);
  }

  float nw[8];
  {
    const uint4 nw_raw = __ldg(reinterpret_cast<const uint4*>(norm_w + 8 * (dv & 15)));
    nw[0] = blo(nw_raw.x); nw[1] = bhi(nw_raw.x);
    nw[2] = blo(nw_raw.y); nw[3] = bhi(nw_raw.y);
    nw[4] = blo(nw_raw.z); nw[5] = bhi(nw_raw.z);
    nw[6] = blo(nw_raw.w); nw[7] = bhi(nw_raw.w);
  }
  {
    constexpr int ST_STRIDE = 36;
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
        v[4 * e + 0] = f4.x; v[4 * e + 1] = f4.y; v[4 * e + 2] = f4.z; v[4 * e + 3] = f4.w;
      }
      st32(tSF + 32 * q, v);
      chain_bar();
    }
    st_wait();
  }

  const uint32_t i128 = idesc_f16(128), i64 = idesc_f16(64);
  uint32_t p_g1_in = 0, p_g2_in = 0, p_lo = 0, p_g2 = 0;

  for (int c_local = 0; c_local < strip_chunks; ++c_local) {
    const int r0 = (strip_c0 + c_local) * CH;
    const int n = min(CH, rows - r0);
    const unsigned char* cur_slot = strip_buf + ((size_t)hv * strip_chunks + c_local) * S_SLOT_BYTES;

    if (dv == 0) {
      proxy_fence();
      bar_expect(bar_g2_in, S_G2_BYTES);
      bulk_g2s_hint(su32(sm + S2_KT), cur_slot + S_G1_BYTES, S_G2_BYTES, bar_g2_in, pol_first);
    }

    uint4 z_lo[4];
    back_z_half_v17<DISCARD_P>(P, r0, n, 0, hv, dv, z_lo, p_aligned128);

    const float gl = g63_sm[c_local];
    bar_wait(bar_g1_in, p_g1_in);
    p_g1_in ^= 1u;
    tc_after();

    if constexpr (DISCARD_P) {
      if (sb_aligned128) {
#pragma unroll
        for (int li = 0; li < 4; ++li) {
          const int idx = dv + 128 * li;
          if (idx < (S_G1_BYTES >> 7)) v17c_l2_discard_128(cur_slot + (size_t)idx * 128);
        }
      }
    }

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
    tc_after();

    if (dv == 0 && c_local + 1 < strip_chunks) {
      const unsigned char* next_slot = strip_buf + ((size_t)hv * strip_chunks + (c_local + 1)) * S_SLOT_BYTES;
      proxy_fence();
      bar_expect(bar_g1_in, S_G1_BYTES);
      bulk_g2s_hint(su32(sm + S2_B1), next_slot, S_G1_BYTES, bar_g1_in, pol_first);
    }

    {
      uint32_t v[32], hi[16];
      ld32(tD1, v);
#pragma unroll
      for (int m = 0; m < 16; ++m) hi[m] = h2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]));
      ld32(tD1 + 32, v);
      st16(tUHI, hi);
#pragma unroll
      for (int m = 0; m < 16; ++m) hi[m] = h2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]));
      st16(tUHI + 16, hi);
    }
    st_wait();
    tc_before();
    chain_bar();

    bar_wait(bar_g2_in, p_g2_in);
    p_g2_in ^= 1u;
    tc_after();

    if constexpr (DISCARD_P) {
      if (sb_aligned128) {
        v17c_l2_discard_128(cur_slot + S_G1_BYTES + (size_t)dv * 128);
        if (dv < ((S_G2_BYTES >> 7) - 128)) {
          v17c_l2_discard_128(cur_slot + S_G1_BYTES + (size_t)(dv + 128) * 128);
        }
      }
    }

    if (warp == 0) {
      const uint32_t pm = su32(sm + S2_PM), kt = su32(sm + S2_KT);
#pragma unroll
      for (int k = 0; k < 4; ++k) mma_t(tb + TS_D1 + 64, tb + TS_D1 + 8 * k, kdesc(pm, 64, k), i64, 1u);
#pragma unroll
      for (int k = 0; k < 4; ++k) mma_t(tb + TS_SF, tb + TS_D1 + 8 * k, kdesc(kt, 128, k), i128, 1u);
      commit_e(g2);
    }

    bar_wait(g2, p_g2);
    p_g2 ^= 1u;
    tc_after();

    uint4 z_nxt[4];
    const int n_halves = (n > 32) ? 2 : 1;
#pragma unroll 1
    for (int half = 0; half < n_halves; ++half) {
      if (half == 1) chain_bar();
      {
        uint32_t v[32];
        ld32(tD1 + 64 + 32 * half, v);
        unsigned char* yb = sm + S2_YB;
        const int col_even = dv & ~1;
        const int row_off = (dv & 1) ? 4 : 0;
        const uint32_t perm_sel = (dv & 1) ? 0x3276u : 0x5410u;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          unsigned char* yb_t = yb + rsw(t + row_off, col_even);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int e0 = (g << 3) + t;
            const uint32_t p_h = h2(__uint_as_float(v[e0]), __uint_as_float(v[e0 + 4]));
            const uint32_t q_h = __shfl_xor_sync(0xffffffffu, p_h, 1);
            *reinterpret_cast<uint32_t*>(yb_t + (g << 11)) = __byte_perm(p_h, q_h, perm_sel);
          }
        }
      }
      if (half == 0 && n_halves == 2) back_z_half_v17<DISCARD_P>(P, r0, n, 32, hv, dv, z_nxt, p_aligned128);
      chain_bar();
      back_rinv_32<S2_YB, S2_RINV>(sm, eps, warp, dv & 31);
      chain_bar();
      back_norm_32<EMIT_MXFP8, S2_YB, S2_RINV>(sm, out_row_off + r0, n, 32 * half, hv, dv, nw, z_lo, out, xs,
                                               out_mx8_q, out_mx8_sf);
      if (half == 0 && n_halves == 2) {
#pragma unroll
        for (int q = 0; q < 4; ++q) z_lo[q] = z_nxt[q];
      }
    }
    if constexpr (DISCARD_P) {
      if (p_aligned128 && dv < 12) {
        const int r_lim = min((strip_c0 + strip_chunks) * CH, rows) - (TAPS - 1);
        const int j_b = 61 + (dv >> 2);
        const int r_abs = r0 + j_b;
        const int line_k = dv & 3;
        if (r_abs < r_lim) {
          if (line_k < 2) {
            v17c_l2_discard_128(P + (size_t)r_abs * PW_ + 2 * NK * DK + hv * DV + line_k * 64);
          } else if ((hv & 1) == 0) {
            const int hk = hv >> 1;
            const int l2 = line_k - 2;
            v17c_l2_discard_128(P + (size_t)r_abs * PW_ + hk * DK + l2 * 64);
            v17c_l2_discard_128(P + (size_t)r_abs * PW_ + NK * DK + hk * DK + l2 * 64);
          }
        }
      }
    }
    chain_bar();
  }

  if constexpr (EMIT_MXFP8) {
    const int eff_total = (pad_total_rows >= 0) ? pad_total_rows : (((strip_c0 + strip_chunks) * CH >= rows) ? rows : 0);
    if (eff_total > 0) {
      const int rp = (eff_total + 127) & ~127;
      constexpr int CP_MX8 = (NV_ * DV) >> 5;
      for (int row = eff_total + dv; row < rp; row += NCHAIN) {
        st_cs_u32(out_mx8_sf + sf_swizzle_128x4(row, hv * 4, CP_MX8), 0x7F7F7F7Fu);
      }
    }
  }

  tc_after();
  {
    constexpr int ST_STRIDE = 36;
    uint32_t* st_sm = reinterpret_cast<uint32_t*>(sm + S2_B1);
    const int r_sub = dv >> 3, c8 = dv & 7;
    float* dst_base = state_out + (size_t)hv * DV * DK;
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t v16[16];
        ld16(tSF + 32 * q + 16 * h, v16);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          *reinterpret_cast<uint4*>(st_sm + dv * ST_STRIDE + 16 * h + 4 * e) =
              make_uint4(v16[4 * e + 0], v16[4 * e + 1], v16[4 * e + 2], v16[4 * e + 3]);
        }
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


template <bool EMIT_MXFP8, bool DISCARD_STRIP, int V19_GROUPS = 0>
__device__ __forceinline__ void tc_scan_strip_v18_body(
    const __nv_bfloat16* __restrict__ P, const float* state_in, float* state_out, int rows, int strip_c0,
    int strip_chunks, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, uint8_t* __restrict__ out_mx8_q, uint8_t* __restrict__ out_mx8_sf,
    const unsigned char* __restrict__ strip_buf, const float* __restrict__ strip_g63,
    int out_row_off = 0, int pad_total_rows = -1, int group_g = 0,
    const __nv_bfloat16* __restrict__ conv_g_final = nullptr,
    __nv_bfloat16* __restrict__ conv_dst_or_proj = nullptr, int conv_dst_stride = 0) {
  constexpr bool G4_MODE = (V19_GROUPS > 0);
  constexpr int GNK = (V19_GROUPS == 2) ? V19_G2_NK : V19_G4_NK;
  constexpr int GNV = (V19_GROUPS == 2) ? V19_G2_NV : V19_G4_NV;
  constexpr int GCG = (V19_GROUPS == 2) ? V19_G2_CG : V19_G4_CG;
  constexpr int GPW = (V19_GROUPS == 2) ? V19_G2_PW : V19_G4_PW;
  constexpr int NV_ = 32;
  constexpr int PW_ = G4_MODE ? GPW : Dim<NV_>::PW;
  if (rows <= 0 || strip_chunks <= 0) return;

  extern __shared__ __align__(1024) unsigned char sm[];
  const int hv_loc = blockIdx.x;
  const int hv = G4_MODE ? (GNV * group_g + hv_loc) : hv_loc;
  const int hv_sb = G4_MODE ? hv_loc : hv;
  const int dv = threadIdx.x, warp = dv >> 5;
  const uint64_t pol_last = l2_policy_evict_last();
  const uint64_t pol_first = l2_policy_evict_first();
  const bool sb_aligned128 = ((reinterpret_cast<uintptr_t>(strip_buf) & 127u) == 0u);
  const bool p_aligned128 = G4_MODE && ((reinterpret_cast<uintptr_t>(P) & 127u) == 0u);

  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + S2_META);
  const uint32_t bar_g1_in = su32(&bars[0]), bar_g2_in = su32(&bars[1]);
  const uint32_t g1_lo = su32(&bars[3]), g2 = su32(&bars[4]);
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + S2_META + 40);
  float* g63_sm = reinterpret_cast<float*>(sm + S2_META + 48);

  if (dv == 0) {
    bar_init(bar_g1_in, 1);
    bar_init(bar_g2_in, 1);
    bar_init(g1_lo, 1);
    bar_init(g2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;\n" ::"r"(su32(slot)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
  }
  if (dv < strip_chunks) g63_sm[dv] = __ldg(strip_g63 + (size_t)hv_sb * strip_chunks + dv);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = *slot;
  const uint32_t lane_off = (uint32_t)(32 * warp) << 16;
  const uint32_t tSF = tb + lane_off + TS_SF;
  const uint32_t tD1 = tb + lane_off + TS_D1;
  const uint32_t tUHI = tD1;

  if (dv == 0) {
    const unsigned char* slot0 = strip_buf + (size_t)hv_sb * strip_chunks * S_SLOT_BYTES;
    proxy_fence();
    bar_expect(bar_g1_in, S_G1_BYTES);
    bulk_g2s_hint(su32(sm + S2_B1), slot0, S_G1_BYTES, bar_g1_in, pol_first);
  }

  float nw[8];
  {
    const uint4 nw_raw = __ldg(reinterpret_cast<const uint4*>(norm_w + 8 * (dv & 15)));
    nw[0] = blo(nw_raw.x); nw[1] = bhi(nw_raw.x);
    nw[2] = blo(nw_raw.y); nw[3] = bhi(nw_raw.y);
    nw[4] = blo(nw_raw.z); nw[5] = bhi(nw_raw.z);
    nw[6] = blo(nw_raw.w); nw[7] = bhi(nw_raw.w);
  }
  {
    constexpr int ST_STRIDE = 36;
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
        v[4 * e + 0] = f4.x; v[4 * e + 1] = f4.y; v[4 * e + 2] = f4.z; v[4 * e + 3] = f4.w;
      }
      st32(tSF + 32 * q, v);
      chain_bar();
    }
    st_wait();
  }

  const uint32_t i128 = idesc_f16(128), i64 = idesc_f16(64);
  uint32_t p_g1_in = 0, p_g2_in = 0, p_lo = 0, p_g2 = 0;

  for (int c_local = 0; c_local < strip_chunks; ++c_local) {
    const int r0 = (strip_c0 + c_local) * CH;
    const int n = min(CH, rows - r0);
    const unsigned char* cur_slot = strip_buf + ((size_t)hv_sb * strip_chunks + c_local) * S_SLOT_BYTES;

    if (dv == 0) {
      proxy_fence();
      bar_expect(bar_g2_in, S_G2_BYTES);
      bulk_g2s_hint(su32(sm + S2_KT), cur_slot + S_G1_BYTES, S_G2_BYTES, bar_g2_in, pol_first);
    }

    uint4 z_lo[4];
    back_z_half_v17<G4_MODE, V19_GROUPS>(P, r0, n, 0, hv_sb, dv, z_lo, p_aligned128);

    const float gl = g63_sm[c_local];
    if constexpr (G4_MODE) bar_wait_timed(bar_g1_in, p_g1_in); else bar_wait(bar_g1_in, p_g1_in);
    p_g1_in ^= 1u;
    tc_after();

    if constexpr (DISCARD_STRIP) {
      if (sb_aligned128) {
#pragma unroll
        for (int li = 0; li < 4; ++li) {
          const int idx = dv + 128 * li;
          if (idx < (S_G1_BYTES >> 7)) v17c_l2_discard_128(cur_slot + (size_t)idx * 128);
        }
      }
    }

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
    if constexpr (G4_MODE) bar_wait_timed(g1_lo, p_lo); else bar_wait(g1_lo, p_lo);
    p_lo ^= 1u;
    tc_after();

    if (dv == 0 && c_local + 1 < strip_chunks) {
      const unsigned char* next_slot = strip_buf + ((size_t)hv_sb * strip_chunks + (c_local + 1)) * S_SLOT_BYTES;
      proxy_fence();
      bar_expect(bar_g1_in, S_G1_BYTES);
      bulk_g2s_hint(su32(sm + S2_B1), next_slot, S_G1_BYTES, bar_g1_in, pol_first);
    }

    {
      uint32_t v[32], hi[16];
      ld32(tD1, v);
#pragma unroll
      for (int m = 0; m < 16; ++m) hi[m] = h2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]));
      ld32(tD1 + 32, v);
      st16(tUHI, hi);
#pragma unroll
      for (int m = 0; m < 16; ++m) hi[m] = h2(__uint_as_float(v[2 * m]), __uint_as_float(v[2 * m + 1]));
      st16(tUHI + 16, hi);
    }
    st_wait();
    tc_before();
    chain_bar();

    if constexpr (G4_MODE) bar_wait_timed(bar_g2_in, p_g2_in); else bar_wait(bar_g2_in, p_g2_in);
    p_g2_in ^= 1u;
    tc_after();

    if constexpr (DISCARD_STRIP) {
      if (sb_aligned128) {
        v17c_l2_discard_128(cur_slot + S_G1_BYTES + (size_t)dv * 128);
        if (dv < ((S_G2_BYTES >> 7) - 128)) {
          v17c_l2_discard_128(cur_slot + S_G1_BYTES + (size_t)(dv + 128) * 128);
        }
      }
    }

    if (warp == 0) {
      const uint32_t pm = su32(sm + S2_PM), kt = su32(sm + S2_KT);
#pragma unroll
      for (int k = 0; k < 4; ++k) mma_t(tb + TS_D1 + 64, tb + TS_D1 + 8 * k, kdesc(pm, 64, k), i64, 1u);
#pragma unroll
      for (int k = 0; k < 4; ++k) mma_t(tb + TS_SF, tb + TS_D1 + 8 * k, kdesc(kt, 128, k), i128, 1u);
      commit_e(g2);
    }

    uint4 z_nxt[4];
    const int n_halves = (n > 32) ? 2 : 1;
    if (n_halves == 2) back_z_half_v17<G4_MODE, V19_GROUPS>(P, r0, n, 32, hv_sb, dv, z_nxt, p_aligned128);

    if constexpr (G4_MODE) bar_wait_timed(g2, p_g2); else bar_wait(g2, p_g2);
    p_g2 ^= 1u;
    tc_after();
#pragma unroll 1
    for (int half = 0; half < n_halves; ++half) {
      if (half == 1) chain_bar();
      {
        uint32_t v[32];
        ld32(tD1 + 64 + 32 * half, v);
        unsigned char* yb = sm + S2_YB;
        const int col_even = dv & ~1;
        const int row_off = (dv & 1) ? 4 : 0;
        const uint32_t perm_sel = (dv & 1) ? 0x3276u : 0x5410u;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          unsigned char* yb_t = yb + rsw(t + row_off, col_even);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int e0 = (g << 3) + t;
            const uint32_t p_h = h2(__uint_as_float(v[e0]), __uint_as_float(v[e0 + 4]));
            const uint32_t q_h = __shfl_xor_sync(0xffffffffu, p_h, 1);
            *reinterpret_cast<uint32_t*>(yb_t + (g << 11)) = __byte_perm(p_h, q_h, perm_sel);
          }
        }
      }
      chain_bar();
      back_rinv_32_v17<S2_YB, S2_RINV>(sm, eps, warp, dv & 31);
      chain_bar();
      back_norm_32<EMIT_MXFP8, S2_YB, S2_RINV>(sm, out_row_off + r0, n, 32 * half, hv, dv, nw, z_lo, out, xs,
                                               out_mx8_q, out_mx8_sf);
      if (half == 0 && n_halves == 2) {
#pragma unroll
        for (int q = 0; q < 4; ++q) z_lo[q] = z_nxt[q];
      }
    }
    if constexpr (G4_MODE) {
      // Discard interior 3-row Q_g/K_g/V_g boundary lines between c_local and c_local+1 (already read by prep!).
      if (p_aligned128 && c_local + 1 < strip_chunks && dv < 12) {
        const int r_lim = rows - (TAPS - 1);
        const int j_b = 61 + (dv >> 2);
        const int r_abs = r0 + j_b;
        const int line_k = dv & 3;
        if (r_abs < r_lim) {
          if (line_k < 2) {
            v17c_l2_discard_128(P + (size_t)r_abs * PW_ + 2 * GNK * DK + hv_loc * DV + line_k * 64);
          } else if ((hv_loc & 1) == 0) {
            const int hk_l = hv_loc >> 1;
            const int l2 = line_k - 2;
            v17c_l2_discard_128(P + (size_t)r_abs * PW_ + hk_l * DK + l2 * 64);
            v17c_l2_discard_128(P + (size_t)r_abs * PW_ + GNK * DK + hk_l * DK + l2 * 64);
          }
        }
      }
    }
    chain_bar();
  }

  if constexpr (G4_MODE) {
    // On final sub-strip of P_tile: optionally copy final 3 causal conv rows -> in.conv or in.proj[n-3..n),
    // and discard the final 3 rows of Q_g/K_g/V_g from P_tile so 100% of P_tile has 0 DRAM writeback!
    if ((strip_c0 + strip_chunks) * CH >= rows) {
      if (conv_g_final != nullptr && conv_dst_or_proj != nullptr && conv_dst_stride > 0 && dv < 48) {
        const int t = dv >> 4;
        const int d_off = (dv & 15) * 8;
        const int v_loc = 2 * GNK * DK + hv_loc * DV + d_off;
        const int v_glob = 2 * NK * DK + hv * DV + d_off;
        st_cs_u4(conv_dst_or_proj + (size_t)t * conv_dst_stride + v_glob,
                 ld_cs_u4(conv_g_final + (size_t)t * GCG + v_loc));
        if ((hv_loc & 1) == 0) {
          const int hk_l = hv_loc >> 1;
          const int hk_g = GNK * group_g + hk_l;
          st_cs_u4(conv_dst_or_proj + (size_t)t * conv_dst_stride + hk_g * DK + d_off,
                   ld_cs_u4(conv_g_final + (size_t)t * GCG + hk_l * DK + d_off));
          st_cs_u4(conv_dst_or_proj + (size_t)t * conv_dst_stride + NK * DK + hk_g * DK + d_off,
                   ld_cs_u4(conv_g_final + (size_t)t * GCG + GNK * DK + hk_l * DK + d_off));
        }
      }
      if (p_aligned128 && rows >= (TAPS - 1) && dv < 12) {
        const int t = dv >> 2;
        const int r_abs = rows - (TAPS - 1) + t;
        const int line_k = dv & 3;
        if (line_k < 2) {
          v17c_l2_discard_128(P + (size_t)r_abs * PW_ + 2 * GNK * DK + hv_loc * DV + line_k * 64);
        } else if ((hv_loc & 1) == 0) {
          const int hk_l = hv_loc >> 1;
          const int l2 = line_k - 2;
          v17c_l2_discard_128(P + (size_t)r_abs * PW_ + hk_l * DK + l2 * 64);
          v17c_l2_discard_128(P + (size_t)r_abs * PW_ + GNK * DK + hk_l * DK + l2 * 64);
        }
      }
    }
  }

  if constexpr (EMIT_MXFP8) {
    const int eff_total = (pad_total_rows >= 0) ? pad_total_rows : (((strip_c0 + strip_chunks) * CH >= rows) ? rows : 0);
    if (eff_total > 0) {
      const int rp = (eff_total + 127) & ~127;
      constexpr int CP_MX8 = (NV_ * DV) >> 5;
      for (int row = eff_total + dv; row < rp; row += NCHAIN) {
        st_cs_u32(out_mx8_sf + sf_swizzle_128x4(row, hv * 4, CP_MX8), 0x7F7F7F7Fu);
      }
    }
  }

  tc_after();
  {
    constexpr int ST_STRIDE = 36;
    uint32_t* st_sm = reinterpret_cast<uint32_t*>(sm + S2_B1);
    const int r_sub = dv >> 3, c8 = dv & 7;
    float* dst_base = state_out + (size_t)hv * DV * DK;
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t v16[16];
        ld16(tSF + 32 * q + 16 * h, v16);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          *reinterpret_cast<uint4*>(st_sm + dv * ST_STRIDE + 16 * h + 4 * e) =
              make_uint4(v16[4 * e + 0], v16[4 * e + 1], v16[4 * e + 2], v16[4 * e + 3]);
        }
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

extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v17_persist_mx8_fasttu(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf) {
#if TF_TG_TC
  tg::run_v17_persist<true, true, true, false>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps,
                                               nullptr, nullptr, out_mx8_q, out_mx8_sf, 0, -1);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v17_persist_mx8_fasttu_discardp(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf, int out_row_off, int pad_total_rows) {
#if TF_TG_TC
  tg::run_v17_persist<true, true, true, true>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps,
                                              nullptr, nullptr, out_mx8_q, out_mx8_sf, out_row_off, pad_total_rows);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v17_persist_fasttu(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs) {
#if TF_TG_TC
  tg::run_v17_persist<true, true, false, false>(P, cs, cw, a_log, dt_bias, state_in, state_out, rows, norm_w, eps, out,
                                                xs, nullptr, nullptr, 0, -1);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_gdn_v17_strip_prep_tf1_discardp(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, int rows, int strip_c0, int strip_chunks,
    unsigned char* __restrict__ strip_buf, float* __restrict__ strip_g63) {
#if TF_TG_TC
  tg::wy_prep_strip_body<true, true>(P, cs, cw, a_log, dt_bias, rows, strip_c0, strip_chunks, strip_buf, strip_g63);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_thor_gdn_v17_strip_scan_mx8(
    const __nv_bfloat16* __restrict__ P, const float* state_in, float* state_out, int rows, int strip_c0,
    int strip_chunks, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf, const unsigned char* __restrict__ strip_buf,
    const float* __restrict__ strip_g63, int out_row_off, int pad_total_rows) {
#if TF_TG_TC
  tg::tc_scan_strip_v17_body<true, false>(P, state_in, state_out, rows, strip_c0, strip_chunks, norm_w, eps, nullptr,
                                          nullptr, out_mx8_q, out_mx8_sf, strip_buf, strip_g63, out_row_off,
                                          pad_total_rows);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_thor_gdn_v17_strip_scan_mx8_discardp(
    const __nv_bfloat16* __restrict__ P, const float* state_in, float* state_out, int rows, int strip_c0,
    int strip_chunks, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf, const unsigned char* __restrict__ strip_buf,
    const float* __restrict__ strip_g63, int out_row_off, int pad_total_rows) {
#if TF_TG_TC
  tg::tc_scan_strip_v17_body<true, true>(P, state_in, state_out, rows, strip_c0, strip_chunks, norm_w, eps, nullptr,
                                         nullptr, out_mx8_q, out_mx8_sf, strip_buf, strip_g63, out_row_off,
                                         pad_total_rows);
#else
  __trap();
#endif
}


// V18 True 20/20-SM 2-Stream Ping-Pong GDN entries (`TF_THOR_V18_GDN_20SM_PP=1/2/3`, default OFF).
extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_gdn_v18_strip_prep_tf1(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, int rows, int strip_c0, int strip_chunks,
    unsigned char* __restrict__ strip_buf, float* __restrict__ strip_g63) {
#if TF_TG_TC
  tg::wy_prep_strip_v18_body<false>(P, cs, cw, a_log, dt_bias, rows, strip_c0, strip_chunks, strip_buf, strip_g63);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_thor_gdn_v18_strip_scan_mx8(
    const __nv_bfloat16* __restrict__ P, const float* state_in, float* state_out, int rows, int strip_c0,
    int strip_chunks, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf, const unsigned char* __restrict__ strip_buf,
    const float* __restrict__ strip_g63, int out_row_off, int pad_total_rows) {
#if TF_TG_TC
  tg::tc_scan_strip_v18_body<true, false>(P, state_in, state_out, rows, strip_c0, strip_chunks, norm_w, eps, nullptr,
                                          nullptr, out_mx8_q, out_mx8_sf, strip_buf, strip_g63, out_row_off,
                                          pad_total_rows);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_thor_gdn_v18_strip_scan_mx8_discstrip(
    const __nv_bfloat16* __restrict__ P, const float* state_in, float* state_out, int rows, int strip_c0,
    int strip_chunks, const __nv_bfloat16* __restrict__ norm_w, float eps, uint8_t* __restrict__ out_mx8_q,
    uint8_t* __restrict__ out_mx8_sf, const unsigned char* __restrict__ strip_buf,
    const float* __restrict__ strip_g63, int out_row_off, int pad_total_rows) {
#if TF_TG_TC
  tg::tc_scan_strip_v18_body<true, true>(P, state_in, state_out, rows, strip_c0, strip_chunks, norm_w, eps, nullptr,
                                         nullptr, out_mx8_q, out_mx8_sf, strip_buf, strip_g63, out_row_off,
                                         pad_total_rows);
#else
  __trap();
#endif
}


// V19 Strike #2: 2D (G=4 head-groups x S=1,280 rows) L2-resident lossless GDN (`TF32_1TERM=false`, `+0.000` dNLL).
// Prep: grid=(sub_chunks, 4), block=256, 4 CTAs/SM (80 CTAs = 1.000 exact wave @ sub_chunks=20), 0 B P/strip DRAM.
extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_gdn_v19_g4_prep(
    const __nv_bfloat16* __restrict__ P_tile, const __nv_bfloat16* __restrict__ P_ab,
    const __nv_bfloat16* __restrict__ cs_in, __nv_bfloat16* __restrict__ conv_g_out,
    const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    int group_g, int strip_r0, int strip_rows, int sub_c0, int sub_chunks, int ab_stride, int cs_is_global,
    unsigned char* __restrict__ strip_buf, float* __restrict__ strip_g63) {
#if TF_TG_TC
  tg::wy_prep_strip_v18_body<false, 4>(P_tile, cs_in, cw, a_log, dt_bias, strip_rows, sub_c0, sub_chunks,
                                       strip_buf, strip_g63, P_ab, conv_g_out, group_g, strip_r0, ab_stride,
                                       cs_is_global);
#else
  __trap();
#endif
}

// Scan (G=4): grid=(8, 1, 1), block=128, 2 CTAs/SM (= 4 SMs, leaving 16/20 SMs free for overlapped in_proj(g, s+1)!).
// Timed hardware-sleep mbarriers + full P_tile & strip_buf discard.global.L2 + direct MXFP8 emission!
extern "C" __global__ void __launch_bounds__(128, 2) tf_thor_gdn_v19_g4_scan_mx8(
    const __nv_bfloat16* __restrict__ P_tile, const float* state_in, float* state_out, int group_g, int strip_r0,
    int strip_rows, int sub_c0, int sub_chunks, const __nv_bfloat16* __restrict__ norm_w, float eps,
    uint8_t* __restrict__ out_mx8_q, uint8_t* __restrict__ out_mx8_sf,
    const unsigned char* __restrict__ strip_buf, const float* __restrict__ strip_g63, int pad_total_rows,
    const __nv_bfloat16* __restrict__ conv_g_final, __nv_bfloat16* __restrict__ conv_dst_or_proj,
    int conv_dst_stride) {
#if TF_TG_TC
  tg::tc_scan_strip_v18_body<true, true, 4>(P_tile, state_in, state_out, strip_rows, sub_c0, sub_chunks, norm_w,
                                            eps, nullptr, nullptr, out_mx8_q, out_mx8_sf, strip_buf, strip_g63,
                                            strip_r0, pad_total_rows, group_g, conv_g_final, conv_dst_or_proj,
                                            conv_dst_stride);
#else
  __trap();
#endif
}

// V19 Strike #2 (G=2): 2 head-groups (8 K-heads + 16 V-heads, PW=6144) â€” halves tc_scan critical path & X_in DRAM!
// Prep (G=2): grid=(sub_chunks, 8), block=256, 4 CTAs/SM (80 CTAs = 1.000 exact wave @ S=640/10c; 64 CTAs @ S=512/8c).
extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_gdn_v19_g2_prep(
    const __nv_bfloat16* __restrict__ P_tile, const __nv_bfloat16* __restrict__ P_ab,
    const __nv_bfloat16* __restrict__ cs_in, __nv_bfloat16* __restrict__ conv_g_out,
    const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    int group_g, int strip_r0, int strip_rows, int sub_c0, int sub_chunks, int ab_stride, int cs_is_global,
    unsigned char* __restrict__ strip_buf, float* __restrict__ strip_g63) {
#if TF_TG_TC
  tg::wy_prep_strip_v18_body<false, 2>(P_tile, cs_in, cw, a_log, dt_bias, strip_rows, sub_c0, sub_chunks,
                                       strip_buf, strip_g63, P_ab, conv_g_out, group_g, strip_r0, ab_stride,
                                       cs_is_global);
#else
  __trap();
#endif
}

// Scan (G=2): grid=(16, 1, 1), block=128, 2 CTAs/SM (= 8 SMs, leaving 12/20 SMs free for overlapped in_proj+prep!).
extern "C" __global__ void __launch_bounds__(128, 2) tf_thor_gdn_v19_g2_scan_mx8(
    const __nv_bfloat16* __restrict__ P_tile, const float* state_in, float* state_out, int group_g, int strip_r0,
    int strip_rows, int sub_c0, int sub_chunks, const __nv_bfloat16* __restrict__ norm_w, float eps,
    uint8_t* __restrict__ out_mx8_q, uint8_t* __restrict__ out_mx8_sf,
    const unsigned char* __restrict__ strip_buf, const float* __restrict__ strip_g63, int pad_total_rows,
    const __nv_bfloat16* __restrict__ conv_g_final, __nv_bfloat16* __restrict__ conv_dst_or_proj,
    int conv_dst_stride) {
#if TF_TG_TC
  tg::tc_scan_strip_v18_body<true, true, 2>(P_tile, state_in, state_out, strip_rows, sub_c0, sub_chunks, norm_w,
                                            eps, nullptr, nullptr, out_mx8_q, out_mx8_sf, strip_buf, strip_g63,
                                            strip_r0, pad_total_rows, group_g, conv_g_final, conv_dst_or_proj,
                                            conv_dst_stride);
#else
  __trap();
#endif
}

// V19.1 Zero-Bank-Conflict / 1.0x S_VT Prep (G=2): grid=(sub_chunks, 8), block=256, 4 CTAs/SM, 64 regs, 0 B spills.
extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_gdn_v191_g2_prep(
    const __nv_bfloat16* __restrict__ P_tile, const __nv_bfloat16* __restrict__ P_ab,
    const __nv_bfloat16* __restrict__ cs_in, __nv_bfloat16* __restrict__ conv_g_out,
    const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    int group_g, int strip_r0, int strip_rows, int sub_c0, int sub_chunks, int ab_stride, int cs_is_global,
    unsigned char* __restrict__ strip_buf, float* __restrict__ strip_g63) {
#if TF_TG_TC
  tg::wy_prep_strip_v191_body<false, 2>(P_tile, cs_in, cw, a_log, dt_bias, strip_rows, sub_c0, sub_chunks,
                                        strip_buf, strip_g63, P_ab, conv_g_out, group_g, strip_r0, ab_stride,
                                        cs_is_global);
#else
  __trap();
#endif
}
