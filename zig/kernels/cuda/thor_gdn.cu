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
