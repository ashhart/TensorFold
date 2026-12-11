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
// Two value heads per key head (16 CTAs on 20 SMs = 1 wave) for NV = 32, NK = 16.
// Eliminates the 20 + 12 wave-2 tail (40% idle SMs), shares Q/K DMA, Q/K L2
// norms, and K@K^T + Q@K^T HMMA across both value heads of each key head, and
// keeps both FP32 states resident in 512 TMEM columns by aliasing U_{hi,lo}
// onto S_{hi,lo} (disjoint between Group 1 and Group 2 MMAs).
// -----------------------------------------------------------------------------
namespace tg {
#if TF_TG_TC
constexpr int SMEM_2H = SMEM + 3 * 64 * 4;  // +768 B for head 1's lam1, cum1, bet1 (223,088 B <= 227 KiB)
constexpr uint32_t T2_D1 = 0, T2_SF0 = 128, T2_SF1 = 256, T2_SHI = 384, T2_SLO = 448, T2_UHI = 384, T2_ULO = 448;

__device__ __forceinline__ void issue_v_2h(const Args& A, unsigned char* sm, int c, int hv, int st_idx, int lane,
                                           uint32_t inv) {
  constexpr int C_ = Dim<32>::C, PW_ = Dim<32>::PW;
  const int r0 = c * CH, n = min(CH, A.rows - r0), vch = 2 * NK * DK + hv * DV;
  if (lane == 0) {
    proxy_fence();
    bar_expect(inv, (uint32_t)(n + TAPS - 1) * 256);
  }
  __syncwarp();
  const uint32_t win = su32(sm + st_idx * STG + WIN);
  for (int w = lane; w < n + TAPS - 1; w += 32) {
    const int at = r0 - (TAPS - 1) + w;
    const __nv_bfloat16* src = at < 0 ? A.cs + (size_t)(at + TAPS - 1) * C_ + vch : A.P + (size_t)at * PW_ + vch;
    bulk_g2s(win + w * 256, src, 256, inv);
  }
}

__device__ __forceinline__ void issue_qk_hk(const Args& A, unsigned char* sm, int c, int hk, uint32_t inqk) {
  const int r0 = c * CH, n = min(CH, A.rows - r0);
  const unsigned char* q = A.qk + ((size_t)hk * A.rows + r0) * 256;
  proxy_fence();
  bar_expect(inqk, (uint32_t)(2 * n) * 256);
  bulk_g2s(su32(sm + AM), q, (uint32_t)n * 256, inqk);
  bulk_g2s(su32(sm + KR), q + (size_t)NK * A.rows * 256, (uint32_t)n * 256, inqk);
}

// Balanced 4-unit/thread front_v: (p + 256*k) & 127 == p & 127, so each thread loads only 1 tap vector.
__device__ __forceinline__ void front_v_2h(const Args& A, unsigned char* sm, unsigned char* st, int p, int n, int hv,
                                           uint32_t inv, uint32_t par, bool zero_qk) {
  const int dv = p & (DV - 1), row_odd = p >> 7;
  const uint2 w = *reinterpret_cast<const uint2*>(A.cw + (2 * NK * DK + hv * DV + dv) * TAPS);
  bar_wait(inv, par);
  const unsigned short* win = reinterpret_cast<const unsigned short*>(st + WIN);
#pragma unroll 1
  for (int k = 0; k < 4; ++k) {
    const int jm = 8 * (2 * k + row_odd);
    unsigned short raw[8 + TAPS - 1];
#pragma unroll
    for (int q = 0; q < 8 + TAPS - 1; ++q) raw[q] = win[(jm + q) * DV + dv];
    float o[8];
    front_conv<8>(jm, n, raw, w, o);
    *reinterpret_cast<uint4*>(st + VT + off(128, dv, jm)) =
        make_uint4(h2(o[0], o[1]), h2(o[2], o[3]), h2(o[4], o[5]), h2(o[6], o[7]));
  }
  if (zero_qk) {
    for (int i = p; i < 2 * (CH - n) * 16; i += NPREP) {
      const int isk = i / ((CH - n) * 16), e = i % ((CH - n) * 16);
      *reinterpret_cast<uint4*>(sm + (isk ? KR : AM) + (n + e / 16) * 256 + (e % 16) * 16) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

__device__ __forceinline__ void solve_t_and_w_2h(unsigned char* sm, unsigned char* st, const float* cum,
                                                 const float* bet, int p, int warp, int lane) {
  {
    float* am = reinterpret_cast<float*>(sm + AM);
    float* mt = reinterpret_cast<float*>(sm + TG);
    float x[16];
    const int ob = 16 * (p >> 4), ci = p & 15;
    if (p < CH) {
#pragma unroll
      for (int l = 0; l < 16; ++l) x[l] = l == ci ? 1.0f : 0.0f;
#pragma unroll
      for (int j = 1; j < 16; ++j) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int l = 0; l + 3 < j; l += 4) {
          const float4 a4 = *reinterpret_cast<const float4*>(am + (ob + j) * 64 + ob + l);
          s0 = fmaf(a4.x, x[l], s0);
          s1 = fmaf(a4.y, x[l + 1], s1);
          s2 = fmaf(a4.z, x[l + 2], s2);
          s3 = fmaf(a4.w, x[l + 3], s3);
        }
#pragma unroll
        for (int l = j & ~3; l < j; ++l) s0 = fmaf(am[(ob + j) * 64 + ob + l], x[l], s0);
        const float sum = (s0 + s1) + (s2 + s3);
        if (j > ci) x[j] = -sum;
      }
    }
    prep_bar();
    if (p < CH) {
#pragma unroll
      for (int j = 0; j < 16; ++j) am[(ob + j) * 64 + ob + ci] = x[j];
    }
    prep_bar();
    const int r = p >> 4, c = p & 15;
#pragma unroll
    for (int I = 1; I < 4; ++I) {
      float m[3];
#pragma unroll
      for (int J = 0; J < I; ++J) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int K = J; K < I; ++K)
#pragma unroll
          for (int k = 0; k < 16; k += 4) {
            const float4 a4 = *reinterpret_cast<const float4*>(am + (16 * I + r) * 64 + 16 * K + k);
            s0 = fmaf(a4.x, am[(16 * K + k) * 64 + 16 * J + c], s0);
            s1 = fmaf(a4.y, am[(16 * K + k + 1) * 64 + 16 * J + c], s1);
            s2 = fmaf(a4.z, am[(16 * K + k + 2) * 64 + 16 * J + c], s2);
            s3 = fmaf(a4.w, am[(16 * K + k + 3) * 64 + 16 * J + c], s3);
          }
        m[J] = (s0 + s1) + (s2 + s3);
      }
#pragma unroll
      for (int J = 0; J < I; ++J) mt[(16 * J + r) * 16 + c] = m[J];
      prep_bar();
#pragma unroll
      for (int J = 0; J < I; ++J) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; k += 4) {
          const float4 t4 = *reinterpret_cast<const float4*>(am + (16 * I + r) * 64 + 16 * I + k);
          s0 = fmaf(t4.x, mt[(16 * J + k) * 16 + c], s0);
          s1 = fmaf(t4.y, mt[(16 * J + k + 1) * 16 + c], s1);
          s2 = fmaf(t4.z, mt[(16 * J + k + 2) * 16 + c], s2);
          s3 = fmaf(t4.w, mt[(16 * J + k + 3) * 16 + c], s3);
        }
        m[J] = -((s0 + s1) + (s2 + s3));
      }
#pragma unroll
      for (int J = 0; J < I; ++J) am[(16 * I + r) * 64 + 16 * J + c] = m[J];
      prep_bar();
    }
    const int i = p & 63, jb = 16 * (p >> 6);
    const float bi = bet[i], bgi = bi * expf(cum[i]);
    float tv[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) tv[j] = am[(jb + j) * 64 + i];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      *reinterpret_cast<__half*>(st + TB + off(64, jb + j, i)) = __float2half_rn(tv[j] * bi);
      *reinterpret_cast<__half*>(sm + TG + off(64, jb + j, i)) = __float2half_rn(tv[j] * bgi);
    }
  }
  prep_bar();
  {
    const int j0 = 16 * (warp & 3), dk0 = 64 * (warp >> 2);
    const int mi = lane >> 3, mr = lane & 7;
    const uint32_t tbase = su32(sm + TG), kbase = su32(sm + KR);
    float w[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) w[nt][e] = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, tbase + off(64, j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t b[4];
        ldsm4t(b, kbase + rsw(16 * ks + (mi & 1) * 8 + mr, dk0 + 16 * np + (mi >> 1) * 8));
        hmma(w[2 * np], a, b[0], b[1]);
        hmma(w[2 * np + 1], a, b[2], b[3]);
      }
    }
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j = j0 + g + 8 * h, dk = dk0 + 8 * nt + 2 * t4;
        *reinterpret_cast<uint32_t*>(st + B1 + off(128, j, dk)) = h2(-w[nt][2 * h], -w[nt][2 * h + 1]);
      }
  }
}

template <bool FAST_U>
__device__ __forceinline__ void run_v32_2h(const Args& A) {
  constexpr int NV_ = 32;
  constexpr int PW_ = Dim<NV_>::PW;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int hk = blockIdx.x, hv0 = 2 * hk, hv1 = hv0 + 1;
  const int tid = threadIdx.x, warp = tid >> 5;
  const int rows = A.rows, nc = (rows + CH - 1) / CH;
  float* lam0 = reinterpret_cast<float*>(sm + SM);
  float* cum0 = lam0 + 64;
  float* bet0 = lam0 + 128;
  float* g63 = lam0 + 256;
  float* lam1 = reinterpret_cast<float*>(sm + SMEM);
  float* cum1 = lam1 + 64;
  float* bet1 = lam1 + 128;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + SM + 4 * 64 * 4 + 16);
  const uint32_t full0 = su32(&bars[0]), empty0 = su32(&bars[2]), g1 = su32(&bars[4]), g2 = su32(&bars[5]),
                 inqk = su32(&bars[6]), inv0 = su32(&bars[8]);
  uint32_t* slot = reinterpret_cast<uint32_t*>(&bars[10]);
  if (tid == 0) {
    bar_init(full0, 1);
    bar_init(full0 + 8, 1);
    bar_init(empty0, 1);
    bar_init(empty0 + 8, 1);
    bar_init(g1, 1);
    bar_init(g2, 1);
    bar_init(inqk, 1);
    bar_init(inv0, 1);
    bar_init(inv0 + 8, 1);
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
  if (tid >= NCHAIN) {
    // ---------------- prep warps: prepare both value heads (hv0 -> st0, hv1 -> st1) ----------------
    const int p = tid - NCHAIN, pw = p >> 5, lane = p & 31;
    const int g_head = p >> 6, g_row = p & 63, g_hv = hv0 + (g_head & 1);
    uint32_t gab = p < 128 ? gates_load<NV_>(A, 0, g_row, g_hv) : 0u;
    const float ea = p < 128 ? expf(A.a_log[g_hv]) : 0.0f;
    const float dtb = p < 128 ? A.dt_bias[g_hv] : 0.0f;
    if (p == 0 && nc > 0) issue_qk_hk(A, sm, 0, hk, inqk);
    for (int c = 0; c < nc; ++c) {
      const int r0 = c * CH, n = min(CH, rows - r0);
      unsigned char* st0 = sm;
      unsigned char* st1 = sm + STG;
      if (c >= 1) bar_wait(empty0, (uint32_t)(c - 1) & 1u);
      // Parallel gates & cumsum for both heads: p in [0,64) handles hv0, p in [64,128) handles hv1.
      if (p < 128) {
        float l = 0.0f, b = 0.0f;
        if (g_row < n) {
          l = -ea * softplusf_(bhi(gab) + dtb);
          b = bf(sigmoidf_(blo(gab)));
        }
        (g_head ? lam1 : lam0)[g_row] = l;
        (g_head ? bet1 : bet0)[g_row] = b;
        gab = gates_load<NV_>(A, r0 + CH, g_row, g_hv);
        asm volatile("bar.sync 3, 128;\n" ::: "memory");
        if (g_row == 0) {
          float* lam = g_head ? lam1 : lam0;
          float* cum = g_head ? cum1 : cum0;
          float a = 0.0f;
          for (int j = 0; j < CH; ++j) {
            a += lam[j];
            cum[j] = a;
          }
          if (!g_head) g63[0] = expf(a);  // st0 is already empty; g63[1] written after empty1 wait below
        }
      }
      // Head 0 v front (overlaps chain finishing chunk c-1's hv1 -> empty1 / inv1).
      front_v_2h(A, sm, st0, p, n, hv0, inv0, (uint32_t)c & 1u, true);
      if (c >= 1) bar_wait(empty0 + 8, (uint32_t)(c - 1) & 1u);
      if (p == 64) g63[1] = expf(cum1[CH - 1]);
      // Head 1 v front (consumes st1.WIN so all of st1.B1 is free afterward).
      front_v_2h(A, sm, st1, p, n, hv1, inv0 + 8, (uint32_t)c & 1u, false);
      bar_wait(inqk, (uint32_t)c & 1u);
      prep_bar();
      // Shared Q/K L2 norm once; emit Q~ and K~^T for both heads in one register pass.
      {
        const int jr = 8 * pw + (lane >> 2);
        const float gj0 = expf(cum0[jr]), rj0 = expf(cum0[CH - 1] - cum0[jr]);
        const float gj1 = expf(cum1[jr]), rj1 = expf(cum1[CH - 1] - cum1[jr]);
        const uint32_t b1_0 = su32(st0 + B1), kt_0 = su32(st0 + KT);
        const uint32_t b1_1 = su32(st1 + B1), kt_1 = su32(st1 + KT);
#pragma unroll 1
        for (int isk = 0; isk < 2; ++isk) {
          const uint32_t bb = su32(sm + (isk ? KR : AM));
          uint32_t r[16];
#pragma unroll
          for (int t4 = 0; t4 < 4; ++t4) {
            uint32_t q4[4];
            ldsm4(q4, bb + rsw(8 * pw + (lane & 7), 8 * (4 * t4 + (lane >> 3))));
#pragma unroll
            for (int m = 0; m < 4; ++m) r[4 * t4 + m] = q4[m];
          }
          float s[16];
#pragma unroll
          for (int ci = 0; ci < 16; ++ci) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, r[ci], 1);
            float x = __fmul_rn(blo(r[ci]), blo(r[ci]));
            x = __fmaf_rn(bhi(r[ci]), bhi(r[ci]), x);
            x = __fmaf_rn(blo(o), blo(o), x);
            s[ci] = __fmaf_rn(bhi(o), bhi(o), x);
          }
#pragma unroll
          for (int h = 8; h; h >>= 1)
#pragma unroll
            for (int ci = 0; ci < h; ++ci) s[ci] = __fadd_rn(s[ci], s[ci + h]);
          float ss = __fadd_rn(s[0], __shfl_xor_sync(0xffffffffu, s[0], 2));
          ss = __shfl_sync(0xffffffffu, ss, lane & ~1);
          float inv = rcp_(sqrt_(ss + 1e-6f));
          if (!isk) inv = inv * (1.0f / sqrtf((float)DK));
          const float f0 = isk ? rj0 : gj0;
          const float f1 = isk ? rj1 : gj1;
          uint32_t pl[16], sc[16];
#pragma unroll
          for (int ci = 0; ci < 16; ++ci) {
            const float a = blo(r[ci]) * inv, b = bhi(r[ci]) * inv;
            pl[ci] = h2(a, b);
            sc[ci] = h2(a * f0, b * f0);
          }
#pragma unroll
          for (int t4 = 0; t4 < 4; ++t4) {
            const int row = 8 * pw + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
            stsm4(bb + rsw(row, ch), pl[4 * t4], pl[4 * t4 + 1], pl[4 * t4 + 2], pl[4 * t4 + 3]);
            if (!isk) {
              stsm4(b1_0 + off(128, 64 + row, ch), sc[4 * t4], sc[4 * t4 + 1], sc[4 * t4 + 2], sc[4 * t4 + 3]);
            } else {
              stsm4t(kt_0 + off(128, ch + (lane & 7), 8 * pw), sc[4 * t4], sc[4 * t4 + 1], sc[4 * t4 + 2], sc[4 * t4 + 3]);
            }
          }
#pragma unroll
          for (int ci = 0; ci < 16; ++ci) {
            const float a = blo(r[ci]) * inv, b = bhi(r[ci]) * inv;
            sc[ci] = h2(a * f1, b * f1);
          }
#pragma unroll
          for (int t4 = 0; t4 < 4; ++t4) {
            const int row = 8 * pw + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
            if (!isk) {
              stsm4(b1_1 + off(128, 64 + row, ch), sc[4 * t4], sc[4 * t4 + 1], sc[4 * t4 + 2], sc[4 * t4 + 3]);
            } else {
              stsm4t(kt_1 + off(128, ch + (lane & 7), 8 * pw), sc[4 * t4], sc[4 * t4 + 1], sc[4 * t4 + 2], sc[4 * t4 + 3]);
            }
          }
        }
      }
      prep_bar();
      // Shared K@K^T and Q@K^T once across both value heads.
      float ack[4][4], acq[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) ack[nt][e] = acq[nt][e] = 0.0f;
      const int j0 = 16 * (pw & 3), i0 = 32 * (pw >> 2);
      const uint32_t qbase = su32(sm + AM), kbase = su32(sm + KR);
      const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t ak[4], aq[4];
        ldsm4(ak, kbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
        ldsm4(aq, qbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t b[4];
          ldsm4(b, kbase + rsw(i0 + 16 * np + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
          hmma(ack[2 * np], ak, b[0], b[1]);
          hmma(ack[2 * np + 1], ak, b[2], b[3]);
          hmma(acq[2 * np], aq, b[0], b[1]);
          hmma(acq[2 * np + 1], aq, b[2], b[3]);
        }
      }
      prep_bar();  // every q/k read done before A0 overwrites AM
      // Emit (A0 -> AM, P0 -> st0.PM) and (A1 -> st1.B1 even 1 KiB halves, P1 -> st1.PM) directly without temp 32-reg arrays.
      {
        const int g = lane >> 2, t4 = lane & 3;
#pragma unroll 1
        for (int hd = 0; hd < 2; ++hd) {
          const float* cumh = hd ? cum1 : cum0;
          const float* beth = hd ? bet1 : bet0;
          unsigned char* sth = hd ? st1 : st0;
          const float cj[2] = {cumh[j0 + g], cumh[j0 + g + 8]}, bj[2] = {beth[j0 + g], beth[j0 + g + 8]};
          float ci[8];
#pragma unroll
          for (int m = 0; m < 8; ++m) ci[m] = cumh[i0 + 8 * (m >> 1) + 2 * t4 + (m & 1)];
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int hl = 0; hl < 2; ++hl) {
              const int j = j0 + g + 8 * hl, i = i0 + 8 * nt + 2 * t4;
              const float ex0 = expf(fminf(cj[hl] - ci[2 * nt], 0.0f));
              const float ex1 = expf(fminf(cj[hl] - ci[2 * nt + 1], 0.0f));
              const float rt0 = i <= j ? ex0 : 0.0f;
              const float rt1 = (i + 1) <= j ? ex1 : 0.0f;
              const float a0 = i < j ? bj[hl] * rt0 * ack[nt][2 * hl] : 0.0f;
              const float a1 = (i + 1) < j ? bj[hl] * rt1 * ack[nt][2 * hl + 1] : 0.0f;
              const float p0 = rt0 * acq[nt][2 * hl];
              const float p1 = rt1 * acq[nt][2 * hl + 1];
              if (hd == 0) {
                *reinterpret_cast<float2*>(sm + AM + (j * 64 + i) * 4) = make_float2(a0, a1);
              } else {
                // Disjoint from Q~_1 (which occupies odd 1024 B halves [1024..2047] of each 2048 B K-block).
                *reinterpret_cast<float2*>(st1 + B1 + (j >> 2) * 2048 + (j & 3) * 256 + i * 4) = make_float2(a0, a1);
              }
              *reinterpret_cast<uint32_t*>(sth + PM + off(64, j, i)) = h2(p0, p1);
            }
          }
        }
      }
      prep_bar();
      // Solve T and W for head 0 (signals full0 immediately so chain overlaps head 1's T and W), then head 1.
#pragma unroll 1
      for (int hd = 0; hd < 2; ++hd) {
        unsigned char* sth = hd ? st1 : st0;
        const float* cumh = hd ? cum1 : cum0;
        const float* beth = hd ? bet1 : bet0;
        if (hd == 1) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int idx = p + 256 * q;
            const int j = idx >> 4, i4 = (idx & 15) * 4;
            *reinterpret_cast<float4*>(sm + AM + (j * 64 + i4) * 4) =
                *reinterpret_cast<const float4*>(st1 + B1 + (j >> 2) * 2048 + (j & 3) * 256 + i4 * 4);
          }
          prep_bar();
        }
        solve_t_and_w_2h(sm, sth, cumh, beth, p, pw, lane);
        proxy_fence();
        prep_bar();
        if (p == 0) bar_arrive(full0 + 8 * hd);
      }
      if (c + 1 < nc && p == 0) issue_qk_hk(A, sm, c + 1, hk, inqk);
    }
  } else {
    // ---------------- chain warps: both value heads resident in TMEM (T2_SF0, T2_SF1) ----------------
    const int dv = tid;
    const uint32_t lane_off = (uint32_t)(32 * warp) << 16;
    const uint32_t tD1 = tb + lane_off + T2_D1, tSHI = tb + lane_off + T2_SHI, tSLO = tb + lane_off + T2_SLO,
                   tUHI = tb + lane_off + T2_UHI, tULO = tb + lane_off + T2_ULO;
    if (warp == 0 && nc > 0) {
      issue_v_2h(A, sm, 0, hv0, 0, dv, inv0);
      issue_v_2h(A, sm, 0, hv1, 1, dv, inv0 + 8);
    }
#pragma unroll 1
    for (int hd = 0; hd < 2; ++hd) {
      const int hv = hv0 + hd;
      const uint32_t tSF = tb + lane_off + (hd ? T2_SF1 : T2_SF0);
      uint32_t v[32];
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (int e = 0; e < 32; ++e) v[e] = __float_as_uint(A.state_in[((size_t)hv * DV + dv) * DK + 32 * q + e]);
        st32(tSF + 32 * q, v);
      }
    }
    st_wait();
    const uint32_t i128 = idesc_f16(128), i64 = idesc_f16(64);
    for (int c = 0; c < nc; ++c) {
      const int n = min(CH, rows - c * CH);
#pragma unroll 1
      for (int hd = 0; hd < 2; ++hd) {
        const int hv = hv0 + hd;
        unsigned char* st = sm + hd * STG;
        const uint32_t sf_col = hd ? T2_SF1 : T2_SF0;
        const uint32_t tSF = tb + lane_off + sf_col;
        bar_wait(full0 + 8 * hd, (uint32_t)c & 1u);
        tc_after();
        if (dv == 0 && c + 1 < nc)
          bar_expect(inv0 + 8 * hd, (uint32_t)(min(CH, rows - (c + 1) * CH) + TAPS - 1) * 256);
        uint32_t z2[CH / 2];
        back_z<NV_>(A, c * CH, n, hv, dv, z2);
        const float gl = g63[hd];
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
        tc_before();
        chain_bar();
        if (warp == 0) {
          tc_after();
          const uint32_t b1 = su32(st + B1), vt = su32(st + VT), tbm = su32(st + TB);
#pragma unroll
          for (int k = 0; k < 8; ++k) mma_t(tb + T2_D1, tb + T2_SHI + 8 * k, kdesc(b1, 128, k), i128, k > 0);
#pragma unroll
          for (int k = 0; k < 8; ++k) mma_t(tb + T2_D1, tb + T2_SLO + 8 * k, kdesc(b1, 128, k), i128, 1);
#pragma unroll
          for (int k = 0; k < 4; ++k) mma_s(tb + T2_D1, kdesc(vt, 128, k), kdesc(tbm, 64, k), i64, 1);
          commit_e(g1);
        }
        bar_wait(g1, (uint32_t)hd);
        tc_after();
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
        if (warp == 0) {
          tc_after();
          const uint32_t pm = su32(st + PM), kt = su32(st + KT);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            mma_t(tb + T2_D1 + 64, tb + T2_UHI + 8 * k, kdesc(pm, 64, k), i64, 1);
            if constexpr (!FAST_U) mma_t(tb + T2_D1 + 64, tb + T2_ULO + 8 * k, kdesc(pm, 64, k), i64, 1);
          }
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            mma_t(tb + sf_col, tb + T2_UHI + 8 * k, kdesc(kt, 128, k), i128, 1);
            if constexpr (!FAST_U) mma_t(tb + sf_col, tb + T2_ULO + 8 * k, kdesc(kt, 128, k), i128, 1);
          }
          commit_e(g2);
          commit_e(empty0 + 8 * hd);
        }
        if (c + 1 < nc) {
          const int w = 4 * (dv & 31) + warp, r2 = (c + 1) * CH;
          if (w < min(CH, rows - r2) + TAPS - 1) {
            proxy_fence();
            bulk_g2s(su32(st + WIN) + (uint32_t)w * 256,
                     A.P + (size_t)(r2 - (TAPS - 1) + w) * PW_ + 2 * NK * DK + hv * DV, 256, inv0 + 8 * hd);
          }
        }
        bar_wait(g2, (uint32_t)hd);
        tc_after();
        {
          uint32_t v[32];
          __half* yb = reinterpret_cast<__half*>(sm + YB);
          for (int h = 0; h < 2; ++h) {
            ld32(tD1 + 64 + 32 * h, v);
#pragma unroll
            for (int e = 0; e < 32; ++e) yb[(32 * h + e) * DV + dv] = __float2half_rn(__uint_as_float(v[e]));
          }
        }
        tc_before();
        chain_bar();
        if (n == CH) back_rinv<true>(A, sm, n, warp, dv & 31); else back_rinv<false>(A, sm, n, warp, dv & 31);
        chain_bar();
        if (n == CH) back_norm<true, NV_>(A, sm, c * CH, n, hv, dv, z2); else back_norm<false, NV_>(A, sm, c * CH, n, hv, dv, z2);
      }
    }
    tc_after();
#pragma unroll 1
    for (int hd = 0; hd < 2; ++hd) {
      const int hv = hv0 + hd;
      const uint32_t tSF = tb + lane_off + (hd ? T2_SF1 : T2_SF0);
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
  if (warp == 0) {
    tc_after();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(tb), "r"(512) : "memory");
  }
}
#endif
}  // namespace tg

extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v32_2h(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, const unsigned char* __restrict__ qk) {
#if TF_TG_TC
  tg::Args a{P, cs, cw, a_log, dt_bias, norm_w, eps, out, xs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
             state_in, state_out, rows, nullptr, qk};
  tg::run_v32_2h<false>(a);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(tg::THREADS, 1) tf_thor_gdn_v32_2h_fastu(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, const float* state_in, float* state_out,
    int rows, const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
    float* __restrict__ xs, const unsigned char* __restrict__ qk) {
#if TF_TG_TC
  tg::Args a{P, cs, cw, a_log, dt_bias, norm_w, eps, out, xs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
             state_in, state_out, rows, nullptr, qk};
  tg::run_v32_2h<true>(a);
#else
  __trap();
#endif
}
