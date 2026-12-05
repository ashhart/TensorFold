// Thor (sm_110a) 35B (D = 2048, S = 4, W = 8192, LOW = 256) fused prompt hyper-connection read-out on tcgen05
// (supporting both exact BF16 and OCP MXFP8 gs=32 weights) + 128-bit vectorized bit-exact write-backs.
// Included in place by thor_hc.cu (one fatbin image).
#pragma once

#include "common/rht4.cuh"

namespace th_d8 {
using th::bsig;
using th::hi;
using th::idesc_bf16;
using th::kdesc;
using th::lo;
using th::nrm;
using th::off;
using th::pack;
using th::su32;
using tf_glue::rbf;
using tf_glue::tf_sigmoid;
using tf_glue::tf_silu;
#if TF_TH_TC
using th::bar_arrive;
using th::bar_expect;
using th::bar_init;
using th::bar_wait;
using th::bulk_g2s;
using th::commit_e;
using th::ld16;
using th::ld32;
using th::mma_s;
using th::proxy_fence;
using th::tc_after;
using th::tc_before;
using th::tm_alloc;
using th::tm_dealloc;
using th::tma2d;
#endif

constexpr int D = 2048, S = 4, W = S * D, LOW = 256, NC = D / 256;
constexpr int BM = 128, BK = 64, NKB = W / BK, PERS = D / BK;  // 128 K blocks, 32 a stream
constexpr int TN0 = 256, TN1 = 16;                             // single CTA computes all 256 ACT + 4 INJ (padded to 16)
constexpr int D_B0_BYTES = TN0 * BK * 2;                       // 32,768 bytes
constexpr int D_B1_BYTES = TN1 * BK * 2;                       // 2,048 bytes
constexpr int D_TILE = D_B0_BYTES + D_B1_BYTES;                // 34,816 bytes (2,176 uint4s) per K block
constexpr int D_RAW = 0, D_A = BM * BK * 2, D_B0 = D_A + BM * BK * 2, D_B1 = D_B0 + D_B0_BYTES;
constexpr int D_STG = D_B1 + D_B1_BYTES;                       // 67,584 bytes (66 KiB, 1,024-byte aligned)
constexpr int D_STAGES = 3, D_SC = D_STAGES * D_STG;
constexpr int SC_BLK = BK * 4;                                 // 256 bytes of FP32 norm scales per K block
constexpr int D_BAR = D_SC + D_STAGES * SC_BLK;
constexpr int D_SMEM = D_BAR + 10 * 8 + 8;                     // 9 stage + 1 accf barriers + TMEM slot = 203,608 bytes
constexpr int D_THREADS = 448;                                 // sum 0-3, norm 4-11, load 12, MMA 13
static_assert(D_STG % 1024 == 0, "d8 stage raw h box at a 1,024-byte boundary");
static_assert(D_SMEM + 1024 <= 227 * 1024, "one d8 down CTA per SM");

constexpr int DB = 64, UKB = LOW / BK, NDT = D / DB;           // up: 64 dims a CTA, 4 K blocks, 32 dim tiles
constexpr int U_A = 0, U_B = BM * BK * 2, U_STG = U_B + S * DB * BK * 2;  // 49,152 bytes a stage
constexpr int U_STAGES = 2, U_BAR = U_STAGES * U_STG;
constexpr int U_HBOX = BM * DB * 2;                            // 16 KiB per-stream H box (1024B aligned)
constexpr int U_MX = 2 * U_HBOX;                               // 32 KiB: MIXED SMEM tile (disjoint from stage 0 H[0..32KiB]!)
constexpr int U_SMEM = U_BAR + 7 * 8 + 8;                      // 98,368 bytes (2 CTAs per SM)
constexpr int U_THREADS = 320;                                 // mix 0-7, load 8, MMA 9
constexpr int ACT_BLK = BM * BK * 2;                           // 16 KiB per tiled act block
constexpr int U_TILE = S * DB * BK * 2;                        // 32 KiB per pre-tiled up block
constexpr int UP_TILES = NDT * UKB;                            // 128 tiles
static_assert(2 * (U_SMEM + 1024) <= 228 * 1024, "two d8 up CTAs per SM");

__device__ __forceinline__ float rinv_of(const float* PSS, int r, int st, float eps) {
  float total = 0.0f;
#pragma unroll
  for (int c = 0; c < NC; ++c) total = __fadd_rn(total, PSS[((long long)r * NC + c) * S + st]);
  return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, (float)D), eps)));
}

// Exact bit-identical warp reduction for a 256-col slice when 32 lanes each hold 8 consecutive bf16^2 values.
// Matches glue._hc_writeback's 8-warp butterfly (xor 16, 8, 4, 2, 1) + warp-order sum bit for bit.
__device__ __forceinline__ float slice_sum_vec8(const float (&ss)[8]) {
  constexpr unsigned FULL = 0xffffffffu;
  float u[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float t = __fadd_rn(ss[e], __shfl_xor_sync(FULL, ss[e], 2));  // xor 16 in 32-col warp
    u[e] = __fadd_rn(t, __shfl_xor_sync(FULL, t, 1));                   // xor 8 in 32-col warp
  }
  const float v0 = __fadd_rn(u[0], u[4]);
  const float v1 = __fadd_rn(u[1], u[5]);
  const float v2 = __fadd_rn(u[2], u[6]);
  const float v3 = __fadd_rn(u[3], u[7]);
  const float wsum = __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) total = __fadd_rn(total, __shfl_sync(FULL, wsum, 4 * w));
  return total;
}

#if TF_TH_TC
__device__ __forceinline__ void tma2d_evict(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t b) {
  const uint64_t hint = 0x12F0000000000000ULL;  // L2::evict_first
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(b), "l"(hint)
      : "memory");
}
__device__ __forceinline__ void st_cs_v4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint32_t f2bf2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ uint32_t mul_bf2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ void e4m3_to_bf16x2_pair(uint32_t word, uint32_t& p0, uint32_t& p1) {
  asm("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\t"
      "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\tcvt.rn.bf16x2.e4m3x2 %1, hi;\n\t}"
      : "=r"(p0), "=r"(p1)
      : "r"(word));
}

__device__ __forceinline__ uint32_t scale_bf16x2_slow(uint32_t bf2, uint32_t e) {
  if (e == 255u) return 0x7fc07fc0u;
  const int sh = static_cast<int>(e) - 127;
  const float a = ldexpf(__uint_as_float(bf2 << 16), sh);
  const float b = ldexpf(__uint_as_float(bf2 & 0xFFFF0000u), sh);
  return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}
#endif

__device__ __forceinline__ void tile_bf16_impl(const uint32_t* __restrict__ P, uint4* __restrict__ OUT, int up, int n_rows) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (!up) {
    constexpr int PER_KB = (TN0 + TN1) * 8;  // 2,176 uint4s per K block
    if (c >= NKB * PER_KB) return;
    const int kb = c / PER_KB, q = c - kb * PER_KB;
    int n, kgrp;
    if (q < TN0 * 8) {
      kgrp = q / TN0;
      n = q - kgrp * TN0;
    } else {
      const int q1 = q - TN0 * 8;
      kgrp = q1 / TN1;
      n = TN0 + (q1 - kgrp * TN1);
    }
    if (n >= n_rows) {
      OUT[c] = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const int ntile = n >> 6, jj = (n >> 3) & 7, rr = n & 7, kt = kgrp >> 1, half = kgrp & 1;
    const uint32_t* src = P + ((((long long)(ntile * NKB + kb) * 8 + jj) * 4 + kt) * 32 + rr * 4) * 2 + half;
    OUT[c] = make_uint4(src[0], src[2], src[4], src[6]);
  } else {
    constexpr int TOTAL = UP_TILES * S * 8 * DB;  // 262,144 uint4s
    if (c >= TOTAL) return;
    const int t = c >> 9, q = c & 511, kgrp = q >> 6, r = q & 63;
    const int s = t & 3, jk = t >> 2, kb = jk & 3, jt = jk >> 2;
    const int n = s * D + jt * DB + r;
    const int ntile = n >> 6, jj = (n >> 3) & 7, rr = n & 7, kt = kgrp >> 1, half = kgrp & 1;
    const uint32_t* src = P + ((((long long)(ntile * UKB + kb) * 8 + jj) * 4 + kt) * 32 + rr * 4) * 2 + half;
    OUT[c] = make_uint4(src[0], src[2], src[4], src[6]);
  }
}

__device__ __forceinline__ void tile_mx8_impl(const uint8_t* __restrict__ CODES, const uint8_t* __restrict__ SCALES,
                                              uint4* __restrict__ OUT, int up, int n_rows) {
#if TF_TH_TC
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int q = id & 3, grp4 = id >> 2;
  int kb, n, h, KG;
  long long out_idx;
  if (!up) {
    constexpr int GRP_PER_KB = (TN0 + TN1) * 2;  // 544 groups of 4 threads per K block
    if (grp4 >= NKB * GRP_PER_KB) return;
    kb = grp4 / GRP_PER_KB;
    const int rem = grp4 - kb * GRP_PER_KB;
    n = rem >> 1;
    h = rem & 1;
    KG = NKB;
    const int kgrp = h * 4 + q;
    out_idx = (n < TN0) ? ((long long)kb * (TN0 + TN1) * 8 + (long long)kgrp * TN0 + n)
                        : ((long long)kb * (TN0 + TN1) * 8 + (long long)TN0 * 8 + (long long)kgrp * TN1 + (n - TN0));
  } else {
    constexpr int TOTAL_GRP = UP_TILES * S * DB * 2;  // 65,536 groups of 4 threads
    if (grp4 >= TOTAL_GRP) return;
    const int t = grp4 >> 7, rem = grp4 & 127;
    const int r = rem >> 1;
    h = rem & 1;
    const int s = t & 3, jk = t >> 2;
    kb = jk & 3;
    const int jt = jk >> 2;
    n = s * D + jt * DB + r;
    KG = UKB;
    const int kgrp = h * 4 + q;
    out_idx = (long long)t * 512 + (long long)kgrp * DB + r;
  }
  const bool valid = n < n_rows;
  const int ns = valid ? n : 0;
  const int ntile = ns >> 6, a = (ns >> 3) & 7, rr = ns & 7, lane = rr * 4 + q;
  const long long tg = (long long)ntile * KG + kb;
  const long long code_idx = (((tg * 8 + a) * 32 + lane) * 2) + h;
  const uint2 w = reinterpret_cast<const uint2*>(CODES)[code_idx];
  const uint32_t e = SCALES[(tg * 64 + (ns & 63)) * 2 + h];
  uint32_t r0, r1, r2, r3;
  e4m3_to_bf16x2_pair(w.x, r0, r1);
  e4m3_to_bf16x2_pair(w.y, r2, r3);
  if (e >= 10u && e <= 246u) {
    const uint32_t sc2 = (e << 7) | (e << 23);
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r0) : "r"(sc2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r1) : "r"(sc2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r2) : "r"(sc2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r3) : "r"(sc2));
  } else {
    r0 = scale_bf16x2_slow(r0, e);
    r1 = scale_bf16x2_slow(r1, e);
    r2 = scale_bf16x2_slow(r2, e);
    r3 = scale_bf16x2_slow(r3, e);
  }
  constexpr unsigned mask = 0xffffffffu;
  const uint32_t u0 = __shfl_xor_sync(mask, (q & 1) ? r0 : r1, 1);
  const uint32_t u2 = __shfl_xor_sync(mask, (q & 1) ? r2 : r3, 1);
  if (q & 1) { r0 = u0; r2 = u2; } else { r1 = u0; r3 = u2; }
  const uint32_t v0 = __shfl_xor_sync(mask, (q & 2) ? r0 : r2, 2);
  const uint32_t v1 = __shfl_xor_sync(mask, (q & 2) ? r1 : r3, 2);
  if (q & 2) { r0 = v0; r1 = v1; } else { r2 = v0; r3 = v1; }
  OUT[out_idx] = valid ? make_uint4(r0, r1, r2, r3) : make_uint4(0u, 0u, 0u, 0u);
#else
  __trap();
#endif
}

__device__ __forceinline__ void tile_rht4_impl(const uint8_t* __restrict__ CODES, const uint8_t* __restrict__ SCALES,
                                               const float* __restrict__ ROW_SCALES, uint4* __restrict__ OUT,
                                               int up, int n_rows) {
#if TF_TH_TC
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int c = id & 3, grp4 = id >> 2;
  int kb, n, KG;
  long long out0_idx, out1_idx;
  if (!up) {
    constexpr int GRP_PER_KB = TN0 + TN1;  // 272 rows per K block (multiple of 8 -> exact warp multiple)
    if (grp4 >= NKB * GRP_PER_KB) return;
    kb = grp4 / GRP_PER_KB;
    n = grp4 - kb * GRP_PER_KB;
    KG = NKB;
    if (n < TN0) {
      out0_idx = (long long)kb * (TN0 + TN1) * 8 + (long long)c * TN0 + n;
      out1_idx = (long long)kb * (TN0 + TN1) * 8 + (long long)(c + 4) * TN0 + n;
    } else {
      const int n1 = n - TN0;
      out0_idx = (long long)kb * (TN0 + TN1) * 8 + (long long)TN0 * 8 + (long long)c * TN1 + n1;
      out1_idx = (long long)kb * (TN0 + TN1) * 8 + (long long)TN0 * 8 + (long long)(c + 4) * TN1 + n1;
    }
  } else {
    constexpr int TOTAL_GRP = UP_TILES * S * DB;  // 32,768 groups of 4 threads
    if (grp4 >= TOTAL_GRP) return;
    const int t = grp4 >> 6, r = grp4 & 63;
    const int s = t & 3, jk = t >> 2;
    kb = jk & 3;
    const int jt = jk >> 2;
    n = s * D + jt * DB + r;
    KG = UKB;
    out0_idx = (long long)t * 512 + (long long)c * DB + r;
    out1_idx = (long long)t * 512 + (long long)(c + 4) * DB + r;
  }
  const bool valid = n < n_rows;
  const int ns = valid ? n : 0;
  const int ntile = ns >> 6, a = (ns >> 3) & 7, rr = ns & 7, lane = rr * 4 + c;
  const long long tg = (long long)ntile * KG + kb;
  const long long code_idx = (tg * 8 + a) * 32 + lane;
  const uint2 w = reinterpret_cast<const uint2*>(CODES)[code_idx];
  const uint32_t sc4 = reinterpret_cast<const uint32_t*>(SCALES)[tg * 64 + (ns & 63)];
  const float rs = valid ? ROW_SCALES[ns] : 0.0f;
  uint4 out0, out1;
  tf_rht4::unpack_inv_rht64_4lane_bf16(w, sc4, rs, kb, c, out0, out1);
  OUT[out0_idx] = valid ? out0 : make_uint4(0u, 0u, 0u, 0u);
  OUT[out1_idx] = valid ? out1 : make_uint4(0u, 0u, 0u, 0u);
#else
  __trap();
#endif
}

__device__ __forceinline__ void down_impl(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                          const float* __restrict__ SCALE, const uint4* __restrict__ WT,
                                          uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ,
                                          float4* __restrict__ RINV, int M, float eps, int N,
                                          const CUtensorMap* tmh) {
#if TF_TH_TC
  (void)H;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x, m0 = rt * BM;
  const uint32_t base = su32(sm);
  const uint32_t full = base + D_BAR, aready = full + 8 * D_STAGES, empty = aready + 8 * D_STAGES;
  const uint32_t accf = empty + 8 * D_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + D_BAR + 10 * 8);
  if (tid == 0) {
    for (int i = 0; i < D_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(aready + 8 * i, 256);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 13) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 12) {
    if (lane == 0) {
      for (int kb = 0; kb < NKB; ++kb) {
        const int st = kb % D_STAGES;
        bar_wait(empty + 8 * st, ((kb / D_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * D_STG;
        bar_expect(full + 8 * st, BM * BK * 2 + D_TILE + SC_BLK);
        tma2d(stg + D_RAW, tmh, kb * BK, m0, full + 8 * st);
        bulk_g2s(stg + D_B0, WT + (long long)kb * (D_TILE / 16), D_TILE, full + 8 * st);
        bulk_g2s(base + D_SC + st * SC_BLK, SCALE + kb * BK, SC_BLK, full + 8 * st);
      }
    }
  } else if (warp == 13) {
    const uint32_t id256 = idesc_bf16(TN0), id16 = idesc_bf16(TN1);
    const bool do_inj = N > LOW;
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % D_STAGES;
      bar_wait(aready + 8 * st, (kb / D_STAGES) & 1);
      tc_after();
      const uint32_t stg = base + st * D_STG;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint64_t ad = kdesc(stg + D_A, BM, s);
        const uint32_t acc = (kb > 0 || s > 0) ? 1u : 0u;
        mma_s(tm, ad, kdesc(stg + D_B0, TN0, s), id256, acc);
        if (do_inj) mma_s(tm + TN0, ad, kdesc(stg + D_B1, TN1, s), id16, acc);
      }
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else if (warp >= 4) {
    const int p = tid - 128, r = p & 127, kh = p >> 7, row = m0 + r;
    const bool ok = row < M;
    float ri[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) ri[s] = ok ? rinv_of(PSS, row, s, eps) : 0.0f;
    if (ok && kh == 0) RINV[row] = make_float4(ri[0], ri[1], ri[2], ri[3]);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % D_STAGES, sx = kb / PERS;
      const float rv = sx == 0 ? ri[0] : sx == 1 ? ri[1] : sx == 2 ? ri[2] : ri[3];
      const float4* sc = reinterpret_cast<const float4*>(sm + D_SC + st * SC_BLK) + kh * 8;
      bar_wait(full + 8 * st, (kb / D_STAGES) & 1);
      const unsigned char* raw = sm + st * D_STG + D_RAW + r * 128;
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
  } else {
    const int r = tid, row = m0 + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 8; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = 32 * c + 8 * g;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = rbf(__fmul_rn(rbf(__uint_as_float(u[8 * g + i])), 0.25f));
        uint4 o;
        o.x = pack(rbf(tf_silu(v[0])), rbf(tf_silu(v[1])));
        o.y = pack(rbf(tf_silu(v[2])), rbf(tf_silu(v[3])));
        o.z = pack(rbf(tf_silu(v[4])), rbf(tf_silu(v[5])));
        o.w = pack(rbf(tf_silu(v[6])), rbf(tf_silu(v[7])));
        ACT[((long long)(rt * UKB + col0 / BK) * ACT_BLK + off(BM, r, col0 % BK)) / 16] = o;
      }
    }
    if (N > LOW) {
      uint32_t v16[16];
      ld16(tl + TN0, v16);
      if (row < M) {
#pragma unroll
        for (int i = 0; i < S; ++i) {
          if (LOW + i < N) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
          }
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

__device__ __forceinline__ void upmix_impl(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                           const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                           __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM, int M,
                                           const CUtensorMap* tmh) {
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
  if (warp == 8) {
    if (lane == 0) {
      for (int kb = 0; kb < UKB; ++kb) {
        const int st = kb % U_STAGES;
        bar_wait(empty + 8 * st, ((kb / U_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * U_STG;
        bar_expect(full + 8 * st, ACT_BLK + U_TILE);
        bulk_g2s(stg + U_A, ACT + (long long)(rt * UKB + kb) * (ACT_BLK / 16), ACT_BLK, full + 8 * st);
        bulk_g2s(stg + U_B, WT + (long long)(jt * UKB + kb) * (U_TILE / 16), U_TILE, full + 8 * st);
      }
      // UKB=4 (even): stage 0 last used at kb=2 (phase 1), stage 1 last used at kb=3 (phase 1).
      bar_wait(empty + 8 * 0, 1);
      bar_expect(hready + 0, 2 * U_HBOX);
      tma2d_evict(base + 0 * U_HBOX, tmh, 0 * D + jt * DB, m0, hready + 0);
      tma2d_evict(base + 1 * U_HBOX, tmh, 1 * D + jt * DB, m0, hready + 0);
      bar_wait(empty + 8 * 1, 1);
      bar_expect(hready + 8, 2 * U_HBOX);
      tma2d_evict(base + U_STG + 0 * U_HBOX, tmh, 2 * D + jt * DB, m0, hready + 8);
      tma2d_evict(base + U_STG + 1 * U_HBOX, tmh, 3 * D + jt * DB, m0, hready + 8);
    }
  } else if (warp == 9) {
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
  } else {
    const int q = warp & 3, g = warp >> 2, r = q * 32 + lane, row = m0 + r, d0 = jt * DB + 32 * g;
    const bool ok = row < M;
    const float4 ri4 = ok ? __ldg(RINV + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
        const unsigned char* h_row = sm + (s < 2 ? s * U_HBOX : U_STG + (s - 2) * U_HBOX) + r * 128;
        const uint4 hv[2] = {*reinterpret_cast<const uint4*>(h_row + sw0),
                             *reinterpret_cast<const uint4*>(h_row + sw1)};
        const uint32_t hw[8] = {hv[0].x, hv[0].y, hv[0].z, hv[0].w, hv[1].x, hv[1].y, hv[1].z, hv[1].w};
        const float4* sc = reinterpret_cast<const float4*>(SCALE + s * D + d);
        const float4 sc0 = __ldg(sc + 0), sc1 = __ldg(sc + 1), sc2 = __ldg(sc + 2), sc3 = __ldg(sc + 3);
        const float scf[16] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w,
                               sc2.x, sc2.y, sc2.z, sc2.w, sc3.x, sc3.y, sc3.z, sc3.w};
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const uint32_t nv2 = f2bf2(nrm(lo(hw[p]), ri[s], scf[2 * p]), nrm(hi(hw[p]), ri[s], scf[2 * p + 1]));
          const uint32_t a2 = f2bf2(__uint_as_float(a[2 * p]), __uint_as_float(a[2 * p + 1]));
          // Exhaustively verified on sm_110a: 0 diffs across all 65,533 BF16 inputs outside [-88.5, -87.5] (1e-38).
          const uint32_t sg2 = f2bf2(__fdividef(1.0f, __fadd_rn(1.0f, __expf(-lo(a2)))),
                                     __fdividef(1.0f, __fadd_rn(1.0f, __expf(-hi(a2)))));
          const uint32_t pr2 = mul_bf2(sg2, nv2);
          tot[2 * p] = __fadd_rn(tot[2 * p], lo(pr2));
          tot[2 * p + 1] = __fadd_rn(tot[2 * p + 1], hi(pr2));
        }
      }
      uint32_t mp[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        mp[p] = f2bf2(__fmul_rn(tot[2 * p], 0.25f), __fmul_rn(tot[2 * p + 1], 0.25f));
        xs = __fadd_rn(xs, lo(mp[p]));
        xs = __fadd_rn(xs, hi(mp[p]));
      }
      *reinterpret_cast<uint4*>(mx_row + sw0) = make_uint4(mp[0], mp[1], mp[2], mp[3]);
      *reinterpret_cast<uint4*>(mx_row + sw1) = make_uint4(mp[4], mp[5], mp[6], mp[7]);
    }
    if (ok) XSM[(long long)row * (D / 32) + d0 / 32] = xs;
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    const int cc = tid & 7, r0 = tid >> 3;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int rr = r0 + step * 32;
      if (m0 + rr < M) {
        const uint4 v = *reinterpret_cast<const uint4*>(sm + U_MX + rr * 128 + ((cc ^ (rr & 7)) << 4));
        st_cs_v4(MIXED + (long long)(m0 + rr) * D + jt * DB + cc * 8, v);
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 9) tm_dealloc(tm, 256);
#endif
}

template <int MODE, bool Y16 = false>
__device__ __forceinline__ void wb_vec_impl(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                            const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                            const float* __restrict__ Y, const float* __restrict__ WTS, long long RS,
                                            int WORLD, int TOPK, int SLOTS, int ZERO) {
  const int r = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int d0 = c * 256 + lane * 8;
  const long long at0 = (long long)r * W + d0;
  uint4 hraw[S];
#pragma unroll
  for (int s = 0; s < S; ++s) hraw[s] = *reinterpret_cast<const uint4*>(H + at0 + (long long)s * D);
  float br[8];
  if constexpr (MODE == 4) {
    const float4 a0 = *reinterpret_cast<const float4*>(BR + (long long)r * D + d0);
    const float4 a1 = *reinterpret_cast<const float4*>(BR + (long long)r * D + d0 + 4);
    br[0] = a0.x; br[1] = a0.y; br[2] = a0.z; br[3] = a0.w;
    br[4] = a1.x; br[5] = a1.y; br[6] = a1.z; br[7] = a1.w;
    for (int k = 1; k < WORLD - ZERO; ++k) {
      const float4 b0 = *reinterpret_cast<const float4*>(BR + k * RS + (long long)r * D + d0);
      const float4 b1 = *reinterpret_cast<const float4*>(BR + k * RS + (long long)r * D + d0 + 4);
      br[0] = __fadd_rn(br[0], b0.x); br[1] = __fadd_rn(br[1], b0.y);
      br[2] = __fadd_rn(br[2], b0.z); br[3] = __fadd_rn(br[3], b0.w);
      br[4] = __fadd_rn(br[4], b1.x); br[5] = __fadd_rn(br[5], b1.y);
      br[6] = __fadd_rn(br[6], b1.z); br[7] = __fadd_rn(br[7], b1.w);
    }
    if (ZERO) {
#pragma unroll
      for (int e = 0; e < 8; ++e) br[e] = __fadd_rn(br[e], 0.0f);
    }
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) br[e] = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
      const long long at = (long long)r * SLOTS + k;
      const float wt = __ldg(WTS + at);
      if constexpr (Y16) {
        const uint4 yv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D + d0);
        br[0] = __fmaf_rn(lo(yv.x), wt, br[0]); br[1] = __fmaf_rn(hi(yv.x), wt, br[1]);
        br[2] = __fmaf_rn(lo(yv.y), wt, br[2]); br[3] = __fmaf_rn(hi(yv.y), wt, br[3]);
        br[4] = __fmaf_rn(lo(yv.z), wt, br[4]); br[5] = __fmaf_rn(hi(yv.z), wt, br[5]);
        br[6] = __fmaf_rn(lo(yv.w), wt, br[6]); br[7] = __fmaf_rn(hi(yv.w), wt, br[7]);
      } else {
        const float4 y0 = *reinterpret_cast<const float4*>(Y + at * D + d0);
        const float4 y1 = *reinterpret_cast<const float4*>(Y + at * D + d0 + 4);
        br[0] = __fmaf_rn(y0.x, wt, br[0]); br[1] = __fmaf_rn(y0.y, wt, br[1]);
        br[2] = __fmaf_rn(y0.z, wt, br[2]); br[3] = __fmaf_rn(y0.w, wt, br[3]);
        br[4] = __fmaf_rn(y1.x, wt, br[4]); br[5] = __fmaf_rn(y1.y, wt, br[5]);
        br[6] = __fmaf_rn(y1.z, wt, br[6]); br[7] = __fmaf_rn(y1.w, wt, br[7]);
      }
    }
    const long long at = (long long)r * SLOTS + TOPK;
    const float wt = __ldg(WTS + at);
    const float* sh_src = BR != nullptr ? (BR + (long long)r * D + d0) : (Y + at * D + d0);
    const float4 s0 = *reinterpret_cast<const float4*>(sh_src);
    const float4 s1 = *reinterpret_cast<const float4*>(sh_src + 4);
    br[0] = __fmaf_rn(s0.x, wt, br[0]); br[1] = __fmaf_rn(s0.y, wt, br[1]);
    br[2] = __fmaf_rn(s0.z, wt, br[2]); br[3] = __fmaf_rn(s0.w, wt, br[3]);
    br[4] = __fmaf_rn(s1.x, wt, br[4]); br[5] = __fmaf_rn(s1.y, wt, br[5]);
    br[6] = __fmaf_rn(s1.z, wt, br[6]); br[7] = __fmaf_rn(s1.w, wt, br[7]);
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) br[e] = rbf(br[e]);
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float iv = __bfloat162float(__ldg(INJ + r * S + s));
    float hv[8], ss[8];
    hv[0] = rbf(__fmaf_rn(br[0], iv, lo(hraw[s].x))); hv[1] = rbf(__fmaf_rn(br[1], iv, hi(hraw[s].x)));
    hv[2] = rbf(__fmaf_rn(br[2], iv, lo(hraw[s].y))); hv[3] = rbf(__fmaf_rn(br[3], iv, hi(hraw[s].y)));
    hv[4] = rbf(__fmaf_rn(br[4], iv, lo(hraw[s].z))); hv[5] = rbf(__fmaf_rn(br[5], iv, hi(hraw[s].z)));
    hv[6] = rbf(__fmaf_rn(br[6], iv, lo(hraw[s].w))); hv[7] = rbf(__fmaf_rn(br[7], iv, hi(hraw[s].w)));
    *reinterpret_cast<uint4*>(HOUT + at0 + (long long)s * D) =
        make_uint4(pack(hv[0], hv[1]), pack(hv[2], hv[3]), pack(hv[4], hv[5]), pack(hv[6], hv[7]));
#pragma unroll
    for (int e = 0; e < 8; ++e) ss[e] = __fmul_rn(hv[e], hv[e]);
    const float total = slice_sum_vec8(ss);
    if (lane == 0) PSS[((long long)r * NC + c) * S + s] = total;
  }
}

__device__ __forceinline__ void y16_widen_impl(float* Y, int SLOTS) {
  const long long at = (long long)blockIdx.x * SLOTS + blockIdx.y;
  const int d0 = threadIdx.x * 8;
  const uint4 raw = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D + d0);
  const float4 f0 = make_float4(lo(raw.x), hi(raw.x), lo(raw.y), hi(raw.y));
  const float4 f1 = make_float4(lo(raw.z), hi(raw.z), lo(raw.w), hi(raw.w));
  __syncthreads();
  *reinterpret_cast<float4*>(Y + at * D + d0) = f0;
  *reinterpret_cast<float4*>(Y + at * D + d0 + 4) = f1;
}

}  // namespace th_d8

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_tile_d8_bf16(const uint32_t* __restrict__ P, uint4* __restrict__ OUT, int up, int n_rows) {
  th_d8::tile_bf16_impl(P, OUT, up, n_rows);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_tile_d8_mx8(const uint8_t* __restrict__ CODES, const uint8_t* __restrict__ SCALES,
                           uint4* __restrict__ OUT, int up, int n_rows) {
  th_d8::tile_mx8_impl(CODES, SCALES, OUT, up, n_rows);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_tile_d8_rht4(const uint8_t* __restrict__ CODES, const uint8_t* __restrict__ SCALES,
                            const float* __restrict__ ROW_SCALES, uint4* __restrict__ OUT, int up, int n_rows) {
  th_d8::tile_rht4_impl(CODES, SCALES, ROW_SCALES, OUT, up, n_rows);
}

extern "C" __global__ void __launch_bounds__(th_d8::D_THREADS, 1)
    tf_thor_hc_down_d8(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,
                       const uint4* __restrict__ WT, uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ,
                       float4* __restrict__ RINV, int M, float eps, int N, const __grid_constant__ CUtensorMap tmh) {
  th_d8::down_impl(H, PSS, SCALE, WT, ACT, INJ, RINV, M, eps, N, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                        const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                        __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM, int M,
                        const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_impl(ACT, WT, RINV, SCALE, MIXED, XSM, M, &tmh);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_slices_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR,
                            const __nv_bfloat16* INJ, long long RS, int WORLD, int ZERO) {
  th_d8::wb_vec_impl<4, false>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, RS, WORLD, 0, 1, ZERO);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_moe_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
                         const float* Y, const float* WTS, int TOPK, int SLOTS, const float* SH) {
  th_d8::wb_vec_impl<2, false>(H, HOUT, PSS, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_moe16_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
                           const float* Y, const float* WTS, int TOPK, int SLOTS, const float* SH) {
  th_d8::wb_vec_impl<2, true>(H, HOUT, PSS, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0);
}

extern "C" __global__ void __launch_bounds__(256) tf_thor_hc_y16_widen_d8(float* Y, int SLOTS) {
  th_d8::y16_widen_impl(Y, SLOTS);
}
