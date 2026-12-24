// Muse Glimmer 1.5 SiOQ v0.9.8 Metal 3.2 simdgroup_matrix prefill kernels.
#include "mg_common.h"
#include "mg_sioq_common.h"

// HI6 + 64B int8 LUT Metal 3.2 simdgroup_matrix Prefill (BM=32, BN=64, BK=32, 4 SGs). Double-buffered staging (15,232
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hi6_lut64_prefill_simd(
    const device int8_t*     act_i8        [[buffer(0)]],
    const device float*      act_scales_b  [[buffer(1)]],
    const device uint8_t*    codes         [[buffer(2)]],
    const device uint8_t*    scales_packed [[buffer(3)]],
    device float*            out_C         [[buffer(4)]],
    constant MgSioqV09GemmArgs& a            [[buffer(5)]],
    uint3 tgid                             [[threadgroup_position_in_grid]],
    uint  sg                               [[simdgroup_index_in_threadgroup]],
    uint  lane                             [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 32u;
  if (row0 >= a.M || col0 >= a.N || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint nb = a.K >> 7u;
  const uint kt_total = nb * 4u;
  const uint tid = sg * 32u + lane;
  const uint tm = (sg >> 1u) * 16u;  // 0 or 16
  const uint tn = (sg & 1u) * 32u;   // 0 or 32

  threadgroup half  tg_a[2][32 * 32];
  threadgroup half  tg_w[2][64 * 32];
  threadgroup float tg_as[2][32];
  threadgroup float tg_ws[2][64];
  threadgroup half  tg_lut[64];
  threadgroup float tg_s[4 * 128];

  const device int8_t* lut_dev = reinterpret_cast<const device int8_t*>(scales_packed);
  const device half*   scales_f16 = reinterpret_cast<const device half*>(scales_packed + 64u);
  if (tid < 64u) tg_lut[tid] = half(lut_dev[tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Prologue: load tile kt = 0 (kb=0, sub=0) and scales for kb=0.
  mg_sioq_load_a_tile32x32(act_i8, tg_a[0], row0, a.M, a.K, 0u, tid);
  mg_sioq_load_hi6_w_tile64x32(codes, tg_lut, tg_w[0], col0, a.N, a.K, 0u, 0u, tid);
  if (tid < 32u) tg_as[0][tid] = (row0 + tid < a.M) ? act_scales_b[size_t(row0 + tid) * nb] : 0.0f;
  if (tid < 64u) tg_ws[0][tid] = (col0 + tid < a.N) ? float(scales_f16[size_t(col0 + tid) * nb]) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 blk_acc[2][4];
  float f_acc[2][2][4];
  HINT_UNROLL
  for (uint r = 0u; r < 2u; ++r) {
    HINT_UNROLL
    for (uint ch = 0u; ch < 2u; ++ch) {
      HINT_UNROLL
      for (uint i = 0u; i < 4u; ++i) f_acc[r][ch][i] = 0.0f;
    }
  }

  threadgroup float* st = tg_s + sg * 128u;
  for (uint kt = 0u; kt < kt_total; ++kt) {
    const uint buf = kt & 1u;
    const uint kb  = kt >> 2u;
    const uint sub = kt & 3u;
    const uint ab  = kb & 1u;

    // Prefetch next BK=32 tile into disjoint double-buffer slot.
    if (kt + 1u < kt_total) {
      const uint kt_n  = kt + 1u;
      const uint buf_n = kt_n & 1u;
      const uint kb_n  = kt_n >> 2u;
      const uint sub_n = kt_n & 3u;
      mg_sioq_load_a_tile32x32(act_i8, tg_a[buf_n], row0, a.M, a.K, kt_n * 32u, tid);
      mg_sioq_load_hi6_w_tile64x32(codes, tg_lut, tg_w[buf_n], col0, a.N, a.K, kb_n, sub_n, tid);
      if (sub_n == 0u) {
        const uint ab_n = kb_n & 1u;
        if (tid < 32u) tg_as[ab_n][tid] = (row0 + tid < a.M) ? act_scales_b[size_t(row0 + tid) * nb + kb_n] : 0.0f;
        if (tid < 64u) tg_ws[ab_n][tid] = (col0 + tid < a.N) ? float(scales_f16[size_t(col0 + tid) * nb + kb_n]) : 0.0f;
      }
    }

    if (sub == 0u) {
      HINT_UNROLL
      for (uint r = 0u; r < 2u; ++r) {
        HINT_UNROLL
        for (uint c = 0u; c < 4u; ++c) blk_acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
    }

    HINT_UNROLL
    for (uint ks8 = 0u; ks8 < 32u; ks8 += 8u) {
      simdgroup_half8x8 ma0, ma1;
      simdgroup_load(ma0, tg_a[buf] + (tm + 0u) * 32u + ks8, 32u);
      simdgroup_load(ma1, tg_a[buf] + (tm + 8u) * 32u + ks8, 32u);
      HINT_UNROLL
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_half8x8 mb;
        simdgroup_load(mb, tg_w[buf] + (tn + c * 8u) * 32u + ks8, 32u, ulong2(0u), true);
        simdgroup_multiply_accumulate(blk_acc[0][c], ma0, mb, blk_acc[0][c]);
        simdgroup_multiply_accumulate(blk_acc[1][c], ma1, mb, blk_acc[1][c]);
      }
    }

    if (sub == 3u) {
      HINT_UNROLL
      for (uint r = 0u; r < 2u; ++r) {
        HINT_UNROLL
        for (uint ch = 0u; ch < 2u; ++ch) {
          simdgroup_store(blk_acc[r][ch * 2u + 0u], st, 16u);
          simdgroup_store(blk_acc[r][ch * 2u + 1u], st + 8u, 16u);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          HINT_UNROLL
          for (uint i = 0u; i < 4u; ++i) {
            const uint idx = lane + i * 32u;
            const uint lr = idx >> 4u;
            const uint lc = idx & 15u;
            f_acc[r][ch][i] += (st[idx] * tg_as[ab][tm + r * 8u + lr]) * tg_ws[ab][tn + ch * 16u + lc];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  HINT_UNROLL
  for (uint r = 0u; r < 2u; ++r) {
    HINT_UNROLL
    for (uint ch = 0u; ch < 2u; ++ch) {
      HINT_UNROLL
      for (uint i = 0u; i < 4u; ++i) {
        const uint idx = lane + i * 32u;
        const uint rr = row0 + tm + r * 8u + (idx >> 4u);
        const uint cc = col0 + tn + ch * 16u + (idx & 15u);
        if (rr < a.M && cc < a.N) {
          out_C[size_t(rr) * a.N + cc] = f_acc[r][ch][i];
        }
      }
    }
  }
}

// HSQ4_GAUSS_G16 Metal 3.2 simdgroup_matrix Prefill (BM=32, BN=64, BK=32, 4 SGs). Supports both I8_BLK128 (per-128 blo
template <bool BLK128>
inline void mg_sioq_hsq4_g16_prefill_simd_impl(
    const device int8_t*     act_i8,
    const device float*      act_scales,
    const device uint8_t*    hsq_codes,
    const device uint8_t*    hsq_scales,
    device float*            out_C,
    constant MgSioqHsq4Args& a,
    threadgroup half*        tg_a0,
    threadgroup half*        tg_a1,
    threadgroup half*        tg_w0,
    threadgroup half*        tg_w1,
    threadgroup half*        tg_tab,
    threadgroup float*       tg_s,
    threadgroup float*       tg_as_buf,
    uint3 tgid,
    uint  sg,
    uint  lane) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 32u;
  if (row0 >= a.M || col0 >= a.N || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint nb = a.K >> 7u;
  const uint kt_total = nb * 4u;
  const uint tid = sg * 32u + lane;
  const uint tm = (sg >> 1u) * 16u;  // 0 or 16
  const uint tn = (sg & 1u) * 32u;   // 0 or 32

  threadgroup half* tg_a[2] = { tg_a0, tg_a1 };
  threadgroup half* tg_w[2] = { tg_w0, tg_w1 };

  tg_tab[tid]        = half(MG_SIOQ_HSQ4_G16_TAB[tid]);
  tg_tab[tid + 128u] = half(MG_SIOQ_HSQ4_G16_TAB[tid + 128u]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device half*    super_f16 = reinterpret_cast<const device half*>(hsq_scales);
  const device uint8_t* sub_u4    = hsq_scales + size_t(a.N) * 2u;

  // Prologue: load tile kt = 0 (kb=0, sub=0) and (if BLK128) act scales for kb=0.
  mg_sioq_load_a_tile32x32(act_i8, tg_a[0], row0, a.M, a.K, 0u, tid);
  mg_sioq_load_hsq4_w_tile64x32(hsq_codes, sub_u4, tg_tab, tg_w[0], col0, a.N, a.K, 0u, 0u, tid);
  if (BLK128) {
    if (tid < 32u) tg_as_buf[tid] = (row0 + tid < a.M) ? act_scales[size_t(row0 + tid) * nb] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 acc[2][4];
  if (!BLK128) {
    HINT_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      HINT_UNROLL
      for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  float f_acc[2][2][4];
  if (BLK128) {
    HINT_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      HINT_UNROLL
      for (uint ch = 0u; ch < 2u; ++ch) {
        HINT_UNROLL
        for (uint i = 0u; i < 4u; ++i) f_acc[r][ch][i] = 0.0f;
      }
    }
  }

  threadgroup float* st = tg_s + sg * 128u;
  for (uint kt = 0u; kt < kt_total; ++kt) {
    const uint buf = kt & 1u;
    const uint kb  = kt >> 2u;
    const uint sub = kt & 3u;

    if (kt + 1u < kt_total) {
      const uint kt_n  = kt + 1u;
      const uint buf_n = kt_n & 1u;
      const uint kb_n  = kt_n >> 2u;
      const uint sub_n = kt_n & 3u;
      mg_sioq_load_a_tile32x32(act_i8, tg_a[buf_n], row0, a.M, a.K, kt_n * 32u, tid);
      mg_sioq_load_hsq4_w_tile64x32(hsq_codes, sub_u4, tg_tab, tg_w[buf_n], col0, a.N, a.K, kb_n, sub_n, tid);
      if (BLK128) {
        if (sub_n == 0u && tid < 32u) {
          tg_as_buf[(kb_n & 1u) * 32u + tid] = (row0 + tid < a.M) ? act_scales[size_t(row0 + tid) * nb + kb_n] : 0.0f;
        }
      }
    }

    if (BLK128) {
      if (sub == 0u) {
        HINT_UNROLL
        for (uint r = 0u; r < 2u; ++r) {
          HINT_UNROLL
          for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
      }
    }

    HINT_UNROLL
    for (uint ks8 = 0u; ks8 < 32u; ks8 += 8u) {
      simdgroup_half8x8 ma0, ma1;
      simdgroup_load(ma0, tg_a[buf] + (tm + 0u) * 32u + ks8, 32u);
      simdgroup_load(ma1, tg_a[buf] + (tm + 8u) * 32u + ks8, 32u);
      HINT_UNROLL
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_half8x8 mb;
        simdgroup_load(mb, tg_w[buf] + (tn + c * 8u) * 32u + ks8, 32u, ulong2(0u), true);
        simdgroup_multiply_accumulate(acc[0][c], ma0, mb, acc[0][c]);
        simdgroup_multiply_accumulate(acc[1][c], ma1, mb, acc[1][c]);
      }
    }

    if (BLK128) {
      if (sub == 3u) {
        const uint ab_off = (kb & 1u) * 32u;
        HINT_UNROLL
        for (uint r = 0u; r < 2u; ++r) {
          HINT_UNROLL
          for (uint ch = 0u; ch < 2u; ++ch) {
            simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
            simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            HINT_UNROLL
            for (uint i = 0u; i < 4u; ++i) {
              const uint idx = lane + i * 32u;
              const uint lr = idx >> 4u;
              f_acc[r][ch][i] += st[idx] * tg_as_buf[ab_off + tm + r * 8u + lr];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (BLK128) {
    HINT_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      HINT_UNROLL
      for (uint ch = 0u; ch < 2u; ++ch) {
        HINT_UNROLL
        for (uint i = 0u; i < 4u; ++i) {
          const uint idx = lane + i * 32u;
          const uint rr = row0 + tm + r * 8u + (idx >> 4u);
          const uint cc = col0 + tn + ch * 16u + (idx & 15u);
          if (rr < a.M && cc < a.N) {
            out_C[size_t(rr) * a.N + cc] = f_acc[r][ch][i] * float(super_f16[cc]);
          }
        }
      }
    }
  } else {
    HINT_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      HINT_UNROLL
      for (uint ch = 0u; ch < 2u; ++ch) {
        simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
        simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        HINT_UNROLL
        for (uint i = 0u; i < 4u; ++i) {
          const uint idx = lane + i * 32u;
          const uint rr = row0 + tm + r * 8u + (idx >> 4u);
          const uint cc = col0 + tn + ch * 16u + (idx & 15u);
          if (rr < a.M && cc < a.N) {
            out_C[size_t(rr) * a.N + cc] = (st[idx] * act_scales[rr]) * float(super_f16[cc]);
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

// Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_prefill_rot_simd(
    const device int8_t*     act_i8     [[buffer(0)]],
    const device float*      act_scales [[buffer(1)]],
    const device uint8_t*    hsq_codes  [[buffer(2)]],
    const device uint8_t*    hsq_scales [[buffer(3)]],
    device float*            out_C      [[buffer(4)]],
    constant MgSioqHsq4Args& a          [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32];
  threadgroup half  tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32];
  threadgroup half  tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[1];
  mg_sioq_hsq4_g16_prefill_simd_impl<false>(
      act_i8, act_scales, hsq_codes, hsq_scales, out_C, a,
      tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}

// Grid: (ceil(N/64), ceil(M/32), 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_prefill_blk128_simd(
    const device int8_t*     act_i8     [[buffer(0)]],
    const device float*      act_scales [[buffer(1)]],
    const device uint8_t*    hsq_codes  [[buffer(2)]],
    const device uint8_t*    hsq_scales [[buffer(3)]],
    device float*            out_C      [[buffer(4)]],
    constant MgSioqHsq4Args& a          [[buffer(5)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32];
  threadgroup half  tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32];
  threadgroup half  tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[2 * 32];
  mg_sioq_hsq4_g16_prefill_simd_impl<true>(
      act_i8, act_scales, hsq_codes, hsq_scales, out_C, a,
      tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}


[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hi6_lut64_prefill_simd_bf16(
    const device int8_t*          act_i8        [[buffer(0)]],
    const device float*           act_scales_b  [[buffer(1)]],
    const device uint8_t*         codes         [[buffer(2)]],
    const device uint8_t*         scales_packed [[buffer(3)]],
    device bfloat*                out_y         [[buffer(4)]],
    constant MgSioqGemmBf16Args&  a             [[buffer(5)]],
    uint3 tgid                                  [[threadgroup_position_in_grid]],
    uint  sg                                    [[simdgroup_index_in_threadgroup]],
    uint  lane                                  [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 32u;
  if (row0 >= a.M || col0 >= a.N || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint nb = a.K >> 7u;
  const uint kt_total = nb * 4u;
  const uint tid = sg * 32u + lane;
  const uint tm = (sg >> 1u) * 16u;
  const uint tn = (sg & 1u) * 32u;

  threadgroup half  tg_a[2][32 * 32];
  threadgroup half  tg_w[2][64 * 32];
  threadgroup float tg_as[2][32];
  threadgroup float tg_ws[2][64];
  threadgroup half  tg_lut[64];
  threadgroup float tg_s[4 * 128];

  const device int8_t* lut_dev = reinterpret_cast<const device int8_t*>(scales_packed);
  const device half*   scales_f16 = reinterpret_cast<const device half*>(scales_packed + 64u);
  if (tid < 64u) tg_lut[tid] = half(lut_dev[tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  mg_sioq_load_a_tile32x32(act_i8, tg_a[0], row0, a.M, a.K, 0u, tid);
  mg_sioq_load_hi6_w_tile64x32(codes, tg_lut, tg_w[0], col0, a.N, a.K, 0u, 0u, tid);
  if (tid < 32u) tg_as[0][tid] = (row0 + tid < a.M) ? act_scales_b[size_t(row0 + tid) * nb] : 0.0f;
  if (tid < 64u) tg_ws[0][tid] = (col0 + tid < a.N) ? float(scales_f16[size_t(col0 + tid) * nb]) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 blk_acc[2][4];
  float f_acc[2][2][4];
  HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
    HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch)
      HINT_UNROLL for (uint i = 0u; i < 4u; ++i) f_acc[r][ch][i] = 0.0f;

  threadgroup float* st = tg_s + sg * 128u;
  for (uint kt = 0u; kt < kt_total; ++kt) {
    const uint buf = kt & 1u, kb = kt >> 2u, sub = kt & 3u, ab = kb & 1u;
    if (kt + 1u < kt_total) {
      const uint kt_n = kt + 1u, buf_n = kt_n & 1u, kb_n = kt_n >> 2u, sub_n = kt_n & 3u;
      mg_sioq_load_a_tile32x32(act_i8, tg_a[buf_n], row0, a.M, a.K, kt_n * 32u, tid);
      mg_sioq_load_hi6_w_tile64x32(codes, tg_lut, tg_w[buf_n], col0, a.N, a.K, kb_n, sub_n, tid);
      if (sub_n == 0u) {
        const uint ab_n = kb_n & 1u;
        if (tid < 32u) tg_as[ab_n][tid] = (row0 + tid < a.M) ? act_scales_b[size_t(row0 + tid) * nb + kb_n] : 0.0f;
        if (tid < 64u) tg_ws[ab_n][tid] = (col0 + tid < a.N) ? float(scales_f16[size_t(col0 + tid) * nb + kb_n]) : 0.0f;
      }
    }
    if (sub == 0u) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
        HINT_UNROLL for (uint c = 0u; c < 4u; ++c) blk_acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    HINT_UNROLL
    for (uint ks8 = 0u; ks8 < 32u; ks8 += 8u) {
      simdgroup_half8x8 ma0, ma1;
      simdgroup_load(ma0, tg_a[buf] + (tm + 0u) * 32u + ks8, 32u);
      simdgroup_load(ma1, tg_a[buf] + (tm + 8u) * 32u + ks8, 32u);
      HINT_UNROLL
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_half8x8 mb;
        simdgroup_load(mb, tg_w[buf] + (tn + c * 8u) * 32u + ks8, 32u, ulong2(0u), true);
        simdgroup_multiply_accumulate(blk_acc[0][c], ma0, mb, blk_acc[0][c]);
        simdgroup_multiply_accumulate(blk_acc[1][c], ma1, mb, blk_acc[1][c]);
      }
    }
    if (sub == 3u) {
      HINT_UNROLL
      for (uint r = 0u; r < 2u; ++r) {
        HINT_UNROLL
        for (uint ch = 0u; ch < 2u; ++ch) {
          simdgroup_store(blk_acc[r][ch * 2u + 0u], st, 16u);
          simdgroup_store(blk_acc[r][ch * 2u + 1u], st + 8u, 16u);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          HINT_UNROLL
          for (uint i = 0u; i < 4u; ++i) {
            const uint idx = lane + i * 32u;
            const uint lr = idx >> 4u, lc = idx & 15u;
            f_acc[r][ch][i] += (st[idx] * tg_as[ab][tm + r * 8u + lr]) * tg_ws[ab][tn + ch * 16u + lc];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  HINT_UNROLL
  for (uint r = 0u; r < 2u; ++r) {
    HINT_UNROLL
    for (uint ch = 0u; ch < 2u; ++ch) {
      HINT_UNROLL
      for (uint i = 0u; i < 4u; ++i) {
        const uint idx = lane + i * 32u;
        const uint rr = row0 + tm + r * 8u + (idx >> 4u);
        const uint cc = col0 + tn + ch * 16u + (idx & 15u);
        if (rr < a.M && cc < a.N) {
          out_y[size_t(rr) * a.y_stride + cc] = bfloat(f_acc[r][ch][i]);
        }
      }
    }
  }
}
