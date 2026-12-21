// Muse Glimmer 1.5 SiOQ v0.9.8 fused Metal 3.2 simdgroup_matrix KVG and gate_up SwiGLU kernels.
#include "mg_common.h"
#include "mg_sioq_common.h"

template <bool BLK128>
inline void mg_sioq_hsq4_g16_kvg_prefill_simd_impl(
    const device int8_t*           act_i8,
    const device float*            act_scales,
    const device uint8_t*          k_codes,
    const device uint8_t*          k_scales,
    const device uint8_t*          v_codes,
    const device uint8_t*          v_scales,
    const device uint8_t*          g_codes,
    const device uint8_t*          g_scales,
    device bfloat*                 y_k,
    device bfloat*                 y_v,
    device bfloat*                 y_g,
    constant MgSioqKvgPrefillArgs& a,
    threadgroup half*              tg_a0,
    threadgroup half*              tg_a1,
    threadgroup half*              tg_w0,
    threadgroup half*              tg_w1,
    threadgroup half*              tg_tab,
    threadgroup float*             tg_s,
    threadgroup float*             tg_as_buf,
    uint3 tgid, uint sg, uint lane) {
  const uint tg = tgid.x;
  uint slot = 0u, tg_loc = tg;
  if (tg < a.tg_end[0])      { slot = 0u; tg_loc = tg; }
  else if (tg < a.tg_end[1]) { slot = 1u; tg_loc = tg - a.tg_end[0]; }
  else if (tg < a.tg_end[2]) { slot = 2u; tg_loc = tg - a.tg_end[1]; }
  else return;

  const uint M = a.M, N = a.N[slot], K = a.K, y_stride = a.y_stride[slot];
  const uint col0 = tg_loc * 64u, row0 = tgid.y * 32u;
  if (row0 >= M || col0 >= N || K == 0u || (K & 127u) != 0u) return;

  const device uint8_t* hsq_codes  = (slot == 0u) ? k_codes  : (slot == 1u) ? v_codes  : g_codes;
  const device uint8_t* hsq_scales = (slot == 0u) ? k_scales : (slot == 1u) ? v_scales : g_scales;
  device bfloat*        out_y      = (slot == 0u) ? y_k      : (slot == 1u) ? y_v      : y_g;
  const device int8_t*  s_act      = act_i8 + a.act_i8_off[slot];
  const device float*   s_asc      = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.act_sc_off[slot]);

  const uint nb = K >> 7u, kt_total = nb * 4u, tid = sg * 32u + lane;
  const uint tm = (sg >> 1u) * 16u, tn = (sg & 1u) * 32u;
  threadgroup half* tg_a[2] = { tg_a0, tg_a1 };
  threadgroup half* tg_w[2] = { tg_w0, tg_w1 };

  tg_tab[tid]        = half(MG_SIOQ_HSQ4_G16_TAB[tid]);
  tg_tab[tid + 128u] = half(MG_SIOQ_HSQ4_G16_TAB[tid + 128u]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device half*    super_f16 = reinterpret_cast<const device half*>(hsq_scales);
  const device uint8_t* sub_u4    = hsq_scales + size_t(N) * 2u;

  mg_sioq_load_a_tile32x32(s_act, tg_a[0], row0, M, K, 0u, tid);
  mg_sioq_load_hsq4_w_tile64x32(hsq_codes, sub_u4, tg_tab, tg_w[0], col0, N, K, 0u, 0u, tid);
  if (BLK128 && tid < 32u) tg_as_buf[tid] = (row0 + tid < M) ? s_asc[size_t(row0 + tid) * nb] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 acc[2][4];
  float f_acc[2][2][4];
  if (!BLK128) {
    HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
      HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  } else {
    HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
      HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch)
        HINT_UNROLL for (uint i = 0u; i < 4u; ++i) f_acc[r][ch][i] = 0.0f;
  }

  threadgroup float* st = tg_s + sg * 128u;
  for (uint kt = 0u; kt < kt_total; ++kt) {
    const uint buf = kt & 1u, kb = kt >> 2u, sub = kt & 3u;
    if (kt + 1u < kt_total) {
      const uint kt_n = kt + 1u, buf_n = kt_n & 1u, kb_n = kt_n >> 2u, sub_n = kt_n & 3u;
      mg_sioq_load_a_tile32x32(s_act, tg_a[buf_n], row0, M, K, kt_n * 32u, tid);
      mg_sioq_load_hsq4_w_tile64x32(hsq_codes, sub_u4, tg_tab, tg_w[buf_n], col0, N, K, kb_n, sub_n, tid);
      if (BLK128 && sub_n == 0u && tid < 32u) {
        tg_as_buf[(kb_n & 1u) * 32u + tid] = (row0 + tid < M) ? s_asc[size_t(row0 + tid) * nb + kb_n] : 0.0f;
      }
    }
    if (BLK128 && sub == 0u) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
        HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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
    if (BLK128 && sub == 3u) {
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
            f_acc[r][ch][i] += st[idx] * tg_as_buf[ab_off + tm + r * 8u + (idx >> 4u)];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (BLK128) {
    HINT_UNROLL
    for (uint r = 0u; r < 2u; ++r)
      HINT_UNROLL
      for (uint ch = 0u; ch < 2u; ++ch)
        HINT_UNROLL
        for (uint i = 0u; i < 4u; ++i) {
          const uint idx = lane + i * 32u;
          const uint rr = row0 + tm + r * 8u + (idx >> 4u);
          const uint cc = col0 + tn + ch * 16u + (idx & 15u);
          if (rr < M && cc < N) out_y[size_t(rr) * y_stride + cc] = bfloat(f_acc[r][ch][i] * float(super_f16[cc]));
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
          if (rr < M && cc < N) out_y[size_t(rr) * y_stride + cc] = bfloat((st[idx] * s_asc[rr]) * float(super_f16[cc]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_kvg_prefill_rot_simd(
    const device int8_t*           act_i8     [[buffer(0)]],
    const device float*            act_scales [[buffer(1)]],
    const device uint8_t*          k_codes    [[buffer(2)]],
    const device uint8_t*          k_scales   [[buffer(3)]],
    const device uint8_t*          v_codes    [[buffer(4)]],
    const device uint8_t*          v_scales   [[buffer(5)]],
    const device uint8_t*          g_codes    [[buffer(6)]],
    const device uint8_t*          g_scales   [[buffer(7)]],
    device bfloat*                 y_k        [[buffer(8)]],
    device bfloat*                 y_v        [[buffer(9)]],
    device bfloat*                 y_g        [[buffer(10)]],
    constant MgSioqKvgPrefillArgs& a          [[buffer(11)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32], tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32], tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[1];
  mg_sioq_hsq4_g16_kvg_prefill_simd_impl<false>(
      act_i8, act_scales, k_codes, k_scales, v_codes, v_scales, g_codes, g_scales,
      y_k, y_v, y_g, a, tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_kvg_prefill_blk128_simd(
    const device int8_t*           act_i8     [[buffer(0)]],
    const device float*            act_scales [[buffer(1)]],
    const device uint8_t*          k_codes    [[buffer(2)]],
    const device uint8_t*          k_scales   [[buffer(3)]],
    const device uint8_t*          v_codes    [[buffer(4)]],
    const device uint8_t*          v_scales   [[buffer(5)]],
    const device uint8_t*          g_codes    [[buffer(6)]],
    const device uint8_t*          g_scales   [[buffer(7)]],
    device bfloat*                 y_k        [[buffer(8)]],
    device bfloat*                 y_v        [[buffer(9)]],
    device bfloat*                 y_g        [[buffer(10)]],
    constant MgSioqKvgPrefillArgs& a          [[buffer(11)]],
    uint3 tgid                                [[threadgroup_position_in_grid]],
    uint  sg                                  [[simdgroup_index_in_threadgroup]],
    uint  lane                                [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32], tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32], tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[2 * 32];
  mg_sioq_hsq4_g16_kvg_prefill_simd_impl<true>(
      act_i8, act_scales, k_codes, k_scales, v_codes, v_scales, g_codes, g_scales,
      y_k, y_v, y_g, a, tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}

// Metal 3.2 simdgroup_matrix HSQ4_GAUSS_G16 Fused Gate+Up+SwiGLU Prefill (< 16 KiB TG SRAM).
template <bool BLK128>
inline void mg_sioq_hsq4_g16_gu_swiglu_prefill_simd_impl(
    const device int8_t*         act_i8,
    const device float*          act_scales,
    const device uint8_t*        wg_codes,
    const device uint8_t*        wg_scales,
    const device uint8_t*        wu_codes,
    const device uint8_t*        wu_scales,
    device bfloat*               out_act,
    constant MgSioqGuSwigluArgs& a,
    threadgroup half*            tg_a0,
    threadgroup half*            tg_a1,
    threadgroup half*            tg_w0,
    threadgroup half*            tg_w1,
    threadgroup half*            tg_tab,
    threadgroup float*           tg_s,
    threadgroup float*           tg_as_buf,
    uint3 tgid, uint sg, uint lane) {
  const uint col0 = tgid.x * 64u, row0 = tgid.y * 32u;
  if (row0 >= a.M || col0 >= a.N || a.K == 0u || (a.K & 127u) != 0u) return;

  const uint nb = a.K >> 7u, kt_total = nb * 4u, tid = sg * 32u + lane;
  const uint tm = (sg >> 1u) * 16u, tn = (sg & 1u) * 32u;
  threadgroup half* tg_a[2] = { tg_a0, tg_a1 };
  threadgroup half* tg_w[2] = { tg_w0, tg_w1 };

  tg_tab[tid]        = half(MG_SIOQ_HSQ4_G16_TAB[tid]);
  tg_tab[tid + 128u] = half(MG_SIOQ_HSQ4_G16_TAB[tid + 128u]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device int8_t*  act_i8_g = act_i8 + a.g_act_i8_off;
  const device int8_t*  act_i8_u = act_i8 + a.u_act_i8_off;
  const device float*   act_sc_g = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.g_act_sc_off);
  const device float*   act_sc_u = reinterpret_cast<const device float*>(reinterpret_cast<const device uint8_t*>(act_scales) + a.u_act_sc_off);
  const device half*    wg_super = reinterpret_cast<const device half*>(wg_scales);
  const device uint8_t* wg_sub   = wg_scales + size_t(a.N) * 2u;
  const device half*    wu_super = reinterpret_cast<const device half*>(wu_scales);
  const device uint8_t* wu_sub   = wu_scales + size_t(a.N) * 2u;

  simdgroup_float8x8 acc[2][4];
  float g_val[2][2][4];
  float u_val[2][2][4];
  HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
    HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch)
      HINT_UNROLL for (uint i = 0u; i < 4u; ++i) { g_val[r][ch][i] = 0.0f; u_val[r][ch][i] = 0.0f; }

  threadgroup float* st = tg_s + sg * 128u;

  // Pass 1: gate_proj
  {
    mg_sioq_load_a_tile32x32(act_i8_g, tg_a[0], row0, a.M, a.K, 0u, tid);
    mg_sioq_load_hsq4_w_tile64x32(wg_codes, wg_sub, tg_tab, tg_w[0], col0, a.N, a.K, 0u, 0u, tid);
    if (BLK128 && tid < 32u) tg_as_buf[tid] = (row0 + tid < a.M) ? act_sc_g[size_t(row0 + tid) * nb] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!BLK128) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
        HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint kt = 0u; kt < kt_total; ++kt) {
      const uint buf = kt & 1u, kb = kt >> 2u, sub = kt & 3u;
      if (kt + 1u < kt_total) {
        const uint kt_n = kt + 1u, buf_n = kt_n & 1u, kb_n = kt_n >> 2u, sub_n = kt_n & 3u;
        mg_sioq_load_a_tile32x32(act_i8_g, tg_a[buf_n], row0, a.M, a.K, kt_n * 32u, tid);
        mg_sioq_load_hsq4_w_tile64x32(wg_codes, wg_sub, tg_tab, tg_w[buf_n], col0, a.N, a.K, kb_n, sub_n, tid);
        if (BLK128 && sub_n == 0u && tid < 32u) tg_as_buf[(kb_n & 1u) * 32u + tid] = (row0 + tid < a.M) ? act_sc_g[size_t(row0 + tid) * nb + kb_n] : 0.0f;
      }
      if (BLK128 && sub == 0u) {
        HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
          HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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
      if (BLK128 && sub == 3u) {
        const uint ab_off = (kb & 1u) * 32u;
        HINT_UNROLL for (uint r = 0u; r < 2u; ++r) {
          HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch) {
            simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
            simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            HINT_UNROLL for (uint i = 0u; i < 4u; ++i) {
              const uint idx = lane + i * 32u;
              g_val[r][ch][i] += st[idx] * tg_as_buf[ab_off + tm + r * 8u + (idx >> 4u)];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!BLK128) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r) {
        HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch) {
          simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
          simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          HINT_UNROLL for (uint i = 0u; i < 4u; ++i) {
            const uint idx = lane + i * 32u;
            const uint rr = row0 + tm + r * 8u + (idx >> 4u);
            if (rr < a.M) g_val[r][ch][i] = st[idx] * act_sc_g[rr];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: up_proj
  {
    mg_sioq_load_a_tile32x32(act_i8_u, tg_a[0], row0, a.M, a.K, 0u, tid);
    mg_sioq_load_hsq4_w_tile64x32(wu_codes, wu_sub, tg_tab, tg_w[0], col0, a.N, a.K, 0u, 0u, tid);
    if (BLK128 && tid < 32u) tg_as_buf[tid] = (row0 + tid < a.M) ? act_sc_u[size_t(row0 + tid) * nb] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!BLK128) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
        HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint kt = 0u; kt < kt_total; ++kt) {
      const uint buf = kt & 1u, kb = kt >> 2u, sub = kt & 3u;
      if (kt + 1u < kt_total) {
        const uint kt_n = kt + 1u, buf_n = kt_n & 1u, kb_n = kt_n >> 2u, sub_n = kt_n & 3u;
        mg_sioq_load_a_tile32x32(act_i8_u, tg_a[buf_n], row0, a.M, a.K, kt_n * 32u, tid);
        mg_sioq_load_hsq4_w_tile64x32(wu_codes, wu_sub, tg_tab, tg_w[buf_n], col0, a.N, a.K, kb_n, sub_n, tid);
        if (BLK128 && sub_n == 0u && tid < 32u) tg_as_buf[(kb_n & 1u) * 32u + tid] = (row0 + tid < a.M) ? act_sc_u[size_t(row0 + tid) * nb + kb_n] : 0.0f;
      }
      if (BLK128 && sub == 0u) {
        HINT_UNROLL for (uint r = 0u; r < 2u; ++r)
          HINT_UNROLL for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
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
      if (BLK128 && sub == 3u) {
        const uint ab_off = (kb & 1u) * 32u;
        HINT_UNROLL for (uint r = 0u; r < 2u; ++r) {
          HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch) {
            simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
            simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            HINT_UNROLL for (uint i = 0u; i < 4u; ++i) {
              const uint idx = lane + i * 32u;
              u_val[r][ch][i] += st[idx] * tg_as_buf[ab_off + tm + r * 8u + (idx >> 4u)];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!BLK128) {
      HINT_UNROLL for (uint r = 0u; r < 2u; ++r) {
        HINT_UNROLL for (uint ch = 0u; ch < 2u; ++ch) {
          simdgroup_store(acc[r][ch * 2u + 0u], st, 16u);
          simdgroup_store(acc[r][ch * 2u + 1u], st + 8u, 16u);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          HINT_UNROLL for (uint i = 0u; i < 4u; ++i) {
            const uint idx = lane + i * 32u;
            const uint rr = row0 + tm + r * 8u + (idx >> 4u);
            if (rr < a.M) u_val[r][ch][i] = st[idx] * act_sc_u[rr];
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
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
          const float gv = float(bfloat(g_val[r][ch][i] * float(wg_super[cc])));
          const float uv = float(bfloat(u_val[r][ch][i] * float(wu_super[cc])));
          out_act[size_t(rr) * a.y_stride + cc] = bfloat((gv * (1.0f / (1.0f + precise::exp(-gv)))) * uv);
        }
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_gu_swiglu_prefill_rot_simd(
    const device int8_t*         act_i8     [[buffer(0)]],
    const device float*          act_scales [[buffer(1)]],
    const device uint8_t*        wg_codes   [[buffer(2)]],
    const device uint8_t*        wg_scales  [[buffer(3)]],
    const device uint8_t*        wu_codes   [[buffer(4)]],
    const device uint8_t*        wu_scales  [[buffer(5)]],
    device bfloat*               out_act    [[buffer(6)]],
    constant MgSioqGuSwigluArgs& a          [[buffer(7)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32], tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32], tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[1];
  mg_sioq_hsq4_g16_gu_swiglu_prefill_simd_impl<false>(
      act_i8, act_scales, wg_codes, wg_scales, wu_codes, wu_scales, out_act, a,
      tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_sioq_hsq4_g16_gu_swiglu_prefill_blk128_simd(
    const device int8_t*         act_i8     [[buffer(0)]],
    const device float*          act_scales [[buffer(1)]],
    const device uint8_t*        wg_codes   [[buffer(2)]],
    const device uint8_t*        wg_scales  [[buffer(3)]],
    const device uint8_t*        wu_codes   [[buffer(4)]],
    const device uint8_t*        wu_scales  [[buffer(5)]],
    device bfloat*               out_act    [[buffer(6)]],
    constant MgSioqGuSwigluArgs& a          [[buffer(7)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]]) {
  threadgroup half  tg_a0[32 * 32], tg_a1[32 * 32];
  threadgroup half  tg_w0[64 * 32], tg_w1[64 * 32];
  threadgroup half  tg_tab[256];
  threadgroup float tg_s[4 * 128];
  threadgroup float tg_as[2 * 32];
  mg_sioq_hsq4_g16_gu_swiglu_prefill_simd_impl<true>(
      act_i8, act_scales, wg_codes, wg_scales, wu_codes, wu_scales, out_act, a,
      tg_a0, tg_a1, tg_w0, tg_w1, tg_tab, tg_s, tg_as, tgid, sg, lane);
}
