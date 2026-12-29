// Muse Glimmer 1.5 opt-in Metal 4 NAX GQA=16 multi-row KV-sharing tree/linear Split-K attention (0 B TG SRAM).
#include "mg_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct FlashTreeRowMeta { uint slot, rope_pos, cache_pos, anc_mask; };
struct FlashTreeAttnArgs {
  uint rows, n_heads, n_kv, head_dim, kv_stride_slot, ring_mask, window, splits;
  float sm_scale;
  uint base_pos;
};

inline float mg_ft_fmax_nan(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : max(a, b);
}

// Non-negative 3-term bf16 decomposition of fp32 probability pv (recovers ~22-24 bits via monotonic NAX MMA).
template <uint BK, typename TQ, typename TK, typename TV, typename TO>
inline void mg_ft_tile_interior(
    thread TQ& tQ, thread TK& tK, thread TV& tV, thread TO& O,
    float sm_scale, thread float& m0, thread float& m1, thread float& l0, thread float& l1) {
  using namespace mpp::tensor_ops;
  constexpr uint N_ELEM = BK / 2u;
  constexpr auto dS = matmul2d_descriptor(16, int(BK), 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dO = matmul2d_descriptor(
      16, 128, int(BK), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dS, execution_simdgroup> opS;
  matmul2d<dO, execution_simdgroup> opO;

  auto S = opS.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, float>();
  opS.run(tQ, tK, S);

  float x0 = -INFINITY, x1 = -INFINITY;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < N_ELEM; ++i) {
    const float v = S[i];
    if (i & 4u) x1 = mg_ft_fmax_nan(x1, v);
    else x0 = mg_ft_fmax_nan(x0, v);
  }
  x0 = mg_ft_fmax_nan(x0, simd_shuffle_xor(x0, ushort(1)));
  x0 = mg_ft_fmax_nan(x0, simd_shuffle_xor(x0, ushort(8)));
  x1 = mg_ft_fmax_nan(x1, simd_shuffle_xor(x1, ushort(1)));
  x1 = mg_ft_fmax_nan(x1, simd_shuffle_xor(x1, ushort(8)));

  const float nm0 = mg_ft_fmax_nan(m0, x0 * sm_scale);
  const float nm1 = mg_ft_fmax_nan(m1, x1 * sm_scale);
  const float f0 = (m0 == -INFINITY) ? 1.0f : precise::exp(m0 - nm0);
  const float f1 = (m1 == -INFINITY) ? 1.0f : precise::exp(m1 - nm1);

  float y0 = 0.0f, y1 = 0.0f;
  auto P_hi = opS.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, bfloat>();
  auto P_mid = opS.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, bfloat>();
  auto P_lo = opS.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, bfloat>();
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < N_ELEM; ++i) {
    const float pv = precise::exp(S[i] * sm_scale - ((i & 4u) ? nm1 : nm0));
    const bfloat hi = bfloat(pv * 0.9921875f);
    const float r1 = pv - float(hi);
    const bfloat mid = bfloat(r1 * 0.9921875f);
    P_hi[i] = hi;
    P_mid[i] = mid;
    P_lo[i] = bfloat(r1 - float(mid));
    if (i & 4u) y1 += pv; else y0 += pv;
  }
  if (simd_any(f0 != 1.0f || f1 != 1.0f)) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 64; ++i) O[i] *= (i & 4) ? f1 : f0;
  }
  auto Pin_hi = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(P_hi);
  auto Pin_mid = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(P_mid);
  auto Pin_lo = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(P_lo);
  opO.run(Pin_hi, tV, O);
  opO.run(Pin_mid, tV, O);
  opO.run(Pin_lo, tV, O);

  y0 += simd_shuffle_xor(y0, ushort(1));
  y0 += simd_shuffle_xor(y0, ushort(8));
  y1 += simd_shuffle_xor(y1, ushort(1));
  y1 += simd_shuffle_xor(y1, ushort(8));
  l0 = fma(l0, f0, y0); m0 = isnan(y0) ? NAN : nm0;
  l1 = fma(l1, f1, y1); m1 = isnan(y1) ? NAN : nm1;
}

template <uint BK, typename TQ, typename TK, typename TV, typename TO>
inline void mg_ft_tile_masked(
    thread TQ& tQ, thread TK& tK, thread TV& tV, thread TO& O,
    float sm_scale, uint fn, uint valid_lo, uint valid_hi, uint bit_mask, bool use_bitmask,
    thread float& m0, thread float& m1, thread float& l0, thread float& l1) {
  using namespace mpp::tensor_ops;
  constexpr uint N_ELEM = BK / 2u;
  constexpr auto dS = matmul2d_descriptor(16, int(BK), 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dO = matmul2d_descriptor(
      16, 128, int(BK), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dS, execution_simdgroup> opS;
  matmul2d<dO, execution_simdgroup> opO;

  auto S = opS.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, float>();
  opS.run(tQ, tK, S);

  // Track masked-out vs valid -INFINITY scores separately so all-(-INF) valid rows still yield NaN.
  uint ok_bits = 0u;
  uint any0 = 0u, any1 = 0u;
  float x0 = -INFINITY, x1 = -INFINITY;
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < N_ELEM; ++i) {
    const uint ck = ((i >> 3) << 4) + fn + (i & 3u);
    const bool ok = use_bitmask
        ? ((ck < valid_hi) && (((bit_mask >> (valid_lo + ck)) & 1u) != 0u))
        : (ck >= valid_lo && ck < valid_hi);
    const float v = ok ? (S[i] * sm_scale) : -INFINITY;
    S[i] = v;
    if (ok) {
      ok_bits |= (1u << i);
      if (i & 4u) { any1 = 1u; x1 = mg_ft_fmax_nan(x1, v); }
      else { any0 = 1u; x0 = mg_ft_fmax_nan(x0, v); }
    }
  }
  x0 = mg_ft_fmax_nan(x0, simd_shuffle_xor(x0, ushort(1)));
  x0 = mg_ft_fmax_nan(x0, simd_shuffle_xor(x0, ushort(8)));
  x1 = mg_ft_fmax_nan(x1, simd_shuffle_xor(x1, ushort(1)));
  x1 = mg_ft_fmax_nan(x1, simd_shuffle_xor(x1, ushort(8)));
  any0 |= simd_shuffle_xor(any0, ushort(1));
  any0 |= simd_shuffle_xor(any0, ushort(8));
  any1 |= simd_shuffle_xor(any1, ushort(1));
  any1 |= simd_shuffle_xor(any1, ushort(8));

  const bool has0 = (any0 != 0u);
  const bool has1 = (any1 != 0u);
  const float nm0 = has0 ? mg_ft_fmax_nan(m0, x0) : m0;
  const float nm1 = has1 ? mg_ft_fmax_nan(m1, x1) : m1;
  const float f0 = (m0 == -INFINITY || !has0) ? 1.0f : precise::exp(m0 - nm0);
  const float f1 = (m1 == -INFINITY || !has1) ? 1.0f : precise::exp(m1 - nm1);

  float y0 = 0.0f, y1 = 0.0f;
  auto P_hi = opS.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, bfloat>();
  auto P_mid = opS.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, bfloat>();
  auto P_lo = opS.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<TQ>, metal::remove_addrspace_t<TK>, bfloat>();
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < N_ELEM; ++i) {
    const float pv = (((ok_bits >> i) & 1u) == 0u) ? 0.0f : precise::exp(S[i] - ((i & 4u) ? nm1 : nm0));
    const bfloat hi = bfloat(pv * 0.9921875f);
    const float r1 = pv - float(hi);
    const bfloat mid = bfloat(r1 * 0.9921875f);
    P_hi[i] = hi;
    P_mid[i] = mid;
    P_lo[i] = bfloat(r1 - float(mid));
    if (i & 4u) y1 += pv; else y0 += pv;
  }
  if (simd_any(f0 != 1.0f || f1 != 1.0f)) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 64; ++i) O[i] *= (i & 4) ? f1 : f0;
  }
  auto Pin_hi = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(P_hi);
  auto Pin_mid = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(P_mid);
  auto Pin_lo = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(P_lo);
  opO.run(Pin_hi, tV, O);
  opO.run(Pin_mid, tV, O);
  opO.run(Pin_lo, tV, O);

  y0 += simd_shuffle_xor(y0, ushort(1));
  y0 += simd_shuffle_xor(y0, ushort(8));
  y1 += simd_shuffle_xor(y1, ushort(1));
  y1 += simd_shuffle_xor(y1, ushort(8));
  if (has0 || isnan(y0)) { l0 = fma(l0, f0, y0); m0 = isnan(y0) ? NAN : nm0; }
  if (has1 || isnan(y1)) { l1 = fma(l1, f1, y1); m1 = isnan(y1) ? NAN : nm1; }
}

template <bool IS_TREE, uint R, uint BK>
inline void mg_flash_nax_split_core(
    device const bfloat* q, device const bfloat* k_cache, device const bfloat* v_cache,
    device const FlashTreeRowMeta* tm, device const RowMeta* mrows,
    device float* part_o, device float* part_m, device float* part_l,
    uint rows, uint n_heads, uint n_kv, uint kv_stride_slot, uint ring_mask,
    uint window, uint splits, float sm_scale, uint base_pos,
    uint3 tg, uint sg, uint lane) {
  using namespace mpp::tensor_ops;
  const uint kvh = tg.x;
  const uint r0 = tg.y * R;
  const uint sp = tg.z;
  if (kvh >= n_kv || r0 >= rows || sp >= splits) return;
  const uint nr = min(R, rows - r0);
  const uint r = r0 + sg;
  const bool active = (sg < nr);
  const uint r_safe = active ? r : (r0 + nr - 1u);

  const uint slot = IS_TREE ? tm[r_safe].slot : mrows[r_safe].slot;
  const uint q_pos = IS_TREE ? tm[r_safe].rope_pos : mrows[r_safe].pos;
  const bool is_sliding = (ring_mask != 0u);
  const uint k_min_r = (is_sliding && (q_pos + 1u) > window) ? (q_pos + 1u - window) : 0u;
  const uint k_max_r = q_pos + 1u;

  // Per-row invariant Split-K partition bounds keep every row independent of concurrent batch neighbors.
  const uint kb_begin = k_min_r & ~(BK - 1u);
  const uint pre_end = IS_TREE ? base_pos : k_max_r;
  const uint n_pre_tiles = (pre_end > kb_begin) ? ((pre_end - kb_begin + BK - 1u) / BK) : 0u;
  const uint tiles_per_sp = (n_pre_tiles + splits - 1u) / splits;
  const uint t_lo = min(n_pre_tiles, sp * tiles_per_sp);
  const uint t_hi = min(n_pre_tiles, t_lo + tiles_per_sp);
  const bool do_suf = IS_TREE && (sp == min(n_pre_tiles, splits - 1u));

  const uint fm = ((lane & 16u) >> 2) | ((lane >> 1) & 3u);
  const uint fn = (lane & 8u) | ((lane & 1u) << 2);

  if (t_lo >= t_hi && !do_suf) {
    if (!active) return;
    if ((lane & 9u) == 0u) {
      const ulong idx0 = (ulong(r) * n_heads + kvh * 16u + fm) * splits + sp;
      const ulong idx1 = (ulong(r) * n_heads + kvh * 16u + fm + 8u) * splits + sp;
      part_m[idx0] = -INFINITY; part_l[idx0] = 0.0f;
      part_m[idx1] = -INFINITY; part_l[idx1] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint qi = 0u; qi < 16u; ++qi) {
      const uint h = kvh * 16u + fm + ((qi & 1u) << 3);
      const uint d = ((qi >> 1) << 4) + fn;
      const ulong idx = (ulong(r) * n_heads + h) * splits + sp;
      *reinterpret_cast<device float4*>(part_o + idx * 128u + d) = float4(0.0f);
    }
    return;
  }

  const ulong slot_base = ulong(slot) * kv_stride_slot * n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const int step_stride = int(n_kv * 128u);
  device bfloat* k_base = const_cast<device bfloat*>(k_cache + slot_base + kvh_off);
  device bfloat* v_base = const_cast<device bfloat*>(v_cache + slot_base + kvh_off);

  const ulong q_off = (ulong(r_safe) * n_heads + ulong(kvh) * 16u) * 128u;
  tensor<device bfloat, extents<int32_t, 128, 16>, tensor_inline> tQ(
      const_cast<device bfloat*>(q + q_off), extents<int32_t, 128, 16>());

  constexpr auto dO = matmul2d_descriptor(
      16, 128, int(BK), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dO, execution_simdgroup> opO;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV_type(
      v_base, dextents<int32_t, 2>(128, int(BK)), array<int32_t, 2>({1, step_stride}));
  auto pin_type = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto O = opO.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(pin_type)>, metal::remove_addrspace_t<decltype(tV_type)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < 64; ++i) O[i] = 0.0f;

  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

  // Ring size is a power-of-2 >= 64 and kb is BK-aligned (32), so [cpos0, cpos0 + avail) never crosses ring end.
  const uint row_lim = IS_TREE ? base_pos : k_max_r;
  for (uint ti = t_lo; ti < t_hi; ++ti) {
    const uint kb = kb_begin + ti * BK;
    if (active && kb < row_lim && (kb + BK) > k_min_r) {
      const uint cpos0 = is_sliding ? (kb & ring_mask) : kb;
      const uint avail = min(BK, row_lim - kb);
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
          k_base + ulong(cpos0) * ulong(step_stride),
          dextents<int32_t, 2>(128, int(avail)), array<int32_t, 2>({1, step_stride}));
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
          v_base + ulong(cpos0) * ulong(step_stride),
          dextents<int32_t, 2>(128, int(avail)), array<int32_t, 2>({1, step_stride}));
      if (avail == BK && kb >= k_min_r) {
        mg_ft_tile_interior<BK>(tQ, tK, tV, O, sm_scale, m0, m1, l0, l1);
      } else {
        const uint vlo = (k_min_r > kb) ? (k_min_r - kb) : 0u;
        mg_ft_tile_masked<BK>(tQ, tK, tV, O, sm_scale, fn, vlo, avail, 0u, false, m0, m1, l0, l1);
      }
    }
    // Full-attention tree rows share identical k_min_r=0 and pre_end=base_pos, so lockstep barrier is uniform.
    if constexpr (IS_TREE && R > 1u) {
      if (!is_sliding) threadgroup_barrier(mem_flags::mem_none);
    }
  }

  if constexpr (IS_TREE) {
    if (do_suf && active) {
      uint valid_suf = tm[r].anc_mask;
      if (is_sliding && k_min_r > base_pos) {
        for (uint jj = 0u; jj < rows; ++jj) {
          if (((valid_suf >> jj) & 1u) != 0u && tm[jj].rope_pos < k_min_r) valid_suf &= ~(1u << jj);
        }
      }
      const uint c0 = is_sliding ? (base_pos & ring_mask) : base_pos;
      const uint len_a = is_sliding ? min(rows, (ring_mask + 1u) - c0) : rows;
      const uint len_b = rows - len_a;
      if (len_a > 0u) {
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
            k_base + ulong(c0) * ulong(step_stride),
            dextents<int32_t, 2>(128, int(len_a)), array<int32_t, 2>({1, step_stride}));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
            v_base + ulong(c0) * ulong(step_stride),
            dextents<int32_t, 2>(128, int(len_a)), array<int32_t, 2>({1, step_stride}));
        mg_ft_tile_masked<BK>(tQ, tK, tV, O, sm_scale, fn, 0u, len_a, valid_suf, true, m0, m1, l0, l1);
      }
      if (len_b > 0u) {
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
            k_base, dextents<int32_t, 2>(128, int(len_b)), array<int32_t, 2>({1, step_stride}));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
            v_base, dextents<int32_t, 2>(128, int(len_b)), array<int32_t, 2>({1, step_stride}));
        mg_ft_tile_masked<BK>(tQ, tK, tV, O, sm_scale, fn, len_a, len_b, valid_suf, true, m0, m1, l0, l1);
      }
    }
  }

  if (!active) return;
  if ((lane & 9u) == 0u) {
    const ulong idx0 = (ulong(r) * n_heads + kvh * 16u + fm) * splits + sp;
    const ulong idx1 = (ulong(r) * n_heads + kvh * 16u + fm + 8u) * splits + sp;
    part_m[idx0] = m0; part_l[idx0] = l0;
    part_m[idx1] = m1; part_l[idx1] = l1;
  }
  #pragma clang loop unroll(full)
  for (uint qi = 0u; qi < 16u; ++qi) {
    const uint h = kvh * 16u + fm + ((qi & 1u) << 3);
    const uint d = ((qi >> 1) << 4) + fn;
    const ulong idx = (ulong(r) * n_heads + h) * splits + sp;
    *reinterpret_cast<device float4*>(part_o + idx * 128u + d) =
        float4(O[4u * qi + 0u], O[4u * qi + 1u], O[4u * qi + 2u], O[4u * qi + 3u]);
  }
}

// Tree Split-K NAX (R=2 rows/TG, BK=32, TG=64, 0 B TG SRAM, 3-term bf16 P x V).
[[kernel, max_total_threads_per_threadgroup(64)]] void mg_tree_attn_nax_split(
    device const bfloat* q [[buffer(0)]], device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]], device const FlashTreeRowMeta* tm [[buffer(3)]],
    device float* part_o [[buffer(4)]], device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]], constant FlashTreeAttnArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  mg_flash_nax_split_core<true, 2u, 32u>(
      q, k_cache, v_cache, tm, nullptr, part_o, part_m, part_l,
      a.rows, a.n_heads, a.n_kv, a.kv_stride_slot, a.ring_mask, a.window, a.splits, a.sm_scale, a.base_pos,
      tg, sg, lane);
}

// Linear Multi-Row Split-K NAX for solo and batched decode (R=2 rows/TG, BK=32, TG=64, 0 B TG SRAM).
[[kernel, max_total_threads_per_threadgroup(64)]] void mg_attn_nax_split(
    device const bfloat* q [[buffer(0)]], device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]], device const RowMeta* mrows [[buffer(3)]],
    device float* part_o [[buffer(4)]], device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  mg_flash_nax_split_core<false, 2u, 32u>(
      q, k_cache, v_cache, nullptr, mrows, part_o, part_m, part_l,
      a.rows, a.n_heads, a.n_kv, a.kv_stride_slot, a.ring_mask, a.window, a.splits, a.sm_scale, 0u,
      tg, sg, lane);
}
#endif
