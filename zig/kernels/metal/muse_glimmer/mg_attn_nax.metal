// Muse Glimmer 1.5 Cyclic-Tile Split-K Metal 4 NAX 16:1 GQA FlashDecoding (0-ULP rows=1..16).
#include "mg_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

static inline void mg_nax_load_kv32(
    device const bfloat* cache,
    ulong slot_base,
    ulong kvh_off,
    ulong step_stride,
    uint kb,
    uint bk,
    bool is_sliding,
    uint ring_mask,
    threadgroup bfloat* sm_kv,
    uint tid) {
  const uint t_row = tid >> 5;
  const uint t_col = tid & 31u;
  #pragma clang loop unroll(full)
  for (uint step = 0u; step < 8u; ++step) {
    const uint j = step * 4u + t_row;
    threadgroup uint2* dst = reinterpret_cast<threadgroup uint2*>(sm_kv + j * 128u);
    if (j < bk) {
      const uint k_pos = kb + j;
      const uint cpos = is_sliding ? (k_pos & ring_mask) : k_pos;
      device const uint2* src = reinterpret_cast<device const uint2*>(cache + slot_base + ulong(cpos) * step_stride + kvh_off);
      dst[t_col] = src[t_col];
    } else {
      dst[t_col] = uint2(0u, 0u);
    }
  }
}

// Cyclic-tile Split-K NAX 16:1 GQA FlashDecoding: (kb>>5)%splits==sp, reduces via mg_attn_reduce.
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_attn_decode_nax_split(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const RowMeta* mrows [[buffer(3)]],
    device float* part_o [[buffer(4)]],
    device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]],
    constant AttnArgs& a [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  const uint kvh = tg.x;
  const uint r0 = tg.y * 4u;
  const uint sp = tg.z;
  if (kvh >= a.n_kv || r0 >= a.rows || sp >= a.splits) return;
  const uint nr = min(4u, a.rows - r0);

  uint q_pos[4];
  ulong q_off[4];
  const uint slot = mrows[r0].slot;
  uint min_qp = mrows[r0].pos;
  uint max_qp = min_qp;
  #pragma clang loop unroll(full)
  for (uint qi = 0u; qi < 4u; ++qi) {
    const uint rr = min(r0 + qi, a.rows - 1u);
    q_pos[qi] = mrows[rr].pos;
    q_off[qi] = (ulong(rr) * a.n_heads + ulong(kvh) * 16u) * 128u;
    if (qi < nr) {
      min_qp = min(min_qp, q_pos[qi]);
      max_qp = max(max_qp, q_pos[qi]);
    }
  }
  const bool is_sliding = (a.ring_mask != 0u);
  const uint k_min_raw = (is_sliding && (min_qp + 1u) > a.window) ? (min_qp + 1u - a.window) : 0u;
  const uint tile_min = k_min_raw >> 5;
  // First tile index >= tile_min with (t % splits) == sp
  const uint rem = tile_min % a.splits;
  const uint delta = (sp >= rem) ? (sp - rem) : (a.splits - rem + sp);
  const uint kb_start = (tile_min + delta) << 5;
  const uint k_max = max_qp + 1u;
  const uint kb_step = a.splits << 5;

  // Fast empty-split exit (e.g. short context with splits=16)
  if (kb_start >= k_max) {
    if (lane == 0u) {
      for (uint qi = 0u; qi < nr; ++qi) {
        const uint r = r0 + qi;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
          const uint h = kvh * 16u + sg * 4u + i;
          const ulong idx = (ulong(r) * a.n_heads + h) * a.splits + sp;
          part_m[idx] = -INFINITY;
          part_l[idx] = 0.0f;
        }
      }
    }
    return;
  }

  threadgroup bfloat sm_kv[32u * 128u];
  threadgroup float sm_s[16u * 32u];
  threadgroup bfloat sm_p[4][16u * 32u];
  threadgroup float sm_a[4][16u];

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(
      16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

  tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> tkv(sm_kv, extents<int32_t, 128, 32>());
  tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline> ts(sm_s, extents<int32_t, 32, 16>());
  tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tp0(sm_p[0], extents<int32_t, 32, 16>());
  tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tp1(sm_p[1], extents<int32_t, 32, 16>());
  tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tp2(sm_p[2], extents<int32_t, 32, 16>());
  tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tp3(sm_p[3], extents<int32_t, 32, 16>());

  auto p0s = tp0.slice(0, 0);
  auto v0s = tkv.slice(0, 0);
  auto a0_lo = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  auto a0_hi = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  auto a1_lo = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  auto a1_hi = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  auto a2_lo = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  auto a2_hi = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  auto a3_lo = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  auto a3_hi = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < a0_lo.get_capacity(); ++i) {
    a0_lo[i] = 0.0f; a0_hi[i] = 0.0f;
    a1_lo[i] = 0.0f; a1_hi[i] = 0.0f;
    a2_lo[i] = 0.0f; a2_hi[i] = 0.0f;
    a3_lo[i] = 0.0f; a3_hi[i] = 0.0f;
  }

  float m[4][4];
  float l[4][4];
  #pragma clang loop unroll(full)
  for (uint qi = 0u; qi < 4u; ++qi) {
    for (uint i = 0u; i < 4u; ++i) { m[qi][i] = -INFINITY; l[qi][i] = 0.0f; }
  }

  const ulong slot_base = ulong(slot) * a.kv_stride_slot * a.n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;

  for (uint kb = kb_start; kb < k_max; kb += kb_step) {
    const uint bk = min(32u, k_max - kb);
    mg_nax_load_kv32(k_cache, slot_base, kvh_off, step_stride, kb, bk, is_sliding, a.ring_mask, sm_kv, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_pos = kb + lane;
    for (uint qi = 0u; qi < nr; ++qi) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(
          const_cast<device bfloat*>(q + q_off[qi]), dextents<int32_t, 2>(128, 16));
      auto qa = tq.slice(0, 0);
      auto qb = tq.slice(64, 0);
      auto ka = tkv.slice(0, 0);
      auto kb_s = tkv.slice(64, 0);
      auto s = op_qk.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(ka)>, float>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < s.get_capacity(); ++i) s[i] = 0.0f;
      op_qk.run(qa, ka, s);
      op_qk.run(qb, kb_s, s);
      s.store(ts);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint qp = q_pos[qi];
      const bool ok_k = (lane < bk) && (k_pos <= qp) && (!is_sliding || (qp - k_pos) < a.window);
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        const uint h = sg * 4u + i;
        const float sc = ok_k ? (sm_s[h * 32u + lane] * a.sm_scale) : -INFINITY;
        const float tm = simd_max(sc);
        const float nm = max(m[qi][i], tm);
        const float alpha = (m[qi][i] == -INFINITY) ? 0.0f : precise::exp(m[qi][i] - nm);
        const float p = (ok_k && nm > -INFINITY) ? precise::exp(sc - nm) : 0.0f;
        l[qi][i] = l[qi][i] * alpha + simd_sum(p);
        m[qi][i] = nm;
        sm_p[qi][h * 32u + lane] = bfloat(p);
        if (lane == 0u) sm_a[qi][h] = alpha;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a0_lo.get_capacity(); ++i) {
      if (a0_lo.is_valid_element(i)) {
        const uint h = uint(a0_lo.get_multidimensional_index(i)[1]);
        a0_lo[i] *= sm_a[0][h]; a0_hi[i] *= sm_a[0][h];
        if (nr > 1u) { a1_lo[i] *= sm_a[1][h]; a1_hi[i] *= sm_a[1][h]; }
        if (nr > 2u) { a2_lo[i] *= sm_a[2][h]; a2_hi[i] *= sm_a[2][h]; }
        if (nr > 3u) { a3_lo[i] *= sm_a[3][h]; a3_hi[i] *= sm_a[3][h]; }
      }
    }
    mg_nax_load_kv32(v_cache, slot_base, kvh_off, step_stride, kb, bk, is_sliding, a.ring_mask, sm_kv, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
      auto va = tkv.slice(0, 0);
      auto vb = tkv.slice(64, 0);
      auto p0 = tp0.slice(0, 0);
      op_pv.run(p0, va, a0_lo); op_pv.run(p0, vb, a0_hi);
      if (nr > 1u) { auto p1 = tp1.slice(0, 0); op_pv.run(p1, va, a1_lo); op_pv.run(p1, vb, a1_hi); }
      if (nr > 2u) { auto p2 = tp2.slice(0, 0); op_pv.run(p2, va, a2_lo); op_pv.run(p2, vb, a2_hi); }
      if (nr > 3u) { auto p3 = tp3.slice(0, 0); op_pv.run(p3, va, a3_lo); op_pv.run(p3, vb, a3_hi); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write partial (part_o, part_m, part_l) for mg_attn_reduce
  if (lane == 0u) {
    for (uint qi = 0u; qi < nr; ++qi) {
      const uint r = r0 + qi;
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        const uint h = kvh * 16u + sg * 4u + i;
        const ulong idx = (ulong(r) * a.n_heads + h) * a.splits + sp;
        part_m[idx] = m[qi][i];
        part_l[idx] = l[qi][i];
      }
    }
  }
  auto write_part = [&](uint qi, thread auto& alo, thread auto& ahi) {
    const uint r = r0 + qi;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < alo.get_capacity(); ++i) {
      if (alo.is_valid_element(i)) {
        const auto idx = alo.get_multidimensional_index(i);
        const uint h = kvh * 16u + uint(idx[1]), d = uint(idx[0]);
        const ulong base = ((ulong(r) * a.n_heads + h) * a.splits + sp) * 128u;
        part_o[base + d] = alo[i];
        part_o[base + d + 64u] = ahi[i];
      }
    }
  };
  write_part(0u, a0_lo, a0_hi);
  if (nr > 1u) write_part(1u, a1_lo, a1_hi);
  if (nr > 2u) write_part(2u, a2_lo, a2_hi);
  if (nr > 3u) write_part(3u, a3_lo, a3_hi);
}
#endif
