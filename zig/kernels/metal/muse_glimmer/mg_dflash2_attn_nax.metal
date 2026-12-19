// Muse Glimmer 1.5 DFlash-2 Split-K Metal 4 NAX sliding-window GQA attention kernels.
#include "mg_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct DfAttnArgs {
  uint rows;      // block (16)
  uint n_heads;   // 32
  uint n_kv;      // 8
  uint slot;
  uint pos0;      // anchor position (block spans pos0 .. pos0 + rows - 1)
  uint window;    // 2048
  uint ring_size; // 4096
  uint ring_mask; // 4095
  uint splits;    // 1 (direct write) or 8 (Split-K -> mg_df_attn_reduce)
  float sm_scale; // 1 / sqrt(128)
};

// Split-K Metal 4 NAX 16-row non-causal sliding-window GQA attention for DFlash-2.
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_df_attn_nax(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* part_o [[buffer(4)]],
    device float* part_m [[buffer(5)]],
    device float* part_l [[buffer(6)]],
    constant DfAttnArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  const uint h = tg.x;
  const uint sp = tg.y;
  if (h >= a.n_heads || sp >= a.splits || a.rows != 16u) return;
  const uint kvh = h / (a.n_heads / a.n_kv);

  const uint lo_min = (a.pos0 + 1u > a.window) ? (a.pos0 + 1u - a.window) : 0u;
  const uint hi = a.pos0 + 16u;
  const uint kb_start = lo_min + sp * 32u;
  const uint kb_step = a.splits * 32u;

  if (a.splits > 1u && kb_start >= hi) {
    if (lane == 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        const uint r = sg * 4u + i;
        const ulong idx = (ulong(r) * a.n_heads + h) * a.splits + sp;
        part_m[idx] = -INFINITY;
        part_l[idx] = 0.0f;
      }
    }
    return;
  }

  threadgroup bfloat sm_q[16u * 128u];
  threadgroup bfloat sm_kv[32u * 128u];
  threadgroup float sm_s[16u * 32u];
  threadgroup bfloat sm_p[16u * 32u];
  threadgroup float sm_a[16u];

  const uint t_row = tid >> 5;
  const uint t_col = tid & 31u;
  #pragma clang loop unroll(full)
  for (uint step = 0u; step < 4u; ++step) {
    const uint r = step * 4u + t_row;
    device const uint2* qp = reinterpret_cast<device const uint2*>(q + (ulong(r) * a.n_heads + h) * 128u);
    threadgroup uint2* sq = reinterpret_cast<threadgroup uint2*>(sm_q + r * 128u);
    sq[t_col] = qp[t_col];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(
      16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

  tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline> tq(sm_q, extents<int32_t, 128, 16>());
  tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> tkv(sm_kv, extents<int32_t, 128, 32>());
  tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline> ts(sm_s, extents<int32_t, 32, 16>());
  tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tp(sm_p, extents<int32_t, 32, 16>());

  auto ps = tp.slice(0, 0);
  auto vs = tkv.slice(0, 0);
  auto acc_lo = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ps)>, metal::remove_addrspace_t<decltype(vs)>, float>();
  auto acc_hi = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ps)>, metal::remove_addrspace_t<decltype(vs)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
    acc_lo[i] = 0.0f;
    acc_hi[i] = 0.0f;
  }

  float m[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
  float l[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  uint row_lo[4];
  #pragma clang loop unroll(full)
  for (uint i = 0u; i < 4u; ++i) {
    const uint p = a.pos0 + sg * 4u + i;
    row_lo[i] = (p + 1u > a.window) ? (p + 1u - a.window) : 0u;
  }

  const ulong slot_base = ulong(a.slot) * a.ring_size * a.n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;

  auto load_kv32 = [&](device const bfloat* cache, uint kb, uint bk) {
    #pragma clang loop unroll(full)
    for (uint step = 0u; step < 8u; ++step) {
      const uint j = step * 4u + t_row;
      threadgroup uint2* dst = reinterpret_cast<threadgroup uint2*>(sm_kv + j * 128u);
      if (j < bk) {
        const uint cpos = (kb + j) & a.ring_mask;
        device const uint2* src = reinterpret_cast<device const uint2*>(cache + slot_base + ulong(cpos) * step_stride + kvh_off);
        dst[t_col] = src[t_col];
      } else {
        dst[t_col] = uint2(0u, 0u);
      }
    }
  };

  for (uint kb = kb_start; kb < hi; kb += kb_step) {
    const uint bk = min(32u, hi - kb);
    load_kv32(k_cache, kb, bk);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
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
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint k_pos = kb + lane;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      const uint r = sg * 4u + i;
      const bool ok_k = (lane < bk) && (k_pos >= row_lo[i]);
      const float sc = ok_k ? (sm_s[r * 32u + lane] * a.sm_scale) : -INFINITY;
      const float tm = simd_max(sc);
      const float nm = max(m[i], tm);
      const float alpha = (m[i] == -INFINITY) ? 0.0f : precise::exp(m[i] - nm);
      const float p = (ok_k && nm > -INFINITY) ? precise::exp(sc - nm) : 0.0f;
      l[i] = l[i] * alpha + simd_sum(p);
      m[i] = nm;
      sm_p[r * 32u + lane] = bfloat(p);
      if (lane == 0u) sm_a[r] = alpha;
    }
    load_kv32(v_cache, kb, bk);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
      if (acc_lo.is_valid_element(i)) {
        const uint r = uint(acc_lo.get_multidimensional_index(i)[1]);
        acc_lo[i] *= sm_a[r];
        acc_hi[i] *= sm_a[r];
      }
    }
    {
      auto p_s = tp.slice(0, 0);
      auto va = tkv.slice(0, 0);
      auto vb = tkv.slice(64, 0);
      op_pv.run(p_s, va, acc_lo);
      op_pv.run(p_s, vb, acc_hi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (a.splits == 1u) {
    if (lane == 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        const uint r = sg * 4u + i;
        sm_a[r] = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
      if (acc_lo.is_valid_element(i)) {
        const auto idx = acc_lo.get_multidimensional_index(i);
        const uint r = uint(idx[1]), d = uint(idx[0]);
        const float inv = sm_a[r];
        device bfloat* op = out + (ulong(r) * a.n_heads + h) * 128u;
        op[d] = bfloat(acc_lo[i] * inv);
        op[d + 64u] = bfloat(acc_hi[i] * inv);
      }
    }
  } else {
    if (lane == 0u) {
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        const uint r = sg * 4u + i;
        const ulong idx = (ulong(r) * a.n_heads + h) * a.splits + sp;
        part_m[idx] = m[i];
        part_l[idx] = l[i];
      }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
      if (acc_lo.is_valid_element(i)) {
        const auto idx = acc_lo.get_multidimensional_index(i);
        const uint r = uint(idx[1]), d = uint(idx[0]);
        const ulong base = ((ulong(r) * a.n_heads + h) * a.splits + sp) * 128u;
        part_o[base + d] = acc_lo[i];
        part_o[base + d + 64u] = acc_hi[i];
      }
    }
  }
}

// Reduce Split-K DFlash-2 NAX attention partials into final bf16 out.
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_df_attn_reduce(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant DfAttnArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  if (r >= a.rows || h >= a.n_heads) return;
  const ulong base = (ulong(r) * a.n_heads + h) * a.splits;
  const uint d0 = lane * 4u;
  float m_max = -INFINITY;
  for (uint sp = 0u; sp < a.splits; ++sp) m_max = max(m_max, part_m[base + sp]);
  float4 acc = float4(0.0f);
  float l_tot = 0.0f;
  for (uint sp = 0u; sp < a.splits; ++sp) {
    const float ms = part_m[base + sp];
    const float ls = part_l[base + sp];
    if (ls > 0.0f && ms > -INFINITY) {
      const float w = precise::exp(ms - m_max);
      device const float* po = part_o + (base + sp) * 128u + d0;
      acc += float4(po[0], po[1], po[2], po[3]) * w;
      l_tot += ls * w;
    }
  }
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  device uint2* op = reinterpret_cast<device uint2*>(out + (ulong(r) * a.n_heads + h) * 128u);
  op[lane] = mg_pack_bf4(acc * inv_l);
}
#endif
