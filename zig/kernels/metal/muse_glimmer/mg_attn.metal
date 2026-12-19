// Muse Glimmer 1.5 GQA Attention (32Q / 2KV = 16:1 GQA, head_dim=128) with Fused Sigmoid Output Gate:
// 1. Decode/Verify Split-K FlashDecoding (constant split-K for 0-ULP 1..16-row parity)
// 2. Metal 4 NAX 16x1 FlashAttention Prefill (BQ=2, BK=32, 16 Q-heads x 1 KV-head)
// 3. Scalar Tiled Prefill FlashAttention fallback
#include "mg_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

// 1. Decode / verify Split-K GQA FlashDecoding (fuses sigmoid(gate) when splits == 1).
// Grid: (n_heads / 4, rows, splits), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_attn_decode_split(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const RowMeta* mrows [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    device float* part_o [[buffer(5)]],
    device float* part_m [[buffer(6)]],
    device float* part_l [[buffer(7)]],
    device const bfloat* gate [[buffer(8)]],
    constant AttnArgs& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  const uint sp = tg.z;
  if (r >= a.rows || h >= a.n_heads || sp >= a.splits) return;

  const uint gqa = a.n_heads / a.n_kv;
  const uint kvh = h / gqa;
  const RowMeta meta = mrows[r];
  const uint pos = meta.pos;
  const uint slot = meta.slot;

  const bool is_sliding = (a.ring_mask != 0u);
  const uint k_min = (is_sliding && (pos + 1u) > a.window) ? (pos + 1u - a.window) : 0u;
  const uint k_len = (pos + 1u) - k_min;

  const uint chunk = (k_len + a.splits - 1u) / a.splits;
  const uint s_lo = min(k_len, sp * chunk);
  const uint s_hi = min(k_len, s_lo + chunk);

  const uint d0 = lane * 4u;
  const ulong head_base = (ulong(r) * a.n_heads + h) * 128u;
  device const uint2* q_ptr = reinterpret_cast<device const uint2*>(q + head_base);
  const float4 qv = mg_bf16x4(q_ptr[lane]);

  float4 acc = float4(0.0f);
  float m_val = -INFINITY;
  float l_val = 0.0f;

  const ulong slot_base = ulong(slot) * a.kv_stride_slot * a.n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;

  for (uint t = s_lo; t < s_hi; ++t) {
    const uint k_pos = k_min + t;
    const uint cpos = is_sliding ? (k_pos & a.ring_mask) : k_pos;
    const ulong kv_off = slot_base + ulong(cpos) * step_stride + kvh_off;
    device const uint2* kp = reinterpret_cast<device const uint2*>(k_cache + kv_off);
    device const uint2* vp = reinterpret_cast<device const uint2*>(v_cache + kv_off);
    const float4 kv = mg_bf16x4(kp[lane]);
    const float4 vv = mg_bf16x4(vp[lane]);

    const float score = simd_sum(dot(qv, kv)) * a.sm_scale;
    const float new_m = max(m_val, score);
    const float exp_old = (m_val == -INFINITY) ? 0.0f : precise::exp(m_val - new_m);
    const float exp_cur = precise::exp(score - new_m);
    acc = acc * exp_old + vv * exp_cur;
    l_val = l_val * exp_old + exp_cur;
    m_val = new_m;
  }

  if (a.splits == 1u) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device const uint2* gp = reinterpret_cast<device const uint2*>(gate + head_base);
    const float4 gv = mg_bf16x4(gp[lane]);
    const float4 av = float4(bfloat4(acc * inv_l));
    const float4 gated = float4(
        mg_sigmoid(gv.x) * av.x,
        mg_sigmoid(gv.y) * av.y,
        mg_sigmoid(gv.z) * av.z,
        mg_sigmoid(gv.w) * av.w);
    device uint2* op = reinterpret_cast<device uint2*>(out + head_base);
    op[lane] = mg_pack_bf4(gated);
  } else {
    const ulong idx = (ulong(r) * a.n_heads + h) * a.splits + sp;
    device float* po = part_o + idx * 128u + d0;
    po[0] = acc.x; po[1] = acc.y; po[2] = acc.z; po[3] = acc.w;
    if (lane == 0u) {
      part_m[idx] = m_val;
      part_l[idx] = l_val;
    }
  }
}

// 2. Reduce Split-K attention partials + fused sigmoid(gate) -> final bf16 out.
// Grid: (n_heads / 4, rows, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_attn_reduce(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant AttnArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  if (r >= a.rows || h >= a.n_heads) return;

  const ulong base = (ulong(r) * a.n_heads + h) * a.splits;
  const uint d0 = lane * 4u;

  float m_max = -INFINITY;
  for (uint sp = 0u; sp < a.splits; ++sp) {
    m_max = max(m_max, part_m[base + sp]);
  }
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
  const ulong head_base = (ulong(r) * a.n_heads + h) * 128u;
  device const uint2* gp = reinterpret_cast<device const uint2*>(gate + head_base);
  const float4 gv = mg_bf16x4(gp[lane]);
  const float4 av = float4(bfloat4(acc * inv_l));
  const float4 gated = float4(
      mg_sigmoid(gv.x) * av.x,
      mg_sigmoid(gv.y) * av.y,
      mg_sigmoid(gv.z) * av.z,
      mg_sigmoid(gv.w) * av.w);
  device uint2* op = reinterpret_cast<device uint2*>(out + head_base);
  op[lane] = mg_pack_bf4(gated);
}

// 3. Scalar Tiled Prefill FlashAttention fallback (fused sigmoid gate).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_attn_prefill(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const RowMeta* mrows [[buffer(3)]],
    device const bfloat* gate [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant AttnArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat sm_k[32u * 128u];
  threadgroup bfloat sm_v[32u * 128u];

  const uint h = tg.x;
  const uint r0 = tg.y * 4u;
  if (h >= a.n_heads || r0 >= a.rows) return;

  const uint r = r0 + sg;
  const bool valid_r = (r < a.rows);
  const uint gqa = a.n_heads / a.n_kv;
  const uint kvh = h / gqa;
  const bool is_sliding = (a.ring_mask != 0u);

  const RowMeta m_first = mrows[r0];
  const uint r_last = min(r0 + 3u, a.rows - 1u);
  const RowMeta m_last = mrows[r_last];
  const uint slot = m_first.slot;
  const uint q_pos = valid_r ? mrows[r].pos : 0u;

  const uint k_min = (is_sliding && (m_first.pos + 1u) > a.window) ? (m_first.pos + 1u - a.window) : 0u;
  const uint k_max = m_last.pos + 1u;

  const ulong head_base = (ulong(r) * a.n_heads + h) * 128u;
  float4 qv = float4(0.0f);
  if (valid_r) {
    device const uint2* qp = reinterpret_cast<device const uint2*>(q + head_base);
    qv = mg_bf16x4(qp[lane]);
  }

  float4 acc = float4(0.0f);
  float m_val = -INFINITY;
  float l_val = 0.0f;

  const ulong slot_base = ulong(slot) * a.kv_stride_slot * a.n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;

  const uint t_row_base = tid >> 5;
  const uint t_col = tid & 31u;

  for (uint kb = k_min; kb < k_max; kb += 32u) {
    const uint bk = min(32u, k_max - kb);
    #pragma clang loop unroll(full)
    for (uint step = 0u; step < 8u; ++step) {
      const uint j = step * 4u + t_row_base;
      if (j < bk) {
        const uint k_pos = kb + j;
        const uint cpos = is_sliding ? (k_pos & a.ring_mask) : k_pos;
        const ulong kv_off = slot_base + ulong(cpos) * step_stride + kvh_off;
        device const uint2* kp = reinterpret_cast<device const uint2*>(k_cache + kv_off);
        device const uint2* vp = reinterpret_cast<device const uint2*>(v_cache + kv_off);
        threadgroup uint2* sk = reinterpret_cast<threadgroup uint2*>(sm_k + j * 128u);
        threadgroup uint2* sv = reinterpret_cast<threadgroup uint2*>(sm_v + j * 128u);
        sk[t_col] = kp[t_col];
        sv[t_col] = vp[t_col];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_r) {
      for (uint j = 0u; j < bk; ++j) {
        const uint k_pos = kb + j;
        if (k_pos > q_pos) break;
        if (is_sliding && (q_pos - k_pos) >= a.window) continue;
        threadgroup const uint2* sk = reinterpret_cast<threadgroup const uint2*>(sm_k + j * 128u);
        threadgroup const uint2* sv = reinterpret_cast<threadgroup const uint2*>(sm_v + j * 128u);
        const float4 kv = mg_bf16x4(sk[lane]);
        const float4 vv = mg_bf16x4(sv[lane]);
        const float score = simd_sum(dot(qv, kv)) * a.sm_scale;
        const float new_m = max(m_val, score);
        const float exp_old = (m_val == -INFINITY) ? 0.0f : precise::exp(m_val - new_m);
        const float exp_cur = precise::exp(score - new_m);
        acc = acc * exp_old + vv * exp_cur;
        l_val = l_val * exp_old + exp_cur;
        m_val = new_m;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (valid_r) {
    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    device const uint2* gp = reinterpret_cast<device const uint2*>(gate + head_base);
    const float4 gv = mg_bf16x4(gp[lane]);
    const float4 av = float4(bfloat4(acc * inv_l));
    const float4 gated = float4(
        mg_sigmoid(gv.x) * av.x,
        mg_sigmoid(gv.y) * av.y,
        mg_sigmoid(gv.z) * av.z,
        mg_sigmoid(gv.w) * av.w);
    device uint2* op = reinterpret_cast<device uint2*>(out + head_base);
    op[lane] = mg_pack_bf4(gated);
  }
}

// 4. Metal 4 NAX 16:1 GQA FlashAttention Prefill (16 Q-heads x 1 KV-head, D=128, BK=32, BQ=2 shared KV, fused sigmoid gate).
// Grid: (n_kv, ceil(rows / 2), 1), TG: (128, 1, 1).
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline void mg_nax_load_kv32(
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
  const uint row_base = tid >> 5;
  const uint col = tid & 31u; // 32 uint2s = 128 bf16s
  #pragma clang loop unroll(full)
  for (uint step = 0u; step < 8u; ++step) {
    const uint j = step * 4u + row_base;
    threadgroup uint2* dst = reinterpret_cast<threadgroup uint2*>(sm_kv + j * 128u);
    if (j < bk) {
      const uint k_pos = kb + j;
      const uint cpos = is_sliding ? (k_pos & ring_mask) : k_pos;
      const ulong kv_off = slot_base + ulong(cpos) * step_stride + kvh_off;
      device const uint2* src = reinterpret_cast<device const uint2*>(cache + kv_off);
      dst[col] = src[col];
    } else {
      dst[col] = uint2(0u);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_attn_prefill_nax(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device const RowMeta* mrows [[buffer(3)]],
    device const bfloat* gate [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant AttnArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  const uint kvh = tg.x;
  const uint r0 = tg.y * 2u;
  if (kvh >= a.n_kv || r0 >= a.rows) return;
  const uint r1 = min(r0 + 1u, a.rows - 1u);
  const bool has_r1 = (r0 + 1u) < a.rows;

  const RowMeta mr0 = mrows[r0];
  const RowMeta mr1 = mrows[r1];
  const uint slot = mr0.slot;
  const uint q0_pos = mr0.pos;
  const uint q1_pos = mr1.pos;
  const bool is_sliding = (a.ring_mask != 0u);
  const uint k_min = (is_sliding && (q0_pos + 1u) > a.window) ? (q0_pos + 1u - a.window) : 0u;
  const uint k_max = max(q0_pos, q1_pos) + 1u;

  threadgroup bfloat sm_kv[32u * 128u];
  threadgroup float sm_s0[16u * 32u];
  threadgroup float sm_s1[16u * 32u];
  threadgroup bfloat sm_p0[16u * 32u];
  threadgroup bfloat sm_p1[16u * 32u];
  threadgroup float sm_a0[16u];
  threadgroup float sm_a1[16u];

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(
      16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

  tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> tkv(
      sm_kv, extents<int32_t, 128, 32>());
  tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline> ts0(
      sm_s0, extents<int32_t, 32, 16>());
  tensor<threadgroup float, extents<int32_t, 32, 16>, tensor_inline> ts1(
      sm_s1, extents<int32_t, 32, 16>());
  tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tp0(
      sm_p0, extents<int32_t, 32, 16>());
  tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tp1(
      sm_p1, extents<int32_t, 32, 16>());

  const ulong q0_off = (ulong(r0) * a.n_heads + ulong(kvh) * 16u) * 128u;
  const ulong q1_off = (ulong(r1) * a.n_heads + ulong(kvh) * 16u) * 128u;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq0(
      const_cast<device bfloat*>(q + q0_off), dextents<int32_t, 2>(128, 16));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq1(
      const_cast<device bfloat*>(q + q1_off), dextents<int32_t, 2>(128, 16));

  auto p0s = tp0.slice(0, 0);
  auto p1s = tp1.slice(0, 0);
  auto v0s = tkv.slice(0, 0);
  auto a0_lo = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  auto a0_hi = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  auto a1_lo = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(p1s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  auto a1_hi = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(p1s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < a0_lo.get_capacity(); ++i) {
    a0_lo[i] = 0.0f; a0_hi[i] = 0.0f;
    a1_lo[i] = 0.0f; a1_hi[i] = 0.0f;
  }

  // Each SG owns 4 of the 16 Q-heads during the 32-lane online softmax step.
  float m0[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
  float l0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  float m1[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
  float l1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

  const ulong slot_base = ulong(slot) * a.kv_stride_slot * a.n_kv * 128u;
  const ulong kvh_off = ulong(kvh) * 128u;
  const ulong step_stride = ulong(a.n_kv) * 128u;

  for (uint kb = k_min; kb < k_max; kb += 32u) {
    const uint bk = min(32u, k_max - kb);

    // 1. Load K tile [bk, 128] into sm_kv.
    mg_nax_load_kv32(k_cache, slot_base, kvh_off, step_stride, kb, bk, is_sliding, a.ring_mask, sm_kv, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Q0 @ K^T -> sm_s0 and Q1 @ K^T -> sm_s1 back-to-back (1 barrier instead of 2!).
    {
      auto q0a = tq0.slice(0, 0);
      auto q0b = tq0.slice(64, 0);
      auto ka = tkv.slice(0, 0);
      auto kb_s = tkv.slice(64, 0);
      auto s0 = op_qk.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(q0a)>, metal::remove_addrspace_t<decltype(ka)>, float>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < s0.get_capacity(); ++i) s0[i] = 0.0f;
      op_qk.run(q0a, ka, s0);
      op_qk.run(q0b, kb_s, s0);
      s0.store(ts0);
      if (has_r1) {
        auto q1a = tq1.slice(0, 0);
        auto q1b = tq1.slice(64, 0);
        auto s1 = op_qk.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(q1a)>, metal::remove_addrspace_t<decltype(ka)>, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < s1.get_capacity(); ++i) s1[i] = 0.0f;
        op_qk.run(q1a, ka, s1);
        op_qk.run(q1b, kb_s, s1);
        s1.store(ts1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Fused online softmax for Q0 & Q1 + load V tile into sm_kv (1 barrier instead of 3!).
    const uint k_pos = kb + lane;
    const bool ok0_k = (lane < bk) && (k_pos <= q0_pos) && (!is_sliding || (q0_pos - k_pos) < a.window);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      const uint h = sg * 4u + i;
      const float sc = ok0_k ? (sm_s0[h * 32u + lane] * a.sm_scale) : -INFINITY;
      const float tm = simd_max(sc);
      const float nm = max(m0[i], tm);
      const float alpha = (m0[i] == -INFINITY) ? 0.0f : precise::exp(m0[i] - nm);
      const float p = (ok0_k && nm > -INFINITY) ? precise::exp(sc - nm) : 0.0f;
      l0[i] = l0[i] * alpha + simd_sum(p);
      m0[i] = nm;
      sm_p0[h * 32u + lane] = bfloat(p);
      if (lane == 0u) sm_a0[h] = alpha;
    }
    if (has_r1) {
      const bool ok1_k = (lane < bk) && (k_pos <= q1_pos) && (!is_sliding || (q1_pos - k_pos) < a.window);
      #pragma clang loop unroll(full)
      for (uint i = 0u; i < 4u; ++i) {
        const uint h = sg * 4u + i;
        const float sc = ok1_k ? (sm_s1[h * 32u + lane] * a.sm_scale) : -INFINITY;
        const float tm = simd_max(sc);
        const float nm = max(m1[i], tm);
        const float alpha = (m1[i] == -INFINITY) ? 0.0f : precise::exp(m1[i] - nm);
        const float p = (ok1_k && nm > -INFINITY) ? precise::exp(sc - nm) : 0.0f;
        l1[i] = l1[i] * alpha + simd_sum(p);
        m1[i] = nm;
        sm_p1[h * 32u + lane] = bfloat(p);
        if (lane == 0u) sm_a1[h] = alpha;
      }
    }
    mg_nax_load_kv32(v_cache, slot_base, kvh_off, step_stride, kb, bk, is_sliding, a.ring_mask, sm_kv, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Rescale running accumulators + P @ V via Metal 4 NAX tensor cores.
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a0_lo.get_capacity(); ++i) {
      if (a0_lo.is_valid_element(i)) {
        const uint h = uint(a0_lo.get_multidimensional_index(i)[1]);
        a0_lo[i] *= sm_a0[h];
        a0_hi[i] *= sm_a0[h];
      }
      if (has_r1 && a1_lo.is_valid_element(i)) {
        const uint h = uint(a1_lo.get_multidimensional_index(i)[1]);
        a1_lo[i] *= sm_a1[h];
        a1_hi[i] *= sm_a1[h];
      }
    }
    {
      auto p0 = tp0.slice(0, 0);
      auto va = tkv.slice(0, 0);
      auto vb = tkv.slice(64, 0);
      op_pv.run(p0, va, a0_lo);
      op_pv.run(p0, vb, a0_hi);
      if (has_r1) {
        auto p1 = tp1.slice(0, 0);
        op_pv.run(p1, va, a1_lo);
        op_pv.run(p1, vb, a1_hi);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Finalize: store 1/l into sm_a0/sm_a1, normalize + fused sigmoid(gate), write out.
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
      const uint h = sg * 4u + i;
      sm_a0[h] = (l0[i] > 0.0f) ? (1.0f / l0[i]) : 0.0f;
      if (has_r1) sm_a1[h] = (l1[i] > 0.0f) ? (1.0f / l1[i]) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device bfloat* o0 = out + q0_off;
  device const bfloat* g0 = gate + q0_off;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < a0_lo.get_capacity(); ++i) {
    if (a0_lo.is_valid_element(i)) {
      const auto idx = a0_lo.get_multidimensional_index(i);
      const uint h = uint(idx[1]), d = uint(idx[0]);
      const float inv = sm_a0[h];
      const ulong off_lo = ulong(h) * 128u + d;
      const ulong off_hi = off_lo + 64u;
      o0[off_lo] = bfloat(mg_sigmoid(float(g0[off_lo])) * float(bfloat(a0_lo[i] * inv)));
      o0[off_hi] = bfloat(mg_sigmoid(float(g0[off_hi])) * float(bfloat(a0_hi[i] * inv)));
    }
  }
  if (has_r1) {
    device bfloat* o1 = out + q1_off;
    device const bfloat* g1 = gate + q1_off;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a1_lo.get_capacity(); ++i) {
      if (a1_lo.is_valid_element(i)) {
        const auto idx = a1_lo.get_multidimensional_index(i);
        const uint h = uint(idx[1]), d = uint(idx[0]);
        const float inv = sm_a1[h];
        const ulong off_lo = ulong(h) * 128u + d;
        const ulong off_hi = off_lo + 64u;
        o1[off_lo] = bfloat(mg_sigmoid(float(g1[off_lo])) * float(bfloat(a1_lo[i] * inv)));
        o1[off_hi] = bfloat(mg_sigmoid(float(g1[off_hi])) * float(bfloat(a1_hi[i] * inv)));
      }
    }
  }
}

// 5. Cyclic-Tile Split-K Metal 4 NAX 16:1 GQA FlashDecoding (0-ULP bit-exact across rows=1..16, 64x less KV traffic!).
// Every split sp owns all 32-token tiles kb with (kb >> 5) % splits == sp, independent of `rows`!
// Grid: (n_kv, ceil(rows / 4), splits), TG: (128, 1, 1). Reduces via mg_attn_reduce.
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
  auto write_part = [&](uint qi, auto& alo, auto& ahi) {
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
