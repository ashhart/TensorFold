// Metal 4 NAX blocked Flash-MQA (16 Q-heads x 1 KV-head, D=256, BK=32, BQ=2 shared KV) for NemoChonk DSA.
#include "nc_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant constexpr uint N_HEADS = 16;
constant constexpr uint HEAD_DIM = 256;
constant constexpr float MQA_SCALE = 0.0625f;

struct DsaRow {
  uint slot;
  uint pos;
};

struct DsaArgs {
  uint rows;
  uint slot_keys;
  uint topk;
  uint use_sparse;
  uint splits;
  uint qkv_stride;
  uint has_ix;
  uint row_base;
  uint scores_stride;
  uint n_heads;
  uint ix_heads;
  float ix_w_scale;
};

// Load 32 K or V vectors (kv_part: 0=K, 1=V) of [32, 256] into sm_kv using 128 threads (64 elems/thread).
inline void nc_dsa_load_kv32(
    device const uchar* kv_cache,
    device const uint* idx_row,
    ulong slot_base,
    uint blk,
    uint n_keys,
    uint sparse,
    uint kv_part,
    threadgroup bfloat* sm_kv,
    uint tid) {
  const uint k_base = tid >> 5;
  const uint lane = tid & 31u;
  const uint d0 = lane << 3;
  #pragma clang loop unroll(full)
  for (uint iter = 0; iter < 8; ++iter) {
    const uint ki = k_base + iter * 4u;
    const uint idx = blk + ki;
    threadgroup bfloat* dst = sm_kv + ki * HEAD_DIM + d0;
    if (idx < n_keys) {
      const uint key_pos = sparse ? idx_row[idx] : idx;
      const ulong entry = slot_base + key_pos;
      device const uint4* src4 = reinterpret_cast<device const uint4*>(
          reinterpret_cast<device const bfloat*>(kv_cache) + entry * 512ul + kv_part * 256ul + d0);
      *reinterpret_cast<threadgroup uint4*>(dst) = *src4;
    } else {
      *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_dsa_mqa_nax(
    device const bfloat* qkv [[buffer(0)]],
    device const uchar* kv_cache [[buffer(1)]],
    device const DsaRow* mrows [[buffer(2)]],
    device const uint* topk_idx [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant DsaArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  const uint r0 = tg.x * 2u;
  const uint h_base = tg.y * 16u;
  if (r0 >= a.rows || h_base >= a.n_heads) return;
  const uint r1 = min(r0 + 1u, a.rows - 1u);
  const bool has_r1 = (r0 + 1u) < a.rows;

  threadgroup bfloat sm_kv[32u * HEAD_DIM];
  threadgroup float sm_s[N_HEADS * 32u];
  threadgroup bfloat sm_p0[N_HEADS * 32u];
  threadgroup bfloat sm_p1[N_HEADS * 32u];
  threadgroup float sm_a0[N_HEADS];
  threadgroup float sm_a1[N_HEADS];

  const DsaRow mr0 = mrows[r0];
  const DsaRow mr1 = mrows[r1];
  const uint c0 = mr0.pos + 1u;
  const uint c1 = mr1.pos + 1u;
  const bool sp0 = (a.use_sparse != 0u && c0 > a.topk);
  const bool sp1 = (a.use_sparse != 0u && c1 > a.topk);
  const bool share_kv = has_r1 && !sp0 && !sp1 && (mr0.slot == mr1.slot);

  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(
      16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

  tensor<threadgroup bfloat, extents<int32_t, HEAD_DIM, 32>, tensor_inline> tkv(
      sm_kv, extents<int32_t, HEAD_DIM, 32>());
  tensor<threadgroup float, extents<int32_t, 32, N_HEADS>, tensor_inline> ts(
      sm_s, extents<int32_t, 32, N_HEADS>());
  tensor<threadgroup bfloat, extents<int32_t, 32, N_HEADS>, tensor_inline> tp0(
      sm_p0, extents<int32_t, 32, N_HEADS>());
  tensor<threadgroup bfloat, extents<int32_t, 32, N_HEADS>, tensor_inline> tp1(
      sm_p1, extents<int32_t, 32, N_HEADS>());
  auto p0s = tp0.slice(0, 0);
  auto p1s = tp1.slice(0, 0);
  auto v0s = tkv.slice(0, 0);

  if (share_kv) {
    const uint n_keys = max(c0, c1);
    const ulong slot_base = ulong(mr0.slot) * a.slot_keys;
    device bfloat* q0_base = const_cast<device bfloat*>(qkv + ulong(r0) * a.qkv_stride + h_base * HEAD_DIM);
    device bfloat* q1_base = const_cast<device bfloat*>(qkv + ulong(r1) * a.qkv_stride + h_base * HEAD_DIM);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq0(q0_base, dextents<int32_t, 2>(HEAD_DIM, N_HEADS));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq1(q1_base, dextents<int32_t, 2>(HEAD_DIM, N_HEADS));

    auto a0 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    auto a1 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    auto a2 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    auto a3 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    auto b0 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    auto b1 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    auto b2 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    auto b3 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a0.get_capacity(); ++i) {
      a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f;
      b0[i] = 0.0f; b1[i] = 0.0f; b2[i] = 0.0f; b3[i] = 0.0f;
    }
    float rm0[4] = { -1e30f, -1e30f, -1e30f, -1e30f }, rl0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float rm1[4] = { -1e30f, -1e30f, -1e30f, -1e30f }, rl1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint blk = 0; blk < n_keys; blk += 32u) {
      nc_dsa_load_kv32(kv_cache, topk_idx, slot_base, blk, n_keys, 0u, 0u, sm_kv, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Query 0: Q0 @ K^T -> softmax -> sm_p0
      if (blk < c0) {
        auto q0_0 = tq0.slice(0, 0); auto k0_0 = tkv.slice(0, 0);
        auto tot_s = op_qk.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(q0_0)>, metal::remove_addrspace_t<decltype(k0_0)>, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < tot_s.get_capacity(); ++i) tot_s[i] = 0.0f;
        #pragma clang loop unroll(full)
        for (int d = 0; d < 256; d += 64) { auto qs = tq0.slice(d, 0); auto ks = tkv.slice(d, 0); op_qk.run(qs, ks, tot_s); }
        tot_s.store(ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool vk = (blk + lane) < c0;
        #pragma clang loop unroll(full)
        for (uint hi = 0; hi < 4u; ++hi) {
          const uint h = sg * 4u + hi;
          const float raw_s = sm_s[h * 32u + lane] * MQA_SCALE;
          const float bmax = simd_max(vk ? raw_s : -1e30f);
          const float nm = (blk == 0u) ? bmax : max(rm0[hi], bmax);
          const float al = (blk == 0u) ? 0.0f : precise::exp(rm0[hi] - nm);
          const float pv = vk ? precise::exp(raw_s - nm) : 0.0f;
          rl0[hi] = fma(rl0[hi], al, simd_sum(pv));
          rm0[hi] = nm;
          sm_p0[h * 32u + lane] = bfloat(pv);
          if (lane == 0u) sm_a0[h] = al;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // Query 1: Q1 @ K^T -> softmax -> sm_p1 (reuses exact same K_blk in sm_kv!)
      if (blk < c1) {
        auto q1_0 = tq1.slice(0, 0); auto k0_0 = tkv.slice(0, 0);
        auto tot_s = op_qk.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(q1_0)>, metal::remove_addrspace_t<decltype(k0_0)>, float>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < tot_s.get_capacity(); ++i) tot_s[i] = 0.0f;
        #pragma clang loop unroll(full)
        for (int d = 0; d < 256; d += 64) { auto qs = tq1.slice(d, 0); auto ks = tkv.slice(d, 0); op_qk.run(qs, ks, tot_s); }
        tot_s.store(ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool vk = (blk + lane) < c1;
        #pragma clang loop unroll(full)
        for (uint hi = 0; hi < 4u; ++hi) {
          const uint h = sg * 4u + hi;
          const float raw_s = sm_s[h * 32u + lane] * MQA_SCALE;
          const float bmax = simd_max(vk ? raw_s : -1e30f);
          const float nm = (blk == 0u) ? bmax : max(rm1[hi], bmax);
          const float al = (blk == 0u) ? 0.0f : precise::exp(rm1[hi] - nm);
          const float pv = vk ? precise::exp(raw_s - nm) : 0.0f;
          rl1[hi] = fma(rl1[hi], al, simd_sum(pv));
          rm1[hi] = nm;
          sm_p1[h * 32u + lane] = bfloat(pv);
          if (lane == 0u) sm_a1[h] = al;
        }
      }

      // Load V_blk ONCE for both query rows!
      nc_dsa_load_kv32(kv_cache, topk_idx, slot_base, blk, n_keys, 0u, 1u, sm_kv, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto vs0 = tkv.slice(0, 0), vs1 = tkv.slice(64, 0), vs2 = tkv.slice(128, 0), vs3 = tkv.slice(192, 0);
      if (blk < c0) {
        if (blk > 0u) {
          #pragma clang loop unroll(full)
          for (ushort i = 0; i < a0.get_capacity(); ++i) if (a0.is_valid_element(i)) {
            const float sc = sm_a0[uint(a0.get_multidimensional_index(i)[1])];
            a0[i] *= sc; a1[i] *= sc; a2[i] *= sc; a3[i] *= sc;
          }
        }
        op_pv.run(p0s, vs0, a0); op_pv.run(p0s, vs1, a1); op_pv.run(p0s, vs2, a2); op_pv.run(p0s, vs3, a3);
      }
      if (blk < c1) {
        if (blk > 0u) {
          #pragma clang loop unroll(full)
          for (ushort i = 0; i < b0.get_capacity(); ++i) if (b0.is_valid_element(i)) {
            const float sc = sm_a1[uint(b0.get_multidimensional_index(i)[1])];
            b0[i] *= sc; b1[i] *= sc; b2[i] *= sc; b3[i] *= sc;
          }
        }
        op_pv.run(p1s, vs0, b0); op_pv.run(p1s, vs1, b1); op_pv.run(p1s, vs2, b2); op_pv.run(p1s, vs3, b3);
      }
      if (blk + 32u < n_keys) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint hi = 0; hi < 4u; ++hi) if (lane == 0u) {
      sm_a0[sg * 4u + hi] = (rl0[hi] > 0.0f) ? (1.0f / rl0[hi]) : 0.0f;
      sm_a1[sg * 4u + hi] = (rl1[hi] > 0.0f) ? (1.0f / rl1[hi]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto obf = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, bfloat>();
    device bfloat* y0 = out + ulong(r0) * (a.n_heads * HEAD_DIM) + h_base * HEAD_DIM;
    device bfloat* y1 = out + ulong(r1) * (a.n_heads * HEAD_DIM) + h_base * HEAD_DIM;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a0.get_capacity(); ++i) obf[i] = a0.is_valid_element(i) ? bfloat(a0[i] * sm_a0[uint(a0.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y0 + 0, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a1.get_capacity(); ++i) obf[i] = a1.is_valid_element(i) ? bfloat(a1[i] * sm_a0[uint(a1.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y0 + 64, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a2.get_capacity(); ++i) obf[i] = a2.is_valid_element(i) ? bfloat(a2[i] * sm_a0[uint(a2.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y0 + 128, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a3.get_capacity(); ++i) obf[i] = a3.is_valid_element(i) ? bfloat(a3[i] * sm_a0[uint(a3.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y0 + 192, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < b0.get_capacity(); ++i) obf[i] = b0.is_valid_element(i) ? bfloat(b0[i] * sm_a1[uint(b0.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y1 + 0, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < b1.get_capacity(); ++i) obf[i] = b1.is_valid_element(i) ? bfloat(b1[i] * sm_a1[uint(b1.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y1 + 64, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < b2.get_capacity(); ++i) obf[i] = b2.is_valid_element(i) ? bfloat(b2[i] * sm_a1[uint(b2.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y1 + 128, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < b3.get_capacity(); ++i) obf[i] = b3.is_valid_element(i) ? bfloat(b3[i] * sm_a1[uint(b3.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y1 + 192, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    return;
  }

  // Fallback for sparse or unpaired tail row: process r0 (and r1 if present) independently.
  const uint n_rows = has_r1 ? 2u : 1u;
  for (uint qi = 0; qi < n_rows; ++qi) {
    const uint r = r0 + qi;
    const DsaRow mr = (qi == 0u) ? mr0 : mr1;
    const uint c_end = mr.pos + 1u;
    const uint sparse = (a.use_sparse != 0u && c_end > a.topk) ? 1u : 0u;
    const uint n_keys = sparse ? a.topk : c_end;
    const ulong slot_base = ulong(mr.slot) * a.slot_keys;
    device const uint* idx_row = topk_idx + ulong(r) * a.topk;
    device bfloat* q_base = const_cast<device bfloat*>(qkv + ulong(r) * a.qkv_stride + h_base * HEAD_DIM);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(q_base, dextents<int32_t, 2>(HEAD_DIM, N_HEADS));

    auto o0 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    auto o2 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    auto o3 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o0.get_capacity(); ++i) { o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f; }
    float rm[4] = { -1e30f, -1e30f, -1e30f, -1e30f }, rl[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint blk = 0; blk < n_keys; blk += 32u) {
      nc_dsa_load_kv32(kv_cache, idx_row, slot_base, blk, n_keys, sparse, 0u, sm_kv, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto q0 = tq.slice(0, 0); auto k0 = tkv.slice(0, 0);
      auto tot_s = op_qk.template get_destination_cooperative_tensor<
          metal::remove_addrspace_t<decltype(q0)>, metal::remove_addrspace_t<decltype(k0)>, float>();
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < tot_s.get_capacity(); ++i) tot_s[i] = 0.0f;
      #pragma clang loop unroll(full)
      for (int d = 0; d < 256; d += 64) { auto qs = tq.slice(d, 0); auto ks = tkv.slice(d, 0); op_qk.run(qs, ks, tot_s); }
      tot_s.store(ts);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool vk = (blk + lane) < n_keys;
      #pragma clang loop unroll(full)
      for (uint hi = 0; hi < 4u; ++hi) {
        const uint h = sg * 4u + hi;
        const float raw_s = sm_s[h * 32u + lane] * MQA_SCALE;
        const float bmax = simd_max(vk ? raw_s : -1e30f);
        const float nm = (blk == 0u) ? bmax : max(rm[hi], bmax);
        const float al = (blk == 0u) ? 0.0f : precise::exp(rm[hi] - nm);
        const float pv = vk ? precise::exp(raw_s - nm) : 0.0f;
        rl[hi] = fma(rl[hi], al, simd_sum(pv));
        rm[hi] = nm;
        sm_p0[h * 32u + lane] = bfloat(pv);
        if (lane == 0u) sm_a0[h] = al;
      }
      nc_dsa_load_kv32(kv_cache, idx_row, slot_base, blk, n_keys, sparse, 1u, sm_kv, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (blk > 0u) {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < o0.get_capacity(); ++i) if (o0.is_valid_element(i)) {
          const float sc = sm_a0[uint(o0.get_multidimensional_index(i)[1])];
          o0[i] *= sc; o1[i] *= sc; o2[i] *= sc; o3[i] *= sc;
        }
      }
      auto vs0 = tkv.slice(0, 0), vs1 = tkv.slice(64, 0), vs2 = tkv.slice(128, 0), vs3 = tkv.slice(192, 0);
      op_pv.run(p0s, vs0, o0); op_pv.run(p0s, vs1, o1); op_pv.run(p0s, vs2, o2); op_pv.run(p0s, vs3, o3);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint hi = 0; hi < 4u; ++hi) if (lane == 0u) sm_a0[sg * 4u + hi] = (rl[hi] > 0.0f) ? (1.0f / rl[hi]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto obf = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, bfloat>();
    device bfloat* y_base = out + ulong(r) * (a.n_heads * HEAD_DIM) + h_base * HEAD_DIM;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o0.get_capacity(); ++i) obf[i] = o0.is_valid_element(i) ? bfloat(o0[i] * sm_a0[uint(o0.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y_base + 0, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o1.get_capacity(); ++i) obf[i] = o1.is_valid_element(i) ? bfloat(o1[i] * sm_a0[uint(o1.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y_base + 64, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o2.get_capacity(); ++i) obf[i] = o2.is_valid_element(i) ? bfloat(o2[i] * sm_a0[uint(o2.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y_base + 128, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o3.get_capacity(); ++i) obf[i] = o3.is_valid_element(i) ? bfloat(o3[i] * sm_a0[uint(o3.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y_base + 192, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    if (qi + 1u < n_rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#endif
