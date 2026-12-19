// Metal 4 NAX blocked Flash-MQA (16 Q-heads x 1 KV-head, D=256, BK=32, BQ=2 shared KV) for NemoChonk DSA.
#include "nc_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant constexpr uint N_HEADS = 16;
constant constexpr uint HEAD_DIM = 256;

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

// Load 32 K or V vectors (kv_part: 0=K, 1=V) of [32, 256] into sm_kv using 256 threads (32 elems/thread).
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
  for (uint iter = 0; iter < 4; ++iter) {
    const uint ki = k_base + iter * 8u;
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

[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_mqa_nax(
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
  constexpr float MQA_SCALE = 0.0625f;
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
      16, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(
      16, 256, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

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
    auto q0s = tq0.slice(0, 0);
    auto q1s = tq1.slice(0, 0);

    auto a0 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    auto b0 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a0.get_capacity(); ++i) { a0[i] = 0.0f; b0[i] = 0.0f; }
    float rm0[2] = { -1e30f, -1e30f }, rl0[2] = { 0.0f, 0.0f };
    float rm1[2] = { -1e30f, -1e30f }, rl1[2] = { 0.0f, 0.0f };

    for (uint blk = 0u; blk < n_keys; blk += 32u) {
      nc_dsa_load_kv32(kv_cache, topk_idx, slot_base, blk, n_keys, 0u, 0u, sm_kv, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (blk < c0) {
        op_qk.run(q0s, v0s, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool vk = (blk + lane) < c0;
        #pragma clang loop unroll(full)
        for (uint hi = 0; hi < 2u; ++hi) {
          const uint h = sg * 2u + hi;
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

      if (blk < c1) {
        op_qk.run(q1s, v0s, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool vk = (blk + lane) < c1;
        #pragma clang loop unroll(full)
        for (uint hi = 0; hi < 2u; ++hi) {
          const uint h = sg * 2u + hi;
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

      nc_dsa_load_kv32(kv_cache, topk_idx, slot_base, blk, n_keys, 0u, 1u, sm_kv, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (blk < c0) {
        if (blk > 0u) {
          #pragma clang loop unroll(full)
          for (ushort i = 0; i < a0.get_capacity(); ++i) if (a0.is_valid_element(i))
            a0[i] *= sm_a0[uint(a0.get_multidimensional_index(i)[1])];
        }
        op_pv.run(p0s, v0s, a0);
      }
      if (blk < c1) {
        if (blk > 0u) {
          #pragma clang loop unroll(full)
          for (ushort i = 0; i < b0.get_capacity(); ++i) if (b0.is_valid_element(i))
            b0[i] *= sm_a1[uint(b0.get_multidimensional_index(i)[1])];
        }
        op_pv.run(p1s, v0s, b0);
      }
      if (blk + 32u < n_keys) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint hi = 0; hi < 2u; ++hi) if (lane == 0u) {
      sm_a0[sg * 2u + hi] = (rl0[hi] > 0.0f) ? (1.0f / rl0[hi]) : 0.0f;
      sm_a1[sg * 2u + hi] = (rl1[hi] > 0.0f) ? (1.0f / rl1[hi]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto obf = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, bfloat>();
    device bfloat* y0 = out + ulong(r0) * (a.n_heads * HEAD_DIM) + h_base * HEAD_DIM;
    device bfloat* y1 = out + ulong(r1) * (a.n_heads * HEAD_DIM) + h_base * HEAD_DIM;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < a0.get_capacity(); ++i)
      obf[i] = a0.is_valid_element(i) ? bfloat(a0[i] * sm_a0[uint(a0.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y0, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < b0.get_capacity(); ++i)
      obf[i] = b0.is_valid_element(i) ? bfloat(b0[i] * sm_a1[uint(b0.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    { tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y1, dextents<int32_t, 2>(HEAD_DIM, N_HEADS)); obf.store(ty); }
    return;
  }

  // Fallback for unpaired tail row or cross-slot pair.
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
    auto qs = tq.slice(0, 0);

    auto o0 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o0.get_capacity(); ++i) o0[i] = 0.0f;
    float rm[2] = { -1e30f, -1e30f }, rl[2] = { 0.0f, 0.0f };

    for (uint blk = 0u; blk < n_keys; blk += 32u) {
      nc_dsa_load_kv32(kv_cache, idx_row, slot_base, blk, n_keys, sparse, 0u, sm_kv, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op_qk.run(qs, v0s, ts);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const bool vk = (blk + lane) < n_keys;
      #pragma clang loop unroll(full)
      for (uint hi = 0; hi < 2u; ++hi) {
        const uint h = sg * 2u + hi;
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
        for (ushort i = 0; i < o0.get_capacity(); ++i) if (o0.is_valid_element(i))
          o0[i] *= sm_a0[uint(o0.get_multidimensional_index(i)[1])];
      }
      op_pv.run(p0s, v0s, o0);
      if (blk + 32u < n_keys) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint hi = 0; hi < 2u; ++hi) if (lane == 0u) sm_a0[sg * 2u + hi] = (rl[hi] > 0.0f) ? (1.0f / rl[hi]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto obf = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p0s)>, metal::remove_addrspace_t<decltype(v0s)>, bfloat>();
    device bfloat* y_base = out + ulong(r) * (a.n_heads * HEAD_DIM) + h_base * HEAD_DIM;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o0.get_capacity(); ++i)
      obf[i] = o0.is_valid_element(i) ? bfloat(o0[i] * sm_a0[uint(o0.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y_base, dextents<int32_t, 2>(HEAD_DIM, N_HEADS));
    obf.store(ty);
    if (qi + 1u < n_rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

constant constexpr uint IDX_HEADS = 4;
constant constexpr uint IDX_DIM = 128;
constant constexpr float IDX_W_SCALE = 0.04419417382415922f;

// Metal 4 NAX 64x64x64 indexer scoring (4 heads, zero sm_k, causal upper-triangle & non-sparse tile skip).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_dsa_ix_scores_nax(
    device const bfloat* q_ix [[buffer(0)]],
    device const bfloat* w_ix [[buffer(1)]],
    device const uchar* ix_cache [[buffer(2)]],
    device const DsaRow* mrows [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant DsaArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  const uint r0 = tg.y * 64u;
  if (r0 >= a.rows) return;
  const uint j0 = tg.x * 64u;
  const uint q_rem = min(64u, a.rows - r0);

  threadgroup uint sm_cend[64];
  threadgroup float sm_w[64][4];
  threadgroup uint sm_minmax[8];
  if (tid < q_rem) {
    const uint r = a.row_base + r0 + tid;
    sm_cend[tid] = mrows[r].pos + 1u;
    device const bfloat* wr = w_ix + ulong(r) * IDX_HEADS;
    sm_w[tid][0] = float(wr[0]) * IDX_W_SCALE;
    sm_w[tid][1] = float(wr[1]) * IDX_W_SCALE;
    sm_w[tid][2] = float(wr[2]) * IDX_W_SCALE;
    sm_w[tid][3] = float(wr[3]) * IDX_W_SCALE;
  }
  const uint c_val = (tid < q_rem) ? (mrows[a.row_base + r0 + tid].pos + 1u) : 0u;
  const uint c_min_v = (tid < q_rem) ? c_val : 0xFFFFFFFFu;
  const uint sg_max = simd_max(c_val);
  const uint sg_min = simd_min(c_min_v);
  if (lane == 0u) {
    sm_minmax[sg] = sg_max;
    sm_minmax[4u + sg] = sg_min;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint max_cend = max(max(sm_minmax[0], sm_minmax[1]), max(sm_minmax[2], sm_minmax[3]));
  const uint min_cend = min(min(sm_minmax[4], sm_minmax[5]), min(sm_minmax[6], sm_minmax[7]));
  if (max_cend <= a.topk || j0 >= max_cend) return;

  const uint k_rem = min(64u, max_cend - j0);
  const ulong slot_off = ulong(mrows[a.row_base + r0].slot) * a.slot_keys;
  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;

  constexpr auto desc = matmul2d_descriptor(
      64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;

  device bfloat* q_base = const_cast<device bfloat*>(q_ix + ulong(a.row_base + r0) * (IDX_HEADS * IDX_DIM));
  device bfloat* k_base = const_cast<device bfloat*>(
      reinterpret_cast<device const bfloat*>(ix_cache) + (slot_off + j0) * IDX_DIM);
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(
      q_base, dextents<int32_t, 2>(IDX_HEADS * IDX_DIM, int(q_rem)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk(
      k_base, dextents<int32_t, 2>(IDX_DIM, int(k_rem)));

  auto q0s = tq.slice(0, 0);
  auto k0s = tk.slice(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(q0s)>, metal::remove_addrspace_t<decltype(k0s)>, float>();
  auto dh = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(q0s)>, metal::remove_addrspace_t<decltype(k0s)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  #pragma clang loop unroll(full)
  for (uint h = 0u; h < IDX_HEADS; ++h) {
    auto qh = tq.slice(int(h * IDX_DIM), 0);
    op.run(qh, k0s, dh);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < dh.get_capacity(); ++i) {
      if (dh.is_valid_element(i)) {
        const float v = dh[i];
        if (v > 0.0f) {
          const uint rl = uint(dh.get_multidimensional_index(i)[1]);
          if (rl < q_rem) acc[i] = fma(sm_w[rl][h], v, acc[i]);
        }
      }
    }
  }

  if (q_rem == 64u && k_rem == 64u && (j0 + 64u) <= min_cend && min_cend > a.topk) {
    tensor<device float, dextents<int32_t, 2>, tensor_inline> ts(
        scores + ulong(r0) * stride + j0, dextents<int32_t, 2>(int(stride), 64));
    acc.store(ts);
  } else {
    device float* dst = scores + ulong(r0) * stride + j0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint rl = uint(idx[1]), cl = uint(idx[0]);
        if (rl < q_rem && sm_cend[rl] > a.topk && (j0 + cl) < sm_cend[rl]) {
          dst[ulong(rl) * stride + cl] = acc[i];
        }
      }
    }
  }
}

inline void nc_dsa_load_kv32_sm(
    device const uchar* kv_cache,
    threadgroup const uint* sm_idx,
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
  for (uint iter = 0; iter < 4; ++iter) {
    const uint ki = k_base + iter * 8u;
    const uint idx = blk + ki;
    threadgroup bfloat* dst = sm_kv + ki * HEAD_DIM + d0;
    if (idx < n_keys) {
      const uint key_pos = sparse ? sm_idx[ki] : idx;
      const ulong entry = slot_base + key_pos;
      device const uint4* src4 = reinterpret_cast<device const uint4*>(
          reinterpret_cast<device const bfloat*>(kv_cache) + entry * 512ul + kv_part * 256ul + d0);
      *reinterpret_cast<threadgroup uint4*>(dst) = *src4;
    } else {
      *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0u);
    }
  }
}

// Dedicated 1-row/TG Metal 4 NAX MQA for sparse prefill (half registers, 2x TGs, cached sm_idx[32]).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_mqa_nax_sparse(
    device const bfloat* qkv [[buffer(0)]],
    device const uchar* kv_cache [[buffer(1)]],
    device const DsaRow* mrows [[buffer(2)]],
    device const uint* topk_idx [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant DsaArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using namespace mpp::tensor_ops;
  if (r >= a.rows) return;

  threadgroup bfloat sm_kv[32u * HEAD_DIM];
  threadgroup float sm_s[N_HEADS * 32u];
  threadgroup bfloat sm_p[N_HEADS * 32u];
  threadgroup float sm_a[N_HEADS];
  threadgroup uint sm_idx[32];

  const DsaRow mr = mrows[r];
  const uint c_end = mr.pos + 1u;
  const uint sparse = (a.use_sparse != 0u && c_end > a.topk) ? 1u : 0u;
  const uint n_keys = sparse ? a.topk : c_end;
  const ulong slot_base = ulong(mr.slot) * a.slot_keys;
  device const uint* idx_row = topk_idx + ulong(r) * a.topk;
  device bfloat* q_base = const_cast<device bfloat*>(qkv + ulong(r) * a.qkv_stride);

  constexpr float MQA_SCALE = 0.0625f;
  constexpr auto desc_qk = matmul2d_descriptor(
      16, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
  constexpr auto desc_pv = matmul2d_descriptor(
      16, 256, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(q_base, dextents<int32_t, 2>(HEAD_DIM, N_HEADS));
  tensor<threadgroup bfloat, extents<int32_t, HEAD_DIM, 32>, tensor_inline> tkv(
      sm_kv, extents<int32_t, HEAD_DIM, 32>());
  tensor<threadgroup float, extents<int32_t, 32, N_HEADS>, tensor_inline> ts(
      sm_s, extents<int32_t, 32, N_HEADS>());
  tensor<threadgroup bfloat, extents<int32_t, 32, N_HEADS>, tensor_inline> tp(
      sm_p, extents<int32_t, 32, N_HEADS>());
  auto ps = tp.slice(0, 0);
  auto v0s = tkv.slice(0, 0);
  auto q0 = tq.slice(0, 0);
  auto k0 = tkv.slice(0, 0);

  auto o0 = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ps)>, metal::remove_addrspace_t<decltype(v0s)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < o0.get_capacity(); ++i) o0[i] = 0.0f;
  float rm[2] = { -1e30f, -1e30f }, rl[2] = { 0.0f, 0.0f };

  if (sparse != 0u) {
    if (tid < 32u) sm_idx[tid] = (tid < n_keys) ? idx_row[tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint blk = 0u; blk < n_keys; blk += 32u) {
    nc_dsa_load_kv32_sm(kv_cache, sm_idx, slot_base, blk, n_keys, sparse, 0u, sm_kv, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_qk.run(q0, k0, ts);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool vk = (blk + lane) < n_keys;
    #pragma clang loop unroll(full)
    for (uint hi = 0; hi < 2u; ++hi) {
      const uint h = sg * 2u + hi;
      const float raw_s = sm_s[h * 32u + lane] * MQA_SCALE;
      const float bmax = simd_max(vk ? raw_s : -1e30f);
      const float nm = (blk == 0u) ? bmax : max(rm[hi], bmax);
      const float al = (blk == 0u) ? 0.0f : precise::exp(rm[hi] - nm);
      const float pv = vk ? precise::exp(raw_s - nm) : 0.0f;
      rl[hi] = fma(rl[hi], al, simd_sum(pv));
      rm[hi] = nm;
      sm_p[h * 32u + lane] = bfloat(pv);
      if (lane == 0u) sm_a[h] = al;
    }

    nc_dsa_load_kv32_sm(kv_cache, sm_idx, slot_base, blk, n_keys, sparse, 1u, sm_kv, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (blk > 0u) {
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < o0.get_capacity(); ++i) if (o0.is_valid_element(i)) {
        o0[i] *= sm_a[uint(o0.get_multidimensional_index(i)[1])];
      }
    }
    op_pv.run(ps, v0s, o0);
    if (blk + 32u < n_keys) {
      if (sparse != 0u && tid < 32u) sm_idx[tid] = (blk + 32u + tid < n_keys) ? idx_row[blk + 32u + tid] : 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  #pragma clang loop unroll(full)
  for (uint hi = 0; hi < 2u; ++hi) if (lane == 0u) sm_a[sg * 2u + hi] = (rl[hi] > 0.0f) ? (1.0f / rl[hi]) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto obf = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ps)>, metal::remove_addrspace_t<decltype(v0s)>, bfloat>();
  device bfloat* y_base = out + ulong(r) * (N_HEADS * HEAD_DIM);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < o0.get_capacity(); ++i)
    obf[i] = o0.is_valid_element(i) ? bfloat(o0[i] * sm_a[uint(o0.get_multidimensional_index(i)[1])]) : bfloat(0.0f);
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ty(y_base, dextents<int32_t, 2>(HEAD_DIM, N_HEADS));
  obf.store(ty);
}

#endif
