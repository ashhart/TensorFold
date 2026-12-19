// Opt-in INT8 ix_cache (TF_NEMOCHONK_IX_Q8=1): quantize-on-write, scalar SIMD, Metal 4.0 NAX, & Metal 4.1 i8 NAX.
#include "nc_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

constant constexpr uint Q8_HEAD_DIM = 256u;
constant constexpr uint Q8_IDX_HEADS_MAX = 8u;
constant constexpr uint Q8_IDX_DIM = 128u;
constant constexpr uint Q8_BF16_KV_ELEMS = 512u;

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

struct DsaTreeArgs {
  uint rows;
  uint slot;
  uint slot_keys;
  uint prefix_len;
  uint topk;
  uint use_sparse;
  uint splits;
  uint qkv_stride;
  uint has_ix;
  uint n_accept;
  uint q_off;
  uint n_heads;
};

// Standalone BF16 [rows, 128] -> symmetric INT8 + FP32 scale quantizer (1 TG = 1 row, 128 threads).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_dsa_ik_quant(
    device const bfloat* src [[buffer(0)]],
    device int8_t* dst_q8 [[buffer(1)]],
    device float* dst_scale [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4];
  if (r >= rows) return;
  const float x = float(src[ulong(r) * Q8_IDX_DIM + t]);
  const float sg_am = simd_max(fabs(x));
  if (lane == 0u) part[sg] = sg_am;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float am = max(max(part[0], part[1]), max(part[2], part[3]));
  const float sc = (am > 0.0f) ? (am / 127.0f) : 0.0f;
  const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
  dst_q8[ulong(r) * Q8_IDX_DIM + t] = int8_t(int(clamp(rint(x * inv), -127.0f, 127.0f)));
  if (t == 0u) dst_scale[r] = sc;
}

// Fused exact BF16 KV cache write + Indexer K LayerNorm + per-token symmetric INT8 quantization (1 TG = 1 row).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_kv_ix_write_q8(
    device const bfloat* qkv [[buffer(0)]],
    device uchar* kv_cache [[buffer(1)]],
    device const bfloat* ln_w [[buffer(2)]],
    device const bfloat* ln_b [[buffer(3)]],
    device uchar* ix_cache [[buffer(4)]],
    device float* ix_scale [[buffer(5)]],
    device const DsaRow* mrows [[buffer(6)]],
    constant DsaArgs& a [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  const DsaRow mr = mrows[r];
  const ulong entry = ulong(mr.slot) * a.slot_keys + mr.pos;
  device const bfloat* qkv_row = qkv + ulong(r) * a.qkv_stride;
  const uint q_dim = a.n_heads * Q8_HEAD_DIM;
  device const bfloat* k_src = qkv_row + q_dim;
  device const bfloat* v_src = k_src + 256u;

  device bfloat* dst = reinterpret_cast<device bfloat*>(kv_cache) + entry * Q8_BF16_KV_ELEMS;
  dst[t] = k_src[t];
  dst[256u + t] = v_src[t];

  if (a.has_ix) {
    float x = 0.0f;
    if (t < Q8_IDX_DIM) {
      x = float(qkv_row[q_dim + 512u + t]);
      const float s = simd_sum(x);
      if (lane == 0u) part[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float diff = 0.0f;
    if (t < Q8_IDX_DIM) {
      const float mean = (part[0] + part[1] + part[2] + part[3]) * (1.0f / 128.0f);
      diff = x - mean;
      const float v = simd_sum(diff * diff);
      if (lane == 0u) part[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = 0.0f;
    if (t < Q8_IDX_DIM) {
      const float var = (part[0] + part[1] + part[2] + part[3]) * (1.0f / 128.0f);
      y = fma(diff * rsqrt(var + 1e-6f), float(ln_w[t]), float(ln_b[t]));
      const float sg_am = simd_max(fabs(y));
      if (lane == 0u) part[sg] = sg_am;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < Q8_IDX_DIM) {
      const float am = max(max(part[0], part[1]), max(part[2], part[3]));
      const float sc = (am > 0.0f) ? (am / 127.0f) : 0.0f;
      const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
      device int8_t* ix_dst = reinterpret_cast<device int8_t*>(ix_cache) + entry * Q8_IDX_DIM;
      ix_dst[t] = int8_t(int(clamp(rint(y * inv), -127.0f, 127.0f)));
      if (t == 0u) ix_scale[entry] = sc;
    }
  }
}

// Accepted-path tree commit to exact BF16 KV cache + per-token symmetric INT8 ix_cache & FP32 ix_scale.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_tree_commit_kv_q8(
    device const bfloat* qkv [[buffer(0)]],
    device const uint* accept_ids [[buffer(1)]],
    device bfloat* kv_cache [[buffer(2)]],
    device const bfloat* ln_w [[buffer(3)]],
    device const bfloat* ln_b [[buffer(4)]],
    device int8_t* ix_cache [[buffer(5)]],
    device float* ix_scale [[buffer(6)]],
    constant DsaTreeArgs& a [[buffer(7)]],
    uint k_idx [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (k_idx >= a.n_accept) return;
  const uint node = accept_ids[k_idx];
  const ulong entry = ulong(a.slot) * a.slot_keys + (a.prefix_len + k_idx);
  device const bfloat* qkv_row = qkv + ulong(node) * a.qkv_stride;
  device bfloat* dst = kv_cache + entry * Q8_BF16_KV_ELEMS;
  const uint q_dim = a.n_heads * Q8_HEAD_DIM;
  dst[t] = qkv_row[q_dim + t];
  dst[256u + t] = qkv_row[q_dim + 256u + t];

  if (a.has_ix) {
    float x = 0.0f;
    if (t < Q8_IDX_DIM) {
      x = float(qkv_row[q_dim + 512u + t]);
      const float s = simd_sum(x);
      if (lane == 0u) part[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float diff = 0.0f;
    if (t < Q8_IDX_DIM) {
      const float mean = (part[0] + part[1] + part[2] + part[3]) * (1.0f / 128.0f);
      diff = x - mean;
      const float v = simd_sum(diff * diff);
      if (lane == 0u) part[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y = 0.0f;
    if (t < Q8_IDX_DIM) {
      const float var = (part[0] + part[1] + part[2] + part[3]) * (1.0f / 128.0f);
      y = fma(diff * rsqrt(var + 1e-6f), float(ln_w[t]), float(ln_b[t]));
      const float sg_am = simd_max(fabs(y));
      if (lane == 0u) part[sg] = sg_am;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < Q8_IDX_DIM) {
      const float am = max(max(part[0], part[1]), max(part[2], part[3]));
      const float sc = (am > 0.0f) ? (am / 127.0f) : 0.0f;
      const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
      device int8_t* ix_dst = ix_cache + entry * Q8_IDX_DIM;
      ix_dst[t] = int8_t(int(clamp(rint(y * inv), -127.0f, 127.0f)));
      if (t == 0u) ix_scale[entry] = sc;
    }
  }
}

// Scalar SIMD INT8 ix_cache scorer (M1-M4 / multi-slot / short context fallback; post-dot FP32 ix_scale).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_dsa_ix_scores_q8(
    device const bfloat* q_ix [[buffer(0)]],
    device const bfloat* w_ix [[buffer(1)]],
    device const int8_t* ix_cache [[buffer(2)]],
    device const float* ix_scale [[buffer(3)]],
    device const DsaRow* mrows [[buffer(4)]],
    device float* scores [[buffer(5)]],
    constant DsaArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sq[Q8_IDX_HEADS_MAX * Q8_IDX_DIM];
  threadgroup float sw[Q8_IDX_HEADS_MAX];
  const uint r_loc = tg.y;
  if (r_loc >= a.rows) return;
  const uint r = a.row_base + r_loc;
  const DsaRow mr = mrows[r];
  const uint c_end = mr.pos + 1u;
  const uint j_base = tg.x * 32u;
  if (j_base >= c_end) return;
  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  const uint ih = a.ix_heads;

  for (uint i = tid; i < ih * Q8_IDX_DIM; i += 128u) {
    sq[i] = float(q_ix[ulong(r) * (ih * Q8_IDX_DIM) + i]);
  }
  if (tid < ih) sw[tid] = float(w_ix[ulong(r) * ih + tid]) * a.ix_w_scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong slot_off = ulong(mr.slot) * a.slot_keys;
  device float* dst_row = scores + ulong(r_loc) * stride;
  for (uint iter = 0u; iter < 8u; ++iter) {
    const uint j = j_base + iter * 4u + sg;
    if (j >= c_end) break;
    device const char4* kp = reinterpret_cast<device const char4*>(ix_cache + (slot_off + j) * Q8_IDX_DIM);
    const float4 kv = float4(kp[lane]);
    const float ks = ix_scale[slot_off + j];
    float total = 0.0f;
    for (uint h = 0u; h < ih; ++h) {
      threadgroup const float* qp = sq + h * Q8_IDX_DIM + lane * 4u;
      float d = qp[0] * kv.x + qp[1] * kv.y + qp[2] * kv.z + qp[3] * kv.w;
      d = simd_sum(d) * ks;
      if (d > 0.0f) total = fma(sw[h], d, total);
    }
    if (lane == 0u) dst_row[j] = total;
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4.0 NAX INT8 scorer: lossless int8->bf16 TGSM stage + BF16xBF16 NAX + post-dot FP32 ix_scale.
template <int BM>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_dsa_ix_scores_nax_q8_impl(
    device const bfloat* q_ix [[buffer(0)]],
    device const bfloat* w_ix [[buffer(1)]],
    device const int8_t* ix_cache [[buffer(2)]],
    device const float* ix_scale [[buffer(3)]],
    device const DsaRow* mrows [[buffer(4)]],
    device float* scores [[buffer(5)]],
    constant DsaArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint r0 = tg.y * uint(BM);
  if (r0 >= a.rows) return;
  const uint j0 = tg.x * 64u;
  const uint q_rem = min(uint(BM), a.rows - r0);
  const uint ih = a.ix_heads;

  threadgroup uint sm_cend[BM];
  threadgroup float sm_w[BM][Q8_IDX_HEADS_MAX];
  threadgroup bfloat sm_k[64u * Q8_IDX_DIM];
  threadgroup float sm_ks[64];
  threadgroup uint sm_mm[1];
  if (tid < q_rem) {
    const uint r = a.row_base + r0 + tid;
    sm_cend[tid] = mrows[r].pos + 1u;
    device const bfloat* wr = w_ix + ulong(r) * ih;
    for (uint h = 0u; h < ih; ++h) sm_w[tid][h] = float(wr[h]) * a.ix_w_scale;
  }
  if (tid == 0u) {
    uint mx = 0u;
    for (uint i = 0u; i < q_rem; ++i) mx = max(mx, mrows[a.row_base + r0 + i].pos + 1u);
    sm_mm[0] = mx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint max_cend = sm_mm[0];
  if (max_cend <= a.topk || j0 >= max_cend) return;
  const uint k_rem = min(64u, max_cend - j0);
  const ulong slot_off = ulong(mrows[a.row_base + r0].slot) * a.slot_keys;
  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;

  for (uint i = tid; i < 64u * 32u; i += 128u) {
    const uint kl = i >> 5, c4 = i & 31u;
    threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(sm_k + kl * Q8_IDX_DIM + c4 * 4u);
    if (kl < k_rem) {
      device const char4* src4 = reinterpret_cast<device const char4*>(
          ix_cache + (slot_off + j0 + kl) * Q8_IDX_DIM + c4 * 4u);
      *dst4 = bfloat4(float4(*src4));
    } else {
      *dst4 = bfloat4(bfloat(0.0f));
    }
  }
  if (tid < 64u) sm_ks[tid] = (tid < k_rem) ? ix_scale[slot_off + j0 + tid] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto desc = matmul2d_descriptor(
      BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<4>> op;

  device bfloat* q_base = const_cast<device bfloat*>(q_ix + ulong(a.row_base + r0) * (ih * Q8_IDX_DIM));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(
      q_base, dextents<int32_t, 2>(int(ih * Q8_IDX_DIM), int(q_rem)));
  tensor<threadgroup bfloat, extents<int32_t, Q8_IDX_DIM, 64>, tensor_inline> tk(
      sm_k, extents<int32_t, Q8_IDX_DIM, 64>());
  auto q0s = tq.slice(0, 0);
  auto k0s = tk.slice(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(q0s)>, metal::remove_addrspace_t<decltype(k0s)>, float>();
  auto dh = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(q0s)>, metal::remove_addrspace_t<decltype(k0s)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  for (uint h = 0u; h < ih; ++h) {
    auto qh = tq.slice(int(h * Q8_IDX_DIM), 0);
    op.run(qh, k0s, dh);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < dh.get_capacity(); ++i) {
      if (dh.is_valid_element(i)) {
        auto idx = dh.get_multidimensional_index(i);
        const uint cl = uint(idx[0]), rl = uint(idx[1]);
        if (rl < q_rem && cl < k_rem) {
          const float v = dh[i] * sm_ks[cl];
          if (v > 0.0f) acc[i] = fma(sm_w[rl][h], v, acc[i]);
        }
      }
    }
  }

  device float* dst = scores + ulong(r0) * stride + j0;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      auto idx = acc.get_multidimensional_index(i);
      const uint cl = uint(idx[0]), rl = uint(idx[1]);
      if (rl < q_rem && sm_cend[rl] > a.topk && (j0 + cl) < sm_cend[rl]) {
        dst[ulong(rl) * stride + cl] = acc[i];
      }
    }
  }
}

template [[host_name("nc_dsa_ix_scores_nax_q8_16")]] kernel void nc_dsa_ix_scores_nax_q8_impl<16>(
    device const bfloat*, device const bfloat*, device const int8_t*, device const float*,
    device const DsaRow*, device float*, constant DsaArgs&, uint2, uint);
template [[host_name("nc_dsa_ix_scores_nax_q8_64")]] kernel void nc_dsa_ix_scores_nax_q8_impl<64>(
    device const bfloat*, device const bfloat*, device const int8_t*, device const float*,
    device const DsaRow*, device float*, constant DsaArgs&, uint2, uint);

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 410)
// Metal 4.1 native bfloat x int8_t NAX scorer: 0 dequant, single acc0, post-dot FP32 ix_scale, 4 SGs x 32 keys.
template <int BM>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_dsa_ix_scores_nax_q8_i8_impl(
    device const bfloat* q_ix [[buffer(0)]],
    device const bfloat* w_ix [[buffer(1)]],
    device const int8_t* ix_cache [[buffer(2)]],
    device const float* ix_scale [[buffer(3)]],
    device const DsaRow* mrows [[buffer(4)]],
    device float* scores [[buffer(5)]],
    constant DsaArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint r0 = tg.y * uint(BM);
  if (r0 >= a.rows) return;
  const uint q_rem = min(uint(BM), a.rows - r0);
  const uint ih = a.ix_heads;

  threadgroup uint sm_cend[BM];
  threadgroup float sm_w[BM][Q8_IDX_HEADS_MAX];
  threadgroup float sm_ks[128];
  threadgroup uint sm_mm[1];
  if (tid < q_rem) {
    const uint r = a.row_base + r0 + tid;
    sm_cend[tid] = mrows[r].pos + 1u;
    device const bfloat* wr = w_ix + ulong(r) * ih;
    for (uint h = 0u; h < ih; ++h) sm_w[tid][h] = float(wr[h]) * a.ix_w_scale;
  }
  if (tid == 0u) {
    uint mx = 0u;
    for (uint i = 0u; i < q_rem; ++i) mx = max(mx, mrows[a.row_base + r0 + i].pos + 1u);
    sm_mm[0] = mx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint max_cend = sm_mm[0];
  const uint j_tg = tg.x * 128u;
  if (max_cend <= a.topk || j_tg >= max_cend) return;
  const ulong slot_off = ulong(mrows[a.row_base + r0].slot) * a.slot_keys;
  sm_ks[tid] = (j_tg + tid < max_cend) ? ix_scale[slot_off + j_tg + tid] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint j_base = j_tg + sg * 32u;
  if (j_base >= max_cend) return;
  const uint k_rem = min(32u, max_cend - j_base);
  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;

  constexpr auto desc = matmul2d_descriptor(
      BM, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  device bfloat* q_base = const_cast<device bfloat*>(q_ix + ulong(a.row_base + r0) * (ih * Q8_IDX_DIM));
  device int8_t* k_base = const_cast<device int8_t*>(ix_cache + (slot_off + j_base) * Q8_IDX_DIM);
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> qt(
      q_base, dextents<int32_t, 2>(int(ih * Q8_IDX_DIM), int(q_rem)));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> kt(
      k_base, dextents<int32_t, 2>(Q8_IDX_DIM, int(k_rem)));
  auto k_s0 = kt.slice(0, 0);
  auto k_s1 = kt.slice(64, 0);
  auto lq = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lq)>, decltype(k_s0), float>();
  auto tot = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(lq)>, decltype(k_s0), float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  for (uint h = 0u; h < ih; ++h) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc0.get_capacity(); ++i) acc0[i] = 0.0f;
    lq.load(qt.slice(int(h * Q8_IDX_DIM), 0));
    op.run(lq, k_s0, acc0);
    lq.load(qt.slice(int(h * Q8_IDX_DIM + 64u), 0));
    op.run(lq, k_s1, acc0);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
      if (acc0.is_valid_element(i)) {
        auto idx = acc0.get_multidimensional_index(i);
        const uint cl = uint(idx[0]), rl = uint(idx[1]);
        if (rl < q_rem && cl < k_rem) {
          const float v = acc0[i] * sm_ks[sg * 32u + cl];
          if (v > 0.0f) tot[i] = fma(sm_w[rl][h], v, tot[i]);
        }
      }
    }
  }

  device float* dst = scores + ulong(r0) * stride + j_base;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint cl = uint(idx[0]), rl = uint(idx[1]);
      if (rl < q_rem && sm_cend[rl] > a.topk && (j_base + cl) < sm_cend[rl]) {
        dst[ulong(rl) * stride + cl] = tot[i];
      }
    }
  }
}

template [[host_name("nc_dsa_ix_scores_nax_q8_i8_8")]] kernel void nc_dsa_ix_scores_nax_q8_i8_impl<8>(
    device const bfloat*, device const bfloat*, device const int8_t*, device const float*,
    device const DsaRow*, device float*, constant DsaArgs&, uint2, uint, uint);
template [[host_name("nc_dsa_ix_scores_nax_q8_i8_16")]] kernel void nc_dsa_ix_scores_nax_q8_i8_impl<16>(
    device const bfloat*, device const bfloat*, device const int8_t*, device const float*,
    device const DsaRow*, device float*, constant DsaArgs&, uint2, uint, uint);
#endif
#endif
