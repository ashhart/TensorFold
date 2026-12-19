// Long-context NemoChonk DSA: 80-partition parallel radix top-k and small-M (1..16) Metal 4 NAX indexer scores.
#include "nc_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
constant constexpr uint LONG_IDX_HEADS_MAX = 8u;
constant constexpr uint LONG_IDX_DIM = 128u;
#endif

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

struct DsaTopkPartArgs {
  uint rows;
  uint slot_keys;
  uint topk;
  uint row_base;
  uint scores_stride;
  uint parts;
  uint pass;
  uint _pad;
};

inline uint nc_long_f32_ord(float v) {
  const uint fb = as_type<uint>(isnan(v) ? -INFINITY : v);
  return (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
}

// Parallel radix top-k stage 1: zero global_hist[r_loc][0..255] and init state[r_loc]={0, topk}.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_topk_init(
    device uint* global_hist [[buffer(0)]],
    device uint* state [[buffer(1)]],
    constant DsaTopkPartArgs& a [[buffer(2)]],
    uint r_loc [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (r_loc >= a.rows) return;
  global_hist[r_loc * 256u + tid] = 0u;
  if (tid == 0u) {
    state[r_loc * 2u + 0u] = 0u;
    state[r_loc * 2u + 1u] = a.topk;
  }
}

// Parallel radix top-k stage 2 (pass = 0..3): histogram pass over [parts, rows], TG (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_topk_hist(
    device const float* scores [[buffer(0)]],
    device const DsaRow* mrows [[buffer(1)]],
    device const uint* state [[buffer(2)]],
    device atomic_uint* global_hist [[buffer(3)]],
    constant DsaTopkPartArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint p = tg.x, r_loc = tg.y;
  if (r_loc >= a.rows || p >= a.parts) return;
  const uint r = a.row_base + r_loc;
  const uint c_end = mrows[r].pos + 1u;
  if (c_end <= a.topk) return;
  const uint chunk = (c_end + a.parts - 1u) / a.parts;
  const uint start = p * chunk;
  const uint end = min(c_end, start + chunk);
  if (start >= end) return;

  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  const uint shift = 24u - a.pass * 8u;
  const uint mask = (a.pass == 0u) ? 0u : (~0u << (shift + 8u));
  const uint pref = state[r_loc * 2u + 0u];
  device const float* sr = scores + ulong(r_loc) * stride;

  threadgroup atomic_uint lhist[256];
  atomic_store_explicit(&lhist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = start + tid; j < end; j += 256u) {
    const uint u = nc_long_f32_ord(sr[j]);
    if ((u & mask) == pref) {
      atomic_fetch_add_explicit(&lhist[(u >> shift) & 255u], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint c = atomic_load_explicit(&lhist[tid], memory_order_relaxed);
  if (c != 0u) {
    atomic_fetch_add_explicit(&global_hist[r_loc * 256u + tid], c, memory_order_relaxed);
  }
}

// Parallel radix top-k stage 3 (pass = 0..3): pick winning radix bin and reset global_hist for next pass.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_topk_pick(
    device uint* global_hist [[buffer(0)]],
    device const DsaRow* mrows [[buffer(1)]],
    device uint* state [[buffer(2)]],
    constant DsaTopkPartArgs& a [[buffer(3)]],
    uint r_loc [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r_loc >= a.rows) return;
  const uint rev_b = 255u - tid;
  const uint cnt = global_hist[r_loc * 256u + rev_b];
  global_hist[r_loc * 256u + rev_b] = 0u;
  const uint r = a.row_base + r_loc;
  const uint c_end = mrows[r].pos + 1u;
  if (c_end <= a.topk) return;

  threadgroup uint sg_tot[8];
  const uint incl = simd_prefix_inclusive_sum(cnt);
  if (lane == 31u) sg_tot[sg] = incl;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base = 0u;
  for (uint g = 0u; g < sg; ++g) base += sg_tot[g];
  const uint hi = base + incl;
  const uint lo = hi - cnt;
  const uint pref = state[r_loc * 2u + 0u];
  const uint rem = state[r_loc * 2u + 1u];
  const uint shift = 24u - a.pass * 8u;
  if (lo < rem && rem <= hi) {
    state[r_loc * 2u + 0u] = pref | (rev_b << shift);
    state[r_loc * 2u + 1u] = rem - lo;
  }
}

// Parallel radix top-k stage 4: count (gt, eq) per partition without atomics over [parts, rows].
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_topk_count(
    device const float* scores [[buffer(0)]],
    device const DsaRow* mrows [[buffer(1)]],
    device const uint* state [[buffer(2)]],
    device uint2* blk_cnt [[buffer(3)]],
    constant DsaTopkPartArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint p = tg.x, r_loc = tg.y;
  if (r_loc >= a.rows || p >= a.parts) return;
  const uint r = a.row_base + r_loc;
  const uint c_end = mrows[r].pos + 1u;
  if (c_end <= a.topk) return;
  const uint chunk = (c_end + a.parts - 1u) / a.parts;
  const uint start = p * chunk;
  const uint end = min(c_end, start + chunk);
  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  const uint thresh = state[r_loc * 2u + 0u];
  device const float* sr = scores + ulong(r_loc) * stride;

  uint my_gt = 0u, my_eq = 0u;
  for (uint j = start + tid; j < end; j += 256u) {
    const uint u = nc_long_f32_ord(sr[j]);
    my_gt += uint(u > thresh);
    my_eq += uint(u == thresh);
  }
  const uint s_gt = simd_sum(my_gt);
  const uint s_eq = simd_sum(my_eq);
  threadgroup uint tg_gt[8];
  threadgroup uint tg_eq[8];
  if (lane == 0u) {
    tg_gt[sg] = s_gt;
    tg_eq[sg] = s_eq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint tot_gt = 0u, tot_eq = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      tot_gt += tg_gt[g];
      tot_eq += tg_eq[g];
    }
    blk_cnt[r_loc * a.parts + p] = uint2(tot_gt, tot_eq);
  }
}

// Parallel radix top-k stage 5: deterministic ascending emission per partition (skips empty partitions).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_topk_emit(
    device const float* scores [[buffer(0)]],
    device const DsaRow* mrows [[buffer(1)]],
    device const uint* state [[buffer(2)]],
    device const uint2* blk_cnt [[buffer(3)]],
    device uint* topk_idx [[buffer(4)]],
    constant DsaTopkPartArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint p = tg.x, r_loc = tg.y;
  if (r_loc >= a.rows || p >= a.parts) return;
  const uint r = a.row_base + r_loc;
  const uint c_end = mrows[r].pos + 1u;
  device uint* dst = topk_idx + ulong(r) * a.topk;
  if (c_end <= a.topk) {
    if (p == 0u) {
      for (uint j = tid; j < c_end; j += 256u) dst[j] = j;
    }
    return;
  }
  const uint chunk = (c_end + a.parts - 1u) / a.parts;
  const uint start = p * chunk;
  const uint end = min(c_end, start + chunk);
  if (start >= end) return;

  const uint thresh = state[r_loc * 2u + 0u];
  const uint rem_eq = state[r_loc * 2u + 1u];
  threadgroup uint sh_meta[3];
  if (tid == 0u) {
    uint gt_b = 0u, eq_b = 0u;
    device const uint2* bc = blk_cnt + r_loc * a.parts;
    for (uint q = 0u; q < p; ++q) {
      gt_b += bc[q].x;
      eq_b += bc[q].y;
    }
    const uint2 mine = bc[p];
    sh_meta[0] = eq_b;
    sh_meta[1] = gt_b + min(eq_b, rem_eq);
    sh_meta[2] = uint(mine.x > 0u || (mine.y > 0u && eq_b < rem_eq));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sh_meta[2] == 0u) return;

  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  device const float* sr = scores + ulong(r_loc) * stride;
  threadgroup uint sg_tot[8];
  uint eq_seen = sh_meta[0];
  uint out_pos = sh_meta[1];
  for (uint base = start; base < end && out_pos < a.topk; base += 256u) {
    const uint j = base + tid;
    const bool ok = j < end;
    const uint u = ok ? nc_long_f32_ord(sr[j]) : 0u;
    const bool gt = ok && (u > thresh);
    const bool eq = ok && (u == thresh);
    const uint eq_ex = simd_prefix_exclusive_sum(uint(eq));
    if (lane == 31u) sg_tot[sg] = eq_ex + uint(eq);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_base = 0u, eq_total = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      if (g < sg) eq_base += sg_tot[g];
      eq_total += sg_tot[g];
    }
    const bool take = gt || (eq && (eq_seen + eq_base + eq_ex) < rem_eq);
    eq_seen += eq_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tk_ex = simd_prefix_exclusive_sum(uint(take));
    if (lane == 31u) sg_tot[sg] = tk_ex + uint(take);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tk_base = 0u, tk_total = 0u;
    for (uint g = 0u; g < 8u; ++g) {
      if (g < sg) tk_base += sg_tot[g];
      tk_total += sg_tot[g];
    }
    if (take && (out_pos + tk_base + tk_ex) < a.topk) {
      dst[out_pos + tk_base + tk_ex] = j;
    }
    out_pos += tk_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Small-M (1..16) Metal 4 NAX BF16 DSA indexer scores: 4 SGs x 32 keys = 128 keys/TG, exact FP32 accumulation.
template <int BM>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_dsa_ix_scores_nax_sm_impl(
    device const bfloat* q_ix [[buffer(0)]],
    device const bfloat* w_ix [[buffer(1)]],
    device const uchar* ix_cache [[buffer(2)]],
    device const DsaRow* mrows [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant DsaArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint r0 = tg.y * uint(BM);
  if (r0 >= a.rows) return;
  const uint q_rem = min(uint(BM), a.rows - r0);
  const uint ih = a.ix_heads;

  threadgroup uint sm_cend[BM];
  threadgroup float sm_w[BM][LONG_IDX_HEADS_MAX];
  threadgroup uint sm_mm[2];
  if (tid < q_rem) {
    const uint r = a.row_base + r0 + tid;
    sm_cend[tid] = mrows[r].pos + 1u;
    device const bfloat* wr = w_ix + ulong(r) * ih;
    for (uint h = 0u; h < ih; ++h) sm_w[tid][h] = float(wr[h]) * a.ix_w_scale;
  }
  if (tid == 0u) {
    uint mx = 0u, mn = 0xFFFFFFFFu;
    for (uint i = 0u; i < q_rem; ++i) {
      const uint ce = mrows[a.row_base + r0 + i].pos + 1u;
      mx = max(mx, ce);
      mn = min(mn, ce);
    }
    sm_mm[0] = mx;
    sm_mm[1] = mn;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint max_cend = sm_mm[0];
  const uint min_cend = sm_mm[1];
  const uint j_base = tg.x * 128u + sg * 32u;
  if (max_cend <= a.topk || j_base >= max_cend) return;

  const uint k_rem = min(32u, max_cend - j_base);
  const ulong slot_off = ulong(mrows[a.row_base + r0].slot) * a.slot_keys;
  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;

  constexpr auto desc = matmul2d_descriptor(
      BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  device bfloat* q_base = const_cast<device bfloat*>(q_ix + ulong(a.row_base + r0) * (ih * LONG_IDX_DIM));
  device bfloat* k_base = const_cast<device bfloat*>(
      reinterpret_cast<device const bfloat*>(ix_cache) + (slot_off + j_base) * LONG_IDX_DIM);
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(
      q_base, dextents<int32_t, 2>(int(ih * LONG_IDX_DIM), int(q_rem)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk(
      k_base, dextents<int32_t, 2>(LONG_IDX_DIM, int(k_rem)));
  auto q0s = tq.slice(0, 0);
  auto k0s = tk.slice(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(q0s)>, metal::remove_addrspace_t<decltype(k0s)>, float>();
  auto dh = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(q0s)>, metal::remove_addrspace_t<decltype(k0s)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  for (uint h = 0u; h < ih; ++h) {
    auto qh = tq.slice(int(h * LONG_IDX_DIM), 0);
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

  if (q_rem == uint(BM) && k_rem == 32u && (j_base + 32u) <= min_cend && min_cend > a.topk) {
    tensor<device float, dextents<int32_t, 2>, tensor_inline> ts(
        scores + ulong(r0) * stride + j_base, dextents<int32_t, 2>(int(stride), BM));
    acc.store(ts);
  } else {
    device float* dst = scores + ulong(r0) * stride + j_base;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint cl = uint(idx[0]), rl = uint(idx[1]);
        if (rl < q_rem && sm_cend[rl] > a.topk && (j_base + cl) < sm_cend[rl]) {
          dst[ulong(rl) * stride + cl] = acc[i];
        }
      }
    }
  }
}

template [[host_name("nc_dsa_ix_scores_nax16")]] kernel void nc_dsa_ix_scores_nax_sm_impl<16>(
    device const bfloat*, device const bfloat*, device const uchar*, device const DsaRow*, device float*,
    constant DsaArgs&, uint2, uint, uint);
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 410)
template [[host_name("nc_dsa_ix_scores_nax8")]] kernel void nc_dsa_ix_scores_nax_sm_impl<8>(
    device const bfloat*, device const bfloat*, device const uchar*, device const DsaRow*, device float*,
    constant DsaArgs&, uint2, uint, uint);
#endif
#endif
