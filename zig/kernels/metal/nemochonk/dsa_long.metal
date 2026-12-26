// Long-context NemoChonk DSA: synchronized 80-part parallel radix top-k and bit-exact multi-row SIMD scores.
#include "nc_common.h"

constant constexpr uint LONG_IDX_HEADS_MAX = 8u;
constant constexpr uint LONG_IDX_DIM = 128u;
constant constexpr uint LONG_TOPK_STATE_WORDS = 10u;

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

// NaN-safe float32 order matching nc_f32_ord: NaN -> 0u < -Inf < finite < +Inf.
inline uint nc_long_f32_ord(float v) {
  if (isnan(v)) return 0u;
  const uint fb = as_type<uint>(v);
  return (fb & 0x80000000u) ? (~fb) : (fb ^ 0x80000000u);
}

// Parallel radix top-k stage 1: zero global_hist[r_loc][0..255] and init state[r_loc][0] = {0, topk}.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_topk_init(
    device uint* global_hist [[buffer(0)]],
    device uint* state [[buffer(1)]],
    constant DsaTopkPartArgs& a [[buffer(2)]],
    uint r_loc [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (r_loc >= a.rows) return;
  global_hist[r_loc * 256u + tid] = 0u;
  if (tid == 0u) {
    state[r_loc * LONG_TOPK_STATE_WORDS + 0u] = 0u;
    state[r_loc * LONG_TOPK_STATE_WORDS + 1u] = a.topk;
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
  if (r_loc >= a.rows || a.parts == 0u || p >= a.parts || a.topk == 0u || a.pass >= 4u) return;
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
  const uint pref = state[r_loc * LONG_TOPK_STATE_WORDS + a.pass * 2u + 0u];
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

// Parallel radix top-k stage 3 (pass = 0..3): synchronized pick from state[pass] into disjoint state[pass + 1].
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
  if (a.topk == 0u || a.pass >= 4u) return;
  const uint r = a.row_base + r_loc;
  const uint c_end = mrows[r].pos + 1u;
  if (c_end <= a.topk) return;

  threadgroup uint sg_tot[8];
  threadgroup uint sh_state[2];
  if (tid == 0u) {
    sh_state[0] = state[r_loc * LONG_TOPK_STATE_WORDS + a.pass * 2u + 0u];
    sh_state[1] = state[r_loc * LONG_TOPK_STATE_WORDS + a.pass * 2u + 1u];
  }
  const uint incl = simd_prefix_inclusive_sum(cnt);
  if (lane == 31u) sg_tot[sg] = incl;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  uint base = 0u;
  for (uint g = 0u; g < sg; ++g) base += sg_tot[g];
  const uint hi = base + incl;
  const uint lo = hi - cnt;
  const uint pref = sh_state[0];
  const uint rem = sh_state[1];
  const uint shift = 24u - a.pass * 8u;
  if (lo < rem && rem <= hi) {
    state[r_loc * LONG_TOPK_STATE_WORDS + (a.pass + 1u) * 2u + 0u] = pref | (rev_b << shift);
    state[r_loc * LONG_TOPK_STATE_WORDS + (a.pass + 1u) * 2u + 1u] = rem - lo;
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
  if (r_loc >= a.rows || a.parts == 0u || p >= a.parts || a.topk == 0u) return;
  const uint r = a.row_base + r_loc;
  const uint c_end = mrows[r].pos + 1u;
  if (c_end <= a.topk) return;
  const uint chunk = (c_end + a.parts - 1u) / a.parts;
  const uint start = p * chunk;
  const uint end = min(c_end, start + chunk);
  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  const uint thresh = state[r_loc * LONG_TOPK_STATE_WORDS + 8u];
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
  if (r_loc >= a.rows || a.parts == 0u || p >= a.parts || a.topk == 0u) return;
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

  const uint thresh = state[r_loc * LONG_TOPK_STATE_WORDS + 8u];
  const uint rem_eq = state[r_loc * LONG_TOPK_STATE_WORDS + 9u];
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

// Bit-exact multi-row SIMD BF16 DSA indexer scores (identical FP32 simd_sum order to nc_dsa_ix_scores).
template <int BM, int NSG, int ITERS>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]] void nc_dsa_ix_scores_exact_impl(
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
  const uint r0 = tg.y * uint(BM);
  const uint ih = a.ix_heads;
  if (r0 >= a.rows || ih == 0u || ih > LONG_IDX_HEADS_MAX) return;
  const uint q_rem = min(uint(BM), a.rows - r0);
  const uint j_tg = tg.x * uint(NSG * ITERS * 4);
  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;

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
  if (j_tg >= max_cend) return;

  const ulong slot_off = ulong(mrows[a.row_base + r0].slot) * a.slot_keys;
  device const bfloat* ix_b = reinterpret_cast<device const bfloat*>(ix_cache);
  device const uint2* q_u2 = reinterpret_cast<device const uint2*>(q_ix + ulong(a.row_base + r0) * (ih * LONG_IDX_DIM));

  for (uint it = 0u; it < uint(ITERS); ++it) {
    const uint j0 = j_tg + (it * uint(NSG) + sg) * 4u;
    if (j0 >= max_cend) break;
    if (j0 + 3u < min_cend && q_rem == uint(BM)) {
      const float4 k0 = nc_bf16x4(*reinterpret_cast<device const uint2*>(ix_b + (slot_off + j0 + 0u) * LONG_IDX_DIM + lane * 4u));
      const float4 k1 = nc_bf16x4(*reinterpret_cast<device const uint2*>(ix_b + (slot_off + j0 + 1u) * LONG_IDX_DIM + lane * 4u));
      const float4 k2 = nc_bf16x4(*reinterpret_cast<device const uint2*>(ix_b + (slot_off + j0 + 2u) * LONG_IDX_DIM + lane * 4u));
      const float4 k3 = nc_bf16x4(*reinterpret_cast<device const uint2*>(ix_b + (slot_off + j0 + 3u) * LONG_IDX_DIM + lane * 4u));
      float t0[BM], t1[BM], t2[BM], t3[BM];
      #pragma clang loop unroll(full)
      for (int ri = 0; ri < BM; ++ri) {
        t0[ri] = 0.0f;
        t1[ri] = 0.0f;
        t2[ri] = 0.0f;
        t3[ri] = 0.0f;
      }
      for (uint h = 0u; h < ih; ++h) {
        #pragma clang loop unroll(full)
        for (int ri = 0; ri < BM; ++ri) {
          const float4 qv = nc_bf16x4(q_u2[(uint(ri) * ih + h) * 32u + lane]);
          const float d0 = simd_sum(qv.x * k0.x + qv.y * k0.y + qv.z * k0.z + qv.w * k0.w);
          const float d1 = simd_sum(qv.x * k1.x + qv.y * k1.y + qv.z * k1.z + qv.w * k1.w);
          const float d2 = simd_sum(qv.x * k2.x + qv.y * k2.y + qv.z * k2.z + qv.w * k2.w);
          const float d3 = simd_sum(qv.x * k3.x + qv.y * k3.y + qv.z * k3.z + qv.w * k3.w);
          const float w = sm_w[ri][h];
          if (d0 > 0.0f) t0[ri] = fma(w, d0, t0[ri]);
          if (d1 > 0.0f) t1[ri] = fma(w, d1, t1[ri]);
          if (d2 > 0.0f) t2[ri] = fma(w, d2, t2[ri]);
          if (d3 > 0.0f) t3[ri] = fma(w, d3, t3[ri]);
        }
      }
      if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (int ri = 0; ri < BM; ++ri) {
          device float* dst = scores + ulong(r0 + uint(ri)) * stride + j0;
          dst[0] = t0[ri];
          dst[1] = t1[ri];
          dst[2] = t2[ri];
          dst[3] = t3[ri];
        }
      }
    } else {
      for (uint k = 0u; k < 4u; ++k) {
        const uint j = j0 + k;
        if (j >= max_cend) break;
        const float4 kv = nc_bf16x4(*reinterpret_cast<device const uint2*>(ix_b + (slot_off + j) * LONG_IDX_DIM + lane * 4u));
        float tot[BM];
        #pragma clang loop unroll(full)
        for (int ri = 0; ri < BM; ++ri) tot[ri] = 0.0f;
        for (uint h = 0u; h < ih; ++h) {
          #pragma clang loop unroll(full)
          for (int ri = 0; ri < BM; ++ri) {
            if (uint(ri) < q_rem) {
              const float4 qv = nc_bf16x4(q_u2[(uint(ri) * ih + h) * 32u + lane]);
              const float d = simd_sum(qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w);
              if (d > 0.0f) tot[ri] = fma(sm_w[ri][h], d, tot[ri]);
            }
          }
        }
        if (lane == 0u) {
          #pragma clang loop unroll(full)
          for (int ri = 0; ri < BM; ++ri) {
            if (uint(ri) < q_rem && j < sm_cend[ri]) {
              scores[ulong(r0 + uint(ri)) * stride + j] = tot[ri];
            }
          }
        }
      }
    }
  }
}

template [[host_name("nc_dsa_ix_scores_m1")]] kernel void nc_dsa_ix_scores_exact_impl<1, 8, 8>(
    device const bfloat*, device const bfloat*, device const uchar*, device const DsaRow*, device float*,
    constant DsaArgs&, uint2, uint, uint, uint);
template [[host_name("nc_dsa_ix_scores_m4")]] kernel void nc_dsa_ix_scores_exact_impl<4, 4, 16>(
    device const bfloat*, device const bfloat*, device const uchar*, device const DsaRow*, device float*,
    constant DsaArgs&, uint2, uint, uint, uint);
template [[host_name("nc_dsa_ix_scores_m8")]] kernel void nc_dsa_ix_scores_exact_impl<8, 4, 16>(
    device const bfloat*, device const bfloat*, device const uchar*, device const DsaRow*, device float*,
    constant DsaArgs&, uint2, uint, uint, uint);
