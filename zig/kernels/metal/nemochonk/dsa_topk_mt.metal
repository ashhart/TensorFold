// NemoChonk Long-Context DSA Multi-TG Exact Radix TopK (48K..192K, 0-ULP exact!).
#include "nc_common.h"

struct DsaRow { uint slot; uint pos; };
struct DsaArgs {
  uint rows; uint slot_keys; uint topk; uint use_sparse; uint splits;
  uint qkv_stride; uint has_ix; uint row_base; uint scores_stride;
  uint n_heads; uint ix_heads; float ix_w_scale;
};

inline uint nc_f32_ord_mt(float x) {
  const uint u = as_type<uint>(x);
  return ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
}

struct TopkMtMeta {
  uint b1;
  uint target1;
  uint total_gt;
  uint total_eq;
  uint gt_off[16];
  uint eq_off[16];
};

constant constexpr uint TOPK_MT_CAP = 16384u;

// Pass 1: Grid (S, rows, 1), TG (256, 1, 1). Per-chunk 11-bit histogram with zero-skip!
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_ix_topk_mt_p1(
    device const float* scores [[buffer(0)]],
    device const DsaRow* mrows [[buffer(1)]],
    device uint* part_hist [[buffer(2)]],
    constant DsaArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[2048];
  threadgroup uint z_sg[8];
  const uint s = tg.x, r_loc = tg.y, S = a.splits;
  if (r_loc >= a.rows || s >= S) return;
  const uint c_end = mrows[a.row_base + r_loc].pos + 1u;
  if (c_end <= a.topk) return;
  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  const uint chunk = (c_end + S - 1u) / S;
  const uint j0 = min(s * chunk, c_end), j1 = min(j0 + chunk, c_end);
  for (uint b = t; b < 2048u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float* sr = scores + ulong(r_loc) * stride;
  uint zc = 0u;
  const uint j0_a = (j0 + 3u) & ~3u;
  const uint j1_a = j1 & ~3u;
  if (j0_a <= j1_a) {
    if (j0 + t < j0_a) {
      const float v = sr[j0 + t];
      if (v == 0.0f) zc += 1u; else atomic_fetch_add_explicit(&hist[nc_f32_ord_mt(v) >> 21u], 1u, memory_order_relaxed);
    }
    device const float4* sr4 = reinterpret_cast<device const float4*>(sr);
    for (uint j4 = (j0_a >> 2) + t; j4 < (j1_a >> 2); j4 += 256u) {
      const float4 fv = sr4[j4];
      if (fv.x == 0.0f) zc += 1u; else atomic_fetch_add_explicit(&hist[nc_f32_ord_mt(fv.x) >> 21u], 1u, memory_order_relaxed);
      if (fv.y == 0.0f) zc += 1u; else atomic_fetch_add_explicit(&hist[nc_f32_ord_mt(fv.y) >> 21u], 1u, memory_order_relaxed);
      if (fv.z == 0.0f) zc += 1u; else atomic_fetch_add_explicit(&hist[nc_f32_ord_mt(fv.z) >> 21u], 1u, memory_order_relaxed);
      if (fv.w == 0.0f) zc += 1u; else atomic_fetch_add_explicit(&hist[nc_f32_ord_mt(fv.w) >> 21u], 1u, memory_order_relaxed);
    }
    if (j1_a + t < j1) {
      const float v = sr[j1_a + t];
      if (v == 0.0f) zc += 1u; else atomic_fetch_add_explicit(&hist[nc_f32_ord_mt(v) >> 21u], 1u, memory_order_relaxed);
    }
  } else if (j0 + t < j1) {
    const float v = sr[j0 + t];
    if (v == 0.0f) zc += 1u; else atomic_fetch_add_explicit(&hist[nc_f32_ord_mt(v) >> 21u], 1u, memory_order_relaxed);
  }
  const uint zs = simd_sum(zc);
  if (lane == 0u) z_sg[sg] = zs;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    uint ztot = 0u;
    for (uint g = 0u; g < 8u; ++g) ztot += z_sg[g];
    if (ztot != 0u) atomic_fetch_add_explicit(&hist[1024u], ztot, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device uint* dst = part_hist + ulong(r_loc * S + s) * 2048u;
  for (uint b = t; b < 2048u; b += 256u) dst[b] = atomic_load_explicit(&hist[b], memory_order_relaxed);
}

// Pass 2: Grid (rows, 1, 1), TG (256, 1, 1). Sum S histograms -> threshold bin b1 + per-chunk gt/eq offsets!
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_ix_topk_mt_p2(
    device const uint* part_hist [[buffer(0)]],
    device const DsaRow* mrows [[buffer(1)]],
    device TopkMtMeta* meta [[buffer(2)]],
    constant DsaArgs& a [[buffer(3)]],
    uint r_loc [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tot_h[2048];
  threadgroup uint sg_tot[8];
  threadgroup uint sm_b1, sm_tgt, sm_cnt;
  if (t == 0u) { sm_b1 = 0u; sm_tgt = 0u; sm_cnt = 0u; }
  if (r_loc >= a.rows) return;
  const uint c_end = mrows[a.row_base + r_loc].pos + 1u;
  if (c_end <= a.topk) return;
  const uint S = a.splits;
  device const uint* ph = part_hist + ulong(r_loc * S) * 2048u;
  for (uint b = t; b < 2048u; b += 256u) {
    uint sum = 0u;
    for (uint s = 0u; s < S; ++s) sum += ph[ulong(s) * 2048u + b];
    tot_h[b] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint hi_bin = 2047u - t * 8u;
  uint my_sum = 0u;
  for (uint k = 0u; k < 8u; ++k) my_sum += tot_h[hi_bin - k];
  const uint excl = simd_prefix_exclusive_sum(my_sum);
  if (lane == 31u) sg_tot[sg] = excl + my_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint sg_off = 0u;
  for (uint g = 0u; g < sg; ++g) sg_off += sg_tot[g];
  const uint base = sg_off + excl;
  if (base < a.topk && base + my_sum >= a.topk) {
    uint acc = base;
    for (uint k = 0u; k < 8u; ++k) {
      const uint b = hi_bin - k, c = tot_h[b];
      if (acc + c >= a.topk) { sm_b1 = b; sm_cnt = c; sm_tgt = a.topk - acc; break; }
      acc += c;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint b1 = sm_b1;
  // Compute per-chunk gt_count[s] (bins > b1) in parallel!
  threadgroup uint ch_gt[16];
  if (sg < S) {
    uint g_s = 0u;
    for (uint b = b1 + 1u + lane; b < 2048u; b += 32u) g_s += ph[ulong(sg) * 2048u + b];
    g_s = simd_sum(g_s);
    if (lane == 0u) ch_gt[sg] = g_s;
  }
  if (S > 8u && (sg + 8u) < S) {
    uint g_s = 0u;
    for (uint b = b1 + 1u + lane; b < 2048u; b += 32u) g_s += ph[ulong(sg + 8u) * 2048u + b];
    g_s = simd_sum(g_s);
    if (lane == 0u) ch_gt[sg + 8u] = g_s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    uint g_off = 0u, e_off = 0u;
    for (uint s = 0u; s < S; ++s) {
      meta[r_loc].gt_off[s] = g_off;
      meta[r_loc].eq_off[s] = e_off;
      g_off += ch_gt[s];
      e_off += ph[ulong(s) * 2048u + b1];
    }
    meta[r_loc].b1 = b1;
    meta[r_loc].target1 = sm_tgt;
    meta[r_loc].total_gt = g_off;
    meta[r_loc].total_eq = e_off;
  }
}

// Pass 3: Grid (S, rows, 1), TG (256, 1, 1). Parallel extraction of >b1 directly to topk_idx + compact ==b1 to eq_cand!
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_ix_topk_mt_p3(
    device const float* scores [[buffer(0)]],
    device const DsaRow* mrows [[buffer(1)]],
    device const TopkMtMeta* meta [[buffer(2)]],
    device uint* topk_idx [[buffer(3)]],
    device uint2* eq_cand [[buffer(4)]],
    constant DsaArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint l_gt, l_eq;
  const uint s = tg.x, r_loc = tg.y, S = a.splits;
  if (r_loc >= a.rows || s >= S) return;
  const uint r = a.row_base + r_loc;
  const uint c_end = mrows[r].pos + 1u;
  if (c_end <= a.topk) return;
  const uint b1 = meta[r_loc].b1;
  const uint total_eq = meta[r_loc].total_eq;
  const bool take_all_eq = (meta[r_loc].target1 >= total_eq);
  const bool compact_eq = (!take_all_eq && total_eq <= TOPK_MT_CAP);
  const uint gt_base = meta[r_loc].gt_off[s];
  const uint eq_base = meta[r_loc].eq_off[s];
  if (t == 0u) {
    atomic_store_explicit(&l_gt, 0u, memory_order_relaxed);
    atomic_store_explicit(&l_eq, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
  const uint chunk = (c_end + S - 1u) / S;
  const uint j0 = min(s * chunk, c_end), j1 = min(j0 + chunk, c_end);
  device const float* sr = scores + ulong(r_loc) * stride;
  device uint* dst = topk_idx + ulong(r) * a.topk;
  device uint2* eq_dst = eq_cand + ulong(r_loc) * TOPK_MT_CAP;

  auto emit = [&](float fv, uint j) {
    const uint ord = nc_f32_ord_mt(fv);
    const uint bin = ord >> 21u;
    if (bin > b1) {
      const uint p = gt_base + atomic_fetch_add_explicit(&l_gt, 1u, memory_order_relaxed);
      if (p < a.topk) dst[p] = j;
    } else if (bin == b1) {
      if (take_all_eq) {
        const uint p = meta[r_loc].total_gt + eq_base + atomic_fetch_add_explicit(&l_eq, 1u, memory_order_relaxed);
        if (p < a.topk) dst[p] = j;
      } else if (compact_eq) {
        const uint p = eq_base + atomic_fetch_add_explicit(&l_eq, 1u, memory_order_relaxed);
        if (p < TOPK_MT_CAP) eq_dst[p] = uint2(ord, j);
      }
    }
  };
  const uint j0_a = (j0 + 3u) & ~3u, j1_a = j1 & ~3u;
  if (j0_a <= j1_a) {
    if (j0 + t < j0_a) emit(sr[j0 + t], j0 + t);
    device const float4* sr4 = reinterpret_cast<device const float4*>(sr);
    for (uint j4 = (j0_a >> 2) + t; j4 < (j1_a >> 2); j4 += 256u) {
      const float4 fv = sr4[j4];
      const uint jj = j4 << 2;
      emit(fv.x, jj + 0u); emit(fv.y, jj + 1u); emit(fv.z, jj + 2u); emit(fv.w, jj + 3u);
    }
    if (j1_a + t < j1) emit(sr[j1_a + t], j1_a + t);
  } else if (j0 + t < j1) emit(sr[j0 + t], j0 + t);
}

// Pass 4: Grid (rows, 1, 1), TG (256, 1, 1). Radix-finish ONLY the tiny compacted ==b1 boundary candidates!
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dsa_ix_topk_mt_p4(
    device const float* scores [[buffer(0)]],
    device const DsaRow* mrows [[buffer(1)]],
    device const TopkMtMeta* meta [[buffer(2)]],
    device const uint2* eq_cand [[buffer(3)]],
    device uint* topk_idx [[buffer(4)]],
    constant DsaArgs& a [[buffer(5)]],
    uint r_loc [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[2048];
  threadgroup uint sg_tot[8];
  threadgroup uint sm_ch, sm_cnt, sm_tgt;
  threadgroup atomic_uint out_cnt, eq_cnt;
  if (r_loc >= a.rows) return;
  const uint r = a.row_base + r_loc;
  const uint c_end = mrows[r].pos + 1u;
  if (c_end <= a.topk) {
    device uint* dst0 = topk_idx + ulong(r) * a.topk;
    for (uint j = t; j < c_end; j += 256u) dst0[j] = j;
    return;
  }
  const uint total_eq = meta[r_loc].total_eq;
  uint target = meta[r_loc].target1;
  if (target == 0u || target >= total_eq) return;

  device uint* dst = topk_idx + ulong(r) * a.topk + meta[r_loc].total_gt;
  const uint rem_cap = a.topk - min(meta[r_loc].total_gt, a.topk);
  auto find_desc = [&](uint nbins, uint cur_t) {
    const uint per_t = nbins >> 8;
    const uint hi = nbins - 1u - t * per_t;
    uint ms = 0u;
    for (uint k = 0u; k < per_t; ++k) ms += atomic_load_explicit(&hist[hi - k], memory_order_relaxed);
    const uint ex = simd_prefix_exclusive_sum(ms);
    if (lane == 31u) sg_tot[sg] = ex + ms;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint so = 0u;
    for (uint g = 0u; g < sg; ++g) so += sg_tot[g];
    const uint bs = so + ex;
    if (bs < cur_t && bs + ms >= cur_t) {
      uint ac = bs;
      for (uint k = 0u; k < per_t; ++k) {
        const uint b = hi - k, c = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (ac + c >= cur_t) { sm_ch = b; sm_cnt = c; sm_tgt = cur_t - ac; break; }
        ac += c;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };

  if (total_eq <= TOPK_MT_CAP) {
    device const uint2* ec = eq_cand + ulong(r_loc) * TOPK_MT_CAP;
    uint mp = meta[r_loc].b1 << 21u, mm = 0xFFE00000u;
    for (uint b = t; b < 2048u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < total_eq; i += 256u) atomic_fetch_add_explicit(&hist[(ec[i].x >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    find_desc(2048u, target);
    mp |= (sm_ch << 10u); mm |= (0x7FFu << 10u); target = sm_tgt;
    if (sm_cnt > 1u && target < sm_cnt) {
      for (uint b = t; b < 1024u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = t; i < total_eq; i += 256u) {
        const uint o = ec[i].x;
        if ((o & mm) == mp) atomic_fetch_add_explicit(&hist[o & 0x3FFu], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      find_desc(1024u, target);
      mp |= sm_ch; mm = 0xFFFFFFFFu; target = sm_tgt;
    }
    const bool take_eq = (target >= sm_cnt);
    if (t == 0u) { atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed); atomic_store_explicit(&eq_cnt, 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint* eq_buf = reinterpret_cast<threadgroup uint*>(hist);
    for (uint i = t; i < total_eq; i += 256u) {
      const uint2 kv = ec[i];
      const uint key = kv.x & mm;
      if (key > mp || (take_eq && key == mp)) {
        const uint p = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
        if (p < rem_cap) dst[p] = kv.y;
      } else if (!take_eq && key == mp) {
        const uint ep = atomic_fetch_add_explicit(&eq_cnt, 1u, memory_order_relaxed);
        if (ep < target && ep < 2048u) eq_buf[ep] = kv.y;
      }
    }
    if (!take_eq) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint base = atomic_load_explicit(&out_cnt, memory_order_relaxed);
      const uint need = min(target, rem_cap - min(base, rem_cap));
      for (uint i = t; i < need; i += 256u) dst[base + i] = eq_buf[i];
    }
  } else {
    // Rare overflow fallback (>16K ties in single top-11b bin): exact full-row scan for remaining ties!
    const uint stride = (a.scores_stride != 0u) ? a.scores_stride : a.slot_keys;
    device const float* sr = scores + ulong(r_loc) * stride;
    const uint b1 = meta[r_loc].b1;
    uint mp = b1 << 21u, mm = 0xFFE00000u;
    for (uint b = t; b < 2048u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = t; j < c_end; j += 256u) {
      const uint o = nc_f32_ord_mt(sr[j]);
      if ((o & mm) == mp) atomic_fetch_add_explicit(&hist[(o >> 10u) & 0x7FFu], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    find_desc(2048u, target);
    mp |= (sm_ch << 10u); mm |= (0x7FFu << 10u); target = sm_tgt;
    if (sm_cnt > 1u && target < sm_cnt) {
      for (uint b = t; b < 1024u; b += 256u) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint j = t; j < c_end; j += 256u) {
        const uint o = nc_f32_ord_mt(sr[j]);
        if ((o & mm) == mp) atomic_fetch_add_explicit(&hist[o & 0x3FFu], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      find_desc(1024u, target);
      mp |= sm_ch; mm = 0xFFFFFFFFu; target = sm_tgt;
    }
    const bool take_eq = (target >= sm_cnt);
    if (t == 0u) { atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed); atomic_store_explicit(&eq_cnt, 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint* eq_buf = reinterpret_cast<threadgroup uint*>(hist);
    for (uint j = t; j < c_end; j += 256u) {
      const uint o = nc_f32_ord_mt(sr[j]);
      if ((o >> 21u) == b1) {
        const uint key = o & mm;
        if (key > mp || (take_eq && key == mp)) {
          const uint p = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
          if (p < rem_cap) dst[p] = j;
        } else if (!take_eq && key == mp) {
          const uint ep = atomic_fetch_add_explicit(&eq_cnt, 1u, memory_order_relaxed);
          if (ep < target && ep < 2048u) eq_buf[ep] = j;
        }
      }
    }
    if (!take_eq) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint base = atomic_load_explicit(&out_cnt, memory_order_relaxed);
      const uint need = min(target, rem_cap - min(base, rem_cap));
      for (uint i = t; i < need; i += 256u) dst[base + i] = eq_buf[i];
    }
  }
}
