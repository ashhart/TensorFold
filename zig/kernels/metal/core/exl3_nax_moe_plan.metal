// Chunked 4K prompt NAX MoE planning and combine helpers (appended to exl3_nax_moe.metal).
struct TfExl3NaxMoeSliceArgs {
  uint slice_idx;
  uint b_step;
  uint cap_slots;
  uint topk;
  uint num_experts;
  uint n_gu_tiles;
  uint n_dn_tiles;
  uint hidden;
  uint expert_width;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct TfExl3NaxMoeCombineArgs {
  uint rows;
  uint hidden;
  uint topk;
  uint num_experts;
  uint has_shared;
  uint pad0;
};

inline float tf_moe_bf(ushort x) { return as_type<float>(uint(x) << 16u); }

inline ushort tf_moe_round_bf16(float x) {
  uint u = as_type<uint>(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x40u);
  return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

// Buckets all prompt slots [0..slots) by expert id (bmax=32) and records total bucket count.
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_exl3_nax_moe_bucket_all(
    const device uint* picks [[buffer(0)]],
    device TfExl3NaxMoeBucket* buckets [[buffer(1)]],
    device uint* bucket_pairs [[buffer(2)]],
    device uint* total_buckets [[buffer(3)]],
    constant TfExl3NaxMoeBucketArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint counts[512];
  threadgroup atomic_uint cursors[512];
  threadgroup uint sg_cnt[8];
  threadgroup uint sg_bkt[8];
  const uint ne = min(a.num_experts, 512u);
  for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.slots; p += 256u) {
    const uint e = picks[p];
    if (e < ne) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint e0 = tid, e1 = tid + 256u;
  const uint c0 = e0 < ne ? atomic_load_explicit(&counts[e0], memory_order_relaxed) : 0u;
  const uint c1 = e1 < ne ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0u;
  const uint c_sum = c0 + c1;
  const uint nb0 = (c0 + a.bmax - 1u) >> a.bsh;
  const uint nb1 = (c1 + a.bmax - 1u) >> a.bsh;
  const uint nb_sum = nb0 + nb1;
  const uint pc = simd_prefix_exclusive_sum(c_sum);
  const uint pb = simd_prefix_exclusive_sum(nb_sum);
  if (lane == 31u) { sg_cnt[sg] = pc + c_sum; sg_bkt[sg] = pb + nb_sum; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    const uint tc = sg_cnt[lane], tb = sg_bkt[lane];
    sg_cnt[lane] = simd_prefix_exclusive_sum(tc);
    const uint pb_sg = simd_prefix_exclusive_sum(tb);
    sg_bkt[lane] = pb_sg;
    if (lane == 7u) total_buckets[0] = pb_sg + tb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint off0 = sg_cnt[sg] + pc;
  const uint bo0 = sg_bkt[sg] + pb;
  if (e0 < ne) {
    atomic_store_explicit(&cursors[e0], off0, memory_order_relaxed);
    uint rem = c0, cur = off0, bi = bo0;
    while (rem > 0u) { const uint take = min(rem, a.bmax); buckets[bi++] = { e0, cur, take, 0u }; cur += take; rem -= take; }
  }
  if (e1 < ne) {
    const uint off1 = off0 + c0;
    atomic_store_explicit(&cursors[e1], off1, memory_order_relaxed);
    uint rem = c1, cur = off1, bi = bo0 + nb0;
    while (rem > 0u) { const uint take = min(rem, a.bmax); buckets[bi++] = { e1, cur, take, 0u }; cur += take; rem -= take; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.slots; p += 256u) {
    const uint e = picks[p];
    if (e < ne) {
      const uint slot = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
      bucket_pairs[slot] = p;
    }
  }
}

// Prepares one slice of <=b_step buckets into contiguous local slots + 5 indirect dispatch args.
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_exl3_nax_moe_slice_prep(
    const device TfExl3NaxMoeBucket* all_buckets [[buffer(0)]],
    const device uint* all_pairs [[buffer(1)]],
    const device uint* total_buckets [[buffer(2)]],
    const device float* all_wts [[buffer(3)]],
    device TfExl3NaxMoeBucket* slice_buckets [[buffer(4)]],
    device uint* slice_bucket_pairs [[buffer(5)]],
    device uint* local_pairs [[buffer(6)]],
    device uint* slice_picks [[buffer(7)]],
    device float* slice_wts [[buffer(8)]],
    device uint* slice_fused_ids [[buffer(9)]],
    device uint* slice_fused_sources [[buffer(10)]],
    device uint* ind [[buffer(11)]],
    constant TfExl3NaxMoeSliceArgs& a [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_off[96];
  threadgroup uint tg_cnt[96];
  threadgroup uint tg_exp[96];
  threadgroup uint tg_src[96];
  threadgroup uint warp_tot[4];
  const uint total_b = total_buckets[0];
  const uint b_start = a.slice_idx * a.b_step;
  const uint b_cnt = (b_start < total_b) ? min(a.b_step, total_b - b_start) : 0u;
  uint cnt = 0u;
  if (tid < 96u) {
    if (tid < b_cnt) {
      const TfExl3NaxMoeBucket b = all_buckets[b_start + tid];
      cnt = b.count;
      tg_cnt[tid] = cnt;
      tg_exp[tid] = b.expert;
      tg_src[tid] = b.offset;
    } else {
      tg_cnt[tid] = 0u;
    }
    const uint px = simd_prefix_exclusive_sum(cnt);
    if (lane == 31u) warp_tot[sg] = px + cnt;
    tg_off[tid] = px;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint slice_slots = warp_tot[0] + warp_tot[1] + warp_tot[2];
  if (tid < b_cnt) {
    const uint base = (sg == 0u) ? 0u : (sg == 1u ? warp_tot[0] : (warp_tot[0] + warp_tot[1]));
    const uint loff = base + tg_off[tid];
    tg_off[tid] = loff;
    slice_buckets[tid] = { tg_exp[tid], loff, tg_cnt[tid], 0u };
  }
  if (tid == 0u) {
    const uint active = (b_cnt > 0u && slice_slots > 0u) ? 1u : 0u;
    const uint h_w = (a.hidden / 128u + 3u) / 4u;
    const uint w_w = (a.expert_width / 128u + 3u) / 4u;
    ind[0] = active ? h_w : 0u;           ind[1] = active ? slice_slots : 0u; ind[2] = active; ind[3] = 0u;
    ind[4] = active ? a.n_gu_tiles : 0u;  ind[5] = active ? b_cnt : 0u;       ind[6] = active ? 2u : 0u; ind[7] = 0u;
    ind[8] = active ? w_w : 0u;           ind[9] = active ? slice_slots : 0u; ind[10] = active; ind[11] = 0u;
    ind[12] = active ? a.n_dn_tiles : 0u; ind[13] = active ? b_cnt : 0u;      ind[14] = active; ind[15] = 0u;
    ind[16] = active ? h_w : 0u;          ind[17] = active ? slice_slots : 0u; ind[18] = active; ind[19] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint bi = sg; bi < b_cnt; bi += 8u) {
    const uint bc = tg_cnt[bi];
    const uint ex = tg_exp[bi];
    const uint bo = tg_off[bi];
    const uint bs = tg_src[bi];
    for (uint j = lane; j < bc; j += 32u) {
      const uint li = bo + j;
      const uint p = all_pairs[bs + j];
      const uint row = p / a.topk;
      local_pairs[li] = p;
      slice_bucket_pairs[li] = li;
      slice_picks[li] = ex;
      slice_wts[li] = all_wts[p];
      slice_fused_ids[li] = ex;
      slice_fused_ids[a.cap_slots + li] = ex + a.num_experts;
      slice_fused_sources[li] = row;
      slice_fused_sources[a.cap_slots + li] = row;
    }
  }
}

// Deterministic expert-id-sorted combine of per-pair bf16 routed outputs + optional shared_down -> mout.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_nax_moe_eout_combine(
    const device ushort* eout [[buffer(0)]],
    const device ushort* shared_down [[buffer(1)]],
    const device uint* picks [[buffer(2)]],
    device ushort* mout [[buffer(3)]],
    constant TfExl3NaxMoeCombineArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.hidden) return;
  const ulong id_base = ulong(row) * a.topk;
  uint slots[8], exs[8];
  bool bad = false;
  for (uint i = 0u; i < a.topk; ++i) {
    slots[i] = i;
    exs[i] = picks[id_base + i];
    if (exs[i] >= a.num_experts) bad = true;
  }
  if (!bad) {
    for (uint i = 1u; i < a.topk; ++i) {
      const uint sc = slots[i], ec = exs[i];
      uint j = i;
      while (j > 0u && exs[j - 1u] > ec) { slots[j] = slots[j - 1u]; exs[j] = exs[j - 1u]; --j; }
      slots[j] = sc; exs[j] = ec;
    }
  }
  const ulong row_h = ulong(row) * a.hidden + base + lane;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    float acc = 0.0f;
    if (bad) {
      acc = NAN;
    } else {
      const ulong col = base + lane + 32u * j;
      for (uint r = 0u; r < a.topk; ++r) {
        acc += tf_moe_bf(eout[(id_base + slots[r]) * a.hidden + col]);
      }
      if (a.has_shared != 0u) acc += tf_moe_bf(shared_down[row_h + 32u * j]);
    }
    mout[row_h + 32u * j] = tf_moe_round_bf16(acc);
  }
}
