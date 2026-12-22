// NemoChonk Metal EXL3 MoE bucketing, gather, activation rotation, and combine-norm kernels.
#pragma METAL fp contract(off)
#include "exl3_common.h"

// Group active (row, slot) pairs by expert id into buckets (bmax: 8/16/32/128) + indirect dispatch args.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_exl3_bucket(
    const device uint* tids [[buffer(0)]],
    device NcExl3Bucket* buckets [[buffer(1)]],
    device uint* bucket_pairs [[buffer(2)]],
    device uint* where [[buffer(3)]],
    device uint* bucket_count [[buffer(4)]],
    device uint* ind_args [[buffer(5)]],
    constant NcExl3MoeArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint counts[512];
  threadgroup atomic_uint cursors[512];
  threadgroup uint sg_cnt[8];
  threadgroup uint sg_bkt[8];
  const uint ne = min(a.experts, 512u);
  const uint pairs = a.rows * a.topk;
  for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < pairs; p += 256u) {
    const uint e = tids[p];
    if (e < ne) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint e0 = tid, e1 = tid + 256u;
  const uint c0 = e0 < ne ? atomic_load_explicit(&counts[e0], memory_order_relaxed) : 0u;
  const uint c1 = e1 < ne ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0u;
  const uint c_sum = c0 + c1;
  const uint bmax = (a.rows > 32u) ? 128u : ((a.rows > 16u) ? 32u : ((a.rows > 8u) ? 16u : 8u));
  const uint bsh = (a.rows > 32u) ? 7u : ((a.rows > 16u) ? 5u : ((a.rows > 8u) ? 4u : 3u));
  const uint nb0 = (c0 + bmax - 1u) >> bsh;
  const uint nb1 = (c1 + bmax - 1u) >> bsh;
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
    if (lane == 7u) {
      const uint nb = pb_sg + tb;
      bucket_count[0] = nb;
      ind_args[0] = a.max_inter / 32u;           ind_args[1] = nb; ind_args[2] = 1u; ind_args[3] = 0u;
      ind_args[4] = a.latent / 32u;              ind_args[5] = nb; ind_args[6] = 1u; ind_args[7] = 0u;
      ind_args[8] = (a.max_inter + 127u) / 128u; ind_args[9] = nb; ind_args[10] = 1u; ind_args[11] = 0u;
      ind_args[12] = (a.latent + 127u) / 128u;   ind_args[13] = nb; ind_args[14] = 1u; ind_args[15] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint off0 = sg_cnt[sg] + pc;
  const uint bo0 = sg_bkt[sg] + pb;
  if (e0 < ne) {
    atomic_store_explicit(&cursors[e0], off0, memory_order_relaxed);
    uint rem = c0, cur = off0, bi = bo0;
    while (rem > 0u) { const uint take = min(rem, bmax); buckets[bi++] = { e0, cur, take, 0u }; cur += take; rem -= take; }
  }
  if (e1 < ne) {
    const uint off1 = off0 + c0;
    atomic_store_explicit(&cursors[e1], off1, memory_order_relaxed);
    uint rem = c1, cur = off1, bi = bo0 + nb0;
    while (rem > 0u) { const uint take = min(rem, bmax); buckets[bi++] = { e1, cur, take, 0u }; cur += take; rem -= take; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < pairs; p += 256u) {
    const uint e = tids[p];
    if (e < ne) {
      const uint slot = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
      bucket_pairs[slot] = p;
      where[p] = slot;
    } else {
      where[p] = 0xFFFFFFFFu;
    }
  }
}

// Gather rotated FP16 lat_in [rows, L] into bucket-sorted X_sorted [pairs, L].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_exl3_gather_x(
    const device half* X_rot [[buffer(0)]],
    const device uint* bucket_pairs [[buffer(1)]],
    device half* X_sorted [[buffer(2)]],
    constant NcExl3MoeArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint pos = tg * 4u + sg;
  if (pos >= a.rows * a.topk) return;
  const uint src_row = bucket_pairs[pos] / a.topk;
  const uint L8 = a.latent >> 3;
  const device uint4* src = reinterpret_cast<const device uint4*>(X_rot + ulong(src_row) * a.latent);
  device uint4* dst = reinterpret_cast<device uint4*>(X_sorted + ulong(pos) * a.latent);
  for (uint d = lane; d < L8; d += 32u) dst[d] = src[d];
}

// 4-SG (128 thr) fused W1 rot_out -> mask padded cols (>= active_i) -> nc_clamped_relu2 -> W2 rot_in -> FP16 act_rot.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_exl3_act_rot_in(
    const device float* sums_w1 [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    device half* act_rot [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pos = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (pos >= a.rows * a.topk) return;
  const uint pair = a.bucketed ? bucket_pairs[pos] : pos;
  const uint e = tids[pair];
  if (e >= a.experts) return;
  const device NcExl3Expert* d = desc + e;
  if (base >= d->padded_i) return;

  const ulong row_off = ulong(pos) * a.max_inter;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    v[j] = sums_w1[row_off + base + lane + 32u * j];
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    float act = 0.0f;
    if (col < d->active_i) {
      const float x = float(bfloat((v[j] * 0.08838834764831845f) * float(d->w1_svh[col])));
      act = float(bfloat(nc_clamped_relu2(x, a.clamp_scale)));
    }
    v[j] = act * float(d->w2_suh[col]);
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    act_rot[row_off + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

// W2 rot_out -> * w2_svh -> BF16 xp_out[pos, L].
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_xp_exl3_w2_out(
    const device float* sums_w2 [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    device bfloat* xp_out [[buffer(4)]],
    constant NcExl3MoeArgs& a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pos = tg.y;
  const uint base = tg.x * 128u;
  if (pos >= a.rows * a.topk || base >= a.latent) return;
  const uint pair = a.bucketed ? bucket_pairs[pos] : pos;
  const uint e = tids[pair];
  if (e >= a.experts) return;
  const device NcExl3Expert* d = desc + e;
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    v[j] = sums_w2[ulong(pos) * a.latent + base + lane + 32u * j];
  }
  nc_exl3_fwht128(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    xp_out[ulong(pos) * a.latent + col] = bfloat((v[j] * 0.08838834764831845f) * float(d->w2_svh[col]));
  }
}

// Fused W2 rot_out + * w2_svh + top-k weighted combine + expert_norm RMSNorm -> lat_norm[rows, L].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_exl3_w2_out_combine_norm(
    const device float* sums_w2 [[buffer(0)]],
    const device NcExl3Expert* desc [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device uint* where [[buffer(3)]],
    const device float* tw [[buffer(4)]],
    const device bfloat* norm_w [[buffer(5)]],
    device bfloat* lat_norm [[buffer(6)]],
    constant NcExl3MoeArgs& a [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[4];
  const uint n_blocks = a.latent >> 7;
  uint e_k[16];
  uint p_k[16];
  float w_k[16];
  for (uint k = 0u; k < a.topk; ++k) {
    const uint pair = row * a.topk + k;
    e_k[k] = tids[pair];
    p_k[k] = a.bucketed ? where[pair] : pair;
    w_k[k] = tw[pair];
  }
  float v_reg[4][4];
  float ss = 0.0f;
  uint bi = 0u;
  for (uint blk = sg; blk < n_blocks; blk += 4u, ++bi) {
    const uint base = blk * 128u;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k = 0u; k < a.topk; ++k) {
      const uint e = e_k[k];
      const uint pos = p_k[k];
      if (e >= a.experts || pos == 0xFFFFFFFFu) continue;
      const device NcExl3Expert* d = desc + e;
      const ulong s_off = ulong(pos) * a.latent + base;
      float v[4];
      for (uint j = 0u; j < 4u; ++j) v[j] = sums_w2[s_off + lane + 32u * j];
      nc_exl3_fwht128(v, lane);
      const float wk = w_k[k];
      for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + lane + 32u * j;
        const float bf = float(bfloat((v[j] * 0.08838834764831845f) * float(d->w2_svh[col])));
        acc[j] = fma(wk, bf, acc[j]);
      }
    }
    for (uint j = 0u; j < 4u; ++j) {
      const float vf = float(bfloat(acc[j]));
      v_reg[bi][j] = vf;
      ss += vf * vf;
    }
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1]) + (part[2] + part[3]);
  const float rstd = rsqrt(tot / float(a.latent) + 1e-5f);
  bi = 0u;
  const ulong out_row = ulong(row) * a.latent;
  for (uint blk = sg; blk < n_blocks; blk += 4u, ++bi) {
    const uint base = blk * 128u;
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      lat_norm[out_row + col] = bfloat(v_reg[bi][j] * rstd * float(norm_w[col]));
    }
  }
}

// Fast BF16 top-k weighted combine + expert_norm RMSNorm -> lat_norm[rows, L].
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_exl3_combine_norm_bf16(
    const device bfloat* xp_out [[buffer(0)]],
    const device uint* tids [[buffer(1)]],
    const device uint* where [[buffer(2)]],
    const device float* tw [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]],
    device bfloat* lat_norm [[buffer(5)]],
    constant NcExl3MoeArgs& a [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[4];
  const uint n_blocks = a.latent >> 7;
  uint e_k[16];
  uint p_k[16];
  float w_k[16];
  for (uint k = 0u; k < a.topk; ++k) {
    const uint pair = row * a.topk + k;
    e_k[k] = tids[pair];
    p_k[k] = a.bucketed ? where[pair] : pair;
    w_k[k] = tw[pair];
  }
  float v_reg[4][4];
  float ss = 0.0f;
  uint bi = 0u;
  for (uint blk = sg; blk < n_blocks; blk += 4u, ++bi) {
    const uint base = blk * 128u;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint k = 0u; k < a.topk; ++k) {
      const uint e = e_k[k];
      const uint pos = p_k[k];
      if (e >= a.experts || pos == 0xFFFFFFFFu) continue;
      const ulong s_off = ulong(pos) * a.latent + base;
      const float wk = w_k[k];
      for (uint j = 0u; j < 4u; ++j) {
        acc[j] = fma(wk, float(xp_out[s_off + lane + 32u * j]), acc[j]);
      }
    }
    for (uint j = 0u; j < 4u; ++j) {
      const float vf = float(bfloat(acc[j]));
      v_reg[bi][j] = vf;
      ss += vf * vf;
    }
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1]) + (part[2] + part[3]);
  const float rstd = rsqrt(tot / float(a.latent) + 1e-5f);
  bi = 0u;
  const ulong out_row = ulong(row) * a.latent;
  for (uint blk = sg; blk < n_blocks; blk += 4u, ++bi) {
    const uint base = blk * 128u;
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = base + lane + 32u * j;
      lat_norm[out_row + col] = bfloat(v_reg[bi][j] * rstd * float(norm_w[col]));
    }
  }
}
