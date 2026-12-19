// NemoChonk 100% bit-exact 3-stream Wide Residual (uint4 vectorized) & embedding kernels.
#include "nc_common.h"

struct WideArgs {
  uint D;
  uint rows;
  float eps;
  float max_forget;
  uint has_extra;
  uint has_read2;
};

inline uint2 nc_pack_bf4(float4 v) {
  return uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))),
               as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
}

inline float4 nc_round_bf4(float4 v) {
  return float4(float(bfloat(v.x)), float(bfloat(v.y)), float(bfloat(v.z)), float(bfloat(v.w)));
}

// Embed token IDs and replicate across 3 wide residual streams: streams[r, s, d] = tok_emb[ids[r], d].
kernel void nc_embed_wide(device const uint* ids [[buffer(0)]],
                          device const bfloat* table [[buffer(1)]],
                          device bfloat* streams [[buffer(2)]],
                          constant uint& D [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x, r = gid.y;
  if (d4 * 4u >= D) return;
  const uint tok = ids[r];
  const bfloat4 v = nc_load_bf4(table + ulong(tok) * D + d4 * 4u);
  const uint2 p = uint2(as_type<uint>(bfloat2(v.x, v.y)), as_type<uint>(bfloat2(v.z, v.w)));
  device uint2* base = reinterpret_cast<device uint2*>(streams + ulong(r) * 3u * D);
  const uint D4 = D >> 2;
  base[0u * D4 + d4] = p;
  base[1u * D4 + d4] = p;
  base[2u * D4 + d4] = p;
}

// Single-stream embed (for MTP).
kernel void nc_embed_one(device const uint* ids [[buffer(0)]],
                         device const bfloat* table [[buffer(1)]],
                         device bfloat* out [[buffer(2)]],
                         constant uint& D [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x, r = gid.y;
  if (d4 * 4u >= D) return;
  const uint tok = ids[r];
  const bfloat4 v = nc_load_bf4(table + ulong(tok) * D + d4 * 4u);
  *reinterpret_cast<device uint2*>(out + ulong(r) * D + d4 * 4u) =
      uint2(as_type<uint>(bfloat2(v.x, v.y)), as_type<uint>(bfloat2(v.z, v.w)));
}

// Precompute 12 wide_sc floats [ww0..2, rt0..2, f10..2, f20..2] once at model load for fused wo/w2 epilogue.
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_wide_precompute_scales(
    device const bfloat* write_logit [[buffer(0)]],
    device const bfloat* ret_logit [[buffer(1)]],
    device const bfloat* read_logit1 [[buffer(2)]],
    device const bfloat* read_logit2 [[buffer(3)]],
    device float* wide_sc [[buffer(4)]],
    constant WideArgs& a [[buffer(5)]],
    uint t [[thread_index_in_threadgroup]]) {
  if (t >= 12u) return;
  const uint k = t / 3u, s = t % 3u;
  if (k == 0u) wide_sc[t] = float(bfloat(2.0f * nc_sigmoid(float(write_logit[s]))));
  else if (k == 1u) wide_sc[t] = float(bfloat(1.0f - a.max_forget * nc_sigmoid(-float(ret_logit[s]))));
  else if (k == 2u) wide_sc[t] = float(bfloat(nc_sigmoid(float(read_logit1[s]))));
  else wide_sc[t] = a.has_read2 ? float(bfloat(nc_sigmoid(float(read_logit2[s])))) : 0.0f;
}

// 16B uint4 vectorized single-pass Read from 3 wide residual streams + RMSNorm.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_wide_read_norm(
    device const bfloat* streams [[buffer(0)]],
    device const bfloat* read_logit1 [[buffer(1)]],
    device const bfloat* norm_w1 [[buffer(2)]],
    device bfloat* out1 [[buffer(3)]],
    device const bfloat* read_logit2 [[buffer(4)]],
    device const bfloat* norm_w2 [[buffer(5)]],
    device bfloat* out2 [[buffer(6)]],
    constant WideArgs& a [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part1[8], part2[8], sc[6];
  if (r >= a.rows) return;
  if (t < 6u) {
    if (t < 3u) sc[t] = float(bfloat(nc_sigmoid(float(read_logit1[t]))));
    else sc[t] = a.has_read2 ? float(bfloat(nc_sigmoid(float(read_logit2[t - 3u])))) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float f10 = sc[0], f11 = sc[1], f12 = sc[2];
  const float f20 = sc[3], f21 = sc[4], f22 = sc[5];

  const uint D = a.D, D8 = D >> 3;
  device const uint4* base = reinterpret_cast<device const uint4*>(streams + ulong(r) * 3u * D);
  float4 m1a[4], m1b[4], m2a[4], m2b[4];
  float ss1 = 0.0f, ss2 = 0.0f;
  uint cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const uint4 b0 = base[0u * D8 + d8], b1 = base[1u * D8 + d8], b2 = base[2u * D8 + d8];
    const float4 s0a = nc_bf16x4(b0.xy), s0b = nc_bf16x4(b0.zw);
    const float4 s1a = nc_bf16x4(b1.xy), s1b = nc_bf16x4(b1.zw);
    const float4 s2a = nc_bf16x4(b2.xy), s2b = nc_bf16x4(b2.zw);
    m1a[cnt] = nc_round_bf4(fma(float4(f12), s2a, fma(float4(f11), s1a, float4(f10) * s0a)));
    m1b[cnt] = nc_round_bf4(fma(float4(f12), s2b, fma(float4(f11), s1b, float4(f10) * s0b)));
    ss1 += dot(m1a[cnt], m1a[cnt]) + dot(m1b[cnt], m1b[cnt]);
    if (a.has_read2) {
      m2a[cnt] = nc_round_bf4(fma(float4(f22), s2a, fma(float4(f21), s1a, float4(f20) * s0a)));
      m2b[cnt] = nc_round_bf4(fma(float4(f22), s2b, fma(float4(f21), s1b, float4(f20) * s0b)));
      ss2 += dot(m2a[cnt], m2a[cnt]) + dot(m2b[cnt], m2b[cnt]);
    }
    cnt++;
  }
  ss1 = simd_sum(ss1);
  if (a.has_read2) ss2 = simd_sum(ss2);
  if (lane == 0u) { part1[sg] = ss1; if (a.has_read2) part2[sg] = ss2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot1 = (part1[0] + part1[1] + part1[2] + part1[3]) + (part1[4] + part1[5] + part1[6] + part1[7]);
  const float tot2 = a.has_read2
      ? ((part2[0] + part2[1] + part2[2] + part2[3]) + (part2[4] + part2[5] + part2[6] + part2[7])) : 0.0f;
  const float rstd1 = rsqrt(tot1 / float(D) + a.eps);
  const float rstd2 = a.has_read2 ? rsqrt(tot2 / float(D) + a.eps) : 0.0f;
  device uint4* o1 = reinterpret_cast<device uint4*>(out1 + ulong(r) * D);
  device uint4* o2 = reinterpret_cast<device uint4*>(out2 + ulong(r) * D);
  cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    o1[d8] = uint4(nc_pack_bf4(m1a[cnt] * rstd1 * nc_load_bf16x4(norm_w1 + d8 * 8u)),
                   nc_pack_bf4(m1b[cnt] * rstd1 * nc_load_bf16x4(norm_w1 + d8 * 8u + 4u)));
    if (a.has_read2) {
      o2[d8] = uint4(nc_pack_bf4(m2a[cnt] * rstd2 * nc_load_bf16x4(norm_w2 + d8 * 8u)),
                     nc_pack_bf4(m2b[cnt] * rstd2 * nc_load_bf16x4(norm_w2 + d8 * 8u + 4u)));
    }
    cnt++;
  }
}

// 16B uint4 vectorized Fused Wide Write + Next Wide Read + RMSNorm (1-pass register-resident).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_wide_write_read(
    device bfloat* streams [[buffer(0)]],
    device const bfloat* update [[buffer(1)]],
    device const bfloat* extra_update [[buffer(2)]],
    device const bfloat* write_logit [[buffer(3)]],
    device const bfloat* ret_logit [[buffer(4)]],
    device const bfloat* read_logit1 [[buffer(5)]],
    device const bfloat* norm_w1 [[buffer(6)]],
    device bfloat* out1 [[buffer(7)]],
    device const bfloat* read_logit2 [[buffer(8)]],
    device const bfloat* norm_w2 [[buffer(9)]],
    device bfloat* out2 [[buffer(10)]],
    constant WideArgs& a [[buffer(11)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part1[8], part2[8], sc[12];
  if (r >= a.rows) return;
  if (t < 12u) {
    const uint k = t / 3u, s = t % 3u;
    if (k == 0u) sc[t] = float(bfloat(2.0f * nc_sigmoid(float(write_logit[s]))));
    else if (k == 1u) sc[t] = float(bfloat(1.0f - a.max_forget * nc_sigmoid(-float(ret_logit[s]))));
    else if (k == 2u) sc[t] = float(bfloat(nc_sigmoid(float(read_logit1[s]))));
    else sc[t] = a.has_read2 ? float(bfloat(nc_sigmoid(float(read_logit2[s])))) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ww0 = sc[0], ww1 = sc[1], ww2 = sc[2];
  const float rt0 = sc[3], rt1 = sc[4], rt2 = sc[5];
  const float f10 = sc[6], f11 = sc[7], f12 = sc[8];
  const float f20 = sc[9], f21 = sc[10], f22 = sc[11];

  const uint D = a.D, D8 = D >> 3;
  device uint4* base = reinterpret_cast<device uint4*>(streams + ulong(r) * 3u * D);
  device const uint4* upd = reinterpret_cast<device const uint4*>(update + ulong(r) * D);
  device const uint4* ext = reinterpret_cast<device const uint4*>(extra_update + ulong(r) * D);
  float4 m1a[4], m1b[4], m2a[4], m2b[4];
  float ss1 = 0.0f, ss2 = 0.0f;
  uint cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const uint4 uv = upd[d8];
    float4 ua = nc_bf16x4(uv.xy), ub = nc_bf16x4(uv.zw);
    if (a.has_extra) {
      const uint4 ev = ext[d8];
      ua = nc_round_bf4(ua + nc_bf16x4(ev.xy));
      ub = nc_round_bf4(ub + nc_bf16x4(ev.zw));
    }
    const uint4 b0 = base[0u * D8 + d8], b1 = base[1u * D8 + d8], b2 = base[2u * D8 + d8];
    const float4 s0a = nc_round_bf4(fma(ua, float4(ww0), nc_bf16x4(b0.xy) * rt0));
    const float4 s0b = nc_round_bf4(fma(ub, float4(ww0), nc_bf16x4(b0.zw) * rt0));
    const float4 s1a = nc_round_bf4(fma(ua, float4(ww1), nc_bf16x4(b1.xy) * rt1));
    const float4 s1b = nc_round_bf4(fma(ub, float4(ww1), nc_bf16x4(b1.zw) * rt1));
    const float4 s2a = nc_round_bf4(fma(ua, float4(ww2), nc_bf16x4(b2.xy) * rt2));
    const float4 s2b = nc_round_bf4(fma(ub, float4(ww2), nc_bf16x4(b2.zw) * rt2));
    base[0u * D8 + d8] = uint4(nc_pack_bf4(s0a), nc_pack_bf4(s0b));
    base[1u * D8 + d8] = uint4(nc_pack_bf4(s1a), nc_pack_bf4(s1b));
    base[2u * D8 + d8] = uint4(nc_pack_bf4(s2a), nc_pack_bf4(s2b));
    m1a[cnt] = nc_round_bf4(fma(float4(f12), s2a, fma(float4(f11), s1a, float4(f10) * s0a)));
    m1b[cnt] = nc_round_bf4(fma(float4(f12), s2b, fma(float4(f11), s1b, float4(f10) * s0b)));
    ss1 += dot(m1a[cnt], m1a[cnt]) + dot(m1b[cnt], m1b[cnt]);
    if (a.has_read2) {
      m2a[cnt] = nc_round_bf4(fma(float4(f22), s2a, fma(float4(f21), s1a, float4(f20) * s0a)));
      m2b[cnt] = nc_round_bf4(fma(float4(f22), s2b, fma(float4(f21), s1b, float4(f20) * s0b)));
      ss2 += dot(m2a[cnt], m2a[cnt]) + dot(m2b[cnt], m2b[cnt]);
    }
    cnt++;
  }
  ss1 = simd_sum(ss1);
  if (a.has_read2) ss2 = simd_sum(ss2);
  if (lane == 0u) { part1[sg] = ss1; if (a.has_read2) part2[sg] = ss2; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot1 = (part1[0] + part1[1] + part1[2] + part1[3]) + (part1[4] + part1[5] + part1[6] + part1[7]);
  const float tot2 = a.has_read2
      ? ((part2[0] + part2[1] + part2[2] + part2[3]) + (part2[4] + part2[5] + part2[6] + part2[7])) : 0.0f;
  const float rstd1 = rsqrt(tot1 / float(D) + a.eps);
  const float rstd2 = a.has_read2 ? rsqrt(tot2 / float(D) + a.eps) : 0.0f;
  device uint4* o1 = reinterpret_cast<device uint4*>(out1 + ulong(r) * D);
  device uint4* o2 = reinterpret_cast<device uint4*>(out2 + ulong(r) * D);
  cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    o1[d8] = uint4(nc_pack_bf4(m1a[cnt] * rstd1 * nc_load_bf16x4(norm_w1 + d8 * 8u)),
                   nc_pack_bf4(m1b[cnt] * rstd1 * nc_load_bf16x4(norm_w1 + d8 * 8u + 4u)));
    if (a.has_read2) {
      o2[d8] = uint4(nc_pack_bf4(m2a[cnt] * rstd2 * nc_load_bf16x4(norm_w2 + d8 * 8u)),
                     nc_pack_bf4(m2b[cnt] * rstd2 * nc_load_bf16x4(norm_w2 + d8 * 8u + 4u)));
    }
    cnt++;
  }
}

// Standalone Wide Write (kept backward-compatible with gid.x=d, gid.y=r).
kernel void nc_wide_write(device bfloat* streams [[buffer(0)]],
                          device const bfloat* update [[buffer(1)]],
                          device const bfloat* extra_update [[buffer(2)]],
                          device const bfloat* write_logit [[buffer(3)]],
                          device const bfloat* ret_logit [[buffer(4)]],
                          constant WideArgs& a [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const uint d = gid.x, r = gid.y;
  if (d >= a.D || r >= a.rows) return;
  float u = float(update[ulong(r) * a.D + d]);
  if (a.has_extra) u = float(bfloat(u + float(extra_update[ulong(r) * a.D + d])));
  device bfloat* base = streams + ulong(r) * 3u * a.D;
  for (uint s = 0; s < 3u; ++s) {
    const float ww = float(bfloat(2.0f * nc_sigmoid(float(write_logit[s]))));
    const float ret = float(bfloat(1.0f - a.max_forget * nc_sigmoid(-float(ret_logit[s]))));
    base[s * a.D + d] = bfloat(fma(u, ww, float(base[s * a.D + d]) * ret));
  }
}

// Gather `rows` BF16 vectors of width K (multiple of 8): dst[r] = src[ids[r]]. Grid: (rows, 1, 1), TG: (128, 1.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_gather_bf16_rows(
    device const bfloat* src [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant uint& K [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint K8 = K >> 3;
  device const uint4* sp = reinterpret_cast<device const uint4*>(src + ulong(ids[r]) * K);
  device uint4* dp = reinterpret_cast<device uint4*>(dst + ulong(r) * K);
  for (uint i = tid; i < K8; i += 128u) dp[i] = sp[i];
}

struct TreePickArgs {
  uint n_emit;
  uint n_next;
  uint has_lut;
  uint alt_off;
  uint emit_lane[16];
  uint emit_pidx[16];
  uint emit_rank[16];
  uint next_lane[16];
  uint next_dst[16];
};

// Zero-host-sync GPU tree draft picker: reads shortlist top-4, maps LUT -> held_gpu & next_ids. Grid (1,1,1), TG.
[[kernel, max_total_threads_per_threadgroup(1)]] void nc_tree_pick_draft_ids(
    device const uint4* short_ids [[buffer(0)]],
    device const float4* short_probs [[buffer(1)]],
    device const uint* lut [[buffer(2)]],
    device uint* held_gpu [[buffer(3)]],
    device uint* next_ids [[buffer(4)]],
    device uint4* alt_ids [[buffer(5)]],
    device float4* alt_probs [[buffer(6)]],
    constant TreePickArgs& a [[buffer(7)]]) {
  for (uint i = 0u; i < a.n_emit; ++i) {
    const uint4 v = short_ids[a.emit_pidx[i]];
    const uint rk = a.emit_rank[i];
    uint sid = (rk == 0u) ? v.x : ((rk == 1u) ? v.y : ((rk == 2u) ? v.z : v.w));
    if (a.has_lut != 0u) sid = lut[sid];
    held_gpu[a.emit_lane[i]] = sid;
  }
  for (uint i = 0u; i < a.n_next; ++i) next_ids[a.next_dst[i]] = held_gpu[a.next_lane[i]];
  if (a.alt_off != 0xFFFFFFFFu) {
    const uint4 v = short_ids[0];
    uint4 mapped = v;
    if (a.has_lut != 0u) mapped = uint4(lut[v.x], lut[v.y], lut[v.z], lut[v.w]);
    alt_ids[a.alt_off] = mapped;
    alt_probs[a.alt_off] = short_probs[0];
  }
}

struct TreeCand { uint token; int parent; uint depth; float cum_p; uint h_slot; uint _pad; ulong anc; };

struct TreeState {
  uint ncands;
  uint flen;
  uint qkv_cursor;
  uint levels_used;
  float best_fp;
  uint out_count;
  uint frontier[4];
  uint out_tokens[16];
  int out_parents[16];
  TreeCand cands[160];
};

struct TreeBeamArgs {
  uint d;
  uint bn_prev;
  uint next_bn;
  uint beam_w;
  uint beam_w0;
  uint stride_k;
  uint v_short;
  uint max_nodes;
  uint has_lut;
  float node_prune;
  float stop_thresh;
  float verify_base_ms;
  float verify_slope_ms;
};

[[kernel, max_total_threads_per_threadgroup(32)]] void nc_tree_beam_init(
    device const uint* s_ids [[buffer(0)]],
    device const float* s_probs [[buffer(1)]],
    device const uint* lut [[buffer(2)]],
    device TreeState* st [[buffer(3)]],
    device uint* draft_ids [[buffer(4)]],
    device uint* h_idx [[buffer(5)]],
    device ulong* anc_out [[buffer(6)]],
    constant TreeBeamArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tid != 0u) return;
  uint nc = 0u, fl = 0u;
  float bfp = 0.0f;
  const uint l0 = min(a.beam_w0, 6u);
  const uint bw = min(a.beam_w, 4u);
  for (uint rk = 0u; rk < l0; ++rk) {
    const uint sid = s_ids[rk];
    if (sid >= a.v_short) continue;
    const float pr = s_probs[rk];
    if (rk > 0u && pr < a.node_prune) continue;
    const uint vid = (a.has_lut != 0u) ? lut[sid] : sid;
    st->cands[nc] = { vid, -1, 0u, pr, 0u, 0u, 0ul };
    if (fl < bw && (fl == 0u || pr >= a.stop_thresh)) {
      st->frontier[fl++] = nc;
      if (pr > bfp) bfp = pr;
    }
    ++nc;
  }
  st->ncands = nc;
  st->flen = fl;
  st->qkv_cursor = 0u;
  st->levels_used = 1u;
  st->best_fp = bfp;
  st->out_count = 0u;
  if (fl > 0u) {
    for (uint bi = 0u; bi < a.next_bn; ++bi) {
      const uint fi = min(bi, fl - 1u);
      const TreeCand u = st->cands[st->frontier[fi]];
      draft_ids[bi] = u.token;
      h_idx[bi] = u.h_slot;
      anc_out[bi] = u.anc | (1ul << bi);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void nc_tree_beam_step(
    device const uint* s_ids [[buffer(0)]],
    device const float* s_probs [[buffer(1)]],
    device const uint* lut [[buffer(2)]],
    device TreeState* st [[buffer(3)]],
    device uint* draft_ids [[buffer(4)]],
    device uint* h_idx [[buffer(5)]],
    device ulong* anc_out [[buffer(6)]],
    constant TreeBeamArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tid != 0u) return;
  const uint fl = st->flen;
  if (fl == 0u || st->best_fp < a.stop_thresh || st->qkv_cursor + a.bn_prev > 47u) {
    st->flen = 0u;
    return;
  }
  uint nc = st->ncands;
  const uint qcur = st->qkv_cursor;
  uint npool[16];
  uint nn = 0u;
  for (uint bi = 0u; bi < fl; ++bi) {
    const uint pci = st->frontier[bi];
    const TreeCand u = st->cands[pci];
    const uint ch_slot = 1u + qcur + bi;
    const ulong n_anc = u.anc | (1ul << (qcur + bi));
    for (uint rk = 0u; rk < 4u; ++rk) {
      const uint sid = s_ids[bi * a.stride_k + rk];
      if (sid >= a.v_short) continue;
      const float cp = u.cum_p * s_probs[bi * a.stride_k + rk];
      if (cp < a.node_prune || nc >= 160u) continue;
      const uint vid = (a.has_lut != 0u) ? lut[sid] : sid;
      st->cands[nc] = { vid, int(pci), a.d, cp, ch_slot, 0u, n_anc };
      if (nn < 16u) npool[nn++] = nc;
      ++nc;
    }
  }
  st->ncands = nc;
  st->qkv_cursor = qcur + a.bn_prev;
  st->levels_used += 1u;
  for (uint i = 1u; i < nn; ++i) {
    const uint key = npool[i];
    const float kv = st->cands[key].cum_p;
    int j = int(i) - 1;
    while (j >= 0 && st->cands[npool[j]].cum_p < kv) { npool[j + 1] = npool[j]; --j; }
    npool[j + 1] = key;
  }
  const uint bw = min(a.beam_w, 4u);
  uint nfl = 0u;
  float bfp = 0.0f;
  for (uint i = 0u; i < nn && nfl < bw; ++i) {
    const float cp = st->cands[npool[i]].cum_p;
    if (cp < a.stop_thresh) break;
    st->frontier[nfl++] = npool[i];
    if (cp > bfp) bfp = cp;
  }
  uint better = 0u;
  if (nfl > 0u) {
    for (uint i = 0u; i < nc; ++i) if (st->cands[i].cum_p >= bfp) ++better;
    if (better >= a.max_nodes) nfl = 0u;
  }
  st->flen = nfl;
  st->best_fp = bfp;
  if (nfl > 0u && a.next_bn > 0u) {
    const uint nq = st->qkv_cursor;
    for (uint bi = 0u; bi < a.next_bn; ++bi) {
      const uint fi = min(bi, nfl - 1u);
      const TreeCand u = st->cands[st->frontier[fi]];
      draft_ids[bi] = u.token;
      h_idx[bi] = u.h_slot;
      anc_out[bi] = u.anc | (1ul << (nq + bi));
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void nc_tree_finalize(
    device TreeState* st [[buffer(0)]],
    constant TreeBeamArgs& a [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (tid != 0u) return;
  const uint nc = st->ncands;
  if (nc == 0u) { st->out_count = 0u; return; }
  uint ord[160];
  for (uint i = 0u; i < nc; ++i) ord[i] = i;
  uint M = min(min(a.max_nodes, 15u), nc);
  for (uint i = 0u; i < M; ++i) {
    uint best = i;
    for (uint j = i + 1u; j < nc; ++j) {
      const TreeCand ca = st->cands[ord[j]], cb = st->cands[ord[best]];
      if (ca.cum_p > cb.cum_p || (ca.cum_p == cb.cum_p && ca.depth < cb.depth)) best = j;
    }
    const uint tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
  }
  if (a.verify_slope_ms > 0.0f) {
    float best_rate = 0.0f;
    uint best_M = 1u;
    float acc_e = 1.0f;
    for (uint i = 0u; i < M; ++i) {
      acc_e += st->cands[ord[i]].cum_p;
      const float rate = acc_e / (a.verify_base_ms + a.verify_slope_ms * float(i + 1u));
      if (rate > best_rate) { best_rate = rate; best_M = i + 1u; }
    }
    M = best_M;
  } else {
    if (M > 11u) {
      float ev12 = 0.0f;
      for (uint i = 11u; i < M; ++i) ev12 += st->cands[ord[i]].cum_p;
      if (ev12 < 0.32f) M = 11u;
    }
    if (M > 7u) {
      float ev8 = 0.0f;
      for (uint i = 7u; i < M; ++i) ev8 += st->cands[ord[i]].cum_p;
      if (ev8 < 0.24f) M = 7u;
    }
  }
  uint ch[16];
  for (uint i = 0u; i < M; ++i) ch[i] = ord[i];
  for (uint i = 1u; i < M; ++i) {
    const uint key = ch[i];
    const TreeCand ck = st->cands[key];
    int j = int(i) - 1;
    while (j >= 0) {
      const TreeCand cj = st->cands[ch[j]];
      if (cj.depth > ck.depth || (cj.depth == ck.depth && cj.cum_p < ck.cum_p)) {
        ch[j + 1] = ch[j]; --j;
      } else break;
    }
    ch[j + 1] = key;
  }
  int map[160];
  for (uint i = 0u; i < nc; ++i) map[i] = -1;
  st->out_count = M;
  for (uint i = 0u; i < M; ++i) {
    const uint ci = ch[i];
    map[ci] = int(i);
    st->out_tokens[i] = st->cands[ci].token;
    const int par = st->cands[ci].parent;
    st->out_parents[i] = (par < 0) ? -1 : map[par];
  }
}
