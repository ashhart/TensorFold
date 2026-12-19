// NemoChonk vectorized RMSNorm, LayerNorm, Router Top-K, Argmax, and MTP prep kernels.
#include "nc_common.h"

struct WideArgs {
  uint D;
  uint rows;
  float eps;
  float max_forget;
  uint has_extra;
  uint has_read2;
};
struct NormArgs {
  uint D;
  uint x_stride;
  uint y_stride;
  float eps;
};

struct RouteArgs {
  uint experts;
  uint topk;
  float routed_scale;
  uint bias_on_logits;
};

inline uint2 nc_pack_bf4(float4 v) {
  return uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))),
               as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
}

inline float4 nc_round_bf4(float4 v) {
  return float4(float(bfloat(v.x)), float(bfloat(v.y)), float(bfloat(v.z)), float(bfloat(v.w)));
}
// 16B uint4 vectorized single-pass RMSNorm: 1 threadgroup (256 threads) per row.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_rms_norm(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant NormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  const uint D8 = a.D >> 3;
  device const uint4* xr = reinterpret_cast<device const uint4*>(x + ulong(r) * a.x_stride);
  device uint4* yr = reinterpret_cast<device uint4*>(y + ulong(r) * a.y_stride);
  float4 va[4], vb[4];
  float ss = 0.0f;
  uint cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const uint4 xv = xr[d8];
    va[cnt] = nc_bf16x4(xv.xy);
    vb[cnt] = nc_bf16x4(xv.zw);
    ss += dot(va[cnt], va[cnt]) + dot(vb[cnt], vb[cnt]);
    cnt++;
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(a.D) + a.eps);
  cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    yr[d8] = uint4(nc_pack_bf4(va[cnt] * rstd * nc_load_bf16x4(w + d8 * 8u)),
                   nc_pack_bf4(vb[cnt] * rstd * nc_load_bf16x4(w + d8 * 8u + 4u)));
    cnt++;
  }
}
// 16B uint4 vectorized single-pass Residual add (res += upd [+ extra]) + RMSNorm -> out (for MTP).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_add_rms_norm(
    device bfloat* res [[buffer(0)]],
    device const bfloat* upd [[buffer(1)]],
    device const bfloat* extra [[buffer(2)]],
    device const bfloat* w [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant WideArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  const uint D8 = a.D >> 3;
  device uint4* rr = reinterpret_cast<device uint4*>(res + ulong(r) * a.D);
  device const uint4* ur = reinterpret_cast<device const uint4*>(upd + ulong(r) * a.D);
  device const uint4* er = reinterpret_cast<device const uint4*>(extra + ulong(r) * a.D);
  device uint4* yr = reinterpret_cast<device uint4*>(y + ulong(r) * a.D);
  float4 va[4], vb[4];
  float ss = 0.0f;
  uint cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const uint4 uv = ur[d8];
    float4 ua = nc_bf16x4(uv.xy), ub = nc_bf16x4(uv.zw);
    if (a.has_extra) {
      const uint4 ev = er[d8];
      ua = nc_round_bf4(ua + nc_bf16x4(ev.xy));
      ub = nc_round_bf4(ub + nc_bf16x4(ev.zw));
    }
    const uint4 rv = rr[d8];
    va[cnt] = nc_round_bf4(nc_bf16x4(rv.xy) + ua);
    vb[cnt] = nc_round_bf4(nc_bf16x4(rv.zw) + ub);
    rr[d8] = uint4(nc_pack_bf4(va[cnt]), nc_pack_bf4(vb[cnt]));
    ss += dot(va[cnt], va[cnt]) + dot(vb[cnt], vb[cnt]);
    cnt++;
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(a.D) + a.eps);
  cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    yr[d8] = uint4(nc_pack_bf4(va[cnt] * rstd * nc_load_bf16x4(w + d8 * 8u)),
                   nc_pack_bf4(vb[cnt] * rstd * nc_load_bf16x4(w + d8 * 8u + 4u)));
    cnt++;
  }
}
// Single-pass register-cached 16B uint4 LayerNorm with weight + bias (for DSA indexer q_input_norm [3072]).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_layer_norm(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* b [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant NormArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float psum[8], pvar[8];
  const uint D8 = a.D >> 3;
  device const uint4* xr = reinterpret_cast<device const uint4*>(x + ulong(r) * a.x_stride);
  device uint4* yr = reinterpret_cast<device uint4*>(y + ulong(r) * a.y_stride);
  float4 va[4], vb[4];
  float s = 0.0f;
  uint cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const uint4 xv = xr[d8];
    va[cnt] = nc_bf16x4(xv.xy);
    vb[cnt] = nc_bf16x4(xv.zw);
    const float4 sm = va[cnt] + vb[cnt];
    s += (sm.x + sm.y) + (sm.z + sm.w);
    cnt++;
  }
  s = simd_sum(s);
  if (lane == 0u) psum[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (psum[0] + psum[1] + psum[2] + psum[3]) + (psum[4] + psum[5] + psum[6] + psum[7]);
  const float mean = tot / float(a.D);
  float v = 0.0f;
  for (uint i = 0; i < cnt; ++i) {
    const float4 da = va[i] - mean, db = vb[i] - mean;
    v += dot(da, da) + dot(db, db);
  }
  v = simd_sum(v);
  if (lane == 0u) pvar[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float vtot = (pvar[0] + pvar[1] + pvar[2] + pvar[3]) + (pvar[4] + pvar[5] + pvar[6] + pvar[7]);
  const float rstd = rsqrt(vtot / float(a.D) + a.eps);
  cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const float4 wa = nc_load_bf16x4(w + d8 * 8u), wb = nc_load_bf16x4(w + d8 * 8u + 4u);
    const float4 ba = nc_load_bf16x4(b + d8 * 8u), bb = nc_load_bf16x4(b + d8 * 8u + 4u);
    yr[d8] = uint4(nc_pack_bf4(fma((va[cnt] - mean) * rstd, wa, ba)),
                   nc_pack_bf4(fma((vb[cnt] - mean) * rstd, wb, bb)));
    cnt++;
  }
}
// Concat [e_n (D), h_n (D)] -> out (2*D) for MTP input projection.
kernel void nc_concat2(device const bfloat* a_in [[buffer(0)]],
                       device const bfloat* b_in [[buffer(1)]],
                       device bfloat* out [[buffer(2)]],
                       constant uint& D [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x, r = gid.y;
  if (d4 * 4 >= D) return;
  *(device uint2*)(out + ulong(r) * (2 * D) + d4 * 4) = *(device const uint2*)(a_in + ulong(r) * D + d4 * 4);
  *(device uint2*)(out + ulong(r) * (2 * D) + D + d4 * 4) = *(device const uint2*)(b_in + ulong(r) * D + d4 * 4);
}

// Barrierless 1-simdgroup (32 threads) Router Top-10 for 512 experts (ZERO barriers, ZERO TGSM!).
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_router_topk(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]],
    device float* topk_w [[buffer(3)]],
    constant RouteArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  device const float* lr = logits + ulong(r) * a.experts;
  float keys[16], scores[16];
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 16; ++j) {
    const uint id = lane + (j << 5);
    if (id < a.experts) {
      const float raw = lr[id];
      const float sc = nc_sigmoid(raw);
      float ky = (a.bias_on_logits ? raw : sc) + bias[id];
      if (isnan(ky)) ky = INFINITY;
      keys[j] = ky;
      scores[j] = sc;
    } else {
      keys[j] = -INFINITY;
      scores[j] = 0.0f;
    }
  }

  float picked_scores[16];
  uint picked_ids[16];
  for (uint k = 0; k < a.topk; ++k) {
    float bv = -INFINITY;
    uint bid = 0xFFFFFFFFu;
    float bsc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 16; ++j) {
      const float kv = keys[j];
      const uint id = lane + (j << 5);
      if (kv > bv || (kv == bv && id < bid)) {
        bv = kv; bid = id; bsc = scores[j];
      }
    }
    #pragma clang loop unroll(full)
    for (uint off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_xor(bv, off);
      const uint oid = simd_shuffle_xor(bid, off);
      const float osc = simd_shuffle_xor(bsc, off);
      if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; bsc = osc; }
    }
    if ((bid & 31u) == lane) keys[bid >> 5] = -INFINITY;
    if (lane == 0) {
      picked_ids[k] = bid;
      picked_scores[k] = bsc;
    }
  }
  if (lane == 0) {
    float sum = 0.0f;
    for (uint k = 0; k < a.topk; ++k) sum += picked_scores[k];
    const float inv = (sum > 0.0f ? (a.routed_scale / sum) : 0.0f);
    for (uint k = 0; k < a.topk; ++k) {
      topk_ids[ulong(r) * a.topk + k] = picked_ids[k];
      topk_w[ulong(r) * a.topk + k] = picked_scores[k] * inv;
    }
  }
}

// Greedy argmax over FP32 logits (V = 262144), lower id wins tie, NaN ignored.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_argmax_f32_part(
    device const float* logits [[buffer(0)]],
    device uint2* parts [[buffer(1)]],
    constant uint& V [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_val[8];
  threadgroup uint sg_id[8];
  const uint p = tg.x;
  const uint r = tg.y;
  const uint chunk = (V + 127u) / 128u;
  const uint lo = p * chunk;
  const uint hi = min(V, lo + chunk);
  device const float* row = logits + ulong(r) * V;
  float bv = -INFINITY;
  uint bid = 0xFFFFFFFFu;
  for (uint i = lo + t; i < hi; i += 256u) {
    const float v = row[i];
    if (v > bv || (v == bv && i < bid)) { bv = v; bid = i; }
  }
  for (uint off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(bv, off);
    const uint oid = simd_shuffle_down(bid, off);
    if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sg_val[sg] = bv; sg_id[sg] = bid; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float v = -INFINITY;
    uint id = 0xFFFFFFFFu;
    for (uint g = 0; g < 8u; ++g) {
      if (sg_val[g] > v || (sg_val[g] == v && sg_id[g] < id)) { v = sg_val[g]; id = sg_id[g]; }
    }
    parts[ulong(r) * 128u + p] = uint2(as_type<uint>(v), id);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_argmax_f32_join(
    device const uint2* parts [[buffer(0)]],
    device uint* out [[buffer(1)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_val[4];
  threadgroup uint sg_id[4];
  const uint2 pr = parts[ulong(r) * 128u + t];
  float bv = as_type<float>(pr.x);
  uint bid = pr.y;
  for (uint off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(bv, off);
    const uint oid = simd_shuffle_down(bid, off);
    if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sg_val[sg] = bv; sg_id[sg] = bid; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float v = -INFINITY;
    uint id = 0u;
    for (uint g = 0; g < 4u; ++g) {
      if (sg_val[g] > v || (sg_val[g] == v && sg_id[g] < id)) { v = sg_val[g]; id = sg_id[g]; }
    }
    out[r] = id;
  }
}

// Variable-N argmax join (e.g. N=2048 partials from fused nc_*_lmhead_argmax_r1 -> 1 token ID). Grid: (rows, 1, 1)
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_argmax_f32_join_n(
    device const uint2* parts [[buffer(0)]],
    device uint* out [[buffer(1)]],
    constant uint& num_parts [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_val[8];
  threadgroup uint sg_id[8];
  device const uint2* row = parts + ulong(r) * num_parts;
  float bv = -INFINITY;
  uint bid = 0xFFFFFFFFu;
  for (uint i = t; i < num_parts; i += 256u) {
    const uint2 pr = row[i];
    const float v = as_type<float>(pr.x);
    if (v > bv || (v == bv && pr.y < bid)) { bv = v; bid = pr.y; }
  }
  for (uint off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(bv, off);
    const uint oid = simd_shuffle_down(bid, off);
    if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; }
  }
  if (lane == 0u) { sg_val[sg] = bv; sg_id[sg] = bid; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float v = -INFINITY;
    uint id = 0u;
    for (uint g = 0; g < 8u; ++g) {
      if (sg_val[g] > v || (sg_val[g] == v && sg_id[g] < id)) { v = sg_val[g]; id = sg_id[g]; }
    }
    out[r] = id;
  }
}

// Fused MTP input prep: embed(ids) + rms_norm(e, norm_e) + rms_norm(h, norm_h) -> concat [e_n, h_n] in ONE.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_mtp_prep(
    device const uint* ids [[buffer(0)]],
    device const bfloat* tok_emb [[buffer(1)]],
    device const bfloat* h_in [[buffer(2)]],
    device const bfloat* norm_e [[buffer(3)]],
    device const bfloat* norm_h [[buffer(4)]],
    device bfloat* cat_out [[buffer(5)]],
    constant NormArgs& a [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float pe[8], ph[8];
  const uint D = a.D, D8 = D >> 3;
  const uint tok = ids[r];
  device const bfloat* e_row = tok_emb + ulong(tok) * D;
  device const uint4* h_row = reinterpret_cast<device const uint4*>(h_in + ulong(r) * D);
  float4 ea[4], eb[4], ha[4], hb[4];
  float sse = 0.0f, ssh = 0.0f;
  uint cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    ea[cnt] = nc_load_bf16x4(e_row + d8 * 8u);
    eb[cnt] = nc_load_bf16x4(e_row + d8 * 8u + 4u);
    const uint4 hv = h_row[d8];
    ha[cnt] = nc_bf16x4(hv.xy);
    hb[cnt] = nc_bf16x4(hv.zw);
    sse += dot(ea[cnt], ea[cnt]) + dot(eb[cnt], eb[cnt]);
    ssh += dot(ha[cnt], ha[cnt]) + dot(hb[cnt], hb[cnt]);
    cnt++;
  }
  sse = simd_sum(sse);
  ssh = simd_sum(ssh);
  if (lane == 0u) { pe[sg] = sse; ph[sg] = ssh; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tote = (pe[0] + pe[1] + pe[2] + pe[3]) + (pe[4] + pe[5] + pe[6] + pe[7]);
  const float toth = (ph[0] + ph[1] + ph[2] + ph[3]) + (ph[4] + ph[5] + ph[6] + ph[7]);
  const float rstde = rsqrt(tote / float(D) + a.eps);
  const float rstdh = rsqrt(toth / float(D) + a.eps);
  device uint4* dst = reinterpret_cast<device uint4*>(cat_out + ulong(r) * (2 * D));
  cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    dst[d8] = uint4(nc_pack_bf4(ea[cnt] * rstde * nc_load_bf16x4(norm_e + d8 * 8u)),
                    nc_pack_bf4(eb[cnt] * rstde * nc_load_bf16x4(norm_e + d8 * 8u + 4u)));
    dst[D8 + d8] = uint4(nc_pack_bf4(ha[cnt] * rstdh * nc_load_bf16x4(norm_h + d8 * 8u)),
                         nc_pack_bf4(hb[cnt] * rstdh * nc_load_bf16x4(norm_h + d8 * 8u + 4u)));
    cnt++;
  }
}

// 16B uint4 Fused dual RMSNorm on the same input (mtp_res -> x_mixer AND x_shortcut in ONE dispatch!).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_dual_rms_norm(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w1 [[buffer(1)]],
    device bfloat* y1 [[buffer(2)]],
    device const bfloat* w2 [[buffer(3)]],
    device bfloat* y2 [[buffer(4)]],
    constant NormArgs& a [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  const uint D8 = a.D >> 3;
  device const uint4* xr = reinterpret_cast<device const uint4*>(x + ulong(r) * a.x_stride);
  device uint4* yr1 = reinterpret_cast<device uint4*>(y1 + ulong(r) * a.y_stride);
  device uint4* yr2 = reinterpret_cast<device uint4*>(y2 + ulong(r) * a.y_stride);
  float4 va[4], vb[4];
  float ss = 0.0f;
  uint cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const uint4 xv = xr[d8];
    va[cnt] = nc_bf16x4(xv.xy);
    vb[cnt] = nc_bf16x4(xv.zw);
    ss += dot(va[cnt], va[cnt]) + dot(vb[cnt], vb[cnt]);
    cnt++;
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(a.D) + a.eps);
  cnt = 0;
  for (uint d8 = t; d8 < D8; d8 += 256u) {
    const float4 vsa = va[cnt] * rstd, vsb = vb[cnt] * rstd;
    yr1[d8] = uint4(nc_pack_bf4(vsa * nc_load_bf16x4(w1 + d8 * 8u)),
                    nc_pack_bf4(vsb * nc_load_bf16x4(w1 + d8 * 8u + 4u)));
    yr2[d8] = uint4(nc_pack_bf4(vsa * nc_load_bf16x4(w2 + d8 * 8u)),
                    nc_pack_bf4(vsb * nc_load_bf16x4(w2 + d8 * 8u + 4u)));
    cnt++;
  }
}

struct TopkPlanArgs {
  uint rows;
  uint experts;
  uint topk;
  uint I;
  uint L;
  float routed_scale;
  uint bias_on_logits;
  uint bucket_stride;
};

// Fused Router Top-K + 4-Bucket Concurrent Plan for decode/verify rows 2..16 (1 TG x 512 th = 16 SGs).
[[kernel, max_total_threads_per_threadgroup(512)]] void nc_router_topk_plan(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]],
    device float* topk_w [[buffer(3)]],
    device uint* slots [[buffer(4)]],
    device uint* nslots [[buffer(5)]],
    device uint* pairs [[buffer(6)]],
    device uint* where [[buffer(7)]],
    device uint4* tiles [[buffer(8)]],
    device uint* ind_args [[buffer(9)]],
    device uint4* tiles_b [[buffer(10)]],
    device uint* ind_p4 [[buffer(11)]],
    constant TopkPlanArgs& a [[buffer(12)]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint count[512], cursor[512];
  threadgroup uint start[512], part_n[16], part_s[16], part_t[16], part_b[16], sm_ids[256];
  atomic_store_explicit(&count[t], 0u, memory_order_relaxed);
  atomic_store_explicit(&cursor[t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < a.rows) {
    device const float* lr = logits + ulong(sg) * a.experts;
    float keys[16], scores[16];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 16; ++j) {
      const uint id = lane + (j << 5);
      if (id < a.experts) {
        const float raw = lr[id];
        const float sc = nc_sigmoid(raw);
        float ky = (a.bias_on_logits ? raw : sc) + bias[id];
        if (isnan(ky)) ky = INFINITY;
        keys[j] = ky; scores[j] = sc;
      } else { keys[j] = -INFINITY; scores[j] = 0.0f; }
    }
    float picked_scores[16];
    uint picked_ids[16];
    for (uint k = 0; k < a.topk; ++k) {
      float bv = -INFINITY; uint bid = 0xFFFFFFFFu; float bsc = 0.0f;
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 16; ++j) {
        const float kv = keys[j]; const uint id = lane + (j << 5);
        if (kv > bv || (kv == bv && id < bid)) { bv = kv; bid = id; bsc = scores[j]; }
      }
      for (uint off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint oid = simd_shuffle_xor(bid, off);
        const float osc = simd_shuffle_xor(bsc, off);
        if (ov > bv || (ov == bv && oid < bid)) { bv = ov; bid = oid; bsc = osc; }
      }
      if ((bid & 31u) == lane) keys[bid >> 5] = -INFINITY;
      if (lane == 0) { picked_ids[k] = bid; picked_scores[k] = bsc; }
    }
    if (lane == 0) {
      float sum = 0.0f;
      for (uint k = 0; k < a.topk; ++k) sum += picked_scores[k];
      const float inv = (sum > 0.0f ? (a.routed_scale / sum) : 0.0f);
      const uint base = sg * a.topk;
      for (uint k = 0; k < a.topk; ++k) {
        const uint eid = picked_ids[k];
        topk_ids[base + k] = eid;
        topk_w[base + k] = picked_scores[k] * inv;
        sm_ids[base + k] = eid;
        if (eid < a.experts) atomic_fetch_add_explicit(&count[eid], 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n = t < a.experts ? atomic_load_explicit(&count[t], memory_order_relaxed) : 0u;
  const uint nt_e = (n + 31u) >> 5;
  // Bit-packed 4-bucket prefix sum: b0(m=1..2):bits0..9, b1(m=3..4):10..18, b2(m=5..8):19..25, b3(m>=9):26..31.
  const uint b_inc = (n == 0u) ? 0u : ((n <= 2u) ? 1u : ((n <= 4u) ? (1u << 10) : ((n <= 8u) ? (1u << 19) : (1u << 26))));
  const uint before_n = simd_prefix_exclusive_sum(n);
  const uint before_s = simd_prefix_exclusive_sum(n > 0 ? 1u : 0u);
  const uint before_t = simd_prefix_exclusive_sum(nt_e);
  const uint before_b = simd_prefix_exclusive_sum(b_inc);
  if (lane == 31) {
    part_n[sg] = before_n + n;
    part_s[sg] = before_s + (n > 0 ? 1u : 0u);
    part_t[sg] = before_t + nt_e;
    part_b[sg] = before_b + b_inc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base_n = 0, base_s = 0, base_t = 0, base_b = 0;
  for (uint g = 0; g < 16u; ++g) {
    if (g < sg) { base_n += part_n[g]; base_s += part_s[g]; base_t += part_t[g]; base_b += part_b[g]; }
  }
  const uint s_off = base_n + before_n;
  if (t < a.experts) start[t] = s_off;
  if (t < a.experts && n > 0) {
    const uint sidx = base_s + before_s;
    slots[3 * sidx + 0] = t;
    slots[3 * sidx + 1] = s_off;
    slots[3 * sidx + 2] = n;
    const uint pre_b = base_b + before_b;
    const uint bi = (n <= 2u) ? 0u : ((n <= 4u) ? 1u : ((n <= 8u) ? 2u : 3u));
    const uint bpos = (bi == 0u) ? (pre_b & 0x3FFu)
                    : ((bi == 1u) ? ((pre_b >> 10) & 0x1FFu)
                    : ((bi == 2u) ? ((pre_b >> 19) & 0x7Fu) : ((pre_b >> 26) & 0x3Fu)));
    if (bpos < a.bucket_stride) tiles_b[bi * a.bucket_stride + bpos] = uint4(t, s_off, n, 0u);
    const uint t0 = base_t + before_t;
    for (uint ti = 0; ti < nt_e; ++ti) {
      const uint r0 = ti * 32u;
      tiles[t0 + ti] = uint4(t, s_off + r0, min(32u, n - r0), 0u);
    }
  }
  if (t == 511u) {
    uint total_s = 0, total_t = 0, total_b = 0;
    for (uint g = 0; g < 16u; ++g) { total_s += part_s[g]; total_t += part_t[g]; total_b += part_b[g]; }
    nslots[0] = total_s;
    nslots[1] = total_t;
    ind_args[0] = (a.I + 15u) / 16u; ind_args[1] = total_s; ind_args[2] = 1u; ind_args[3] = 0u;
    ind_args[4] = (a.L + 3u) / 4u;   ind_args[5] = total_s; ind_args[6] = 1u; ind_args[7] = 0u;
    ind_args[8] = (a.I + 63u) / 64u; ind_args[9] = total_t; ind_args[10] = 1u; ind_args[11] = 0u;
    ind_args[12] = (a.L + 63u) / 64u; ind_args[13] = total_t; ind_args[14] = 1u; ind_args[15] = 0u;
    const uint nb0 = min(total_b & 0x3FFu, a.bucket_stride);
    const uint nb1 = min((total_b >> 10) & 0x1FFu, a.bucket_stride);
    const uint nb2 = min((total_b >> 19) & 0x7Fu, a.bucket_stride);
    const uint nb3 = min((total_b >> 26) & 0x3Fu, a.bucket_stride);
    ind_p4[0] = (a.I + 15u) / 16u; ind_p4[1] = nb0; ind_p4[2] = 1u; ind_p4[3] = 0u;
    ind_p4[4] = (a.I + 15u) / 16u; ind_p4[5] = nb1; ind_p4[6] = 1u; ind_p4[7] = 0u;
    ind_p4[8] = (a.I + 31u) / 32u; ind_p4[9] = nb2; ind_p4[10] = 1u; ind_p4[11] = 0u;
    ind_p4[12] = (a.I + 31u) / 32u; ind_p4[13] = nb3; ind_p4[14] = 1u; ind_p4[15] = 0u;
    ind_p4[28] = (a.L + 1u) / 2u;   ind_p4[29] = nb0; ind_p4[30] = 1u; ind_p4[31] = 0u;
    ind_p4[32] = (a.L + 3u) / 4u;   ind_p4[33] = nb1; ind_p4[34] = 1u; ind_p4[35] = 0u;
    ind_p4[36] = (a.L + 3u) / 4u;   ind_p4[37] = nb2;   ind_p4[38] = 1u; ind_p4[39] = 0u;
    ind_p4[40] = (a.L + 31u) / 32u; ind_p4[41] = nb3; ind_p4[42] = 1u; ind_p4[43] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint total_p = a.rows * a.topk;
  if (t < total_p) {
    const uint e = sm_ids[t];
    uint pos = 0xFFFFFFFFu;
    if (e < a.experts) {
      pos = start[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
      pairs[pos] = t;
    }
    where[t] = pos;
  }
}
