// Muse Glimmer 1.5 elementwise, norm, embedding, QK-norm/RoPE/KV-write, and softcap+argmax kernels.
#include "mg_common.h"

// 1. Gather embed_tokens[ids[r]] + weightless RMSNorm (register-cached) -> h[r, :] (1 TG of 256 threads per row).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_embed_rms_norm(
    device const uint* ids [[buffer(0)]],
    device const uchar* embed [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant NormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  const uint tok = ids[r];
  const uint D4 = a.D >> 2;
  device const uchar* src = embed + ulong(tok) * a.D * 2u;
  device uint2* dst = reinterpret_cast<device uint2*>(out + ulong(r) * a.y_stride);
  float ss = 0.0f;
  if (D4 <= 1792u) {
    float4 xv[7];
    uint cnt = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 v = mg_load_unaligned_bf16x4(src + ulong(d4) * 8u);
      xv[cnt++] = v;
      ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float rstd = rsqrt(tot / float(a.D) + a.eps);
    uint idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) dst[d4] = mg_pack_bf4(xv[idx++] * rstd);
    return;
  }
  for (uint d4 = t; d4 < D4; d4 += 256u) {
    const float4 v = mg_load_unaligned_bf16x4(src + ulong(d4) * 8u);
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(a.D) + a.eps);
  for (uint d4 = t; d4 < D4; d4 += 256u) {
    const float4 v = mg_load_unaligned_bf16x4(src + ulong(d4) * 8u);
    dst[d4] = mg_pack_bf4(v * rstd);
  }
}

// 2. Gemma sandwich RMSNorm (register-cached, single DRAM read for D <= 7168): y = bf16(rms_norm(x, eps) * (1.0 + w)).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_rms_norm_gemma(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant NormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  const uint D4 = a.D >> 2;
  device const uint2* xr = reinterpret_cast<device const uint2*>(x + ulong(r) * a.x_stride);
  device uint2* yr = reinterpret_cast<device uint2*>(y + ulong(r) * a.y_stride);
  float ss = 0.0f;
  if (D4 <= 1792u) {
    float4 xv[7];
    uint cnt = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 v = mg_bf16x4(xr[d4]);
      xv[cnt++] = v;
      ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float rstd = rsqrt(tot / float(a.D) + a.eps);
    uint idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 wv = mg_load_bf16x4(w + (d4 << 2));
      yr[d4] = mg_pack_bf4(xv[idx++] * rstd * (1.0f + wv));
    }
    return;
  }
  for (uint d4 = t; d4 < D4; d4 += 256u) {
    const float4 v = mg_bf16x4(xr[d4]);
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(a.D) + a.eps);
  for (uint d4 = t; d4 < D4; d4 += 256u) {
    const float4 v = mg_bf16x4(xr[d4]);
    const float4 wv = mg_load_bf16x4(w + (d4 << 2));
    yr[d4] = mg_pack_bf4(v * rstd * (1.0f + wv));
  }
}

struct FusedNormArgs {
  uint D;
  uint rows;
  uint x_stride;
  uint y_stride;
  float post_eps;
  float pre_eps;
  uint ntaps;
  uint tap_idx; // 0xffffffff = no tap
  uint pre_is_gemma; // 1 = Gemma (1+w), 0 = plain (w)
};

// 3b. Fused Gemma post-norm + residual add + optional DFlash-2 tap + next pre-norm (register-cached).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_post_norm_add_pre_norm(
    device bfloat* res [[buffer(0)]],
    device const bfloat* upd [[buffer(1)]],
    device const bfloat* w_post [[buffer(2)]],
    device const bfloat* w_pre [[buffer(3)]],
    device bfloat* x_out [[buffer(4)]],
    device bfloat* taps [[buffer(5)]],
    constant FusedNormArgs& a [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part_u[8];
  threadgroup float part_h[8];
  if (r >= a.rows) return;
  const uint D4 = a.D >> 2;
  device uint2* rr = reinterpret_cast<device uint2*>(res + ulong(r) * a.y_stride);
  device const uint2* ur = reinterpret_cast<device const uint2*>(upd + ulong(r) * a.x_stride);
  device uint2* xo = reinterpret_cast<device uint2*>(x_out + ulong(r) * a.y_stride);
  const bool do_tap = (a.tap_idx != 0xffffffffu);
  device uint2* td = do_tap
      ? reinterpret_cast<device uint2*>(taps + (ulong(r) * a.ntaps + a.tap_idx) * a.D)
      : nullptr;

  float ss_u = 0.0f;
  float4 uv[7];
  if (D4 <= 1792u) {
    uint cnt = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 u = mg_bf16x4(ur[d4]);
      uv[cnt++] = u;
      ss_u += dot(u, u);
    }
  } else {
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 u = mg_bf16x4(ur[d4]);
      ss_u += dot(u, u);
    }
  }
  ss_u = simd_sum(ss_u);
  if (lane == 0u) part_u[sg] = ss_u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot_u = (part_u[0] + part_u[1] + part_u[2] + part_u[3]) + (part_u[4] + part_u[5] + part_u[6] + part_u[7]);
  const float rstd_u = rsqrt(tot_u / float(a.D) + a.post_eps);

  float ss_h = 0.0f;
  float4 hv[7];
  if (D4 <= 1792u) {
    uint idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 u = uv[idx];
      const float4 wv = mg_load_bf16x4(w_post + (d4 << 2));
      const float4 normed_bf = float4(
          float(bfloat(u.x * rstd_u * (1.0f + wv.x))),
          float(bfloat(u.y * rstd_u * (1.0f + wv.y))),
          float(bfloat(u.z * rstd_u * (1.0f + wv.z))),
          float(bfloat(u.w * rstd_u * (1.0f + wv.w))));
      const float4 rv = mg_bf16x4(rr[d4]);
      const uint2 h_packed = mg_pack_bf4(rv + normed_bf);
      rr[d4] = h_packed;
      if (do_tap) td[d4] = h_packed;
      const float4 h_bf = mg_bf16x4(h_packed);
      hv[idx++] = h_bf;
      ss_h += dot(h_bf, h_bf);
    }
  } else {
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 u = mg_bf16x4(ur[d4]);
      const float4 wv = mg_load_bf16x4(w_post + (d4 << 2));
      const float4 normed_bf = float4(
          float(bfloat(u.x * rstd_u * (1.0f + wv.x))),
          float(bfloat(u.y * rstd_u * (1.0f + wv.y))),
          float(bfloat(u.z * rstd_u * (1.0f + wv.z))),
          float(bfloat(u.w * rstd_u * (1.0f + wv.w))));
      const float4 rv = mg_bf16x4(rr[d4]);
      const uint2 h_packed = mg_pack_bf4(rv + normed_bf);
      rr[d4] = h_packed;
      if (do_tap) td[d4] = h_packed;
      const float4 h_bf = mg_bf16x4(h_packed);
      ss_h += dot(h_bf, h_bf);
    }
  }
  ss_h = simd_sum(ss_h);
  if (lane == 0u) part_h[sg] = ss_h;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot_h = (part_h[0] + part_h[1] + part_h[2] + part_h[3]) + (part_h[4] + part_h[5] + part_h[6] + part_h[7]);
  const float rstd_h = rsqrt(tot_h / float(a.D) + a.pre_eps);

  if (D4 <= 1792u) {
    uint idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 wv = mg_load_bf16x4(w_pre + (d4 << 2));
      const float4 scale = a.pre_is_gemma ? (1.0f + wv) : wv;
      xo[d4] = mg_pack_bf4(hv[idx++] * rstd_h * scale);
    }
  } else {
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 h_bf = mg_bf16x4(rr[d4]);
      const float4 wv = mg_load_bf16x4(w_pre + (d4 << 2));
      const float4 scale = a.pre_is_gemma ? (1.0f + wv) : wv;
      xo[d4] = mg_pack_bf4(h_bf * rstd_h * scale);
    }
  }
}

// 3. Fused Gemma post-norm + residual add: res += bf16(rms_norm(upd, post_eps) * (1.0 + w)).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_post_norm_add(
    device bfloat* res [[buffer(0)]],
    device const bfloat* upd [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    constant NormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  const uint D4 = a.D >> 2;
  device uint2* rr = reinterpret_cast<device uint2*>(res + ulong(r) * a.y_stride);
  device const uint2* ur = reinterpret_cast<device const uint2*>(upd + ulong(r) * a.x_stride);
  float ss = 0.0f;
  for (uint d4 = t; d4 < D4; d4 += 256u) {
    const float4 v = mg_bf16x4(ur[d4]);
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(a.D) + a.eps);
  for (uint d4 = t; d4 < D4; d4 += 256u) {
    const float4 u = mg_bf16x4(ur[d4]);
    const float4 wv = mg_load_bf16x4(w + (d4 << 2));
    const float4 normed_bf = float4(
        float(bfloat(u.x * rstd * (1.0f + wv.x))),
        float(bfloat(u.y * rstd * (1.0f + wv.y))),
        float(bfloat(u.z * rstd * (1.0f + wv.z))),
        float(bfloat(u.w * rstd * (1.0f + wv.w))));
    const float4 rv = mg_bf16x4(rr[d4]);
    rr[d4] = mg_pack_bf4(rv + normed_bf);
  }
}

// 4. Plain RMSNorm (register-cached, no +1 offset, used for final model.language_model.norm.weight & drafter).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_rms_norm_plain(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant NormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows) return;
  const uint D4 = a.D >> 2;
  device const uint2* xr = reinterpret_cast<device const uint2*>(x + ulong(r) * a.x_stride);
  device uint2* yr = reinterpret_cast<device uint2*>(y + ulong(r) * a.y_stride);
  float ss = 0.0f;
  if (D4 <= 1792u) {
    float4 xv[7];
    uint cnt = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 v = mg_bf16x4(xr[d4]);
      xv[cnt++] = v;
      ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float rstd = rsqrt(tot / float(a.D) + a.eps);
    uint idx = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 wv = mg_load_bf16x4(w + (d4 << 2));
      yr[d4] = mg_pack_bf4(xv[idx++] * rstd * wv);
    }
    return;
  }
  for (uint d4 = t; d4 < D4; d4 += 256u) {
    const float4 v = mg_bf16x4(xr[d4]);
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(a.D) + a.eps);
  for (uint d4 = t; d4 < D4; d4 += 256u) {
    const float4 v = mg_bf16x4(xr[d4]);
    const float4 wv = mg_load_bf16x4(w + (d4 << 2));
    yr[d4] = mg_pack_bf4(v * rstd * wv);
  }
}

// 5. Fused QK-norm (weightless FP32) + qk_scale on Q + NeoX RoPE (when theta > 0) + KV cache store.
[[kernel, max_total_threads_per_threadgroup(64)]] void mg_qk_norm_rope_kv(
    device bfloat* q [[buffer(0)]],
    device const bfloat* k_in [[buffer(1)]],
    device const bfloat* v_in [[buffer(2)]],
    device bfloat* k_cache [[buffer(3)]],
    device bfloat* v_cache [[buffer(4)]],
    device const RowMeta* mrows [[buffer(5)]],
    constant QkRopeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2];
  const uint h = tg.x;
  const uint r = tg.y;
  if (r >= a.rows || h >= a.n_heads + a.n_kv) return;
  const uint half_d = a.head_dim >> 1; // 64
  if (tid >= half_d) return;

  const RowMeta meta = mrows[r];
  const bool is_q = (h < a.n_heads);

  float x0, x1;
  if (is_q) {
    device bfloat* qh = q + (ulong(r) * a.n_heads + h) * a.head_dim;
    x0 = float(qh[tid]);
    x1 = float(qh[tid + half_d]);
  } else {
    const uint kvh = h - a.n_heads;
    device const bfloat* kh = k_in + (ulong(r) * a.n_kv + kvh) * a.head_dim;
    x0 = float(kh[tid]);
    x1 = float(kh[tid + half_d]);
  }

  float ss = x0 * x0 + x1 * x1;
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = rsqrt((part[0] + part[1]) / float(a.head_dim) + a.eps);

  const float scale = is_q ? (rstd * a.qk_scale) : rstd;
  float y0 = float(bfloat(x0 * scale));
  float y1 = float(bfloat(x1 * scale));

  if (a.theta > 0.0f) {
    const float inv_freq = exp2((-float(2u * tid) / float(a.head_dim)) * log2(a.theta));
    const float ang = float(meta.pos) * inv_freq;
    const float c = precise::cos(ang);
    const float s = precise::sin(ang);
    const float ry0 = y0 * c - y1 * s;
    const float ry1 = y1 * c + y0 * s;
    y0 = ry0;
    y1 = ry1;
  }

  if (is_q) {
    device bfloat* qh = q + (ulong(r) * a.n_heads + h) * a.head_dim;
    qh[tid] = bfloat(y0);
    qh[tid + half_d] = bfloat(y1);
  } else {
    const uint kvh = h - a.n_heads;
    const uint cache_pos = (a.ring_mask != 0u) ? (meta.pos & a.ring_mask) : meta.pos;
    // Cache layout: [slot, kv_stride_slot, n_kv, head_dim]
    const ulong dst_off = ((ulong(meta.slot) * a.kv_stride_slot + cache_pos) * a.n_kv + kvh) * a.head_dim;
    k_cache[dst_off + tid] = bfloat(y0);
    k_cache[dst_off + tid + half_d] = bfloat(y1);
    device const bfloat* vh = v_in + (ulong(r) * a.n_kv + kvh) * a.head_dim;
    v_cache[dst_off + tid] = vh[tid];
    v_cache[dst_off + tid + half_d] = vh[tid + half_d];
  }
}

// 6. Elementwise sigmoid(gate) * attn -> attn (in-place, 4 bf16/thread).
[[kernel]] void mg_sigmoid_mul(
    device const bfloat* gate [[buffer(0)]],
    device bfloat* attn [[buffer(1)]],
    constant uint& count4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= count4) return;
  device const uint2* g = reinterpret_cast<device const uint2*>(gate);
  device uint2* a = reinterpret_cast<device uint2*>(attn);
  const float4 gv = mg_bf16x4(g[gid]);
  const float4 av = mg_bf16x4(a[gid]);
  const float4 out = float4(
      mg_sigmoid(gv.x) * av.x,
      mg_sigmoid(gv.y) * av.y,
      mg_sigmoid(gv.z) * av.z,
      mg_sigmoid(gv.w) * av.w);
  a[gid] = mg_pack_bf4(out);
}

// 7. Elementwise silu(gate) * up -> act (4 bf16/thread).
[[kernel]] void mg_swiglu(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* act [[buffer(2)]],
    constant uint& count4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= count4) return;
  device const uint2* g = reinterpret_cast<device const uint2*>(gate);
  device const uint2* u = reinterpret_cast<device const uint2*>(up);
  device uint2* o = reinterpret_cast<device uint2*>(act);
  const float4 gv = mg_bf16x4(g[gid]);
  const float4 uv = mg_bf16x4(u[gid]);
  const float4 out = float4(
      mg_silu(gv.x) * uv.x,
      mg_silu(gv.y) * uv.y,
      mg_silu(gv.z) * uv.z,
      mg_silu(gv.w) * uv.w);
  o[gid] = mg_pack_bf4(out);
}

// 8. Final logits scaling + tanh softcapping + exact argmax per row; Grid: (rows, 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_softcap_argmax(
    device float* logits [[buffer(0)]],
    device uint* tokens [[buffer(1)]],
    constant SoftcapArgs& a [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_val[8];
  threadgroup uint sg_idx[8];
  if (r >= a.rows) return;
  device float* row = logits + ulong(r) * a.vocab;

  float bv = -INFINITY;
  uint bi = 0u;
  const bool do_cap = (a.softcap > 0.0f);
  const float inv_cap = do_cap ? (1.0f / a.softcap) : 0.0f;

  if ((a.vocab & 3u) == 0u) {
    const uint vocab4 = a.vocab >> 2;
    device float4* row4 = reinterpret_cast<device float4*>(row);
    for (uint v4 = tid; v4 < vocab4; v4 += 256u) {
      float4 val = row4[v4] * a.out_mult;
      if (do_cap) {
        val = float4(
            a.softcap * precise::tanh(clamp(val.x * inv_cap, -15.0f, 15.0f)),
            a.softcap * precise::tanh(clamp(val.y * inv_cap, -15.0f, 15.0f)),
            a.softcap * precise::tanh(clamp(val.z * inv_cap, -15.0f, 15.0f)),
            a.softcap * precise::tanh(clamp(val.w * inv_cap, -15.0f, 15.0f)));
      }
      row4[v4] = val;
      const uint base_v = v4 << 2;
      if (val.x > bv || (val.x == bv && base_v < bi)) { bv = val.x; bi = base_v; }
      if (val.y > bv || (val.y == bv && (base_v + 1u) < bi)) { bv = val.y; bi = base_v + 1u; }
      if (val.z > bv || (val.z == bv && (base_v + 2u) < bi)) { bv = val.z; bi = base_v + 2u; }
      if (val.w > bv || (val.w == bv && (base_v + 3u) < bi)) { bv = val.w; bi = base_v + 3u; }
    }
  } else {
    for (uint v = tid; v < a.vocab; v += 256u) {
      float val = row[v] * a.out_mult;
      if (do_cap) val = a.softcap * precise::tanh(clamp(val * inv_cap, -15.0f, 15.0f));
      row[v] = val;
      if (val > bv || (val == bv && v < bi)) {
        bv = val;
        bi = v;
      }
    }
  }
  #pragma clang loop unroll(full)
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_xor(bv, off);
    const uint oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0u) {
    sg_val[sg] = bv;
    sg_idx[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fv = sg_val[0];
    uint fi = sg_idx[0];
    for (uint s = 1u; s < 8u; ++s) {
      if (sg_val[s] > fv || (sg_val[s] == fv && sg_idx[s] < fi)) {
        fv = sg_val[s];
        fi = sg_idx[s];
      }
    }
    tokens[r] = fi;
  }
}
