// Muse Glimmer 1.5 elementwise, norm, embedding, QK-norm/RoPE/KV-write, and softcap+argmax kernels.
#include "mg_common.h"

// 1. Gather embed_tokens[ids[r]] + weightless RMSNorm -> h[r, :] (1 TG of 256 threads per row).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_embed_rms_norm(
    device const uint* ids [[buffer(0)]],
    device const bfloat* embed [[buffer(1)]],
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
  device const uint2* src = reinterpret_cast<device const uint2*>(embed + ulong(tok) * a.D);
  device uint2* dst = reinterpret_cast<device uint2*>(out + ulong(r) * a.y_stride);
  float ss = 0.0f;
  for (uint d4 = t; d4 < D4; d4 += 256u) {
    const float4 v = mg_bf16x4(src[d4]);
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = rsqrt(tot / float(a.D) + a.eps);
  for (uint d4 = t; d4 < D4; d4 += 256u) {
    const float4 v = mg_bf16x4(src[d4]);
    dst[d4] = mg_pack_bf4(v * rstd);
  }
}

// 2. Gemma sandwich RMSNorm: y = bf16(rms_norm(x, eps) * (1.0 + w)).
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

// 4. Plain RMSNorm (no +1 offset, used for final model.language_model.norm.weight).
// Copies the last `rows` rows starting at row_offset = x_stride_rows (via buffer offset on x).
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

// 5. Fused QK-norm (weightless FP32) + qk_scale on Q + NeoX half-split RoPE (when theta > 0) + KV cache store.
// Grid: (n_heads + n_kv, rows, 1), TG: (64, 1, 1) — each thread owns pair (i, i + head_dim/2) for head_dim=128.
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
    const float inv_freq = precise::pow(a.theta, -float(2u * tid) / float(a.head_dim));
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

// 8. Final logits scaling + tanh softcapping + exact argmax per row.
// Grid: (rows, 1, 1), TG: (256, 1, 1).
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

  for (uint v = tid; v < a.vocab; v += 256u) {
    float val = row[v] * a.out_mult;
    if (do_cap) val = a.softcap * precise::tanh(val * inv_cap);
    row[v] = val;
    if (val > bv || (val == bv && v < bi)) {
      bv = val;
      bi = v;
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
