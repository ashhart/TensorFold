//! Direct zero-copy 2D prefill conv and fused static KV conv+prep.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint PFC_D = 128u, PFC_REL = 16u, PFC_KV_W = 1024u;

struct PfcDirectConvArgs { uint rows, channels, boundary, pad; };
struct PfcCommitHistArgs { uint rows, width, pairs, pad; };
struct PfcStage2dArgs { uint rows, width, pairs, pad; };
struct PfcStaticKvPrepArgs {
  uint rows, heads, kv_heads, ring;
  uint global, write_rel, p0, persist_lo;
  uint swa_stride, use_swa, pad0, pad1;
  float qk_clip, rel_clip, floor_pos, alpha, eps, pad2;
};

inline float pfc_warp_sum(float v) {
  for (uint o = 16u; o; o >>= 1u) v += simd_shuffle_xor(v, ushort(o));
  return v;
}

inline float pfc_clip(float ss, float threshold) {
  return fmin(threshold / (precise::sqrt(ss) + 1e-6f), 1.0f);
}

inline float pfc_tau(uint pos, uint global, float floor_pos, float alpha) {
  return (global & 1u) ? 1.0f + alpha * precise::log(max(float(pos + 1u) / floor_pos, 1.0f)) : 1.0f;
}

inline bfloat pfc_tap(const device bfloat* hist, const device bfloat* raw, uint idx, uint channels, uint c) {
  return idx < 3u ? hist[size_t(idx) * channels + c] : raw[size_t(idx - 3u) * channels + c];
}

inline bfloat4 pfc_tap4(const device bfloat* hist, const device bfloat* raw, uint idx, uint channels, uint c0) {
  const device bfloat* src = idx < 3u ? (hist + size_t(idx) * channels + c0) : (raw + size_t(idx - 3u) * channels + c0);
  return *reinterpret_cast<const device bfloat4*>(src);
}

// Direct zero-copy 2D static conv + mlp_partial: vectorized 4-ch x pad-row sliding window (0 B TG, 0-ULP).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_conv_direct_mlp_partial(
    const device bfloat* hist [[buffer(0)]], const device bfloat* raw [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]], const device float* partial [[buffer(3)]],
    device bfloat* p_out [[buffer(4)]], constant PfcDirectConvArgs& a [[buffer(5)]],
    uint2 at [[thread_position_in_grid]]) {
  if (a.pad != 0u) {
    const uint c0 = at.x * 4u, r0 = at.y * a.pad;
    if (c0 >= a.channels || r0 >= a.rows) return;
    float4 w0, w1, w2, w3;
    for (uint j = 0u; j < 4u; ++j) {
      const bfloat4 wc = *reinterpret_cast<const device bfloat4*>(weight + (c0 + j) * 4u);
      w0[j] = float(wc[0]); w1[j] = float(wc[1]); w2[j] = float(wc[2]); w3[j] = float(wc[3]);
    }
    bfloat4 t0 = pfc_tap4(hist, raw, r0 + 0u, a.channels, c0);
    bfloat4 t1 = pfc_tap4(hist, raw, r0 + 1u, a.channels, c0);
    bfloat4 t2 = pfc_tap4(hist, raw, r0 + 2u, a.channels, c0);
    const uint r_end = min(r0 + a.pad, a.rows);
    const float s5 = precise::sqrt(5.0f);
    for (uint r = r0; r < r_end; ++r) {
      const size_t idx = size_t(r) * a.channels + c0;
      const bfloat4 t3 = *reinterpret_cast<const device bfloat4*>(raw + idx);
      const float4 pv = *reinterpret_cast<const device float4*>(partial + idx);
      bfloat4 o;
      for (uint j = 0u; j < 4u; ++j) {
        float sum = float(t3[j]);
        sum += w0[j] * float(t0[j]);
        sum += w1[j] * float(t1[j]);
        sum += w2[j] * float(t2[j]);
        sum += w3[j] * float(t3[j]);
        o[j] = bfloat(pv[j] + float(bfloat(precise::divide(sum, s5))));
      }
      *reinterpret_cast<device bfloat4*>(p_out + idx) = o;
      t0 = t1; t1 = t2; t2 = t3;
    }
    return;
  }
  const uint c = at.x, r = at.y;
  if (c >= a.channels || r >= a.rows) return;
  const bfloat t0 = pfc_tap(hist, raw, r + 0u, a.channels, c);
  const bfloat t1 = pfc_tap(hist, raw, r + 1u, a.channels, c);
  const bfloat t2 = pfc_tap(hist, raw, r + 2u, a.channels, c);
  const bfloat t3 = raw[size_t(r) * a.channels + c];
  float sum = float(t3);
  sum += float(weight[c * 4u + 0u]) * float(t0);
  sum += float(weight[c * 4u + 1u]) * float(t1);
  sum += float(weight[c * 4u + 2u]) * float(t2);
  sum += float(weight[c * 4u + 3u]) * float(t3);
  const bfloat conv_bf = bfloat(precise::divide(sum, precise::sqrt(5.0f)));
  const size_t idx = size_t(r) * a.channels + c;
  p_out[idx] = bfloat(partial[idx] + float(conv_bf));
}

// Direct zero-copy 2D static conv + attention_partial over (channels, rows): eliminates serial stageConv.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_conv_direct_attn_partial(
    const device bfloat* hist [[buffer(0)]], const device bfloat* raw [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]], const device bfloat* p_in [[buffer(3)]],
    device bfloat* blocks [[buffer(4)]], device float* partial [[buffer(5)]],
    constant PfcDirectConvArgs& a [[buffer(6)]], uint2 at [[thread_position_in_grid]]) {
  const uint c = at.x, r = at.y;
  if (c >= a.channels || r >= a.rows) return;
  const bfloat t0 = pfc_tap(hist, raw, r + 0u, a.channels, c);
  const bfloat t1 = pfc_tap(hist, raw, r + 1u, a.channels, c);
  const bfloat t2 = pfc_tap(hist, raw, r + 2u, a.channels, c);
  const bfloat t3 = raw[size_t(r) * a.channels + c];
  float sum = float(t3);
  sum += float(weight[c * 4u + 0u]) * float(t0);
  sum += float(weight[c * 4u + 1u]) * float(t1);
  sum += float(weight[c * 4u + 2u]) * float(t2);
  sum += float(weight[c * 4u + 3u]) * float(t3);
  const bfloat conv_bf = bfloat(precise::divide(sum, precise::sqrt(5.0f)));
  const size_t idx = size_t(r) * a.channels + c;
  const bfloat pv = p_in[idx];
  partial[idx] = (a.boundary != 0u) ? float(conv_bf) : (float(pv) + float(conv_bf));
  if (a.boundary != 0u) blocks[(size_t(r) * 4u + size_t(a.boundary - 1u)) * a.channels + c] = pv;
}

// Commit last 3 raw rows into hist after direct conv finishes (runs for rows >= 3 after a barrier).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_commit_conv_hist(
    device bfloat* hist0 [[buffer(0)]], const device bfloat* raw0 [[buffer(1)]],
    device bfloat* hist1 [[buffer(2)]], const device bfloat* raw1 [[buffer(3)]],
    constant PfcCommitHistArgs& a [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
  const uint per = 3u * a.width;
  if (tid >= a.pairs * per) return;
  const uint p = tid / per;
  const uint rem = tid - p * per;
  const uint row = rem / a.width;
  const uint c = rem - row * a.width;
  device bfloat* hist = (p == 0u) ? hist0 : hist1;
  const device bfloat* raw = (p == 0u) ? raw0 : raw1;
  hist[size_t(row) * a.width + c] = raw[size_t(a.rows - 3u + row) * a.width + c];
}

// 2D parallel stage_conv over (pairs * width, rows + 3) for global dynamic conv (saturates all GPU cores).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_stage_conv_2d(
    const device bfloat* hist0 [[buffer(0)]], const device bfloat* raw0 [[buffer(1)]],
    device bfloat* staged0 [[buffer(2)]], const device bfloat* hist1 [[buffer(3)]],
    const device bfloat* raw1 [[buffer(4)]], device bfloat* staged1 [[buffer(5)]],
    constant PfcStage2dArgs& a [[buffer(6)]], uint2 at [[thread_position_in_grid]]) {
  const uint total_x = a.pairs * a.width;
  const uint total_r = a.rows + 3u;
  if (at.x >= total_x || at.y >= total_r) return;
  const uint p = at.x / a.width;
  const uint c = at.x - p * a.width;
  const device bfloat* hist = (p == 0u) ? hist0 : hist1;
  const device bfloat* raw = (p == 0u) ? raw0 : raw1;
  device bfloat* staged = (p == 0u) ? staged0 : staged1;
  staged[size_t(at.y) * a.width + c] =
      at.y < 3u ? hist[size_t(at.y) * a.width + c] : raw[size_t(at.y - 3u) * a.width + c];
}

// Fused 2D direct static KV conv + L2-clip/RMSNorm + KV write (with optional SWA skip) + Q/rel prep.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_conv_direct_static_kv_prep(
    const device bfloat* k_hist [[buffer(0)]], const device bfloat* v_hist [[buffer(1)]],
    const device bfloat* k_raw [[buffer(2)]], const device bfloat* v_raw [[buffer(3)]],
    const device bfloat* k_weight [[buffer(4)]], const device bfloat* v_weight [[buffer(5)]],
    const device bfloat* q_raw [[buffer(6)]], const device bfloat* rel_raw [[buffer(7)]],
    const device bfloat* q_scale [[buffer(8)]], const device bfloat* rel_scale [[buffer(9)]],
    const device int* rpos [[buffer(10)]], device bfloat* q_out [[buffer(11)]],
    device bfloat* rel_out [[buffer(12)]], device bfloat* kc [[buffer(13)]],
    device bfloat* vc [[buffer(14)]], device bfloat* swa_k [[buffer(15)]],
    device bfloat* swa_v [[buffer(16)]], constant PfcStaticKvPrepArgs& a [[buffer(17)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, unit = tg.y;
  if (row >= a.rows || unit >= a.heads + 2u * a.kv_heads) return;
  const uint pos = uint(rpos[row]);
  const bool is_global = (a.global & 1u) != 0u;
  if (unit < a.heads) {
    const float tau = pfc_tau(pos, a.global, a.floor_pos, a.alpha);
    const size_t rh = size_t(row) * a.heads + unit;
    float x[4];
    for (uint i = 0u; i < 4u; ++i)
      x[i] = float(q_raw[rh * PFC_D + lane * 4u + i]) * float(q_scale[size_t(unit) * PFC_D + lane * 4u + i]);
    const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
    const float f = pfc_clip(pfc_warp_sum(ss), a.qk_clip);
    for (uint i = 0u; i < 4u; ++i) {
      x[i] *= f;
      const bfloat once = bfloat(x[i]);
      q_out[rh * PFC_D + lane * 4u + i] = is_global ? bfloat(float(once) * tau) : once;
    }
    if (a.write_rel != 0u) {
      const float r = lane < PFC_REL ? float(rel_raw[rh * PFC_REL + lane]) * float(rel_scale[size_t(unit) * PFC_REL + lane]) : 0.0f;
      const float rf = pfc_clip(pfc_warp_sum(r * r), a.rel_clip);
      if (lane < PFC_REL) {
        const bfloat once = bfloat(r * rf);
        rel_out[rh * PFC_REL + lane] = is_global ? bfloat(float(once) * tau) : once;
      }
    }
    return;
  }
  const bool key = unit < a.heads + a.kv_heads;
  const uint h = key ? (unit - a.heads) : (unit - a.heads - a.kv_heads);
  const device bfloat* hist = key ? k_hist : v_hist;
  const device bfloat* raw = key ? k_raw : v_raw;
  const device bfloat* weight = key ? k_weight : v_weight;
  const uint c0 = h * PFC_D + lane * 4u;
  const float norm = precise::sqrt(5.0f);
  float x[4];
  for (uint i = 0u; i < 4u; ++i) {
    const uint c = c0 + i;
    const bfloat t0 = pfc_tap(hist, raw, row + 0u, PFC_KV_W, c);
    const bfloat t1 = pfc_tap(hist, raw, row + 1u, PFC_KV_W, c);
    const bfloat t2 = pfc_tap(hist, raw, row + 2u, PFC_KV_W, c);
    const bfloat t3 = raw[size_t(row) * PFC_KV_W + c];
    float sum = float(t3);
    sum += float(weight[size_t(c) * 4u + 0u]) * float(t0);
    sum += float(weight[size_t(c) * 4u + 1u]) * float(t1);
    sum += float(weight[size_t(c) * 4u + 2u]) * float(t2);
    sum += float(weight[size_t(c) * 4u + 3u]) * float(t3);
    x[i] = float(bfloat(precise::divide(sum, norm)));
  }
  const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
  const float sum_ss = pfc_warp_sum(ss);
  const float sc = key ? pfc_clip(sum_ss, a.qk_clip) : precise::rsqrt(sum_ss / float(PFC_D) + a.eps);
  const bool to_swa = (a.use_swa != 0u) && (pos >= a.p0) && (pos < a.persist_lo);
  device bfloat* dst = to_swa
      ? ((key ? swa_k : swa_v) + (size_t(h) * a.swa_stride + (pos - a.p0)) * PFC_D + lane * 4u)
      : ((key ? kc : vc) + (size_t(h) * a.ring + pos % a.ring) * PFC_D + lane * 4u);
  for (uint i = 0u; i < 4u; ++i) dst[i] = bfloat(x[i] * sc);
}
