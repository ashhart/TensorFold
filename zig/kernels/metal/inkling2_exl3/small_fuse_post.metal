// Bitwise-exact post-conv+partial fusions for Inkling 2 Mini.
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

struct SfConvSeg {
  ulong hist0, raw0, staged0, out0;
  ulong hist1, raw1, staged1, out1;
  uint rows, commit;
};
struct SfPostConvSegsArgs { ulong raw_base; uint width, n_segs, boundary, pad; };
struct SfPostConvStaticArgs { uint rows, channels, boundary; };

// Fused stage_conv_static + mlp_partial: eliminates s.mlp_conv traffic and one barrier per visit.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_stage_conv_mlp_partial(
    const device SfConvSeg* segs [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* partial [[buffer(2)]], device bfloat* p_out [[buffer(3)]],
    constant SfPostConvSegsArgs& a [[buffer(4)]], uint2 tid [[thread_position_in_grid]]) {
  if (tid.x >= a.width || tid.y >= a.n_segs) return;
  const uint c = tid.x;
  const device SfConvSeg& seg = segs[tid.y];
  device bfloat* hist = (device bfloat*)seg.hist0;
  const device bfloat* raw = (const device bfloat*)seg.raw0;
  device bfloat* staged = (device bfloat*)seg.staged0;
  const size_t w = a.width;
  const size_t base_elem = size_t((seg.raw0 - a.raw_base) >> 1u);
  bfloat t0 = hist[c];
  bfloat t1 = hist[w + c];
  bfloat t2 = hist[2u * w + c];
  staged[c] = t0;
  staged[w + c] = t1;
  staged[2u * w + c] = t2;
  const float w0 = float(weight[c * 4u + 0u]);
  const float w1 = float(weight[c * 4u + 1u]);
  const float w2 = float(weight[c * 4u + 2u]);
  const float w3 = float(weight[c * 4u + 3u]);
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    const bfloat t3 = raw[size_t(r) * w + c];
    staged[size_t(3u + r) * w + c] = t3;
    float sum = float(t3);
    sum += w0 * float(t0);
    sum += w1 * float(t1);
    sum += w2 * float(t2);
    sum += w3 * float(t3);
    const bfloat conv_bf = bfloat(precise::divide(sum, norm));
    const size_t idx = base_elem + size_t(r) * w + c;
    p_out[idx] = bfloat(partial[idx] + float(conv_bf));
    t0 = t1;
    t1 = t2;
    t2 = t3;
  }
  if (seg.commit != 0u) {
    hist[c] = t0;
    hist[w + c] = t1;
    hist[2u * w + c] = t2;
  }
}

// Fused stage_conv_static + attention_partial: eliminates s.attn_conv traffic and one barrier per visit.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_stage_conv_attn_partial(
    const device SfConvSeg* segs [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device bfloat* p_in [[buffer(2)]], device bfloat* blocks [[buffer(3)]],
    device float* partial [[buffer(4)]], constant SfPostConvSegsArgs& a [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]) {
  if (tid.x >= a.width || tid.y >= a.n_segs) return;
  const uint c = tid.x;
  const device SfConvSeg& seg = segs[tid.y];
  device bfloat* hist = (device bfloat*)seg.hist0;
  const device bfloat* raw = (const device bfloat*)seg.raw0;
  device bfloat* staged = (device bfloat*)seg.staged0;
  const size_t w = a.width;
  const size_t row0 = size_t((seg.raw0 - a.raw_base) >> 1u) / w;
  bfloat t0 = hist[c];
  bfloat t1 = hist[w + c];
  bfloat t2 = hist[2u * w + c];
  staged[c] = t0;
  staged[w + c] = t1;
  staged[2u * w + c] = t2;
  const float w0 = float(weight[c * 4u + 0u]);
  const float w1 = float(weight[c * 4u + 1u]);
  const float w2 = float(weight[c * 4u + 2u]);
  const float w3 = float(weight[c * 4u + 3u]);
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    const bfloat t3 = raw[size_t(r) * w + c];
    staged[size_t(3u + r) * w + c] = t3;
    float sum = float(t3);
    sum += w0 * float(t0);
    sum += w1 * float(t1);
    sum += w2 * float(t2);
    sum += w3 * float(t3);
    const bfloat conv_bf = bfloat(precise::divide(sum, norm));
    const size_t gr = row0 + size_t(r);
    const size_t idx = gr * w + c;
    const bfloat pv = p_in[idx];
    partial[idx] = (a.boundary != 0u) ? float(conv_bf) : (float(pv) + float(conv_bf));
    if (a.boundary != 0u) blocks[(gr * 4u + size_t(a.boundary - 1u)) * w + c] = pv;
    t0 = t1;
    t1 = t2;
    t2 = t3;
  }
  if (seg.commit != 0u) {
    hist[c] = t0;
    hist[w + c] = t1;
    hist[2u * w + c] = t2;
  }
}

// Fused conv_static + mlp_partial for unsegmented single-stream chunks with rows > window_rows.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_conv_static_mlp_partial(
    const device bfloat* taps [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* partial [[buffer(2)]], device bfloat* p_out [[buffer(3)]],
    constant SfPostConvStaticArgs& a [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const uint c = at.x, r = at.y;
  if (c >= a.channels || r >= a.rows) return;
  float sum = float(taps[size_t(r + 3u) * a.channels + c]);
  for (uint tap = 0u; tap < 4u; ++tap)
    sum += float(weight[c * 4u + tap]) * float(taps[size_t(r + tap) * a.channels + c]);
  const bfloat conv_bf = bfloat(precise::divide(sum, precise::sqrt(5.0f)));
  const size_t idx = size_t(r) * a.channels + c;
  p_out[idx] = bfloat(partial[idx] + float(conv_bf));
}

// Fused conv_static + attention_partial for unsegmented single-stream chunks with rows > window_rows.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_conv_static_attn_partial(
    const device bfloat* taps [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device bfloat* p_in [[buffer(2)]], device bfloat* blocks [[buffer(3)]],
    device float* partial [[buffer(4)]], constant SfPostConvStaticArgs& a [[buffer(5)]],
    uint2 at [[thread_position_in_grid]]) {
  const uint c = at.x, r = at.y;
  if (c >= a.channels || r >= a.rows) return;
  float sum = float(taps[size_t(r + 3u) * a.channels + c]);
  for (uint tap = 0u; tap < 4u; ++tap)
    sum += float(weight[c * 4u + tap]) * float(taps[size_t(r + tap) * a.channels + c]);
  const bfloat conv_bf = bfloat(precise::divide(sum, precise::sqrt(5.0f)));
  const size_t idx = size_t(r) * a.channels + c;
  const bfloat pv = p_in[idx];
  partial[idx] = (a.boundary != 0u) ? float(conv_bf) : (float(pv) + float(conv_bf));
  if (a.boundary != 0u) blocks[(size_t(r) * 4u + size_t(a.boundary - 1u)) * a.channels + c] = pv;
}
