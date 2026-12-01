//! High-grid decode 32-thr tree post-conv partial kernels (72*n_segs TGs, 1.2KB TG, 0-ULP).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

struct InkW10PostConvSeg {
  ulong hist0, raw0, staged0, out0;
  ulong hist1, raw1, staged1, out1;
  uint rows, commit;
};

struct InkW10PostTreeSeg {
  uint row0, rows, base_pos, pad;
  uint depths[16];
  uint4 conv_taps[16];
  uchar anc_row[16][16];
};

struct InkW10PostTreeArgs {
  ulong raw_base;
  uint width, n_segs, boundary, pad;
};

// High-grid 32-thr single-pass tree stage_conv + mlp_partial (72*n_segs TGs, 1216 B TG, 0-ULP).
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w10_stage_conv_mlp_partial_tree(
    const device InkW10PostConvSeg* segs [[buffer(0)]], const device InkW10PostTreeSeg* tsegs [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]], const device float* partial [[buffer(3)]],
    device bfloat* p_out [[buffer(4)]], constant InkW10PostTreeArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint c = tg.x * 32u + lane;
  if (c >= a.width || tg.y >= a.n_segs) return;
  const device InkW10PostConvSeg& seg = segs[tg.y];
  const device InkW10PostTreeSeg& tseg = tsegs[tg.y];
  if (seg.rows > 16u) return;
  device bfloat* hist = (device bfloat*)seg.hist0;
  const device bfloat* raw = (const device bfloat*)seg.raw0;
  device bfloat* staged = (device bfloat*)seg.staged0;
  const size_t w = a.width;
  const size_t base_elem = size_t((seg.raw0 - a.raw_base) >> 1u);
  threadgroup bfloat tg_buf[19][32];
  const bfloat h0 = hist[c], h1 = hist[w + c], h2 = hist[2u * w + c];
  tg_buf[0][lane] = h0;
  tg_buf[1][lane] = h1;
  tg_buf[2][lane] = h2;
  staged[c] = h0;
  staged[w + c] = h1;
  staged[2u * w + c] = h2;
  const float4 ww = float4(*(const device bfloat4*)(weight + c * 4u));
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    const bfloat rv = raw[size_t(r) * w + c];
    tg_buf[3u + r][lane] = rv;
    staged[size_t(3u + r) * w + c] = rv;
    const uint4 idx = tseg.conv_taps[r];
    const bfloat t3 = tg_buf[idx.w][lane];
    float sum = float(t3);
    sum += ww.x * float(tg_buf[idx.x][lane]);
    sum += ww.y * float(tg_buf[idx.y][lane]);
    sum += ww.z * float(tg_buf[idx.z][lane]);
    sum += ww.w * float(t3);
    const bfloat conv_bf = bfloat(precise::divide(sum, norm));
    const size_t out_idx = base_elem + size_t(r) * w + c;
    p_out[out_idx] = bfloat(partial[out_idx] + float(conv_bf));
  }
  if (seg.commit != 0u) {
    hist[c] = tg_buf[seg.rows][lane];
    hist[w + c] = tg_buf[seg.rows + 1u][lane];
    hist[2u * w + c] = tg_buf[seg.rows + 2u][lane];
  }
}

// High-grid 32-thr single-pass tree stage_conv + attn_partial fallback (72*n_segs TGs, 1216 B TG, 0-ULP).
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_w10_stage_conv_attn_partial_tree(
    const device InkW10PostConvSeg* segs [[buffer(0)]], const device InkW10PostTreeSeg* tsegs [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]], const device bfloat* p_in [[buffer(3)]],
    device bfloat* blocks [[buffer(4)]], device float* partial [[buffer(5)]],
    constant InkW10PostTreeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint c = tg.x * 32u + lane;
  if (c >= a.width || tg.y >= a.n_segs) return;
  const device InkW10PostConvSeg& seg = segs[tg.y];
  const device InkW10PostTreeSeg& tseg = tsegs[tg.y];
  if (seg.rows > 16u) return;
  device bfloat* hist = (device bfloat*)seg.hist0;
  const device bfloat* raw = (const device bfloat*)seg.raw0;
  device bfloat* staged = (device bfloat*)seg.staged0;
  const size_t w = a.width;
  const size_t row0 = size_t((seg.raw0 - a.raw_base) >> 1u) / w;
  threadgroup bfloat tg_buf[19][32];
  const bfloat h0 = hist[c], h1 = hist[w + c], h2 = hist[2u * w + c];
  tg_buf[0][lane] = h0;
  tg_buf[1][lane] = h1;
  tg_buf[2][lane] = h2;
  staged[c] = h0;
  staged[w + c] = h1;
  staged[2u * w + c] = h2;
  const float4 ww = float4(*(const device bfloat4*)(weight + c * 4u));
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    const bfloat rv = raw[size_t(r) * w + c];
    tg_buf[3u + r][lane] = rv;
    staged[size_t(3u + r) * w + c] = rv;
    const uint4 idx = tseg.conv_taps[r];
    const bfloat t3 = tg_buf[idx.w][lane];
    float sum = float(t3);
    sum += ww.x * float(tg_buf[idx.x][lane]);
    sum += ww.y * float(tg_buf[idx.y][lane]);
    sum += ww.z * float(tg_buf[idx.z][lane]);
    sum += ww.w * float(t3);
    const bfloat conv_bf = bfloat(precise::divide(sum, norm));
    const size_t gr = row0 + size_t(r);
    const size_t out_idx = gr * w + c;
    const bfloat pv = p_in[out_idx];
    partial[out_idx] = (a.boundary != 0u) ? float(conv_bf) : (float(pv) + float(conv_bf));
    if (a.boundary != 0u) blocks[(gr * 4u + size_t(a.boundary - 1u)) * w + c] = pv;
  }
  if (seg.commit != 0u) {
    hist[c] = tg_buf[seg.rows][lane];
    hist[w + c] = tg_buf[seg.rows + 1u][lane];
    hist[2u * w + c] = tg_buf[seg.rows + 2u][lane];
  }
}
