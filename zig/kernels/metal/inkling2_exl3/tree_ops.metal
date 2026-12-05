//! Inkling 2 Mini tree-verify ancestor short-convolution, fused post-conv partial, and commit kernels (0 B TG).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

struct InkTreeSeg {
  uint row0, rows, base_pos, pad;
  uint depths[16];
  uint4 conv_taps[16];
  uchar anc_row[16][16];
};

struct InkConvSegTree {
  ulong hist0, raw0, staged0, out0;
  ulong hist1, raw1, staged1, out1;
  uint rows, commit;
};

struct InkConvDynSegTree {
  ulong taps, input, out;
  uint row0, rows;
};

struct InkStageConvStaticTreeArgs { uint width, n_segs, pairs, pad; };
struct InkPostConvTreeArgs { ulong raw_base; uint width, n_segs, boundary, pad; };
struct InkConvDynamicTreeArgs { uint n_segs, total_rows, channels, pad; };
struct InkCommitTreeHistoriesArgs { uint idx0, idx1, idx2, slots, tap_rows; };

struct InkCommitTreeKvArgs {
  uint base_pos, path_len, visits, kv_width;
  uint path[16];
  ulong key_off[72];
  ulong val_off[72];
  uint rings[72];
};

// Stage [hist0..2, raw0..rows-1] and run 4-tap static conv along each tree row's parent chain across 1..64 segs.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_stage_conv_static_tree(
    const device InkConvSegTree* segs [[buffer(0)]], const device InkTreeSeg* tsegs [[buffer(1)]],
    const device bfloat* weight0 [[buffer(2)]], const device bfloat* weight1 [[buffer(3)]],
    constant InkStageConvStaticTreeArgs& a [[buffer(4)]], uint2 tid [[thread_position_in_grid]]) {
  if (tid.x >= a.pairs * a.width || tid.y >= a.n_segs) return;
  const uint p = tid.x / a.width, c = tid.x % a.width;
  const device InkConvSegTree& seg = segs[tid.y];
  const device InkTreeSeg& tseg = tsegs[tid.y];
  device bfloat* hist = (device bfloat*)(p == 0u ? seg.hist0 : seg.hist1);
  const device bfloat* raw = (const device bfloat*)(p == 0u ? seg.raw0 : seg.raw1);
  device bfloat* staged = (device bfloat*)(p == 0u ? seg.staged0 : seg.staged1);
  device bfloat* out = (device bfloat*)(p == 0u ? seg.out0 : seg.out1);
  const device bfloat* weight = (p == 0u) ? weight0 : weight1;
  const size_t w = a.width;
  bfloat buf[19];
  buf[0] = hist[c];
  buf[1] = hist[w + c];
  buf[2] = hist[2u * w + c];
  staged[c] = buf[0];
  staged[w + c] = buf[1];
  staged[2u * w + c] = buf[2];
  for (uint r = 0u; r < seg.rows; ++r) {
    const bfloat v = raw[(size_t)r * w + c];
    buf[3u + r] = v;
    staged[(size_t)(3u + r) * w + c] = v;
  }
  const float w0 = float(weight[c * 4u + 0u]), w1 = float(weight[c * 4u + 1u]);
  const float w2 = float(weight[c * 4u + 2u]), w3 = float(weight[c * 4u + 3u]);
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    const uint4 idx = tseg.conv_taps[r];
    const bfloat t3 = buf[idx.w];
    float sum = float(t3);
    sum += w0 * float(buf[idx.x]);
    sum += w1 * float(buf[idx.y]);
    sum += w2 * float(buf[idx.z]);
    sum += w3 * float(t3);
    out[(size_t)r * w + c] = bfloat(precise::divide(sum, norm));
  }
  if (seg.commit != 0u) {
    hist[c] = buf[seg.rows];
    hist[w + c] = buf[seg.rows + 1u];
    hist[2u * w + c] = buf[seg.rows + 2u];
  }
}

// Fused tree stage_conv_static + mlp_partial: eliminates s.mlp_conv traffic and one barrier per visit.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_stage_conv_mlp_partial_tree(
    const device InkConvSegTree* segs [[buffer(0)]], const device InkTreeSeg* tsegs [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]], const device float* partial [[buffer(3)]],
    device bfloat* p_out [[buffer(4)]], constant InkPostConvTreeArgs& a [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]]) {
  if (tid.x >= a.width || tid.y >= a.n_segs) return;
  const uint c = tid.x;
  const device InkConvSegTree& seg = segs[tid.y];
  const device InkTreeSeg& tseg = tsegs[tid.y];
  device bfloat* hist = (device bfloat*)seg.hist0;
  const device bfloat* raw = (const device bfloat*)seg.raw0;
  device bfloat* staged = (device bfloat*)seg.staged0;
  const size_t w = a.width;
  const size_t base_elem = size_t((seg.raw0 - a.raw_base) >> 1u);
  bfloat buf[19];
  buf[0] = hist[c];
  buf[1] = hist[w + c];
  buf[2] = hist[2u * w + c];
  staged[c] = buf[0];
  staged[w + c] = buf[1];
  staged[2u * w + c] = buf[2];
  for (uint r = 0u; r < seg.rows; ++r) {
    const bfloat v = raw[size_t(r) * w + c];
    buf[3u + r] = v;
    staged[size_t(3u + r) * w + c] = v;
  }
  const float w0 = float(weight[c * 4u + 0u]), w1 = float(weight[c * 4u + 1u]);
  const float w2 = float(weight[c * 4u + 2u]), w3 = float(weight[c * 4u + 3u]);
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    const uint4 idx = tseg.conv_taps[r];
    const bfloat t3 = buf[idx.w];
    float sum = float(t3);
    sum += w0 * float(buf[idx.x]);
    sum += w1 * float(buf[idx.y]);
    sum += w2 * float(buf[idx.z]);
    sum += w3 * float(t3);
    const bfloat conv_bf = bfloat(precise::divide(sum, norm));
    const size_t out_idx = base_elem + size_t(r) * w + c;
    p_out[out_idx] = bfloat(partial[out_idx] + float(conv_bf));
  }
  if (seg.commit != 0u) {
    hist[c] = buf[seg.rows];
    hist[w + c] = buf[seg.rows + 1u];
    hist[2u * w + c] = buf[seg.rows + 2u];
  }
}

// Fused tree stage_conv_static + attention_partial: eliminates s.attn_conv traffic and one barrier per visit.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_stage_conv_attn_partial_tree(
    const device InkConvSegTree* segs [[buffer(0)]], const device InkTreeSeg* tsegs [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]], const device bfloat* p_in [[buffer(3)]],
    device bfloat* blocks [[buffer(4)]], device float* partial [[buffer(5)]],
    constant InkPostConvTreeArgs& a [[buffer(6)]], uint2 tid [[thread_position_in_grid]]) {
  if (tid.x >= a.width || tid.y >= a.n_segs) return;
  const uint c = tid.x;
  const device InkConvSegTree& seg = segs[tid.y];
  const device InkTreeSeg& tseg = tsegs[tid.y];
  device bfloat* hist = (device bfloat*)seg.hist0;
  const device bfloat* raw = (const device bfloat*)seg.raw0;
  device bfloat* staged = (device bfloat*)seg.staged0;
  const size_t w = a.width;
  const size_t row0 = size_t((seg.raw0 - a.raw_base) >> 1u) / w;
  bfloat buf[19];
  buf[0] = hist[c];
  buf[1] = hist[w + c];
  buf[2] = hist[2u * w + c];
  staged[c] = buf[0];
  staged[w + c] = buf[1];
  staged[2u * w + c] = buf[2];
  for (uint r = 0u; r < seg.rows; ++r) {
    const bfloat v = raw[size_t(r) * w + c];
    buf[3u + r] = v;
    staged[size_t(3u + r) * w + c] = v;
  }
  const float w0 = float(weight[c * 4u + 0u]), w1 = float(weight[c * 4u + 1u]);
  const float w2 = float(weight[c * 4u + 2u]), w3 = float(weight[c * 4u + 3u]);
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    const uint4 idx = tseg.conv_taps[r];
    const bfloat t3 = buf[idx.w];
    float sum = float(t3);
    sum += w0 * float(buf[idx.x]);
    sum += w1 * float(buf[idx.y]);
    sum += w2 * float(buf[idx.z]);
    sum += w3 * float(t3);
    const bfloat conv_bf = bfloat(precise::divide(sum, norm));
    const size_t gr = row0 + size_t(r);
    const size_t out_idx = gr * w + c;
    const bfloat pv = p_in[out_idx];
    partial[out_idx] = (a.boundary != 0u) ? float(conv_bf) : (float(pv) + float(conv_bf));
    if (a.boundary != 0u) blocks[(gr * 4u + size_t(a.boundary - 1u)) * w + c] = pv;
  }
  if (seg.commit != 0u) {
    hist[c] = buf[seg.rows];
    hist[w + c] = buf[seg.rows + 1u];
    hist[2u * w + c] = buf[seg.rows + 2u];
  }
}

// Paired K+V dynamic 4-tap conv (global layers) using each tree row's precomputed ancestor tap indices.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_conv_dynamic_tree(
    const device InkConvDynSegTree* k_segs [[buffer(0)]], const device bfloat* k_static_w [[buffer(1)]],
    const device bfloat* k_projection [[buffer(2)]], const device InkConvDynSegTree* v_segs [[buffer(3)]],
    const device bfloat* v_static_w [[buffer(4)]], const device bfloat* v_projection [[buffer(5)]],
    const device InkTreeSeg* tsegs [[buffer(6)]], constant InkConvDynamicTreeArgs& a [[buffer(7)]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  if (tg.x >= a.total_rows || tg.y >= 2u) return;
  const bool is_v = tg.y != 0u;
  const device InkConvDynSegTree* segs = is_v ? v_segs : k_segs;
  const device bfloat* static_w = is_v ? v_static_w : k_static_w;
  const device bfloat* projection = is_v ? v_projection : k_projection;
  uint si = 0u;
  while (si + 1u < a.n_segs && tg.x >= segs[si].row0 + segs[si].rows) ++si;
  const device InkConvDynSegTree& seg = segs[si];
  const uint r = tg.x - seg.row0;
  const device bfloat* taps = (const device bfloat*)seg.taps;
  const device bfloat* input = (const device bfloat*)seg.input;
  device bfloat* out = (device bfloat*)seg.out;
  const device bfloat* proj_row = projection + size_t(t) * 2304u;
  const device bfloat* in_row = input + size_t(r) * 2304u;
  float dot = 0.0f;
  for (uint d = 0u; d < 2304u; d += 4u) {
    const float4 p = float4(*(const device bfloat4*)(proj_row + d));
    const float4 x = float4(*(const device bfloat4*)(in_row + d));
    dot += p.x * x.x;
    dot += p.y * x.y;
    dot += p.z * x.z;
    dot += p.w * x.w;
  }
  const float proj_t = float(bfloat(dot));
  const uint4 idx = tsegs[si].conv_taps[r];
  const uint lags[4] = { idx.w, idx.z, idx.y, idx.x };
  for (uint b128 = 0u, g = 0u; b128 < a.channels; b128 += 128u, g += 4u) {
    const float pv[4] = {
        simd_shuffle(proj_t, ushort(g)),
        simd_shuffle(proj_t, ushort(g + 1u)),
        simd_shuffle(proj_t, ushort(g + 2u)),
        simd_shuffle(proj_t, ushort(g + 3u)),
    };
    const uint end = min(b128 + 128u, a.channels);
    for (uint c = b128 + t; c < end; c += 32u) {
      float sum = float(taps[size_t(lags[0]) * a.channels + c]);
      for (uint lag = 0u; lag < 4u; ++lag) {
        const float w = float(static_w[lag * a.channels + c]) + pv[lag];
        sum += w * float(taps[size_t(lags[lag]) * a.channels + c]);
      }
      out[size_t(r) * a.channels + c] = bfloat(precise::divide(sum, 3.0f));
    }
  }
}

// Gather the 3 final conv history rows along an accepted tree path for all visits.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_commit_tree_histories(
    const device bfloat* taps [[buffer(0)]], device bfloat* conv [[buffer(1)]],
    constant InkCommitTreeHistoriesArgs& a [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const uint slot_elems = 3u * 6656u;
  if (i >= a.slots * slot_elems) return;
  const uint slot = i / slot_elems;
  const uint rem = i % slot_elems;
  uint w, prefix, local;
  if (rem < 3072u) {
    w = 1024u; prefix = 0u; local = rem;
  } else if (rem < 6144u) {
    w = 1024u; prefix = 1024u; local = rem - 3072u;
  } else if (rem < 13056u) {
    w = 2304u; prefix = 2048u; local = rem - 6144u;
  } else {
    w = 2304u; prefix = 4352u; local = rem - 13056u;
  }
  const uint row = local / w;
  const uint c = local % w;
  const uint src_row = (row == 0u) ? a.idx0 : ((row == 1u) ? a.idx1 : a.idx2);
  const size_t src = (size_t)slot * a.tap_rows * 6656u + (size_t)a.tap_rows * prefix + (size_t)src_row * w + c;
  conv[i] = taps[src];
}

// Compact accepted non-contiguous tree path KV rows in place across all visits.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_commit_tree_kv(
    device bfloat* kv [[buffer(0)]], constant InkCommitTreeKvArgs& a [[buffer(1)]],
    uint3 tid [[thread_position_in_grid]]) {
  const uint c = tid.x, visit = tid.y, is_v = tid.z;
  if (c >= a.kv_width || visit >= a.visits || is_v >= 2u) return;
  const uint h = c / 128u, d = c % 128u;
  const uint ring = a.rings[visit];
  const ulong off_elems = (is_v == 0u ? a.key_off[visit] : a.val_off[visit]);
  device bfloat* base = kv + off_elems + (size_t)h * ring * 128u + d;
  for (uint m = 0u; m < a.path_len; ++m) {
    const uint src_r = a.path[m];
    if (src_r != m) {
      const uint src_slot = (a.base_pos + src_r) % ring;
      const uint dst_slot = (a.base_pos + m) % ring;
      base[(size_t)dst_slot * 128u] = base[(size_t)src_slot * 128u];
    }
  }
}
