//! Fused Inkling 2 Mini relative-bias table prep and static KV short-conv + cache prep kernels.
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint D = 128u, REL = 16u, EXTENT = 1024u, KV_WIDTH = 1024u;

struct InkRelTableFromRawArgs {
  uint heads, global;
  float rel_clip, floor_pos, alpha;
};

struct InkRelTableFromRawV4Args {
  uint rows, heads, global;
  float rel_clip, floor_pos, alpha;
};

struct InkConvSeg {
  ulong hist0, raw0, staged0, out0;
  ulong hist1, raw1, staged1, out1;
  uint rows, commit;
};

struct InkKvTarget {
  ulong kc, vc;
  uint row0, ring;
};

struct InkStaticKvConvPrepArgs {
  uint heads, kv_heads, global, write_rel, n_segs;
  float qk_clip, rel_clip, floor_pos, alpha, eps;
};

inline float ink_fuse_warp_sum(float v) {
  for (uint o = 16u; o; o >>= 1u) v += simd_shuffle_xor(v, ushort(o));
  return v;
}

inline float ink_fuse_warp_max(float v) {
  for (uint o = 16u; o; o >>= 1u) v = max(v, simd_shuffle_xor(v, ushort(o)));
  return v;
}

inline float ink_fuse_clip_factor(float ss, float threshold) {
  return fmin(threshold / (precise::sqrt(ss) + 1e-6f), 1.0f);
}

inline float ink_fuse_tau(uint pos, uint global, float floor_pos, float alpha) {
  return (global & 1u) ? 1.0f + alpha * precise::log(max(float(pos + 1u) / floor_pos, 1.0f)) : 1.0f;
}

// Simdgroup 0 prepares rel_prep in threadgroup memory with exact BF16 roundings; all 256 threads project to rel_tab.
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_ink2_rel_table_from_raw(
    const device bfloat* rel_raw [[buffer(0)]],
    const device bfloat* rel_scale [[buffer(1)]],
    const device int* rpos [[buffer(2)]],
    const device bfloat* proj [[buffer(3)]],
    device bfloat* tab [[buffer(4)]],
    constant InkRelTableFromRawArgs& a [[buffer(5)]],
    uint rh [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  threadgroup float sr[REL];
  if (t < 32u) {
    const uint row = rh / a.heads;
    const uint unit = rh % a.heads;
    const uint pos = uint(rpos[row]);
    const float tau = ink_fuse_tau(pos, a.global, a.floor_pos, a.alpha);
    const float r = t < REL ? float(rel_raw[size_t(rh) * REL + t]) * float(rel_scale[size_t(unit) * REL + t]) : 0.0f;
    const float rf = ink_fuse_clip_factor(ink_fuse_warp_sum(r * r), a.rel_clip);
    if (t < REL) {
      const bfloat once = bfloat(r * rf);
      const bfloat out = a.global ? bfloat(float(once) * tau) : once;
      sr[t] = float(out);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float r[REL];
  for (uint j = 0u; j < REL; ++j) r[j] = sr[j];
  for (uint d = t; d < EXTENT; d += 256u) {
    float acc = 0.0f;
    for (uint j = 0u; j < REL; ++j) acc += r[j] * float(proj[size_t(j) * EXTENT + d]);
    tab[size_t(rh) * EXTENT + d] = bfloat(acc);
  }
}

// Units 0..heads-1 prep Q (and rel_out when write_rel != 0); remaining 2*kv_heads units fuse static KV conv + prep.
[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_static_kv_conv_prep(
    const device InkConvSeg* segs [[buffer(0)]],
    const device bfloat* k_weight [[buffer(1)]],
    const device bfloat* v_weight [[buffer(2)]],
    const device bfloat* q_raw [[buffer(3)]],
    const device bfloat* rel_raw [[buffer(4)]],
    const device bfloat* q_scale [[buffer(5)]],
    const device bfloat* rel_scale [[buffer(6)]],
    const device int* rpos [[buffer(7)]],
    device bfloat* q_out [[buffer(8)]],
    device bfloat* rel_out [[buffer(9)]],
    const constant InkKvTarget* targets [[buffer(10)]],
    constant InkStaticKvConvPrepArgs& a [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint unit = tg.x;
  const uint seg_idx = tg.y;
  if (seg_idx >= a.n_segs || unit >= a.heads + 2u * a.kv_heads) return;
  const device InkConvSeg& seg = segs[seg_idx];
  const InkKvTarget tgt = targets[seg_idx];
  const bool is_global = (a.global & 1u) != 0u;
  if (unit < a.heads) {
    float qs[4];
    for (uint i = 0u; i < 4u; ++i) qs[i] = float(q_scale[size_t(unit) * D + lane * 4u + i]);
    const float rs = (a.write_rel != 0u && lane < REL) ? float(rel_scale[size_t(unit) * REL + lane]) : 0.0f;
    for (uint r = 0u; r < seg.rows; ++r) {
      const uint row = tgt.row0 + r;
      const uint pos = uint(rpos[row]);
      const float tau = ink_fuse_tau(pos, a.global, a.floor_pos, a.alpha);
      const size_t rh = size_t(row) * a.heads + unit;
      float x[4];
      for (uint i = 0u; i < 4u; ++i) x[i] = float(q_raw[rh * D + lane * 4u + i]) * qs[i];
      const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
      const float f = ink_fuse_clip_factor(ink_fuse_warp_sum(ss), a.qk_clip);
      for (uint i = 0u; i < 4u; ++i) {
        x[i] *= f;
        const bfloat once = bfloat(x[i]);
        q_out[rh * D + lane * 4u + i] = is_global ? bfloat(float(once) * tau) : once;
      }
      if (a.write_rel != 0u) {
        const float rv = lane < REL ? float(rel_raw[rh * REL + lane]) * rs : 0.0f;
        const float rf = ink_fuse_clip_factor(ink_fuse_warp_sum(rv * rv), a.rel_clip);
        if (lane < REL) {
          const bfloat once = bfloat(rv * rf);
          rel_out[rh * REL + lane] = is_global ? bfloat(float(once) * tau) : once;
        }
      }
    }
    return;
  }
  const bool key = unit < a.heads + a.kv_heads;
  const uint h = key ? unit - a.heads : unit - a.heads - a.kv_heads;
  device bfloat* hist = (device bfloat*)(key ? seg.hist0 : seg.hist1);
  const device bfloat* raw = (const device bfloat*)(key ? seg.raw0 : seg.raw1);
  device bfloat* staged = (device bfloat*)(key ? seg.staged0 : seg.staged1);
  const device bfloat* weight = key ? k_weight : v_weight;
  device bfloat* kv_base = (device bfloat*)(key ? tgt.kc : tgt.vc) + size_t(h) * tgt.ring * D;
  const uint c0 = h * D + lane * 4u;
  bfloat t0[4], t1[4], t2[4];
  float w0[4], w1[4], w2[4], w3[4];
  for (uint i = 0u; i < 4u; ++i) {
    const uint c = c0 + i;
    t0[i] = hist[c];
    t1[i] = hist[KV_WIDTH + c];
    t2[i] = hist[2u * KV_WIDTH + c];
    staged[c] = t0[i];
    staged[KV_WIDTH + c] = t1[i];
    staged[2u * KV_WIDTH + c] = t2[i];
    w0[i] = float(weight[size_t(c) * 4u + 0u]);
    w1[i] = float(weight[size_t(c) * 4u + 1u]);
    w2[i] = float(weight[size_t(c) * 4u + 2u]);
    w3[i] = float(weight[size_t(c) * 4u + 3u]);
  }
  const float norm = precise::sqrt(5.0f);
  for (uint r = 0u; r < seg.rows; ++r) {
    float x[4];
    for (uint i = 0u; i < 4u; ++i) {
      const uint c = c0 + i;
      const bfloat t3 = raw[size_t(r) * KV_WIDTH + c];
      staged[size_t(3u + r) * KV_WIDTH + c] = t3;
      float sum = float(t3);
      sum += w0[i] * float(t0[i]);
      sum += w1[i] * float(t1[i]);
      sum += w2[i] * float(t2[i]);
      sum += w3[i] * float(t3);
      const bfloat cv = bfloat(precise::divide(sum, norm));
      x[i] = float(cv);
      t0[i] = t1[i];
      t1[i] = t2[i];
      t2[i] = t3;
    }
    const float ss = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
    const float sum_ss = ink_fuse_warp_sum(ss);
    const float scale = key ? ink_fuse_clip_factor(sum_ss, a.qk_clip)
                            : precise::rsqrt(sum_ss / float(D) + a.eps);
    const uint pos = uint(rpos[tgt.row0 + r]);
    device bfloat* dst = kv_base + size_t(pos % tgt.ring) * D + lane * 4u;
    for (uint i = 0u; i < 4u; ++i) dst[i] = bfloat(x[i] * scale);
  }
  if (seg.commit != 0u) {
    for (uint i = 0u; i < 4u; ++i) {
      const uint c = c0 + i;
      hist[c] = t0[i];
      hist[KV_WIDTH + c] = t1[i];
      hist[2u * KV_WIDTH + c] = t2[i];
    }
  }
}

// 128-thread, 3-(row,head)-per-TG coalesced bfloat4 rel_table_from_raw for prefill (0-ULP exact).
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_rel_table_from_raw_v4r3(
    const device bfloat* rel_raw [[buffer(0)]],
    const device bfloat* rel_scale [[buffer(1)]],
    const device int* rpos [[buffer(2)]],
    const device bfloat* proj [[buffer(3)]],
    device bfloat* tab [[buffer(4)]],
    constant InkRelTableFromRawV4Args& a [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sr[3u * REL];
  const uint total_rh = a.rows * a.heads;
  const uint rh0 = tg_x * 3u;
  if (sg < 3u) {
    const uint rh = rh0 + sg;
    if (rh < total_rh) {
      const uint row = rh / a.heads;
      const uint unit = rh - row * a.heads;
      const uint pos = uint(rpos[row]);
      const float tau = ink_fuse_tau(pos, a.global, a.floor_pos, a.alpha);
      const float r = lane < REL ? float(rel_raw[size_t(rh) * REL + lane]) * float(rel_scale[size_t(unit) * REL + lane]) : 0.0f;
      const float rf = ink_fuse_clip_factor(ink_fuse_warp_sum(r * r), a.rel_clip);
      if (lane < REL) {
        const bfloat once = bfloat(r * rf);
        sr[sg * REL + lane] = float(a.global ? bfloat(float(once) * tau) : once);
      }
    } else if (lane < REL) {
      sr[sg * REL + lane] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint d0 = t * 8u;
  float4 acc0[3], acc1[3];
#pragma unroll
  for (uint k = 0u; k < 3u; ++k) {
    acc0[k] = float4(0.0f);
    acc1[k] = float4(0.0f);
  }
#pragma unroll
  for (uint j = 0u; j < REL; ++j) {
    const device bfloat* pj = proj + size_t(j) * EXTENT + d0;
    const float4 p0 = float4(*reinterpret_cast<const device bfloat4*>(pj));
    const float4 p1 = float4(*reinterpret_cast<const device bfloat4*>(pj + 4u));
#pragma unroll
    for (uint k = 0u; k < 3u; ++k) {
      const float rkj = sr[k * REL + j];
      acc0[k] += rkj * p0;
      acc1[k] += rkj * p1;
    }
  }
  if (rh0 + 3u <= total_rh) {
#pragma unroll
    for (uint k = 0u; k < 3u; ++k) {
      device bfloat* dst = tab + size_t(rh0 + k) * EXTENT + d0;
      *reinterpret_cast<device bfloat4*>(dst) = bfloat4(bfloat(acc0[k].x), bfloat(acc0[k].y), bfloat(acc0[k].z), bfloat(acc0[k].w));
      *reinterpret_cast<device bfloat4*>(dst + 4u) = bfloat4(bfloat(acc1[k].x), bfloat(acc1[k].y), bfloat(acc1[k].z), bfloat(acc1[k].w));
    }
  } else {
#pragma unroll
    for (uint k = 0u; k < 3u; ++k) {
      if (rh0 + k < total_rh) {
        device bfloat* dst = tab + size_t(rh0 + k) * EXTENT + d0;
        *reinterpret_cast<device bfloat4*>(dst) = bfloat4(bfloat(acc0[k].x), bfloat(acc0[k].y), bfloat(acc0[k].z), bfloat(acc0[k].w));
        *reinterpret_cast<device bfloat4*>(dst + 4u) = bfloat4(bfloat(acc1[k].x), bfloat(acc1[k].y), bfloat(acc1[k].z), bfloat(acc1[k].w));
      }
    }
  }
}
