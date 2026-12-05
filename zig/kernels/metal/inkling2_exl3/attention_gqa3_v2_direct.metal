// R=2 GQA3 V2 decode direct1 (0B TG) & direct4 (6.2KB TG) single-pass kernels (0-ULP).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint V2D_D = 128u, V2D_EXTENT = 1024u, V2D_DECODE_TK = 32u;
constant constexpr float V2D_LOG2E = 1.4426950408889634f;

struct InkV2dSeg {
  int row0, n, p0, pad;
  long off;
};

struct InkV2dBatchedSeg {
  ulong k_cache, v_cache;
  int row0, n, p0;
  uint ring;
};

struct InkV2dRowPair {
  uint seg_idx, r0, has_r1, pad;
};

struct InkV2dAttnArgs {
  uint heads, kv_heads, ring, window, chunk, c0, chunks;
  float scale;
  uint rows, chunk_max;
};

struct InkV2dTreeSeg {
  uint row0, rows, base_pos, pad;
  uint depths[16];
  uint4 conv_taps[16];
  uchar anc_row[16][16];
};

struct InkV2dTreeKvTarget {
  ulong kc, vc;
  uint row0, ring;
};

struct InkV2dTreeAttnArgs {
  uint heads, kv_heads, n_segs, window, chunk, chunks;
  float scale;
  uint rows, chunk_max, pad;
};

inline float v2d_warp_sum(float v) {
  for (uint o = 16u; o; o >>= 1u) v += simd_shuffle_xor(v, ushort(o));
  return v;
}

inline uint v2d_decode_chunk(uint pos, uint stride, uint chunk_max) {
  uint chunk = V2D_DECODE_TK;
  const uint cap = chunk_max ? min(max(stride, 1u), 64u) : max(stride, 1u);
  while (chunk < 16384u && pos / chunk >= cap) chunk <<= 1u;
  if (chunk_max && pos >= 4096u && chunk > chunk_max) chunk = chunk_max;
  if (chunk_max) {
    const uint full = max(stride, 1u);
    while (chunk < 16384u && pos / chunk >= full) chunk <<= 1u;
  }
  return chunk;
}

inline void v2d_step1_r0(float4 kv, float4 vv, const thread float4 (&qv)[3], const device bfloat* tab,
                         size_t prow, uint dist, float scale, uint lane,
                         thread float& top_l, thread float& tot_l, thread float4 (&acc)[3]) {
  const float d0 = v2d_warp_sum(dot(qv[0], kv));
  const float d1 = v2d_warp_sum(dot(qv[1], kv));
  const float d2 = v2d_warp_sum(dot(qv[2], kv));
  float a_s = 0.0f, p_s = 0.0f;
  if (lane < 3u) {
    const float dl = (lane == 0u) ? d0 : ((lane == 1u) ? d1 : d2);
    const float bias = (dist < V2D_EXTENT) ? float(tab[(prow + lane) * V2D_EXTENT + dist]) : 0.0f;
    const float sc = (dl * scale + bias) * V2D_LOG2E;
    const float nx = max(top_l, sc);
    a_s = precise::exp2(top_l - nx);
    p_s = float(bfloat(precise::exp2(sc - nx)));
    tot_l = tot_l * a_s + p_s;
    top_l = nx;
  }
  for (uint g = 0u; g < 3u; ++g) {
    const float a0 = simd_broadcast(a_s, ushort(g));
    const float p0 = simd_broadcast(p_s, ushort(g));
    acc[g] = acc[g] * a0 + p0 * vv;
  }
}

inline void v2d_step1_r1(float4 kv, float4 vv, const thread float4 (&q1)[3], const device bfloat* tab,
                         size_t prow1, uint dist1, float scale, uint lane,
                         thread float& top_l, thread float& tot_l, thread float4 (&acc1)[3]) {
  const float d0 = v2d_warp_sum(dot(q1[0], kv));
  const float d1 = v2d_warp_sum(dot(q1[1], kv));
  const float d2 = v2d_warp_sum(dot(q1[2], kv));
  float a_s = 0.0f, p_s = 0.0f;
  if (lane >= 3u && lane < 6u) {
    const uint g = lane - 3u;
    const float dl = (g == 0u) ? d0 : ((g == 1u) ? d1 : d2);
    const float bias = (dist1 < V2D_EXTENT) ? float(tab[(prow1 + g) * V2D_EXTENT + dist1]) : 0.0f;
    const float sc = (dl * scale + bias) * V2D_LOG2E;
    const float nx = max(top_l, sc);
    a_s = precise::exp2(top_l - nx);
    p_s = float(bfloat(precise::exp2(sc - nx)));
    tot_l = tot_l * a_s + p_s;
    top_l = nx;
  }
  for (uint g = 0u; g < 3u; ++g) {
    const float a1 = simd_broadcast(a_s, ushort(3u + g));
    const float p1 = simd_broadcast(p_s, ushort(3u + g));
    acc1[g] = acc1[g] * a1 + p1 * vv;
  }
}

inline void v2d_step2(float4 kv, float4 vv, const thread float4 (&q0)[3], const thread float4 (&q1)[3],
                      const device bfloat* tab, size_t prow0, size_t prow1, uint dist0, uint dist1,
                      float scale, uint lane, thread float& top_l, thread float& tot_l,
                      thread float4 (&acc0)[3], thread float4 (&acc1)[3]) {
  const float d00 = v2d_warp_sum(dot(q0[0], kv));
  const float d01 = v2d_warp_sum(dot(q0[1], kv));
  const float d02 = v2d_warp_sum(dot(q0[2], kv));
  const float d10 = v2d_warp_sum(dot(q1[0], kv));
  const float d11 = v2d_warp_sum(dot(q1[1], kv));
  const float d12 = v2d_warp_sum(dot(q1[2], kv));
  float a_s = 0.0f, p_s = 0.0f;
  if (lane < 6u) {
    const uint is1 = lane >= 3u ? 1u : 0u;
    const uint g = is1 != 0u ? (lane - 3u) : lane;
    const float dl = is1 != 0u ? (g == 0u ? d10 : (g == 1u ? d11 : d12))
                               : (g == 0u ? d00 : (g == 1u ? d01 : d02));
    const uint dst = is1 != 0u ? dist1 : dist0;
    const size_t pr = (is1 != 0u ? prow1 : prow0) + g;
    const float bias = (dst < V2D_EXTENT) ? float(tab[pr * V2D_EXTENT + dst]) : 0.0f;
    const float sc = (dl * scale + bias) * V2D_LOG2E;
    const float nx = max(top_l, sc);
    a_s = precise::exp2(top_l - nx);
    p_s = float(bfloat(precise::exp2(sc - nx)));
    tot_l = tot_l * a_s + p_s;
    top_l = nx;
  }
  for (uint g = 0u; g < 3u; ++g) {
    const float a0 = simd_broadcast(a_s, ushort(g));
    const float p0 = simd_broadcast(p_s, ushort(g));
    acc0[g] = acc0[g] * a0 + p0 * vv;
  }
  for (uint g = 0u; g < 3u; ++g) {
    const float a1 = simd_broadcast(a_s, ushort(3u + g));
    const float p1 = simd_broadcast(p_s, ushort(3u + g));
    acc1[g] = acc1[g] * a1 + p1 * vv;
  }
}

// Single-row 1-chunk accumulation into registers (3-lane SFU, 2x unrolled, wrap-free ring loop).
inline void v2d_accum_r1(const device bfloat* kc, const device bfloat* vc, const device bfloat* tab,
                         const thread float4 (&qv)[3], uint pos, uint ring, size_t prow, uint kvh,
                         uint from, uint to, float scale, uint lane,
                         thread float& top_l, thread float& tot_l, thread float4 (&acc)[3]) {
  const size_t head = size_t(kvh) * ring * V2D_D;
  acc[0] = float4(0.0f); acc[1] = float4(0.0f); acc[2] = float4(0.0f);
  top_l = -INFINITY; tot_l = 0.0f;
  uint kp = from;
  uint phys = from % ring;
  while (kp < to) {
    const uint seg_len = min(to - kp, ring - phys);
    const uint seg_end = kp + seg_len;
    const device bfloat* kp_ptr = kc + head + size_t(phys) * V2D_D + lane * 4u;
    const device bfloat* vp_ptr = vc + head + size_t(phys) * V2D_D + lane * 4u;
    uint k = kp;
    while (k + 1u < seg_end) {
      const float4 k0 = float4(*(const device bfloat4*)kp_ptr);
      const float4 v0 = float4(*(const device bfloat4*)vp_ptr);
      const float4 k1 = float4(*(const device bfloat4*)(kp_ptr + V2D_D));
      const float4 v1 = float4(*(const device bfloat4*)(vp_ptr + V2D_D));
      v2d_step1_r0(k0, v0, qv, tab, prow, pos - k, scale, lane, top_l, tot_l, acc);
      v2d_step1_r0(k1, v1, qv, tab, prow, pos - (k + 1u), scale, lane, top_l, tot_l, acc);
      kp_ptr += 2u * V2D_D;
      vp_ptr += 2u * V2D_D;
      k += 2u;
    }
    if (k < seg_end) {
      const float4 k0 = float4(*(const device bfloat4*)kp_ptr);
      const float4 v0 = float4(*(const device bfloat4*)vp_ptr);
      v2d_step1_r0(k0, v0, qv, tab, prow, pos - k, scale, lane, top_l, tot_l, acc);
    }
    kp = seg_end;
    phys = 0u;
  }
}

// Two-row 1-chunk accumulation into registers sharing every K/V load in [sh_from, sh_to) (6-lane SFU, 2x unrolled).
inline void v2d_accum_pair(const device bfloat* kc, const device bfloat* vc, const device bfloat* tab,
                           const thread float4 (&q0)[3], const thread float4 (&q1)[3],
                           uint pos0, uint pos1, uint ring, size_t prow0, size_t prow1, uint kvh,
                           uint from0, uint to0, uint from1, uint to1, float scale, uint lane,
                           thread float& top_l, thread float& tot_l,
                           thread float4 (&acc0)[3], thread float4 (&acc1)[3]) {
  const size_t head = size_t(kvh) * ring * V2D_D;
  acc0[0] = float4(0.0f); acc0[1] = float4(0.0f); acc0[2] = float4(0.0f);
  acc1[0] = float4(0.0f); acc1[1] = float4(0.0f); acc1[2] = float4(0.0f);
  top_l = -INFINITY; tot_l = 0.0f;
  const uint sh_from = max(from0, from1), sh_to = min(to0, to1);
  if (sh_from >= sh_to) {
    for (uint kp = from0; kp < to0; ++kp) {
      const size_t at = head + size_t(kp % ring) * V2D_D + lane * 4u;
      v2d_step1_r0(float4(*(const device bfloat4*)(kc + at)), float4(*(const device bfloat4*)(vc + at)),
                   q0, tab, prow0, pos0 - kp, scale, lane, top_l, tot_l, acc0);
    }
    for (uint kp = from1; kp < to1; ++kp) {
      const size_t at = head + size_t(kp % ring) * V2D_D + lane * 4u;
      v2d_step1_r1(float4(*(const device bfloat4*)(kc + at)), float4(*(const device bfloat4*)(vc + at)),
                   q1, tab, prow1, pos1 - kp, scale, lane, top_l, tot_l, acc1);
    }
    return;
  }
  for (uint kp = from0; kp < sh_from; ++kp) {
    const size_t at = head + size_t(kp % ring) * V2D_D + lane * 4u;
    v2d_step1_r0(float4(*(const device bfloat4*)(kc + at)), float4(*(const device bfloat4*)(vc + at)),
                 q0, tab, prow0, pos0 - kp, scale, lane, top_l, tot_l, acc0);
  }
  for (uint kp = from1; kp < sh_from; ++kp) {
    const size_t at = head + size_t(kp % ring) * V2D_D + lane * 4u;
    v2d_step1_r1(float4(*(const device bfloat4*)(kc + at)), float4(*(const device bfloat4*)(vc + at)),
                 q1, tab, prow1, pos1 - kp, scale, lane, top_l, tot_l, acc1);
  }
  uint kp = sh_from;
  uint phys = sh_from % ring;
  while (kp < sh_to) {
    const uint seg_len = min(sh_to - kp, ring - phys);
    const uint seg_end = kp + seg_len;
    const device bfloat* kp_ptr = kc + head + size_t(phys) * V2D_D + lane * 4u;
    const device bfloat* vp_ptr = vc + head + size_t(phys) * V2D_D + lane * 4u;
    uint k = kp;
    while (k + 1u < seg_end) {
      const float4 k0 = float4(*(const device bfloat4*)kp_ptr);
      const float4 v0 = float4(*(const device bfloat4*)vp_ptr);
      const float4 k1 = float4(*(const device bfloat4*)(kp_ptr + V2D_D));
      const float4 v1 = float4(*(const device bfloat4*)(vp_ptr + V2D_D));
      v2d_step2(k0, v0, q0, q1, tab, prow0, prow1, pos0 - k, pos1 - k, scale, lane, top_l, tot_l, acc0, acc1);
      v2d_step2(k1, v1, q0, q1, tab, prow0, prow1, pos0 - (k + 1u), pos1 - (k + 1u), scale, lane, top_l, tot_l, acc0, acc1);
      kp_ptr += 2u * V2D_D;
      vp_ptr += 2u * V2D_D;
      k += 2u;
    }
    if (k < seg_end) {
      const float4 k0 = float4(*(const device bfloat4*)kp_ptr);
      const float4 v0 = float4(*(const device bfloat4*)vp_ptr);
      v2d_step2(k0, v0, q0, q1, tab, prow0, prow1, pos0 - k, pos1 - k, scale, lane, top_l, tot_l, acc0, acc1);
    }
    kp = seg_end;
    phys = 0u;
  }
  for (uint k = sh_to; k < to0; ++k) {
    const size_t at = head + size_t(k % ring) * V2D_D + lane * 4u;
    v2d_step1_r0(float4(*(const device bfloat4*)(kc + at)), float4(*(const device bfloat4*)(vc + at)),
                 q0, tab, prow0, pos0 - k, scale, lane, top_l, tot_l, acc0);
  }
  for (uint k = sh_to; k < to1; ++k) {
    const size_t at = head + size_t(k % ring) * V2D_D + lane * 4u;
    v2d_step1_r1(float4(*(const device bfloat4*)(kc + at)), float4(*(const device bfloat4*)(vc + at)),
                 q1, tab, prow1, pos1 - k, scale, lane, top_l, tot_l, acc1);
  }
}

// Bit-exact single-chunk merge + sink + sigmoid gate in registers for 3 heads (lanes lane_base..lane_base+2 hold to
inline void v2d_direct1_finish(const thread float4 (&acc)[3], float top_l, float tot_l, uint lane_base,
                               const device bfloat* sink, const device bfloat* gate, device bfloat* out,
                               size_t prow, uint lane) {
  float x_s = 0.0f, y0_s = 0.0f, a0_s = 0.0f, den_s = 1.0f;
  if (lane >= lane_base && lane < lane_base + 3u) {
    const uint g = lane - lane_base;
    const float mn = max(-INFINITY, top_l);
    x_s = precise::exp2(-INFINITY - mn);
    y0_s = precise::exp2(top_l - mn);
    const float ll = 0.0f * x_s + tot_l * y0_s;
    const float sk = float(sink[prow + g]) * V2D_LOG2E;
    const float mf = max(mn, sk);
    a0_s = precise::exp2(mn - mf);
    den_s = ll * a0_s + precise::exp2(sk - mf);
  }
  for (uint g = 0u; g < 3u; ++g) {
    const ushort src = ushort(lane_base + g);
    const float x = simd_broadcast(x_s, src);
    const float y0 = simd_broadcast(y0_s, src);
    const float a0 = simd_broadcast(a0_s, src);
    const float denom = simd_broadcast(den_s, src);
    const size_t rh = prow + g;
    const float4 oo = float4(0.0f) * x + acc[g] * y0;
    const float4 gv = float4(*(const device bfloat4*)(gate + rh * V2D_D + lane * 4u));
    bfloat4 res;
    for (uint i = 0u; i < 4u; ++i) {
      const float yi = oo[i] * a0 / denom;
      res[i] = bfloat(yi * (1.0f / (1.0f + precise::exp(-gv[i]))));
    }
    *(device bfloat4*)(out + rh * V2D_D + lane * 4u) = res;
  }
}

inline void v2d_direct1_r1(const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
                           const device bfloat* tab, const device bfloat* sink, const device bfloat* gate,
                           device bfloat* out, uint pos, uint ring, uint row, uint kvh,
                           constant InkV2dAttnArgs& a, uint lane) {
  const uint chunk = a.chunk ? a.chunk : v2d_decode_chunk(pos, a.chunks, a.chunk_max);
  const uint lo = a.window && pos + 1u > a.window ? pos + 1u - a.window : 0u;
  const uint first = a.window ? lo / chunk : a.c0;
  const uint from = max(lo, first * chunk), to = min(pos + 1u, (first + 1u) * chunk);
  const size_t prow = size_t(row) * a.heads + size_t(kvh) * 3u;
  float4 qv[3];
  for (uint g = 0u; g < 3u; ++g) qv[g] = float4(*(const device bfloat4*)(q + (prow + g) * V2D_D + lane * 4u));
  float4 acc[3];
  float top_l, tot_l;
  v2d_accum_r1(kc, vc, tab, qv, pos, ring, prow, kvh, from, to, a.scale, lane, top_l, tot_l, acc);
  v2d_direct1_finish(acc, top_l, tot_l, 0u, sink, gate, out, prow, lane);
}

inline void v2d_direct1_pair(const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
                             const device bfloat* tab, const device bfloat* sink, const device bfloat* gate,
                             device bfloat* out, const device int* rpos, uint ring, uint r0, uint has_r1,
                             uint kvh, constant InkV2dAttnArgs& a, uint lane) {
  const uint pos0 = uint(rpos[r0]);
  if (has_r1 == 0u) {
    v2d_direct1_r1(q, kc, vc, tab, sink, gate, out, pos0, ring, r0, kvh, a, lane);
    return;
  }
  const uint r1 = r0 + 1u;
  const uint pos1 = uint(rpos[r1]);
  const uint chunk0 = a.chunk ? a.chunk : v2d_decode_chunk(pos0, a.chunks, a.chunk_max);
  const uint chunk1 = a.chunk ? a.chunk : v2d_decode_chunk(pos1, a.chunks, a.chunk_max);
  const uint lo0 = a.window && pos0 + 1u > a.window ? pos0 + 1u - a.window : 0u;
  const uint lo1 = a.window && pos1 + 1u > a.window ? pos1 + 1u - a.window : 0u;
  const uint first0 = a.window ? lo0 / chunk0 : a.c0;
  const uint first1 = a.window ? lo1 / chunk1 : a.c0;
  const uint from0 = max(lo0, first0 * chunk0), to0 = min(pos0 + 1u, (first0 + 1u) * chunk0);
  const uint from1 = max(lo1, first1 * chunk1), to1 = min(pos1 + 1u, (first1 + 1u) * chunk1);
  const size_t prow0 = size_t(r0) * a.heads + size_t(kvh) * 3u;
  const size_t prow1 = size_t(r1) * a.heads + size_t(kvh) * 3u;
  float4 q0[3], q1[3];
  for (uint g = 0u; g < 3u; ++g) {
    q0[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * V2D_D + lane * 4u));
    q1[g] = float4(*(const device bfloat4*)(q + (prow1 + g) * V2D_D + lane * 4u));
  }
  float4 acc0[3], acc1[3];
  float top_l, tot_l;
  v2d_accum_pair(kc, vc, tab, q0, q1, pos0, pos1, ring, prow0, prow1, kvh, from0, to0, from1, to1, a.scale, lane,
                 top_l, tot_l, acc0, acc1);
  v2d_direct1_finish(acc0, top_l, tot_l, 0u, sink, gate, out, prow0, lane);
  v2d_direct1_finish(acc1, top_l, tot_l, 3u, sink, gate, out, prow1, lane);
}

// 4-SG single-row wave-folded direct4 fallback when rows cannot share chunks (reuses caller TG).
inline void v2d_direct4_r1(const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
                           const device bfloat* tab, const device bfloat* sink, const device bfloat* gate,
                           device bfloat* out, uint pos, uint ring, uint row, uint kvh,
                           constant InkV2dAttnArgs& a, uint sg, uint lane,
                           threadgroup float (&tg_o)[4][3][V2D_D], threadgroup float2 (&tg_ml)[4][3],
                           threadgroup float2 (&tg_xy)[4][3], threadgroup float2 (&tg_acc_ml)[2][3]) {
  const uint chunk = a.chunk ? a.chunk : v2d_decode_chunk(pos, a.chunks, a.chunk_max);
  const uint lo = a.window && pos + 1u > a.window ? pos + 1u - a.window : 0u;
  const uint first = a.window ? lo / chunk : a.c0;
  const uint n_chk = pos / chunk - first + 1u;
  const size_t prow = size_t(row) * a.heads + size_t(kvh) * 3u;
  const uint d = sg * 32u + lane;
  float4 qv[3];
  for (uint g = 0u; g < 3u; ++g) qv[g] = float4(*(const device bfloat4*)(q + (prow + g) * V2D_D + lane * 4u));
  if (d < 3u) tg_acc_ml[0][d] = float2(-INFINITY, 0.0f);
  float oo[3] = { 0.0f, 0.0f, 0.0f };
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint wave = 0u; wave < n_chk; wave += 4u) {
    const uint take = min(4u, n_chk - wave);
    if (sg < take) {
      const uint c = first + wave + sg;
      const uint from = max(lo, c * chunk), to = min(pos + 1u, (c + 1u) * chunk);
      float4 acc[3];
      float top_l, tot_l;
      v2d_accum_r1(kc, vc, tab, qv, pos, ring, prow, kvh, from, to, a.scale, lane, top_l, tot_l, acc);
      if (lane < 3u) tg_ml[sg][lane] = float2(top_l, tot_l);
      for (uint g = 0u; g < 3u; ++g) *(threadgroup float4*)(&tg_o[sg][g][lane * 4u]) = acc[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 3u) {
      float mm = tg_acc_ml[0][d].x, ll = tg_acc_ml[0][d].y;
      for (uint s = 0u; s < take; ++s) {
        const float2 ml = tg_ml[s][d];
        const float mn = max(mm, ml.x);
        const float x = precise::exp2(mm - mn), y = precise::exp2(ml.x - mn);
        ll = ll * x + ml.y * y;
        mm = mn;
        tg_xy[s][d] = float2(x, y);
      }
      tg_acc_ml[0][d] = float2(mm, ll);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < take; ++s) {
      for (uint g = 0u; g < 3u; ++g) {
        const float2 xy = tg_xy[s][g];
        oo[g] = oo[g] * xy.x + tg_o[s][g][d] * xy.y;
      }
    }
    if (wave + 4u < n_chk) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint g = 0u; g < 3u; ++g) {
    const size_t rh = prow + g;
    const float2 acc_ml = tg_acc_ml[0][g];
    const float sk = float(sink[rh]) * V2D_LOG2E;
    const float mf = max(acc_ml.x, sk);
    const float a0 = precise::exp2(acc_ml.x - mf);
    const float y = oo[g] * a0 / (acc_ml.y * a0 + precise::exp2(sk - mf));
    const float gv = float(gate[rh * V2D_D + d]);
    out[rh * V2D_D + d] = bfloat(y * (1.0f / (1.0f + precise::exp(-gv))));
  }
}
