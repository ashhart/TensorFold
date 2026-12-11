// Nemotron-Labs Dory 1.0 nGPT glue on Metal: exact L2 norms, slerp residual, RoPE+L2 QK, fused EXL3 rot+glue, EX...
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

#ifndef DORY_DH
#define DORY_DH 256
#endif

#define DORY_UNROLL_4 _Pragma("clang loop unroll(full)")

struct dory_args {
  uint rows, width, extra, stride;
  float scale, eps;
};

struct dory_embed_exl3_args {
  uint rows, width, halves, codebook;
};

struct dory_qk_args {
  uint rows, heads, kv_heads, head_dim;
  uint pos, ring, q_stride, kv_stride;
  float eps;
  uint row_off;
  uint split_k;
  uint plane_rows;
};

struct dory_vec_args {
  uint rows, pos, heads, groups;
  uint ring, window, blocks, chunk;
  uint first;
  float scale;
  float eps;
};

struct dory_seg_desc {
  ulong k_ptr;
  ulong v_ptr;
  uint p0;
  uint rows;
  uint row_off;
  uint ring;
  uint first;
  uint blocks;
  uint chunk;
  uint pad;
};

struct dory_qk_batch_args {
  uint heads, kv_heads, head_dim, q_stride;
  uint kv_stride, n_segs;
  float eps;
  uint split_k;
  uint plane_rows;
  uint pad;
};

struct dory_vec_batch_args {
  uint heads, groups, window, max_blocks;
  uint n_segs, row_stride;
  float scale;
  float eps;
};

struct dory_fused_attn_gate_args {
  uint total_rows, heads, kv_heads, window;
  uint n_segs, split_k, plane_rows, pad;
  float scale, eps;
  ulong q_f_off, k_f_off, v_f_off, g_f_off;
  uint row_off[8];
  uint rows[8];
  uint pos[8];
  uint ring[8];
  uint chunk[8];
  uint first[8];
  ulong v_elem_off[8];
};

// 1 / sqrt(sum(x^2) + eps) across a 256-thread group: simd_sum per warp, then ordered sum of 8 warps.
inline float dory_inv_l2(float sum, float eps, uint tid, threadgroup float* part) {
  sum = simd_sum(sum);
  if ((tid & 31u) == 0u) part[tid >> 5] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return precise::divide(1.0f, precise::sqrt(total + eps));
}

// Single-barrier L2 inverse norm across n_sgs simdgroups (caller must not reuse part before next barrier).
inline float dory_inv_l2_sgs(float sum, float eps, uint sg, uint lane, uint n_sgs, threadgroup float* part) {
  sum = simd_sum(sum);
  if (lane == 0u) part[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = simd_sum(lane < n_sgs ? part[lane] : 0.0f);
  return precise::divide(1.0f, precise::sqrt(total + eps));
}

// Contiguous BF16 copy (rows * width elements) inside a compute encoder without a blit switch.
[[kernel]] void tf_dory_copy_bf16(const device bfloat* src [[buffer(0)]],
                                  constant dory_args& a [[buffer(1)]],
                                  device bfloat* dst [[buffer(2)]],
                                  uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const size_t at = (size_t)p.y * a.width + p.x;
  dst[at] = src[at];
}

// Copy h [rows, width] into interleaved taps [rows, extra(num_taps), width] at tap slot `stride`.
[[kernel]] void tf_dory_tap_bf16(const device bfloat* src [[buffer(0)]],
                                 constant dory_args& a [[buffer(1)]],
                                 device bfloat* dst [[buffer(2)]],
                                 uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  dst[((size_t)p.y * a.extra + a.stride) * a.width + p.x] = src[(size_t)p.y * a.width + p.x];
}

struct dory_kv_copy_args {
  uint p0, rows, kv_dim, n_caches;
};

struct dory_kv_copy_pair {
  ulong src_k_el, dst_k_el, src_v_el, dst_v_el;
  uint ring, pad;
};

// Copy [p0 .. p0 + rows) K and V across output caches from r2 slots into isolated r1 output slots.
[[kernel]] void tf_dory_copy_r1_out_kv(device bfloat* kv [[buffer(0)]],
                                       constant dory_kv_copy_args& a [[buffer(1)]],
                                       constant dory_kv_copy_pair* pairs [[buffer(2)]],
                                       uint3 p [[thread_position_in_grid]]) {
  const uint col = p.x, r = p.y, z = p.z;
  const uint ci = z >> 1u;
  const bool is_v = (z & 1u) != 0u;
  if (col >= a.kv_dim || r >= a.rows || ci >= a.n_caches) return;
  const dory_kv_copy_pair pr = pairs[ci];
  const size_t pos = pr.ring ? ((size_t)(a.p0 + r) % pr.ring) : (size_t)(a.p0 + r);
  const size_t el = pos * a.kv_dim + col;
  const size_t src = (is_v ? pr.src_v_el : pr.src_k_el) + el;
  const size_t dst = (is_v ? pr.dst_v_el : pr.dst_k_el) + el;
  kv[dst] = kv[src];
}

// Splice precomputed BF16 embeddings [rows, width] into h [rows, width] where mask[row] != 0 (or all rows if ext...
[[kernel]] void tf_dory_splice_embeds_bf16(const device bfloat* src [[buffer(0)]],
                                           const device uchar* mask [[buffer(1)]],
                                           constant dory_args& a [[buffer(2)]],
                                           device bfloat* dst [[buffer(3)]],
                                           uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  if (a.extra != 0u && mask[p.y] == 0u) return;
  const size_t at = (size_t)p.y * a.width + p.x;
  dst[at] = src[at];
}

// BF16 embedding lookup: R[r, col] = E[ids[r], col].
[[kernel]] void tf_dory_embed_bf16(const device uint* ids [[buffer(0)]],
                                   const device bfloat* E [[buffer(1)]],
                                   constant dory_args& a [[buffer(2)]],
                                   device bfloat* R [[buffer(3)]],
                                   uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  R[(size_t)p.y * a.width + p.x] = E[(size_t)ids[p.y] * a.width + p.x];
}

// Exact EXL3 codebook value matching core/exl3_projection.metal and core/exl3_format.zig.
inline half dory_exl3_value(ushort state, uint codebook) {
  uint x = uint(state) * (codebook == 2u ? 0x83DCD12Du : codebook == 1u ? 0xCBAC1FEDu : 89226354u);
  if (codebook == 2u) {
    const uint h = 1024u + (x & 255u) + ((x >> 8u) & 255u) + ((x >> 16u) & 255u) + (x >> 24u);
    return half(fma(float(h), float(as_type<half>(ushort(0x1EEEu))), float(as_type<half>(ushort(0xC931u)))));
  }
  if (codebook == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16u))));
}

// 128-point Sylvester FWHT across 32 lanes (each lane holds lane, lane+32, lane+64, lane+96).
inline void dory_fwht128(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d <<= 1u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b;
  v[1] = a - b;
  v[2] = c + d;
  v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g;
  v[1] = f + h;
  v[2] = e - g;
  v[3] = f - h;
}

// Row-local EXL3 embedding lookup: one simdgroup per (128-element block, row), matching decodeExl3EmbedRowF32.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_embed_exl3(
    const device uint* ids [[buffer(0)]],
    const device ushort* trellis [[buffer(1)]],
    const device half* suh [[buffer(2)]],
    const device half* svh [[buffer(3)]],
    constant dory_embed_exl3_args& a [[buffer(4)]],
    device bfloat* R [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tg.x, row = tg.y;
  if (blk * 128u >= a.width || row >= a.rows) return;
  const uint tok = ids[row];
  const uint tr = tok >> 4u;
  const uint r = tok & 15u;
  const uint tc_total = a.width >> 4u;
  const uint words = a.halves * 8u;
  const uint ring = 128u * a.halves;
  const uint nw = 4u * a.halves;
  float v[4];
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = blk * 128u + lane + 32u * j;
    const uint tc = col >> 4u;
    const uint c = col & 15u;
    const device ushort* tile = trellis + ((size_t)tr * tc_total + tc) * words;
    const uint l = ((c & 7u) << 2u) | ((r >> 1u) & 3u);
    const uint e = ((c >> 3u) << 2u) | ((r >> 3u) << 1u) | (r & 1u);
    const uint p = (l << 3u) | e;
    const uint end = ((p + 1u) * a.halves - ((a.halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1u;
    const uint start = (end + ring - 16u) % ring;
    const uint wi = start >> 5u;
    const uint off = start & 31u;
    const uint next = (wi + 1u == nw) ? 0u : (wi + 1u);
    const uint w0 = uint(tile[2u * wi]) | (uint(tile[2u * wi + 1u]) << 16u);
    const uint w1 = uint(tile[2u * next]) | (uint(tile[2u * next + 1u]) << 16u);
    const uint shifted = (off == 0u) ? (w0 >> 16u)
                       : (off <= 16u ? ((w0 << off) >> 16u)
                                     : (((w0 << off) | (w1 >> (32u - off))) >> 16u));
    v[j] = float(dory_exl3_value(ushort(shifted), a.codebook));
  }
  dory_fwht128(v, lane);
  const float inv_sqrt128 = 0.08838834764831845f;
  const float su = float(suh[tok]);
  device bfloat* dst = R + (size_t)row * a.width + blk * 128u;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = blk * 128u + lane + 32u * j;
    dst[lane + 32u * j] = bfloat((v[j] * inv_sqrt128) * float(svh[col]) * su);
  }
}

// y = bf16(s / sqrt(sum(s^2) + eps)), s = (a.extra != 0) ? bf16(x + r) : x; zero stack spill, exact FP32 sum order.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_l2_rows(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* r [[buffer(1)]],
    constant dory_args& a [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[8];
  const size_t base = (size_t)row * a.width;
  const bool add_r = a.extra != 0u;
  float sum = 0.0f;
  for (uint i = tid; i < a.width; i += 256u) {
    float xv = float(x[base + i]);
    if (add_r) xv = float(bfloat(xv + float(r[base + i])));
    sum = fma(xv, xv, sum);
  }
  const float inv = dory_inv_l2(sum, a.eps, tid, part);
  for (uint i = tid; i < a.width; i += 256u) {
    float xv = float(x[base + i]);
    if (add_r) xv = float(bfloat(xv + float(r[base + i])));
    y[base + i] = bfloat(xv * inv);
  }
}

// h = bf16(l2(a + lr * (b - a))), a = bf16(l2(res)), b = bf16(l2(out)), lr = |alpha * scale|.
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_slerp_rows(
    const device bfloat* res [[buffer(0)]],
    const device bfloat* out [[buffer(1)]],
    const device bfloat* alpha [[buffer(2)]],
    constant dory_args& a [[buffer(3)]],
    device bfloat* h [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const size_t base = (size_t)row * a.width;
  if (a.width >= 128u && (a.width & 127u) == 0u && a.width <= 4096u) {
    threadgroup float part_a[32], part_b[32], part_z[32];
    const uint chunks = a.width / 128u;
    const uint cbase = sg * 128u;
    float xa[4], xb[4];
    float sa = 0.0f, sb = 0.0f;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      xa[j] = float(res[base + col]);
      xb[j] = float(out[base + col]);
      sa = fma(xa[j], xa[j], sa);
      sb = fma(xb[j], xb[j], sb);
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (lane == 0u) {
      part_a[sg] = sa;
      part_b[sg] = sb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ta = 0.0f, tb = 0.0f;
    for (uint s = 0u; s < chunks; ++s) {
      ta += part_a[s];
      tb += part_b[s];
    }
    const float ia = precise::divide(1.0f, precise::sqrt(ta + a.eps));
    const float ib = precise::divide(1.0f, precise::sqrt(tb + a.eps));
    float zv[4];
    float sz = 0.0f;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      const float na = float(bfloat(xa[j] * ia));
      const float nb = float(bfloat(xb[j] * ib));
      const float lr = fabs(float(alpha[col]) * a.scale);
      zv[j] = na + lr * (nb - na);
      sz = fma(zv[j], zv[j], sz);
    }
    const float iz = dory_inv_l2_sgs(sz, a.eps, sg, lane, chunks, part_z);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      h[base + col] = bfloat(zv[j] * iz);
    }
    return;
  }
  threadgroup float part[8];
  float sa = 0.0f, sb = 0.0f;
  for (uint i = tid; i < a.width; i += 256u) {
    const float xa = float(res[base + i]);
    const float xb = float(out[base + i]);
    sa = fma(xa, xa, sa);
    sb = fma(xb, xb, sb);
  }
  const float ia = dory_inv_l2(sa, a.eps, tid, part);
  const float ib = dory_inv_l2(sb, a.eps, tid, part);
  float sz = 0.0f;
  for (uint i = tid; i < a.width; i += 256u) {
    const float na = float(bfloat(float(res[base + i]) * ia));
    const float nb = float(bfloat(float(out[base + i]) * ib));
    const float lr = fabs(float(alpha[i]) * a.scale);
    const float z = na + lr * (nb - na);
    sz = fma(z, z, sz);
  }
  const float iz = dory_inv_l2(sz, a.eps, tid, part);
  for (uint i = tid; i < a.width; i += 256u) {
    const float na = float(bfloat(float(res[base + i]) * ia));
    const float nb = float(bfloat(float(out[base + i]) * ib));
    const float lr = fabs(float(alpha[i]) * a.scale);
    const float z = na + lr * (nb - na);
    h[base + i] = bfloat(z * iz);
  }
}

// Per-head rotate-half RoPE -> bf16 -> L2 norm -> (for Q: bf16 -> * qs -> bf16; for K: bf16 into cache + copy V).
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_qk_rope_l2(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    const device float* inv [[buffer(3)]],
    const device float* qs [[buffer(4)]],
    constant dory_qk_args& a [[buffer(5)]],
    device bfloat* QN [[buffer(6)]],
    device bfloat* KC [[buffer(7)]],
    device bfloat* VC [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  const uint dh = a.head_dim;
  const uint half_dh = dh >> 1u;
  const device bfloat* src = is_q ? (Q + (size_t)row * a.q_stride + (size_t)head * dh)
                                  : (K + (size_t)row * a.kv_stride + (size_t)head * dh);
  const float position = float(a.pos + row);
  float y0[4], y1[4];
  float ss = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    if (d < half_dh) {
      const float x0 = float(src[d]);
      const float x1 = float(src[d + half_dh]);
      const float ang = position * inv[d];
      const float c = precise::cos(ang);
      const float sn = precise::sin(ang);
      const float r0 = float(bfloat(x0 * c - x1 * sn));
      const float r1 = float(bfloat(x1 * c + x0 * sn));
      y0[j] = r0;
      y1[j] = r1;
      ss = fma(r0, r0, ss);
      ss = fma(r1, r1, ss);
    } else {
      y0[j] = 0.0f;
      y1[j] = 0.0f;
    }
  }
  const float inv_n = precise::divide(1.0f, precise::sqrt(simd_sum(ss) + a.eps));
  if (is_q) {
    device bfloat* dst = QN + ((size_t)row * a.heads + head) * dh;
    const device float* qsh = qs + (size_t)head * dh;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint d = lane + 32u * j;
      if (d < half_dh) {
        dst[d] = bfloat(qsh[d] * float(bfloat(y0[j] * inv_n)));
        dst[d + half_dh] = bfloat(qsh[d + half_dh] * float(bfloat(y1[j] * inv_n)));
      }
    }
    return;
  }
  const size_t slot = a.ring ? ((size_t)(a.pos + row) % a.ring) : (size_t)(a.pos + row);
  const size_t kvw = (size_t)a.kv_heads * dh;
  device bfloat* kc = KC + slot * kvw + (size_t)head * dh;
  device bfloat* vc = VC + slot * kvw + (size_t)head * dh;
  const device bfloat* vsrc = V + (size_t)row * a.kv_stride + (size_t)head * dh;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    if (d < half_dh) {
      kc[d] = bfloat(y0[j] * inv_n);
      kc[d + half_dh] = bfloat(y1[j] * inv_n);
      vc[d] = vsrc[d];
      vc[d + half_dh] = vsrc[d + half_dh];
    }
  }
}

// Fused EXL3 rotate_out(q, k, v) + qk_rope_l2 for DH == 256 (two 128-point Hadamard blocks per head), 0-ULP exact.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_dory_rope_tables(
    const device float* inv0 [[buffer(0)]],
    const device float* inv1 [[buffer(1)]],
    constant dory_args& a [[buffer(2)]],
    device float* cs0 [[buffer(3)]],
    device float* cs1 [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, mode = tg.y;
  if (row >= a.rows || tid >= a.width) return;
  const float position = float(a.extra + row);
  const device float* inv = (mode == 0u) ? inv0 : inv1;
  device float* dst = ((mode == 0u) ? cs0 : cs1) + (size_t)(a.stride + row) * (2u * a.width);
  const float ang = position * inv[tid];
  dst[tid] = precise::cos(ang);
  dst[a.width + tid] = precise::sin(ang);
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_dory_rope_tables_batch(
    const device float* inv0 [[buffer(0)]],
    const device float* inv1 [[buffer(1)]],
    constant uint* pos_rows [[buffer(2)]],
    constant dory_args& a [[buffer(3)]],
    device float* cs0 [[buffer(4)]],
    device float* cs1 [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, mode = tg.y;
  if (row >= a.rows || tid >= a.width) return;
  const float position = float(pos_rows[row]);
  const device float* inv = (mode == 0u) ? inv0 : inv1;
  device float* dst = ((mode == 0u) ? cs0 : cs1) + (size_t)row * (2u * a.width);
  const float ang = position * inv[tid];
  dst[tid] = precise::cos(ang);
  dst[a.width + tid] = precise::sin(ang);
}

inline void dory_sk_load4(thread float (&dst)[4], const device float* base, size_t plane, uint split_k) {
  if (split_k <= 1u) {
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) dst[j] = base[32u * j];
  } else if (split_k == 2u) {
    const device float* s1 = base + plane;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint off = 32u * j;
      dst[j] = base[off] + s1[off];
    }
  } else if (split_k == 4u) {
    const device float* s1 = base + plane;
    const device float* s2 = s1 + plane;
    const device float* s3 = s2 + plane;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint off = 32u * j;
      dst[j] = ((base[off] + s1[off]) + s2[off]) + s3[off];
    }
  } else if (split_k == 8u) {
    const device float* s1 = base + plane;
    const device float* s2 = s1 + plane;
    const device float* s3 = s2 + plane;
    const device float* s4 = s3 + plane;
    const device float* s5 = s4 + plane;
    const device float* s6 = s5 + plane;
    const device float* s7 = s6 + plane;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint off = 32u * j;
      dst[j] = ((base[off] + s1[off]) + (s2[off] + s3[off])) +
               ((s4[off] + s5[off]) + (s6[off] + s7[off]));
    }
  } else {
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint off = 32u * j;
      float acc = base[off];
      for (uint s = 1u; s < split_k; ++s) acc += base[s * plane + off];
      dst[j] = acc;
    }
  }
}
