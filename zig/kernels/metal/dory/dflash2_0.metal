// Dory 1.0 2DSD-DFlash NVFP4 drafter glue on Metal: RMSNorm, mask fill, Q/K norm+RoPE, block SDPA, SwiGLU.
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

#ifndef DORY_DF_DH
#define DORY_DF_DH 256
#endif

#define DORY_DF_UNROLL_4 _Pragma("clang loop unroll(full)")

struct dory_df_norm_args {
  uint rows, width, add;
  float eps;
  float global;
  uint sk;
  uint compact_blk;
  uint pad;
};

struct dory_df_qk_args {
  uint rows, heads, kv_heads, head_dim;
  uint pos, ring, q_stride, kv_stride;
  float eps;
  uint pad;
};

struct dory_df_vec_args {
  uint rows, pos, heads, groups;
  uint ring, window, blocks, chunk;
  uint first;
  float scale;
  uint hi, floor;
};

struct dory_df_tap_seg {
  ulong src_ptr;
  uint rows;
  uint row_off;
};

struct dory_df_gather_args {
  uint width4, n_segs, pad0, pad1;
};

struct dory_df_kv_seg {
  ulong k_ptr;
  ulong v_ptr;
  uint p0;
  uint rows;
  uint row_off;
  uint pad;
};

struct dory_df_blk_desc {
  ulong k_ptr;
  ulong v_ptr;
  uint anchor;
  uint hi;
  uint floor_k;
  uint first;
  uint blocks;
  uint row_base;
};

struct dory_df_qk_batch_args {
  uint rows, heads, kv_heads, head_dim;
  uint ring, q_stride, kv_stride, n_blocks;
  float eps;
  uint pad;
};

struct dory_df_vec_batch_args {
  uint rows, heads, groups, ring;
  uint chunk, max_blocks, n_blocks, row_stride;
  float scale;
  uint pad;
};

// Optional fused residual add (when add != 0: resid[r, i] = bf16(resid + delta)) + RMSNorm -> out.
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_df_rmsnorm(
    device bfloat* resid [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* weight [[buffer(2)]],
    constant dory_df_norm_args& a [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    const device float* sk4 [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint blk_sz = a.compact_blk;
  const uint total_out = (blk_sz > 0u) ? ((a.rows / blk_sz) * (blk_sz - 1u)) : a.rows;
  if (row >= total_out) return;
  const uint src_row = (blk_sz > 0u) ? ((row / (blk_sz - 1u)) * blk_sz + (row % (blk_sz - 1u)) + 1u) : row;
  const size_t src_base = (size_t)src_row * a.width;
  const size_t dst_base = (size_t)row * a.width;
  if ((a.width & 127u) == 0u && a.width <= 4096u) {
    threadgroup float part[32];
    const uint n_sgs = a.width >> 7u;
    const uint i4 = tid << 2u;
    float4 xv;
    if (a.add == 2u || a.add == 3u) {
      const size_t plane = (size_t)a.rows * a.width;
      const device float* p0 = sk4 + src_base + i4;
      const uint n_sk = (a.sk == 0u) ? 4u : a.sk;
      float4 sum4;
      if (n_sk == 4u) {
        const float4 s0 = *(const device float4*)p0;
        const float4 s1 = *(const device float4*)(p0 + plane);
        const float4 s2 = *(const device float4*)(p0 + 2u * plane);
        const float4 s3 = *(const device float4*)(p0 + 3u * plane);
        sum4 = ((s0 + s1) + s2) + s3;
      } else if (n_sk == 8u) {
        const float4 s0 = *(const device float4*)p0;
        const float4 s1 = *(const device float4*)(p0 + plane);
        const float4 s2 = *(const device float4*)(p0 + 2u * plane);
        const float4 s3 = *(const device float4*)(p0 + 3u * plane);
        const float4 s4 = *(const device float4*)(p0 + 4u * plane);
        const float4 s5 = *(const device float4*)(p0 + 5u * plane);
        const float4 s6 = *(const device float4*)(p0 + 6u * plane);
        const float4 s7 = *(const device float4*)(p0 + 7u * plane);
        sum4 = (((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)));
      } else {
        sum4 = *(const device float4*)p0;
        for (uint k = 1u; k < n_sk; ++k) sum4 += *(const device float4*)(p0 + k * plane);
      }
      const float4 dv = float4(bfloat4(sum4 * a.global));
      if (a.add == 2u) {
        xv = float4(*(const device bfloat4*)(resid + src_base + i4));
        const bfloat4 sv = bfloat4(xv + dv);
        *(device bfloat4*)(resid + src_base + i4) = sv;
        xv = float4(sv);
      } else {
        xv = dv;
      }
    } else if (a.add != 0u) {
      xv = float4(*(const device bfloat4*)(resid + src_base + i4));
      const float4 dv = float4(*(const device bfloat4*)(delta + src_base + i4));
      const bfloat4 sv = bfloat4(xv + dv);
      *(device bfloat4*)(resid + src_base + i4) = sv;
      xv = float4(sv);
    } else {
      xv = float4(*(const device bfloat4*)(resid + src_base + i4));
    }
    const float s = simd_sum(dot(xv, xv));
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint k = 0u; k < n_sgs; ++k) total += part[k];
    const float inv = precise::divide(1.0f, precise::sqrt(total / float(a.width) + a.eps));
    const float4 wv = float4(*(const device bfloat4*)(weight + i4));
    *(device bfloat4*)(out + dst_base + i4) = bfloat4((xv * inv) * wv);
    return;
  }
  threadgroup float part[8];
  float sum = 0.0f;
  for (uint i = tid; i < a.width; i += 256u) {
    float x = float(resid[src_base + i]);
    if (a.add != 0u) {
      x = float(bfloat(x + float(delta[src_base + i])));
      resid[src_base + i] = bfloat(x);
    }
    sum = fma(x, x, sum);
  }
  sum = simd_sum(sum);
  if ((tid & 31u) == 0u) part[tid >> 5] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = precise::divide(1.0f, precise::sqrt(total / float(a.width) + a.eps));
  for (uint i = tid; i < a.width; i += 256u) {
    out[dst_base + i] = bfloat(float(resid[src_base + i]) * inv * float(weight[i]));
  }
}

// Fill draft block(s): row 0 of each block copies anchors[block_idx]; rows 1..block-1 get mask_embedding.
[[kernel]] void tf_dory_df_mask_rows(const device bfloat* mask_emb [[buffer(0)]],
                                     constant dory_df_norm_args& a [[buffer(1)]],
                                     device bfloat* resid [[buffer(2)]],
                                     const device bfloat* anchors [[buffer(3)]],
                                     uint2 p [[thread_position_in_grid]]) {
  if ((a.width & 3u) == 0u) {
    const uint w4 = a.width >> 2u;
    if (p.x >= w4 || p.y >= a.rows) return;
    if (a.sk == 0u) {
      if (p.y == 0u) return;
      *(device bfloat4*)(resid + (size_t)p.y * a.width + (p.x << 2u)) =
          *(const device bfloat4*)(mask_emb + (p.x << 2u));
      return;
    }
    const uint blk = a.sk;
    const uint b_idx = p.y / blk;
    const uint r_in = p.y - b_idx * blk;
    *(device bfloat4*)(resid + (size_t)p.y * a.width + (p.x << 2u)) = (r_in == 0u)
        ? *(const device bfloat4*)(anchors + (size_t)b_idx * a.width + (p.x << 2u))
        : *(const device bfloat4*)(mask_emb + (p.x << 2u));
    return;
  }
  if (p.x >= a.width || p.y >= a.rows) return;
  if (a.sk == 0u) {
    if (p.y == 0u) return;
    resid[(size_t)p.y * a.width + p.x] = mask_emb[p.x];
    return;
  }
  const uint blk = a.sk;
  const uint b_idx = p.y / blk;
  const uint r_in = p.y - b_idx * blk;
  resid[(size_t)p.y * a.width + p.x] = (r_in == 0u) ? anchors[(size_t)b_idx * a.width + p.x] : mask_emb[p.x];
}

// Pack non-anchor rows (1..block-1 of each stream) from src[H * block, width] into dst[H * (block - 1), width].
[[kernel]] void tf_dory_df_pack_draft_rows(const device bfloat* src [[buffer(0)]],
                                           constant dory_df_norm_args& a [[buffer(1)]],
                                           device bfloat* dst [[buffer(2)]],
                                           uint2 p [[thread_position_in_grid]]) {
  const uint slots = a.sk - 1u;
  if ((a.width & 3u) == 0u) {
    const uint w4 = a.width >> 2u;
    if (p.x >= w4 || p.y >= a.rows) return;
    const uint b_idx = p.y / slots;
    const uint s_in = p.y - b_idx * slots;
    const uint src_row = b_idx * a.sk + 1u + s_in;
    *(device bfloat4*)(dst + (size_t)p.y * a.width + (p.x << 2u)) =
        *(const device bfloat4*)(src + (size_t)src_row * a.width + (p.x << 2u));
    return;
  }
  if (p.x >= a.width || p.y >= a.rows) return;
  const uint b_idx = p.y / slots;
  const uint s_in = p.y - b_idx * slots;
  const uint src_row = b_idx * a.sk + 1u + s_in;
  dst[(size_t)p.y * a.width + p.x] = src[(size_t)src_row * a.width + p.x];
}

// Copy `a.rows` tap rows of width `a.width` bf16 into `dst` starting at row `a.add` (batched multi-stream absorb).
[[kernel]] void tf_dory_df_copy_taps(const device bfloat* src [[buffer(0)]],
                                     constant dory_df_norm_args& a [[buffer(1)]],
                                     device bfloat* dst [[buffer(2)]],
                                     uint2 p [[thread_position_in_grid]]) {
  if ((a.width & 3u) == 0u) {
    const uint w4 = a.width >> 2u;
    if (p.x >= w4 || p.y >= a.rows) return;
    *(device bfloat4*)(dst + (size_t)(a.add + p.y) * a.width + (p.x << 2u)) =
        *(const device bfloat4*)(src + (size_t)p.y * a.width + (p.x << 2u));
    return;
  }
  if (p.x >= a.width || p.y >= a.rows) return;
  dst[(size_t)(a.add + p.y) * a.width + p.x] = src[(size_t)p.y * a.width + p.x];
}

// Per-head Qwen3 RMSNorm (q_norm / k_norm) -> rotate-half RoPE -> QN (for Q) or KV ring (for K + copy V).
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_df_qk_norm_rope(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    const device bfloat* q_norm [[buffer(3)]],
    const device bfloat* k_norm [[buffer(4)]],
    const device float* inv [[buffer(5)]],
    constant dory_df_qk_args& a [[buffer(6)]],
    device bfloat* QN [[buffer(7)]],
    device bfloat* KC [[buffer(8)]],
    device bfloat* VC [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  if (unit >= a.heads + 2u * a.kv_heads || row >= a.rows) return;
  const uint dh = a.head_dim;
  const uint half_dh = dh >> 1u;
  if (unit >= a.heads + a.kv_heads) {
    const uint head = unit - (a.heads + a.kv_heads);
    const size_t slot = a.ring ? ((size_t)(a.pos + row) % a.ring) : (size_t)(a.pos + row);
    const size_t kvw = (size_t)a.kv_heads * dh;
    device bfloat* vc = VC + slot * kvw + (size_t)head * dh;
    const device bfloat* vsrc = V + (size_t)row * a.kv_stride + (size_t)head * dh;
    if (dh == 256u) {
      *(device bfloat4*)(vc + 8u * lane) = *(const device bfloat4*)(vsrc + 8u * lane);
      *(device bfloat4*)(vc + 8u * lane + 4u) = *(const device bfloat4*)(vsrc + 8u * lane + 4u);
    } else {
      for (uint d = lane; d < dh; d += 32u) vc[d] = vsrc[d];
    }
    return;
  }
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  const device bfloat* src = is_q ? (Q + (size_t)row * a.q_stride + (size_t)head * dh)
                                  : (K + (size_t)row * a.kv_stride + (size_t)head * dh);
  const device bfloat* nw = is_q ? q_norm : k_norm;
  float x0[4], x1[4];
  float ss = 0.0f;
  DORY_DF_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    if (d < half_dh) {
      x0[j] = float(src[d]);
      x1[j] = float(src[d + half_dh]);
      ss = fma(x0[j], x0[j], ss);
      ss = fma(x1[j], x1[j], ss);
    } else {
      x0[j] = 0.0f;
      x1[j] = 0.0f;
    }
  }
  const float inv_rms = precise::divide(1.0f, precise::sqrt(simd_sum(ss) / float(dh) + a.eps));
  const float position = float(a.pos + row);
  device bfloat* dst = is_q
      ? (QN + ((size_t)row * a.heads + head) * dh)
      : (KC + (a.ring ? ((size_t)(a.pos + row) % a.ring) : (size_t)(a.pos + row)) * ((size_t)a.kv_heads * dh) + (size_t)head * dh);
  DORY_DF_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    if (d < half_dh) {
      const float n0 = float(bfloat(x0[j] * inv_rms * float(nw[d])));
      const float n1 = float(bfloat(x1[j] * inv_rms * float(nw[d + half_dh])));
      const float ang = position * inv[d];
      const float c = precise::cos(ang);
      const float sn = precise::sin(ang);
      dst[d] = bfloat(n0 * c - n1 * sn);
      dst[d + half_dh] = bfloat(n1 * c + n0 * sn);
    }
  }
}

// Non-causal block attention partials over keys [max(floor, block*chunk) .. min(hi, (block+1)*chunk)) into PM/PL...
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_df_attn_vec(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    constant dory_df_vec_args& a [[buffer(3)]],
    device float* PM [[buffer(4)]],
    device float* PL [[buffer(5)]],
    device float* PO [[buffer(6)]],
    device bfloat* O [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint DH = DORY_DF_DH;
  const uint head = tg.x, row = tg.y, block = a.first + tg.z;
  const uint G = a.heads / a.groups;
  const uint kv = head / G;
  if (head >= a.heads || row >= a.rows) return;
  const uint from = max(a.floor, block * a.chunk);
  const uint to = min(a.hi, (block + 1u) * a.chunk);
  const size_t ld = (size_t)a.groups * DH;
  const size_t slot = ((size_t)head * a.rows + row) * a.blocks + tg.z;
#if DORY_DF_DH == 256
  const device ushort* q_u = reinterpret_cast<const device ushort*>(Q + ((size_t)row * a.heads + head) * DH + 8u * lane);
  const device ushort* k_u = reinterpret_cast<const device ushort*>(K);
  const device ushort* v_u = reinterpret_cast<const device ushort*>(V);
  const float4 q0 = a.scale * as_type<float4>(uint4(*(const device ushort4*)q_u) << 16u);
  const float4 q1 = a.scale * as_type<float4>(uint4(*(const device ushort4*)(q_u + 4u)) << 16u);
  float4 acc0 = 0.0f, acc1 = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  const size_t kv_off = (size_t)kv * DH + 8u * lane;
  const uint safe_from = a.ring ? (from % a.ring) : from;
  uint cur = safe_from;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    float score[4];
    size_t ats[4];
    DORY_DF_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = i0 + u < to;
      const size_t at = (size_t)(live ? cur : safe_from) * ld + kv_off;
      ats[u] = at;
      if (live) {
        cur += 1u;
        if (a.ring != 0u && cur == a.ring) cur = 0u;
      }
      const float4 k0 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at)) << 16u);
      const float4 k1 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at + 4u)) << 16u);
      const float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
      score[u] = live ? sc : -INFINITY;
    }
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    float exp_arg = 0.0f;
    if (lane == 0u) exp_arg = top - peak;
    else if (lane == 1u) exp_arg = score[0] - peak;
    else if (lane == 2u) exp_arg = score[1] - peak;
    else if (lane == 3u) exp_arg = score[2] - peak;
    else if (lane == 4u) exp_arg = score[3] - peak;
    const float ev = (lane <= 4u) ? precise::exp(exp_arg) : 0.0f;
    const float rescale = (top == -INFINITY) ? 0.0f : simd_broadcast(ev, 0u);
    mass *= rescale;
    acc0 *= rescale;
    acc1 *= rescale;
    const float w0 = (i0 + 0u < to) ? simd_broadcast(ev, 1u) : 0.0f;
    const float w1 = (i0 + 1u < to) ? simd_broadcast(ev, 2u) : 0.0f;
    const float w2 = (i0 + 2u < to) ? simd_broadcast(ev, 3u) : 0.0f;
    const float w3 = (i0 + 3u < to) ? simd_broadcast(ev, 4u) : 0.0f;
    mass = (((mass + w0) + w1) + w2) + w3;
    acc0 += w0 * as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[0])) << 16u);
    acc1 += w0 * as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[0] + 4u)) << 16u);
    acc0 += w1 * as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[1])) << 16u);
    acc1 += w1 * as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[1] + 4u)) << 16u);
    acc0 += w2 * as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[2])) << 16u);
    acc1 += w2 * as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[2] + 4u)) << 16u);
    acc0 += w3 * as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[3])) << 16u);
    acc1 += w3 * as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[3] + 4u)) << 16u);
    top = peak;
  }
  if (a.blocks == 1u) {
    const float inv_m = 1.0f / mass;
    device bfloat* dst = O + ((size_t)row * a.heads + head) * DH + 8u * lane;
    *(device bfloat4*)dst = bfloat4(acc0 * inv_m);
    *(device bfloat4*)(dst + 4u) = bfloat4(acc1 * inv_m);
    return;
  }
  if (lane == 0u) {
    PM[slot] = top;
    PL[slot] = mass;
  }
  *(device float4*)(PO + slot * DH + 8u * lane) = acc0;
  *(device float4*)(PO + slot * DH + 8u * lane + 4u) = acc1;
#else
  constexpr uint PER = (DH + 31u) / 32u;
  float qv[PER], acc[PER];
  for (uint j = 0u; j < PER; ++j) {
    const uint d = lane + 32u * j;
    qv[j] = (d < DH) ? (a.scale * float(Q[((size_t)row * a.heads + head) * DH + d])) : 0.0f;
    acc[j] = 0.0f;
  }
  float top = -INFINITY, mass = 0.0f;
  for (uint i = from; i < to; ++i) {
    const size_t at = (size_t)(a.ring ? i % a.ring : i) * ld + (size_t)kv * DH;
    float sc_part = 0.0f;
    for (uint j = 0u; j < PER; ++j) {
      const uint d = lane + 32u * j;
      if (d < DH) sc_part = fma(qv[j], float(K[at + d]), sc_part);
    }
    const float sc = simd_sum(sc_part);
    const float peak = max(top, sc);
    const float rescale = (top == -INFINITY) ? 0.0f : precise::exp(top - peak);
    const float w = precise::exp(sc - peak);
    mass = mass * rescale + w;
    for (uint j = 0u; j < PER; ++j) {
      const uint d = lane + 32u * j;
      if (d < DH) acc[j] = acc[j] * rescale + w * float(V[at + d]);
    }
    top = peak;
  }
  if (a.blocks == 1u) {
    for (uint j = 0u; j < PER; ++j) {
      const uint d = lane + 32u * j;
      if (d < DH) O[((size_t)row * a.heads + head) * DH + d] = bfloat(precise::divide(acc[j], mass));
    }
    return;
  }
  if (lane == 0u) {
    PM[slot] = top;
    PL[slot] = mass;
  }
  for (uint j = 0u; j < PER; ++j) {
    const uint d = lane + 32u * j;
    if (d < DH) PO[slot * DH + d] = acc[j];
  }
#endif
}

// Initialize B draft blocks: row (b * block) gets emb[b], rows (b * block + 1..block-1) get mask_emb.
[[kernel]] void tf_dory_df_init_blocks(const device bfloat* emb [[buffer(0)]],
                                       const device bfloat* mask_emb [[buffer(1)]],
                                       constant dory_df_norm_args& a [[buffer(2)]],
                                       device bfloat* resid [[buffer(3)]],
                                       uint2 p [[thread_position_in_grid]]) {
  const uint width4 = a.width >> 2u;
  if (p.x >= width4 || p.y >= a.rows) return;
  const uint blk = p.y / a.add;
  const uint slot = p.y - blk * a.add;
  const uint col = p.x << 2u;
  const bfloat4 v = (slot == 0u) ? *(const device bfloat4*)(emb + (size_t)blk * a.width + col)
                                 : *(const device bfloat4*)(mask_emb + col);
  *(device bfloat4*)(resid + (size_t)p.y * a.width + col) = v;
}

// Gather accepted tap rows from multiple stream buffers into one contiguous matrix for batched fc.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_df_gather_taps(
    constant dory_df_gather_args& a [[buffer(0)]],
    constant dory_df_tap_seg* segs [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
  const uint seg_idx = tg.z;
  const uint row = tg.y;
  const uint col4 = tg.x * 256u + tid.x;
  if (seg_idx >= a.n_segs || col4 >= a.width4) return;
  const dory_df_tap_seg desc = segs[seg_idx];
  if (row >= desc.rows) return;
  const device bfloat4* src = (const device bfloat4*)desc.src_ptr;
  device bfloat4* out = (device bfloat4*)dst;
  out[(size_t)(desc.row_off + row) * a.width4 + col4] = src[(size_t)row * a.width4 + col4];
}

// Batched multi-stream K norm+RoPE + V ring scatter for absorb.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_df_qk_norm_rope_absorb_batch(
    const device bfloat* K [[buffer(0)]],
    const device bfloat* V [[buffer(1)]],
    const device bfloat* k_norm [[buffer(2)]],
    const device float* inv [[buffer(3)]],
    constant dory_df_qk_batch_args& a [[buffer(4)]],
    constant dory_df_kv_seg* segs [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y, seg_idx = tg.z;
  if (unit >= 2u * a.kv_heads || seg_idx >= a.n_blocks) return;
  const dory_df_kv_seg desc = segs[seg_idx];
  if (row >= desc.rows) return;
  const uint dh = a.head_dim;
  const uint half_dh = dh >> 1u;
  const uint g_row = desc.row_off + row;
  const size_t slot = a.ring ? ((size_t)(desc.p0 + row) % a.ring) : (size_t)(desc.p0 + row);
  const size_t kvw = (size_t)a.kv_heads * dh;
  if (unit >= a.kv_heads) {
    const uint head = unit - a.kv_heads;
    device bfloat* vc = (device bfloat*)desc.v_ptr + slot * kvw + (size_t)head * dh;
    const device bfloat* vsrc = V + (size_t)g_row * a.kv_stride + (size_t)head * dh;
    if (dh == 256u) {
      *(device bfloat4*)(vc + 8u * lane) = *(const device bfloat4*)(vsrc + 8u * lane);
      *(device bfloat4*)(vc + 8u * lane + 4u) = *(const device bfloat4*)(vsrc + 8u * lane + 4u);
    } else {
      for (uint d = lane; d < dh; d += 32u) vc[d] = vsrc[d];
    }
    return;
  }
  const uint head = unit;
  const device bfloat* src = K + (size_t)g_row * a.kv_stride + (size_t)head * dh;
  float x0[4], x1[4];
  float ss = 0.0f;
  DORY_DF_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    if (d < half_dh) {
      x0[j] = float(src[d]);
      x1[j] = float(src[d + half_dh]);
      ss = fma(x0[j], x0[j], ss);
      ss = fma(x1[j], x1[j], ss);
    } else {
      x0[j] = 0.0f;
      x1[j] = 0.0f;
    }
  }
  const float inv_rms = precise::divide(1.0f, precise::sqrt(simd_sum(ss) / float(dh) + a.eps));
  const float position = float(desc.p0 + row);
  device bfloat* dst = (device bfloat*)desc.k_ptr + slot * kvw + (size_t)head * dh;
  DORY_DF_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    if (d < half_dh) {
      const float n0 = float(bfloat(x0[j] * inv_rms * float(k_norm[d])));
      const float n1 = float(bfloat(x1[j] * inv_rms * float(k_norm[d + half_dh])));
      const float ang = position * inv[d];
      const float c = precise::cos(ang);
      const float sn = precise::sin(ang);
      dst[d] = bfloat(n0 * c - n1 * sn);
      dst[d + half_dh] = bfloat(n1 * c + n0 * sn);
    }
  }
}
