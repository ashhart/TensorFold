// Muse Glimmer 1.5 80-core-parallel fused EXL3 rotation / QK-RoPE / norm / SwiGLU Metal kernels (0-ULP bit-exact).
#include "mg_common.h"

constant float MG_EXL3_INV_SQRT128 = 0.08838834764831845f;

struct Exl3SwigluArgs { uint I, rows, gate_sv_signs, up_sv_signs, down_su_signs; };
struct Exl3QkvgRopeArgs { uint rows, n_heads, n_kv, kv_stride_slot, ring_mask, sv_signs_mask, rope_mode; float eps, qk_scale, theta; };
struct Exl3PostRstdArgs { uint D, rows, has_post, has_next; float post_eps, next_eps; };
struct Exl3NormRotArgs { uint D, rows, add_one, n_out, su_signs_mask; };
struct Exl3RotInArgs { uint D, rows, su_signs; };
struct Exl3AttnReduceRotArgs { uint rows, n_heads, splits, su_signs; };
struct Exl3SeamArgs { uint D, rows, has_post, add_one, n_out, sv_signs, su_signs_mask, ntaps, tap_idx; float post_eps, next_eps; };

inline float mg_exl3_scale(device const ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline float4 mg_exl3_scale4(device const ushort* p, uint idx, uint signs) {
  if (!signs) return float4(half4(*reinterpret_cast<device const packed_half4*>(p + idx)));
  const uint bits = (p[idx >> 4] >> (idx & 15u)) & 15u;
  return float4(
      (bits & 1u) ? -1.0f : 1.0f,
      (bits & 2u) ? -1.0f : 1.0f,
      (bits & 4u) ? -1.0f : 1.0f,
      (bits & 8u) ? -1.0f : 1.0f);
}

// Lane l holds elements l, l+32, l+64, l+96; fixed 7-stage FP32 butterfly order matches tf_exl3_hadamard.
inline void mg_exl3_hadamard(thread float (&v)[4], uint lane) {
  #pragma clang loop unroll(full)
  for (uint d = 1u; d < 32u; d <<= 1u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// Lane l holds contiguous elements 4l..4l+3; identical bit0..bit6 butterfly order (0-ULP to mg_exl3_hadamard).
inline void mg_exl3_hadamard_contig(thread float (&v)[4], uint lane) {
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
  #pragma clang loop unroll(full)
  for (uint s = 1u; s < 32u; s <<= 1u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(s));
      v[j] = (lane & s) ? (peer - v[j]) : (v[j] + peer);
    }
  }
}

// 1. Fused gate/up rotate_out -> bf16 SwiGLU -> mlp_down rotate_in (vectorized, 0 B TG mem, TG: 32).
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_exl3_rot_out_swiglu_rot_in(
    device const float* gate_sums [[buffer(0)]],
    device const float* up_sums [[buffer(1)]],
    device const ushort* gate_sv [[buffer(2)]],
    device const ushort* up_sv [[buffer(3)]],
    device const ushort* down_su [[buffer(4)]],
    device half* down_rot [[buffer(5)]],
    constant Exl3SwigluArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y;
  const uint base = tg.x * 128u;
  if (row >= a.rows || base >= a.I) return;

  const uint k0 = base + lane * 4u;
  const ulong off = ulong(row) * a.I + k0;
  const float4 g4 = *reinterpret_cast<device const float4*>(gate_sums + off);
  const float4 u4 = *reinterpret_cast<device const float4*>(up_sums + off);
  float vg[4] = {g4.x, g4.y, g4.z, g4.w};
  float vu[4] = {u4.x, u4.y, u4.z, u4.w};
  mg_exl3_hadamard_contig(vg, lane);
  mg_exl3_hadamard_contig(vu, lane);

  const float4 gsc = mg_exl3_scale4(gate_sv, k0, a.gate_sv_signs);
  const float4 usc = mg_exl3_scale4(up_sv, k0, a.up_sv_signs);
  const float4 dsc = mg_exl3_scale4(down_su, k0, a.down_su_signs);
  const float gs[4] = {gsc.x, gsc.y, gsc.z, gsc.w};
  const float us[4] = {usc.x, usc.y, usc.z, usc.w};
  const float ds[4] = {dsc.x, dsc.y, dsc.z, dsc.w};
  float va[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const float g_bf = float(bfloat((vg[j] * MG_EXL3_INV_SQRT128) * gs[j]));
    const float u_bf = float(bfloat((vu[j] * MG_EXL3_INV_SQRT128) * us[j]));
    const float act_bf = float(bfloat(mg_silu(g_bf) * u_bf));
    va[j] = act_bf * ds[j];
  }
  mg_exl3_hadamard_contig(va, lane);

  *reinterpret_cast<device half4*>(down_rot + off) = half4(
      half(va[0] * MG_EXL3_INV_SQRT128),
      half(va[1] * MG_EXL3_INV_SQRT128),
      half(va[2] * MG_EXL3_INV_SQRT128),
      half(va[3] * MG_EXL3_INV_SQRT128));
}

// 2. Fused Q/K/V/Gate rotate_out + QK-norm + qk_scale + NeoX RoPE + KV-cache store (head_dim=128, 0 B TG mem, TG=32).
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_exl3_qkvg_rot_out_rope_kv(
    device const float* q_sums [[buffer(0)]],
    device const float* k_sums [[buffer(1)]],
    device const float* v_sums [[buffer(2)]],
    device const float* g_sums [[buffer(3)]],
    device const ushort* q_sv [[buffer(4)]],
    device const ushort* k_sv [[buffer(5)]],
    device const ushort* v_sv [[buffer(6)]],
    device const ushort* g_sv [[buffer(7)]],
    device bfloat* q_out [[buffer(8)]],
    device bfloat* g_out [[buffer(9)]],
    device bfloat* k_cache [[buffer(10)]],
    device bfloat* v_cache [[buffer(11)]],
    device const RowMeta* mrows [[buffer(12)]],
    constant Exl3QkvgRopeArgs& a [[buffer(13)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint u = tg.x;
  const uint r = tg.y;
  const uint total_units = 2u * a.n_heads + a.n_kv;
  if (r >= a.rows || u >= total_units) return;

  const uint q_dim = a.n_heads * 128u;
  const uint kv_dim = a.n_kv * 128u;

  if (u >= a.n_heads + a.n_kv) {
    // Gate head rotate_out -> g_out (vectorized float4/bfloat4, 0-ULP).
    const uint h = u - a.n_heads - a.n_kv;
    const uint base = h * 128u;
    const uint k0 = base + lane * 4u;
    const ulong off = ulong(r) * q_dim + k0;
    const float4 g4 = *reinterpret_cast<device const float4*>(g_sums + off);
    float vg[4] = {g4.x, g4.y, g4.z, g4.w};
    mg_exl3_hadamard_contig(vg, lane);
    const uint g_signs = (a.sv_signs_mask >> 3u) & 1u;
    const float4 gsc = mg_exl3_scale4(g_sv, k0, g_signs);
    *reinterpret_cast<device uint2*>(g_out + off) = mg_pack_bf4(float4(
        (vg[0] * MG_EXL3_INV_SQRT128) * gsc.x,
        (vg[1] * MG_EXL3_INV_SQRT128) * gsc.y,
        (vg[2] * MG_EXL3_INV_SQRT128) * gsc.z,
        (vg[3] * MG_EXL3_INV_SQRT128) * gsc.w));
    return;
  }

  const RowMeta meta = mrows[r];
  const bool is_q = (u < a.n_heads);
  const uint h = is_q ? u : (u - a.n_heads);
  const uint base = h * 128u;
  const ulong src_base = ulong(r) * (is_q ? q_dim : kv_dim) + base;
  device const float* sums = is_q ? q_sums : k_sums;
  device const ushort* sv = is_q ? q_sv : k_sv;
  const uint signs = is_q ? ((a.sv_signs_mask >> 0u) & 1u) : ((a.sv_signs_mask >> 1u) & 1u);

  float v[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[src_base + lane + 32u * j];
  mg_exl3_hadamard(v, lane);

  float x[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint idx = base + lane + 32u * j;
    x[j] = float(bfloat((v[j] * MG_EXL3_INV_SQRT128) * mg_exl3_scale(sv, idx, signs)));
  }

  // Exact mg_qk_norm_rope_kv two-simdgroup reduction order: part0 = lanes 0..31 (j=0,2), part1 = lanes 32..63 (j=1,3).
  const float part0 = simd_sum(x[0] * x[0] + x[2] * x[2]);
  const float part1 = simd_sum(x[1] * x[1] + x[3] * x[3]);
  const float rstd = rsqrt((part0 + part1) / 128.0f + a.eps);
  const float scale = is_q ? (rstd * a.qk_scale) : rstd;

  float y0a = float(bfloat(x[0] * scale));
  float y1a = float(bfloat(x[2] * scale));
  float y0b = float(bfloat(x[1] * scale));
  float y1b = float(bfloat(x[3] * scale));

  if (a.theta > 0.0f) {
    const float exp_a = -float(2u * lane) / 128.0f;
    const float inv_a = (a.rope_mode != 0u) ? exp2(exp_a * log2(a.theta)) : precise::pow(a.theta, exp_a);
    const float ang_a = float(meta.pos) * inv_a;
    const float ca = precise::cos(ang_a);
    const float sa = precise::sin(ang_a);
    const float r0a = y0a * ca - y1a * sa;
    const float r1a = y1a * ca + y0a * sa;
    y0a = r0a;
    y1a = r1a;

    const float exp_b = -float(2u * (lane + 32u)) / 128.0f;
    const float inv_b = (a.rope_mode != 0u) ? exp2(exp_b * log2(a.theta)) : precise::pow(a.theta, exp_b);
    const float ang_b = float(meta.pos) * inv_b;
    const float cb = precise::cos(ang_b);
    const float sb = precise::sin(ang_b);
    const float r0b = y0b * cb - y1b * sb;
    const float r1b = y1b * cb + y0b * sb;
    y0b = r0b;
    y1b = r1b;
  }

  if (is_q) {
    device bfloat* qh = q_out + src_base;
    qh[lane] = bfloat(y0a);
    qh[lane + 32u] = bfloat(y0b);
    qh[lane + 64u] = bfloat(y1a);
    qh[lane + 96u] = bfloat(y1b);
  } else {
    const uint cpos = (a.ring_mask != 0u) ? (meta.pos & a.ring_mask) : meta.pos;
    const ulong dst_off = ((ulong(meta.slot) * a.kv_stride_slot + cpos) * a.n_kv + h) * 128u;
    k_cache[dst_off + lane] = bfloat(y0a);
    k_cache[dst_off + lane + 32u] = bfloat(y0b);
    k_cache[dst_off + lane + 64u] = bfloat(y1a);
    k_cache[dst_off + lane + 96u] = bfloat(y1b);

    // V head rotate_out directly into v_cache (vectorized float4/bfloat4, skips sc.v DRAM round-trip).
    const uint k0 = base + lane * 4u;
    const float4 v4 = *reinterpret_cast<device const float4*>(v_sums + src_base + lane * 4u);
    float vv[4] = {v4.x, v4.y, v4.z, v4.w};
    mg_exl3_hadamard_contig(vv, lane);
    const uint v_signs = (a.sv_signs_mask >> 2u) & 1u;
    const float4 vsc = mg_exl3_scale4(v_sv, k0, v_signs);
    *reinterpret_cast<device uint2*>(v_cache + dst_off + lane * 4u) = mg_pack_bf4(float4(
        (vv[0] * MG_EXL3_INV_SQRT128) * vsc.x,
        (vv[1] * MG_EXL3_INV_SQRT128) * vsc.y,
        (vv[2] * MG_EXL3_INV_SQRT128) * vsc.z,
        (vv[3] * MG_EXL3_INV_SQRT128) * vsc.w));
  }
}

// 3. Fused Gemma post-norm residual add + next-RMSNorm rstd scalar (32 B TG mem, TG=256; has_post=0 reads res only).
[[kernel, max_total_threads_per_threadgroup(256)]] void mg_exl3_post_norm_rstd(
    device bfloat* res [[buffer(0)]],
    device const bfloat* upd [[buffer(1)]],
    device const bfloat* post_w [[buffer(2)]],
    device float* rstd_out [[buffer(3)]],
    constant Exl3PostRstdArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  if (r >= a.rows || a.D == 0u) return;
  const uint D4 = a.D >> 2;
  device uint2* rr = reinterpret_cast<device uint2*>(res + ulong(r) * a.D);

  float ss_next = 0.0f;
  if (a.has_post != 0u) {
    device const uint2* ur = reinterpret_cast<device const uint2*>(upd + ulong(r) * a.D);
    float4 u_reg[8];
    float ss = 0.0f;
    uint k_i = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u, ++k_i) {
      const float4 v = mg_bf16x4(ur[d4]);
      if (k_i < 8u) u_reg[k_i] = v;
      ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_post = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float rstd_post = rsqrt(tot_post / float(a.D) + a.post_eps);

    k_i = 0u;
    for (uint d4 = t; d4 < D4; d4 += 256u, ++k_i) {
      const float4 u = (k_i < 8u) ? u_reg[k_i] : mg_bf16x4(ur[d4]);
      const float4 wv = mg_load_bf16x4(post_w + (d4 << 2));
      const float4 normed_bf = float4(
          float(bfloat((u.x * rstd_post) * (1.0f + wv.x))),
          float(bfloat((u.y * rstd_post) * (1.0f + wv.y))),
          float(bfloat((u.z * rstd_post) * (1.0f + wv.z))),
          float(bfloat((u.w * rstd_post) * (1.0f + wv.w))));
      const float4 rv = mg_bf16x4(rr[d4]);
      const uint2 new_r = mg_pack_bf4(rv + normed_bf);
      rr[d4] = new_r;
      if (a.has_next != 0u) {
        const float4 nr = mg_bf16x4(new_r);
        ss_next += dot(nr, nr);
      }
    }
    if (a.has_next == 0u) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    for (uint d4 = t; d4 < D4; d4 += 256u) {
      const float4 rv = mg_bf16x4(rr[d4]);
      ss_next += dot(rv, rv);
    }
  }

  ss_next = simd_sum(ss_next);
  if (lane == 0u) part[sg] = ss_next;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    const float tot_next = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    rstd_out[r] = rsqrt(tot_next / float(a.D) + a.next_eps);
  }
}

// 4. 80-core-parallel fused RMSNorm-scale + 1..4 EXL3 rotate_in (vectorized, 0 B TG mem, TG: 32).
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_exl3_norm_rot_in_blk(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const float* rstd_in [[buffer(2)]],
    device const ushort* su0 [[buffer(3)]],
    device const ushort* su1 [[buffer(4)]],
    device const ushort* su2 [[buffer(5)]],
    device const ushort* su3 [[buffer(6)]],
    device half* rot0 [[buffer(7)]],
    device half* rot1 [[buffer(8)]],
    device half* rot2 [[buffer(9)]],
    device half* rot3 [[buffer(10)]],
    constant Exl3NormRotArgs& a [[buffer(11)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint base = tg.x * 128u;
  const uint r = tg.y;
  const uint oi = tg.z;
  if (r >= a.rows || base >= a.D || oi >= a.n_out) return;

  device const ushort* su = (oi == 0u) ? su0 : (oi == 1u) ? su1 : (oi == 2u) ? su2 : su3;
  device half* rot = (oi == 0u) ? rot0 : (oi == 1u) ? rot1 : (oi == 2u) ? rot2 : rot3;
  const uint signs = (a.su_signs_mask >> oi) & 1u;
  const float rstd = rstd_in[r];
  const uint k0 = base + lane * 4u;
  const ulong off = ulong(r) * a.D + k0;
  const float4 xv = mg_bf16x4(*reinterpret_cast<device const uint2*>(x + off));
  const float4 wv = mg_load_bf16x4(w + k0);
  const float4 scale = a.add_one ? (1.0f + wv) : wv;
  const float4 yn = float4(
      float(bfloat((xv.x * rstd) * scale.x)),
      float(bfloat((xv.y * rstd) * scale.y)),
      float(bfloat((xv.z * rstd) * scale.z)),
      float(bfloat((xv.w * rstd) * scale.w)));
  const float4 p4 = yn * mg_exl3_scale4(su, k0, signs);
  float v[4] = {p4.x, p4.y, p4.z, p4.w};
  mg_exl3_hadamard_contig(v, lane);
  *reinterpret_cast<device half4*>(rot + off) = half4(
      half(v[0] * MG_EXL3_INV_SQRT128),
      half(v[1] * MG_EXL3_INV_SQRT128),
      half(v[2] * MG_EXL3_INV_SQRT128),
      half(v[3] * MG_EXL3_INV_SQRT128));
}

// 5. Vectorized EXL3 rotate_in (bfloat4 -> half4, 0 B TG mem, Grid: (D/128, rows, 1), TG: 32).
[[kernel, max_total_threads_per_threadgroup(32)]] void mg_exl3_rot_in(
    device const bfloat* x [[buffer(0)]],
    device const ushort* su [[buffer(1)]],
    device half* rot [[buffer(2)]],
    constant Exl3RotInArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint base = tg.x * 128u;
  const uint r = tg.y;
  if (r >= a.rows || base >= a.D) return;

  const uint k0 = base + lane * 4u;
  const ulong off = ulong(r) * a.D + k0;
  const float4 xv = mg_bf16x4(*reinterpret_cast<device const uint2*>(x + off));
  const float4 p4 = xv * mg_exl3_scale4(su, k0, a.su_signs);
  float v[4] = {p4.x, p4.y, p4.z, p4.w};
  mg_exl3_hadamard_contig(v, lane);
  *reinterpret_cast<device half4*>(rot + off) = half4(
      half(v[0] * MG_EXL3_INV_SQRT128),
      half(v[1] * MG_EXL3_INV_SQRT128),
      half(v[2] * MG_EXL3_INV_SQRT128),
      half(v[3] * MG_EXL3_INV_SQRT128));
}

// 6. Super-fused rot_out + post_norm_add + optional tap + next RMSNorm + 0..4 rot_in (D <= 8192, TG=1024, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(1024)]] void mg_exl3_rot_out_post_norm_rot_in(
    device bfloat* res [[buffer(0)]],
    device const float* sums [[buffer(1)]],
    device const ushort* sv [[buffer(2)]],
    device const bfloat* post_w [[buffer(3)]],
    device const bfloat* next_w [[buffer(4)]],
    device bfloat* taps [[buffer(5)]],
    device const ushort* su0 [[buffer(6)]],
    device const ushort* su1 [[buffer(7)]],
    device const ushort* su2 [[buffer(8)]],
    device const ushort* su3 [[buffer(9)]],
    device half* rot0 [[buffer(10)]],
    device half* rot1 [[buffer(11)]],
    device half* rot2 [[buffer(12)]],
    device half* rot3 [[buffer(13)]],
    constant Exl3SeamArgs& a [[buffer(14)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float lane_ss[64u * 32u];
  threadgroup float part[8];
  if (r >= a.rows || a.D == 0u) return;
  const uint nb = a.D >> 7;
  const ulong row_base = ulong(r) * a.D;
  device uint2* rr = reinterpret_cast<device uint2*>(res + row_base);
  float4 reg[2];

  if (a.has_post != 0u) {
    uint k_i = 0u;
    for (uint b = sg; b < nb; b += 32u, ++k_i) {
      const uint k0 = b * 128u + lane * 4u;
      const float4 s4 = *reinterpret_cast<device const float4*>(sums + row_base + k0);
      float v[4] = {s4.x, s4.y, s4.z, s4.w};
      mg_exl3_hadamard_contig(v, lane);
      const float4 sc = mg_exl3_scale4(sv, k0, a.sv_signs);
      const float4 u = float4(
          float(bfloat((v[0] * MG_EXL3_INV_SQRT128) * sc.x)),
          float(bfloat((v[1] * MG_EXL3_INV_SQRT128) * sc.y)),
          float(bfloat((v[2] * MG_EXL3_INV_SQRT128) * sc.z)),
          float(bfloat((v[3] * MG_EXL3_INV_SQRT128) * sc.w)));
      reg[k_i] = u;
      lane_ss[b * 32u + lane] = dot(u, u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 8u) {
      float ss_post = 0.0f;
      for (uint b = sg; b < nb; b += 8u) ss_post += lane_ss[b * 32u + lane];
      ss_post = simd_sum(ss_post);
      if (lane == 0u) part[sg] = ss_post;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_post = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float rstd_post = rsqrt(tot_post / float(a.D) + a.post_eps);

    const bool do_tap = (a.tap_idx != 0xffffffffu);
    device uint2* td = do_tap
        ? reinterpret_cast<device uint2*>(taps + (ulong(r) * a.ntaps + a.tap_idx) * a.D)
        : nullptr;
    k_i = 0u;
    for (uint b = sg; b < nb; b += 32u, ++k_i) {
      const uint d4 = b * 32u + lane;
      const uint k0 = d4 << 2;
      const float4 u = reg[k_i];
      const float4 wv = mg_load_bf16x4(post_w + k0);
      const float4 normed_bf = float4(
          float(bfloat((u.x * rstd_post) * (1.0f + wv.x))),
          float(bfloat((u.y * rstd_post) * (1.0f + wv.y))),
          float(bfloat((u.z * rstd_post) * (1.0f + wv.z))),
          float(bfloat((u.w * rstd_post) * (1.0f + wv.w))));
      const float4 rv = mg_bf16x4(rr[d4]);
      const uint2 new_r = mg_pack_bf4(rv + normed_bf);
      rr[d4] = new_r;
      if (do_tap) td[d4] = new_r;
      if (a.n_out != 0u) {
        const float4 nr = mg_bf16x4(new_r);
        reg[k_i] = nr;
        lane_ss[b * 32u + lane] = dot(nr, nr);
      }
    }
    if (a.n_out == 0u) return;
  } else {
    if (a.n_out == 0u) return;
    uint k_i = 0u;
    for (uint b = sg; b < nb; b += 32u, ++k_i) {
      const uint d4 = b * 32u + lane;
      const float4 nr = mg_bf16x4(rr[d4]);
      reg[k_i] = nr;
      lane_ss[b * 32u + lane] = dot(nr, nr);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 8u) {
    float ss_next = 0.0f;
    for (uint b = sg; b < nb; b += 8u) ss_next += lane_ss[b * 32u + lane];
    ss_next = simd_sum(ss_next);
    if (lane == 0u) part[sg] = ss_next;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot_next = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd_next = rsqrt(tot_next / float(a.D) + a.next_eps);

  uint k_i = 0u;
  for (uint b = sg; b < nb; b += 32u, ++k_i) {
    const uint k0 = b * 128u + lane * 4u;
    const float4 xv = reg[k_i];
    const float4 wv = mg_load_bf16x4(next_w + k0);
    const float4 sc = a.add_one ? (1.0f + wv) : wv;
    const float4 yn = float4(
        float(bfloat((xv.x * rstd_next) * sc.x)),
        float(bfloat((xv.y * rstd_next) * sc.y)),
        float(bfloat((xv.z * rstd_next) * sc.z)),
        float(bfloat((xv.w * rstd_next) * sc.w)));
    for (uint oi = 0u; oi < a.n_out; ++oi) {
      device const ushort* su = (oi == 0u) ? su0 : (oi == 1u) ? su1 : (oi == 2u) ? su2 : su3;
      device half* rot = (oi == 0u) ? rot0 : (oi == 1u) ? rot1 : (oi == 2u) ? rot2 : rot3;
      const uint signs = (a.su_signs_mask >> oi) & 1u;
      const float4 p4 = yn * mg_exl3_scale4(su, k0, signs);
      float v[4] = {p4.x, p4.y, p4.z, p4.w};
      mg_exl3_hadamard_contig(v, lane);
      *reinterpret_cast<device half4*>(rot + row_base + k0) = half4(
          half(v[0] * MG_EXL3_INV_SQRT128),
          half(v[1] * MG_EXL3_INV_SQRT128),
          half(v[2] * MG_EXL3_INV_SQRT128),
          half(v[3] * MG_EXL3_INV_SQRT128));
    }
  }
}

// 7. Fused Split-K attention reduce + sigmoid(gate) + EXL3 o_proj rotate_in (0-ULP, 0 B TG mem, TG=128).
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_exl3_attn_reduce_rot_in(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const bfloat* gate [[buffer(3)]],
    device const ushort* o_su [[buffer(4)]],
    device half* rot_o [[buffer(5)]],
    constant Exl3AttnReduceRotArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x * 4u + sg;
  const uint r = tg.y;
  if (r >= a.rows || h >= a.n_heads) return;

  const ulong base = (ulong(r) * a.n_heads + h) * a.splits;
  const uint d0 = lane * 4u;
  float m_max = -INFINITY;
  for (uint sp = 0u; sp < a.splits; ++sp) m_max = max(m_max, part_m[base + sp]);
  float4 acc = float4(0.0f);
  float l_tot = 0.0f;
  for (uint sp = 0u; sp < a.splits; ++sp) {
    const float ms = part_m[base + sp];
    const float ls = part_l[base + sp];
    if (isnan(ls) || isnan(ms)) {
      acc = float4(NAN);
      l_tot = NAN;
    } else if (ls > 0.0f && ms > -INFINITY) {
      const float w = precise::exp(ms - m_max);
      device const float* po = part_o + (base + sp) * 128u + d0;
      acc += float4(po[0], po[1], po[2], po[3]) * w;
      l_tot += ls * w;
    }
  }
  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : (isnan(l_tot) ? NAN : 0.0f);
  const ulong head_base = (ulong(r) * a.n_heads + h) * 128u;
  const float4 gv = mg_bf16x4(*reinterpret_cast<device const uint2*>(gate + head_base + d0));
  const float4 av = float4(bfloat4(acc * inv_l));
  const float4 gated_bf = float4(bfloat4(float4(
      mg_sigmoid(gv.x) * av.x, mg_sigmoid(gv.y) * av.y,
      mg_sigmoid(gv.z) * av.z, mg_sigmoid(gv.w) * av.w)));
  const uint k0 = h * 128u + d0;
  const float4 p4 = gated_bf * mg_exl3_scale4(o_su, k0, a.su_signs);
  float v[4] = {p4.x, p4.y, p4.z, p4.w};
  mg_exl3_hadamard_contig(v, lane);
  *reinterpret_cast<device half4*>(rot_o + head_base + d0) = half4(
      half(v[0] * MG_EXL3_INV_SQRT128), half(v[1] * MG_EXL3_INV_SQRT128),
      half(v[2] * MG_EXL3_INV_SQRT128), half(v[3] * MG_EXL3_INV_SQRT128));
}
