// Muse Glimmer 1.5 80-core-parallel fused EXL3 rotation / QK-RoPE / norm / SwiGLU Metal kernels (0-ULP bit-exact).
#include "mg_common.h"

constant float MG_EXL3_INV_SQRT128 = 0.08838834764831845f;

struct Exl3SwigluArgs {
  uint I;
  uint rows;
  uint gate_sv_signs;
  uint up_sv_signs;
  uint down_su_signs;
};

struct Exl3QkvgRopeArgs {
  uint rows;
  uint n_heads;
  uint n_kv;
  uint kv_stride_slot;
  uint ring_mask;
  uint sv_signs_mask; // bit 0=Q, 1=K, 2=V, 3=Gate
  uint rope_mode;     // 0=precise::pow (unchunked fused), 1=exp2(exp*log2) (chunked parity with mg_ops)
  float eps;
  float qk_scale;
  float theta;
};

struct Exl3PostRstdArgs {
  uint D;
  uint rows;
  uint has_post; // 1 = post_norm_add(res, upd, post_w) + next rstd; 0 = rstd(res) only
  uint has_next; // 1 = compute rstd_next[r]; 0 = skip
  float post_eps;
  float next_eps;
};

struct Exl3NormRotArgs {
  uint D;
  uint rows;
  uint add_one;
  uint n_out;
  uint su_signs_mask;
};

inline float mg_exl3_scale(device const ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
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

// 1. Fused gate/up rotate_out -> bf16 SwiGLU -> mlp_down rotate_in (0 B TG mem, Grid: (I/128, rows, 1), TG: 32).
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

  float vg[4], vu[4];
  const ulong row_base = ulong(row) * a.I + base;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint off = lane + 32u * j;
    vg[j] = gate_sums[row_base + off];
    vu[j] = up_sums[row_base + off];
  }
  mg_exl3_hadamard(vg, lane);
  mg_exl3_hadamard(vu, lane);

  float va[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint idx = base + lane + 32u * j;
    const float g_bf = float(bfloat((vg[j] * MG_EXL3_INV_SQRT128) * mg_exl3_scale(gate_sv, idx, a.gate_sv_signs)));
    const float u_bf = float(bfloat((vu[j] * MG_EXL3_INV_SQRT128) * mg_exl3_scale(up_sv, idx, a.up_sv_signs)));
    const float act_bf = float(bfloat(mg_silu(g_bf) * u_bf));
    va[j] = act_bf * mg_exl3_scale(down_su, idx, a.down_su_signs);
  }
  mg_exl3_hadamard(va, lane);

  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    down_rot[row_base + lane + 32u * j] = half(va[j] * MG_EXL3_INV_SQRT128);
  }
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
    // Gate head rotate_out -> g_out.
    const uint h = u - a.n_heads - a.n_kv;
    const uint base = h * 128u;
    const ulong row_base = ulong(r) * q_dim + base;
    float vg[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) vg[j] = g_sums[row_base + lane + 32u * j];
    mg_exl3_hadamard(vg, lane);
    const uint g_signs = (a.sv_signs_mask >> 3u) & 1u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint idx = base + lane + 32u * j;
      g_out[row_base + lane + 32u * j] = bfloat((vg[j] * MG_EXL3_INV_SQRT128) * mg_exl3_scale(g_sv, idx, g_signs));
    }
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

    // V head rotate_out directly into v_cache (skips sc.v DRAM round-trip).
    float vv[4];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) vv[j] = v_sums[src_base + lane + 32u * j];
    mg_exl3_hadamard(vv, lane);
    const uint v_signs = (a.sv_signs_mask >> 2u) & 1u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const uint idx = base + lane + 32u * j;
      v_cache[dst_off + lane + 32u * j] = bfloat((vv[j] * MG_EXL3_INV_SQRT128) * mg_exl3_scale(v_sv, idx, v_signs));
    }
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

// 4. 80-core-parallel fused RMSNorm-scale + 1..4 EXL3 rotate_in (0 B TG mem, Grid: (D/128, rows, n_out), TG: 32).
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
  const ulong row_base = ulong(r) * a.D;

  float v[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    const float xv = float(x[row_base + k]);
    const float wv = float(w[k]);
    const float scale = a.add_one ? (1.0f + wv) : wv;
    const float yn = float(bfloat((xv * rstd) * scale));
    v[j] = yn * mg_exl3_scale(su, k, signs);
  }
  mg_exl3_hadamard(v, lane);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    rot[row_base + base + lane + 32u * j] = half(v[j] * MG_EXL3_INV_SQRT128);
  }
}
