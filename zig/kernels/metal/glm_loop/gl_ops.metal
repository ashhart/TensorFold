// GLM-5.4 (glm_loop) elementwise, norm, loop-region damp gate, MoE routing, combine, grammar mask, and argmax.
#include "gl_common.h"

struct EmbedArgs {
  uint rows;
  uint hidden;
  uint vocab;
  uint pad0;
};

struct NormArgs {
  uint rows;
  uint D;
  uint x_stride;
  uint y_stride;
  float eps;
  uint has_residual;
  uint pad0;
  uint pad1;
};

struct RegionArgs {
  uint rows;
  uint D;
  uint has_residual;
  uint has_prev;
  uint has_gate;
  float eps;
  uint pad0;
  uint pad1;
};

struct SiluArgs {
  uint rows;
  uint inter;
  uint gate_stride;
  uint up_stride;
  uint out_stride;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct RouteArgs {
  uint rows;
  uint experts;
  uint topk;
  uint pad0;
  float routed_scale;
  uint pad1;
  uint pad2;
  uint pad3;
};

struct CombineArgs {
  uint rows;
  uint hidden;
  uint topk;
  uint has_shared;
};

struct ArgmaxArgs {
  uint vocab;
  uint rows;
  uint stride;
  uint chunks;
};

// Token embedding lookup: h[r, d] = embed[ids[r], d] (out-of-range id writes zero).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_embed_bf16(
    device const uint* ids [[buffer(0)]],
    device const bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant EmbedArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  const uint id = ids[r];
  device bfloat* dst = out + ulong(r) * a.hidden;
  if (id >= a.vocab) {
    for (uint d = t; d < a.hidden; d += 256u) dst[d] = bfloat(0.0f);
    return;
  }
  device const bfloat* src = table + ulong(id) * a.hidden;
  for (uint d = t * 4u; d + 3u < a.hidden; d += 1024u) {
    gl_store_bf4(dst + d, gl_load_bf4(src + d));
  }
  for (uint d = (a.hidden & ~3u) + t; d < a.hidden; d += 256u) {
    dst[d] = src[d];
  }
}

// RMSNorm (optionally fused with residual += x first): y = rms_norm(h) * w.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_add_rms_norm_bf16(
    device bfloat* hidden [[buffer(0)]],
    device bfloat* residual [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant NormArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[8];
  device bfloat* h = hidden + ulong(r) * a.x_stride;
  device bfloat* res = residual + ulong(r) * a.x_stride;
  device bfloat* dst = y + ulong(r) * a.y_stride;
  float ss = 0.0f;
  for (uint d = t; d < a.D; d += 256u) {
    float v = float(h[d]);
    if (a.has_residual) {
      v = float(bfloat(v + float(res[d])));
    }
    res[d] = bfloat(v);
    ss = fma(v, v, ss);
  }
  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = precise::rsqrt(tot / float(a.D) + a.eps);
  for (uint d = t; d < a.D; d += 256u) {
    dst[d] = bfloat(float(res[d]) * rstd * float(w[d]));
  }
}

// Standalone RMSNorm without mutating residual: y = rms_norm(x) * w.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_rms_norm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant NormArgs& a [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[8];
  device const bfloat* src = x + ulong(r) * a.x_stride;
  device bfloat* dst = y + ulong(r) * a.y_stride;
  float ss = 0.0f;
  for (uint d = t; d < a.D; d += 256u) {
    const float v = float(src[d]);
    ss = fma(v, v, ss);
  }
  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = precise::rsqrt(tot / float(a.D) + a.eps);
  for (uint d = t; d < a.D; d += 256u) {
    dst[d] = bfloat(float(src[d]) * rstd * float(w[d]));
  }
}

// Loop region boundary: residual add, cycle_input damp blend, and next-cycle gate sigmoid.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_enter_region_bf16(
    device bfloat* hidden [[buffer(0)]],
    device const bfloat* residual [[buffer(1)]],
    device bfloat* cycle_input [[buffer(2)]],
    device float* beta [[buffer(3)]],
    device const bfloat* gate_w [[buffer(4)]],
    device const bfloat* gate_b [[buffer(5)]],
    constant RegionArgs& a [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[8];
  device bfloat* h = hidden + ulong(r) * a.D;
  device const bfloat* res = residual + ulong(r) * a.D;
  device bfloat* cyc = cycle_input + ulong(r) * a.D;
  const float prev_beta = a.has_prev ? beta[r] : 0.0f;

  float ss = 0.0f;
  for (uint d = t; d < a.D; d += 256u) {
    float v = float(h[d]);
    if (a.has_residual) v = float(bfloat(v + float(res[d])));
    if (a.has_prev) {
      const float ci = float(cyc[d]);
      v = float(bfloat(ci + prev_beta * float(bfloat(v - ci))));
    }
    h[d] = bfloat(v);
    if (a.has_gate) {
      cyc[d] = bfloat(v);
      ss = fma(v, v, ss);
    }
  }
  if (!a.has_gate) return;

  ss = gl_simd_sum(ss);
  if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
  const float rstd = precise::rsqrt(tot / float(a.D) + a.eps);

  float acc = 0.0f;
  for (uint d = t; d < a.D; d += 256u) {
    const float normed = float(bfloat(float(h[d]) * rstd));
    acc = fma(normed, float(gate_w[d]), acc);
  }
  acc = gl_simd_sum(acc);
  if (lane == 0u) part[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    const float dot_sum = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    beta[r] = float(bfloat(gl_sigmoid(dot_sum + float(gate_b[0]))));
  }
}

// Elementwise SwiGLU: out[r, c] = bf16(silu(gate[r, c]) * up[r, c]).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_silu_mul_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant SiluArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint r = tg.y;
  const uint c = tg.x * 256u + t;
  if (r >= a.rows || c >= a.inter) return;
  const float g = float(gate[ulong(r) * a.gate_stride + c]);
  const float u = float(up[ulong(r) * a.up_stride + c]);
  out[ulong(r) * a.out_stride + c] = bfloat(gl_silu(g) * u);
}

// In-place BF16 vector add: dst[i] = bf16(dst[i] + src[i]).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_add_inplace_bf16(
    device bfloat* dst [[buffer(0)]],
    device const bfloat* src [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= count) return;
  dst[gid] = bfloat(float(dst[gid]) + float(src[gid]));
}

// FP32 MoE router: sigmoid + bias rank (NaN last), normalized top-k * routed_scale.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_moe_route_f32(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* pick [[buffer(2)]],
    device float* wts [[buffer(3)]],
    constant RouteArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  threadgroup float s_sig[512];
  threadgroup float s_rank[512];
  threadgroup uint s_taken[512];
  const uint E = a.experts;
  for (uint e = t; e < E; e += 256u) {
    const float lg = logits[ulong(r) * E + e];
    const float sig = gl_sigmoid(lg);
    s_sig[e] = sig;
    const float rk = sig + bias[e];
    s_rank[e] = isnan(rk) ? -INFINITY : rk;
    s_taken[e] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float wsum = 0.0f;
    for (uint k = 0u; k < a.topk; ++k) {
      float best_v = -INFINITY;
      uint best_e = 0u;
      bool found = false;
      for (uint e = 0u; e < E; ++e) {
        if (s_taken[e]) continue;
        const float v = s_rank[e];
        if (!found || v > best_v) {
          best_v = v;
          best_e = e;
          found = true;
        }
      }
      s_taken[best_e] = 1u;
      pick[ulong(r) * a.topk + k] = best_e;
      const float sv = s_sig[best_e];
      wts[ulong(r) * a.topk + k] = sv;
      wsum += sv;
    }
    const float inv = a.routed_scale / (wsum + 1e-20f);
    for (uint k = 0u; k < a.topk; ++k) {
      wts[ulong(r) * a.topk + k] *= inv;
    }
  }
}

// Combine top-k routed expert outputs [rows, topk, H] with weights [rows, topk] + optional shared [rows, H].
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_moe_combine_bf16(
    device const bfloat* routed [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device const bfloat* shared [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant CombineArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint r = tg.y;
  const uint d = tg.x * 256u + t;
  if (r >= a.rows || d >= a.hidden) return;
  float acc = 0.0f;
  for (uint k = 0u; k < a.topk; ++k) {
    const float w = wts[ulong(r) * a.topk + k];
    if (w != 0.0f) {
      const float v = float(routed[(ulong(r) * a.topk + k) * a.hidden + d]);
      acc = fma(v, w, acc);
    }
  }
  float res = float(bfloat(acc));
  if (a.has_shared) {
    res = float(bfloat(res + float(shared[ulong(r) * a.hidden + d])));
  }
  out[ulong(r) * a.hidden + d] = bfloat(res);
}

// In-place FP32 grammar bitmask application (LSB-first u32 bitset).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_grammar_mask_f32(
    device float* logits [[buffer(0)]],
    device const uint* bits [[buffer(1)]],
    constant uint4& dims [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint w = tg.x * 256u + tid;
  const uint r = tg.y;
  if (w >= dims.y || r >= dims.z) return;
  const uint allowed = bits[ulong(r) * dims.y + w];
  if (allowed == 0xFFFFFFFFu) return;
  device float* row = logits + ulong(r) * dims.x;
  for (uint b = 0u; b < 32u; ++b) {
    const uint tok = w * 32u + b;
    if (tok < dims.x && ((allowed >> b) & 1u) == 0u) row[tok] = -INFINITY;
  }
}

// Single-pass per-row FP32 argmax (tie-break to smallest token ID; NaN loses to finite).
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_argmax_f32(
    device const float* logits [[buffer(0)]],
    device uint* out_tokens [[buffer(1)]],
    constant ArgmaxArgs& a [[buffer(2)]],
    uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (r >= a.rows) return;
  device const float* row = logits + ulong(r) * a.stride;
  float best_v = -INFINITY;
  uint best_i = 0u;
  for (uint i = t; i < a.vocab; i += 256u) {
    const float v = row[i];
    if (!isnan(v) && (v > best_v || (v == best_v && i < best_i))) {
      best_v = v;
      best_i = i;
    }
  }
  for (ushort d = 16; d > 0; d >>= 1) {
    const float ov = simd_shuffle_xor(best_v, d);
    const uint oi = simd_shuffle_xor(best_i, d);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  threadgroup float sg_v[8];
  threadgroup uint sg_i[8];
  if (lane == 0u) {
    sg_v[sg] = best_v;
    sg_i[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0u) {
    float fv = sg_v[0];
    uint fi = sg_i[0];
    for (uint g = 1u; g < 8u; ++g) {
      if (sg_v[g] > fv || (sg_v[g] == fv && sg_i[g] < fi)) {
        fv = sg_v[g];
        fi = sg_i[g];
      }
    }
    out_tokens[r] = fi;
  }
}

struct PackJob {
  uint pair_offset;
  uint count;
  uint slab_gw_uw;
  uint slab_dw;
  ulong gate_w_off;
  ulong gate_s_off;
  ulong up_w_off;
  ulong up_s_off;
  ulong down_w_off;
  ulong down_s_off;
};

struct PackArgs {
  uint rows;
  uint topk;
  uint experts;
  uint max_active;
};

// Pack pinned MoE jobs + pairs on GPU (1 tg of 256 threads) to eliminate CPU/GPU sync on pinned layers.
[[kernel, max_total_threads_per_threadgroup(256)]] void gl_moe_pack_pinned(
    device const uint* pick [[buffer(0)]],
    device const PackJob* pinned_jobs [[buffer(1)]],
    device PackJob* out_jobs [[buffer(2)]],
    device uint* out_pairs [[buffer(3)]],
    constant PackArgs& a [[buffer(4)]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint total = a.rows * a.topk;
  uint cnt = 0u;
  if (t < a.experts) {
    for (uint p = 0u; p < total; ++p) {
      if (pick[p] == t) cnt += 1u;
    }
  }
  const uint act = (cnt > 0u) ? 1u : 0u;
  uint sg_cnt_off = simd_prefix_exclusive_sum(cnt);
  uint sg_act_off = simd_prefix_exclusive_sum(act);
  threadgroup uint sg_cnt_tot[8];
  threadgroup uint sg_act_tot[8];
  if (lane == 31u) {
    sg_cnt_tot[sg] = sg_cnt_off + cnt;
    sg_act_tot[sg] = sg_act_off + act;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base_cnt = 0u, base_act = 0u, tot_act = 0u;
  for (uint i = 0u; i < 8u; ++i) {
    if (i < sg) { base_cnt += sg_cnt_tot[i]; base_act += sg_act_tot[i]; }
    tot_act += sg_act_tot[i];
  }
  const uint pair_off = base_cnt + sg_cnt_off;
  const uint job_idx = base_act + sg_act_off;
  if (cnt > 0u) {
    PackJob jb = pinned_jobs[t];
    jb.pair_offset = pair_off;
    jb.count = cnt;
    out_jobs[job_idx] = jb;
    uint k = 0u;
    for (uint p = 0u; p < total; ++p) {
      if (pick[p] == t) {
        const uint r = p / a.topk;
        out_pairs[pair_off + k] = (r << 16) | (p & 0xFFFFu);
        k += 1u;
      }
    }
  }
  if (t >= tot_act && t < a.max_active) {
    out_jobs[t].count = 0u;
  }
}
