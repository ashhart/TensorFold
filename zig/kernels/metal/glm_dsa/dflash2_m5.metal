// Metal DFlash2 kernels for incoai/GLM-5.3-DFlash2 (6 layers, 6144 hidden, 64 Q / 8 KV heads, dim 128, window 2048).
#include <metal_stdlib>
using namespace metal;

struct Df2TapArgs {
  uint rows, hidden, tap_idx, tap_count;
};

struct Df2NormArgs {
  uint rows, width;
  float eps;
  uint pad;
};

struct Df2ConvArgs {
  uint rows, width, group, block, branch, has_res;
};

struct Df2KvArgs {
  uint rows, kv_heads, dim, ring;
  ulong pos0;
  float eps, theta;
};

struct Df2QkvArgs {
  uint rows, heads, kv_heads, dim;
  ulong pos0;
  float eps, theta;
};

struct Df2AttnArgs {
  uint rows, heads, kv_heads, dim, block, window, ring, chunks;
  ulong ctx_begin, ctx_end, pos0;
  float scale;
  uint pad;
};

struct Df2Top16Args {
  uint rows, vocab, pad0, pad1;
};

// 1. Capture fp32 hidden residual (rounded via bf16) into tap buffer [rows, tap_count * hidden].
[[kernel, max_total_threads_per_threadgroup(256)]] void glm_df2_tap_capture(
    const device float* h [[buffer(0)]], device float* taps [[buffer(1)]],
    constant Df2TapArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint r = tg.y;
  const uint c = tg.x * 256u + t;
  if (r >= a.rows || c >= a.hidden) return;
  const float v = float(bfloat(h[ulong(r) * a.hidden + c]));
  taps[ulong(r) * (a.tap_count * a.hidden) + ulong(a.tap_idx) * a.hidden + c] = v;
}

// 2. Qwen3/DFlash2 RMSNorm: bf16(w * bf16(x * rsqrt(mean(x^2) + eps))), f32 I/O.
[[kernel, max_total_threads_per_threadgroup(256)]] void glm_df2_rms_norm(
    const device float* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]], constant Df2NormArgs& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[8];
  const device float* xr = x + ulong(row) * a.width;
  float sq = 0.0f;
  for (uint i = t; i < a.width; i += 256u) {
    const float v = xr[i];
    sq = fma(v, v, sq);
  }
  sq = simd_sum(sq);
  if (lane == 0u) part[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) total += part[s];
  const float inv = precise::rsqrt(total / float(a.width) + a.eps);
  device float* yr = y + ulong(row) * a.width;
  for (uint i = t; i < a.width; i += 256u) {
    const float nrm = float(bfloat(xr[i] * inv));
    yr[i] = float(bfloat(float(w[i]) * nrm));
  }
}

// 3. Dynamic 2-tap grouped convolution with optional residual add (matches glm_dflash_opt.metal).
[[kernel, max_total_threads_per_threadgroup(1024)]] void glm_df2_conv2(
    const device float* X [[buffer(0)]], const device float* D [[buffer(1)]],
    const device bfloat* B [[buffer(2)]], const device float* R [[buffer(3)]],
    device float* out [[buffer(4)]], constant Df2ConvArgs& a [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  if (row >= a.rows) return;
  const uint width = a.width;
  const uint groups = width / a.group;
  const uint dyn_stride = 4u * groups;
  const bool block_start = (row % a.block) == 0u;
  for (uint col = t; col < width; col += 1024u) {
    const uint g = col / a.group;
    float total = 0.0f;
    for (uint lag = 0u; lag < 2u; ++lag) {
      const float xv = (lag != 0u && block_start) ? 0.0f : X[ulong(row - lag) * width + col];
      const float bv = float(B[(a.branch * 2u + lag) * width + col]);
      const float dv = float(bfloat(D[ulong(row) * dyn_stride + (a.branch * 2u + lag) * groups + g]));
      total = float(bfloat(total + float(bfloat(bv * xv))));
      total = float(bfloat(total + float(bfloat(dv * xv))));
    }
    const float conv = float(bfloat(total));
    if (a.has_res != 0u) {
      out[ulong(row) * width + col] = float(bfloat(R[ulong(row) * width + col] + conv));
    } else {
      out[ulong(row) * width + col] = conv;
    }
  }
}

// 4. Context KV append: per-head k_norm + rotate-half RoPE -> bf16 ring K/V at (pos0 + row) % ring.
[[kernel, max_total_threads_per_threadgroup(32)]] void glm_df2_kv_append(
    const device float* K_raw [[buffer(0)]], const device float* V_raw [[buffer(1)]],
    const device bfloat* kw [[buffer(2)]], device bfloat* K_ring [[buffer(3)]],
    device bfloat* V_ring [[buffer(4)]], constant Df2KvArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y;
  if (head >= a.kv_heads || row >= a.rows) return;
  const ulong pos = a.pos0 + ulong(row);
  const ulong slot = pos % ulong(a.ring);
  const device float* kr = K_raw + (ulong(row) * a.kv_heads + head) * a.dim;
  const device float* vr = V_raw + (ulong(row) * a.kv_heads + head) * a.dim;
  threadgroup float nrm[128];
  float sum = 0.0f;
  for (uint j = 0u; j < 4u; ++j) {
    const float v = kr[4u * lane + j];
    sum = fma(v, v, sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / float(a.dim) + a.eps);
  for (uint j = 0u; j < 4u; ++j) {
    const uint c = 4u * lane + j;
    nrm[c] = float(bfloat(float(bfloat(kr[c] * inv)) * float(kw[c])));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat* kd = K_ring + (slot * a.kv_heads + head) * a.dim;
  device bfloat* vd = V_ring + (slot * a.kv_heads + head) * a.dim;
  const uint pairs = a.dim / 2u;
  for (uint c = lane; c < pairs; c += 32u) {
    const float angle = float(pos) * precise::pow(a.theta, -float(c) / float(pairs));
    const float cs = precise::cos(angle), sn = precise::sin(angle);
    const float l = nrm[c], r = nrm[c + pairs];
    kd[c] = bfloat(l * cs - r * sn);
    kd[c + pairs] = bfloat(r * cs + l * sn);
  }
  for (uint c = lane; c < a.dim; c += 32u) vd[c] = bfloat(vr[c]);
}

// 5. Block QKV prep: q_norm+RoPE -> Q_bf, k_norm+RoPE -> K_bf, V_raw -> V_bf.
[[kernel, max_total_threads_per_threadgroup(32)]] void glm_df2_qkv_prep(
    const device float* Q_raw [[buffer(0)]], const device float* K_raw [[buffer(1)]],
    const device float* V_raw [[buffer(2)]], const device bfloat* qw [[buffer(3)]],
    const device bfloat* kw [[buffer(4)]], device bfloat* Q_bf [[buffer(5)]],
    device bfloat* K_bf [[buffer(6)]], device bfloat* V_bf [[buffer(7)]],
    constant Df2QkvArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : (unit - a.heads);
  const device float* src = is_q ? (Q_raw + (ulong(row) * a.heads + head) * a.dim)
                                 : (K_raw + (ulong(row) * a.kv_heads + head) * a.dim);
  const device bfloat* w = is_q ? qw : kw;
  threadgroup float nrm[128];
  float sum = 0.0f;
  for (uint j = 0u; j < 4u; ++j) {
    const float v = src[4u * lane + j];
    sum = fma(v, v, sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / float(a.dim) + a.eps);
  for (uint j = 0u; j < 4u; ++j) {
    const uint c = 4u * lane + j;
    nrm[c] = float(bfloat(float(bfloat(src[c] * inv)) * float(w[c])));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat* dst = is_q ? (Q_bf + (ulong(row) * a.heads + head) * a.dim)
                            : (K_bf + (ulong(row) * a.kv_heads + head) * a.dim);
  const float p = float(a.pos0 + ulong(row));
  const uint pairs = a.dim / 2u;
  for (uint c = lane; c < pairs; c += 32u) {
    const float angle = p * precise::pow(a.theta, -float(c) / float(pairs));
    const float cs = precise::cos(angle), sn = precise::sin(angle);
    const float l = nrm[c], r = nrm[c + pairs];
    dst[c] = bfloat(l * cs - r * sn);
    dst[c + pairs] = bfloat(r * cs + l * sn);
  }
  if (is_q) return;
  const device float* vr = V_raw + (ulong(row) * a.kv_heads + head) * a.dim;
  device bfloat* vd = V_bf + (ulong(row) * a.kv_heads + head) * a.dim;
  for (uint c = lane; c < a.dim; c += 32u) vd[c] = bfloat(vr[c]);
}

// 6a. DFlash2 GQA attention partials: 8 simdgroups = 8 Q heads per KV head, 128 keys per chunk.
// Context keys [ctx_begin, ctx_end) (subject to sliding window) + all `block` own keys (bidirectional).
[[kernel, max_total_threads_per_threadgroup(256)]] void glm_df2_attend(
    const device bfloat* Q_bf [[buffer(0)]], const device bfloat* K_ring [[buffer(1)]],
    const device bfloat* V_ring [[buffer(2)]], const device bfloat* K_own [[buffer(3)]],
    const device bfloat* V_own [[buffer(4)]], device float* part [[buffer(5)]],
    constant Df2AttnArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint kh = tg.x, row = tg.y, chunk = tg.z;
  const uint G = a.heads / a.kv_heads;
  if (kh >= a.kv_heads || row >= a.rows || sg >= G) return;
  const uint h = kh * G + sg;
  const uint ctx_len = uint(a.ctx_end - a.ctx_begin);
  const uint total_keys = ctx_len + a.block;
  const uint k0 = chunk * 128u;
  const uint k1 = min(total_keys, k0 + 128u);
  const ulong slot = ((ulong(row) * a.heads + h) * a.chunks + chunk) * 130ul;
  if (k0 >= k1) {
    if (lane == 0u) { part[slot] = -INFINITY; part[slot + 1] = 0.0f; }
    return;
  }
  const ulong row_pos = a.pos0 + ulong(row);
  const ulong win_lo = (row_pos + 1ul > ulong(a.window)) ? (row_pos + 1ul - ulong(a.window)) : 0ul;
  const float4 qv = a.scale * float4(*reinterpret_cast<const device bfloat4*>(Q_bf + (ulong(row) * a.heads + h) * 128ul + 4u * lane));
  float4 acc = 0.0f;
  float m = -INFINITY, l = 0.0f;
  for (uint idx = k0; idx < k1; ++idx) {
    const bool is_ctx = idx < ctx_len;
    const device bfloat* kp;
    const device bfloat* vp;
    if (is_ctx) {
      const ulong p_key = a.ctx_begin + ulong(idx);
      if (p_key < win_lo) continue;
      const ulong rslot = p_key % ulong(a.ring);
      kp = K_ring + (rslot * a.kv_heads + kh) * 128ul;
      vp = V_ring + (rslot * a.kv_heads + kh) * 128ul;
    } else {
      const uint own_r = idx - ctx_len;
      kp = K_own + (ulong(own_r) * a.kv_heads + kh) * 128ul;
      vp = V_own + (ulong(own_r) * a.kv_heads + kh) * 128ul;
    }
    const float4 kv = float4(*reinterpret_cast<const device bfloat4*>(kp + 4u * lane));
    const float sc = simd_sum(dot(qv, kv));
    const float mn = max(m, sc);
    const float corr = (m == -INFINITY) ? 0.0f : precise::exp(m - mn);
    const float e = precise::exp(sc - mn);
    l = fma(l, corr, e);
    const float4 vv = float4(*reinterpret_cast<const device bfloat4*>(vp + 4u * lane));
    acc = fma(e, vv, acc * corr);
    m = mn;
  }
  if (lane == 0u) { part[slot] = m; part[slot + 1] = l; }
  *reinterpret_cast<device float4*>(part + slot + 2ul + 4u * lane) = acc;
}

// 6b. Merge chunk partials -> f32 att[rows, heads * 128] (rounded via bf16).
[[kernel, max_total_threads_per_threadgroup(128)]] void glm_df2_attend_merge(
    const device float* part [[buffer(0)]], device float* out [[buffer(1)]],
    constant Df2AttnArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint h = tg.x, row = tg.y;
  if (h >= a.heads || row >= a.rows) return;
  const ulong base = (ulong(row) * a.heads + h) * a.chunks;
  float M = -INFINITY;
  for (uint c = 0u; c < a.chunks; ++c) M = max(M, part[(base + c) * 130ul]);
  float L = 0.0f, acc = 0.0f;
  for (uint c = 0u; c < a.chunks; ++c) {
    const ulong s = (base + c) * 130ul;
    const float mc = part[s];
    if (mc == -INFINITY) continue;
    const float f = precise::exp(mc - M);
    L = fma(part[s + 1ul], f, L);
    acc = fma(part[s + 2ul + t], f, acc);
  }
  out[(ulong(row) * a.heads + h) * 128ul + t] = float(bfloat(L > 0.0f ? (acc / L) : 0.0f));
}

// 7. Single-pass top-16 extraction per row from fp32 logits[rows, vocab].
[[kernel, max_total_threads_per_threadgroup(256)]] void glm_df2_top16(
    const device float* logits [[buffer(0)]], device uint* out_ids [[buffer(1)]],
    device float* out_vals [[buffer(2)]], constant Df2Top16Args& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const device float* src = logits + ulong(row) * a.vocab;
  float bv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint bi[4] = {0u, 0u, 0u, 0u};
  for (uint i = t; i < a.vocab; i += 256u) {
    const float v = src[i];
    if (v > bv[3]) {
      bv[3] = v; bi[3] = i;
      if (bv[3] > bv[2]) { float tv = bv[2]; uint ti = bi[2]; bv[2] = bv[3]; bi[2] = bi[3]; bv[3] = tv; bi[3] = ti; }
      if (bv[2] > bv[1]) { float tv = bv[1]; uint ti = bi[1]; bv[1] = bv[2]; bi[1] = bi[2]; bv[2] = tv; bi[2] = ti; }
      if (bv[1] > bv[0]) { float tv = bv[0]; uint ti = bi[0]; bv[0] = bv[1]; bi[0] = bi[1]; bv[1] = tv; bi[1] = ti; }
    }
  }
  threadgroup float cand_v[1024];
  threadgroup uint cand_i[1024];
  for (uint k = 0u; k < 4u; ++k) {
    cand_v[t * 4u + k] = bv[k];
    cand_i[t * 4u + k] = bi[k];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float sg_v[8];
  threadgroup uint sg_i[8];
  threadgroup uint sg_pos[8];
  for (uint pick = 0u; pick < 16u; ++pick) {
    float lv = -INFINITY;
    uint li = 0u, lp = 0u;
    for (uint j = t; j < 1024u; j += 256u) {
      const float v = cand_v[j];
      if (v > lv || (v == lv && cand_i[j] < li)) { lv = v; li = cand_i[j]; lp = j; }
    }
    for (ushort d = 16; d > 0; d >>= 1) {
      const float pv = simd_shuffle_xor(lv, d);
      const uint pi = simd_shuffle_xor(li, d);
      const uint pp = simd_shuffle_xor(lp, d);
      if (pv > lv || (pv == lv && pi < li)) { lv = pv; li = pi; lp = pp; }
    }
    if (lane == 0u) { sg_v[sg] = lv; sg_i[sg] = li; sg_pos[sg] = lp; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float best_v = sg_v[0];
      uint best_i = sg_i[0], best_p = sg_pos[0];
      for (uint s = 1u; s < 8u; ++s) {
        if (sg_v[s] > best_v || (sg_v[s] == best_v && sg_i[s] < best_i)) {
          best_v = sg_v[s]; best_i = sg_i[s]; best_p = sg_pos[s];
        }
      }
      out_ids[row * 16u + pick] = best_i;
      out_vals[row * 16u + pick] = best_v;
      cand_v[best_p] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
