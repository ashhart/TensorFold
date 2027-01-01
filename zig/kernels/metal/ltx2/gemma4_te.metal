// Gemma 4 text encoder kernels for LTX-2.5: embed, RMSNorm, QK-RoPE+V-norm, causal attn, GeGLU, feat extract.
#include <metal_stdlib>
using namespace metal;

inline float ltx2_g4_tg_sum(float v, threadgroup float* part, uint n, uint lane, uint sg) {
  v = simd_sum(v);
  if (lane == 0) part[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float s = lane < (n + 31) / 32 ? part[lane] : 0.0f;
    s = simd_sum(s);
    if (lane == 0) part[32] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float out = part[32];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out;
}

inline float ltx2_g4_gelu_tanh(float x) {
  const float inner = 0.79788456080286536f * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + metal::precise::tanh(inner));
}

struct Ltx2G4EmbedParams {
  uint rows;
  uint width;
  uint vocab;
  float scale;
};

// BF16 embedding gather [T] -> [T, D] multiplied by bfloat(scale) (62.0 for D=3840).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_g4_embed_scale(
    const device uint* ids [[buffer(0)]], const device bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant Ltx2G4EmbedParams& p [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.width || at.y >= p.rows) return;
  const uint id = ids[at.y];
  const ulong dst = ulong(at.y) * p.width + at.x;
  if (id >= p.vocab) {
    out[dst] = bfloat(0.0f);
    return;
  }
  const float sc = float(bfloat(p.scale));
  out[dst] = bfloat(float(table[ulong(id) * p.width + at.x]) * sc);
}

struct Ltx2G4NormParams {
  uint rows;
  uint width;
  float eps;
};

// Gemma 4 RMSNorm: y = bfloat((x_f32 * rsqrt(mean(x_f32^2) + eps)) * w_f32), direct * w.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_g4_rms_norm(
    const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]], constant Ltx2G4NormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint n [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows || p.width == 0) return;
  threadgroup float part[33];
  const device bfloat* xr = x + ulong(row) * p.width;
  device bfloat* yr = y + ulong(row) * p.width;
  float ss = 0.0f;
  for (uint i = tid; i < p.width; i += n) {
    const float v = float(xr[i]);
    ss = fma(v, v, ss);
  }
  const float inv = metal::precise::rsqrt(ltx2_g4_tg_sum(ss, part, n, lane, sg) / float(p.width) + p.eps);
  for (uint i = tid; i < p.width; i += n) {
    yr[i] = bfloat((float(xr[i]) * inv) * float(w[i]));
  }
}

// Weightless RMSNorm across [rows, width] for per-head v_norm and weightless connector/DiT norms.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_g4_rms_norm_noweight(
    const device bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]],
    constant Ltx2G4NormParams& p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows || p.width == 0) return;
  threadgroup float part[33];
  const device bfloat* xr = x + ulong(row) * p.width;
  device bfloat* yr = y + ulong(row) * p.width;
  float ss = 0.0f;
  for (uint i = tid; i < p.width; i += n) {
    const float v = float(xr[i]);
    ss = fma(v, v, ss);
  }
  const float inv = metal::precise::rsqrt(ltx2_g4_tg_sum(ss, part, n, lane, sg) / float(p.width) + p.eps);
  for (uint i = tid; i < p.width; i += n) {
    yr[i] = bfloat(float(xr[i]) * inv);
  }
}

struct Ltx2G4ResParams {
  uint count;
  uint apply_scalar;
};

// Residual add h = r + x, optionally multiplied by scalar[0] (in BF16 order).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_g4_add_scale_residual(
    const device bfloat* r [[buffer(0)]], const device bfloat* x [[buffer(1)]],
    const device bfloat* scalar [[buffer(2)]], device bfloat* dst [[buffer(3)]],
    constant Ltx2G4ResParams& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i >= p.count) return;
  float v = float(bfloat(float(r[i]) + float(x[i])));
  if (p.apply_scalar != 0) v = float(bfloat(v * float(scalar[0])));
  dst[i] = bfloat(v);
}

// In-place layer scalar multiply: h = h * bfloat(layer_scalar[0]).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_g4_mul_scalar(
    device bfloat* h [[buffer(0)]], const device bfloat* scalar [[buffer(1)]],
    constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  h[i] = bfloat(float(h[i]) * float(scalar[0]));
}

struct Ltx2G4QkRopeParams {
  uint seq_len;
  uint n_q;
  uint n_kv;
  uint head_dim;
  uint k_eq_v;
  float eps;
};

// Per-head q_norm+RoPE on Q [T, n_q, D], k_norm+RoPE on K [T, n_kv, D], and v_norm on V (reads raw K if k_eq_v).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_g4_qk_rope_vnorm(
    device bfloat* Q [[buffer(0)]], device bfloat* K [[buffer(1)]], device bfloat* V [[buffer(2)]],
    const device bfloat* q_norm [[buffer(3)]], const device bfloat* k_norm [[buffer(4)]],
    const device bfloat* cos_tab [[buffer(5)]], const device bfloat* sin_tab [[buffer(6)]],
    constant Ltx2G4QkRopeParams& p [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg_sz [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = tg.x, slot = tg.y, n = tg_sz.x * tg_sz.y;
  if (t >= p.seq_len || slot >= p.n_q + p.n_kv || p.head_dim == 0 || p.head_dim > 512 || (p.head_dim & 1u) != 0) {
    return;
  }
  threadgroup float part[33];
  threadgroup float buf[512];
  const uint half_d = p.head_dim >> 1;
  const device bfloat* cs = cos_tab + ulong(t) * p.head_dim;
  const device bfloat* sn = sin_tab + ulong(t) * p.head_dim;
  if (slot < p.n_q) {
    device bfloat* qh = Q + (ulong(t) * p.n_q + slot) * p.head_dim;
    float ss = 0.0f;
    for (uint d = tid; d < p.head_dim; d += n) {
      const float v = float(qh[d]);
      buf[d] = v;
      ss = fma(v, v, ss);
    }
    const float inv = metal::precise::rsqrt(ltx2_g4_tg_sum(ss, part, n, lane, sg) / float(p.head_dim) + p.eps);
    for (uint d = tid; d < p.head_dim; d += n) {
      buf[d] = float(bfloat((buf[d] * inv) * float(q_norm[d])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < p.head_dim; d += n) {
      const uint partner = d < half_d ? d + half_d : d - half_d;
      const float c = float(cs[d]), s = float(sn[d]);
      const float rotated = d < half_d ? (buf[d] * c - buf[partner] * s) : (buf[d] * c + buf[partner] * s);
      qh[d] = bfloat(rotated);
    }
    return;
  }
  const uint kv = slot - p.n_q;
  device bfloat* kh = K + (ulong(t) * p.n_kv + kv) * p.head_dim;
  device bfloat* vh = V + (ulong(t) * p.n_kv + kv) * p.head_dim;
  float kss = 0.0f, vss = 0.0f;
  for (uint d = tid; d < p.head_dim; d += n) {
    const float kv_val = float(kh[d]);
    buf[d] = kv_val;
    kss = fma(kv_val, kv_val, kss);
    const float vv_val = p.k_eq_v != 0 ? kv_val : float(vh[d]);
    vss = fma(vv_val, vv_val, vss);
  }
  const float inv_v = metal::precise::rsqrt(ltx2_g4_tg_sum(vss, part, n, lane, sg) / float(p.head_dim) + p.eps);
  for (uint d = tid; d < p.head_dim; d += n) {
    const float vv_val = p.k_eq_v != 0 ? buf[d] : float(vh[d]);
    vh[d] = bfloat(vv_val * inv_v);
  }
  const float inv_k = metal::precise::rsqrt(ltx2_g4_tg_sum(kss, part, n, lane, sg) / float(p.head_dim) + p.eps);
  for (uint d = tid; d < p.head_dim; d += n) {
    buf[d] = float(bfloat((buf[d] * inv_k) * float(k_norm[d])));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = tid; d < p.head_dim; d += n) {
    const uint partner = d < half_d ? d + half_d : d - half_d;
    const float c = float(cs[d]), s = float(sn[d]);
    const float rotated = d < half_d ? (buf[d] * c - buf[partner] * s) : (buf[d] * c + buf[partner] * s);
    kh[d] = bfloat(rotated);
  }
}

struct Ltx2G4AttnParams {
  uint seq_len;
  uint n_q;
  uint n_kv;
  uint head_dim;
  uint window;
  float scale;
};

// Causal prompt attention with scale=1.0, sliding window, left-pad mask, head_dim 256/512, F32 online softmax.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_g4_causal_attn(
    const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]], const device uint* mask [[buffer(3)]],
    device bfloat* O [[buffer(4)]], constant Ltx2G4AttnParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint q_pos = tg.x, q_head = tg.y;
  if (q_pos >= p.seq_len || q_head >= p.n_q || p.n_kv == 0 || (p.n_q % p.n_kv) != 0) return;
  if (p.head_dim == 0 || p.head_dim > 512 || (p.head_dim & 31u) != 0) return;
  device bfloat* out_row = O + (ulong(q_pos) * p.n_q + q_head) * p.head_dim;
  if (mask[q_pos] == 0) {
    for (uint d = tid; d < p.head_dim; d += 256) out_row[d] = bfloat(0.0f);
    return;
  }
  const uint per = p.head_dim >> 5;
  const uint kv_head = q_head / (p.n_q / p.n_kv);
  const device bfloat* q_row = Q + (ulong(q_pos) * p.n_q + q_head) * p.head_dim;
  float q_reg[16];
  float acc_reg[16];
  for (uint i = 0; i < per; i++) {
    q_reg[i] = float(q_row[lane + 32 * i]);
    acc_reg[i] = 0.0f;
  }
  const uint k_lo = (p.window > 0 && q_pos + 1 > p.window) ? (q_pos + 1 - p.window) : 0;
  float m_sg = -INFINITY;
  float l_sg = 0.0f;
  for (uint k = k_lo + sg; k <= q_pos; k += 8) {
    if (mask[k] == 0) continue;
    const ulong kv_off = (ulong(k) * p.n_kv + kv_head) * p.head_dim;
    const device bfloat* k_row = K + kv_off;
    const device bfloat* v_row = V + kv_off;
    float dot = 0.0f;
    for (uint i = 0; i < per; i++) dot = fma(q_reg[i], float(k_row[lane + 32 * i]), dot);
    const float score = simd_sum(dot) * p.scale;
    const float m_new = max(m_sg, score);
    const float alpha = m_sg == -INFINITY ? 0.0f : metal::precise::exp(m_sg - m_new);
    const float w = metal::precise::exp(score - m_new);
    l_sg = l_sg * alpha + w;
    for (uint i = 0; i < per; i++) acc_reg[i] = fma(w, float(v_row[lane + 32 * i]), acc_reg[i] * alpha);
    m_sg = m_new;
  }
  threadgroup float sg_m[8];
  threadgroup float sg_l[8];
  threadgroup float red[8][128];
  if (lane == 0) sg_m[sg] = m_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m_all = -INFINITY;
  for (uint s = 0; s < 8; s++) m_all = max(m_all, sg_m[s]);
  if (m_all == -INFINITY) {
    for (uint d = tid; d < p.head_dim; d += 256) out_row[d] = bfloat(0.0f);
    return;
  }
  const float scale_sg = m_sg == -INFINITY ? 0.0f : metal::precise::exp(m_sg - m_all);
  if (lane == 0) sg_l[sg] = l_sg * scale_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float l_all = 0.0f;
  for (uint s = 0; s < 8; s++) l_all += sg_l[s];
  const float inv_l = l_all > 0.0f ? (1.0f / l_all) : 0.0f;
  for (uint base = 0; base < per; base += 4) {
    const uint cnt = min(4u, per - base);
    for (uint j = 0; j < cnt; j++) red[sg][j * 32 + lane] = acc_reg[base + j] * scale_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < cnt) {
      float sum = 0.0f;
      for (uint s = 0; s < 8; s++) sum += red[s][sg * 32 + lane];
      out_row[lane + 32 * (base + sg)] = bfloat(sum * inv_l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// GeGLU activation: bfloat(gelu_pytorch_tanh(gate) * up) in F32.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_g4_geglu(
    const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant uint& count [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  out[i] = bfloat(ltx2_g4_gelu_tanh(float(gate[i])) * float(up[i]));
}

struct Ltx2G4FeatParams {
  uint seq_len;
  uint layers;
  uint dim;
  float eps;
  float scale;
};

// FeatureExtractorV2: per-token per-layer RMSNorm on [L, T, D], writes [T, D*L] at d*L+l, zeroes masked, scales.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_g4_feat_extract_v2(
    const device bfloat* stacked [[buffer(0)]], const device uint* mask [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant Ltx2G4FeatParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint2 tg_sz [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = tg.x, l = tg.y, n = tg_sz.x * tg_sz.y;
  if (t >= p.seq_len || l >= p.layers || p.dim == 0) return;
  device bfloat* out_row = out + ulong(t) * (ulong(p.dim) * p.layers);
  if (mask[t] == 0) {
    for (uint d = tid; d < p.dim; d += n) out_row[ulong(d) * p.layers + l] = bfloat(0.0f);
    return;
  }
  threadgroup float part[33];
  const device bfloat* xr = stacked + (ulong(l) * p.seq_len + t) * p.dim;
  float ss = 0.0f;
  for (uint d = tid; d < p.dim; d += n) {
    const float v = float(xr[d]);
    ss = fma(v, v, ss);
  }
  const float inv = metal::precise::rsqrt(ltx2_g4_tg_sum(ss, part, n, lane, sg) / float(p.dim) + p.eps);
  for (uint d = tid; d < p.dim; d += n) {
    out_row[ulong(d) * p.layers + l] = bfloat((float(xr[d]) * inv) * p.scale);
  }
}
