// LTX-2.5 DiT and 1D connector kernels: AdaLN RMS/LayerNorm, gating, QK-norm, split RoPE, GELU, register pack.
#include <metal_stdlib>
using namespace metal;

inline float ltx2_dit_tg_sum(float v, threadgroup float* part, uint n, uint lane, uint sg) {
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

struct Ltx2DitModParams {
  uint rows;
  uint width;
  uint ada_stride;
  uint has_table;
  float eps;
};

// Weightless RMSNorm (eps=1e-6) + AdaLN (1 + scale)*norm(x) + shift; ada_stride=0 broadcasts [D].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_dit_rms_modulate(
    const device bfloat* x [[buffer(0)]], const device bfloat* shift_in [[buffer(1)]],
    const device bfloat* scale_in [[buffer(2)]], const device float* table_shift [[buffer(3)]],
    const device float* table_scale [[buffer(4)]], device bfloat* y [[buffer(5)]],
    constant Ltx2DitModParams& p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows || p.width == 0) return;
  threadgroup float part[33];
  const device bfloat* xr = x + ulong(row) * p.width;
  device bfloat* yr = y + ulong(row) * p.width;
  const device bfloat* shr = shift_in + ulong(row) * p.ada_stride;
  const device bfloat* scr = scale_in + ulong(row) * p.ada_stride;
  float ss = 0.0f;
  for (uint i = tid; i < p.width; i += n) {
    const float v = float(xr[i]);
    ss = fma(v, v, ss);
  }
  const float inv = metal::precise::rsqrt(ltx2_dit_tg_sum(ss, part, n, lane, sg) / float(p.width) + p.eps);
  for (uint i = tid; i < p.width; i += n) {
    const float sh = float(shr[i]) + (p.has_table != 0 ? table_shift[i] : 0.0f);
    const float sc = float(scr[i]) + (p.has_table != 0 ? table_scale[i] : 0.0f);
    yr[i] = bfloat((float(xr[i]) * inv) * (1.0f + sc) + sh);
  }
}

// Final weightless LayerNorm (mean subtraction, eps=1e-6) + (1 + scale) * ln(x) + shift with F32 table offsets.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_dit_ln_modulate(
    const device bfloat* x [[buffer(0)]], const device bfloat* shift_in [[buffer(1)]],
    const device bfloat* scale_in [[buffer(2)]], const device float* table_shift [[buffer(3)]],
    const device float* table_scale [[buffer(4)]], device bfloat* y [[buffer(5)]],
    constant Ltx2DitModParams& p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows || p.width == 0) return;
  threadgroup float part[33];
  const device bfloat* xr = x + ulong(row) * p.width;
  device bfloat* yr = y + ulong(row) * p.width;
  const device bfloat* shr = shift_in + ulong(row) * p.ada_stride;
  const device bfloat* scr = scale_in + ulong(row) * p.ada_stride;
  float s = 0.0f;
  for (uint i = tid; i < p.width; i += n) s += float(xr[i]);
  const float mean = ltx2_dit_tg_sum(s, part, n, lane, sg) / float(p.width);
  float vv = 0.0f;
  for (uint i = tid; i < p.width; i += n) {
    const float d = float(xr[i]) - mean;
    vv = fma(d, d, vv);
  }
  const float inv = metal::precise::rsqrt(ltx2_dit_tg_sum(vv, part, n, lane, sg) / float(p.width) + p.eps);
  for (uint i = tid; i < p.width; i += n) {
    const float sh = float(shr[i]) + (p.has_table != 0 ? table_shift[i] : 0.0f);
    const float sc = float(scr[i]) + (p.has_table != 0 ? table_scale[i] : 0.0f);
    yr[i] = bfloat(((float(xr[i]) - mean) * inv) * (1.0f + sc) + sh);
  }
}

struct Ltx2DitGateResParams {
  uint rows;
  uint width;
  uint gate_stride;
  uint has_table;
};

// Gated residual add: x = bfloat(x + y * (gate + table_gate)); gate_stride=0 broadcasts [D], else [T, stride].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_dit_gate_residual(
    device bfloat* x [[buffer(0)]], const device bfloat* y [[buffer(1)]],
    const device bfloat* gate_in [[buffer(2)]], const device float* table_gate [[buffer(3)]],
    constant Ltx2DitGateResParams& p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.width || at.y >= p.rows) return;
  const ulong gi = ulong(at.y) * p.gate_stride + at.x;
  const float g = float(gate_in[gi]) + (p.has_table != 0 ? table_gate[at.x] : 0.0f);
  const ulong idx = ulong(at.y) * p.width + at.x;
  x[idx] = bfloat(float(x[idx]) + float(y[idx]) * g);
}

struct Ltx2DitRowBiasParams {
  uint row_start;
  uint row_count;
  uint total_rows;
  uint width;
};

// Adds [width] bias to rows [row_start, row_start + row_count) of x (e.g. keyframes_abs_pos_embedding on frame 0).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_dit_add_bias_row0(
    device bfloat* x [[buffer(0)]], const device bfloat* bias [[buffer(1)]],
    constant Ltx2DitRowBiasParams& p [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.width || at.y >= p.row_count) return;
  const uint r = p.row_start + at.y;
  if (r >= p.total_rows) return;
  const ulong idx = ulong(r) * p.width + at.x;
  x[idx] = bfloat(float(x[idx]) + float(bias[at.x]));
}

struct Ltx2DitNormParams {
  uint rows;
  uint width;
  float eps;
};

// Full-dimension RMSNorm across D_inner (4096 or 2048, eps=1e-6) with learnable [D_inner] weight.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_dit_full_qk_norm(
    const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]], constant Ltx2DitNormParams& p [[buffer(3)]],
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
  const float inv = metal::precise::rsqrt(ltx2_dit_tg_sum(ss, part, n, lane, sg) / float(p.width) + p.eps);
  for (uint i = tid; i < p.width; i += n) {
    yr[i] = bfloat((float(xr[i]) * inv) * float(w[i]));
  }
}

struct Ltx2DitRopeParams {
  uint seq_len;
  uint heads;
  uint head_dim;
  uint cos_heads;
};

// Split-half RoPE on [T, H, D_head] using BF16 cos/sin [cos_heads, T, D_head/2] (D_head 128 or 64).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_dit_apply_split_rope(
    device bfloat* x [[buffer(0)]], const device bfloat* cos_tab [[buffer(1)]],
    const device bfloat* sin_tab [[buffer(2)]], constant Ltx2DitRopeParams& p [[buffer(3)]],
    uint3 at [[thread_position_in_grid]]) {
  const uint half_d = p.head_dim >> 1;
  if ((p.head_dim & 1u) != 0 || half_d == 0 || at.x >= half_d || at.y >= p.heads || at.z >= p.seq_len) return;
  if (p.cos_heads != 1 && p.cos_heads != p.heads) return;
  const uint ch = p.cos_heads == 1 ? 0 : at.y;
  const ulong cs_idx = (ulong(ch) * p.seq_len + at.z) * half_d + at.x;
  const float c = float(cos_tab[cs_idx]);
  const float s = float(sin_tab[cs_idx]);
  const ulong base = (ulong(at.z) * p.heads + at.y) * p.head_dim;
  const float x1 = float(x[base + at.x]);
  const float x2 = float(x[base + at.x + half_d]);
  x[base + at.x] = bfloat(x1 * c - x2 * s);
  x[base + at.x + half_d] = bfloat(x2 * c + x1 * s);
}

struct Ltx2DitHeadGateParams {
  uint seq_len;
  uint heads;
  uint head_dim;
};

// Per-head attention output gate: attn_out[t, h, d] *= 2.0 * sigmoid(gate_logits[t, h]) in F32 -> BF16.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_dit_head_gate(
    device bfloat* attn_out [[buffer(0)]], const device bfloat* gate_logits [[buffer(1)]],
    constant Ltx2DitHeadGateParams& p [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
  if (at.x >= p.head_dim || at.y >= p.heads || at.z >= p.seq_len) return;
  const float lg = float(gate_logits[ulong(at.z) * p.heads + at.y]);
  const float g = 2.0f / (1.0f + metal::precise::exp(-lg));
  const ulong idx = (ulong(at.z) * p.heads + at.y) * p.head_dim + at.x;
  attn_out[idx] = bfloat(float(attn_out[idx]) * g);
}

// In-place gelu_pytorch_tanh on BF16 tensor [count].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_dit_gelu_tanh(
    device bfloat* x [[buffer(0)]], constant uint& count [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (i >= count) return;
  const float v = float(x[i]);
  const float inner = 0.79788456080286536f * (v + 0.044715f * v * v * v);
  x[i] = bfloat(0.5f * v * (1.0f + metal::precise::tanh(inner)));
}

struct Ltx2DitX0Params {
  uint rows;
  uint width;
  uint per_token_sigma;
  float sigma;
};

// Flow-matching x0 conversion in F32: x0 = latent - vel * sigma (scalar or per-token sigma[row]).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_dit_x0_from_vel(
    const device float* latent [[buffer(0)]], const device float* vel [[buffer(1)]],
    const device float* sigma_vec [[buffer(2)]], device float* x0 [[buffer(3)]],
    constant Ltx2DitX0Params& p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.width || at.y >= p.rows) return;
  const float s = p.per_token_sigma != 0 ? sigma_vec[at.y] : p.sigma;
  const ulong idx = ulong(at.y) * p.width + at.x;
  x0[idx] = latent[idx] - vel[idx] * s;
}

// Flow-matching x0 conversion from BF16 velocity to F32: x0 = latent - float(vel_bf16) * sigma.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_dit_x0_from_vel_bf16(
    const device float* latent [[buffer(0)]], const device bfloat* vel [[buffer(1)]],
    const device float* sigma_vec [[buffer(2)]], device float* x0 [[buffer(3)]],
    constant Ltx2DitX0Params& p [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.width || at.y >= p.rows) return;
  const float s = p.per_token_sigma != 0 ? sigma_vec[at.y] : p.sigma;
  const ulong idx = ulong(at.y) * p.width + at.x;
  x0[idx] = latent[idx] - float(vel[idx]) * s;
}

struct Ltx2ConnPackParams {
  uint seq_len;
  uint dim;
  uint num_regs;
};

// Stable-packs mask!=0 rows to [0..L_valid-1] and fills [L_valid..seq_len-1] with regs[pos % num_regs].
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_connector_pack_registers(
    const device bfloat* x [[buffer(0)]], const device uint* mask [[buffer(1)]],
    const device bfloat* regs [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant Ltx2ConnPackParams& p [[buffer(4)]], uint out_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (out_pos >= p.seq_len || p.dim == 0 || p.num_regs == 0) return;
  threadgroup uint sg_tot[8];
  threadgroup uint tg_src;
  if (tid == 0) tg_src = p.seq_len;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint seen = 0;
  uint found = p.seq_len;
  for (uint base = 0; base < p.seq_len && found == p.seq_len; base += 256) {
    const uint idx = base + tid;
    const uint v = (idx < p.seq_len && mask[idx] != 0) ? 1u : 0u;
    const uint sp = simd_prefix_exclusive_sum(v);
    const uint st = simd_sum(v);
    if (lane == 0) sg_tot[sg] = st;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0;
    for (uint s = 0; s < sg; s++) sg_off += sg_tot[s];
    uint blk_tot = 0;
    for (uint s = 0; s < 8; s++) blk_tot += sg_tot[s];
    if (v != 0 && (seen + sg_off + sp) == out_pos) tg_src = idx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (out_pos < seen + blk_tot) found = tg_src;
    seen += blk_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const device bfloat* src = (found < p.seq_len)
                                 ? (x + ulong(found) * p.dim)
                                 : (regs + ulong(out_pos % p.num_regs) * p.dim);
  device bfloat* dst = out + ulong(out_pos) * p.dim;
  for (uint d = tid; d < p.dim; d += 256) dst[d] = src[d];
}

struct Ltx2DitSiluParams {
  uint rows;
  uint width;
  uint has_bias;
};

// Timestep MLP SiLU activation in BF16 with optional column bias add (in-place safe).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_adaln_silu_add(
    const device bfloat* x [[buffer(0)]], const device bfloat* bias [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant Ltx2DitSiluParams& p [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.width || at.y >= p.rows) return;
  const ulong idx = ulong(at.y) * p.width + at.x;
  const float v = float(x[idx]) + (p.has_bias != 0 ? float(bias[at.x]) : 0.0f);
  out[idx] = bfloat(v / (1.0f + metal::precise::exp(-v)));
}

// Affine AdaLN modulation without RMSNorm: y = bfloat(x * (1 + scale + table_scale) + (shift + table_shift)).
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void ltx2_dit_affine_modulate(
    const device bfloat* x [[buffer(0)]], const device bfloat* shift_in [[buffer(1)]],
    const device bfloat* scale_in [[buffer(2)]], const device float* table_shift [[buffer(3)]],
    const device float* table_scale [[buffer(4)]], device bfloat* y [[buffer(5)]],
    constant Ltx2DitModParams& p [[buffer(6)]], uint2 at [[thread_position_in_grid]]) {
  if (at.x >= p.width || at.y >= p.rows) return;
  const ulong ai = ulong(at.y) * p.ada_stride + at.x;
  const float sh = float(shift_in[ai]) + (p.has_table != 0 ? table_shift[at.x] : 0.0f);
  const float sc = float(scale_in[ai]) + (p.has_table != 0 ? table_scale[at.x] : 0.0f);
  const ulong idx = ulong(at.y) * p.width + at.x;
  y[idx] = bfloat(float(x[idx]) * (1.0f + sc) + sh);
}
