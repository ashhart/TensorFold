// Qwen3.5 LM/DiT/DSpark backbone ops: RMSNorm, loop orthoinj, GDN, RoPE attention, SwiGLU.
struct EmbedArgs { uint T, D; };
kernel void am_embed(
    device const uint* ids [[buffer(0)]],
    device const bf16* table [[buffer(1)]],
    device bf16* out [[buffer(2)]],
    constant EmbedArgs& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]]) {
  if (row >= a.T) return;
  const uint id = ids[row];
  device const bf16* src = table + (ulong)id * a.D;
  device bf16* dst = out + (ulong)row * a.D;
  for (uint i = tid; i < a.D; i += nt) dst[i] = src[i];
}

// Qwen3.5 zero-centred RMSNorm: y = bf16(x * rsqrt(mean(x^2) + eps) * bf16(1 + w)).
struct RmsNormArgs { uint T, D, add_res; float eps; };
[[max_total_threads_per_threadgroup(256)]]
kernel void am_rmsnorm(
    device bf16* x [[buffer(0)]],
    device const bf16* res [[buffer(1)]],
    device const bf16* w [[buffer(2)]],
    device bf16* y [[buffer(3)]],
    constant RmsNormArgs& a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= a.T) return;
  threadgroup float part[32];
  device bf16* xr = x + (ulong)row * a.D;
  device bf16* yr = y + (ulong)row * a.D;
  float ss = 0.0f;
  if (a.add_res) {
    device const bf16* rr = res + (ulong)row * a.D;
    for (uint i = tid; i < a.D; i += nt) {
      const bf16 tot = bf16(float(xr[i]) + float(rr[i]));
      xr[i] = tot;
      const float v = float(tot);
      ss = fma(v, v, ss);
    }
  } else {
    for (uint i = tid; i < a.D; i += nt) {
      const float v = float(xr[i]);
      ss = fma(v, v, ss);
    }
  }
  const float inv = am_rsqrt(am_block_sum(ss, part, nt >> 5, lane, sg) / float(a.D) + a.eps);
  for (uint i = tid; i < a.D; i += nt) {
    const float wf = float(bf16(float(w[i]) + 1.0f));
    yr[i] = bf16(float(xr[i]) * inv * wf);
  }
}

// ACE-Music orthoinj loop boundary: pass 0 saves write and reads initial_state[pos0 + row]; pass > 0 uses hidden.
struct LoopArgs { uint T, D, pos0, is_first, orthoinj; float ortho_eps; };
[[max_total_threads_per_threadgroup(256)]]
kernel void am_loop_boundary(
    device bf16* hidden [[buffer(0)]],
    device const bf16* proj_out [[buffer(1)]],
    device const bf16* scale [[buffer(2)]],
    device const bf16* decay [[buffer(3)]],
    device const bf16* initial_state [[buffer(4)]],
    device bf16* write_buf [[buffer(5)]],
    constant LoopArgs& a [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= a.T) return;
  threadgroup float part[32];
  const ulong off = (ulong)row * a.D;
  device bf16* h = hidden + off;
  device bf16* wb = write_buf + off;
  device const bf16* st = a.is_first ? (initial_state + (ulong)(a.pos0 + row) * a.D) : h;
  float dot_va = 0.0f;
  float dot_aa = 0.0f;
  for (uint i = tid; i < a.D; i += nt) {
    bf16 wv = wb[i];
    if (a.is_first) {
      wv = bf16(float(proj_out[off + i]) * float(scale[i]));
      wb[i] = wv;
    }
    const bf16 ret = bf16(float(st[i]) * float(decay[i]));
    if (a.orthoinj) {
      const float vf = float(ret);
      const float af = float(wv);
      dot_va = fma(vf, af, dot_va);
      dot_aa = fma(af, af, dot_aa);
    } else {
      h[i] = bf16(float(ret) + float(wv));
    }
  }
  if (a.orthoinj) {
    const float sum_va = am_block_sum(dot_va, part, nt >> 5, lane, sg);
    const float sum_aa = am_block_sum(dot_aa, part, nt >> 5, lane, sg);
    const float coeff = sum_va / (sum_aa + a.ortho_eps);
    for (uint i = tid; i < a.D; i += nt) {
      const float wf = float(wb[i]);
      const float ret_f = float(bf16(float(st[i]) * float(decay[i])));
      const bf16 proj_ret = bf16(ret_f - coeff * wf);
      h[i] = bf16(float(proj_ret) + wf);
    }
  }
}

// Causal depthwise conv1d (kernel 4) + SiLU over C=6144 channels; stateful when use_state=1 else zero-padded.
struct ConvArgs { uint T, C, use_state; };
kernel void am_conv1d_silu(
    device const bf16* qkv [[buffer(0)]],
    device const bf16* w [[buffer(1)]],
    device bf16* state [[buffer(2)]],
    device bf16* out [[buffer(3)]],
    constant ConvArgs& a [[buffer(4)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= a.C) return;
  const float w0 = float(w[c * 4 + 0]);
  const float w1 = float(w[c * 4 + 1]);
  const float w2 = float(w[c * 4 + 2]);
  const float w3 = float(w[c * 4 + 3]);
  float s0 = a.use_state ? float(state[c * 3 + 0]) : 0.0f;
  float s1 = a.use_state ? float(state[c * 3 + 1]) : 0.0f;
  float s2 = a.use_state ? float(state[c * 3 + 2]) : 0.0f;
  for (uint t = 0; t < a.T; ++t) {
    const float xv = float(qkv[(ulong)t * a.C + c]);
    float acc = s0 * w0;
    acc = fma(s1, w1, acc);
    acc = fma(s2, w2, acc);
    acc = fma(xv, w3, acc);
    out[(ulong)t * a.C + c] = bf16(am_silu(acc));
    s0 = s1;
    s1 = s2;
    s2 = xv;
  }
  if (a.use_state) {
    state[c * 3 + 0] = bf16(s0);
    state[c * 3 + 1] = bf16(s1);
    state[c * 3 + 2] = bf16(s2);
  }
}

// GDN prep: L2-norm Q (scaled by 1/sqrt(128)) and K into normed_qk; compute FP32 decay and beta per (t, head).
struct GdnPrepArgs { uint T, H, D; };
[[max_total_threads_per_threadgroup(128)]]
kernel void am_gdn_prep(
    device const bf16* conv_out [[buffer(0)]],
    device const bf16* a_proj [[buffer(1)]],
    device const bf16* b_proj [[buffer(2)]],
    device const bf16* A_log [[buffer(3)]],
    device const bf16* dt_bias [[buffer(4)]],
    device float* qk_norm [[buffer(5)]],
    device float* gates [[buffer(6)]],
    constant GdnPrepArgs& a [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[32];
  const uint t = gid.x;
  const uint h = gid.y;
  if (t >= a.T || h >= a.H) return;
  const uint key_dim = a.H * a.D;
  const ulong row_base = (ulong)t * (key_dim * 3u);
  const float qv = float(conv_out[row_base + h * a.D + tid]);
  const float kv = float(conv_out[row_base + key_dim + h * a.D + tid]);
  const float qs = am_block_sum(qv * qv, part, a.D >> 5, lane, sg);
  const float ks = am_block_sum(kv * kv, part, a.D >> 5, lane, sg);
  const float q_scale = 1.0f / sqrt(float(a.D));
  const ulong out_base = (ulong)t * (key_dim * 2u);
  qk_norm[out_base + h * a.D + tid] = qv * (1.0f / sqrt(qs + 1e-6f)) * q_scale;
  qk_norm[out_base + key_dim + h * a.D + tid] = kv * (1.0f / sqrt(ks + 1e-6f));
  if (tid == 0) {
    const float av = float(a_proj[(ulong)t * a.H + h]) + float(dt_bias[h]);
    const float decay = am_exp(-am_exp(float(A_log[h])) * am_softplus(av));
    const float beta = float(bf16(am_sigmoid(float(b_proj[(ulong)t * a.H + h]))));
    gates[((ulong)t * a.H + h) * 2u + 0u] = decay;
    gates[((ulong)t * a.H + h) * 2u + 1u] = beta;
  }
}

// Exact FP32 GDN recurrence for 16 heads x 128 value rows: each thread holds one 128-dim state row in registers.
struct GdnStepArgs { uint T, H, D, use_state; };
[[max_total_threads_per_threadgroup(128)]]
kernel void am_gdn_step(
    device const float* qk_norm [[buffer(0)]],
    device const bf16* conv_out [[buffer(1)]],
    device const float* gates [[buffer(2)]],
    device float* S [[buffer(3)]],
    device bf16* out [[buffer(4)]],
    constant GdnStepArgs& a [[buffer(5)]],
    uint h [[threadgroup_position_in_grid]],
    uint v [[thread_index_in_threadgroup]]) {
  if (h >= a.H || v >= a.D) return;
  const uint key_dim = a.H * a.D;
  device float* srow = S + ((ulong)h * a.D + v) * a.D;
  float row[128];
  if (a.use_state) {
    for (uint j = 0; j < 128; ++j) row[j] = srow[j];
  } else {
    for (uint j = 0; j < 128; ++j) row[j] = 0.0f;
  }
  for (uint t = 0; t < a.T; ++t) {
    device const float* q = qk_norm + (ulong)t * (key_dim * 2u) + h * a.D;
    device const float* k = q + key_dim;
    const float val = float(conv_out[(ulong)t * (key_dim * 3u) + key_dim * 2u + h * a.D + v]);
    const float decay = gates[((ulong)t * a.H + h) * 2u + 0u];
    const float beta = gates[((ulong)t * a.H + h) * 2u + 1u];
    float pred = 0.0f;
    for (uint j = 0; j < 128; ++j) {
      row[j] *= decay;
      pred = fma(row[j], k[j], pred);
    }
    const float delta = beta * (val - pred);
    float acc = 0.0f;
    for (uint j = 0; j < 128; ++j) {
      row[j] = fma(delta, k[j], row[j]);
      acc = fma(row[j], q[j], acc);
    }
    out[(ulong)t * key_dim + h * a.D + v] = bf16(acc);
  }
  if (a.use_state) {
    for (uint j = 0; j < 128; ++j) srow[j] = row[j];
  }
}

// Qwen3.5 GDN output norm: bf16(bf16(rms(o) * w) * bf16(silu(z))) with plain weight w (not 1 + w).
struct GatedNormArgs { uint T, H, D; float eps; };
[[max_total_threads_per_threadgroup(128)]]
kernel void am_gated_norm(
    device const bf16* o [[buffer(0)]],
    device const bf16* z [[buffer(1)]],
    device const bf16* w [[buffer(2)]],
    device bf16* y [[buffer(3)]],
    constant GatedNormArgs& a [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[32];
  const uint t = gid.x;
  const uint h = gid.y;
  if (t >= a.T || h >= a.H) return;
  const ulong idx = (ulong)t * (a.H * a.D) + h * a.D + i;
  const float xv = float(o[idx]);
  const float ss = am_block_sum(xv * xv, part, a.D >> 5, lane, sg);
  const float inv = am_rsqrt(ss / float(a.D) + a.eps);
  const float normed = float(bf16(xv * inv * float(w[i])));
  const float gated = float(bf16(am_silu(float(z[idx]))));
  y[idx] = bf16(normed * gated);
}

// Fused Q/K zero-centred RMSNorm + partial half-split RoPE + optional gate split + KV cache write.
struct QkPrepArgs { uint T, H, KVH, D, rot_dim, pos0, has_gate, write_cache; float theta, eps; };
[[max_total_threads_per_threadgroup(256)]]
kernel void am_qk_rope_gate(
    device const bf16* q_in [[buffer(0)]],
    device const bf16* k_in [[buffer(1)]],
    device const bf16* v_in [[buffer(2)]],
    device const bf16* q_norm_w [[buffer(3)]],
    device const bf16* k_norm_w [[buffer(4)]],
    device bf16* q_out [[buffer(5)]],
    device bf16* gate_out [[buffer(6)]],
    device bf16* k_cache [[buffer(7)]],
    device bf16* v_cache [[buffer(8)]],
    constant QkPrepArgs& a [[buffer(9)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[32];
  threadgroup float tmp[256];
  const uint t = gid.x;
  const uint head = gid.y;
  if (t >= a.T || head >= a.H + a.KVH) return;
  const bool is_k = (head >= a.H);
  const uint h = is_k ? (head - a.H) : head;
  const uint q_stride = a.has_gate ? (a.H * 2u * a.D) : (a.H * a.D);
  const uint head_mult = a.has_gate ? 2u : 1u;
  device const bf16* src = is_k ? (k_in + (ulong)t * (a.KVH * a.D) + h * a.D)
                                : (q_in + (ulong)t * q_stride + h * head_mult * a.D);
  device const bf16* nw = is_k ? k_norm_w : q_norm_w;
  const float xv = float(src[i]);
  const float ss = am_block_sum(xv * xv, part, a.D >> 5, lane, sg);
  const float inv = am_rsqrt(ss / float(a.D) + a.eps);
  const float wf = float(bf16(float(nw[i]) + 1.0f));
  tmp[i] = float(bf16(xv * inv * wf));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint hdim = a.rot_dim >> 1;
  bf16 out_val = bf16(tmp[i]);
  if (i < a.rot_dim) {
    const uint pair = (i < hdim) ? i : (i - hdim);
    const float inv_freq = 1.0f / precise::pow(a.theta, float(2u * pair) / float(a.rot_dim));
    const float ang = float(a.pos0 + t) * inv_freq;
    const float c = float(bf16(am_cos(ang)));
    const float s = float(bf16(am_sin(ang)));
    const float x1 = tmp[pair];
    const float x2 = tmp[pair + hdim];
    const float rot = (i < hdim) ? (float(bf16(x1 * c)) - float(bf16(x2 * s)))
                                 : (float(bf16(x2 * c)) + float(bf16(x1 * s)));
    out_val = bf16(rot);
  }
  if (is_k) {
    const uint pos = a.write_cache ? (a.pos0 + t) : t;
    const ulong at = (ulong)pos * (a.KVH * a.D) + h * a.D + i;
    k_cache[at] = out_val;
    v_cache[at] = v_in[(ulong)t * (a.KVH * a.D) + h * a.D + i];
  } else {
    const ulong at = (ulong)t * (a.H * a.D) + h * a.D + i;
    q_out[at] = out_val;
    if (a.has_gate) gate_out[at] = src[a.D + i];
  }
}

// Online-softmax GQA attention (H=8, KVH=2, D=256): causal or bidirectional, optional sigmoid output gate.
struct AttnArgs { uint T, kv_len, pos0, H, KVH, D, causal, has_gate; };
[[max_total_threads_per_threadgroup(256)]]
kernel void am_attention(
    device const bf16* Q [[buffer(0)]],
    device const bf16* K [[buffer(1)]],
    device const bf16* V [[buffer(2)]],
    device const bf16* gate [[buffer(3)]],
    device bf16* out [[buffer(4)]],
    constant AttnArgs& a [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float q_sh[256];
  threadgroup float m_sh[8];
  threadgroup float l_sh[8];
  threadgroup float o_sh[8][256];
  const uint t = gid.x;
  const uint h = gid.y;
  if (t >= a.T || h >= a.H) return;
  const uint kh = h / (a.H / a.KVH);
  const uint kv_limit = a.causal ? min(a.kv_len, a.pos0 + t + 1u) : a.kv_len;
  const float scale = am_rsqrt(float(a.D));
  q_sh[tid] = float(Q[(ulong)t * (a.H * a.D) + h * a.D + tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m_loc = -INFINITY;
  float l_loc = 0.0f;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  // Each of the 8 simdgroups handles a strided subset of key positions j; 32 lanes handle 8 dims each.
  for (uint j = sg; j < kv_limit; j += 8u) {
    device const bf16* kj = K + (ulong)j * (a.KVH * a.D) + kh * a.D;
    device const bf16* vj = V + (ulong)j * (a.KVH * a.D) + kh * a.D;
    float d = 0.0f;
    for (uint u = 0; u < 8u; ++u) {
      const uint col = lane + u * 32u;
      d = fma(q_sh[col], float(kj[col]), d);
    }
    const float score = simd_sum(d) * scale;
    const float m_new = max(m_loc, score);
    const float alpha = (m_loc == -INFINITY) ? 0.0f : am_exp(m_loc - m_new);
    const float w = am_exp(score - m_new);
    l_loc = l_loc * alpha + w;
    for (uint u = 0; u < 8u; ++u) {
      const uint col = lane + u * 32u;
      acc[u] = fma(w, float(vj[col]), acc[u] * alpha);
    }
    m_loc = m_new;
  }
  if (lane == 0) m_sh[sg] = m_loc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float m_all = -INFINITY;
  for (uint s = 0; s < 8u; ++s) m_all = max(m_all, m_sh[s]);
  const float rescale = (m_loc == -INFINITY) ? 0.0f : am_exp(m_loc - m_all);
  if (lane == 0) l_sh[sg] = l_loc * rescale;
  for (uint u = 0; u < 8u; ++u) o_sh[sg][lane + u * 32u] = acc[u] * rescale;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float l_all = 0.0f;
  for (uint s = 0; s < 8u; ++s) l_all += l_sh[s];
  float val = 0.0f;
  for (uint s = 0; s < 8u; ++s) val += o_sh[s][tid];
  float res = (l_all > 0.0f) ? (val / l_all) : 0.0f;
  const ulong out_idx = (ulong)t * (a.H * a.D) + h * a.D + tid;
  if (a.has_gate) res = float(bf16(res)) * float(bf16(am_sigmoid(float(gate[out_idx]))));
  out[out_idx] = bf16(res);
}

struct SwigluArgs { uint n; };
kernel void am_swiglu(
    device const bf16* gate [[buffer(0)]],
    device const bf16* up [[buffer(1)]],
    device bf16* out [[buffer(2)]],
    constant SwigluArgs& a [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= a.n) return;
  const float g = float(bf16(am_silu(float(gate[i]))));
  out[i] = bf16(g * float(up[i]));
}

struct AddArgs { uint n; };
kernel void am_add_bf16(
    device bf16* dst [[buffer(0)]],
    device const bf16* src [[buffer(1)]],
    constant AddArgs& a [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= a.n) return;
  dst[i] = bf16(float(dst[i]) + float(src[i]));
}

struct ReverseArgs { uint T, D; };
kernel void am_reverse_rows(
    device const bf16* src [[buffer(0)]],
    device bf16* dst [[buffer(1)]],
    constant ReverseArgs& a [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x;
  const uint row = gid.y;
  if (col >= a.D || row >= a.T) return;
  dst[(ulong)(a.T - 1u - row) * a.D + col] = src[(ulong)row * a.D + col];
}
