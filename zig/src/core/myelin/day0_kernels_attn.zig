//! Day-0 Metal kernel sources (tail): fused add+norm, GEMV/QKV/GateUp, RoPE, GQA, Argmax, SharedGate.

/// Single source of truth for day0_fused_add_norm (shared by baseline library and Myelin oracle).
pub const add_norm_body =
    \\kernel void day0_fused_add_norm(
    \\    const device bfloat* H [[buffer(0)]],
    \\    const device bfloat* R [[buffer(1)]],
    \\    const device bfloat* W [[buffer(2)]],
    \\    device bfloat* HO [[buffer(3)]],
    \\    device bfloat* XO [[buffer(4)]],
    \\    constant NormArgs& a [[buffer(5)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint3 tpg_v [[threads_per_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  threadgroup float red[32];
    \\  const uint tpg = tpg_v.x;
    \\  const uint base = tgid.y * a.hidden;
    \\  float ss = 0.0f;
    \\  if ((a.hidden & 3u) == 0u) {
    \\    float4 hreg4[8];
    \\    uint c = 0;
    \\    for (uint i = tid * 4u; i < a.hidden; i += tpg * 4u, ++c) {
    \\      const bfloat4 hv = *(const device bfloat4*)(H + base + i);
    \\      const bfloat4 rv = *(const device bfloat4*)(R + base + i);
    \\      const bfloat4 hb = bfloat4(float4(hv) + float4(rv));
    \\      *(device bfloat4*)(HO + base + i) = hb;
    \\      const float4 hf = float4(hb);
    \\      if (c < 8u) hreg4[c] = hf;
    \\      ss = fma(hf.x, hf.x, ss);
    \\      ss = fma(hf.y, hf.y, ss);
    \\      ss = fma(hf.z, hf.z, ss);
    \\      ss = fma(hf.w, hf.w, ss);
    \\    }
    \\    ss = simd_sum(ss);
    \\    if (lane == 0u) red[sg] = ss;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float total = 0.0f;
    \\    for (uint s = 0; s < nsg; ++s) total += red[s];
    \\    const float inv = metal::rsqrt(total / float(a.hidden) + a.eps);
    \\    c = 0;
    \\    for (uint i = tid * 4u; i < a.hidden; i += tpg * 4u, ++c) {
    \\      const float4 hf = (c < 8u) ? hreg4[c] : float4(*(const device bfloat4*)(HO + base + i));
    \\      const float4 wf = float4(*(const device bfloat4*)(W + i));
    \\      *(device bfloat4*)(XO + base + i) = bfloat4(wf * (hf * inv));
    \\    }
    \\    return;
    \\  }
    \\  float hreg[16];
    \\  uint c = 0;
    \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\    const bfloat h = bfloat(float(H[base + i]) + float(R[base + i]));
    \\    HO[base + i] = h;
    \\    const float hf = float(h);
    \\    if (c < 16) hreg[c] = hf;
    \\    ss = fma(hf, hf, ss);
    \\  }
    \\  ss = simd_sum(ss);
    \\  if (lane == 0) red[sg] = ss;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f;
    \\  for (uint s = 0; s < nsg; ++s) total += red[s];
    \\  const float inv = metal::rsqrt(total / float(a.hidden) + a.eps);
    \\  c = 0;
    \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\    const float hf = (c < 16) ? hreg[c] : float(HO[base + i]);
    \\    XO[base + i] = bfloat(float(W[i]) * (hf * inv));
    \\  }
    \\}
    \\
;

pub const tail_source = add_norm_body ++
    \\
    \\kernel void day0_fused_add_norm_ext(
    \\    const device bfloat* H [[buffer(0)]],
    \\    const device bfloat* R [[buffer(1)]],
    \\    const device bfloat* W [[buffer(2)]],
    \\    const device bfloat* BIAS [[buffer(3)]],
    \\    device bfloat* HO [[buffer(4)]],
    \\    device bfloat* XO [[buffer(5)]],
    \\    constant NormExtArgs& a [[buffer(6)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint3 tpg_v [[threads_per_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  threadgroup float red[32];
    \\  float hreg[16];
    \\  const uint tpg = tpg_v.x;
    \\  const uint base = tgid.y * a.hidden;
    \\  const bool add_one = (a.flags & 1u) != 0u;
    \\  const bool is_ln = (a.flags & 2u) != 0u;
    \\  if (is_ln) {
    \\    float sm = 0.0f;
    \\    uint c = 0;
    \\    for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\      const bfloat h = bfloat(fma(a.res_scale, float(R[base + i]), float(H[base + i])));
    \\      HO[base + i] = h;
    \\      const float hf = float(h);
    \\      if (c < 16) hreg[c] = hf;
    \\      sm += hf;
    \\    }
    \\    sm = simd_sum(sm);
    \\    if (lane == 0) red[sg] = sm;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float tot_m = 0.0f;
    \\    for (uint s = 0; s < nsg; ++s) tot_m += red[s];
    \\    const float mean = tot_m / float(a.hidden);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float ss = 0.0f;
    \\    c = 0;
    \\    for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\      const float v = ((c < 16) ? hreg[c] : float(HO[base + i])) - mean;
    \\      ss = fma(v, v, ss);
    \\    }
    \\    ss = simd_sum(ss);
    \\    if (lane == 0) red[sg] = ss;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float total = 0.0f;
    \\    for (uint s = 0; s < nsg; ++s) total += red[s];
    \\    const float inv = metal::rsqrt(total / float(a.hidden) + a.eps);
    \\    c = 0;
    \\    for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\      const float v = ((c < 16) ? hreg[c] : float(HO[base + i])) - mean;
    \\      const float w = add_one ? (1.0f + float(W[i])) : float(W[i]);
    \\      XO[base + i] = bfloat(fma(w, v * inv, float(BIAS[i])));
    \\    }
    \\    return;
    \\  }
    \\  float ss = 0.0f;
    \\  uint c = 0;
    \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\    const bfloat h = bfloat(fma(a.res_scale, float(R[base + i]), float(H[base + i])));
    \\    HO[base + i] = h;
    \\    const float hf = float(h);
    \\    if (c < 16) hreg[c] = hf;
    \\    ss = fma(hf, hf, ss);
    \\  }
    \\  ss = simd_sum(ss);
    \\  if (lane == 0) red[sg] = ss;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float total = 0.0f;
    \\  for (uint s = 0; s < nsg; ++s) total += red[s];
    \\  const float inv = metal::rsqrt(total / float(a.hidden) + a.eps);
    \\  c = 0;
    \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
    \\    const float hf = (c < 16) ? hreg[c] : float(HO[base + i]);
    \\    const float w = add_one ? (1.0f + float(W[i])) : float(W[i]);
    \\    XO[base + i] = bfloat(w * (hf * inv));
    \\  }
    \\}
    \\
    \\kernel void day0_gemv_bf16(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    const device bfloat* B [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant GemvArgs& a [[buffer(4)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const device bfloat* wrow = W + size_t(row) * a.k;
    \\  float acc = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (uint j = lane * 8; j < a.k; j += 256) {
    \\      const bf8 xv = *(const device bf8*)(X + j);
    \\      const bf8 wv = *(const device bf8*)(wrow + j);
    \\      acc += dot(float4(xv.a), float4(wv.a)) + dot(float4(xv.b), float4(wv.b));
    \\    }
    \\  } else {
    \\    const uint k4 = a.k & ~3u;
    \\    for (uint j = lane * 4; j < k4; j += 128)
    \\      acc += dot(float4(*(const device bfloat4*)(X + j)), float4(*(const device bfloat4*)(wrow + j)));
    \\    for (uint j = k4 + lane; j < a.k; j += 32) acc = fma(float(X[j]), float(wrow[j]), acc);
    \\  }
    \\  float sum = simd_sum(acc);
    \\  if (lane == 0) {
    \\    if (a.has_bias) sum += float(B[row]);
    \\    Y[row] = bfloat(sum);
    \\  }
    \\}
    \\
    \\kernel void day0_fused_qkv(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* WQ [[buffer(1)]],
    \\    const device bfloat* WK [[buffer(2)]],
    \\    const device bfloat* WV [[buffer(3)]],
    \\    const device bfloat* BQ [[buffer(4)]],
    \\    const device bfloat* BK [[buffer(5)]],
    \\    const device bfloat* BV [[buffer(6)]],
    \\    device bfloat* Q [[buffer(7)]],
    \\    device bfloat* K [[buffer(8)]],
    \\    device bfloat* V [[buffer(9)]],
    \\    constant FusedQkvArgs& a [[buffer(10)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint g_row = tgid.x * nsg + sg;
    \\  const uint total = a.q_dim + 2u * a.kv_dim;
    \\  if (g_row >= total) return;
    \\  const device bfloat* wrow;
    \\  const device bfloat* bias;
    \\  device bfloat* dst;
    \\  uint row, has_b;
    \\  if (g_row < a.q_dim) {
    \\    row = g_row; wrow = WQ + size_t(row) * a.k; bias = BQ; dst = Q; has_b = a.has_q_bias;
    \\  } else if (g_row < a.q_dim + a.kv_dim) {
    \\    row = g_row - a.q_dim; wrow = WK + size_t(row) * a.k; bias = BK; dst = K; has_b = a.has_k_bias;
    \\  } else {
    \\    row = g_row - a.q_dim - a.kv_dim; wrow = WV + size_t(row) * a.k; bias = BV; dst = V; has_b = a.has_v_bias;
    \\  }
    \\  float acc = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (uint j = lane * 8; j < a.k; j += 256) {
    \\      const bf8 xv = *(const device bf8*)(X + j);
    \\      const bf8 wv = *(const device bf8*)(wrow + j);
    \\      acc += dot(float4(xv.a), float4(wv.a)) + dot(float4(xv.b), float4(wv.b));
    \\    }
    \\  } else {
    \\    const uint k4 = a.k & ~3u;
    \\    for (uint j = lane * 4; j < k4; j += 128)
    \\      acc += dot(float4(*(const device bfloat4*)(X + j)), float4(*(const device bfloat4*)(wrow + j)));
    \\    for (uint j = k4 + lane; j < a.k; j += 32) acc = fma(float(X[j]), float(wrow[j]), acc);
    \\  }
    \\  float sum = simd_sum(acc);
    \\  if (lane == 0) {
    \\    if (has_b) sum += float(bias[row]);
    \\    dst[row] = bfloat(sum);
    \\  }
    \\}
    \\
    \\kernel void day0_fused_gate_up_silu(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* WG [[buffer(1)]],
    \\    const device bfloat* WU [[buffer(2)]],
    \\    device bfloat* OUT [[buffer(3)]],
    \\    constant GemvArgs& a [[buffer(4)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint row = tgid.x * nsg + sg;
    \\  if (row >= a.n) return;
    \\  const device bfloat* wg = WG + size_t(row) * a.k;
    \\  const device bfloat* wu = WU + size_t(row) * a.k;
    \\  float ag = 0.0f, au = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (uint j = lane * 8; j < a.k; j += 256) {
    \\      const bf8 xv = *(const device bf8*)(X + j);
    \\      const bf8 g8 = *(const device bf8*)(wg + j);
    \\      const bf8 u8 = *(const device bf8*)(wu + j);
    \\      const float4 xa = float4(xv.a), xb = float4(xv.b);
    \\      ag += dot(xa, float4(g8.a)) + dot(xb, float4(g8.b));
    \\      au += dot(xa, float4(u8.a)) + dot(xb, float4(u8.b));
    \\    }
    \\  } else {
    \\    const uint k4 = a.k & ~3u;
    \\    for (uint j = lane * 4; j < k4; j += 128) {
    \\      const float4 xv = float4(*(const device bfloat4*)(X + j));
    \\      ag += dot(xv, float4(*(const device bfloat4*)(wg + j)));
    \\      au += dot(xv, float4(*(const device bfloat4*)(wu + j)));
    \\    }
    \\    for (uint j = k4 + lane; j < a.k; j += 32) {
    \\      const float xv = float(X[j]);
    \\      ag = fma(xv, float(wg[j]), ag);
    \\      au = fma(xv, float(wu[j]), au);
    \\    }
    \\  }
    \\  const float sg_g = float(bfloat(simd_sum(ag)));
    \\  const float sg_u = float(bfloat(simd_sum(au)));
    \\  if (lane == 0) OUT[row] = bfloat((sg_g / (1.0f + metal::exp(-sg_g))) * sg_u);
    \\}
    \\
    \\kernel void day0_silu_mul(
    \\    const device bfloat* G [[buffer(0)]],
    \\    const device bfloat* U [[buffer(1)]],
    \\    device bfloat* OUT [[buffer(2)]],
    \\    constant uint& N [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid >= N) return;
    \\  const float gf = float(G[gid]);
    \\  OUT[gid] = bfloat((gf / (1.0f + metal::exp(-gf))) * float(U[gid]));
    \\}
    \\
    \\kernel void day0_act_mul(
    \\    const device bfloat* G [[buffer(0)]],
    \\    const device bfloat* U [[buffer(1)]],
    \\    device bfloat* OUT [[buffer(2)]],
    \\    constant ActMulArgs& a [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid >= a.n) return;
    \\  OUT[gid] = bfloat(day0_activate(float(G[gid]), a.act) * float(U[gid]));
    \\}
    \\
    \\kernel void day0_rope_kv_tbl(
    \\    device bfloat* Q [[buffer(0)]],
    \\    const device bfloat* K [[buffer(1)]],
    \\    const device bfloat* V [[buffer(2)]],
    \\    device bfloat* K_CACHE [[buffer(3)]],
    \\    device bfloat* V_CACHE [[buffer(4)]],
    \\    const device float* INV_FREQ [[buffer(5)]],
    \\    constant RopeTblArgs& a [[buffer(6)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  const uint half_d = a.head_dim / 2u;
    \\  const uint half_rot = a.rot_dim / 2u;
    \\  const uint d = gid.x, h = gid.y;
    \\  if (d >= half_d || h >= a.heads + a.kv_heads) return;
    \\  const bool do_rot = (a.no_rope == 0u) && (d < half_rot);
    \\  const uint i0 = (d < half_rot) ? d : (a.rot_dim + (d - half_rot) * 2u);
    \\  const uint i1 = (d < half_rot) ? (d + half_rot) : (i0 + 1u);
    \\  float c = 1.0f, s = 0.0f;
    \\  if (do_rot) {
    \\    const float angle = float(a.pos) * INV_FREQ[d];
    \\    c = metal::cos(angle) * a.mscale;
    \\    s = metal::sin(angle) * a.mscale;
    \\  }
    \\  if (h < a.heads) {
    \\    if (do_rot) {
    \\      const uint base = h * a.head_dim;
    \\      const float q0 = float(Q[base + i0]), q1 = float(Q[base + i1]);
    \\      Q[base + i0] = bfloat(q0 * c - q1 * s);
    \\      Q[base + i1] = bfloat(q1 * c + q0 * s);
    \\    }
    \\  } else {
    \\    const uint kh = h - a.heads;
    \\    const uint kbase = kh * a.head_dim;
    \\    const size_t dst = (size_t(kh) * a.max_seq + a.pos) * a.head_dim;
    \\    if (do_rot) {
    \\      const float k0 = float(K[kbase + i0]), k1 = float(K[kbase + i1]);
    \\      K_CACHE[dst + i0] = bfloat(k0 * c - k1 * s);
    \\      K_CACHE[dst + i1] = bfloat(k1 * c + k0 * s);
    \\    } else {
    \\      K_CACHE[dst + i0] = K[kbase + i0];
    \\      K_CACHE[dst + i1] = K[kbase + i1];
    \\    }
    \\    V_CACHE[dst + i0] = V[kbase + i0];
    \\    V_CACHE[dst + i1] = V[kbase + i1];
    \\  }
    \\}
    \\
    \\kernel void day0_gqa_attn(
    \\    const device bfloat* Q [[buffer(0)]],
    \\    const device bfloat* K_CACHE [[buffer(1)]],
    \\    const device bfloat* V_CACHE [[buffer(2)]],
    \\    device bfloat* OUT [[buffer(3)]],
    \\    constant AttnArgs& a [[buffer(4)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint3 tpg_v [[threads_per_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint tpg = tpg_v.x;
    \\  const uint qh = tgid.x;
    \\  if (qh >= a.heads) return;
    \\  const uint kh = qh / (a.heads / a.kv_heads);
    \\  const uint D = a.head_dim;
    \\  const uint t_start = (a.window > 0u && a.seq_len > a.window) ? (a.seq_len - a.window) : 0u;
    \\  const device bfloat* q = Q + qh * D;
    \\  const device bfloat* kc = K_CACHE + size_t(kh) * a.max_seq * D;
    \\  const device bfloat* vc = V_CACHE + size_t(kh) * a.max_seq * D;
    \\  threadgroup float q_sh[256];
    \\  threadgroup float sg_out[4 * 256];
    \\  threadgroup float sg_m[4];
    \\  threadgroup float sg_l[4];
    \\  for (uint d = tid; d < D; d += tpg) q_sh[d] = float(q[d]);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float m_sg = -INFINITY;
    \\  float l_sg = 0.0f;
    \\  if ((D & 3u) == 0u) {
    \\    const uint n4 = D >> 2u;
    \\    float4 qr0 = (lane < n4) ? float4(q_sh[lane * 4u], q_sh[lane * 4u + 1u], q_sh[lane * 4u + 2u], q_sh[lane * 4u + 3u]) : float4(0.0f);
    \\    float4 qr1 = (lane + 32u < n4) ? float4(q_sh[(lane + 32u) * 4u], q_sh[(lane + 32u) * 4u + 1u], q_sh[(lane + 32u) * 4u + 2u], q_sh[(lane + 32u) * 4u + 3u]) : float4(0.0f);
    \\    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    \\    for (uint t = t_start + sg; t < a.seq_len; t += nsg) {
    \\      const device bfloat4* kt4 = (const device bfloat4*)(kc + size_t(t) * D);
    \\      float dotp = 0.0f;
    \\      if (lane < n4) dotp += dot(qr0, float4(kt4[lane]));
    \\      if (lane + 32u < n4) dotp += dot(qr1, float4(kt4[lane + 32u]));
    \\      float score = simd_sum(dotp) * a.scale;
    \\      if (a.softcap > 0.0f) score = a.softcap * metal::tanh(clamp(score / a.softcap, -15.0f, 15.0f));
    \\      const float m_new = max(m_sg, score);
    \\      const float alpha = (m_sg > -INFINITY) ? metal::exp(m_sg - m_new) : 0.0f;
    \\      const float p = metal::exp(score - m_new);
    \\      l_sg = l_sg * alpha + p;
    \\      m_sg = m_new;
    \\      const device bfloat4* vt4 = (const device bfloat4*)(vc + size_t(t) * D);
    \\      if (lane < n4) o0 = fma(float4(vt4[lane]), p, o0 * alpha);
    \\      if (lane + 32u < n4) o1 = fma(float4(vt4[lane + 32u]), p, o1 * alpha);
    \\    }
    \\    if (lane < n4) {
    \\      const uint b = sg * 256u + lane * 4u;
    \\      sg_out[b] = o0.x; sg_out[b + 1u] = o0.y; sg_out[b + 2u] = o0.z; sg_out[b + 3u] = o0.w;
    \\    }
    \\    if (lane + 32u < n4) {
    \\      const uint b = sg * 256u + (lane + 32u) * 4u;
    \\      sg_out[b] = o1.x; sg_out[b + 1u] = o1.y; sg_out[b + 2u] = o1.z; sg_out[b + 3u] = o1.w;
    \\    }
    \\  } else {
    \\    float os[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    \\    for (uint t = t_start + sg; t < a.seq_len; t += nsg) {
    \\      const device bfloat* kt = kc + size_t(t) * D;
    \\      float dotp = 0.0f;
    \\      for (uint d = lane; d < D; d += 32u) dotp = fma(q_sh[d], float(kt[d]), dotp);
    \\      float score = simd_sum(dotp) * a.scale;
    \\      if (a.softcap > 0.0f) score = a.softcap * metal::tanh(clamp(score / a.softcap, -15.0f, 15.0f));
    \\      const float m_new = max(m_sg, score);
    \\      const float alpha = (m_sg > -INFINITY) ? metal::exp(m_sg - m_new) : 0.0f;
    \\      const float p = metal::exp(score - m_new);
    \\      l_sg = l_sg * alpha + p;
    \\      m_sg = m_new;
    \\      const device bfloat* vt = vc + size_t(t) * D;
    \\      uint c = 0;
    \\      for (uint d = lane; d < D; d += 32u, ++c) os[c] = fma(p, float(vt[d]), os[c] * alpha);
    \\    }
    \\    uint c = 0;
    \\    for (uint d = lane; d < D; d += 32u, ++c) sg_out[sg * 256u + d] = os[c];
    \\  }
    \\  if (lane == 0u) {
    \\    sg_m[sg] = m_sg;
    \\    sg_l[sg] = l_sg;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float m_all = -INFINITY;
    \\  for (uint s = 0; s < nsg; ++s) if (sg_l[s] > 0.0f) m_all = max(m_all, sg_m[s]);
    \\  float sc[4];
    \\  float l_all = 0.0f;
    \\  for (uint s = 0; s < nsg; ++s) {
    \\    sc[s] = (sg_l[s] > 0.0f) ? metal::exp(sg_m[s] - m_all) : 0.0f;
    \\    l_all += sg_l[s] * sc[s];
    \\  }
    \\  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    \\  for (uint d = tid; d < D; d += tpg) {
    \\    float acc = 0.0f;
    \\    for (uint s = 0; s < nsg; ++s) acc = fma(sc[s], sg_out[s * 256u + d], acc);
    \\    OUT[qh * D + d] = bfloat(acc * inv_l);
    \\  }
    \\}
    \\
    \\kernel void day0_split_q_gate(
    \\    const device bfloat* QG [[buffer(0)]],
    \\    device bfloat* Q [[buffer(1)]],
    \\    constant SplitGateArgs& a [[buffer(2)]],
    \\    uint3 gid [[thread_position_in_grid]]) {
    \\  if (gid.x >= a.head_dim || gid.y >= a.heads || gid.z >= a.rows) return;
    \\  const size_t head_idx = size_t(gid.z) * a.heads + gid.y;
    \\  Q[head_idx * a.head_dim + gid.x] = QG[head_idx * 2u * a.head_dim + gid.x];
    \\}
    \\
    \\kernel void day0_apply_attn_gate(
    \\    device bfloat* OUT [[buffer(0)]],
    \\    const device bfloat* QG [[buffer(1)]],
    \\    constant SplitGateArgs& a [[buffer(2)]],
    \\    uint3 gid [[thread_position_in_grid]]) {
    \\  if (gid.x >= a.head_dim || gid.y >= a.heads || gid.z >= a.rows) return;
    \\  const size_t head_idx = size_t(gid.z) * a.heads + gid.y;
    \\  const size_t out_idx = head_idx * a.head_dim + gid.x;
    \\  const float g = float(QG[head_idx * 2u * a.head_dim + a.head_dim + gid.x]);
    \\  const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-g))));
    \\  OUT[out_idx] = bfloat(float(OUT[out_idx]) * sig);
    \\}
    \\
    \\kernel void day0_logit_post(
    \\    device bfloat* LOGITS [[buffer(0)]],
    \\    constant LogitPostArgs& a [[buffer(1)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid >= a.vocab) return;
    \\  float v = float(LOGITS[gid]) * a.inv_scaling;
    \\  if (a.softcap > 0.0f) v = a.softcap * metal::tanh(clamp(v / a.softcap, -15.0f, 15.0f));
    \\  LOGITS[gid] = bfloat(v);
    \\}
    \\
    \\kernel void day0_argmax_stage1(
    \\    const device bfloat* LOGITS [[buffer(0)]],
    \\    device float* BLOCK_VALS [[buffer(1)]],
    \\    device uint* BLOCK_IDS [[buffer(2)]],
    \\    constant ArgmaxArgs& a [[buffer(3)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint3 tpg_v [[threads_per_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  threadgroup float sv[8];
    \\  threadgroup uint si[8];
    \\  const uint stride = a.blocks * tpg_v.x;
    \\  float bv = -INFINITY;
    \\  uint bi = 0xFFFFFFFFu;
    \\  for (uint i = tgid.x * tpg_v.x + tid; i < a.vocab; i += stride) {
    \\    const float v = float(LOGITS[i]);
    \\    if (v > bv || (v == bv && i < bi)) {
    \\      bv = v;
    \\      bi = i;
    \\    }
    \\  }
    \\  const float sm = simd_max(bv);
    \\  const uint win = simd_min((bv == sm && bi != 0xFFFFFFFFu) ? bi : 0xFFFFFFFFu);
    \\  if (lane == 0u) {
    \\    sv[sg] = sm;
    \\    si[sg] = win;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (sg == 0u) {
    \\    const float v = (lane < nsg) ? sv[lane] : -INFINITY;
    \\    const uint id = (lane < nsg) ? si[lane] : 0xFFFFFFFFu;
    \\    const float gm = simd_max(v);
    \\    const uint gw = simd_min((v == gm && id != 0xFFFFFFFFu) ? id : 0xFFFFFFFFu);
    \\    if (lane == 0u) {
    \\      BLOCK_VALS[tgid.x] = gm;
    \\      BLOCK_IDS[tgid.x] = gw;
    \\    }
    \\  }
    \\}
    \\
    \\kernel void day0_argmax_stage2(
    \\    const device float* BLOCK_VALS [[buffer(0)]],
    \\    const device uint* BLOCK_IDS [[buffer(1)]],
    \\    device uint* OUT_ID [[buffer(2)]],
    \\    constant ArgmaxArgs& a [[buffer(3)]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\  float bv = -INFINITY;
    \\  uint bi = 0xFFFFFFFFu;
    \\  for (uint i = lane; i < a.blocks; i += 32u) {
    \\    const float v = BLOCK_VALS[i];
    \\    const uint id = BLOCK_IDS[i];
    \\    if (id != 0xFFFFFFFFu && (v > bv || (v == bv && id < bi))) {
    \\      bv = v;
    \\      bi = id;
    \\    }
    \\  }
    \\  const float gm = simd_max(bv);
    \\  const uint gw = simd_min((bv == gm && bi != 0xFFFFFFFFu) ? bi : 0xFFFFFFFFu);
    \\  if (lane == 0u) OUT_ID[0] = (gw == 0xFFFFFFFFu) ? 0u : gw;
    \\}
    \\
    \\kernel void day0_shared_gate_accum(
    \\    device bfloat* RES [[buffer(0)]],
    \\    const device bfloat* SHARED [[buffer(1)]],
    \\    const device bfloat* X [[buffer(2)]],
    \\    const device bfloat* GW [[buffer(3)]],
    \\    constant SharedGateAccumArgs& a [[buffer(4)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint3 tpg_v [[threads_per_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  threadgroup float red[32];
    \\  const uint tpg = tpg_v.x;
    \\  const size_t base = size_t(tgid.y) * a.hidden;
    \\  float acc = 0.0f;
    \\  for (uint i = tid; i < a.hidden; i += tpg) acc = fma(float(X[base + i]), float(GW[i]), acc);
    \\  acc = simd_sum(acc);
    \\  if (lane == 0u) red[sg] = acc;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float dotv = 0.0f;
    \\  for (uint s = 0; s < nsg; ++s) dotv += red[s];
    \\  const float gate = 1.0f / (1.0f + metal::exp(-dotv));
    \\  for (uint i = tid; i < a.hidden; i += tpg) {
    \\    RES[base + i] = bfloat(fma(gate, float(SHARED[base + i]), float(RES[base + i])));
    \\  }
    \\}
;
