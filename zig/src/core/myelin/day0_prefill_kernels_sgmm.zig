//! Shared Day-0 prefill kernels and portable M1-M4 simdgroup_float8x8 GEMM shader sources.

/// Portable M1-M4 standalone editable source for OpenKind.day0_gemm (32x64 tiled simdgroup_float8x8 GEMM).
pub const gemm_source_sgmm =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\struct GemmArgs { uint m, n, k, has_bias; };
    \\kernel void day0_gemm_bf16(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    const device bfloat* B [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant GemmArgs& a [[buffer(4)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint r0 = tgid.y * 32u;
    \\  const uint c0 = tgid.x * 64u;
    \\  if (r0 >= a.m || c0 >= a.n) return;
    \\  threadgroup float xs[32 * 20];
    \\  threadgroup float ws[64 * 20];
    \\  threadgroup float ot[32 * 64];
    \\  const uint sg_m = sg >> 1u;
    \\  const uint sg_n = sg & 1u;
    \\  simdgroup_float8x8 acc[2][4];
    \\  for (uint mi = 0; mi < 2u; ++mi)
    \\    for (uint ni = 0; ni < 4u; ++ni) acc[mi][ni] = simdgroup_float8x8(0.0f);
    \\  for (uint k0 = 0; k0 < a.k; k0 += 16u) {
    \\    for (uint i = tid; i < 32u * 16u; i += 128u) {
    \\      const uint r = i >> 4u, c = i & 15u;
    \\      xs[r * 20u + c] = (r0 + r < a.m && k0 + c < a.k) ? float(X[size_t(r0 + r) * a.k + k0 + c]) : 0.0f;
    \\    }
    \\    for (uint i = tid; i < 64u * 16u; i += 128u) {
    \\      const uint n = i >> 4u, c = i & 15u;
    \\      ws[n * 20u + c] = (c0 + n < a.n && k0 + c < a.k) ? float(W[size_t(c0 + n) * a.k + k0 + c]) : 0.0f;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint kk = 0; kk < 2u; ++kk) {
    \\      simdgroup_float8x8 ma[2], mb[4];
    \\      for (uint mi = 0; mi < 2u; ++mi) simdgroup_load(ma[mi], xs + (sg_m * 16u + mi * 8u) * 20u + kk * 8u, 20u);
    \\      for (uint ni = 0; ni < 4u; ++ni) simdgroup_load(mb[ni], ws + (sg_n * 32u + ni * 8u) * 20u + kk * 8u, 20u, ulong2(0, 0), true);
    \\      for (uint mi = 0; mi < 2u; ++mi)
    \\        for (uint ni = 0; ni < 4u; ++ni) simdgroup_multiply_accumulate(acc[mi][ni], ma[mi], mb[ni], acc[mi][ni]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  for (uint mi = 0; mi < 2u; ++mi)
    \\    for (uint ni = 0; ni < 4u; ++ni)
    \\      simdgroup_store(acc[mi][ni], ot + (sg_m * 16u + mi * 8u) * 64u + (sg_n * 32u + ni * 8u), 64u);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint i = tid; i < 32u * 64u; i += 128u) {
    \\    const uint r = i >> 6u, c = i & 63u;
    \\    if (r0 + r < a.m && c0 + c < a.n) {
    \\      float v = ot[i];
    \\      if (a.has_bias) v += float(B[c0 + c]);
    \\      Y[size_t(r0 + r) * a.n + c0 + c] = bfloat(v);
    \\    }
    \\  }
    \\}
;

pub const shared_prefill_kernels =
    \\struct GemmArgs { uint m, n, k, has_bias; };
    \\struct EmbedRowsArgs { uint m, hidden; };
    \\struct RopePrefillTblArgs { uint heads, kv_heads, head_dim, rot_dim, start_pos, m, max_seq; float mscale; uint no_rope; };
    \\struct AttnPrefillArgs { uint heads, kv_heads, head_dim, start_pos, m, max_seq; float scale; uint window; float softcap; };
    \\
    \\kernel void day0_embed_rows(
    \\    const device bfloat* E [[buffer(0)]],
    \\    const device uint* IDS [[buffer(1)]],
    \\    device bfloat* OUT [[buffer(2)]],
    \\    constant EmbedRowsArgs& a [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  if (gid.x >= a.hidden || gid.y >= a.m) return;
    \\  const uint tok = IDS[gid.y];
    \\  OUT[size_t(gid.y) * a.hidden + gid.x] = E[size_t(tok) * a.hidden + gid.x];
    \\}
    \\
    \\kernel void day0_add_rows(
    \\    const device bfloat* H [[buffer(0)]],
    \\    const device bfloat* R [[buffer(1)]],
    \\    device bfloat* HO [[buffer(2)]],
    \\    constant uint& total [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid < total) HO[gid] = bfloat(float(H[gid]) + float(R[gid]));
    \\}
    \\
    \\kernel void day0_rope_kv_rows_tbl(
    \\    device bfloat* Q [[buffer(0)]],
    \\    const device bfloat* K [[buffer(1)]],
    \\    const device bfloat* V [[buffer(2)]],
    \\    device bfloat* K_CACHE [[buffer(3)]],
    \\    device bfloat* V_CACHE [[buffer(4)]],
    \\    const device float* INV_FREQ [[buffer(5)]],
    \\    constant RopePrefillTblArgs& a [[buffer(6)]],
    \\    uint3 gid [[thread_position_in_grid]]) {
    \\  const uint half_d = a.head_dim / 2u;
    \\  const uint half_rot = a.rot_dim / 2u;
    \\  const uint d = gid.x, h = gid.y, r = gid.z;
    \\  if (d >= half_d || h >= a.heads + a.kv_heads || r >= a.m) return;
    \\  const uint pos = a.start_pos + r;
    \\  const bool do_rot = (a.no_rope == 0u) && (d < half_rot);
    \\  const uint i0 = (d < half_rot) ? d : (a.rot_dim + (d - half_rot) * 2u);
    \\  const uint i1 = (d < half_rot) ? (d + half_rot) : (i0 + 1u);
    \\  float c = 1.0f, s = 0.0f;
    \\  if (do_rot) {
    \\    const float angle = float(pos) * INV_FREQ[d];
    \\    c = metal::cos(angle) * a.mscale;
    \\    s = metal::sin(angle) * a.mscale;
    \\  }
    \\  if (h < a.heads) {
    \\    if (do_rot) {
    \\      const size_t base = (size_t(r) * a.heads + h) * a.head_dim;
    \\      const float q0 = float(Q[base + i0]), q1 = float(Q[base + i1]);
    \\      Q[base + i0] = bfloat(q0 * c - q1 * s);
    \\      Q[base + i1] = bfloat(q1 * c + q0 * s);
    \\    }
    \\  } else {
    \\    const uint kh = h - a.heads;
    \\    const size_t kbase = (size_t(r) * a.kv_heads + kh) * a.head_dim;
    \\    const size_t dst = (size_t(kh) * a.max_seq + pos) * a.head_dim;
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
    \\kernel void day0_gqa_prefill(
    \\    const device bfloat* Q [[buffer(0)]],
    \\    const device bfloat* K_CACHE [[buffer(1)]],
    \\    const device bfloat* V_CACHE [[buffer(2)]],
    \\    device bfloat* OUT [[buffer(3)]],
    \\    constant AttnPrefillArgs& a [[buffer(4)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint3 tpg_v [[threads_per_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint tpg = tpg_v.x;
    \\  const uint qh = tgid.x, r = tgid.y;
    \\  if (qh >= a.heads || r >= a.m) return;
    \\  const uint seq_len = a.start_pos + r + 1u;
    \\  const uint t_start = (a.window > 0u && seq_len > a.window) ? (seq_len - a.window) : 0u;
    \\  const uint kh = qh / (a.heads / a.kv_heads);
    \\  const uint D = a.head_dim;
    \\  const device bfloat* q = Q + (size_t(r) * a.heads + qh) * D;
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
    \\    for (uint t = t_start + sg; t < seq_len; t += nsg) {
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
    \\    for (uint t = t_start + sg; t < seq_len; t += nsg) {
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
    \\  device bfloat* out_row = OUT + (size_t(r) * a.heads + qh) * D;
    \\  for (uint d = tid; d < D; d += tpg) {
    \\    float acc = 0.0f;
    \\    for (uint s = 0; s < nsg; ++s) acc = fma(sc[s], sg_out[s * 256u + d], acc);
    \\    out_row[d] = bfloat(acc * inv_l);
    \\  }
    \\}
;

pub const all_prefill_source_sgmm =
    \\#include <metal_stdlib>
    \\using namespace metal;
++ "\n" ++ shared_prefill_kernels ++ "\n" ++
    \\kernel void day0_gemm_bf16_base(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    const device bfloat* B [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant GemmArgs& a [[buffer(4)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint r0 = tgid.y * 16u;
    \\  const uint c0 = tgid.x * 32u;
    \\  if (r0 >= a.m || c0 >= a.n) return;
    \\  threadgroup float xs[16 * 20];
    \\  threadgroup float ws[32 * 20];
    \\  threadgroup float ot[16 * 32];
    \\  simdgroup_float8x8 acc[2][4];
    \\  for (uint mi = 0; mi < 2u; ++mi)
    \\    for (uint ni = 0; ni < 4u; ++ni) acc[mi][ni] = simdgroup_float8x8(0.0f);
    \\  for (uint k0 = 0; k0 < a.k; k0 += 16u) {
    \\    for (uint i = tid; i < 16u * 16u; i += 32u) {
    \\      const uint r = i >> 4u, c = i & 15u;
    \\      xs[r * 20u + c] = (r0 + r < a.m && k0 + c < a.k) ? float(X[size_t(r0 + r) * a.k + k0 + c]) : 0.0f;
    \\    }
    \\    for (uint i = tid; i < 32u * 16u; i += 32u) {
    \\      const uint n = i >> 4u, c = i & 15u;
    \\      ws[n * 20u + c] = (c0 + n < a.n && k0 + c < a.k) ? float(W[size_t(c0 + n) * a.k + k0 + c]) : 0.0f;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint kk = 0; kk < 2u; ++kk) {
    \\      simdgroup_float8x8 ma[2], mb[4];
    \\      for (uint mi = 0; mi < 2u; ++mi) simdgroup_load(ma[mi], xs + (mi * 8u) * 20u + kk * 8u, 20u);
    \\      for (uint ni = 0; ni < 4u; ++ni) simdgroup_load(mb[ni], ws + (ni * 8u) * 20u + kk * 8u, 20u, ulong2(0, 0), true);
    \\      for (uint mi = 0; mi < 2u; ++mi)
    \\        for (uint ni = 0; ni < 4u; ++ni) simdgroup_multiply_accumulate(acc[mi][ni], ma[mi], mb[ni], acc[mi][ni]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  for (uint mi = 0; mi < 2u; ++mi)
    \\    for (uint ni = 0; ni < 4u; ++ni)
    \\      simdgroup_store(acc[mi][ni], ot + (mi * 8u) * 32u + (ni * 8u), 32u);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint i = tid; i < 16u * 32u; i += 32u) {
    \\    const uint r = i >> 5u, c = i & 31u;
    \\    if (r0 + r < a.m && c0 + c < a.n) {
    \\      float v = ot[i];
    \\      if (a.has_bias) v += float(B[c0 + c]);
    \\      Y[size_t(r0 + r) * a.n + c0 + c] = bfloat(v);
    \\    }
    \\  }
    \\}
    \\
    \\kernel void day0_gemm_bf16(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    const device bfloat* B [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant GemmArgs& a [[buffer(4)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint r0 = tgid.y * 32u;
    \\  const uint c0 = tgid.x * 64u;
    \\  if (r0 >= a.m || c0 >= a.n) return;
    \\  threadgroup float xs[32 * 20];
    \\  threadgroup float ws[64 * 20];
    \\  threadgroup float ot[32 * 64];
    \\  const uint sg_m = sg >> 1u;
    \\  const uint sg_n = sg & 1u;
    \\  simdgroup_float8x8 acc[2][4];
    \\  for (uint mi = 0; mi < 2u; ++mi)
    \\    for (uint ni = 0; ni < 4u; ++ni) acc[mi][ni] = simdgroup_float8x8(0.0f);
    \\  for (uint k0 = 0; k0 < a.k; k0 += 16u) {
    \\    for (uint i = tid; i < 32u * 16u; i += 128u) {
    \\      const uint r = i >> 4u, c = i & 15u;
    \\      xs[r * 20u + c] = (r0 + r < a.m && k0 + c < a.k) ? float(X[size_t(r0 + r) * a.k + k0 + c]) : 0.0f;
    \\    }
    \\    for (uint i = tid; i < 64u * 16u; i += 128u) {
    \\      const uint n = i >> 4u, c = i & 15u;
    \\      ws[n * 20u + c] = (c0 + n < a.n && k0 + c < a.k) ? float(W[size_t(c0 + n) * a.k + k0 + c]) : 0.0f;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint kk = 0; kk < 2u; ++kk) {
    \\      simdgroup_float8x8 ma[2], mb[4];
    \\      for (uint mi = 0; mi < 2u; ++mi) simdgroup_load(ma[mi], xs + (sg_m * 16u + mi * 8u) * 20u + kk * 8u, 20u);
    \\      for (uint ni = 0; ni < 4u; ++ni) simdgroup_load(mb[ni], ws + (sg_n * 32u + ni * 8u) * 20u + kk * 8u, 20u, ulong2(0, 0), true);
    \\      for (uint mi = 0; mi < 2u; ++mi)
    \\        for (uint ni = 0; ni < 4u; ++ni) simdgroup_multiply_accumulate(acc[mi][ni], ma[mi], mb[ni], acc[mi][ni]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  for (uint mi = 0; mi < 2u; ++mi)
    \\    for (uint ni = 0; ni < 4u; ++ni)
    \\      simdgroup_store(acc[mi][ni], ot + (sg_m * 16u + mi * 8u) * 64u + (sg_n * 32u + ni * 8u), 64u);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint i = tid; i < 32u * 64u; i += 128u) {
    \\    const uint r = i >> 6u, c = i & 63u;
    \\    if (r0 + r < a.m && c0 + c < a.n) {
    \\      float v = ot[i];
    \\      if (a.has_bias) v += float(B[c0 + c]);
    \\      Y[size_t(r0 + r) * a.n + c0 + c] = bfloat(v);
    \\    }
    \\  }
    \\}
    \\
    \\kernel void day0_gemm_gate_up_silu(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* WG [[buffer(1)]],
    \\    const device bfloat* WU [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant GemmArgs& a [[buffer(4)]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint r0 = tgid.y * 32u;
    \\  const uint c0 = tgid.x * 64u;
    \\  if (r0 >= a.m || c0 >= a.n) return;
    \\  threadgroup float xs[32 * 20];
    \\  threadgroup float ws[64 * 20];
    \\  threadgroup float ot[32 * 64];
    \\  const uint sg_m = sg >> 1u;
    \\  const uint sg_n = sg & 1u;
    \\  simdgroup_float8x8 accG[2][4], accU[2][4];
    \\  for (uint mi = 0; mi < 2u; ++mi)
    \\    for (uint ni = 0; ni < 4u; ++ni) {
    \\      accG[mi][ni] = simdgroup_float8x8(0.0f);
    \\      accU[mi][ni] = simdgroup_float8x8(0.0f);
    \\    }
    \\  for (uint k0 = 0; k0 < a.k; k0 += 16u) {
    \\    for (uint i = tid; i < 32u * 16u; i += 128u) {
    \\      const uint r = i >> 4u, c = i & 15u;
    \\      xs[r * 20u + c] = (r0 + r < a.m && k0 + c < a.k) ? float(X[size_t(r0 + r) * a.k + k0 + c]) : 0.0f;
    \\    }
    \\    for (uint i = tid; i < 64u * 16u; i += 128u) {
    \\      const uint n = i >> 4u, c = i & 15u;
    \\      ws[n * 20u + c] = (c0 + n < a.n && k0 + c < a.k) ? float(WG[size_t(c0 + n) * a.k + k0 + c]) : 0.0f;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    simdgroup_float8x8 ma0[2], ma1[2], mb[4];
    \\    for (uint mi = 0; mi < 2u; ++mi) {
    \\      simdgroup_load(ma0[mi], xs + (sg_m * 16u + mi * 8u) * 20u, 20u);
    \\      simdgroup_load(ma1[mi], xs + (sg_m * 16u + mi * 8u) * 20u + 8u, 20u);
    \\    }
    \\    for (uint ni = 0; ni < 4u; ++ni) simdgroup_load(mb[ni], ws + (sg_n * 32u + ni * 8u) * 20u, 20u, ulong2(0, 0), true);
    \\    for (uint mi = 0; mi < 2u; ++mi)
    \\      for (uint ni = 0; ni < 4u; ++ni) simdgroup_multiply_accumulate(accG[mi][ni], ma0[mi], mb[ni], accG[mi][ni]);
    \\    for (uint ni = 0; ni < 4u; ++ni) simdgroup_load(mb[ni], ws + (sg_n * 32u + ni * 8u) * 20u + 8u, 20u, ulong2(0, 0), true);
    \\    for (uint mi = 0; mi < 2u; ++mi)
    \\      for (uint ni = 0; ni < 4u; ++ni) simdgroup_multiply_accumulate(accG[mi][ni], ma1[mi], mb[ni], accG[mi][ni]);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint i = tid; i < 64u * 16u; i += 128u) {
    \\      const uint n = i >> 4u, c = i & 15u;
    \\      ws[n * 20u + c] = (c0 + n < a.n && k0 + c < a.k) ? float(WU[size_t(c0 + n) * a.k + k0 + c]) : 0.0f;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint ni = 0; ni < 4u; ++ni) simdgroup_load(mb[ni], ws + (sg_n * 32u + ni * 8u) * 20u, 20u, ulong2(0, 0), true);
    \\    for (uint mi = 0; mi < 2u; ++mi)
    \\      for (uint ni = 0; ni < 4u; ++ni) simdgroup_multiply_accumulate(accU[mi][ni], ma0[mi], mb[ni], accU[mi][ni]);
    \\    for (uint ni = 0; ni < 4u; ++ni) simdgroup_load(mb[ni], ws + (sg_n * 32u + ni * 8u) * 20u + 8u, 20u, ulong2(0, 0), true);
    \\    for (uint mi = 0; mi < 2u; ++mi)
    \\      for (uint ni = 0; ni < 4u; ++ni) simdgroup_multiply_accumulate(accU[mi][ni], ma1[mi], mb[ni], accU[mi][ni]);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  for (uint mi = 0; mi < 2u; ++mi)
    \\    for (uint ni = 0; ni < 4u; ++ni)
    \\      simdgroup_store(accG[mi][ni], ot + (sg_m * 16u + mi * 8u) * 64u + (sg_n * 32u + ni * 8u), 64u);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float gv[16];
    \\  for (uint j = 0; j < 16u; ++j) gv[j] = float(bfloat(ot[tid + j * 128u]));
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint mi = 0; mi < 2u; ++mi)
    \\    for (uint ni = 0; ni < 4u; ++ni)
    \\      simdgroup_store(accU[mi][ni], ot + (sg_m * 16u + mi * 8u) * 64u + (sg_n * 32u + ni * 8u), 64u);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint j = 0; j < 16u; ++j) {
    \\    const uint i = tid + j * 128u;
    \\    const uint r = i >> 6u, c = i & 63u;
    \\    if (r0 + r < a.m && c0 + c < a.n) {
    \\      const float gf = gv[j];
    \\      const float uf = float(bfloat(ot[i]));
    \\      Y[size_t(r0 + r) * a.n + c0 + c] = bfloat((gf / (1.0f + metal::exp(-gf))) * uf);
    \\    }
    \\  }
    \\}
;
