// M5 NAX 64-row prompt matmul, down projections, SwiGLU rotate epilogue, and weighted combine for EXL3 experts.
inline void glm_exl3_m5_prompt64_body(
    const device half* X, const device GlmExl3Expert* descriptors,
    const device uint* counts, const device uint* members,
    const device uint* active, device float* sums,
    constant GlmExl3MatmulArgs& a,
    uint2 tg, uint sg, uint lane, threadgroup half* W_sh) {
  const uint entry = active[tg.y];
  const uint expert = entry & 0xFFu;
  if (expert >= a.experts) return;
  const uint w0 = 32u * tg.x;
  const uint m0 = (entry >> 8) << 6;
  const uint total_c = counts[expert];
  if (total_c <= m0 || w0 >= a.n) return;
  const uint K = a.k;
  const uint steps = K / 16u;
  const device GlmExl3Expert* d = descriptors + expert;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint tn0 = w0 / 16u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);

  const uint m_sg = m0 + sg * 16u;
  const uint cnt_sg = (total_c > m_sg) ? min(16u, total_c - m_sg) : 0u;
  const bool live0 = hy < cnt_sg;
  const bool live1 = (hy + 8u) < cnt_sg;
  const ulong mbase = ulong(expert) * a.cap + m_sg;
  const uint p0 = live0 ? members[mbase + hy] : 0u;
  const uint p1 = live1 ? members[mbase + hy + 8u] : 0u;
  const device half* x0 = X + ulong(p0) * K + hx;
  const device half* x1 = X + ulong(p1) * K + hx;

  const device uchar* r0 = d->trellis + ulong(sg) * ks + ulong(tn0) * ns;
  const device uchar* r1 = r0 + ns;

  const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s1 = (s + 1u) & 31u;
  const uint s2 = (s + 2u) & 31u;
  const uint sl = lane & 8u;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  threadgroup half* ws = W_sh + (sg * 32u + lane) * 16u;
  const half4 hz = half4(half(0.0));

  for (uint step = 0u; step < steps; step += 4u) {
    // All 4 simdgroups decode 4 consecutive K-tiles in parallel into W_sh[sg][lane][0..15].
    const device uint* t0 = reinterpret_cast<const device uint*>(r0);
    const device uint* t1 = reinterpret_cast<const device uint*>(r1);
    r0 += 4ul * ks;
    r1 += 4ul * ks;
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
    const ulong u0 = ((ulong(a0) << 32) | ulong(a1)) << sl;
    const ulong u1 = ((ulong(a1) << 32) | ulong(a2)) << sl;
    const ulong v0 = ((ulong(c0) << 32) | ulong(c1)) << sl;
    const ulong v1 = ((ulong(c1) << 32) | ulong(c2)) << sl;
    const half2 r01 = glm_exl3_mul1_x2(uint(ushort(u0 >> 28u)), uint(ushort(u0 >> 24u)));
    const half2 r23 = glm_exl3_mul1_x2(uint(ushort(u1 >> 28u)), uint(ushort(u1 >> 24u)));
    const half2 r45 = glm_exl3_mul1_x2(uint(ushort(u0 >> 12u)), uint(ushort(u0 >> 8u)));
    const half2 r67 = glm_exl3_mul1_x2(uint(ushort(u1 >> 12u)), uint(ushort(u1 >> 8u)));
    const half2 r89 = glm_exl3_mul1_x2(uint(ushort(v0 >> 28u)), uint(ushort(v0 >> 24u)));
    const half2 rab = glm_exl3_mul1_x2(uint(ushort(v1 >> 28u)), uint(ushort(v1 >> 24u)));
    const half2 rcd = glm_exl3_mul1_x2(uint(ushort(v0 >> 12u)), uint(ushort(v0 >> 8u)));
    const half2 ref = glm_exl3_mul1_x2(uint(ushort(v1 >> 12u)), uint(ushort(v1 >> 8u)));
    *reinterpret_cast<threadgroup half4*>(ws + 0u) = half4(r01, r23);
    *reinterpret_cast<threadgroup half4*>(ws + 4u) = half4(r45, r67);
    *reinterpret_cast<threadgroup half4*>(ws + 8u) = half4(r89, rab);
    *reinterpret_cast<threadgroup half4*>(ws + 12u) = half4(rcd, ref);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (cnt_sg > 0u) {
      TF_UNROLL
      for (uint u = 0u; u < 4u; ++u) {
        const half4 lx0 = live0 ? *(const device half4*)x0 : hz;
        const half4 lx1 = live1 ? *(const device half4*)x1 : hz;
        x0 += 16u;
        x1 += 16u;
        const threadgroup half* wr = W_sh + (u * 32u + lane) * 16u;
        const half4 wq0 = *reinterpret_cast<const threadgroup half4*>(wr + 0u);
        const half4 wq1 = *reinterpret_cast<const threadgroup half4*>(wr + 4u);
        const half4 wq2 = *reinterpret_cast<const threadgroup half4*>(wr + 8u);
        const half4 wq3 = *reinterpret_cast<const threadgroup half4*>(wr + 12u);
        right[0] = wq0.x; right[1] = wq0.y; right[2] = wq0.z; right[3] = wq0.w;
        right[4] = wq1.x; right[5] = wq1.y; right[6] = wq1.z; right[7] = wq1.w;
        right[8] = wq2.x; right[9] = wq2.y; right[10] = wq2.z; right[11] = wq2.w;
        right[12] = wq3.x; right[13] = wq3.y; right[14] = wq3.z; right[15] = wq3.w;
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, acc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (live0) {
    device float* dst = sums + ulong(p0) * a.n + w0 + hx;
    *reinterpret_cast<device float4*>(dst) = float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<device float4*>(dst + 16u) = float4(acc[8], acc[9], acc[10], acc[11]);
  }
  if (live1) {
    device float* dst = sums + ulong(p1) * a.n + w0 + hx;
    *reinterpret_cast<device float4*>(dst) = float4(acc[4], acc[5], acc[6], acc[7]);
    *reinterpret_cast<device float4*>(dst + 16u) = float4(acc[12], acc[13], acc[14], acc[15]);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void glm_exl3_matmul_gu2_m5_prompt(
    const device half* rot_g [[buffer(0)]], const device half* rot_u [[buffer(1)]],
    const device GlmExl3Expert* desc_g [[buffer(2)]], const device GlmExl3Expert* desc_u [[buffer(3)]],
    const device uint* counts [[buffer(4)]], const device uint* members [[buffer(5)]],
    const device uint* active [[buffer(6)]],
    device float* sums_g [[buffer(7)]], device float* sums_u [[buffer(8)]],
    constant GlmExl3MatmulArgs& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half W_sh[4 * 32 * 16];
  const bool is_up = tg.z != 0u;
  glm_exl3_m5_prompt64_body(
      is_up ? rot_u : rot_g, is_up ? desc_u : desc_g, counts, members, active,
      is_up ? sums_u : sums_g, a, tg.xy, sg, lane, W_sh);
}

// Down projection: K = 2048, N = 6144 (SK=8, SK=4, SK=1).
[[kernel, max_total_threads_per_threadgroup(256)]] void glm_exl3_matmul_down_m5(
    const device half* rot_d [[buffer(0)]], const device GlmExl3Expert* desc_d [[buffer(1)]],
    const device uint* counts [[buffer(2)]], const device uint* members [[buffer(3)]],
    const device uint* active [[buffer(4)]], device float* sums_d [[buffer(5)]],
    constant GlmExl3MatmulArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  glm_exl3_m5_body<8u>(rot_d, desc_d, counts, members, active, sums_d, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void glm_exl3_matmul_down_m5_sk4(
    const device half* rot_d [[buffer(0)]], const device GlmExl3Expert* desc_d [[buffer(1)]],
    const device uint* counts [[buffer(2)]], const device uint* members [[buffer(3)]],
    const device uint* active [[buffer(4)]], device float* sums_d [[buffer(5)]],
    constant GlmExl3MatmulArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[1024];
  glm_exl3_m5_body<4u>(rot_d, desc_d, counts, members, active, sums_d, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void glm_exl3_matmul_down_m5_sk1(
    const device half* rot_d [[buffer(0)]], const device GlmExl3Expert* desc_d [[buffer(1)]],
    const device uint* counts [[buffer(2)]], const device uint* members [[buffer(3)]],
    const device uint* active [[buffer(4)]], device float* sums_d [[buffer(5)]],
    constant GlmExl3MatmulArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  glm_exl3_m5_body<1u, false>(rot_d, desc_d, counts, members, active, sums_d, a, tg, 0u, lane, nullptr);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void glm_exl3_matmul_down_m5_prompt(
    const device half* rot_d [[buffer(0)]], const device GlmExl3Expert* desc_d [[buffer(1)]],
    const device uint* counts [[buffer(2)]], const device uint* members [[buffer(3)]],
    const device uint* active [[buffer(4)]], device float* sums_d [[buffer(5)]],
    constant GlmExl3MatmulArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half W_sh[4 * 32 * 16];
  glm_exl3_m5_prompt64_body(rot_d, desc_d, counts, members, active, sums_d, a, tg, sg, lane, W_sh);
}

// 4. Fused gate/up rotate_out + unclamped SwiGLU (via bf16) + down rotate_in.
#pragma METAL fp contract(fast)
inline void glm_exl3_epi_rotate_in(const threadgroup ushort* act_bf, const device ushort* scales,
                                   uint signs, device half* rotated, ulong row_off, uint base, uint lane) {
  float v[4];
  for (uint j = 0u; j < 4u; ++j) {
    const uint k = base + lane + 32u * j;
    v[j] = as_type<float>(uint(act_bf[lane + 32u * j]) << 16) * glm_exl3_scale(scales, k, signs);
  }
  glm_exl3_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j)
    rotated[row_off + base + lane + 32u * j] = half(v[j] * 0.08838834764831845f);
}
#pragma METAL fp contract(off)

[[kernel, max_total_threads_per_threadgroup(64)]] void glm_exl3_swiglu_rot(
    const device float* sums_g [[buffer(0)]], const device float* sums_u [[buffer(1)]],
    const device GlmExl3Expert* desc_g [[buffer(2)]], const device GlmExl3Expert* desc_u [[buffer(3)]],
    const device GlmExl3Expert* desc_d [[buffer(4)]], const device uint* ids [[buffer(5)]],
    device half* rot_d [[buffer(6)]], constant GlmExl3SwigluArgs& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint pair = tg.y, base = tg.x * 128u;
  if (pair >= a.pairs) return;
  const uint expert = ids[pair];
  const device GlmExl3Expert* d = (sg == 0u ? desc_g : desc_u) + expert;
  const device float* sums = sg == 0u ? sums_g : sums_u;
  threadgroup float rot[2][128];
  threadgroup ushort act_bf[128];
  float v[4];
  for (uint j = 0u; j < 4u; ++j) v[j] = sums[ulong(pair) * a.inter + base + lane + 32u * j];
  glm_exl3_hadamard(v, lane);
  for (uint j = 0u; j < 4u; ++j) {
    const uint n = base + lane + 32u * j;
    float out_v = (v[j] * 0.08838834764831845f) * glm_exl3_scale(d->sv, n, d->sv_signs);
    if (d->has_bias) out_v += float(d->bias[n]);
    rot[sg][lane + 32u * j] = out_v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = t; c < 128u; c += 64u) {
    const float g = rot[0][c];
    const float u = rot[1][c];
    const bfloat bf = bfloat((g / (1.0f + precise::exp(-g))) * u);
    act_bf[c] = as_type<ushort>(bf);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  const device GlmExl3Expert* dd = desc_d + expert;
  glm_exl3_epi_rotate_in(act_bf, dd->su, dd->su_signs, rot_d, ulong(pair) * a.inter, base, lane);
}

// 5. Fused down rotate_out + top-k weighted combine + shared expert residual -> out.
[[kernel, max_total_threads_per_threadgroup(32)]] void glm_exl3_down_combine(
    const device float* sums_d [[buffer(0)]], const device GlmExl3Expert* desc_d [[buffer(1)]],
    const device uint* ids [[buffer(2)]], const device float* wts [[buffer(3)]],
    const device float* shared [[buffer(4)]], device float* out [[buffer(5)]],
    constant GlmExl3CombineArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint base = tg.x * 128u;
  const uint row = tg.y;
  if (row >= a.rows) return;
  const ulong r_off = ulong(row) * a.hidden + base;
  float acc[4];
  for (uint j = 0u; j < 4u; ++j) acc[j] = shared[r_off + lane + 32u * j];
  for (uint k = 0u; k < a.topk; ++k) {
    const uint pair = row * a.topk + k;
    const uint expert = ids[pair];
    const float w = wts[pair];
    const device GlmExl3Expert* d = desc_d + expert;
    const device float* sp = sums_d + ulong(pair) * a.hidden + base;
    float v[4];
    for (uint j = 0u; j < 4u; ++j) v[j] = sp[lane + 32u * j];
    glm_exl3_hadamard(v, lane);
    for (uint j = 0u; j < 4u; ++j) {
      const uint n = base + lane + 32u * j;
      float dv = (v[j] * 0.08838834764831845f) * glm_exl3_scale(d->sv, n, d->sv_signs);
      if (d->has_bias) dv += float(d->bias[n]);
      acc[j] = fma(w, dv, acc[j]);
    }
  }
  for (uint j = 0u; j < 4u; ++j) out[r_off + lane + 32u * j] = acc[j];
}
