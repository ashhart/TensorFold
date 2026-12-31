// Hy4-flash FITQ 2.0 Metal 3.2 + Metal 4 NAX grouped MoE Stage 1/2 GEMM and NAX prefill kernels.

// 3A. Zero-spill 32-row x 8-K-lane coalesced Stage 1 body (used by both gate/up and down).
template <uint Code, bool Row1, bool IsGu>
inline void hy4_fq2_moe_stage1_code(
    device const uchar* wb, uint code, float centre, device const half* x_in,
    device const uint* pairs, device float* part_out, Hy4Fitq2MoeJob job,
    uint n_dim, uint k_dim, uint tile_n0, uint which, uint tid, threadgroup float (&red)[8][32]) {
  const uint k_lane = tid >> 5;
  const uint lane = tid & 31u;
  const uint n_sub = lane >> 4;
  const uint local_r = lane & 15u;
  const uint tile_n = tile_n0 + n_sub;
  const uint row = (tile_n0 << 4) + lane;
  const uint k_tiles = k_dim >> 4;
  const uint half_base = tid & 16u;
  const half hc = half(centre);
  const ulong n_tiles = n_dim >> 4;

  const uint c7_b0 = (local_r == 0u) ? 618u : (40u * local_r - 22u);
  const uint c7_j0 = c7_b0 >> 5, c7_r0 = c7_b0 & 31u, c7_r0_inv = 32u - c7_r0;
  const uint c7_j1 = (c7_j0 == 19u) ? 0u : (c7_j0 + 1u);
  const uint c7_j2 = (c7_j1 == 19u) ? 0u : (c7_j1 + 1u);
  const ushort sh0_lo = ushort(half_base | (c7_j0 & 15u)), sh0_hi = ushort(half_base | (c7_j0 & 3u));
  const ushort sh1_lo = ushort(half_base | (c7_j1 & 15u)), sh1_hi = ushort(half_base | (c7_j1 & 3u));
  const ushort sh2_lo = ushort(half_base | (c7_j2 & 15u)), sh2_hi = ushort(half_base | (c7_j2 & 3u));
  const bool lo0 = c7_j0 < 16u, lo1 = c7_j1 < 16u, lo2 = c7_j2 < 16u;

  if (Row1 || job.count == 1u) {
    const uint pk = pairs[job.pair_offset];
    const uint x_idx = IsGu ? (pk >> 16) : (pk & 0xFFFFu);
    const uint p0 = pk & 0xFFFFu;
    device const half* xp0 = x_in + ulong(x_idx) * k_dim;
    float a0 = 0.0f;
    if (Code == 8u) {
      const ulong k_step = n_tiles * 24u * 8u;
      const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(k_lane) * n_tiles + tile_n) * 24u;
      uint wc_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
      uint fr_c = (k_lane < k_tiles && local_r < 8u) ? gt[16u + local_r] : 0u;
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const device uint* gt_n = gt + k_step;
        const bool has_n = (tk + 8u < k_tiles);
        const uint wc_n = has_n ? gt_n[local_r] : 0u;
        const uint fr_n = (has_n && local_r < 8u) ? gt_n[16u + local_r] : 0u;
        const uint4 q = fq2_decode_c8_words(wc_c, fr_c, local_r, half_base);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ulong(tk) * 16u, a0);
        wc_c = wc_n; fr_c = fr_n; gt = gt_n;
      }
    } else if (Code == 7u) {
      const ulong k_step = n_tiles * 20u * 8u;
      const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(k_lane) * n_tiles + tile_n) * 20u;
      uint wlo_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
      uint whi_c = (k_lane < k_tiles && local_r < 4u) ? gt[16u + local_r] : 0u;
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const device uint* gt_n = gt + k_step;
        const bool has_n = (tk + 8u < k_tiles);
        const uint wlo_n = has_n ? gt_n[local_r] : 0u;
        const uint whi_n = (has_n && local_r < 4u) ? gt_n[16u + local_r] : 0u;
        const uint4 q = fq2_decode_c7_words(
            wlo_c, whi_c, sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ulong(tk) * 16u, a0);
        wlo_c = wlo_n; whi_c = whi_n; gt = gt_n;
      }
    } else {
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const uint4 q = fq2_load_row16_any(wb, code, n_dim, k_dim, tk, tile_n, tid);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ulong(tk) * 16u, a0);
      }
    }
    red[k_lane][lane] = a0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_lane == 0u) {
      const float sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                        ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
      const ulong out_row = IsGu ? ulong(p0 * 2u + which) : ulong(p0);
      part_out[out_row * n_dim + row] = sum;
    }
    return;
  }

  for (uint m0 = 0u; m0 < job.count; m0 += 4u) {
    const uint nm = min(4u, job.count - m0);
    const uint pk0 = pairs[job.pair_offset + m0];
    const uint pk1 = (nm > 1u) ? pairs[job.pair_offset + m0 + 1u] : pk0;
    const uint pk2 = (nm > 2u) ? pairs[job.pair_offset + m0 + 2u] : pk0;
    const uint pk3 = (nm > 3u) ? pairs[job.pair_offset + m0 + 3u] : pk0;
    device const half* xp0 = x_in + ulong(IsGu ? (pk0 >> 16) : (pk0 & 0xFFFFu)) * k_dim;
    device const half* xp1 = x_in + ulong(IsGu ? (pk1 >> 16) : (pk1 & 0xFFFFu)) * k_dim;
    device const half* xp2 = x_in + ulong(IsGu ? (pk2 >> 16) : (pk2 & 0xFFFFu)) * k_dim;
    device const half* xp3 = x_in + ulong(IsGu ? (pk3 >> 16) : (pk3 & 0xFFFFu)) * k_dim;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (Code == 8u) {
      const ulong k_step = n_tiles * 24u * 8u;
      const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(k_lane) * n_tiles + tile_n) * 24u;
      uint wc_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
      uint fr_c = (k_lane < k_tiles && local_r < 8u) ? gt[16u + local_r] : 0u;
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const device uint* gt_n = gt + k_step;
        const bool has_n = (tk + 8u < k_tiles);
        const uint wc_n = has_n ? gt_n[local_r] : 0u;
        const uint fr_n = (has_n && local_r < 8u) ? gt_n[16u + local_r] : 0u;
        const uint4 q = fq2_decode_c8_words(wc_c, fr_c, local_r, half_base);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        const ulong ko = ulong(tk) * 16u;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ko, a0);
        if (nm > 1u) a1 = fq2_dot16_h(q0, q1, q2, q3, xp1 + ko, a1);
        if (nm > 2u) a2 = fq2_dot16_h(q0, q1, q2, q3, xp2 + ko, a2);
        if (nm > 3u) a3 = fq2_dot16_h(q0, q1, q2, q3, xp3 + ko, a3);
        wc_c = wc_n; fr_c = fr_n; gt = gt_n;
      }
    } else if (Code == 7u) {
      const ulong k_step = n_tiles * 20u * 8u;
      const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(k_lane) * n_tiles + tile_n) * 20u;
      uint wlo_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
      uint whi_c = (k_lane < k_tiles && local_r < 4u) ? gt[16u + local_r] : 0u;
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const device uint* gt_n = gt + k_step;
        const bool has_n = (tk + 8u < k_tiles);
        const uint wlo_n = has_n ? gt_n[local_r] : 0u;
        const uint whi_n = (has_n && local_r < 4u) ? gt_n[16u + local_r] : 0u;
        const uint4 q = fq2_decode_c7_words(
            wlo_c, whi_c, sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        const ulong ko = ulong(tk) * 16u;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ko, a0);
        if (nm > 1u) a1 = fq2_dot16_h(q0, q1, q2, q3, xp1 + ko, a1);
        if (nm > 2u) a2 = fq2_dot16_h(q0, q1, q2, q3, xp2 + ko, a2);
        if (nm > 3u) a3 = fq2_dot16_h(q0, q1, q2, q3, xp3 + ko, a3);
        wlo_c = wlo_n; whi_c = whi_n; gt = gt_n;
      }
    } else {
      for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
        const uint4 q = fq2_load_row16_any(wb, code, n_dim, k_dim, tk, tile_n, tid);
        const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
        const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
        const ulong ko = ulong(tk) * 16u;
        a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ko, a0);
        if (nm > 1u) a1 = fq2_dot16_h(q0, q1, q2, q3, xp1 + ko, a1);
        if (nm > 2u) a2 = fq2_dot16_h(q0, q1, q2, q3, xp2 + ko, a2);
        if (nm > 3u) a3 = fq2_dot16_h(q0, q1, q2, q3, xp3 + ko, a3);
      }
    }
    for (uint m = 0u; m < nm; ++m) {
      const float v = (m == 0u) ? a0 : ((m == 1u) ? a1 : ((m == 2u) ? a2 : a3));
      const uint pm = (m == 0u) ? (pk0 & 0xFFFFu) : ((m == 1u) ? (pk1 & 0xFFFFu) : ((m == 2u) ? (pk2 & 0xFFFFu) : (pk3 & 0xFFFFu)));
      red[k_lane][lane] = v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (k_lane == 0u) {
        const float sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                          ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
        const ulong out_row = IsGu ? ulong(pm * 2u + which) : ulong(pm);
        part_out[out_row * n_dim + row] = sum;
      }
      if (m + 1u < nm || m0 + 4u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

#define HY4_FQ2_MOE_GU_KERNEL(NAME, CODE, ROW1) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    device const half* x_rot [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_gu [[buffer(3)]], \
    constant Hy4Fitq2MoeArgs& a [[buffer(4)]], \
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]], \
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]], \
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]], \
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  const uint tile_n0 = tg.x << 1, j = tg.y, which = tg.z; \
  if ((a.inner & 31u) != 0u || (tile_n0 << 4) >= a.inner || j >= a.num_jobs || which > 1u) return; \
  const Hy4Fitq2MoeJob job = jobs[j]; \
  if (job.count == 0u) return; \
  const uint code = (which == 0u) ? (job.codes_g_u_d & 0xFFu) : ((job.codes_g_u_d >> 8) & 0xFFu); \
  const uint slab = (which == 0u) ? (job.slabs_g_u_d & 0xFFu) : ((job.slabs_g_u_d >> 8) & 0xFFu); \
  const ulong w_off = (which == 0u) ? job.gate_w_off : job.up_w_off; \
  device const uchar* wb = fq2_slab(slab, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + w_off; \
  threadgroup float red[8][32]; \
  const float centre = (CODE == 8u) ? 19.0f : ((CODE == 7u) ? 22.5f : fq2_centre[code]); \
  hy4_fq2_moe_stage1_code<CODE, ROW1, true>(wb, code, centre, x_rot, pairs, part_gu, job, a.inner, a.width, tile_n0, which, tid, red); \
}
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_r1_c8, 8u, true)
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_m4_c8, 8u, false)
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_r1_c7, 7u, true)
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_m4_c7, 7u, false)
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_r1_any, 99u, true)
HY4_FQ2_MOE_GU_KERNEL(tf_hy4_fitq2_moe_gu_m4_any, 99u, false)
#undef HY4_FQ2_MOE_GU_KERNEL

// 3B. Gate+up Stage 2 epilogue: scale + FWHT-128 + clamped SwiGLU + down rot_in (grid inner/128 x jobs).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_fitq2_moe_gu_epilogue(
    device const float* part_gu [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device half* act_rot [[buffer(3)]],
    device const uint* down_sign_in [[buffer(4)]], constant Hy4Fitq2MoeArgs& a [[buffer(5)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint first = tg.x * 128u, j = tg.y;
  if (first >= a.inner || j >= a.num_jobs) return;
  const Hy4Fitq2MoeJob job = jobs[j];
  if (job.count == 0u) return;

  const uint cg = job.codes_g_u_d & 0xFFu;
  const uint cu = (job.codes_g_u_d >> 8) & 0xFFu;
  const uint rot_out = (job.rot_in_out >> 16) & 0xFFFFu;
  const uint rot_dn_in = job.rot_in_out & 0xFFFFu;
  device const uchar* sg_base = fq2_slab(job.slabs_g_u_d & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7);
  device const uchar* su_base = fq2_slab((job.slabs_g_u_d >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7);
  const uint row = first + tid;
  const float sr_g = reinterpret_cast<device const float*>(sg_base + job.gate_s_off)[row];
  const float sr_u = reinterpret_cast<device const float*>(su_base + job.up_s_off)[row];
  const uint sgn_go = (rot_out == 128u) ? fq2_sign(reinterpret_cast<device const uint*>(sg_base + job.gate_os_off), row) : 0u;
  const uint sgn_uo = (rot_out == 128u) ? fq2_sign(reinterpret_cast<device const uint*>(su_base + job.up_os_off), row) : 0u;
  const uint sgn_di = (rot_dn_in == 128u) ? fq2_sign(down_sign_in, row) : 0u;
  const float inv_r = 1.0f / fq2_root(128u);
  threadgroup float sm[128];

  for (uint m = 0u; m < job.count; ++m) {
    const uint p = pairs[job.pair_offset + m] & 0xFFFFu;
    float vg = fq2_scale(part_gu[ulong(p * 2u) * a.inner + row], cg, job.unit_g, sr_g);
    float vu = fq2_scale(part_gu[ulong(p * 2u + 1u) * a.inner + row], cu, job.unit_u, sr_u);
    if (rot_out == 128u) {
      vg = fq2_neg(fq2_fwht128(vg, sm, tid) * inv_r, sgn_go);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      vu = fq2_neg(fq2_fwht128(vu, sm, tid) * inv_r, sgn_uo);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float act_bf = hy4_fq2_swiglu(vg, vu, a.limit);
    float out_v = act_bf;
    if (rot_dn_in == 128u) {
      out_v = fq2_fwht128(fq2_neg(act_bf, sgn_di), sm, tid) * inv_r;
      if (m + 1u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    act_rot[ulong(p) * a.inner + row] = fq2_to_half(out_v);
  }
}

#define HY4_FQ2_MOE_DN_KERNEL(NAME, CODE, ROW1) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    device const half* act_rot [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_dn [[buffer(3)]], \
    constant Hy4Fitq2MoeArgs& a [[buffer(4)]], \
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]], \
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]], \
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]], \
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  const uint tile_n0 = tg.x << 1, j = tg.y; \
  if ((a.width & 31u) != 0u || (tile_n0 << 4) >= a.width || j >= a.num_jobs) return; \
  const Hy4Fitq2MoeJob job = jobs[j]; \
  if (job.count == 0u) return; \
  const uint cd = (job.codes_g_u_d >> 16) & 0xFFu; \
  device const uchar* sd_base = fq2_slab((job.slabs_g_u_d >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7); \
  device const uchar* dw = sd_base + job.down_w_off; \
  threadgroup float red[8][32]; \
  const float centre = (CODE == 8u) ? 19.0f : ((CODE == 7u) ? 22.5f : fq2_centre[cd]); \
  hy4_fq2_moe_stage1_code<CODE, ROW1, false>(dw, cd, centre, act_rot, pairs, part_dn, job, a.width, a.inner, tile_n0, 0u, tid, red); \
}
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_r1_c8, 8u, true)
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_m4_c8, 8u, false)
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_r1_c7, 7u, true)
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_m4_c7, 7u, false)
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_r1_any, 99u, true)
HY4_FQ2_MOE_DN_KERNEL(tf_hy4_fitq2_moe_dn_m4_any, 99u, false)
#undef HY4_FQ2_MOE_DN_KERNEL

// 4B. Down Stage 2 epilogue: scale + FWHT-128 + out_signs -> FP32 pair_outputs (grid width/128 x jobs).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_fitq2_moe_dn_epilogue(
    device const float* part_dn [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device float* pair_out [[buffer(3)]],
    constant Hy4Fitq2MoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint first = tg.x * 128u, j = tg.y;
  if (first >= a.width || j >= a.num_jobs) return;
  const Hy4Fitq2MoeJob job = jobs[j];
  if (job.count == 0u) return;

  const uint cd = (job.codes_g_u_d >> 16) & 0xFFu;
  const uint rot_out = (job.rot_in_out >> 16) & 0xFFFFu;
  device const uchar* sd_base = fq2_slab((job.slabs_g_u_d >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7);
  const uint col = first + tid;
  const float sr_d = reinterpret_cast<device const float*>(sd_base + job.down_s_off)[col];
  const uint sgn_do = (rot_out == 128u) ? fq2_sign(reinterpret_cast<device const uint*>(sd_base + job.down_os_off), col) : 0u;
  const float inv_r = 1.0f / fq2_root(128u);
  threadgroup float sm[128];

  for (uint m = 0u; m < job.count; ++m) {
    const uint p = pairs[job.pair_offset + m] & 0xFFFFu;
    float vd = fq2_scale(part_dn[ulong(p) * a.width + col], cd, job.unit_d, sr_d);
    if (rot_out == 128u) {
      vd = fq2_neg(fq2_fwht128(vd, sm, tid) * inv_r, sgn_do);
      if (m + 1u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    pair_out[ulong(p) * a.width + col] = vd;
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline void hy4_nax_fq2_stage16_h(threadgroup half* dst, uint4 q4, half hc) {
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
  d4[0] = half4(as_type<uchar4>(q4.x)) - hc;
  d4[1] = half4(as_type<uchar4>(q4.y)) - hc;
  d4[2] = half4(as_type<uchar4>(q4.z)) - hc;
  d4[3] = half4(as_type<uchar4>(q4.w)) - hc;
}

// 5. Double-buffered half-SMEM Metal 4 NAX 16x64x32 / 32x64x32 grouped MoE Stage 1 (prefill).
template <uint Code, bool IsGu>
inline void hy4_nax_fq2_moe_part_code(
    device const uchar* wb, uint code, float centre, device const half* x_in,
    device const uint* pairs, device float* part_out, Hy4Fitq2MoeJob job,
    uint n_dim, uint k_dim, uint n0, uint which, uint tid,
    threadgroup half (&sm_x)[2][32 * 32], threadgroup half (&sm_w)[2][64 * 32],
    threadgroup uint (&tg_r)[32], threadgroup uint (&tg_p)[32]) {
  using namespace mpp::tensor_ops;
  const half hc = half(centre);
  const uint groups = k_dim >> 5;
  const uint col_half = tid >> 6;
  const uint tile_n = (n0 >> 4) + ((tid >> 4) & 3u);
  const uint wrow = tid & 63u;
  const uint rn = tid & 15u;
  const uint half_base = tid & 16u;
  const ulong n_tiles = n_dim >> 4;

  const uint c7_b0 = (rn == 0u) ? 618u : (40u * rn - 22u);
  const uint c7_j0 = c7_b0 >> 5, c7_r0 = c7_b0 & 31u, c7_r0_inv = 32u - c7_r0;
  const uint c7_j1 = (c7_j0 == 19u) ? 0u : (c7_j0 + 1u);
  const uint c7_j2 = (c7_j1 == 19u) ? 0u : (c7_j1 + 1u);
  const ushort sh0_lo = ushort(half_base | (c7_j0 & 15u)), sh0_hi = ushort(half_base | (c7_j0 & 3u));
  const ushort sh1_lo = ushort(half_base | (c7_j1 & 15u)), sh1_hi = ushort(half_base | (c7_j1 & 3u));
  const ushort sh2_lo = ushort(half_base | (c7_j2 & 15u)), sh2_hi = ushort(half_base | (c7_j2 & 3u));
  const bool lo0 = c7_j0 < 16u, lo1 = c7_j1 < 16u, lo2 = c7_j2 < 16u;

  if (job.count <= 16u) {
    constexpr auto desc16 = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc16, execution_simdgroups<4>> op16;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, 16));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(32, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(32, 64));
    const uint nm = job.count;
    const uint xr = tid >> 3, xc = (tid & 7u) << 2;
    if (tid < nm) {
      const uint pk = pairs[job.pair_offset + tid];
      tg_r[tid] = IsGu ? (pk >> 16) : (pk & 0xFFFFu);
      tg_p[tid] = pk & 0xFFFFu;
    }
    if (xr >= nm) {
      *reinterpret_cast<threadgroup half4*>(sm_x[0] + xr * 32u + xc) = half4(0);
      *reinterpret_cast<threadgroup half4*>(sm_x[1] + xr * 32u + xc) = half4(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc = op16.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    device const half* x_row = (xr < nm) ? (x_in + ulong(tg_r[xr]) * k_dim + xc) : nullptr;
    if (xr < nm) {
      *reinterpret_cast<threadgroup half4*>(sm_x[0] + xr * 32u + xc) = *reinterpret_cast<const device half4*>(x_row);
    }
    {
      uint4 q0;
      if (Code == 8u) {
        const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(col_half) * n_tiles + tile_n) * 24u;
        q0 = fq2_decode_c8_words(gt[rn], (rn < 8u) ? gt[16u + rn] : 0u, rn, half_base);
      } else if (Code == 7u) {
        const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(col_half) * n_tiles + tile_n) * 20u;
        q0 = fq2_decode_c7_words(
            gt[rn], (rn < 4u) ? gt[16u + rn] : 0u,
            sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
      } else {
        q0 = fq2_load_row16_any(wb, code, n_dim, k_dim, col_half, tile_n, tid);
      }
      hy4_nax_fq2_stage16_h(sm_w[0] + wrow * 32u + col_half * 16u, q0, hc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < groups; ++g) {
      const uint nxt = (g & 1u) ^ 1u;
      if (g + 1u < groups) {
        const uint gn = g + 1u;
        if (xr < nm) {
          *reinterpret_cast<threadgroup half4*>(sm_x[nxt] + xr * 32u + xc) =
              *reinterpret_cast<const device half4*>(x_row + gn * 32u);
        }
        const uint tkn = 2u * gn + col_half;
        uint4 qn;
        if (Code == 8u) {
          const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(tkn) * n_tiles + tile_n) * 24u;
          qn = fq2_decode_c8_words(gt[rn], (rn < 8u) ? gt[16u + rn] : 0u, rn, half_base);
        } else if (Code == 7u) {
          const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(tkn) * n_tiles + tile_n) * 20u;
          qn = fq2_decode_c7_words(
              gt[rn], (rn < 4u) ? gt[16u + rn] : 0u,
              sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
        } else {
          qn = fq2_load_row16_any(wb, code, n_dim, k_dim, tkn, tile_n, tid);
        }
        hy4_nax_fq2_stage16_h(sm_w[nxt] + wrow * 32u + col_half * 16u, qn, hc);
      }
      if ((g & 1u) == 0u) op16.run(tx0, tw0, acc); else op16.run(tx1, tw1, acc);
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (r < nm && cc < n_dim) {
          const ulong row_i = IsGu ? ulong(tg_p[r] * 2u + which) : ulong(tg_p[r]);
          part_out[row_i * n_dim + cc] = acc[i];
        }
      }
    }
    return;
  }

  constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, 32));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, 32));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(32, 64));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(32, 64));
  const uint xr = tid >> 2, xc = (tid & 3u) << 3;

  for (uint m0 = 0u; m0 < job.count; m0 += 32u) {
    const uint nm = min(32u, job.count - m0);
    if (tid < nm) {
      const uint pk = pairs[job.pair_offset + m0 + tid];
      tg_r[tid] = IsGu ? (pk >> 16) : (pk & 0xFFFFu);
      tg_p[tid] = pk & 0xFFFFu;
    }
    if (xr >= nm) {
      *reinterpret_cast<threadgroup uint4*>(sm_x[0] + xr * 32u + xc) = uint4(0u);
      *reinterpret_cast<threadgroup uint4*>(sm_x[1] + xr * 32u + xc) = uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    device const half* x_row = (xr < nm) ? (x_in + ulong(tg_r[xr]) * k_dim + xc) : nullptr;
    if (xr < nm) {
      *reinterpret_cast<threadgroup uint4*>(sm_x[0] + xr * 32u + xc) = *reinterpret_cast<const device uint4*>(x_row);
    }
    {
      uint4 q0;
      if (Code == 8u) {
        const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(col_half) * n_tiles + tile_n) * 24u;
        q0 = fq2_decode_c8_words(gt[rn], (rn < 8u) ? gt[16u + rn] : 0u, rn, half_base);
      } else if (Code == 7u) {
        const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(col_half) * n_tiles + tile_n) * 20u;
        q0 = fq2_decode_c7_words(
            gt[rn], (rn < 4u) ? gt[16u + rn] : 0u,
            sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
      } else {
        q0 = fq2_load_row16_any(wb, code, n_dim, k_dim, col_half, tile_n, tid);
      }
      hy4_nax_fq2_stage16_h(sm_w[0] + wrow * 32u + col_half * 16u, q0, hc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < groups; ++g) {
      const uint nxt = (g & 1u) ^ 1u;
      if (g + 1u < groups) {
        const uint gn = g + 1u;
        if (xr < nm) {
          *reinterpret_cast<threadgroup uint4*>(sm_x[nxt] + xr * 32u + xc) =
              *reinterpret_cast<const device uint4*>(x_row + gn * 32u);
        }
        const uint tkn = 2u * gn + col_half;
        uint4 qn;
        if (Code == 8u) {
          const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(tkn) * n_tiles + tile_n) * 24u;
          qn = fq2_decode_c8_words(gt[rn], (rn < 8u) ? gt[16u + rn] : 0u, rn, half_base);
        } else if (Code == 7u) {
          const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(tkn) * n_tiles + tile_n) * 20u;
          qn = fq2_decode_c7_words(
              gt[rn], (rn < 4u) ? gt[16u + rn] : 0u,
              sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
        } else {
          qn = fq2_load_row16_any(wb, code, n_dim, k_dim, tkn, tile_n, tid);
        }
        hy4_nax_fq2_stage16_h(sm_w[nxt] + wrow * 32u + col_half * 16u, qn, hc);
      }
      if ((g & 1u) == 0u) op.run(tx0, tw0, acc); else op.run(tx1, tw1, acc);
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (r < nm && cc < n_dim) {
          const ulong row_i = IsGu ? ulong(tg_p[r] * 2u + which) : ulong(tg_p[r]);
          part_out[row_i * n_dim + cc] = acc[i];
        }
      }
    }
    if (m0 + 32u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#define HY4_NAX_FQ2_MOE_GU_KERNEL(NAME, CODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    device const half* x_rot [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_gu [[buffer(3)]], \
    constant Hy4Fitq2MoeArgs& a [[buffer(4)]], \
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]], \
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]], \
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]], \
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]], \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  const uint n0 = tg.x * 64u, j = tg.y, which = tg.z; \
  if (n0 >= a.inner || j >= a.num_jobs || which > 1u || (a.width & 31u) != 0u) return; \
  const Hy4Fitq2MoeJob job = jobs[j]; \
  if (job.count == 0u) return; \
  const uint code = (which == 0u) ? (job.codes_g_u_d & 0xFFu) : ((job.codes_g_u_d >> 8) & 0xFFu); \
  const uint slab = (which == 0u) ? (job.slabs_g_u_d & 0xFFu) : ((job.slabs_g_u_d >> 8) & 0xFFu); \
  const ulong w_off = (which == 0u) ? job.gate_w_off : job.up_w_off; \
  device const uchar* wb = fq2_slab(slab, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + w_off; \
  alignas(16) threadgroup half sm_x[2][32 * 32]; \
  alignas(16) threadgroup half sm_w[2][64 * 32]; \
  threadgroup uint tg_r[32], tg_p[32]; \
  const float centre = (CODE == 8u) ? 19.0f : ((CODE == 7u) ? 22.5f : fq2_centre[code]); \
  hy4_nax_fq2_moe_part_code<CODE, true>(wb, code, centre, x_rot, pairs, part_gu, job, a.inner, a.width, n0, which, tid, sm_x, sm_w, tg_r, tg_p); \
}
#define HY4_NAX_FQ2_MOE_DN_KERNEL(NAME, CODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    device const half* act_rot [[buffer(0)]], device const Hy4Fitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_dn [[buffer(3)]], \
    constant Hy4Fitq2MoeArgs& a [[buffer(4)]], \
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]], \
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]], \
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]], \
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
  const uint n0 = tg.x * 64u, j = tg.y; \
  if (n0 >= a.width || j >= a.num_jobs || (a.inner & 31u) != 0u) return; \
  const Hy4Fitq2MoeJob job = jobs[j]; \
  if (job.count == 0u) return; \
  const uint cd = (job.codes_g_u_d >> 16) & 0xFFu; \
  device const uchar* sd_base = fq2_slab((job.slabs_g_u_d >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7); \
  device const uchar* dw = sd_base + job.down_w_off; \
  alignas(16) threadgroup half sm_x[2][32 * 32]; \
  alignas(16) threadgroup half sm_w[2][64 * 32]; \
  threadgroup uint tg_r[32], tg_p[32]; \
  const float centre = (CODE == 8u) ? 19.0f : ((CODE == 7u) ? 22.5f : fq2_centre[cd]); \
  hy4_nax_fq2_moe_part_code<CODE, false>(dw, cd, centre, act_rot, pairs, part_dn, job, a.width, a.inner, n0, 0u, tid, sm_x, sm_w, tg_r, tg_p); \
}
HY4_NAX_FQ2_MOE_GU_KERNEL(tf_hy4_nax_fitq2_moe_gu_part_c8, 8u)
HY4_NAX_FQ2_MOE_GU_KERNEL(tf_hy4_nax_fitq2_moe_gu_part_c7, 7u)
HY4_NAX_FQ2_MOE_GU_KERNEL(tf_hy4_nax_fitq2_moe_gu_part_any, 99u)
HY4_NAX_FQ2_MOE_DN_KERNEL(tf_hy4_nax_fitq2_moe_dn_part_c8, 8u)
HY4_NAX_FQ2_MOE_DN_KERNEL(tf_hy4_nax_fitq2_moe_dn_part_c7, 7u)
HY4_NAX_FQ2_MOE_DN_KERNEL(tf_hy4_nax_fitq2_moe_dn_part_any, 99u)
#undef HY4_NAX_FQ2_MOE_GU_KERNEL
#undef HY4_NAX_FQ2_MOE_DN_KERNEL
#endif
