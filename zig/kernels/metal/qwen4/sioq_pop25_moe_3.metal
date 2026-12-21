// Zero-array SSA-register inner loop helper for true 0-alloca coalesced HSQ4 Gate+Up+SwiGLU
template <uint RN>
__attribute__((always_inline)) inline void hsq4_moe_gu_coal_rn(
    const device uint*  wg_e,
    const device half*  sg_base,
    const device uchar* sg_u4,
    const device uint*  wu_e,
    const device half*  su_base,
    const device uchar* su_u4,
    const device half*  X_rot,
    const threadgroup uint*  tg_slots,
    const threadgroup ulong* tg_xoff,
    threadgroup float (&tg_z)[8][128],
    device half*        act_rot,
    constant GuArgs&    a,
    uint                r0,
    uint                cnt,
    ushort              sg,
    ushort              lane)
{
  const uint k_words = a.hidden >> 3u;
  const uint sub_stride = a.hidden >> 5u;
  for (uint rs = 0u; rs < 16u; ++rs) {
    const uint r_loc = rs * 8u + uint(sg);
    const uint out_r = r0 + r_loc;
    const device uint* wg_row = wg_e + ulong(out_r) * ulong(k_words);
    const device uint* wu_row = wu_e + ulong(out_r) * ulong(k_words);
    const device uchar* sg_row = sg_u4 + ulong(out_r) * ulong(sub_stride);
    const device uchar* su_row = su_u4 + ulong(out_r) * ulong(sub_stride);

    float4 gl = float4(0.0f), gh = float4(0.0f);
    float4 ul = float4(0.0f), uh = float4(0.0f);

    for (uint kb = 0u; kb < k_words; kb += 32u) {
      const uint kw = kb + uint(lane);
      if (kw < k_words) {
        const Hsq4W8 gw = hsq4_unpack8_f4(wg_row[kw], kw, sg_row, a.scale_mode_gate);
        const Hsq4W8 uw = hsq4_unpack8_f4(wu_row[kw], kw, su_row, a.scale_mode_up);
        const uint k8 = kw * 8u;
        {
          const device half4* xp = (const device half4*)(X_rot + tg_xoff[0] + k8);
          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
          gl.x += dot(gw.lo, x0) + dot(gw.hi, x1);
          ul.x += dot(uw.lo, x0) + dot(uw.hi, x1);
        }
        if (RN >= 2u && 1u < cnt) {
          const device half4* xp = (const device half4*)(X_rot + tg_xoff[1] + k8);
          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
          gl.y += dot(gw.lo, x0) + dot(gw.hi, x1);
          ul.y += dot(uw.lo, x0) + dot(uw.hi, x1);
        }
        if (RN >= 4u && 2u < cnt) {
          const device half4* xp = (const device half4*)(X_rot + tg_xoff[2] + k8);
          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
          gl.z += dot(gw.lo, x0) + dot(gw.hi, x1);
          ul.z += dot(uw.lo, x0) + dot(uw.hi, x1);
        }
        if (RN >= 4u && 3u < cnt) {
          const device half4* xp = (const device half4*)(X_rot + tg_xoff[3] + k8);
          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
          gl.w += dot(gw.lo, x0) + dot(gw.hi, x1);
          ul.w += dot(uw.lo, x0) + dot(uw.hi, x1);
        }
        if (RN >= 8u && 4u < cnt) {
          const device half4* xp = (const device half4*)(X_rot + tg_xoff[4] + k8);
          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
          gh.x += dot(gw.lo, x0) + dot(gw.hi, x1);
          uh.x += dot(uw.lo, x0) + dot(uw.hi, x1);
        }
        if (RN >= 8u && 5u < cnt) {
          const device half4* xp = (const device half4*)(X_rot + tg_xoff[5] + k8);
          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
          gh.y += dot(gw.lo, x0) + dot(gw.hi, x1);
          uh.y += dot(uw.lo, x0) + dot(uw.hi, x1);
        }
        if (RN >= 8u && 6u < cnt) {
          const device half4* xp = (const device half4*)(X_rot + tg_xoff[6] + k8);
          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
          gh.z += dot(gw.lo, x0) + dot(gw.hi, x1);
          uh.z += dot(uw.lo, x0) + dot(uw.hi, x1);
        }
        if (RN >= 8u && 7u < cnt) {
          const device half4* xp = (const device half4*)(X_rot + tg_xoff[7] + k8);
          const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
          gh.w += dot(gw.lo, x0) + dot(gw.hi, x1);
          uh.w += dot(uw.lo, x0) + dot(uw.hi, x1);
        }
      }
    }

    const float row_sg = float(sg_base[out_r]);
    const float row_su = float(su_base[out_r]);
    #define Q4_HSQ4_GU_STORE(M, AG, AU) do { \
      const float gv = simd_sum(AG) * row_sg; \
      const float uv = simd_sum(AU) * row_su; \
      if (lane == 0u) { \
        const float zv = q4_swiglu(gv, uv); \
        if (a.rot_r_down != 0u) tg_z[M][r_loc] = zv; \
        else act_rot[ulong(tg_slots[M]) * ulong(a.inter) + out_r] = half(zv); \
      } \
    } while (0)
    Q4_HSQ4_GU_STORE(0u, gl.x, ul.x);
    if (RN >= 2u && 1u < cnt) Q4_HSQ4_GU_STORE(1u, gl.y, ul.y);
    if (RN >= 4u && 2u < cnt) Q4_HSQ4_GU_STORE(2u, gl.z, ul.z);
    if (RN >= 4u && 3u < cnt) Q4_HSQ4_GU_STORE(3u, gl.w, ul.w);
    if (RN >= 8u && 4u < cnt) Q4_HSQ4_GU_STORE(4u, gh.x, uh.x);
    if (RN >= 8u && 5u < cnt) Q4_HSQ4_GU_STORE(5u, gh.y, uh.y);
    if (RN >= 8u && 6u < cnt) Q4_HSQ4_GU_STORE(6u, gh.z, uh.z);
    if (RN >= 8u && 7u < cnt) Q4_HSQ4_GU_STORE(7u, gh.w, uh.w);
    #undef Q4_HSQ4_GU_STORE
  }
}

// Coalesced HSQ4 Gate+Up+SwiGLU grouped decode (M=1..8). Grid:(inter/128,tiles,1) TG:(256,1,1)
[[kernel, max_total_threads_per_threadgroup(256)]] void q4_hsq4_moe_gu_coal(
    const device uint*  W_gate      [[buffer(0)]],
    const device half*  S_gate      [[buffer(1)]],
    const device uint*  W_up        [[buffer(2)]],
    const device half*  S_up        [[buffer(3)]],
    const device half*  X_rot       [[buffer(4)]],
    const device uint*  slot_order  [[buffer(5)]],
    const device MoeTile* tiles     [[buffer(6)]],
    const device uint*  tile_total  [[buffer(7)]],
    const device float* signs_lg    [[buffer(8)]],
    const device float* signs_lu    [[buffer(9)]],
    const device float* signs_rd    [[buffer(10)]],
    device half*        act_rot     [[buffer(11)]],
    constant GuArgs&    a           [[buffer(12)]],
    uint2               gid         [[threadgroup_position_in_grid]],
    ushort              sg          [[simdgroup_index_in_threadgroup]],
    ushort              lane        [[thread_index_in_simdgroup]])
{
  const uint tile_id = gid.y;
  if (tile_id >= tile_total[0]) return;
  const MoeTile mt = tiles[tile_id];
  const uint eid = mt.eid;
  const uint cnt = mt.cnt;
  if (cnt == 0u || eid >= a.experts) return;

  const uint tr = gid.x;
  const uint r0 = tr * 128u;

  const device uint* wg_e = W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul
      + ulong(a.row_off_gate) * ulong(a.hidden >> 3u);
  const device uint* wu_e = W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul
      + ulong(a.row_off_up) * ulong(a.hidden >> 3u);
  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate)) + ulong(a.row_off_gate);
  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up)) + ulong(a.row_off_up);
  const device uchar* sg_u4 = ((const device uchar*)S_gate) + a.sub_off_gate + ulong(eid) * ulong(a.per_exp_sub_gate)
      + ulong(a.row_off_gate) * ulong(a.hidden >> 5u);
  const device uchar* su_u4 = ((const device uchar*)S_up)   + a.sub_off_up + ulong(eid) * ulong(a.per_exp_sub_up)
      + ulong(a.row_off_up) * ulong(a.hidden >> 5u);

  threadgroup uint  tg_slots[8];
  threadgroup ulong tg_xoff[8];
  threadgroup float tg_z[8][128];
  if (sg == 0u && uint(lane) < cnt) {
    const uint sf = slot_order[mt.base + uint(lane)];
    tg_slots[lane] = sf;
    tg_xoff[lane] = ulong(sf / a.topk) * ulong(a.hidden);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (cnt == 1u) {
    hsq4_moe_gu_coal_rn<1u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
  } else if (cnt <= 2u) {
    hsq4_moe_gu_coal_rn<2u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
  } else if (cnt <= 4u) {
    hsq4_moe_gu_coal_rn<4u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
  } else {
    hsq4_moe_gu_coal_rn<8u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
  }

  if (a.rot_r_down != 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(sg) < cnt) {
      const uint m = uint(sg);
      float4 z = float4(tg_z[m][lane +  0u] * signs_rd[r0 + lane +  0u],
                        tg_z[m][lane + 32u] * signs_rd[r0 + lane + 32u],
                        tg_z[m][lane + 64u] * signs_rd[r0 + lane + 64u],
                        tg_z[m][lane + 96u] * signs_rd[r0 + lane + 96u]);
      fwht128_simd4(z, lane);
      device half* dst = act_rot + ulong(tg_slots[m]) * ulong(a.inter) + r0;
      dst[lane +  0u] = half(z.x);
      dst[lane + 32u] = half(z.y);
      dst[lane + 64u] = half(z.z);
      dst[lane + 96u] = half(z.w);
    }
  }
}

template <uint RN>
__attribute__((always_inline)) inline void hsq4_moe_down_coal_rn(
    const device uint*  wd_e,
    const device half*  sd_base,
    const device uchar* sd_u4,
    const device half*  act_rot,
    const threadgroup uint*  tg_slots,
    const threadgroup ulong* tg_xoff,
    device bfloat*      down_out,
    constant DownArgs&  a,
    uint                r0,
    uint                cnt,
    ushort              sg,
    ushort              lane)
{
  const uint k_g16 = a.inter >> 4u;
  const uint sub_stride = a.inter >> 5u;
  const device uint2* wd_e2 = (const device uint2*)wd_e;
  for (uint rs = 0u; rs < 8u; ++rs) {
    const uint out_r = r0 + rs * 4u + uint(sg);
    if (out_r >= a.hidden) break;
    const device uint2* wd_row = wd_e2 + ulong(out_r) * ulong(k_g16);
    const device uchar* sd_row = sd_u4 + ulong(out_r) * ulong(sub_stride);

    float4 al = float4(0.0f), ah = float4(0.0f);

    for (uint kb = 0u; kb < k_g16; kb += 32u) {
      const uint g16 = kb + uint(lane);
      if (g16 < k_g16) {
        const Hsq4W16 dw = hsq4_unpack16_f4(wd_row[g16], g16, sd_row, a.scale_mode);
        const uint k16 = g16 << 4u;
        al.x += hsq4_dot16(dw, act_rot + tg_xoff[0] + k16);
        if (RN >= 2u && 1u < cnt) al.y += hsq4_dot16(dw, act_rot + tg_xoff[1] + k16);
        if (RN >= 4u && 2u < cnt) al.z += hsq4_dot16(dw, act_rot + tg_xoff[2] + k16);
        if (RN >= 4u && 3u < cnt) al.w += hsq4_dot16(dw, act_rot + tg_xoff[3] + k16);
        if (RN >= 8u && 4u < cnt) ah.x += hsq4_dot16(dw, act_rot + tg_xoff[4] + k16);
        if (RN >= 8u && 5u < cnt) ah.y += hsq4_dot16(dw, act_rot + tg_xoff[5] + k16);
        if (RN >= 8u && 6u < cnt) ah.z += hsq4_dot16(dw, act_rot + tg_xoff[6] + k16);
        if (RN >= 8u && 7u < cnt) ah.w += hsq4_dot16(dw, act_rot + tg_xoff[7] + k16);
      }
    }

    const float row_sd = float(sd_base[out_r]);
    #define Q4_HSQ4_DN_STORE(M, AV) do { \
      const float yv = simd_sum(AV) * row_sd; \
      if (lane == 0u) down_out[ulong(tg_slots[M]) * ulong(a.hidden) + out_r] = bfloat(yv); \
    } while (0)
    Q4_HSQ4_DN_STORE(0u, al.x);
    if (RN >= 2u && 1u < cnt) Q4_HSQ4_DN_STORE(1u, al.y);
    if (RN >= 4u && 2u < cnt) Q4_HSQ4_DN_STORE(2u, al.z);
    if (RN >= 4u && 3u < cnt) Q4_HSQ4_DN_STORE(3u, al.w);
    if (RN >= 8u && 4u < cnt) Q4_HSQ4_DN_STORE(4u, ah.x);
    if (RN >= 8u && 5u < cnt) Q4_HSQ4_DN_STORE(5u, ah.y);
    if (RN >= 8u && 6u < cnt) Q4_HSQ4_DN_STORE(6u, ah.z);
    if (RN >= 8u && 7u < cnt) Q4_HSQ4_DN_STORE(7u, ah.w);
    #undef Q4_HSQ4_DN_STORE
  }
}

// Coalesced HSQ4 Down grouped decode (M=1..8, 96 B TG). Grid:(hidden/32,tiles,1) TG:(128,1,1)
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hsq4_moe_down_coal(
    const device uint*  W_down      [[buffer(0)]],
    const device half*  S_down      [[buffer(1)]],
    const device half*  act_rot     [[buffer(2)]],
    const device uint*  slot_order  [[buffer(3)]],
    const device MoeTile* tiles     [[buffer(4)]],
    const device uint*  tile_total  [[buffer(5)]],
    const device float* signs_ld    [[buffer(6)]],
    device bfloat*      down_out    [[buffer(7)]],
    constant DownArgs&  a           [[buffer(8)]],
    uint2               gid         [[threadgroup_position_in_grid]],
    ushort              sg          [[simdgroup_index_in_threadgroup]],
    ushort              lane        [[thread_index_in_simdgroup]])
{
  const uint tile_id = gid.y;
  if (tile_id >= tile_total[0]) return;
  const MoeTile mt = tiles[tile_id];
  const uint eid = mt.eid;
  const uint cnt = mt.cnt;
  if (cnt == 0u || eid >= a.experts) return;

  const uint r0 = gid.x * 32u;
  const device uint* wd_e = W_down + (ulong(eid) * a.per_expert_data) / 4ul;
  const device half* sd_base = (const device half*)(((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super));
  const device uchar* sd_u4 = ((const device uchar*)S_down) + a.sub_off + ulong(eid) * ulong(a.per_exp_sub);

  threadgroup uint  tg_slots[8];
  threadgroup ulong tg_xoff[8];
  if (sg == 0u && uint(lane) < cnt) {
    const uint sf = slot_order[mt.base + uint(lane)];
    tg_slots[lane] = sf;
    tg_xoff[lane] = ulong(sf) * ulong(a.inter);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (cnt == 1u) {
    hsq4_moe_down_coal_rn<1u>(wd_e, sd_base, sd_u4, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
  } else if (cnt <= 2u) {
    hsq4_moe_down_coal_rn<2u>(wd_e, sd_base, sd_u4, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
  } else if (cnt <= 4u) {
    hsq4_moe_down_coal_rn<4u>(wd_e, sd_base, sd_u4, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
  } else {
    hsq4_moe_down_coal_rn<8u>(wd_e, sd_base, sd_u4, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
  }
}

// 32-row/TG, 96 B TG SRAM, 0-alloca, 16-nibble uint2 G16 coalesced HSQ4 Gate+Up+SwiGLU for ROT_NONE
template <uint RN>
__attribute__((always_inline)) inline void hsq4_moe_gu_coal_32_rn(
    const device uint*  wg_e,
    const device half*  sg_base,
    const device uchar* sg_u4,
    const device uint*  wu_e,
    const device half*  su_base,
    const device uchar* su_u4,
    const device half*  X_rot,
    const threadgroup uint*  tg_slots,
    const threadgroup ulong* tg_xoff,
    device half*        act_rot,
    constant GuArgs&    a,
    uint                r0,
    uint                cnt,
    ushort              sg,
    ushort              lane)
{
  const uint k_g16 = a.hidden >> 4u;
  const uint sub_stride = a.hidden >> 5u;
  const device uint2* wg_e2 = (const device uint2*)wg_e;
  const device uint2* wu_e2 = (const device uint2*)wu_e;
  for (uint rs = 0u; rs < 8u; ++rs) {
    const uint out_r = r0 + rs * 4u + uint(sg);
    if (out_r >= a.inter) break;
    const device uint2* wg_row = wg_e2 + ulong(out_r) * ulong(k_g16);
    const device uint2* wu_row = wu_e2 + ulong(out_r) * ulong(k_g16);
    const device uchar* sg_row = sg_u4 + ulong(out_r) * ulong(sub_stride);
    const device uchar* su_row = su_u4 + ulong(out_r) * ulong(sub_stride);

    float4 gl = float4(0.0f), gh = float4(0.0f);
    float4 ul = float4(0.0f), uh = float4(0.0f);

    for (uint kb = 0u; kb < k_g16; kb += 32u) {
      const uint g16 = kb + uint(lane);
      if (g16 < k_g16) {
        const Hsq4W16 gw = hsq4_unpack16_f4(wg_row[g16], g16, sg_row, a.scale_mode_gate);
        const Hsq4W16 uw = hsq4_unpack16_f4(wu_row[g16], g16, su_row, a.scale_mode_up);
        const uint k16 = g16 << 4u;
        #define Q4_GU16_M(M, AG, AU) do { \
          const device uint4* xp = (const device uint4*)(X_rot + tg_xoff[M] + k16); \
          const uint4 u0 = xp[0], u1 = xp[1]; \
          const float4 x0 = float4(as_type<half4>(u0.xy)), x1 = float4(as_type<half4>(u0.zw)); \
          const float4 x2 = float4(as_type<half4>(u1.xy)), x3 = float4(as_type<half4>(u1.zw)); \
          AG += (dot(gw.f0, x0) + dot(gw.f1, x1)) + (dot(gw.f2, x2) + dot(gw.f3, x3)); \
          AU += (dot(uw.f0, x0) + dot(uw.f1, x1)) + (dot(uw.f2, x2) + dot(uw.f3, x3)); \
        } while (0)
        Q4_GU16_M(0u, gl.x, ul.x);
        if (RN >= 2u && 1u < cnt) Q4_GU16_M(1u, gl.y, ul.y);
        if (RN >= 4u && 2u < cnt) Q4_GU16_M(2u, gl.z, ul.z);
        if (RN >= 4u && 3u < cnt) Q4_GU16_M(3u, gl.w, ul.w);
        if (RN >= 8u && 4u < cnt) Q4_GU16_M(4u, gh.x, uh.x);
        if (RN >= 8u && 5u < cnt) Q4_GU16_M(5u, gh.y, uh.y);
        if (RN >= 8u && 6u < cnt) Q4_GU16_M(6u, gh.z, uh.z);
        if (RN >= 8u && 7u < cnt) Q4_GU16_M(7u, gh.w, uh.w);
        #undef Q4_GU16_M
      }
    }

    const float row_sg = float(sg_base[out_r]);
    const float row_su = float(su_base[out_r]);
    #define Q4_HSQ4_GU32_ST(M, AG, AU) do { \
      const float gv = simd_sum(AG) * row_sg; \
      const float uv = simd_sum(AU) * row_su; \
      if (lane == 0u) act_rot[ulong(tg_slots[M]) * ulong(a.inter) + out_r] = half(q4_swiglu(gv, uv)); \
    } while (0)
    Q4_HSQ4_GU32_ST(0u, gl.x, ul.x);
    if (RN >= 2u && 1u < cnt) Q4_HSQ4_GU32_ST(1u, gl.y, ul.y);
    if (RN >= 4u && 2u < cnt) Q4_HSQ4_GU32_ST(2u, gl.z, ul.z);
    if (RN >= 4u && 3u < cnt) Q4_HSQ4_GU32_ST(3u, gl.w, ul.w);
    if (RN >= 8u && 4u < cnt) Q4_HSQ4_GU32_ST(4u, gh.x, uh.x);
    if (RN >= 8u && 5u < cnt) Q4_HSQ4_GU32_ST(5u, gh.y, uh.y);
    if (RN >= 8u && 6u < cnt) Q4_HSQ4_GU32_ST(6u, gh.z, uh.z);
    if (RN >= 8u && 7u < cnt) Q4_HSQ4_GU32_ST(7u, gh.w, uh.w);
    #undef Q4_HSQ4_GU32_ST
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hsq4_moe_gu_coal_32(
    const device uint*  W_gate      [[buffer(0)]],
    const device half*  S_gate      [[buffer(1)]],
    const device uint*  W_up        [[buffer(2)]],
    const device half*  S_up        [[buffer(3)]],
    const device half*  X_rot       [[buffer(4)]],
    const device uint*  slot_order  [[buffer(5)]],
    const device MoeTile* tiles     [[buffer(6)]],
    const device uint*  tile_total  [[buffer(7)]],
    const device float* signs_lg    [[buffer(8)]],
    const device float* signs_lu    [[buffer(9)]],
    const device float* signs_rd    [[buffer(10)]],
    device half*        act_rot     [[buffer(11)]],
    constant GuArgs&    a           [[buffer(12)]],
    uint2               gid         [[threadgroup_position_in_grid]],
    ushort              sg          [[simdgroup_index_in_threadgroup]],
    ushort              lane        [[thread_index_in_simdgroup]])
{
  const uint tile_id = gid.y;
  if (tile_id >= tile_total[0]) return;
  const MoeTile mt = tiles[tile_id];
  const uint eid = mt.eid;
  const uint cnt = mt.cnt;
  if (cnt == 0u || eid >= a.experts) return;

  const uint r0 = gid.x * 32u;
  const device uint* wg_e = W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul
      + ulong(a.row_off_gate) * ulong(a.hidden >> 3u);
  const device uint* wu_e = W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul
      + ulong(a.row_off_up) * ulong(a.hidden >> 3u);
  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate)) + ulong(a.row_off_gate);
  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up)) + ulong(a.row_off_up);
  const device uchar* sg_u4 = ((const device uchar*)S_gate) + a.sub_off_gate + ulong(eid) * ulong(a.per_exp_sub_gate)
      + ulong(a.row_off_gate) * ulong(a.hidden >> 5u);
  const device uchar* su_u4 = ((const device uchar*)S_up)   + a.sub_off_up + ulong(eid) * ulong(a.per_exp_sub_up)
      + ulong(a.row_off_up) * ulong(a.hidden >> 5u);

  threadgroup uint  tg_slots[8];
  threadgroup ulong tg_xoff[8];
  if (sg == 0u && uint(lane) < cnt) {
    const uint sf = slot_order[mt.base + uint(lane)];
    tg_slots[lane] = sf;
    tg_xoff[lane] = ulong(sf / a.topk) * ulong(a.hidden);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (cnt == 1u) {
    hsq4_moe_gu_coal_32_rn<1u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, act_rot, a, r0, cnt, sg, lane);
  } else if (cnt <= 2u) {
    hsq4_moe_gu_coal_32_rn<2u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, act_rot, a, r0, cnt, sg, lane);
  } else if (cnt <= 4u) {
    hsq4_moe_gu_coal_32_rn<4u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, act_rot, a, r0, cnt, sg, lane);
  } else {
    hsq4_moe_gu_coal_32_rn<8u>(wg_e, sg_base, sg_u4, wu_e, su_base, su_u4, X_rot, tg_slots, tg_xoff, act_rot, a, r0, cnt, sg, lane);
  }
}

// Zero-bucket, 0 B TG SRAM, 0-alloca, 16-nibble uint2 M=1 coalesced HSQ4 Gate+Up+SwiGLU
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hsq4_moe_gu_coal_32_m1(
    const device uint*  W_gate      [[buffer(0)]],
    const device half*  S_gate      [[buffer(1)]],
    const device uint*  W_up        [[buffer(2)]],
    const device half*  S_up        [[buffer(3)]],
    const device half*  X_rot       [[buffer(4)]],
    const device uint*  picks       [[buffer(5)]],
    device half*        act_rot     [[buffer(6)]],
    constant GuArgs&    a           [[buffer(7)]],
    uint2               gid         [[threadgroup_position_in_grid]],
    ushort              sg          [[simdgroup_index_in_threadgroup]],
    ushort              lane        [[thread_index_in_simdgroup]])
{
  const uint sf = gid.y;
  const uint eid = picks[sf];
  if (eid >= a.experts) return;
  const uint r0 = gid.x * 32u;
  const uint k_g16 = a.hidden >> 4u;
  const uint sub_stride = a.hidden >> 5u;
  const ulong xoff = ulong(sf / a.topk) * ulong(a.hidden);
  const device uint2* wg_e = (const device uint2*)(W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul
      + ulong(a.row_off_gate) * ulong(a.hidden >> 3u));
  const device uint2* wu_e = (const device uint2*)(W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul
      + ulong(a.row_off_up) * ulong(a.hidden >> 3u));
  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate)) + ulong(a.row_off_gate);
  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up)) + ulong(a.row_off_up);
  const device uchar* sg_u4 = ((const device uchar*)S_gate) + a.sub_off_gate + ulong(eid) * ulong(a.per_exp_sub_gate)
      + ulong(a.row_off_gate) * ulong(a.hidden >> 5u);
  const device uchar* su_u4 = ((const device uchar*)S_up)   + a.sub_off_up + ulong(eid) * ulong(a.per_exp_sub_up)
      + ulong(a.row_off_up) * ulong(a.hidden >> 5u);
  for (uint rs = 0u; rs < 8u; ++rs) {
    const uint out_r = r0 + rs * 4u + uint(sg);
    if (out_r >= a.inter) break;
    const device uint2* wg_row = wg_e + ulong(out_r) * ulong(k_g16);
    const device uint2* wu_row = wu_e + ulong(out_r) * ulong(k_g16);
    const device uchar* sg_row = sg_u4 + ulong(out_r) * ulong(sub_stride);
    const device uchar* su_row = su_u4 + ulong(out_r) * ulong(sub_stride);
    float ag = 0.0f, au = 0.0f;
    for (uint kb = 0u; kb < k_g16; kb += 32u) {
      const uint g16 = kb + uint(lane);
      if (g16 < k_g16) {
        const Hsq4W16 gw = hsq4_unpack16_f4(wg_row[g16], g16, sg_row, a.scale_mode_gate);
        const Hsq4W16 uw = hsq4_unpack16_f4(wu_row[g16], g16, su_row, a.scale_mode_up);
        const device uint4* xp = (const device uint4*)(X_rot + xoff + (g16 << 4u));
        const uint4 u0 = xp[0], u1 = xp[1];
        const float4 x0 = float4(as_type<half4>(u0.xy)), x1 = float4(as_type<half4>(u0.zw));
        const float4 x2 = float4(as_type<half4>(u1.xy)), x3 = float4(as_type<half4>(u1.zw));
        ag += (dot(gw.f0, x0) + dot(gw.f1, x1)) + (dot(gw.f2, x2) + dot(gw.f3, x3));
        au += (dot(uw.f0, x0) + dot(uw.f1, x1)) + (dot(uw.f2, x2) + dot(uw.f3, x3));
      }
    }
    const float gv = simd_sum(ag) * float(sg_base[out_r]);
    const float uv = simd_sum(au) * float(su_base[out_r]);
    if (lane == 0u) act_rot[ulong(sf) * ulong(a.inter) + out_r] = half(q4_swiglu(gv, uv));
  }
}
