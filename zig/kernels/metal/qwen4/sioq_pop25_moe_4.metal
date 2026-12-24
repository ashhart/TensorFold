// Zero-bucket, 0 B TG SRAM, 0-alloca, 16-nibble uint2 M=1 coalesced HSQ4 Down (single-pass on inter=512!)
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hsq4_moe_down_coal_m1(
    const device uint*  W_down      [[buffer(0)]],
    const device half*  S_down      [[buffer(1)]],
    const device half*  act_rot     [[buffer(2)]],
    const device uint*  picks       [[buffer(3)]],
    device bfloat*      down_out    [[buffer(4)]],
    constant DownArgs&  a           [[buffer(5)]],
    uint2               gid         [[threadgroup_position_in_grid]],
    ushort              sg          [[simdgroup_index_in_threadgroup]],
    ushort              lane        [[thread_index_in_simdgroup]])
{
  const uint sf = gid.y;
  const uint eid = picks[sf];
  if (eid >= a.experts) return;
  const uint r0 = gid.x * 32u;
  const uint k_g16 = a.inter >> 4u;
  const uint sub_stride = a.inter >> 5u;
  const ulong xoff = ulong(sf) * ulong(a.inter);
  const device uint2* wd_e = (const device uint2*)(W_down + (ulong(eid) * a.per_expert_data) / 4ul);
  const device half* sd_base = (const device half*)(((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super));
  const device uchar* sd_u4 = ((const device uchar*)S_down) + a.sub_off + ulong(eid) * ulong(a.per_exp_sub);
  for (uint rs = 0u; rs < 8u; ++rs) {
    const uint out_r = r0 + rs * 4u + uint(sg);
    if (out_r >= a.hidden) break;
    const device uint2* wd_row = wd_e + ulong(out_r) * ulong(k_g16);
    const device uchar* sd_row = sd_u4 + ulong(out_r) * ulong(sub_stride);
    float acc = 0.0f;
    for (uint kb = 0u; kb < k_g16; kb += 32u) {
      const uint g16 = kb + uint(lane);
      if (g16 < k_g16) {
        const Hsq4W16 dw = hsq4_unpack16_f4(wd_row[g16], g16, sd_row, a.scale_mode);
        acc += hsq4_dot16(dw, act_rot + xoff + (g16 << 4u));
      }
    }
    const float yv = simd_sum(acc) * float(sd_base[out_r]);
    if (lane == 0u) down_out[ulong(sf) * ulong(a.hidden) + out_r] = bfloat(yv);
  }
}

// ===== 100%-Coalesced Warp-per-Row HI6 (tier=23, scale_mode=12, HI_G128_F16) MoE Kernels =====
__attribute__((always_inline)) inline Hsq4W16 hi6_unpack16_f4(uint2 lo2, uint h) {
  const uint w0 = lo2.x, w1 = lo2.y;
  return Hsq4W16{
    float4(float(char((((w0 >>  0u) & 0x0Fu) | (((h >>  0u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w0 >>  4u) & 0x0Fu) | (((h >>  2u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w0 >>  8u) & 0x0Fu) | (((h >>  4u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w0 >> 12u) & 0x0Fu) | (((h >>  6u) & 3u) << 4u)) << 2u ^ 0x80u))),
    float4(float(char((((w0 >> 16u) & 0x0Fu) | (((h >>  8u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w0 >> 20u) & 0x0Fu) | (((h >> 10u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w0 >> 24u) & 0x0Fu) | (((h >> 12u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w0 >> 28u) & 0x0Fu) | (((h >> 14u) & 3u) << 4u)) << 2u ^ 0x80u))),
    float4(float(char((((w1 >>  0u) & 0x0Fu) | (((h >> 16u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w1 >>  4u) & 0x0Fu) | (((h >> 18u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w1 >>  8u) & 0x0Fu) | (((h >> 20u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w1 >> 12u) & 0x0Fu) | (((h >> 22u) & 3u) << 4u)) << 2u ^ 0x80u))),
    float4(float(char((((w1 >> 16u) & 0x0Fu) | (((h >> 24u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w1 >> 20u) & 0x0Fu) | (((h >> 26u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w1 >> 24u) & 0x0Fu) | (((h >> 28u) & 3u) << 4u)) << 2u ^ 0x80u)),
           float(char((((w1 >> 28u) & 0x0Fu) | (((h >> 30u) & 3u) << 4u)) << 2u ^ 0x80u)))
  };
}

template <uint RN>
__attribute__((always_inline)) inline void hi6_moe_gu_coal_rn(
    const device uchar* wg_e,
    const device half*  sg_base,
    const device uchar* wu_e,
    const device half*  su_base,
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
  const uint k_g16 = a.hidden >> 4u;
  const uint nb = a.hidden >> 7u;
  const ulong lo_bytes = ulong(a.hidden >> 1u);
  const ulong row_stride = lo_bytes + ulong(a.hidden >> 2u);
  for (uint rs = 0u; rs < 16u; ++rs) {
    const uint r_loc = rs * 8u + uint(sg);
    const uint out_r = r0 + r_loc;
    const device uchar* wg_r = wg_e + ulong(out_r) * row_stride;
    const device uchar* wu_r = wu_e + ulong(out_r) * row_stride;
    const device uint2* wg_lo = (const device uint2*)wg_r;
    const device uint*  wg_hi = (const device uint*)(wg_r + lo_bytes);
    const device uint2* wu_lo = (const device uint2*)wu_r;
    const device uint*  wu_hi = (const device uint*)(wu_r + lo_bytes);
    const device half*  sg_r = sg_base + ulong(out_r) * ulong(nb);
    const device half*  su_r = su_base + ulong(out_r) * ulong(nb);
    float4 gl = float4(0.0f), gh = float4(0.0f);
    float4 ul = float4(0.0f), uh = float4(0.0f);
    for (uint kb = 0u; kb < k_g16; kb += 32u) {
      const uint g16 = kb + uint(lane);
      if (g16 < k_g16) {
        const uint blk = g16 >> 3u;
        const float scg = float(sg_r[blk]);
        const float scu = float(su_r[blk]);
        const Hsq4W16 gw = hi6_unpack16_f4(wg_lo[g16], wg_hi[g16]);
        const Hsq4W16 uw = hi6_unpack16_f4(wu_lo[g16], wu_hi[g16]);
        const uint k16 = g16 << 4u;
        #define Q4_HI6_GU_ACC(M, GV, UV) do { \
          const device uint4* xp = (const device uint4*)(X_rot + tg_xoff[M] + k16); \
          const uint4 u0 = xp[0], u1 = xp[1]; \
          const float4 x0 = float4(as_type<half4>(u0.xy)), x1 = float4(as_type<half4>(u0.zw)); \
          const float4 x2 = float4(as_type<half4>(u1.xy)), x3 = float4(as_type<half4>(u1.zw)); \
          GV += ((dot(gw.f0, x0) + dot(gw.f1, x1)) + (dot(gw.f2, x2) + dot(gw.f3, x3))) * scg; \
          UV += ((dot(uw.f0, x0) + dot(uw.f1, x1)) + (dot(uw.f2, x2) + dot(uw.f3, x3))) * scu; \
        } while (0)
        Q4_HI6_GU_ACC(0u, gl.x, ul.x);
        if (RN >= 2u && 1u < cnt) Q4_HI6_GU_ACC(1u, gl.y, ul.y);
        if (RN >= 4u && 2u < cnt) Q4_HI6_GU_ACC(2u, gl.z, ul.z);
        if (RN >= 4u && 3u < cnt) Q4_HI6_GU_ACC(3u, gl.w, ul.w);
        if (RN >= 8u && 4u < cnt) Q4_HI6_GU_ACC(4u, gh.x, uh.x);
        if (RN >= 8u && 5u < cnt) Q4_HI6_GU_ACC(5u, gh.y, uh.y);
        if (RN >= 8u && 6u < cnt) Q4_HI6_GU_ACC(6u, gh.z, uh.z);
        if (RN >= 8u && 7u < cnt) Q4_HI6_GU_ACC(7u, gh.w, uh.w);
        #undef Q4_HI6_GU_ACC
      }
    }
    #define Q4_HI6_GU_ST(M, GV, UV) do { \
      const float gv = simd_sum(GV); \
      const float uv = simd_sum(UV); \
      if (lane == 0u) { \
        const float zv = q4_swiglu(gv, uv); \
        if (a.rot_r_down != 0u) tg_z[M][r_loc] = zv; \
        else act_rot[ulong(tg_slots[M]) * ulong(a.inter) + out_r] = half(zv); \
      } \
    } while (0)
    Q4_HI6_GU_ST(0u, gl.x, ul.x);
    if (RN >= 2u && 1u < cnt) Q4_HI6_GU_ST(1u, gl.y, ul.y);
    if (RN >= 4u && 2u < cnt) Q4_HI6_GU_ST(2u, gl.z, ul.z);
    if (RN >= 4u && 3u < cnt) Q4_HI6_GU_ST(3u, gl.w, ul.w);
    if (RN >= 8u && 4u < cnt) Q4_HI6_GU_ST(4u, gh.x, uh.x);
    if (RN >= 8u && 5u < cnt) Q4_HI6_GU_ST(5u, gh.y, uh.y);
    if (RN >= 8u && 6u < cnt) Q4_HI6_GU_ST(6u, gh.z, uh.z);
    if (RN >= 8u && 7u < cnt) Q4_HI6_GU_ST(7u, gh.w, uh.w);
    #undef Q4_HI6_GU_ST
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void q4_hi6_moe_gu_coal(
    const device uint*    W_gate     [[buffer(0)]],
    const device half*    S_gate     [[buffer(1)]],
    const device uint*    W_up       [[buffer(2)]],
    const device half*    S_up       [[buffer(3)]],
    const device half*    X_rot      [[buffer(4)]],
    const device uint*    slot_order [[buffer(5)]],
    const device MoeTile* tiles      [[buffer(6)]],
    const device uint*    tile_total [[buffer(7)]],
    const device float*   signs_rd   [[buffer(8)]],
    device half*          act_rot    [[buffer(9)]],
    constant GuArgs&      a          [[buffer(10)]],
    uint2                 gid        [[threadgroup_position_in_grid]],
    ushort                sg         [[simdgroup_index_in_threadgroup]],
    ushort                lane       [[thread_index_in_simdgroup]])
{
  const uint tile_id = gid.y;
  if (tile_id >= tile_total[0]) return;
  const MoeTile mt = tiles[tile_id];
  const uint eid = mt.eid;
  const uint cnt = mt.cnt;
  if (cnt == 0u || eid >= a.experts) return;
  const uint tr = gid.x;
  const uint r0 = tr * 128u;
  const uint nb = a.hidden >> 7u;
  const ulong row_stride = ulong((a.hidden >> 2u) * 3u);
  const device uchar* wg_e = ((const device uchar*)W_gate) + ulong(eid) * ulong(a.per_expert_data_gate) + ulong(a.row_off_gate) * row_stride;
  const device uchar* wu_e = ((const device uchar*)W_up)   + ulong(eid) * ulong(a.per_expert_data_up)   + ulong(a.row_off_up)   * row_stride;
  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate)) + ulong(a.row_off_gate) * ulong(nb);
  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up))   + ulong(a.row_off_up)   * ulong(nb);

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
    hi6_moe_gu_coal_rn<1u>(wg_e, sg_base, wu_e, su_base, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
  } else if (cnt <= 2u) {
    hi6_moe_gu_coal_rn<2u>(wg_e, sg_base, wu_e, su_base, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
  } else if (cnt <= 4u) {
    hi6_moe_gu_coal_rn<4u>(wg_e, sg_base, wu_e, su_base, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
  } else {
    hi6_moe_gu_coal_rn<8u>(wg_e, sg_base, wu_e, su_base, X_rot, tg_slots, tg_xoff, tg_z, act_rot, a, r0, cnt, sg, lane);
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
__attribute__((always_inline)) inline void hi6_moe_down_coal_rn(
    const device uchar* wd_e,
    const device half*  sd_base,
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
  const uint nb = a.inter >> 7u;
  const ulong lo_bytes = ulong(a.inter >> 1u);
  const ulong row_stride = lo_bytes + ulong(a.inter >> 2u);
  for (uint rs = 0u; rs < 8u; ++rs) {
    const uint out_r = r0 + rs * 4u + uint(sg);
    if (out_r >= a.hidden) break;
    const device uchar* wd_r = wd_e + ulong(out_r) * row_stride;
    const device uint2* wd_lo = (const device uint2*)wd_r;
    const device uint*  wd_hi = (const device uint*)(wd_r + lo_bytes);
    const device half*  sd_r = sd_base + ulong(out_r) * ulong(nb);
    float4 al = float4(0.0f), ah = float4(0.0f);
    for (uint kb = 0u; kb < k_g16; kb += 32u) {
      const uint g16 = kb + uint(lane);
      if (g16 < k_g16) {
        const float scd = float(sd_r[g16 >> 3u]);
        const Hsq4W16 dw = hi6_unpack16_f4(wd_lo[g16], wd_hi[g16]);
        const uint k16 = g16 << 4u;
        al.x += hsq4_dot16(dw, act_rot + tg_xoff[0] + k16) * scd;
        if (RN >= 2u && 1u < cnt) al.y += hsq4_dot16(dw, act_rot + tg_xoff[1] + k16) * scd;
        if (RN >= 4u && 2u < cnt) al.z += hsq4_dot16(dw, act_rot + tg_xoff[2] + k16) * scd;
        if (RN >= 4u && 3u < cnt) al.w += hsq4_dot16(dw, act_rot + tg_xoff[3] + k16) * scd;
        if (RN >= 8u && 4u < cnt) ah.x += hsq4_dot16(dw, act_rot + tg_xoff[4] + k16) * scd;
        if (RN >= 8u && 5u < cnt) ah.y += hsq4_dot16(dw, act_rot + tg_xoff[5] + k16) * scd;
        if (RN >= 8u && 6u < cnt) ah.z += hsq4_dot16(dw, act_rot + tg_xoff[6] + k16) * scd;
        if (RN >= 8u && 7u < cnt) ah.w += hsq4_dot16(dw, act_rot + tg_xoff[7] + k16) * scd;
      }
    }
    #define Q4_HI6_DN_STORE(M, AV) do { \
      const float yv = simd_sum(AV); \
      if (lane == 0u) down_out[ulong(tg_slots[M]) * ulong(a.hidden) + out_r] = bfloat(yv); \
    } while (0)
    Q4_HI6_DN_STORE(0u, al.x);
    if (RN >= 2u && 1u < cnt) Q4_HI6_DN_STORE(1u, al.y);
    if (RN >= 4u && 2u < cnt) Q4_HI6_DN_STORE(2u, al.z);
    if (RN >= 4u && 3u < cnt) Q4_HI6_DN_STORE(3u, al.w);
    if (RN >= 8u && 4u < cnt) Q4_HI6_DN_STORE(4u, ah.x);
    if (RN >= 8u && 5u < cnt) Q4_HI6_DN_STORE(5u, ah.y);
    if (RN >= 8u && 6u < cnt) Q4_HI6_DN_STORE(6u, ah.z);
    if (RN >= 8u && 7u < cnt) Q4_HI6_DN_STORE(7u, ah.w);
    #undef Q4_HI6_DN_STORE
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi6_moe_down_coal(
    const device uint*    W_down     [[buffer(0)]],
    const device half*    S_down     [[buffer(1)]],
    const device half*    act_rot    [[buffer(2)]],
    const device uint*    slot_order [[buffer(3)]],
    const device MoeTile* tiles      [[buffer(4)]],
    const device uint*    tile_total [[buffer(5)]],
    device bfloat*        down_out   [[buffer(6)]],
    constant DownArgs&    a          [[buffer(7)]],
    uint2                 gid        [[threadgroup_position_in_grid]],
    ushort                sg         [[simdgroup_index_in_threadgroup]],
    ushort                lane       [[thread_index_in_simdgroup]])
{
  const uint tile_id = gid.y;
  if (tile_id >= tile_total[0]) return;
  const MoeTile mt = tiles[tile_id];
  const uint eid = mt.eid;
  const uint cnt = mt.cnt;
  if (cnt == 0u || eid >= a.experts) return;
  const uint r0 = gid.x * 32u;
  const device uchar* wd_e = ((const device uchar*)W_down) + ulong(eid) * ulong(a.per_expert_data);
  const device half* sd_base = (const device half*)(((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super));

  threadgroup uint  tg_slots[8];
  threadgroup ulong tg_xoff[8];
  if (sg == 0u && uint(lane) < cnt) {
    const uint sf = slot_order[mt.base + uint(lane)];
    tg_slots[lane] = sf;
    tg_xoff[lane] = ulong(sf) * ulong(a.inter);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (cnt == 1u) {
    hi6_moe_down_coal_rn<1u>(wd_e, sd_base, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
  } else if (cnt <= 2u) {
    hi6_moe_down_coal_rn<2u>(wd_e, sd_base, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
  } else if (cnt <= 4u) {
    hi6_moe_down_coal_rn<4u>(wd_e, sd_base, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
  } else {
    hi6_moe_down_coal_rn<8u>(wd_e, sd_base, act_rot, tg_slots, tg_xoff, down_out, a, r0, cnt, sg, lane);
  }
}

// Zero-bucket, 0 B TG SRAM, 32-row/TG M=1 coalesced HI6 Gate+Up+SwiGLU (128 TGs for inter=512, topk=8!)
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi6_moe_gu_coal_m1(
    const device uint* W_gate  [[buffer(0)]],
    const device half* S_gate  [[buffer(1)]],
    const device uint* W_up    [[buffer(2)]],
    const device half* S_up    [[buffer(3)]],
    const device half* X_rot   [[buffer(4)]],
    const device uint* picks   [[buffer(5)]],
    device half*       act_rot [[buffer(6)]],
    constant GuArgs&   a       [[buffer(7)]],
    uint2              gid     [[threadgroup_position_in_grid]],
    ushort             sg      [[simdgroup_index_in_threadgroup]],
    ushort             lane    [[thread_index_in_simdgroup]])
{
  const uint sf = gid.y;
  const uint eid = picks[sf];
  if (eid >= a.experts) return;
  const uint r0 = gid.x * 32u;
  const uint k_g16 = a.hidden >> 4u;
  const uint nb = a.hidden >> 7u;
  const ulong lo_bytes = ulong(a.hidden >> 1u);
  const ulong row_stride = lo_bytes + ulong(a.hidden >> 2u);
  const ulong xoff = ulong(sf / a.topk) * ulong(a.hidden);
  const device uchar* wg_e = ((const device uchar*)W_gate) + ulong(eid) * ulong(a.per_expert_data_gate) + ulong(a.row_off_gate) * row_stride;
  const device uchar* wu_e = ((const device uchar*)W_up)   + ulong(eid) * ulong(a.per_expert_data_up)   + ulong(a.row_off_up)   * row_stride;
  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate)) + ulong(a.row_off_gate) * ulong(nb);
  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up))   + ulong(a.row_off_up)   * ulong(nb);
  for (uint rs = 0u; rs < 8u; ++rs) {
    const uint out_r = r0 + rs * 4u + uint(sg);
    if (out_r >= a.inter) break;
    const device uchar* wg_r = wg_e + ulong(out_r) * row_stride;
    const device uchar* wu_r = wu_e + ulong(out_r) * row_stride;
    const device uint2* wg_lo = (const device uint2*)wg_r;
    const device uint*  wg_hi = (const device uint*)(wg_r + lo_bytes);
    const device uint2* wu_lo = (const device uint2*)wu_r;
    const device uint*  wu_hi = (const device uint*)(wu_r + lo_bytes);
    const device half*  sg_r = sg_base + ulong(out_r) * ulong(nb);
    const device half*  su_r = su_base + ulong(out_r) * ulong(nb);
    float ag = 0.0f, au = 0.0f;
    for (uint kb = 0u; kb < k_g16; kb += 32u) {
      const uint g16 = kb + uint(lane);
      if (g16 < k_g16) {
        const uint blk = g16 >> 3u;
        const float scg = float(sg_r[blk]);
        const float scu = float(su_r[blk]);
        const Hsq4W16 gw = hi6_unpack16_f4(wg_lo[g16], wg_hi[g16]);
        const Hsq4W16 uw = hi6_unpack16_f4(wu_lo[g16], wu_hi[g16]);
        const device uint4* xp = (const device uint4*)(X_rot + xoff + (g16 << 4u));
        const uint4 u0 = xp[0], u1 = xp[1];
        const float4 x0 = float4(as_type<half4>(u0.xy)), x1 = float4(as_type<half4>(u0.zw));
        const float4 x2 = float4(as_type<half4>(u1.xy)), x3 = float4(as_type<half4>(u1.zw));
        ag += ((dot(gw.f0, x0) + dot(gw.f1, x1)) + (dot(gw.f2, x2) + dot(gw.f3, x3))) * scg;
        au += ((dot(uw.f0, x0) + dot(uw.f1, x1)) + (dot(uw.f2, x2) + dot(uw.f3, x3))) * scu;
      }
    }
    const float gv = simd_sum(ag);
    const float uv = simd_sum(au);
    if (lane == 0u) act_rot[ulong(sf) * ulong(a.inter) + out_r] = half(q4_swiglu(gv, uv));
  }
}

// Tiny 1-warp in-place D_R * FWHT-128 on HI6 M=1 SwiGLU activations (8 KiB for topk=8, inter=512).
[[kernel, max_total_threads_per_threadgroup(32)]] void q4_hi6_fwht_act(
    device half*        act_rot  [[buffer(0)]],
    const device float* signs_rd [[buffer(1)]],
    constant GuArgs&    a        [[buffer(2)]],
    uint2               gid      [[threadgroup_position_in_grid]],
    ushort              lane     [[thread_index_in_simdgroup]])
{
  const uint sf = gid.y;
  const uint r0 = gid.x * 128u;
  device half* dst = act_rot + ulong(sf) * ulong(a.inter) + r0;
  float4 z = float4(float(dst[lane +  0u]) * signs_rd[r0 + lane +  0u],
                    float(dst[lane + 32u]) * signs_rd[r0 + lane + 32u],
                    float(dst[lane + 64u]) * signs_rd[r0 + lane + 64u],
                    float(dst[lane + 96u]) * signs_rd[r0 + lane + 96u]);
  fwht128_simd4(z, lane);
  dst[lane +  0u] = half(z.x);
  dst[lane + 32u] = half(z.y);
  dst[lane + 64u] = half(z.z);
  dst[lane + 96u] = half(z.w);
}

// Zero-bucket, 0 B TG SRAM, single-pass inter=512 M=1 coalesced HI6 Down projection
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi6_moe_down_coal_m1(
    const device uint* W_down   [[buffer(0)]],
    const device half* S_down   [[buffer(1)]],
    const device half* act_rot  [[buffer(2)]],
    const device uint* picks    [[buffer(3)]],
    device bfloat*     down_out [[buffer(4)]],
    constant DownArgs& a        [[buffer(5)]],
    uint2              gid      [[threadgroup_position_in_grid]],
    ushort             sg       [[simdgroup_index_in_threadgroup]],
    ushort             lane     [[thread_index_in_simdgroup]])
{
  const uint sf = gid.y;
  const uint eid = picks[sf];
  if (eid >= a.experts) return;
  const uint r0 = gid.x * 32u;
  const uint k_g16 = a.inter >> 4u;
  const uint nb = a.inter >> 7u;
  const ulong lo_bytes = ulong(a.inter >> 1u);
  const ulong row_stride = lo_bytes + ulong(a.inter >> 2u);
  const ulong xoff = ulong(sf) * ulong(a.inter);
  const device uchar* wd_e = ((const device uchar*)W_down) + ulong(eid) * ulong(a.per_expert_data);
  const device half* sd_base = (const device half*)(((const device uchar*)S_down) + ulong(eid) * ulong(a.per_exp_super));
  for (uint rs = 0u; rs < 8u; ++rs) {
    const uint out_r = r0 + rs * 4u + uint(sg);
    if (out_r >= a.hidden) break;
    const device uchar* wd_r = wd_e + ulong(out_r) * row_stride;
    const device uint2* wd_lo = (const device uint2*)wd_r;
    const device uint*  wd_hi = (const device uint*)(wd_r + lo_bytes);
    const device half*  sd_r = sd_base + ulong(out_r) * ulong(nb);
    float acc = 0.0f;
    for (uint kb = 0u; kb < k_g16; kb += 32u) {
      const uint g16 = kb + uint(lane);
      if (g16 < k_g16) {
        const float scd = float(sd_r[g16 >> 3u]);
        const Hsq4W16 dw = hi6_unpack16_f4(wd_lo[g16], wd_hi[g16]);
        acc += hsq4_dot16(dw, act_rot + xoff + (g16 << 4u)) * scd;
      }
    }
    const float yv = simd_sum(acc);
    if (lane == 0u) down_out[ulong(sf) * ulong(a.hidden) + out_r] = bfloat(yv);
  }
}
