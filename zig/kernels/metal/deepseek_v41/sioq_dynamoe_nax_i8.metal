inline void sioq_cpt_decode_k64_i8_fast(
    const device uint* sg_ptr,
    const threadgroup char* tg_lut,
    ushort lane,
    uint k_half,
    threadgroup int8_t* dst64)
{
  uint w[NW];
  uint off = 0u;
  #pragma clang loop unroll(full)
  for (uint s = 0u; s < NW / 4u; ++s) {
    uint4 v = *(const device uint4*)(sg_ptr + off + uint(lane) * 4u);
    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    off += 128u;
  }
  if ((NW & 2u) != 0u) {
    uint2 v = *(const device uint2*)(sg_ptr + off + uint(lane) * 2u);
    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    off += 64u;
  }
  if ((NW & 1u) != 0u) w[NW - 1u] = sg_ptr[off + uint(lane)];
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint P[4] = { P0, P1, P2, P3 };
  const uint g0 = k_half * 16u;
  threadgroup char4* dst4 = (threadgroup char4*)dst64;
  #pragma clang loop unroll(full)
  for (uint gd = 0u; gd < 16u; ++gd) {
    uint base_eb = (g0 + gd) * STEP4;
    char4 q4;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      base_eb += P[j];
      const uint bp = TOTAL_BITS - base_eb;
      const uint wi = bp >> 5u;
      const uint bo = bp & 31u;
      uint val = w[wi] >> bo;
      if (bo > 20u) {
        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
        val |= w[wi1] << (32u - bo);
      }
      q4[j] = tg_lut[val & 4095u];
    }
    dst4[gd] = q4;
  }
}

inline void sioq_cpt_decode_k64_i8(
    const device uint* sg_ptr,
    const threadgroup char* tg_lut,
    uint nw,
    uint s_bits,
    uint cb,
    ushort lane,
    uint k_half,
    threadgroup int8_t* dst64)
{
  if (cb == 1u && s_bits == 12u) {
    switch (nw) {
      case  8u: sioq_cpt_decode_k64_i8_fast< 8u, 2u, 2u, 2u, 2u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
      case  9u: sioq_cpt_decode_k64_i8_fast< 9u, 2u, 2u, 2u, 3u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
      case 10u: sioq_cpt_decode_k64_i8_fast<10u, 2u, 3u, 2u, 3u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
      case 11u: sioq_cpt_decode_k64_i8_fast<11u, 2u, 3u, 3u, 3u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
      case 12u: sioq_cpt_decode_k64_i8_fast<12u, 3u, 3u, 3u, 3u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
      case 13u: sioq_cpt_decode_k64_i8_fast<13u, 3u, 3u, 3u, 4u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
      case 14u: sioq_cpt_decode_k64_i8_fast<14u, 3u, 4u, 3u, 4u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
      case 16u: sioq_cpt_decode_k64_i8_fast<16u, 4u, 4u, 4u, 4u>(sg_ptr, tg_lut, lane, k_half, dst64); return;
      default: break;
    }
  }
  uint w[16];
  sioq_cpt_load_words_nax(sg_ptr, nw, lane, w);
  uchar pat[4];
  sioq_rate_pat(nw, pat);
  const uint total_bits = nw * 32u;
  const uint step4 = uint(pat[0]) + uint(pat[1]) + uint(pat[2]) + uint(pat[3]);
  const uint s_mask = (1u << s_bits) - 1u;
  const uint shift_up = 16u - s_bits;
  const bool use_lut12 = (cb == 1u && s_bits == 12u);
  const bool is_cpt = (cb == 1u);
  const uint g0 = k_half * 16u;
  threadgroup char4* dst4 = (threadgroup char4*)dst64;
  for (uint gd = 0u; gd < 16u; ++gd) {
    uint base_eb = (g0 + gd) * step4;
    char4 q4;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      base_eb += uint(pat[j]);
      const uint bp = total_bits - base_eb;
      const uint wi = bp >> 5u;
      const uint bo = bp & 31u;
      uint val = w[wi] >> bo;
      if (bo + s_bits > 32u) {
        const uint wi1 = (wi + 1u < nw) ? (wi + 1u) : 0u;
        val |= w[wi1] << (32u - bo);
      }
      if (use_lut12) q4[j] = tg_lut[val & 4095u];
      else {
        ushort st16 = ushort((val & s_mask) << shift_up);
        q4[j] = is_cpt ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16);
      }
    }
    dst4[gd] = q4;
  }
}

// Tile-parallel Metal 4.1 NAX BM=64, BN=64, BK=128 INT8xINT8->INT32 CurveTQ ROT_NONE up+gate+SwiGLU: Parallel 64-row
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_up_nax128_i8(
    const device uint*       W1          [[buffer(0)]],
    const device half*       S1          [[buffer(1)]],
    const device uint*       W3          [[buffer(2)]],
    const device half*       S3          [[buffer(3)]],
    const device half*       X_rot       [[buffer(4)]],
    const device uint4*      tiles       [[buffer(5)]],
    const device uint*       pairs       [[buffer(6)]],
    const device float*      wts         [[buffer(7)]],
    device half*             act_rot     [[buffer(8)]],
    constant UpArgs&         a           [[buffer(9)]],
    const device char*       cpt_lut12_i8[[buffer(10)]],
    const device ExpertPtrs* table       [[buffer(11)]],
    device bfloat*           hot_act     [[buffer(12)]],
    const device MixedExpertMeta* mixed_meta [[buffer(13)]],
    uint2                    gid         [[threadgroup_position_in_grid]],
    ushort                   sg          [[simdgroup_index_in_threadgroup]],
    ushort                   lane        [[thread_index_in_simdgroup]])
{
  using namespace mpp::tensor_ops;
  if (gid.y >= tiles[0].x) return;
  const uint4 tile    = tiles[1u + gid.y];
  const uint eid      = tile.x;
  const uint first_r0 = tile.y;
  const uint rn       = tile.z;
  const bool w2_hot   = (table[eid].w2p != nullptr);

  const uint tid = uint(sg) * 32u + uint(lane);
  threadgroup char   tg_lut[4096];     //  4,096 B
  threadgroup int8_t tg_a[64 * 128];   //  8,192 B
  threadgroup int8_t tg_w[64 * 128];   //  8,192 B
  threadgroup float  tg_as[64];        //    256 B
  threadgroup float  tg_ws[64];        //    256 B
  threadgroup uint   tg_rows[64];      //    256 B
  threadgroup float  tg_wts[64];       //    256 B -> 21,504 B (21.0 KB!)

  const device uint4* lut_src = (const device uint4*)cpt_lut12_i8;
  threadgroup uint4*  lut_dst = (threadgroup uint4*)tg_lut;
  lut_dst[tid * 2u + 0u] = lut_src[tid * 2u + 0u];
  lut_dst[tid * 2u + 1u] = lut_src[tid * 2u + 1u];
  if (tid < rn) {
    const uint p = pairs[first_r0 + tid];
    tg_rows[tid] = p / a.topk;
    tg_wts[tid] = wts[p];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tr64 = gid.x;
  const uint tr128 = tr64 >> 1u;
  const uint r_out0 = tr64 * 64u;
  const uint half_sg = uint(sg) & 1u;
  const uint k_half  = uint(sg) >> 1u;
  const uint sg_row  = tr64 * 2u + half_sg;
  const uint loc_row = half_sg * 32u + uint(lane);
  const uint out_r_lane = r_out0 + loc_row;
  const uint tc_cnt = a.hidden >> 7u;
  uint nw1, nw3;
  const device uint* w1_e; const device uint* w3_e;
  const device half* s1_base; const device half* s3_base;
  sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw1, w1_e, s1_base);
  sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw3, w3_e, s3_base);
  const ulong sg_words_1 = ulong(nw1) * 32ul;
  const ulong sg_words_3 = ulong(nw3) * 32ul;

  constexpr auto shape_mul = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroups<4>> op_mul;
  using TgI8 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
  TgI8 a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  TgI8 b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<TgI8, TgI8, int32_t>();
  const uint cap = blk_acc.get_capacity();
  ushort cc_loc[32], rr_loc[32];
  #pragma clang loop unroll(full)
  for (uint e = 0u; e < 32u; ++e) {
    if (e < cap) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      cc_loc[e] = ushort(idx[0]);
      rr_loc[e] = ushort(idx[1]);
    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
  }

  float f_acc_g[32], f_acc_u[32];
  #pragma clang loop unroll(full)
  for (uint e = 0u; e < 32u; ++e) { f_acc_g[e] = 0.0f; f_acc_u[e] = 0.0f; }

  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    for (uint m = uint(sg); m < 64u; m += 4u) {
      threadgroup char4* dst4 = (threadgroup char4*)(tg_a + m * 128u);
      if (m < rn) {
        const ulong x_off = ulong(tg_rows[m]) * ulong(a.hidden) + ulong(tc) * 128ul + ulong(lane) * 4ul;
        float4 v;
        if (a.x_is_bf16 != 0u) {
          const device bfloat* xb = (const device bfloat*)X_rot + x_off;
          v = float4(float(xb[0]), float(xb[1]), float(xb[2]), float(xb[3]));
        } else {
          const half4 h4 = *(const device half4*)(X_rot + x_off);
          v = float4(h4);
        }
        const float lmax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
        const float amax = simd_max(lmax);
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        if (lane == 0u) tg_as[m] = sc;
        dst4[lane] = char4(int8_t(clamp(rint(v.x * inv), -127.0f, 127.0f)),
                           int8_t(clamp(rint(v.y * inv), -127.0f, 127.0f)),
                           int8_t(clamp(rint(v.z * inv), -127.0f, 127.0f)),
                           int8_t(clamp(rint(v.w * inv), -127.0f, 127.0f)));
      } else {
        if (lane == 0u) tg_as[m] = 0.0f;
        dst4[lane] = char4(0);
      }
    }

    const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    sioq_cpt_decode_k64_i8(w1_e + sg_idx * sg_words_1, tg_lut, nw1, a.state_bits, a.cb_w1, lane, k_half, tg_w + loc_row * 128u + k_half * 64u);
    if (k_half == 0u) tg_ws[loc_row] = sioq_trellis_scale(s1_base, out_r_lane, a.inter, tr128, tc, tc_cnt, a.scale_mode_w1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_mul.run(a_ten, b_ten, blk_acc);
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 32u; ++e) {
      if (e < cap) f_acc_g[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], tg_ws[cc_loc[e]], f_acc_g[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sioq_cpt_decode_k64_i8(w3_e + sg_idx * sg_words_3, tg_lut, nw3, a.state_bits_w3, a.cb_w3, lane, k_half, tg_w + loc_row * 128u + k_half * 64u);
    if (k_half == 0u) tg_ws[loc_row] = sioq_trellis_scale(s3_base, out_r_lane, a.inter, tr128, tc, tc_cnt, a.scale_mode_w3);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_mul.run(a_ten, b_ten, blk_acc);
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 32u; ++e) {
      if (e < cap) f_acc_u[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], tg_ws[cc_loc[e]], f_acc_u[e]);
    }
    if (tc + 1u < tc_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (uint e = 0u; e < 32u; ++e) {
    if (e < cap) {
      const uint r = uint(rr_loc[e]);
      if (r < rn) {
        const float z = ds_swiglu_weighted(f_acc_g[e], f_acc_u[e], a.limit, tg_wts[r]);
        const ulong off_a = ulong(first_r0 + r) * ulong(a.inter) + r_out0 + uint(cc_loc[e]);
        if (w2_hot) hot_act[off_a] = bfloat(z);
        else        act_rot[off_a] = half(z);
      }
    }
  }
}

// Tile-parallel Metal 4.1 NAX BM=64, BN=64, BK=128 INT8xINT8->INT32 CurveTQ ROT_NONE down projection: Parallel 64-row
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_cpt_down_nax128_i8(
    const device uint*       W2          [[buffer(0)]],
    const device half*       S2          [[buffer(1)]],
    const device half*       act_rot     [[buffer(2)]],
    const device uint4*      tiles       [[buffer(3)]],
    device bfloat*           eout        [[buffer(4)]],
    constant DownArgs&       a           [[buffer(5)]],
    const device char*       cpt_lut12_i8[[buffer(6)]],
    const device MixedExpertMeta* mixed_meta [[buffer(7)]],
    uint2                    gid         [[threadgroup_position_in_grid]],
    ushort                   sg          [[simdgroup_index_in_threadgroup]],
    ushort                   lane        [[thread_index_in_simdgroup]])
{
  using namespace mpp::tensor_ops;
  if (gid.y >= tiles[0].x) return;
  const uint4 tile    = tiles[1u + gid.y];
  const uint eid      = tile.x;
  const uint first_r0 = tile.y;
  const uint rn       = tile.z;

  const uint tid = uint(sg) * 32u + uint(lane);
  threadgroup char   tg_lut[4096];     //  4,096 B
  threadgroup int8_t tg_a[64 * 128];   //  8,192 B
  threadgroup int8_t tg_w[64 * 128];   //  8,192 B
  threadgroup float  tg_as[64];        //    256 B
  threadgroup float  tg_ws[64];        //    256 B -> 20,992 B (20.5 KB!)

  const device uint4* lut_src = (const device uint4*)cpt_lut12_i8;
  threadgroup uint4*  lut_dst = (threadgroup uint4*)tg_lut;
  lut_dst[tid * 2u + 0u] = lut_src[tid * 2u + 0u];
  lut_dst[tid * 2u + 1u] = lut_src[tid * 2u + 1u];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tr64 = gid.x;
  const uint tr128 = tr64 >> 1u;
  const uint r_out0 = tr64 * 64u;
  const uint half_sg = uint(sg) & 1u;
  const uint k_half  = uint(sg) >> 1u;
  const uint sg_row  = tr64 * 2u + half_sg;
  const uint loc_row = half_sg * 32u + uint(lane);
  const uint out_r_lane = r_out0 + loc_row;
  const uint tc_cnt = a.inter >> 7u;
  uint nw;
  const device uint* w2_e;
  const device half* s2_base;
  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
  const ulong sg_words = ulong(nw) * 32ul;

  constexpr auto shape_mul = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroups<4>> op_mul;
  using TgI8 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
  TgI8 a_ten(tg_a, dextents<int32_t, 2>(128, 64));
  TgI8 b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<TgI8, TgI8, int32_t>();
  const uint cap = blk_acc.get_capacity();
  ushort cc_loc[32], rr_loc[32];
  #pragma clang loop unroll(full)
  for (uint e = 0u; e < 32u; ++e) {
    if (e < cap) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      cc_loc[e] = ushort(idx[0]);
      rr_loc[e] = ushort(idx[1]);
    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
  }

  float f_acc[32];
  #pragma clang loop unroll(full)
  for (uint e = 0u; e < 32u; ++e) f_acc[e] = 0.0f;

  for (uint tc = 0u; tc < tc_cnt; ++tc) {
    for (uint m = uint(sg); m < 64u; m += 4u) {
      threadgroup char4* dst4 = (threadgroup char4*)(tg_a + m * 128u);
      if (m < rn) {
        const half4 h4 = *(const device half4*)(act_rot + ulong(first_r0 + m) * ulong(a.inter) + ulong(tc) * 128ul + ulong(lane) * 4ul);
        const float4 v = float4(h4);
        const float lmax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
        const float amax = simd_max(lmax);
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        if (lane == 0u) tg_as[m] = sc;
        dst4[lane] = char4(int8_t(clamp(rint(v.x * inv), -127.0f, 127.0f)),
                           int8_t(clamp(rint(v.y * inv), -127.0f, 127.0f)),
                           int8_t(clamp(rint(v.z * inv), -127.0f, 127.0f)),
                           int8_t(clamp(rint(v.w * inv), -127.0f, 127.0f)));
      } else {
        if (lane == 0u) tg_as[m] = 0.0f;
        dst4[lane] = char4(0);
      }
    }

    const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
    sioq_cpt_decode_k64_i8(w2_e + sg_idx * sg_words, tg_lut, nw, a.state_bits, a.cb, lane, k_half, tg_w + loc_row * 128u + k_half * 64u);
    if (k_half == 0u) tg_ws[loc_row] = sioq_trellis_scale(s2_base, out_r_lane, a.hidden, tr128, tc, tc_cnt, a.scale_mode);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op_mul.run(a_ten, b_ten, blk_acc);
    #pragma clang loop unroll(full)
    for (uint e = 0u; e < 32u; ++e) {
      if (e < cap) f_acc[e] = fma(float(blk_acc[e]) * tg_as[rr_loc[e]], tg_ws[cc_loc[e]], f_acc[e]);
    }
    if (tc + 1u < tc_cnt) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (uint e = 0u; e < 32u; ++e) {
    if (e < cap) {
      const uint r = uint(rr_loc[e]);
      if (r < rn) {
        eout[ulong(first_r0 + r) * ulong(a.hidden) + r_out0 + uint(cc_loc[e])] = bfloat(f_acc[e]);
      }
    }
  }
}

// Zero-alloca tile builder for cold CurveTQ NAX kernels: emits parallel (eid, first+r0, rn) tiles of BM=64.
