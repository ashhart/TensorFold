struct CptWords { uint4 a, b, c, d; };

template <uint NW>
inline CptWords cpt_load_words(const device uint* sg_ptr, ushort lane) {
  CptWords w;
  w.a = *(const device uint4*)(sg_ptr + uint(lane) * 4u);
  w.b = *(const device uint4*)(sg_ptr + 128u + uint(lane) * 4u);
  if constexpr (NW == 8u) {
    w.c = uint4(0u);
    w.d = uint4(0u);
  } else if constexpr (NW == 9u) {
    w.c = uint4(sg_ptr[256u + uint(lane)], 0u, 0u, 0u);
    w.d = uint4(0u);
  } else if constexpr (NW == 10u) {
    uint2 v = *(const device uint2*)(sg_ptr + 256u + uint(lane) * 2u);
    w.c = uint4(v.x, v.y, 0u, 0u);
    w.d = uint4(0u);
  } else if constexpr (NW == 11u) {
    uint2 v = *(const device uint2*)(sg_ptr + 256u + uint(lane) * 2u);
    w.c = uint4(v.x, v.y, sg_ptr[320u + uint(lane)], 0u);
    w.d = uint4(0u);
  } else if constexpr (NW == 12u) {
    w.c = *(const device uint4*)(sg_ptr + 256u + uint(lane) * 4u);
    w.d = uint4(0u);
  } else if constexpr (NW == 13u) {
    w.c = *(const device uint4*)(sg_ptr + 256u + uint(lane) * 4u);
    w.d = uint4(sg_ptr[384u + uint(lane)], 0u, 0u, 0u);
  } else if constexpr (NW == 14u) {
    w.c = *(const device uint4*)(sg_ptr + 256u + uint(lane) * 4u);
    uint2 v = *(const device uint2*)(sg_ptr + 384u + uint(lane) * 2u);
    w.d = uint4(v.x, v.y, 0u, 0u);
  } else {
    w.c = *(const device uint4*)(sg_ptr + 256u + uint(lane) * 4u);
    w.d = *(const device uint4*)(sg_ptr + 384u + uint(lane) * 4u);
  }
  return w;
}

#if SIOQ_HAS_NAX
// Load up to 16 32-bit packed trellis words for one lane of one 128-element tile.
inline void sioq_cpt_load_words_nax(const device uint* sg_ptr, uint nw, ushort lane, thread uint (&w)[16]) {
  uint w_off = 0u, in_off = 0u;
  while (w_off + 4u <= nw) {
    uint4 v = *(const device uint4*)(sg_ptr + in_off + uint(lane) * 4u);
    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    w[w_off + 2u] = v.z; w[w_off + 3u] = v.w;
    w_off += 4u; in_off += 128u;
  }
  if (w_off + 2u <= nw) {
    uint2 v = *(const device uint2*)(sg_ptr + in_off + uint(lane) * 2u);
    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    w_off += 2u; in_off += 64u;
  }
  if (w_off + 1u <= nw) w[w_off] = sg_ptr[in_off + uint(lane)];
}

template <uint NW, uint P0, uint P1, uint P2, uint P3>
inline void sioq_cpt_decode_k32_lut12(
    const thread uint (&w)[16],
    const device half* cpt_lut12,
    uint k_blk,
    half sc_h,
    threadgroup half* dst32)
{
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint P[4] = { P0, P1, P2, P3 };
  #pragma clang loop unroll(full)
  for (uint gd = 0u; gd < 8u; ++gd) {
    uint base_eb = (k_blk * 8u + gd) * STEP4;
    half4 vh;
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
      vh[j] = cpt_lut12[val & 4095u] * sc_h;
    }
    *(threadgroup half4*)(dst32 + gd * 4u) = vh;
  }
}

inline void sioq_cpt_decode_k32(
    const thread uint (&w)[16],
    const device half* cpt_lut12,
    uint nw,
    uint s_bits,
    uint cb,
    uint k_blk,
    half sc_h,
    threadgroup half* dst32,
    bool allow_lut12 = true)
{
  if ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12) {
    switch (nw) {
      case  8u: sioq_cpt_decode_k32_lut12< 8u, 2u, 2u, 2u, 2u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
      case  9u: sioq_cpt_decode_k32_lut12< 9u, 2u, 2u, 2u, 3u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
      case 10u: sioq_cpt_decode_k32_lut12<10u, 2u, 3u, 2u, 3u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
      case 11u: sioq_cpt_decode_k32_lut12<11u, 2u, 3u, 3u, 3u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
      case 12u: sioq_cpt_decode_k32_lut12<12u, 3u, 3u, 3u, 3u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
      case 13u: sioq_cpt_decode_k32_lut12<13u, 3u, 3u, 3u, 4u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
      case 14u: sioq_cpt_decode_k32_lut12<14u, 3u, 4u, 3u, 4u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
      case 16u: sioq_cpt_decode_k32_lut12<16u, 4u, 4u, 4u, 4u>(w, cpt_lut12, k_blk, sc_h, dst32); return;
      default: break;
    }
  }
  uchar pat[4];
  sioq_rate_pat(nw, pat);
  const uint total_bits = nw * 32u;
  const uint step4 = uint(pat[0]) + uint(pat[1]) + uint(pat[2]) + uint(pat[3]);
  const uint s_mask = (1u << s_bits) - 1u;
  const uint shift_up = 16u - s_bits;
  const bool use_lut12 = ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12);
  const bool is_cpt = (cb == 1u);
  const bool is_fp8 = (cb == 2u);
  for (uint gd = 0u; gd < 8u; ++gd) {
    uint base_eb = (k_blk * 8u + gd) * step4;
    half4 vh;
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
      half wh;
      if (use_lut12) wh = cpt_lut12[val & 4095u];
      else {
        ushort st16 = ushort((val & s_mask) << shift_up);
        wh = is_fp8 ? sioq_cpt_fp8(st16) : half(is_cpt ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
      }
      vh[j] = wh * sc_h;
    }
    *(threadgroup half4*)(dst32 + gd * 4u) = vh;
  }
}

// Metal 4.1 NAX matmul2d (BM=32, BN=128 via 2x64, BK=32, 4 simdgroups = 128 threads, 16.6 KB TG RAM).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_pop25_up_nax(
    const device uint*       W1        [[buffer(0)]],
    const device half*       S1        [[buffer(1)]],
    const device uint*       W3        [[buffer(2)]],
    const device half*       S3        [[buffer(3)]],
    const device half*       X_rot     [[buffer(4)]],
    const device ExpertPtrs* table     [[buffer(5)]],
    const device uint*       slots     [[buffer(6)]],
    const device uint*       nslots    [[buffer(7)]],
    const device uint*       pairs     [[buffer(8)]],
    const device float*      wts       [[buffer(9)]],
    const device float*      signs_l1  [[buffer(10)]],
    const device float*      signs_l3  [[buffer(11)]],
    const device float*      signs_r2  [[buffer(12)]],
    device half*             act_rot   [[buffer(13)]],
    constant UpArgs&         a         [[buffer(14)]],
    const device half*       cpt_lut12 [[buffer(15)]],
    device bfloat*           hot_act   [[buffer(16)]],
    const device MixedExpertMeta* mixed_meta [[buffer(17)]],
    uint2                    gid       [[threadgroup_position_in_grid]],
    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    ushort                   lane      [[thread_index_in_simdgroup]])
{
  using namespace mpp::tensor_ops;
  if (gid.y >= nslots[0]) return;
  const uint eid   = slots[3u * gid.y + 0u];
  const uint first = slots[3u * gid.y + 1u];
  const uint count = slots[3u * gid.y + 2u];
  if (eid >= a.experts || count < 8u || table[eid].w1p != nullptr) return;
  const bool w2_hot = (table[eid].w2p != nullptr);

  const uint tr = gid.x;
  const uint tc_cnt = a.hidden >> 7u;
  uint nw1, nw3;
  const device uint* w1_e; const device uint* w3_e;
  const device half* s1_base; const device half* s3_base;
  sioq_resolve_proj(W1, S1, mixed_meta, eid, a.tier_w1, a.meta_base_w1, a.rate_q4_w1, a.per_expert_data_w1, a.per_expert_scale_w1, nw1, w1_e, s1_base);
  sioq_resolve_proj(W3, S3, mixed_meta, eid, a.tier_w3, a.meta_base_w3, a.rate_q4_w3, a.per_expert_data_w3, a.per_expert_scale_w3, nw3, w3_e, s3_base);
  const ulong sg_words_1 = ulong(nw1) * 32ul;
  const ulong sg_words_3 = ulong(nw3) * 32ul;
  const uint tid = uint(sg) * 32u + uint(lane);
  const uint sg_row = tr * 4u + uint(sg);
  const uint r_out0 = tr * 128u;
  const uint out_r_lane = r_out0 + tid;
  const uint x_r = tid >> 2u;
  const uint x_c0 = (tid & 3u) * 32u;

  struct UpNaxLoopTg { half x[32][128]; half w[128][32]; };
  union UpNaxTg      { UpNaxLoopTg lp; float ep[32][128]; };
  threadgroup UpNaxTg tg;
  threadgroup uint  tg_rows[32];
  threadgroup float tg_wts[32];

  constexpr auto d_mul = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
  using TgHalf2D = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

  for (uint r0 = 0u; r0 < count; r0 += 32u) {
    const uint rn = min(32u, count - r0);
    if (tid < rn) {
      const uint p = pairs[first + r0 + tid];
      tg_rows[tid] = p / a.topk;
      tg_wts[tid] = wts[p];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc_g0 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    auto acc_g1 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    auto acc_u0 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    auto acc_u1 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();

    for (uint tc = 0u; tc < tc_cnt; ++tc) {
      // Stage X[32][128] once for both W1 and W3 (32 elements per thread).
      if (x_r < rn) {
        const ulong x_off = ulong(tg_rows[x_r]) * ulong(a.hidden) + ulong(tc) * 128ul + ulong(x_c0);
        if (a.x_is_bf16 != 0u) {
          const device bfloat* X_bf16 = (const device bfloat*)X_rot + x_off;
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 32u; j += 4u) {
            *(threadgroup half4*)(&tg.lp.x[x_r][x_c0 + j]) = half4(
                half(float(X_bf16[j + 0u])), half(float(X_bf16[j + 1u])),
                half(float(X_bf16[j + 2u])), half(float(X_bf16[j + 3u])));
          }
        } else {
          const device half* X_h = X_rot + x_off;
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 32u; j += 4u) {
            *(threadgroup half4*)(&tg.lp.x[x_r][x_c0 + j]) = *(const device half4*)(X_h + j);
          }
        }
      } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 32u; j += 4u) {
          *(threadgroup half4*)(&tg.lp.x[x_r][x_c0 + j]) = half4(0.0h);
        }
      }

      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
      uint w1_reg[16];
      sioq_cpt_load_words_nax(w1_e + sg_idx * sg_words_1, nw1, lane, w1_reg);
      const half sc1_h = half(sioq_trellis_scale(s1_base, out_r_lane, a.inter, tr, tc, tc_cnt, a.scale_mode_w1));

      TgHalf2D tx_full(&tg.lp.x[0][0], dextents<int32_t, 2>(128, 32));
      TgHalf2D tw0(&tg.lp.w[0][0], dextents<int32_t, 2>(32, 64));
      TgHalf2D tw1(&tg.lp.w[64][0], dextents<int32_t, 2>(32, 64));

      #pragma clang loop unroll(full)
      for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
        sioq_cpt_decode_k32(w1_reg, cpt_lut12, nw1, a.state_bits, a.cb_w1, k_blk, sc1_h, &tg.lp.w[tid][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tx = tx_full.slice<32, 32>(int(k_blk * 32u), 0);
        if (tc == 0u && k_blk == 0u) {
          op_mul.run(tx, tw0, acc_g0);
          op_mul.run(tx, tw1, acc_g1);
        } else {
          op_mac.run(tx, tw0, acc_g0);
          op_mac.run(tx, tw1, acc_g1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      uint w3_reg[16];
      sioq_cpt_load_words_nax(w3_e + sg_idx * sg_words_3, nw3, lane, w3_reg);
      const half sc3_h = half(sioq_trellis_scale(s3_base, out_r_lane, a.inter, tr, tc, tc_cnt, a.scale_mode_w3));

      const bool allow_lut_w3 = (a.cb_w3 == a.cb_w1) || (a.cb_w1 != 1u && a.cb_w1 != 2u);
      #pragma clang loop unroll(full)
      for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
        sioq_cpt_decode_k32(w3_reg, cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, k_blk, sc3_h, &tg.lp.w[tid][0], allow_lut_w3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tx = tx_full.slice<32, 32>(int(k_blk * 32u), 0);
        if (tc == 0u && k_blk == 0u) {
          op_mul.run(tx, tw0, acc_u0);
          op_mul.run(tx, tw1, acc_u1);
        } else {
          op_mac.run(tx, tw0, acc_u0);
          op_mac.run(tx, tw1, acc_u1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    if (a.rot_l_w1 == 0u && a.rot_l_w3 == 0u && a.rot_r_w2 == 0u) {
      // CurveTQ ROT_NONE fast-path: register-direct SwiGLU -> act_rot (zero TG epilogue!).
      #pragma clang loop unroll(full)
      for (int i = 0; i < 16; ++i) {
        auto idx = acc_g0.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = uint(idx[0]);
        if (r < rn) {
          const float wt = tg_wts[r];
          const float z0 = ds_swiglu_weighted(acc_g0[i], acc_u0[i], a.limit, wt);
          const float z1 = ds_swiglu_weighted(acc_g1[i], acc_u1[i], a.limit, wt);
          if (w2_hot) {
            device bfloat* hdst = hot_act + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
            hdst[c] = bfloat(z0);
            hdst[c + 64u] = bfloat(z1);
          } else {
            device half* dst = act_rot + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
            dst[c] = half(z0);
            dst[c + 64u] = half(z1);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      // Rotated (ROT_H128) exact FP32 epilogue using 16 KB tg.ep[32][128].
      #pragma clang loop unroll(full)
      for (int i = 0; i < 16; ++i) {
        auto idx = acc_g0.get_multidimensional_index(i);
        tg.ep[uint(idx[1])][uint(idx[0])] = acc_g0[i];
        tg.ep[uint(idx[1])][uint(idx[0]) + 64u] = acc_g1[i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float4 gv_arr[8];
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 8u; ++k) {
        const uint r = k * 4u + uint(sg);
        if (r < rn) {
          float4 gv = float4(tg.ep[r][lane + 0u], tg.ep[r][lane + 32u], tg.ep[r][lane + 64u], tg.ep[r][lane + 96u]);
          if (a.rot_l_w1 != 0u) {
            fwht128_simd4(gv, lane);
            gv.x *= signs_l1[r_out0 + lane +  0u];
            gv.y *= signs_l1[r_out0 + lane + 32u];
            gv.z *= signs_l1[r_out0 + lane + 64u];
            gv.w *= signs_l1[r_out0 + lane + 96u];
          }
          gv_arr[k] = gv;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (int i = 0; i < 16; ++i) {
        auto idx = acc_u0.get_multidimensional_index(i);
        tg.ep[uint(idx[1])][uint(idx[0])] = acc_u0[i];
        tg.ep[uint(idx[1])][uint(idx[0]) + 64u] = acc_u1[i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 8u; ++k) {
        const uint r = k * 4u + uint(sg);
        if (r < rn) {
          const float wt = tg_wts[r];
          float4 uv = float4(tg.ep[r][lane + 0u], tg.ep[r][lane + 32u], tg.ep[r][lane + 64u], tg.ep[r][lane + 96u]);
          if (a.rot_l_w3 != 0u) {
            fwht128_simd4(uv, lane);
            uv.x *= signs_l3[r_out0 + lane +  0u];
            uv.y *= signs_l3[r_out0 + lane + 32u];
            uv.z *= signs_l3[r_out0 + lane + 64u];
            uv.w *= signs_l3[r_out0 + lane + 96u];
          }
          const float4 gv = gv_arr[k];
          float4 z = float4(
              ds_swiglu_weighted(gv.x, uv.x, a.limit, wt),
              ds_swiglu_weighted(gv.y, uv.y, a.limit, wt),
              ds_swiglu_weighted(gv.z, uv.z, a.limit, wt),
              ds_swiglu_weighted(gv.w, uv.w, a.limit, wt));
          if (w2_hot) {
            device bfloat* hdst = hot_act + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
            hdst[lane +  0u] = bfloat(z.x);
            hdst[lane + 32u] = bfloat(z.y);
            hdst[lane + 64u] = bfloat(z.z);
            hdst[lane + 96u] = bfloat(z.w);
          } else {
            if (a.rot_r_w2 != 0u) {
              z.x *= signs_r2[r_out0 + lane +  0u];
              z.y *= signs_r2[r_out0 + lane + 32u];
              z.z *= signs_r2[r_out0 + lane + 64u];
              z.w *= signs_r2[r_out0 + lane + 96u];
              fwht128_simd4(z, lane);
            }
            device half* dst = act_rot + ulong(first + r0 + r) * ulong(a.inter) + r_out0;
            dst[lane +  0u] = half(z.x);
            dst[lane + 32u] = half(z.y);
            dst[lane + 64u] = half(z.z);
            dst[lane + 96u] = half(z.w);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Metal 4.1 NAX matmul2d down projection (BM=32, BN=128 via 2x64, BK=32, 4 simdgroups = 128 threads, 16.4 KB TG RAM).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_pop25_down_nax(
    const device uint*       W2        [[buffer(0)]],
    const device half*       S2        [[buffer(1)]],
    const device half*       act_rot   [[buffer(2)]],
    const device ExpertPtrs* table     [[buffer(3)]],
    const device uint*       slots     [[buffer(4)]],
    const device uint*       nslots    [[buffer(5)]],
    const device float*      signs_l2  [[buffer(6)]],
    device bfloat*           eout      [[buffer(7)]],
    constant DownArgs&       a         [[buffer(8)]],
    const device half*       cpt_lut12 [[buffer(9)]],
    const device MixedExpertMeta* mixed_meta [[buffer(10)]],
    uint2                    gid       [[threadgroup_position_in_grid]],
    ushort                   sg        [[simdgroup_index_in_threadgroup]],
    ushort                   lane      [[thread_index_in_simdgroup]])
{
  using namespace mpp::tensor_ops;
  if (gid.y >= nslots[0]) return;
  const uint eid   = slots[3u * gid.y + 0u];
  const uint first = slots[3u * gid.y + 1u];
  const uint count = slots[3u * gid.y + 2u];
  if (eid >= a.experts || count < 8u || table[eid].w2p != nullptr) return;

  const uint tr = gid.x;
  const uint tc_cnt = a.inter >> 7u;
  uint nw;
  const device uint* w2_e;
  const device half* s2_base;
  sioq_resolve_proj(W2, S2, mixed_meta, eid, a.tier, a.meta_base, a.rate_q4, a.per_expert_data, a.per_expert_scale, nw, w2_e, s2_base);
  const ulong sg_words = ulong(nw) * 32ul;
  const uint tid = uint(sg) * 32u + uint(lane);
  const uint sg_row = tr * 4u + uint(sg);
  const uint r_out0 = tr * 128u;
  const uint out_r_lane = r_out0 + tid;
  const uint x_r = tid >> 2u;
  const uint x_c0 = (tid & 3u) * 32u;

  struct DnNaxLoopTg { half x[32][128]; half w[128][32]; };
  union DnNaxTg      { DnNaxLoopTg lp; float ep[32][128]; };
  threadgroup DnNaxTg tg;

  constexpr auto d_mul = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
  using TgHalf2D = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

  for (uint r0 = 0u; r0 < count; r0 += 32u) {
    const uint rn = min(32u, count - r0);
    auto acc0 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    auto acc1 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();

    for (uint tc = 0u; tc < tc_cnt; ++tc) {
      if (x_r < rn) {
        const device half* src = act_rot + ulong(first + r0 + x_r) * ulong(a.inter) + ulong(tc) * 128ul + ulong(x_c0);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 32u; j += 4u) {
          *(threadgroup half4*)(&tg.lp.x[x_r][x_c0 + j]) = *(const device half4*)(src + j);
        }
      } else {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 32u; j += 4u) {
          *(threadgroup half4*)(&tg.lp.x[x_r][x_c0 + j]) = half4(0.0h);
        }
      }

      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
      uint w_reg[16];
      sioq_cpt_load_words_nax(w2_e + sg_idx * sg_words, nw, lane, w_reg);
      const half sc2_h = half(sioq_trellis_scale(s2_base, out_r_lane, a.hidden, tr, tc, tc_cnt, a.scale_mode));

      TgHalf2D tx_full(&tg.lp.x[0][0], dextents<int32_t, 2>(128, 32));
      TgHalf2D tw0(&tg.lp.w[0][0], dextents<int32_t, 2>(32, 64));
      TgHalf2D tw1(&tg.lp.w[64][0], dextents<int32_t, 2>(32, 64));

      #pragma clang loop unroll(full)
      for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
        sioq_cpt_decode_k32(w_reg, cpt_lut12, nw, a.state_bits, a.cb, k_blk, sc2_h, &tg.lp.w[tid][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tx = tx_full.slice<32, 32>(int(k_blk * 32u), 0);
        if (tc == 0u && k_blk == 0u) {
          op_mul.run(tx, tw0, acc0);
          op_mul.run(tx, tw1, acc1);
        } else {
          op_mac.run(tx, tw0, acc0);
          op_mac.run(tx, tw1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    if (a.rot_l == 0u) {
      #pragma clang loop unroll(full)
      for (int i = 0; i < 16; ++i) {
        auto idx = acc0.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = uint(idx[0]);
        if (r < rn) {
          device bfloat* dst = eout + ulong(first + r0 + r) * ulong(a.hidden) + r_out0;
          dst[c] = bfloat(acc0[i]);
          dst[c + 64u] = bfloat(acc1[i]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      #pragma clang loop unroll(full)
      for (int i = 0; i < 16; ++i) {
        auto idx = acc0.get_multidimensional_index(i);
        tg.ep[uint(idx[1])][uint(idx[0])] = acc0[i];
        tg.ep[uint(idx[1])][uint(idx[0]) + 64u] = acc1[i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint k = 0u; k < 8u; ++k) {
        const uint r = k * 4u + uint(sg);
        if (r < rn) {
          float4 v = float4(tg.ep[r][lane + 0u], tg.ep[r][lane + 32u], tg.ep[r][lane + 64u], tg.ep[r][lane + 96u]);
          fwht128_simd4(v, lane);
          v.x *= signs_l2[r_out0 + lane +  0u];
          v.y *= signs_l2[r_out0 + lane + 32u];
          v.z *= signs_l2[r_out0 + lane + 64u];
          v.w *= signs_l2[r_out0 + lane + 96u];
          device bfloat* dst = eout + ulong(first + r0 + r) * ulong(a.hidden) + r_out0;
          dst[lane +  0u] = bfloat(v.x);
          dst[lane + 32u] = bfloat(v.y);
          dst[lane + 64u] = bfloat(v.z);
          dst[lane + 96u] = bfloat(v.w);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
// High-occupancy Metal 4.1 NAX CurveTQ ROT_NONE up+gate+SwiGLU: BM=32, BN=128 (2x64), BK=32, 128 threads (1
