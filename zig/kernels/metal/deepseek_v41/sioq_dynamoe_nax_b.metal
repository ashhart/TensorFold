[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_pop25_up_nax64(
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
  (void)signs_l1; (void)signs_l3; (void)signs_r2;
  if (gid.y >= nslots[0]) return;
  const uint eid   = slots[3u * gid.y + 0u];
  const uint first = slots[3u * gid.y + 1u];
  const uint count = slots[3u * gid.y + 2u];
  if (eid >= a.experts || count < 8u || table[eid].w1p != nullptr) return;
  const bool w2_hot = (table[eid].w2p != nullptr);

  const uint tr = gid.x; // 128-row block (grid.x = inter / 128)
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
  const uint x_r = tid >> 2u;          // 0..31
  const uint x_c0 = (tid & 3u) * 8u;   // 0, 8, 16, 24 (8 elements per thread for BK=32)

  threadgroup half  tg_x[32][32];  //  2,048 B
  threadgroup half  tg_w[128][32]; //  8,192 B
  threadgroup uint  tg_rows[32];   //    128 B
  threadgroup float tg_wts[32];    //    128 B -> TOTAL 10,496 B (10.25 KB -> 3 TGs/core!)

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

    TgHalf2D tx(&tg_x[0][0], dextents<int32_t, 2>(32, 32));
    TgHalf2D tw0(&tg_w[0][0], dextents<int32_t, 2>(32, 64));
    TgHalf2D tw1(&tg_w[64][0], dextents<int32_t, 2>(32, 64));

    for (uint tc = 0u; tc < tc_cnt; ++tc) {
      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
      uint w1_reg[16], w3_reg[16];
      sioq_cpt_load_words_nax(w1_e + sg_idx * sg_words_1, nw1, lane, w1_reg);
      sioq_cpt_load_words_nax(w3_e + sg_idx * sg_words_3, nw3, lane, w3_reg);
      const half sc1_h = half(sioq_trellis_scale(s1_base, out_r_lane, a.inter, tr, tc, tc_cnt, a.scale_mode_w1));
      const half sc3_h = half(sioq_trellis_scale(s3_base, out_r_lane, a.inter, tr, tc, tc_cnt, a.scale_mode_w3));

      #pragma clang loop unroll(full)
      for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
        // Stage X[32][32] ONCE for both W1 and W3 (8 elements/thread = 2 half4!).
        if (x_r < rn) {
          const ulong x_off = ulong(tg_rows[x_r]) * ulong(a.hidden) + ulong(tc) * 128ul + ulong(k_blk * 32u + x_c0);
          if (a.x_is_bf16 != 0u) {
            const device bfloat* X_bf16 = (const device bfloat*)X_rot + x_off;
            *(threadgroup half4*)(&tg_x[x_r][x_c0 + 0u]) = half4(half(float(X_bf16[0])), half(float(X_bf16[1])), half(float(X_bf16[2])), half(float(X_bf16[3])));
            *(threadgroup half4*)(&tg_x[x_r][x_c0 + 4u]) = half4(half(float(X_bf16[4])), half(float(X_bf16[5])), half(float(X_bf16[6])), half(float(X_bf16[7])));
          } else {
            const device half* X_h = X_rot + x_off;
            *(threadgroup half4*)(&tg_x[x_r][x_c0 + 0u]) = *(const device half4*)(X_h + 0u);
            *(threadgroup half4*)(&tg_x[x_r][x_c0 + 4u]) = *(const device half4*)(X_h + 4u);
          }
        } else {
          *(threadgroup half4*)(&tg_x[x_r][x_c0 + 0u]) = half4(0.0h);
          *(threadgroup half4*)(&tg_x[x_r][x_c0 + 4u]) = half4(0.0h);
        }
        sioq_cpt_decode_k32(w1_reg, cpt_lut12, nw1, a.state_bits, a.cb_w1, k_blk, sc1_h, &tg_w[tid][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tc == 0u && k_blk == 0u) {
          op_mul.run(tx, tw0, acc_g0);
          op_mul.run(tx, tw1, acc_g1);
        } else {
          op_mac.run(tx, tw0, acc_g0);
          op_mac.run(tx, tw1, acc_g1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool allow_lut_w3 = (a.cb_w3 == a.cb_w1) || (a.cb_w1 != 1u && a.cb_w1 != 2u);
        sioq_cpt_decode_k32(w3_reg, cpt_lut12, nw3, a.state_bits_w3, a.cb_w3, k_blk, sc3_h, &tg_w[tid][0], allow_lut_w3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
  }
}

// High-occupancy Metal 4.1 NAX CurveTQ ROT_NONE down projection: BM=64, BN=128 (2x64), BK=32, 128 threads (1
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_pop25_down_nax64(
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
  (void)signs_l2;
  if (gid.y >= nslots[0]) return;
  const uint eid   = slots[3u * gid.y + 0u];
  const uint first = slots[3u * gid.y + 1u];
  const uint count = slots[3u * gid.y + 2u];
  if (eid >= a.experts || count < 8u || table[eid].w2p != nullptr) return;

  const uint tr = gid.x; // 128-row block (grid.x = hidden / 128)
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
  const uint x_r = tid >> 1u;          // 0..63
  const uint x_c0 = (tid & 1u) * 16u;  // 0 or 16 (16 elements per thread for BM=64, BK=32)

  threadgroup half tg_x[64][32];  //  4,096 B
  threadgroup half tg_w[128][32]; //  8,192 B -> TOTAL 12,288 B (12.0 KB -> 2 TGs/core!)

  constexpr auto d_mul = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroups<4>> op_mul;
  matmul2d<d_mac, execution_simdgroups<4>> op_mac;
  using TgHalf2D = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

  TgHalf2D tx(&tg_x[0][0], dextents<int32_t, 2>(32, 64));
  TgHalf2D tw0(&tg_w[0][0], dextents<int32_t, 2>(32, 64));
  TgHalf2D tw1(&tg_w[64][0], dextents<int32_t, 2>(32, 64));

  for (uint r0 = 0u; r0 < count; r0 += 64u) {
    const uint rn = min(64u, count - r0);
    auto acc0 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();
    auto acc1 = op_mac.template get_destination_cooperative_tensor<TgHalf2D, TgHalf2D, float>();

    for (uint tc = 0u; tc < tc_cnt; ++tc) {
      const ulong sg_idx = ulong(sg_row) * ulong(tc_cnt) + ulong(tc);
      uint w_reg[16];
      sioq_cpt_load_words_nax(w2_e + sg_idx * sg_words, nw, lane, w_reg);
      const half sc2_h = half(sioq_trellis_scale(s2_base, out_r_lane, a.hidden, tr, tc, tc_cnt, a.scale_mode));

      #pragma clang loop unroll(full)
      for (uint k_blk = 0u; k_blk < 4u; ++k_blk) {
        if (x_r < rn) {
          const device half* src = act_rot + ulong(first + r0 + x_r) * ulong(a.inter) + ulong(tc) * 128ul + ulong(k_blk * 32u + x_c0);
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 16u; j += 4u) {
            *(threadgroup half4*)(&tg_x[x_r][x_c0 + j]) = *(const device half4*)(src + j);
          }
        } else {
          #pragma clang loop unroll(full)
          for (uint j = 0u; j < 16u; j += 4u) {
            *(threadgroup half4*)(&tg_x[x_r][x_c0 + j]) = half4(0.0h);
          }
        }
        sioq_cpt_decode_k32(w_reg, cpt_lut12, nw, a.state_bits, a.cb, k_blk, sc2_h, &tg_w[tid][0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; ++i) {
      auto idx = acc0.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < rn) {
        device bfloat* dst = eout + ulong(first + r0 + r) * ulong(a.hidden) + r_out0;
        dst[c] = bfloat(acc0[i]);
        dst[c + 64u] = bfloat(acc1[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Unpack 64 int8 weights (half of 128-element tile: k_half=0 -> cols 0..63, k_half=1 -> cols 64..127) directly from 4
template <uint NW, uint P0, uint P1, uint P2, uint P3>
