//! Hybrid SLC-resident hot-expert batched M=64 NAX + overlapped cold-expert M=128 EXL3 prefill (0-ULP).
#if TF_INK_EXL3_PREFILL_2D && TF_INK_EXL3_PREFILL_EPI_VEC4

constant constexpr uint EXL3_SLC_NB = 8u;
constant constexpr uint EXL3_SLC_MAX_E = 128u;
constant constexpr uint EXL3_SLC_MAX_B_EXP = 8u;
constant constexpr uint EXL3_SLC_MAX_WORK = 256u;
constant constexpr uint EXL3_SLC_COLD_MAX_WORK = 1016u;

constant constexpr uint EXL3_SLC_IND_GATH = 0u;
constant constexpr uint EXL3_SLC_IND_DEQ_GU = 32u;
constant constexpr uint EXL3_SLC_IND_DEQ_DN = 64u;
constant constexpr uint EXL3_SLC_IND_GU = 96u;
constant constexpr uint EXL3_SLC_IND_DN = 128u;
constant constexpr uint EXL3_SLC_IND_COLD_GU = 160u;
constant constexpr uint EXL3_SLC_IND_COLD_SW = 164u;
constant constexpr uint EXL3_SLC_IND_COLD_DN = 168u;
constant constexpr uint EXL3_SLC_IND_COLD_BF = 172u;
constant constexpr uint EXL3_SLC_B_EXPS = 176u;
constant constexpr uint EXL3_SLC_B_EOFF = 240u;
constant constexpr uint EXL3_SLC_B_INFO = 304u;
constant constexpr uint EXL3_SLC_B_WORK = 336u;
constant constexpr uint EXL3_SLC_COLD_WORK = 2384u;

struct Exl3SlcPlanArgs {
  uint experts, inter, hidden, hot_thresh;
  uint max_b_pairs, pad0, pad1, pad2;
};

struct Exl3SlcArgs {
  uint k, n, steps, cap, topk, batch;
  float gate_cap, up_cap;
};

#pragma METAL fp contract(fast)
inline float exl3_slc_term_nobias(float v, float scale) {
  return (v * 0.08838834764831845f) * scale;
}
#pragma METAL fp contract(off)

// 1-TG GPU hybrid planner: bitonic count sort + LPT greedy hot-batch placement (<=8 batches) + cold M=128 worklist.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_slc_plan_batches(
    device const uint* counts [[buffer(0)]], device const uint* g_eoff [[buffer(1)]],
    device uint* meta [[buffer(2)]], constant Exl3SlcPlanArgs& a [[buffer(3)]],
    uint t [[thread_index_in_threadgroup]]) {
  threadgroup uint key_cnt[EXL3_SLC_MAX_E];
  threadgroup uint key_id[EXL3_SLC_MAX_E];
  const uint E = min(a.experts, EXL3_SLC_MAX_E);
  key_cnt[t] = (t < E) ? counts[t] : 0u;
  key_id[t] = t;
  if (t < E) meta[EXL3_SLC_COLD_WORK + EXL3_SLC_COLD_MAX_WORK + t] = g_eoff[t];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint k = 2u; k <= EXL3_SLC_MAX_E; k <<= 1) {
    for (uint j = k >> 1; j > 0u; j >>= 1) {
      const uint ixj = t ^ j;
      if (ixj > t) {
        const bool desc = ((t & k) == 0u);
        const uint c0 = key_cnt[t], i0 = key_id[t];
        const uint c1 = key_cnt[ixj], i1 = key_id[ixj];
        const bool ge = (c0 > c1) || (c0 == c1 && i0 < i1);
        if (desc ? (!ge) : ge) {
          key_cnt[t] = c1;
          key_id[t] = i1;
          key_cnt[ixj] = c0;
          key_id[ixj] = i0;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (t != 0u) return;

  uint nhot = 0u, hot_pairs = 0u;
  for (uint k = 0u; k < E; ++k) {
    const uint c = key_cnt[k];
    if (c > a.hot_thresh && nhot < EXL3_SLC_NB * EXL3_SLC_MAX_B_EXP) {
      nhot++;
      hot_pairs += c;
    }
  }
  uint nb_target = 0u;
  if (nhot > 0u) {
    const uint by_exp = (nhot + EXL3_SLC_MAX_B_EXP - 1u) / EXL3_SLC_MAX_B_EXP;
    const uint cap_div = max(a.max_b_pairs, 1u);
    const uint by_pairs = (hot_pairs + cap_div - 1u) / cap_div;
    nb_target = min(EXL3_SLC_NB, max(1u, max(by_exp, by_pairs)));
    if (key_cnt[0] > 1500u && nb_target < EXL3_SLC_NB && nb_target < nhot) nb_target++;
  }

  uint b_ne[EXL3_SLC_NB];
  uint b_off[EXL3_SLC_NB];
  uint b_nw[EXL3_SLC_NB];
  TF_UNROLL for (uint b = 0u; b < EXL3_SLC_NB; ++b) {
    b_ne[b] = 0u;
    b_off[b] = 0u;
    b_nw[b] = 0u;
  }

  uint ncold_w = 0u;
  for (uint k = 0u; k < E; ++k) {
    const uint c = key_cnt[k];
    const uint e_id = key_id[k];
    if (c == 0u || e_id >= E) continue;
    bool placed_hot = false;
    if (c > a.hot_thresh && nb_target > 0u) {
      const uint tiles64 = (c + 63u) >> 6;
      int best = -1;
      for (uint b = 0u; b < nb_target; ++b) {
        if (b_ne[b] < EXL3_SLC_MAX_B_EXP && b_off[b] + c <= a.max_b_pairs &&
            b_nw[b] + tiles64 <= EXL3_SLC_MAX_WORK) {
          if (best < 0 || b_off[b] < b_off[best]) best = int(b);
        }
      }
      if (best < 0) {
        for (uint b = nb_target; b < EXL3_SLC_NB; ++b) {
          if (b_ne[b] < EXL3_SLC_MAX_B_EXP && b_off[b] + c <= a.max_b_pairs &&
              b_nw[b] + tiles64 <= EXL3_SLC_MAX_WORK) {
            best = int(b);
            break;
          }
        }
      }
      if (best >= 0) {
        const uint b = uint(best);
        const uint bi = b_ne[b]++;
        meta[EXL3_SLC_B_EXPS + b * 8u + bi] = e_id;
        meta[EXL3_SLC_B_EOFF + b * 8u + bi] = b_off[b];
        b_off[b] += c;
        for (uint ti = 0u; ti < tiles64; ++ti) {
          meta[EXL3_SLC_B_WORK + b * EXL3_SLC_MAX_WORK + b_nw[b]++] = bi | (e_id << 8) | (ti << 16);
        }
        placed_hot = true;
      }
    }
    if (!placed_hot) {
      const uint tiles128 = (c + 127u) >> 7;
      for (uint ti = 0u; ti < tiles128; ++ti) {
        if (ncold_w < EXL3_SLC_COLD_MAX_WORK) {
          meta[EXL3_SLC_COLD_WORK + ncold_w++] = e_id | (ti << 8);
        }
      }
    }
  }

  for (uint b = 0u; b < EXL3_SLC_NB; ++b) {
    const uint ne = b_ne[b], off = b_off[b], nw = b_nw[b];
    for (uint bi = ne; bi < 8u; ++bi) {
      meta[EXL3_SLC_B_EXPS + b * 8u + bi] = 0u;
      meta[EXL3_SLC_B_EOFF + b * 8u + bi] = off;
    }
    meta[EXL3_SLC_B_INFO + b * 4u + 0u] = ne;
    meta[EXL3_SLC_B_INFO + b * 4u + 1u] = off;
    meta[EXL3_SLC_B_INFO + b * 4u + 2u] = nw;
    meta[EXL3_SLC_B_INFO + b * 4u + 3u] = 0u;

    const uint gath_x = (off > 0u) ? ((off + 7u) >> 3) : 0u;
    meta[EXL3_SLC_IND_GATH + b * 4u + 0u] = gath_x;
    meta[EXL3_SLC_IND_GATH + b * 4u + 1u] = (gath_x > 0u) ? 1u : 0u;
    meta[EXL3_SLC_IND_GATH + b * 4u + 2u] = (gath_x > 0u) ? 1u : 0u;

    meta[EXL3_SLC_IND_DEQ_GU + b * 4u + 0u] = (ne > 0u) ? (a.inter / 128u) : 0u;
    meta[EXL3_SLC_IND_DEQ_GU + b * 4u + 1u] = (ne > 0u) ? 8u : 0u;
    meta[EXL3_SLC_IND_DEQ_GU + b * 4u + 2u] = ne;

    meta[EXL3_SLC_IND_DEQ_DN + b * 4u + 0u] = (ne > 0u) ? (a.hidden / 128u) : 0u;
    meta[EXL3_SLC_IND_DEQ_DN + b * 4u + 1u] = (ne > 0u) ? 8u : 0u;
    meta[EXL3_SLC_IND_DEQ_DN + b * 4u + 2u] = ne;

    meta[EXL3_SLC_IND_GU + b * 4u + 0u] = (nw > 0u) ? (a.inter / 128u) : 0u;
    meta[EXL3_SLC_IND_GU + b * 4u + 1u] = nw;
    meta[EXL3_SLC_IND_GU + b * 4u + 2u] = (nw > 0u) ? 1u : 0u;

    meta[EXL3_SLC_IND_DN + b * 4u + 0u] = (nw > 0u) ? (a.hidden / 128u) : 0u;
    meta[EXL3_SLC_IND_DN + b * 4u + 1u] = nw;
    meta[EXL3_SLC_IND_DN + b * 4u + 2u] = (nw > 0u) ? 1u : 0u;
  }

  meta[EXL3_SLC_IND_COLD_GU + 0u] = (ncold_w > 0u) ? (a.inter / 64u) : 0u;
  meta[EXL3_SLC_IND_COLD_GU + 1u] = ncold_w;
  meta[EXL3_SLC_IND_COLD_GU + 2u] = (ncold_w > 0u) ? 1u : 0u;

  meta[EXL3_SLC_IND_COLD_SW + 0u] = (ncold_w > 0u) ? (a.inter / 128u) : 0u;
  meta[EXL3_SLC_IND_COLD_SW + 1u] = ncold_w;
  meta[EXL3_SLC_IND_COLD_SW + 2u] = (ncold_w > 0u) ? 1u : 0u;

  meta[EXL3_SLC_IND_COLD_DN + 0u] = (ncold_w > 0u) ? (a.hidden / 32u) : 0u;
  meta[EXL3_SLC_IND_COLD_DN + 1u] = ncold_w;
  meta[EXL3_SLC_IND_COLD_DN + 2u] = (ncold_w > 0u) ? 1u : 0u;

  meta[EXL3_SLC_IND_COLD_BF + 0u] = (ncold_w > 0u) ? (a.hidden / 128u) : 0u;
  meta[EXL3_SLC_IND_COLD_BF + 1u] = ncold_w;
  meta[EXL3_SLC_IND_COLD_BF + 2u] = (ncold_w > 0u) ? 1u : 0u;
}

// Coalesced 8-SG batch gather from row-indexed rotated X into contiguous batch X (0 B TG).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_slc_gather_batch(
    device const half* rot_x [[buffer(0)]], device const uint* members [[buffer(1)]],
    device const uint* meta [[buffer(2)]], device half* x_batch [[buffer(3)]],
    constant Exl3SlcArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint b = a.batch;
  const uint ne = meta[EXL3_SLC_B_INFO + b * 4u + 0u];
  const uint npairs = meta[EXL3_SLC_B_INFO + b * 4u + 1u];
  const uint pos = tg * 8u + sg;
  if (pos >= npairs) return;
  const device uint* b_eoff = meta + EXL3_SLC_B_EOFF + b * 8u;
  uint bi = 0u;
  TF_UNROLL for (uint j = 1u; j < 8u; ++j) {
    if (j < ne && pos >= b_eoff[j]) bi = j;
  }
  const uint expert = meta[EXL3_SLC_B_EXPS + b * 8u + bi];
  const uint local_m = pos - b_eoff[bi];
  const uint src_row = members[ulong(expert) * a.cap + local_m] / a.topk;
  const device half4* src4 = reinterpret_cast<const device half4*>(rot_x + ulong(src_row) * a.k);
  device half4* dst4 = reinterpret_cast<device half4*>(x_batch + ulong(pos) * a.k);
  const uint n4 = a.k >> 2;
  for (uint i = lane; i < n4; i += 32u) dst4[i] = src4[i];
}

// 8-SG per-slice 1.00x EXL3 trellis decode into row-major batch weight [bi][nt][128][K] (0 B TG).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_slc_deq_rm(
    const device TfExl3Expert* desc [[buffer(0)]], device const half* lut [[buffer(1)]],
    device const uint* meta [[buffer(2)]], device half* w_batch [[buffer(3)]],
    constant Exl3SlcArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint nt = tg.x, sl = tg.y, bi = tg.z;
  const uint b = a.batch;
  const uint ne = meta[EXL3_SLC_B_INFO + b * 4u + 0u];
  if (bi >= ne) return;
  const uint expert = meta[EXL3_SLC_B_EXPS + b * 8u + bi];
  const device TfExl3Expert* d = desc + expert;
  const uint k_slice = a.steps * 16u;
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
#ifdef TF_INK_UNITS_CODEBOOK
  const uint cb = 0u;
#else
  const uint cb = d->codebook << 16;
#endif
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  Exl32dDec dec;
  exl3_2d_dec_init(dec, d->halves, hy, lane);
  const uint n16 = sg;
  device const uchar* r0 = d->trellis + ulong(sl * a.steps) * ks + ulong(nt * 8u + n16) * ns;
  device half* dst = w_batch + (ulong(bi) * (a.n / 128u) + nt) * ulong(128u) * a.k +
                     ulong(n16 * 16u + hy) * a.k + ulong(sl) * k_slice + hx;
  Exl32dRaw1 raw;
  exl3_2d_pref1(dec, reinterpret_cast<const device uint*>(r0), raw);
  r0 += ks;
  for (uint k = 0u; k < a.steps; ++k) {
    Exl32dRaw1 raw_n;
    if (k + 1u < a.steps) {
      exl3_2d_pref1(dec, reinterpret_cast<const device uint*>(r0), raw_n);
      r0 += ks;
    }
    half w[8];
    exl3_2d_unp1(dec, cb, lut, raw, w);
    *reinterpret_cast<device half4*>(dst + k * 16u) = half4(w[0], w[1], w[2], w[3]);
    *reinterpret_cast<device half4*>(dst + 8ul * a.k + k * 16u) = half4(w[4], w[5], w[6], w[7]);
    raw = raw_n;
  }
}

// 8-SG 64x128 exact 8-slice NAX GEMM (execution_simdgroup 32x32) + fused BN=128 Hadamard/SwiGLU/BF16 epilogue.
template <uint MODE, bool IS_DN>
inline void exl3_slc_m64_impl(
    const device half* x_batch, const device TfExl3Expert* desc, const device TfExl3Expert* desc_d,
    const device half* w_batch, device const uint* counts, device const uint* meta,
    device const uint* g_eoff, device bfloat* rg_batch, device half* dx_batch,
    device bfloat* down_bf, constant Exl3SlcArgs& a, uint2 tg, uint sg, uint lane,
    threadgroup float* tg_f32) {
  const uint b = a.batch;
  const uint nwork = meta[EXL3_SLC_B_INFO + b * 4u + 2u];
  const uint w_idx = tg.y, nt = tg.x;
  if (w_idx >= nwork) return;
  const uint entry = meta[EXL3_SLC_B_WORK + b * EXL3_SLC_MAX_WORK + w_idx];
  const uint bi = entry & 0xffu, expert = (entry >> 8) & 0xffu, g0 = (entry >> 16) * 64u;
  const uint count = counts[expert];
  if (g0 >= count) return;
  const uint rem = min(64u, count - g0);
  const uint boff = meta[EXL3_SLC_B_EOFF + b * 8u + bi];
  const uint goff = g_eoff[expert];
  const uint n0 = nt * 128u;
  constexpr uint K_FIX = IS_DN ? 1152u : 2304u;
  constexpr uint N_FIX = IS_DN ? 2304u : 1152u;
  constexpr uint KSL = IS_DN ? 144u : 288u;
  const uint sg_m = sg >> 2, sg_n = sg & 3u;
  const uint my_m0 = sg_m * 32u;
  const uint my_rem = (my_m0 < rem) ? min(32u, rem - my_m0) : 0u;
  const device half* w_nt = w_batch + (ulong(bi) * (N_FIX / 128u) + nt) * ulong(128u * K_FIX);

  using namespace mpp::tensor_ops;
  constexpr auto d_m128 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_a128 = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d_a32 = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d_a16 = matmul2d_descriptor(32, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_m128, execution_simdgroup> op_m128;
  matmul2d<d_a128, execution_simdgroup> op_a128;
  matmul2d<d_a32, execution_simdgroup> op_a32;
  matmul2d<d_a16, execution_simdgroup> op_a16;

  if (my_rem == 32u) {
    tensor<device half, extents<int32_t, int(K_FIX), 32>, tensor_inline> ta(
        const_cast<device half*>(x_batch + ulong(boff + g0 + my_m0) * K_FIX), extents<int32_t, int(K_FIX), 32>());
    tensor<device half, extents<int32_t, int(K_FIX), 32>, tensor_inline> tb(
        const_cast<device half*>(w_nt + ulong(sg_n * 32u) * K_FIX), extents<int32_t, int(K_FIX), 32>());
    auto a0 = ta.slice(0, 0);
    auto b0 = tb.slice(0, 0);
    auto tot = op_m128.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>,
                                                                   metal::remove_addrspace_t<decltype(b0)>, float>();
    auto part = op_m128.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>,
                                                                    metal::remove_addrspace_t<decltype(b0)>, float>();
    TF_UNROLL for (uint sl = 0u; sl < 8u; ++sl) {
      const int k0 = int(sl * KSL);
      auto ak0 = ta.slice(k0, 0);
      auto ak1 = ta.slice(k0 + 128, 0);
      auto bk0 = tb.slice(k0, 0);
      auto bk1 = tb.slice(k0 + 128, 0);
      if constexpr (IS_DN) {
        if (sl == 0u) {
          op_m128.run(ak0, bk0, tot);
          op_a16.run(ak1, bk1, tot);
        } else {
          op_m128.run(ak0, bk0, part);
          op_a16.run(ak1, bk1, part);
          TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] += part[i];
        }
      } else {
        auto ak2 = ta.slice(k0 + 256, 0);
        auto bk2 = tb.slice(k0 + 256, 0);
        if (sl == 0u) {
          op_m128.run(ak0, bk0, tot);
          op_a128.run(ak1, bk1, tot);
          op_a32.run(ak2, bk2, tot);
        } else {
          op_m128.run(ak0, bk0, part);
          op_a128.run(ak1, bk1, part);
          op_a32.run(ak2, bk2, part);
          TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] += part[i];
        }
      }
    }
    tensor<threadgroup float, extents<int32_t, 128, 32>, tensor_inline> t_tg(
        tg_f32 + my_m0 * 128u + sg_n * 32u, extents<int32_t, 128, 32>());
    tot.store(t_tg);
  } else if (my_rem > 0u) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> ta(
        const_cast<device half*>(x_batch + ulong(boff + g0 + my_m0) * K_FIX), dextents<int32_t, 2>(int(K_FIX), int(my_rem)));
    tensor<device half, extents<int32_t, int(K_FIX), 32>, tensor_inline> tb(
        const_cast<device half*>(w_nt + ulong(sg_n * 32u) * K_FIX), extents<int32_t, int(K_FIX), 32>());
    auto a0 = ta.slice(0, 0);
    auto b0 = tb.slice(0, 0);
    auto tot = op_m128.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>,
                                                                   metal::remove_addrspace_t<decltype(b0)>, float>();
    auto part = op_m128.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>,
                                                                    metal::remove_addrspace_t<decltype(b0)>, float>();
    for (uint sl = 0u; sl < 8u; ++sl) {
      const int k0 = int(sl * KSL);
      auto ak0 = ta.slice(k0, 0);
      auto ak1 = ta.slice(k0 + 128, 0);
      auto bk0 = tb.slice(k0, 0);
      auto bk1 = tb.slice(k0 + 128, 0);
      if constexpr (IS_DN) {
        if (sl == 0u) {
          op_m128.run(ak0, bk0, tot);
          op_a16.run(ak1, bk1, tot);
        } else {
          op_m128.run(ak0, bk0, part);
          op_a16.run(ak1, bk1, part);
          TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] += part[i];
        }
      } else {
        auto ak2 = ta.slice(k0 + 256, 0);
        auto bk2 = tb.slice(k0 + 256, 0);
        if (sl == 0u) {
          op_m128.run(ak0, bk0, tot);
          op_a128.run(ak1, bk1, tot);
          op_a32.run(ak2, bk2, tot);
        } else {
          op_m128.run(ak0, bk0, part);
          op_a128.run(ak1, bk1, part);
          op_a32.run(ak2, bk2, part);
          TF_UNROLL for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] += part[i];
        }
      }
    }
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_tg(
        tg_f32 + my_m0 * 128u + sg_n * 32u, dextents<int32_t, 2>(128, int(my_rem)));
    tot.store(t_tg);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device TfExl3Expert* d = desc + expert;
  const device ushort* sv = d->sv;
  const uint signs = d->sv_signs, hb = d->has_bias;
  const device half* bias = d->bias;
  float4 sv_v, bias_v = float4(0.0f), sd_v = float4(0.0f);
  TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
    const uint c = n0 + 4u * lane + j;
    sv_v[j] = tf_exl3_scale(sv, c, signs);
    if (hb != 0u) bias_v[j] = float(bias[c]);
    if constexpr (MODE == 1u) {
      const device TfExl3Expert* dd = desc_d + expert;
      sd_v[j] = tf_exl3_scale(dd->su, c, dd->su_signs);
    }
  }
  if (hb == 0u) {
    for (uint r = sg; r < rem; r += 8u) {
      const float4 v = exl3_vec4_hadamard4(*reinterpret_cast<threadgroup const float4*>(tg_f32 + r * 128u + 4u * lane), lane);
      if constexpr (MODE == 1u) {
        const ulong bo = ulong(boff + g0 + r) * N_FIX + n0 + 4u * lane;
        const bfloat4 rg4 = *reinterpret_cast<const device bfloat4*>(rg_batch + bo);
        ushort act_bf[4];
        TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
          const float ru = float(bfloat(exl3_slc_term_nobias(v[j], sv_v[j])));
          act_bf[j] = as_type<ushort>(bfloat(exl3_epi_swiglu(float(rg4[j]), ru, a.gate_cap, a.up_cap)));
        }
        exl3_vec4_rot_in4_hoist(act_bf, sd_v, dx_batch, bo, lane);
      } else {
        bfloat4 o;
        TF_UNROLL for (uint j = 0u; j < 4u; ++j) o[j] = bfloat(exl3_slc_term_nobias(v[j], sv_v[j]));
        if constexpr (MODE == 0u)
          *reinterpret_cast<device bfloat4*>(rg_batch + ulong(boff + g0 + r) * N_FIX + n0 + 4u * lane) = o;
        else
          *reinterpret_cast<device bfloat4*>(down_bf + ulong(goff + g0 + r) * N_FIX + n0 + 4u * lane) = o;
      }
    }
  } else {
    for (uint r = sg; r < rem; r += 8u) {
      const float4 v = exl3_vec4_hadamard4(*reinterpret_cast<threadgroup const float4*>(tg_f32 + r * 128u + 4u * lane), lane);
      if constexpr (MODE == 1u) {
        const ulong bo = ulong(boff + g0 + r) * N_FIX + n0 + 4u * lane;
        const bfloat4 rg4 = *reinterpret_cast<const device bfloat4*>(rg_batch + bo);
        ushort act_bf[4];
        TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
          const float ru = float(bfloat(exl3_vec4_term_hoist(v[j], sv_v[j], bias_v[j], hb)));
          act_bf[j] = as_type<ushort>(bfloat(exl3_epi_swiglu(float(rg4[j]), ru, a.gate_cap, a.up_cap)));
        }
        exl3_vec4_rot_in4_hoist(act_bf, sd_v, dx_batch, bo, lane);
      } else {
        bfloat4 o;
        TF_UNROLL for (uint j = 0u; j < 4u; ++j) o[j] = bfloat(exl3_vec4_term_hoist(v[j], sv_v[j], bias_v[j], hb));
        if constexpr (MODE == 0u)
          *reinterpret_cast<device bfloat4*>(rg_batch + ulong(boff + g0 + r) * N_FIX + n0 + 4u * lane) = o;
        else
          *reinterpret_cast<device bfloat4*>(down_bf + ulong(goff + g0 + r) * N_FIX + n0 + 4u * lane) = o;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_slc_gate_m64(
    const device half* xb [[buffer(0)]], const device TfExl3Expert* d [[buffer(1)]],
    const device half* wb [[buffer(2)]], device const uint* counts [[buffer(3)]],
    device const uint* meta [[buffer(4)]], device const uint* geoff [[buffer(5)]],
    device bfloat* rgb [[buffer(6)]], constant Exl3SlcArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_f32[8192];
  exl3_slc_m64_impl<0u, false>(xb, d, nullptr, wb, counts, meta, geoff, rgb, nullptr, nullptr, a, tg, sg, lane, tg_f32);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_slc_up_swiglu_m64(
    const device half* xb [[buffer(0)]], const device TfExl3Expert* du [[buffer(1)]],
    const device TfExl3Expert* dd [[buffer(2)]], const device half* wb [[buffer(3)]],
    device const uint* counts [[buffer(4)]], device const uint* meta [[buffer(5)]],
    device const uint* geoff [[buffer(6)]], device bfloat* rgb [[buffer(7)]],
    device half* dxb [[buffer(8)]], constant Exl3SlcArgs& a [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_f32[8192];
  exl3_slc_m64_impl<1u, false>(xb, du, dd, wb, counts, meta, geoff, rgb, dxb, nullptr, a, tg, sg, lane, tg_f32);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_slc_down_bf16_m64(
    const device half* dxb [[buffer(0)]], const device TfExl3Expert* dd [[buffer(1)]],
    const device half* wb [[buffer(2)]], device const uint* counts [[buffer(3)]],
    device const uint* meta [[buffer(4)]], device const uint* geoff [[buffer(5)]],
    device bfloat* dnbf [[buffer(6)]], constant Exl3SlcArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_f32[8192];
  exl3_slc_m64_impl<2u, true>(dxb, dd, nullptr, wb, counts, meta, geoff, nullptr, nullptr, dnbf, a, tg, sg, lane, tg_f32);
}

// Convert cold-expert FP32 down sums to post-Hadamard BF16 for shared combine_bf16 (0 B TG, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_slc_cold_down_bf16(
    device const float* sums_d [[buffer(0)]], const device TfExl3Expert* desc_d [[buffer(1)]],
    device const uint* counts [[buffer(2)]], device const uint* cold_work [[buffer(3)]],
    device bfloat* down_bf [[buffer(4)]], constant Exl3UnitsArgs& a [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint entry = cold_work[tg.y], expert = entry & 0xffu, g0 = (entry >> 8) * 128u;
  const uint count = counts[expert];
  if (g0 >= count) return;
  const uint exp_off = cold_work[EXL3_SLC_COLD_MAX_WORK + expert];
  const uint n0 = tg.x * 128u + 4u * lane;
  const device TfExl3Expert* d = desc_d + expert;
  const device ushort* sv = d->sv;
  const uint signs = d->sv_signs, hb = d->has_bias;
  const device half* bias = d->bias;
  float4 sv_v, bias_v = float4(0.0f);
  TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
    const uint c = n0 + j;
    sv_v[j] = tf_exl3_scale(sv, c, signs);
    if (hb != 0u) bias_v[j] = float(bias[c]);
  }
  const uint rem = min(128u, count - g0);
  for (uint r = sg; r < rem; r += 8u) {
    const ulong col_off = ulong(exp_off + g0 + r) * a.n + n0;
    const float4 v = exl3_vec4_hadamard4(*reinterpret_cast<device const float4*>(sums_d + col_off), lane);
    bfloat4 o;
    TF_UNROLL for (uint j = 0u; j < 4u; ++j)
      o[j] = bfloat(hb == 0u ? exl3_slc_term_nobias(v[j], sv_v[j]) : exl3_vec4_term_hoist(v[j], sv_v[j], bias_v[j], hb));
    *reinterpret_cast<device bfloat4*>(down_bf + col_off) = o;
  }
}

// Sorted-order BF16 weighted combine reading post-Hadamard BF16 down outputs (0 B TG, 0-ULP).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_slc_combine_bf16(
    device const bfloat* down_bf [[buffer(0)]], const device uint* ids [[buffer(1)]],
    const device float* gammas [[buffer(2)]], device bfloat* out [[buffer(3)]],
    constant Exl3EpiCombineArgs& a [[buffer(4)]], const device uint* inv_pos [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y * 4u + sg;
  if (row >= a.rows) return;
  const uint n0 = tg.x * 128u + 4u * lane;
  const ulong routes = ulong(row) * a.topk;
  const uint order = simd_broadcast(lane == 0u ? exl3_epi_route_order(ids + routes, a.topk, a.experts) : 0u, 0u);
  const uint limit = min(a.topk, 8u);
  float4 acc = float4(0.0f);
  const uint slot0 = (limit > 0u) ? (order & 0xfu) : 0xfu;
  if (slot0 != 0xfu) {
    const ulong pair0 = routes + slot0;
    bfloat4 cur_v = *reinterpret_cast<device const bfloat4*>(down_bf + ulong(inv_pos[pair0]) * a.hidden + n0);
    float cur_w = gammas[pair0];
    for (uint rank = 0u; rank < limit; ++rank) {
      const uint next_slot = (rank + 1u < limit) ? ((order >> (4u * (rank + 1u))) & 0xfu) : 0xfu;
      bfloat4 next_v = bfloat4(bfloat(0.0f));
      float next_w = 0.0f;
      if (next_slot != 0xfu) {
        const ulong next_pair = routes + next_slot;
        next_v = *reinterpret_cast<device const bfloat4*>(down_bf + ulong(inv_pos[next_pair]) * a.hidden + n0);
        next_w = gammas[next_pair];
      }
      TF_UNROLL for (uint j = 0u; j < 4u; ++j) acc[j] += float(cur_v[j]) * cur_w;
      if (next_slot == 0xfu) break;
      cur_v = next_v;
      cur_w = next_w;
    }
  }
  *reinterpret_cast<device bfloat4*>(out + ulong(row) * a.hidden + n0) =
      bfloat4(bfloat(acc.x), bfloat(acc.y), bfloat(acc.z), bfloat(acc.w));
}

#endif
