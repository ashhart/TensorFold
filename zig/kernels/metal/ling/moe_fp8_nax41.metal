// Metal 4.1 native half x metal_fp8_e4m3_format NAX MoE kernels for Ling-3.3-flash (0-ULP exact fallback).
#if defined(TF_HAS_FP8_NAX41)

inline bfloat ling_fp8_nax41_swiglu(float g_acc, float u_acc, float limit) {
  const float g = float(bfloat(g_acc));
  float u = float(bfloat(u_acc));
  const float e = precise::exp(-abs(g));
  float silu = float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e)));
  if (limit > 0.0f) {
    silu = min(silu, limit);
    u = clamp(u, -limit, limit);
  }
  return bfloat(silu * u);
}

// Cold exact FP32 fallback for a 16-col Ling MoE gate+up+SwiGLU tile.
[[clang::noinline]]
inline void ling_fp8_nax41_gu_exact16(
    const device bfloat* x, const device uchar* gw_base, const device uchar* uw_base,
    const device float* gs_row, const device float* us_row, const threadgroup uint* slot_ids,
    device bfloat* act, constant LingFp8MoeArgs& a, uint n_sg, uint count, uint kb, uint lane) {
  if (lane >= 16u || n_sg + lane >= a.inter) return;
  const uint n = n_sg + lane;
  const device uchar* gw = gw_base + ulong(lane) * a.hidden;
  const device uchar* uw = uw_base + ulong(lane) * a.hidden;
  for (uint r = 0u; r < count; ++r) {
    const uint slot = slot_ids[r];
    const device bfloat* xr = x + ulong(slot / a.top_k) * a.hidden;
    float ga = 0.0f, ua = 0.0f;
    for (uint bk = 0u; bk < kb; ++bk) {
      const float gs = gs_row[bk], us = us_row[bk];
      float gp = 0.0f, up = 0.0f;
      const uint k0 = bk * 128u;
      for (uint k = 0u; k < 128u; ++k) {
        const float xv = float(xr[k0 + k]);
        gp = fma(xv, tf_fp8nax41::decode_e4m3(gw[k0 + k]), gp);
        up = fma(xv, tf_fp8nax41::decode_e4m3(uw[k0 + k]), up);
      }
      ga = fma(gp, gs, ga);
      ua = fma(up, us, ua);
    }
    act[ulong(slot) * a.inter + n] = ling_fp8_nax41_swiglu(ga, ua, a.limit);
  }
}

// Cold exact FP32 fallback for a 16-col Ling MoE down-projection tile.
[[clang::noinline]]
inline void ling_fp8_nax41_down_exact16(
    const device bfloat* act, const device uchar* dw_base, const device float* ds_row,
    const threadgroup uint* slot_ids, device bfloat* slot_out,
    constant LingFp8MoeArgs& a, uint n_sg, uint count, uint kb, uint lane) {
  if (lane >= 16u || n_sg + lane >= a.hidden) return;
  const uint n = n_sg + lane;
  const device uchar* dw = dw_base + ulong(lane) * a.inter;
  for (uint r = 0u; r < count; ++r) {
    const uint slot = slot_ids[r];
    const device bfloat* ar = act + ulong(slot) * a.inter;
    float acc = 0.0f;
    for (uint bk = 0u; bk < kb; ++bk) {
      const float ds = ds_row[bk];
      float dp = 0.0f;
      const uint k0 = bk * 128u;
      for (uint k = 0u; k < 128u; ++k) {
        dp = fma(float(ar[k0 + k]), tf_fp8nax41::decode_e4m3(dw[k0 + k]), dp);
      }
      acc = fma(dp, ds, acc);
    }
    slot_out[ulong(slot) * a.hidden + n] = bfloat(acc);
  }
}

// Metal 4.1 native FP8 NAX gate+up+SwiGLU (zero weight TGSM, zero K-loop barriers).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_fp8_moe_gu_nax41(
    const device bfloat* x [[buffer(0)]],
    const device LingFp8ExpertDesc* descs [[buffer(1)]],
    const device LingFp8Tile* tiles [[buffer(2)]],
    const device uint* members [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]],
    device bfloat* act [[buffer(5)]],
    constant LingFp8MoeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
  if (tg.y >= tile_count[0]) return;
  const LingFp8Tile tl = tiles[tg.y];
  const uint n_base = tg.x * 64u;
  if (n_base >= a.inter) return;
  const LingFp8ExpertDesc d = descs[tl.expert - a.expert_lo];

  threadgroup uint slot_ids[16];
  const uint tid = sg * 32u + lane;
  if (tid < tl.count) slot_ids[tid] = members[tl.first + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_sg = n_base + sg * 16u;
  if (n_sg >= a.inter) return;
  const uint kb = a.hidden >> 7u;
  const uint nb = n_sg >> 7u;
  const device uchar* gw_base = (const device uchar*)d.gate_w + ulong(n_sg) * a.hidden;
  const device uchar* uw_base = (const device uchar*)d.up_w + ulong(n_sg) * a.hidden;
  const device float* gs_row = (const device float*)d.gate_s + ulong(nb) * kb;
  const device float* us_row = (const device float*)d.up_s + ulong(nb) * kb;

  if (n_sg + 16u <= a.inter) {
    using namespace mpp::tensor_ops;
    constexpr auto d_mul = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_mac = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_mul, execution_simdgroup> op_mul;
    matmul2d<d_mac, execution_simdgroup> op_mac;
    auto lt = op_mac.template get_left_input_cooperative_tensor<half, metal_fp8_e4m3_format, float>();
    using LtT = metal::remove_addrspace_t<decltype(lt)>;
    using WtT = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
    WtT wtg((device uchar*)gw_base, dextents<int32_t, 2>(int(a.hidden), 16));
    WtT wtu((device uchar*)uw_base, dextents<int32_t, 2>(int(a.hidden), 16));
    auto cG = op_mac.template get_destination_cooperative_tensor<LtT, WtT, float>();
    auto cU = op_mac.template get_destination_cooperative_tensor<LtT, WtT, float>();
    auto bG = op_mac.template get_destination_cooperative_tensor<LtT, WtT, float>();
    auto bU = op_mac.template get_destination_cooperative_tensor<LtT, WtT, float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0u; e < cG.get_capacity(); ++e) { cG[e] = 0.0f; cU[e] = 0.0f; }

    const uint k_q = uint(lt.get_multidimensional_index(ushort(0))[0]);
    const uint m_l = uint(lt.get_multidimensional_index(ushort(0))[1]);
    const bool v0 = (m_l < tl.count);
    const bool v1 = (m_l + 8u < tl.count);
    const device ushort* X0 = reinterpret_cast<const device ushort*>(x);
    const device ushort* xr0 = v0 ? (X0 + ulong(slot_ids[m_l] / a.top_k) * a.hidden + k_q) : nullptr;
    const device ushort* xr1 = v1 ? (X0 + ulong(slot_ids[m_l + 8u] / a.top_k) * a.hidden + k_q) : nullptr;

    tf_fp8nax41::RangeState st;
    tf_fp8nax41::init_range(st);
    uint bad_scale = 0u;

    for (uint bk = 0u; bk < kb; ++bk) {
      const float gs = gs_row[bk];
      const float us = us_row[bk];
      bad_scale |= uint(!tf_fp8nax41::scale_ok(gs) || !tf_fp8nax41::scale_ok(us));
      const uint k0 = bk * 128u;
      tf_fp8nax41::load_lt_pair16(lt, 0u, xr0, v0, xr1, v1, k0, st);
      auto g0 = wtg.template slice<64, 16>(int(k0), 0);
      auto u0 = wtu.template slice<64, 16>(int(k0), 0);
      op_mul.run(lt, g0, bG);
      op_mul.run(lt, u0, bU);
      tf_fp8nax41::load_lt_pair16(lt, 0u, xr0, v0, xr1, v1, k0 + 64u, st);
      auto g1 = wtg.template slice<64, 16>(int(k0 + 64u), 0);
      auto u1 = wtu.template slice<64, 16>(int(k0 + 64u), 0);
      op_mac.run(lt, g1, bG);
      op_mac.run(lt, u1, bU);
      #pragma clang loop unroll(full)
      for (ushort e = 0u; e < cG.get_capacity(); ++e) {
        cG[e] = fma(bG[e], gs, cG[e]);
        cU[e] = fma(bU[e], us, cU[e]);
      }
    }

    if (!simd_any(bad_scale != 0u) && tf_fp8nax41::range_ok(st) &&
        tf_fp8nax41::tot_all_finite(cG) && tf_fp8nax41::tot_all_finite(cU)) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < cG.get_capacity(); ++i) {
        if (!cG.is_valid_element(i)) continue;
        const auto idx = cG.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = uint(idx[0]);
        if (r < tl.count) {
          act[ulong(slot_ids[r]) * a.inter + n_sg + c] = ling_fp8_nax41_swiglu(cG[i], cU[i], a.limit);
        }
      }
      return;
    }
  }
  ling_fp8_nax41_gu_exact16(x, gw_base, uw_base, gs_row, us_row, slot_ids, act, a, n_sg, tl.count, kb, lane);
}

// Metal 4.1 native FP8 NAX down projection (zero weight TGSM, zero K-loop barriers).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_fp8_moe_down_nax41(
    const device bfloat* act [[buffer(0)]],
    const device LingFp8ExpertDesc* descs [[buffer(1)]],
    const device LingFp8Tile* tiles [[buffer(2)]],
    const device uint* members [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]],
    device bfloat* slot_out [[buffer(5)]],
    constant LingFp8MoeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
  if (tg.y >= tile_count[0]) return;
  const LingFp8Tile tl = tiles[tg.y];
  const uint n_base = tg.x * 64u;
  if (n_base >= a.hidden) return;
  const LingFp8ExpertDesc d = descs[tl.expert - a.expert_lo];

  threadgroup uint slot_ids[16];
  const uint tid = sg * 32u + lane;
  if (tid < tl.count) slot_ids[tid] = members[tl.first + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_sg = n_base + sg * 16u;
  if (n_sg >= a.hidden) return;
  const uint kb = a.inter >> 7u;
  const uint nb = n_sg >> 7u;
  const device uchar* dw_base = (const device uchar*)d.down_w + ulong(n_sg) * a.inter;
  const device float* ds_row = (const device float*)d.down_s + ulong(nb) * kb;

  if (n_sg + 16u <= a.hidden) {
    using namespace mpp::tensor_ops;
    constexpr auto d_mul = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_mac = matmul2d_descriptor(16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_mul, execution_simdgroup> op_mul;
    matmul2d<d_mac, execution_simdgroup> op_mac;
    auto lt = op_mac.template get_left_input_cooperative_tensor<half, metal_fp8_e4m3_format, float>();
    using LtT = metal::remove_addrspace_t<decltype(lt)>;
    using WtT = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
    WtT wt((device uchar*)dw_base, dextents<int32_t, 2>(int(a.inter), 16));
    auto cY = op_mac.template get_destination_cooperative_tensor<LtT, WtT, float>();
    auto bY = op_mac.template get_destination_cooperative_tensor<LtT, WtT, float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0u; e < cY.get_capacity(); ++e) cY[e] = 0.0f;

    const uint k_q = uint(lt.get_multidimensional_index(ushort(0))[0]);
    const uint m_l = uint(lt.get_multidimensional_index(ushort(0))[1]);
    const bool v0 = (m_l < tl.count);
    const bool v1 = (m_l + 8u < tl.count);
    const device ushort* A0 = reinterpret_cast<const device ushort*>(act);
    const device ushort* ar0 = v0 ? (A0 + ulong(slot_ids[m_l]) * a.inter + k_q) : nullptr;
    const device ushort* ar1 = v1 ? (A0 + ulong(slot_ids[m_l + 8u]) * a.inter + k_q) : nullptr;

    tf_fp8nax41::RangeState st;
    tf_fp8nax41::init_range(st);
    uint bad_scale = 0u;

    for (uint bk = 0u; bk < kb; ++bk) {
      const float ds = ds_row[bk];
      bad_scale |= uint(!tf_fp8nax41::scale_ok(ds));
      const uint k0 = bk * 128u;
      tf_fp8nax41::load_lt_pair16(lt, 0u, ar0, v0, ar1, v1, k0, st);
      auto w0 = wt.template slice<64, 16>(int(k0), 0);
      op_mul.run(lt, w0, bY);
      tf_fp8nax41::load_lt_pair16(lt, 0u, ar0, v0, ar1, v1, k0 + 64u, st);
      auto w1 = wt.template slice<64, 16>(int(k0 + 64u), 0);
      op_mac.run(lt, w1, bY);
      #pragma clang loop unroll(full)
      for (ushort e = 0u; e < cY.get_capacity(); ++e) cY[e] = fma(bY[e], ds, cY[e]);
    }

    if (!simd_any(bad_scale != 0u) && tf_fp8nax41::range_ok(st) && tf_fp8nax41::tot_all_finite(cY)) {
      #pragma clang loop unroll(full)
      for (ushort i = 0u; i < cY.get_capacity(); ++i) {
        if (!cY.is_valid_element(i)) continue;
        const auto idx = cY.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = uint(idx[0]);
        if (r < tl.count) {
          slot_out[ulong(slot_ids[r]) * a.hidden + n_sg + c] = bfloat(cY[i]);
        }
      }
      return;
    }
  }
  ling_fp8_nax41_down_exact16(act, dw_base, ds_row, slot_ids, slot_out, a, n_sg, tl.count, kb, lane);
}

#endif
