// Row-invariant Metal 4 NAX BF16 routed MoE for Ling/LLaDA3 (zero weight TGSM, zero K-loop barriers).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct LingBf16NaxExpert {
  const device bfloat* gate;
  const device bfloat* up;
  const device bfloat* down;
};

struct LingBf16NaxMoeArgs {
  uint rows;
  uint hidden;
  uint inter;
  uint num_experts;
  uint expert_lo;
  uint expert_hi;
  uint top_k;
  uint has_shared;
  float limit;
  uint ep_mid;
};

struct LingBf16NaxTile {
  uint expert;
  uint first;
  uint count;
  uint pad;
};

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline bfloat ling_bf16_nax_swiglu(float g_acc, float u_acc, float limit) {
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

// Load a 16-row x 64-K BF16 activation slice directly into cooperative tensor lt (zero TGSM, zero barriers).
template <typename LtT>
inline void ling_bf16_nax_load_lt16(thread LtT& lt, const device bfloat* xr0, bool v0,
                                    const device bfloat* xr1, bool v1, uint ko) {
  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  const bfloat4 a0 = v0 ? *(const device bfloat4*)(xr0 + ko) : z4;
  const bfloat4 a1 = v0 ? *(const device bfloat4*)(xr0 + ko + 16u) : z4;
  const bfloat4 a2 = v0 ? *(const device bfloat4*)(xr0 + ko + 32u) : z4;
  const bfloat4 a3 = v0 ? *(const device bfloat4*)(xr0 + ko + 48u) : z4;
  const bfloat4 b0 = v1 ? *(const device bfloat4*)(xr1 + ko) : z4;
  const bfloat4 b1 = v1 ? *(const device bfloat4*)(xr1 + ko + 16u) : z4;
  const bfloat4 b2 = v1 ? *(const device bfloat4*)(xr1 + ko + 32u) : z4;
  const bfloat4 b3 = v1 ? *(const device bfloat4*)(xr1 + ko + 48u) : z4;
  lt[0] = a0[0]; lt[1] = a0[1]; lt[2] = a0[2]; lt[3] = a0[3];
  lt[4] = b0[0]; lt[5] = b0[1]; lt[6] = b0[2]; lt[7] = b0[3];
  lt[8] = a1[0]; lt[9] = a1[1]; lt[10] = a1[2]; lt[11] = a1[3];
  lt[12] = b1[0]; lt[13] = b1[1]; lt[14] = b1[2]; lt[15] = b1[3];
  lt[16] = a2[0]; lt[17] = a2[1]; lt[18] = a2[2]; lt[19] = a2[3];
  lt[20] = b2[0]; lt[21] = b2[1]; lt[22] = b2[2]; lt[23] = b2[3];
  lt[24] = a3[0]; lt[25] = a3[1]; lt[26] = a3[2]; lt[27] = a3[3];
  lt[28] = b3[0]; lt[29] = b3[1]; lt[30] = b3[2]; lt[31] = b3[3];
}

// Row-invariant grouped Metal 4 NAX BF16 gate+up+SwiGLU: 2 simdgroups cover 32 cols per <=16-slot tile.
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_ling_bf16_moe_gu_nax(
    const device bfloat* x [[buffer(0)]],
    const device LingBf16NaxExpert* descs [[buffer(1)]],
    const device LingBf16NaxTile* tiles [[buffer(2)]],
    const device uint* members [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]],
    device bfloat* act [[buffer(5)]],
    constant LingBf16NaxMoeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= tile_count[0]) return;
  const LingBf16NaxTile tl = tiles[tg.y];
  const uint n_base = tg.x * 32u;
  if (n_base >= a.inter || tl.count == 0u || tl.expert >= a.num_experts) return;
  const LingBf16NaxExpert d = descs[tl.expert];

  threadgroup uint slot_ids[16];
  const uint tid = sg * 32u + lane;
  if (tid < tl.count) slot_ids[tid] = members[tl.first + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_sg = n_base + sg * 16u;
  if (n_sg + 16u > a.inter) return;

  using namespace mpp::tensor_ops;
  constexpr auto m_desc = matmul2d_descriptor(
      16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<m_desc, execution_simdgroup> op;
  auto lt = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  using LtT = metal::remove_addrspace_t<decltype(lt)>;
  using WtT = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
  WtT wtg(const_cast<device bfloat*>(d.gate + ulong(n_sg) * a.hidden),
          dextents<int32_t, 2>(int(a.hidden), 16));
  WtT wtu(const_cast<device bfloat*>(d.up + ulong(n_sg) * a.hidden),
          dextents<int32_t, 2>(int(a.hidden), 16));
  auto cG = op.template get_destination_cooperative_tensor<LtT, WtT, float>();
  auto cU = op.template get_destination_cooperative_tensor<LtT, WtT, float>();
  #pragma clang loop unroll(full)
  for (ushort e = 0u; e < cG.get_capacity(); ++e) {
    cG[e] = 0.0f;
    cU[e] = 0.0f;
  }

  const uint k_q = uint(lt.get_multidimensional_index(ushort(0))[0]);
  const uint m_l = uint(lt.get_multidimensional_index(ushort(0))[1]);
  const bool v0 = (m_l < tl.count);
  const bool v1 = (m_l + 8u < tl.count);
  const device bfloat* xr0 = v0 ? (x + ulong(slot_ids[m_l] / a.top_k) * a.hidden + k_q) : nullptr;
  const device bfloat* xr1 = v1 ? (x + ulong(slot_ids[m_l + 8u] / a.top_k) * a.hidden + k_q) : nullptr;

  for (uint k0 = 0u; k0 < a.hidden; k0 += 64u) {
    ling_bf16_nax_load_lt16(lt, xr0, v0, xr1, v1, k0);
    auto g_sl = wtg.template slice<64, 16>(int(k0), 0);
    auto u_sl = wtu.template slice<64, 16>(int(k0), 0);
    op.run(lt, g_sl, cG);
    op.run(lt, u_sl, cU);
  }

  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < cG.get_capacity(); ++i) {
    if (!cG.is_valid_element(i)) continue;
    const auto idx = cG.get_multidimensional_index(i);
    const uint r = uint(idx[1]), c = uint(idx[0]);
    if (r < tl.count) {
      act[ulong(slot_ids[r]) * a.inter + n_sg + c] = ling_bf16_nax_swiglu(cG[i], cU[i], a.limit);
    }
  }
}

// Grouped Metal 4 NAX BF16 down projection: 2 simdgroups cover 32 cols, writes per-slot output.
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_ling_bf16_moe_down_nax(
    const device bfloat* act [[buffer(0)]],
    const device LingBf16NaxExpert* descs [[buffer(1)]],
    const device LingBf16NaxTile* tiles [[buffer(2)]],
    const device uint* members [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]],
    device bfloat* slot_out [[buffer(5)]],
    constant LingBf16NaxMoeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= tile_count[0]) return;
  const LingBf16NaxTile tl = tiles[tg.y];
  const uint n_base = tg.x * 32u;
  if (n_base >= a.hidden || tl.count == 0u || tl.expert >= a.num_experts) return;
  const LingBf16NaxExpert d = descs[tl.expert];

  threadgroup uint slot_ids[16];
  const uint tid = sg * 32u + lane;
  if (tid < tl.count) slot_ids[tid] = members[tl.first + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint n_sg = n_base + sg * 16u;
  if (n_sg + 16u > a.hidden) return;

  using namespace mpp::tensor_ops;
  constexpr auto m_desc = matmul2d_descriptor(
      16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<m_desc, execution_simdgroup> op;
  auto lt = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  using LtT = metal::remove_addrspace_t<decltype(lt)>;
  using WtT = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
  WtT wtd(const_cast<device bfloat*>(d.down + ulong(n_sg) * a.inter),
          dextents<int32_t, 2>(int(a.inter), 16));
  auto cY = op.template get_destination_cooperative_tensor<LtT, WtT, float>();
  #pragma clang loop unroll(full)
  for (ushort e = 0u; e < cY.get_capacity(); ++e) cY[e] = 0.0f;

  const uint k_q = uint(lt.get_multidimensional_index(ushort(0))[0]);
  const uint m_l = uint(lt.get_multidimensional_index(ushort(0))[1]);
  const bool v0 = (m_l < tl.count);
  const bool v1 = (m_l + 8u < tl.count);
  const device bfloat* ar0 = v0 ? (act + ulong(slot_ids[m_l]) * a.inter + k_q) : nullptr;
  const device bfloat* ar1 = v1 ? (act + ulong(slot_ids[m_l + 8u]) * a.inter + k_q) : nullptr;

  for (uint k0 = 0u; k0 < a.inter; k0 += 64u) {
    ling_bf16_nax_load_lt16(lt, ar0, v0, ar1, v1, k0);
    auto d_sl = wtd.template slice<64, 16>(int(k0), 0);
    op.run(lt, d_sl, cY);
  }

  #pragma clang loop unroll(full)
  for (ushort i = 0u; i < cY.get_capacity(); ++i) {
    if (!cY.is_valid_element(i)) continue;
    const auto idx = cY.get_multidimensional_index(i);
    const uint r = uint(idx[1]), c = uint(idx[0]);
    if (r < tl.count) {
      slot_out[ulong(slot_ids[r]) * a.hidden + n_sg + c] = bfloat(cY[i]);
    }
  }
}

#endif
