// Native lossless BF16 kernels for Hy4-flash on Metal 3.2 and Metal 4 tensor units (NAX).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
#pragma clang fp contract(off)

#ifdef TF_BF16_MATVECS
TF_BF16_MATVECS(tf_hy4_bf16)
#endif

struct Hy4Bf16EmbedArgs {
  uint rows, hidden, vocab;
};

kernel void tf_hy4_bf16_embed(
    const device uint* ids [[buffer(0)]],
    const device bfloat* table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Hy4Bf16EmbedArgs& a [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  if (at.x >= a.hidden || at.y >= a.rows) return;
  const uint id = ids[at.y];
  out[ulong(at.y) * ulong(a.hidden) + at.x] =
      (id < a.vocab) ? table[ulong(id) * ulong(a.hidden) + at.x] : bfloat(0.0f);
}

kernel void tf_hy4_bf16_engram_gather(
    const device ushort* table [[buffer(0)]],
    const device uint* rows [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant uint2& a [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= a.y) return;
  const uint cell = gid / 96u, i = gid % 96u;
  const ulong row = rows[cell];
  out[gid] = (row < ulong(a.x)) ? table[row * 96ul + i] : ushort(0);
}

struct Hy4Bf16ExpertArgs {
  uint width, inner, experts, pairs, count, picks;
  float swiglu_limit;
  uint pad;
};

inline bfloat hy4_bf16_swiglu(float first, float second, float limit) {
  float gate = float(bfloat(first));
  float val = float(bfloat(second));
  if (limit > 0.0f) {
    gate = (gate != gate) ? gate : min(gate, limit);
    val = (val != val) ? val : clamp(val, -limit, limit);
  }
  const float act = float(bfloat(precise::divide(gate, 1.0f + precise::exp(-gate))));
  return bfloat(act * val);
}

// Grouped BF16 gate+up + Hy4 clamped SwiGLU: reads each weight once per <=8 pairs in a job.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_bf16_experts_up(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device int* offsets [[buffer(2)]],
    const device int* order [[buffer(3)]],
    const device int* ids [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Hy4Bf16ExpertArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint col = tg.x * 4u + sg;
  const uint j = tg.y;
  if (j >= a.count || col >= a.inner) return;
  const int first = offsets[j];
  const int last = (j + 1u < a.count) ? offsets[j + 1u] : int(a.pairs);
  if (first < 0 || last <= first || uint(last) > a.pairs) return;
  const uint cnt = uint(last - first);
  const int eid = ids[j];
  if (eid < 0 || uint(eid) >= a.experts) {
    if (lane == 0u) {
      for (uint r = 0u; r < cnt; ++r) {
        const int pr = order[uint(first) + r];
        if (pr >= 0 && uint(pr) < a.pairs) out[ulong(uint(pr)) * ulong(a.inner) + col] = bfloat(0.0f);
      }
    }
    return;
  }
  const ulong expert_stride = ulong(2u * a.inner) * ulong(a.width);
  const device bfloat* wg = w + ulong(uint(eid)) * expert_stride + ulong(col) * ulong(a.width);
  const device bfloat* wu = wg + ulong(a.inner) * ulong(a.width);

  if (cnt == 1u) {
    const int pr = order[uint(first)];
    if (pr < 0 || uint(pr) >= a.pairs) return;
    const device bfloat* xr = x + ulong(uint(pr) / a.picks) * ulong(a.width);
    float ag = 0.0f, au = 0.0f;
    for (uint k = 8u * lane; k < a.width; k += 256u) {
      const float4 x0 = float4(*(const device bfloat4*)(xr + k));
      const float4 x1 = float4(*(const device bfloat4*)(xr + k + 4u));
      const float4 g0 = float4(*(const device bfloat4*)(wg + k));
      const float4 g1 = float4(*(const device bfloat4*)(wg + k + 4u));
      const float4 u0 = float4(*(const device bfloat4*)(wu + k));
      const float4 u1 = float4(*(const device bfloat4*)(wu + k + 4u));
      ag += dot(g0, x0) + dot(g1, x1);
      au += dot(u0, x0) + dot(u1, x1);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0u) out[ulong(uint(pr)) * ulong(a.inner) + col] = hy4_bf16_swiglu(ag, au, a.swiglu_limit);
    return;
  }

  for (uint base = 0u; base < cnt; base += 8u) {
    const uint m = min(8u, cnt - base);
    uint pr[8];
    const device bfloat* xr[8];
    for (uint r = 0u; r < m; ++r) {
      const int p = order[uint(first) + base + r];
      pr[r] = (p >= 0 && uint(p) < a.pairs) ? uint(p) : 0u;
      xr[r] = x + ulong(pr[r] / a.picks) * ulong(a.width);
    }
    float ag[8], au[8];
    for (uint r = 0u; r < m; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
    for (uint k = 8u * lane; k < a.width; k += 256u) {
      const float4 g0 = float4(*(const device bfloat4*)(wg + k));
      const float4 g1 = float4(*(const device bfloat4*)(wg + k + 4u));
      const float4 u0 = float4(*(const device bfloat4*)(wu + k));
      const float4 u1 = float4(*(const device bfloat4*)(wu + k + 4u));
      for (uint r = 0u; r < m; ++r) {
        const float4 x0 = float4(*(const device bfloat4*)(xr[r] + k));
        const float4 x1 = float4(*(const device bfloat4*)(xr[r] + k + 4u));
        ag[r] += dot(g0, x0) + dot(g1, x1);
        au[r] += dot(u0, x0) + dot(u1, x1);
      }
    }
    for (uint r = 0u; r < m; ++r) {
      const float sg_v = simd_sum(ag[r]);
      const float su_v = simd_sum(au[r]);
      if (lane == 0u) out[ulong(pr[r]) * ulong(a.inner) + col] = hy4_bf16_swiglu(sg_v, su_v, a.swiglu_limit);
    }
  }
}

// Grouped BF16 down projection into FP32 pair outputs: reads each weight once per <=8 pairs.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_bf16_experts_down(
    const device bfloat* act [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device int* offsets [[buffer(2)]],
    const device int* order [[buffer(3)]],
    const device int* ids [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Hy4Bf16ExpertArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint col = tg.x * 4u + sg;
  const uint j = tg.y;
  if (j >= a.count || col >= a.width) return;
  const int first = offsets[j];
  const int last = (j + 1u < a.count) ? offsets[j + 1u] : int(a.pairs);
  if (first < 0 || last <= first || uint(last) > a.pairs) return;
  const uint cnt = uint(last - first);
  const int eid = ids[j];
  if (eid < 0 || uint(eid) >= a.experts) {
    if (lane == 0u) {
      for (uint r = 0u; r < cnt; ++r) {
        const int pr = order[uint(first) + r];
        if (pr >= 0 && uint(pr) < a.pairs) out[ulong(uint(pr)) * ulong(a.width) + col] = 0.0f;
      }
    }
    return;
  }
  const ulong expert_stride = ulong(a.width) * ulong(a.inner);
  const device bfloat* wd = w + ulong(uint(eid)) * expert_stride + ulong(col) * ulong(a.inner);

  if (cnt == 1u) {
    const int pr = order[uint(first)];
    if (pr < 0 || uint(pr) >= a.pairs) return;
    const device bfloat* xr = act + ulong(uint(pr)) * ulong(a.inner);
    float acc = 0.0f;
    for (uint k = 8u * lane; k < a.inner; k += 256u) {
      const float4 x0 = float4(*(const device bfloat4*)(xr + k));
      const float4 x1 = float4(*(const device bfloat4*)(xr + k + 4u));
      const float4 w0 = float4(*(const device bfloat4*)(wd + k));
      const float4 w1 = float4(*(const device bfloat4*)(wd + k + 4u));
      acc += dot(w0, x0) + dot(w1, x1);
    }
    acc = simd_sum(acc);
    if (lane == 0u) out[ulong(uint(pr)) * ulong(a.width) + col] = acc;
    return;
  }

  for (uint base = 0u; base < cnt; base += 8u) {
    const uint m = min(8u, cnt - base);
    uint pr[8];
    const device bfloat* xr[8];
    for (uint r = 0u; r < m; ++r) {
      const int p = order[uint(first) + base + r];
      pr[r] = (p >= 0 && uint(p) < a.pairs) ? uint(p) : 0u;
      xr[r] = act + ulong(pr[r]) * ulong(a.inner);
    }
    float acc[8];
    for (uint r = 0u; r < m; ++r) acc[r] = 0.0f;
    for (uint k = 8u * lane; k < a.inner; k += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(wd + k));
      const float4 w1 = float4(*(const device bfloat4*)(wd + k + 4u));
      for (uint r = 0u; r < m; ++r) {
        const float4 x0 = float4(*(const device bfloat4*)(xr[r] + k));
        const float4 x1 = float4(*(const device bfloat4*)(xr[r] + k + 4u));
        acc[r] += dot(w0, x0) + dot(w1, x1);
      }
    }
    for (uint r = 0u; r < m; ++r) {
      const float s = simd_sum(acc[r]);
      if (lane == 0u) out[ulong(pr[r]) * ulong(a.width) + col] = s;
    }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

struct Hy4Bf16GemmArgs {
  uint rows, n, k, ldy;
};

// Metal 4 NAX dense BF16 prefill GEMM: fixed TK=64 K-reduction order across all row counts.
template <int BM, int BN, int NSG>
inline void hy4_bf16_nax_gemm_body(
    const device bfloat* X,
    const device bfloat* W,
    device bfloat* Y,
    constant Hy4Bf16GemmArgs& a,
    uint2 tg) {
  using namespace mpp::tensor_ops;
  const uint m0 = tg.y * uint(BM);
  const uint n0 = tg.x * uint(BN);
  if (m0 >= a.rows || n0 >= a.n) return;
  const uint rows_rem = min(uint(BM), a.rows - m0);
  const uint cols_rem = min(uint(BN), a.n - n0);

  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tx(
      const_cast<device bfloat*>(X + ulong(m0) * ulong(a.k)),
      dextents<int32_t, 2>(int(a.k), int(rows_rem)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw(
      const_cast<device bfloat*>(W + ulong(n0) * ulong(a.k)),
      dextents<int32_t, 2>(int(a.k), int(cols_rem)));

  constexpr auto desc = matmul2d_descriptor(
      BM, BN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto a0 = tx.slice(0, 0);
  auto b0 = tw.slice(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  for (uint k0 = 0u; k0 < a.k; k0 += 64u) {
    auto ak = tx.slice(int(k0), 0);
    auto bk = tw.slice(int(k0), 0);
    op.run(ak, bk, acc);
  }
  const ulong ldy = ulong(a.ldy);
  if (rows_rem == uint(BM) && cols_rem == uint(BN)) {
    device bfloat* Yb = Y + ulong(m0) * ldy + n0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        Yb[ulong(idx[1]) * ldy + uint(idx[0])] = bfloat(acc[i]);
      }
    }
    return;
  }
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const uint r = uint(idx[1]), c = uint(idx[0]);
      if (r < rows_rem && c < cols_rem) Y[ulong(m0 + r) * ldy + n0 + c] = bfloat(acc[i]);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_bf16_nax_gemm(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant Hy4Bf16GemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  hy4_bf16_nax_gemm_body<64, 128, 4>(X, W, Y, a, tg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_bf16_nax_gemm_sn(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* Y [[buffer(2)]],
    constant Hy4Bf16GemmArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  hy4_bf16_nax_gemm_body<64, 64, 4>(X, W, Y, a, tg);
}

// Metal 4 NAX grouped BF16 routed experts up (gate + up + clamped SwiGLU), BM=32, BN=64, TK=64.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_bf16_nax_experts_up(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device int* offsets [[buffer(2)]],
    const device int* order [[buffer(3)]],
    const device int* ids [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Hy4Bf16ExpertArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u;
  const uint j = tg.y;
  if (j >= a.count || n0 >= a.inner) return;
  const int first = offsets[j];
  const int last = (j + 1u < a.count) ? offsets[j + 1u] : int(a.pairs);
  if (first < 0 || last <= first || uint(last) > a.pairs) return;
  const uint cnt = uint(last - first);
  const int eid = ids[j];
  const uint cols_rem = min(64u, a.inner - n0);
  if (eid < 0 || uint(eid) >= a.experts) {
    for (uint idx = tid; idx < cnt * cols_rem; idx += 128u) {
      const uint r = idx / cols_rem, c = idx - r * cols_rem;
      const int pr = order[uint(first) + r];
      if (pr >= 0 && uint(pr) < a.pairs) out[ulong(uint(pr)) * ulong(a.inner) + n0 + c] = bfloat(0.0f);
    }
    return;
  }

  const ulong expert_stride = ulong(2u * a.inner) * ulong(a.width);
  const device bfloat* wg = w + ulong(uint(eid)) * expert_stride + ulong(n0) * ulong(a.width);
  const device bfloat* wu = wg + ulong(a.inner) * ulong(a.width);

  threadgroup bfloat x_tile[32u * 64u];
  threadgroup int pr_tile[32u];

  tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline> tx(
      x_tile, extents<int32_t, 64, 32>());
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> twg(
      const_cast<device bfloat*>(wg), dextents<int32_t, 2>(int(a.width), int(cols_rem)));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> twu(
      const_cast<device bfloat*>(wu), dextents<int32_t, 2>(int(a.width), int(cols_rem)));

  constexpr auto desc = matmul2d_descriptor(
      32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sx = tx.slice(0, 0);
  auto sg0 = twg.slice(0, 0);
  auto su0 = twu.slice(0, 0);

  for (uint r0 = 0u; r0 < cnt; r0 += 32u) {
    const uint m = min(32u, cnt - r0);
    if (tid < m) {
      const int p = order[uint(first) + r0 + tid];
      pr_tile[tid] = (p >= 0 && uint(p) < a.pairs) ? p : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc_g = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(sx)>, metal::remove_addrspace_t<decltype(sg0)>, float>();
    auto acc_u = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(sx)>, metal::remove_addrspace_t<decltype(su0)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    for (uint k0 = 0u; k0 < a.width; k0 += 64u) {
      for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint r = idx >> 4;
        const uint c4 = (idx & 15u) << 2;
        if (r < m && pr_tile[r] >= 0) {
          const ulong row = ulong(uint(pr_tile[r]) / a.picks);
          *(threadgroup bfloat4*)(x_tile + r * 64u + c4) =
              *(const device bfloat4*)(x + row * ulong(a.width) + k0 + c4);
        } else {
          *(threadgroup bfloat4*)(x_tile + r * 64u + c4) = bfloat4(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto sg_k = twg.slice(int(k0), 0);
      auto su_k = twu.slice(int(k0), 0);
      op.run(sx, sg_k, acc_g);
      op.run(sx, su_k, acc_u);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
      if (acc_g.is_valid_element(i)) {
        const auto idx = acc_g.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = uint(idx[0]);
        if (r < m && c < cols_rem && pr_tile[r] >= 0) {
          out[ulong(uint(pr_tile[r])) * ulong(a.inner) + n0 + c] =
              hy4_bf16_swiglu(acc_g[i], acc_u[i], a.swiglu_limit);
        }
      }
    }
    // Synchronize before the next r0 tile overwrites pr_tile.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Metal 4 NAX grouped BF16 routed experts down -> FP32 pair outputs, BM=32, BN=64, TK=64.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_hy4_bf16_nax_experts_down(
    const device bfloat* act [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device int* offsets [[buffer(2)]],
    const device int* order [[buffer(3)]],
    const device int* ids [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Hy4Bf16ExpertArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u;
  const uint j = tg.y;
  if (j >= a.count || n0 >= a.width) return;
  const int first = offsets[j];
  const int last = (j + 1u < a.count) ? offsets[j + 1u] : int(a.pairs);
  if (first < 0 || last <= first || uint(last) > a.pairs) return;
  const uint cnt = uint(last - first);
  const int eid = ids[j];
  const uint cols_rem = min(64u, a.width - n0);
  if (eid < 0 || uint(eid) >= a.experts) {
    for (uint idx = tid; idx < cnt * cols_rem; idx += 128u) {
      const uint r = idx / cols_rem, c = idx - r * cols_rem;
      const int pr = order[uint(first) + r];
      if (pr >= 0 && uint(pr) < a.pairs) out[ulong(uint(pr)) * ulong(a.width) + n0 + c] = 0.0f;
    }
    return;
  }

  const ulong expert_stride = ulong(a.width) * ulong(a.inner);
  const device bfloat* wd = w + ulong(uint(eid)) * expert_stride + ulong(n0) * ulong(a.inner);

  threadgroup bfloat x_tile[32u * 64u];
  threadgroup int pr_tile[32u];

  tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline> tx(
      x_tile, extents<int32_t, 64, 32>());
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> twd(
      const_cast<device bfloat*>(wd), dextents<int32_t, 2>(int(a.inner), int(cols_rem)));

  constexpr auto desc = matmul2d_descriptor(
      32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto sx = tx.slice(0, 0);
  auto sd0 = twd.slice(0, 0);

  for (uint r0 = 0u; r0 < cnt; r0 += 32u) {
    const uint m = min(32u, cnt - r0);
    if (tid < m) {
      const int p = order[uint(first) + r0 + tid];
      pr_tile[tid] = (p >= 0 && uint(p) < a.pairs) ? p : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(sx)>, metal::remove_addrspace_t<decltype(sd0)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    for (uint k0 = 0u; k0 < a.inner; k0 += 64u) {
      for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint r = idx >> 4;
        const uint c4 = (idx & 15u) << 2;
        if (r < m && pr_tile[r] >= 0) {
          *(threadgroup bfloat4*)(x_tile + r * 64u + c4) =
              *(const device bfloat4*)(act + ulong(uint(pr_tile[r])) * ulong(a.inner) + k0 + c4);
        } else {
          *(threadgroup bfloat4*)(x_tile + r * 64u + c4) = bfloat4(bfloat(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      auto sd_k = twd.slice(int(k0), 0);
      op.run(sx, sd_k, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]), c = uint(idx[0]);
        if (r < m && c < cols_rem && pr_tile[r] >= 0) {
          out[ulong(uint(pr_tile[r])) * ulong(a.width) + n0 + c] = acc[i];
        }
      }
    }
    // Synchronize before the next r0 tile overwrites pr_tile.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#endif
