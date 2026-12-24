// GLM-5.4 (glm_loop) Apple M5 Metal 4 Neural Accelerator (mpp::tensor_ops::matmul2d) prefill kernels.
#include "gl_common.h"

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct NaxLinearArgs { uint rows, K, N, x_stride, y_stride, scale_cols, pad0, pad1; };
struct NaxMoeJob {
  uint pair_offset, count, slab_gw_uw, slab_dw;
  ulong gate_w_off, gate_s_off, up_w_off, up_s_off, down_w_off, down_s_off;
};
struct NaxMoeArgs { uint num_jobs, hidden, inter, topk; };
struct NaxMlaArgs {
  uint rows, heads, nope, rope, v_dim, kv_lora, kv_width, kvb_scale_cols;
  uint max_ctx, swa_window, topk, is_dual, is_swa_store;
  float eps, scale;
  uint swa_cap;
};

inline device const uchar* gl_nax_slab(
    uint s, device const uchar* s0, device const uchar* s1, device const uchar* s2, device const uchar* s3,
    device const uchar* s4, device const uchar* s5, device const uchar* s6, device const uchar* s7) {
  switch (s) {
    case 0u: return s0; case 1u: return s1; case 2u: return s2; case 3u: return s3;
    case 4u: return s4; case 5u: return s5; case 6u: return s6; default: return s7;
  }
}

inline uint2 gl_nax_swizzle(uint2 tg, uint2 grid) {
  const uint sw = 8u, id = tg.y * grid.x + tg.x;
  const uint band = id / (grid.x * sw), rem = id % (grid.x * sw);
  const uint rb = min(sw, grid.y - band * sw);
  return uint2(rem / rb, band * sw + rem % rb);
}

inline void gl_nax_zero16(threadgroup bfloat* dst) {
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 16u; j += 4u)
    *reinterpret_cast<threadgroup bfloat4*>(dst + j) = bfloat4(0);
}

inline void gl_nax_stage_x64(threadgroup bfloat* dst, device const bfloat* X, uint r0, uint g, uint xs, uint R, uint tid) {
  const uint xr = tid >> 1, xc = (tid & 1u) << 4;
  threadgroup bfloat* out = dst + xr * 32u + xc;
  if (r0 + xr >= R) { gl_nax_zero16(out); return; }
  device const uchar* src = reinterpret_cast<device const uchar*>(X + ulong(r0 + xr) * xs + g * 32u + xc);
  *reinterpret_cast<threadgroup uint4*>(out) = gl_load_u32x4(src);
  *reinterpret_cast<threadgroup uint4*>(out + 8u) = gl_load_u32x4(src + 16u);
}

// 64x64x32 Metal 4 NAX MXFP8 linear -> BF16 (grid (ceil(N/64), ceil(rows/64)), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_linear_mxfp8_bf16(
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]], constant NaxLinearArgs& a [[buffer(4)]],
    uint2 tg_raw [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  alignas(16) threadgroup bfloat wt[2][64 * 32];
  const uint2 tg = gl_nax_swizzle(tg_raw, grid);
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u, groups = a.K >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.N;
  device const uchar* Wt = W + ulong(min(n0 + wrow, a.N - 1u)) * a.K + wcol;
  device const uchar* Sn = S + ulong(min(n0 + wrow, a.N - 1u)) * a.scale_cols;

  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb0(wt[0], dextents<int32_t, 2>(32, 64));
  auto tot = op.template get_destination_cooperative_tensor<
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
      metal::remove_addrspace_t<decltype(tb0)>, float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  if (r0 + 64u <= a.rows) {
    uint4 wnx = wlive ? gl_load_u32x4(Wt) : uint4(0u);
    uchar snx = wlive ? Sn[0] : 127u;
    if (wlive) gl_stage16_mxfp8(wt[0] + e0, wnx, snx); else gl_nax_zero16(wt[0] + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xt(const_cast<device bfloat*>(X + ulong(r0) * a.x_stride),
                                                                  dextents<int32_t, 2>(int(a.x_stride), 64));
    for (uint g = 0u; g < groups; ++g) {
      const bool more = (g + 1u) < groups;
      if (more && wlive) { wnx = gl_load_u32x4(Wt + (g + 1u) * 32u); snx = Sn[g + 1u]; }
      auto xg = xt.slice<32, 64>(int(g * 32u), 0);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb(wt[g & 1u], dextents<int32_t, 2>(32, 64));
      op.run(xg, tb, tot);
      if (more) {
        if (wlive) gl_stage16_mxfp8(wt[(g + 1u) & 1u] + e0, wnx, snx); else gl_nax_zero16(wt[(g + 1u) & 1u] + e0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    for (uint g = 0u; g < groups; ++g) {
      if (wlive) gl_stage16_mxfp8(wt[0] + e0, gl_load_u32x4(Wt + g * 32u), Sn[g]); else gl_nax_zero16(wt[0] + e0);
      gl_nax_stage_x64(wt[1], X, r0, g, a.x_stride, a.rows, tid);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> xs(wt[1], dextents<int32_t, 2>(32, 64));
      op.run(xs, tb0, tot);
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.N) Y[ulong(rr) * a.y_stride + cc] = bfloat(tot[i]);
    }
  }
}

// 64x64x32 Metal 4 NAX BF16 linear -> BF16 / FP32 (grid (ceil(N/64), ceil(rows/64)), tg 128).
template <typename OutT>
inline void gl_nax_linear_bf16_impl(
    device const bfloat* X, device const bfloat* W, device OutT* Y, constant NaxLinearArgs& a,
    uint2 tg_raw, uint2 grid, uint tid, threadgroup bfloat (*wt)[64 * 32]) {
  using namespace mpp::tensor_ops;
  const uint2 tg = gl_nax_swizzle(tg_raw, grid);
  const uint n0 = tg.x * 64u, r0 = tg.y * 64u, groups = a.K >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.N;
  device const uchar* Wt = reinterpret_cast<device const uchar*>(W + ulong(min(n0 + wrow, a.N - 1u)) * a.K + wcol);

  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tb0(wt[0], dextents<int32_t, 2>(32, 64));
  auto tot = op.template get_destination_cooperative_tensor<
      tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>,
      metal::remove_addrspace_t<decltype(tb0)>, float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  for (uint g = 0u; g < groups; ++g) {
    if (wlive) {
      device const uchar* src = Wt + ulong(g) * 64u;
      *reinterpret_cast<threadgroup uint4*>(wt[0] + e0) = gl_load_u32x4(src);
      *reinterpret_cast<threadgroup uint4*>(wt[0] + e0 + 8u) = gl_load_u32x4(src + 16u);
    } else gl_nax_zero16(wt[0] + e0);
    gl_nax_stage_x64(wt[1], X, r0, g, a.x_stride, a.rows, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> xs(wt[1], dextents<int32_t, 2>(32, 64));
    op.run(xs, tb0, tot);
    if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.N) Y[ulong(rr) * a.y_stride + cc] = OutT(tot[i]);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_linear_bf16_bf16(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant NaxLinearArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat wt[2][64 * 32];
  gl_nax_linear_bf16_impl<bfloat>(X, W, Y, a, tg, grid, tid, wt);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_linear_bf16_f32(
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device float* Y [[buffer(2)]],
    constant NaxLinearArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat wt[2][64 * 32];
  gl_nax_linear_bf16_impl<float>(X, W, Y, a, tg, grid, tid, wt);
}

// 16x64x32 Metal 4 NAX grouped MXFP8 MoE gate+up+SwiGLU (grid (ceil(inter/64), num_jobs), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_moe_mxfp8_gu_silu(
    device const bfloat* x [[buffer(0)]], device const NaxMoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* act [[buffer(3)]], constant NaxMoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, j = tg.y;
  if (n0 >= a.inter || j >= a.num_jobs) return;
  const NaxMoeJob job = jobs[j];
  if (job.count == 0u) return;
  const uint groups = a.hidden >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.inter;
  const uint wn = min(n0 + wrow, a.inter - 1u);
  device const uchar* gw = gl_nax_slab(job.slab_gw_uw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_w_off + ulong(wn) * a.hidden + wcol;
  device const uchar* gs = gl_nax_slab((job.slab_gw_uw >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.gate_s_off + ulong(wn) * groups;
  device const uchar* uw = gl_nax_slab((job.slab_gw_uw >> 16) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_w_off + ulong(wn) * a.hidden + wcol;
  device const uchar* us = gl_nax_slab((job.slab_gw_uw >> 24) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.up_s_off + ulong(wn) * groups;

  alignas(16) threadgroup bfloat sm_x[32 * 32];
  alignas(16) threadgroup bfloat sm_g[64 * 32];
  alignas(16) threadgroup bfloat sm_u[64 * 32];
  threadgroup uint tg_r[32], tg_p[32];

  constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tg_t(sm_g, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tu_t(sm_u, dextents<int32_t, 2>(32, 64));

  for (uint m = 0u; m < job.count; m += 32u) {
    const uint nm = min(32u, job.count - m);
    if (tid < nm) {
      const uint pk = pairs[job.pair_offset + m + tid];
      tg_r[tid] = pk >> 16;
      tg_p[tid] = pk & 0xFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc_g = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tg_t), float>();
    auto acc_u = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tu_t), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc_g.get_capacity(); ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    for (uint g = 0u; g < groups; ++g) {
      // Load 32x32 X: 128 threads * 8 bfloats = 1024 bfloats = 32*32 exact!
      const uint xr = tid >> 2, xc = (tid & 3u) << 3;
      if (xr < nm) {
        *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) =
            *reinterpret_cast<device const uint4*>(x + ulong(tg_r[xr]) * a.hidden + g * 32u + xc);
      } else {
        *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) = uint4(0u);
      }
      if (wlive) {
        gl_stage16_mxfp8(sm_g + e0, gl_load_u32x4(gw + g * 32u), gs[g]);
        gl_stage16_mxfp8(sm_u + e0, gl_load_u32x4(uw + g * 32u), us[g]);
      } else { gl_nax_zero16(sm_g + e0); gl_nax_zero16(sm_u + e0); }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(tx, tg_t, acc_g);
      op.run(tx, tu_t, acc_u);
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
      if (acc_g.is_valid_element(i)) {
        auto idx = acc_g.get_multidimensional_index(i);
        const uint r = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (r < nm && cc < a.inter) {
          act[ulong(tg_p[r]) * a.inter + cc] = bfloat(gl_silu(float(bfloat(acc_g[i]))) * float(bfloat(acc_u[i])));
        }
      }
    }
    if (m + 32u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 16x64x32 Metal 4 NAX grouped MXFP8 MoE down_proj (grid (ceil(hidden/64), num_jobs), tg 128).
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_moe_mxfp8_down(
    device const bfloat* act [[buffer(0)]], device const NaxMoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device bfloat* routed [[buffer(3)]], constant NaxMoeArgs& a [[buffer(4)]],
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]],
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]],
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]],
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, j = tg.y;
  if (n0 >= a.hidden || j >= a.num_jobs) return;
  const NaxMoeJob job = jobs[j];
  if (job.count == 0u) return;
  const uint groups = a.inter >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.hidden;
  const uint wn = min(n0 + wrow, a.hidden - 1u);
  device const uchar* dw = gl_nax_slab(job.slab_dw & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_w_off + ulong(wn) * a.inter + wcol;
  device const uchar* ds = gl_nax_slab((job.slab_dw >> 8) & 0xFFu, slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7) + job.down_s_off + ulong(wn) * groups;

  alignas(16) threadgroup bfloat sm_x[32 * 32];
  alignas(16) threadgroup bfloat sm_w[64 * 32];
  threadgroup uint tg_p[32];

  constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 32));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(32, 64));

  for (uint m = 0u; m < job.count; m += 32u) {
    const uint nm = min(32u, job.count - m);
    if (tid < nm) tg_p[tid] = pairs[job.pair_offset + m + tid] & 0xFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto acc = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    for (uint g = 0u; g < groups; ++g) {
      const uint xr = tid >> 2, xc = (tid & 3u) << 3;
      if (xr < nm) {
        *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) =
            *reinterpret_cast<device const uint4*>(act + ulong(tg_p[xr]) * a.inter + g * 32u + xc);
      } else {
        *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) = uint4(0u);
      }
      if (wlive) gl_stage16_mxfp8(sm_w + e0, gl_load_u32x4(dw + g * 32u), ds[g]); else gl_nax_zero16(sm_w + e0);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(tx, tw, acc);
      if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]), cc = n0 + uint(idx[0]);
        if (r < nm && cc < a.hidden) routed[ulong(tg_p[r]) * a.hidden + cc] = bfloat(acc[i]);
      }
    }
    if (m + 32u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 64x64x32 Metal 4 NAX MLA V up-projection (MXFP8 kv_b_proj): grid (ceil(v_dim/64), heads, ceil(rows/64)),
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_v_up_mxfp8(
    device const float* o_lat [[buffer(0)]], device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]], device bfloat* o_v [[buffer(3)]], constant NaxMlaArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, h = tg.y, r0 = tg.z * 64u;
  if (n0 >= a.v_dim || h >= a.heads || r0 >= a.rows) return;
  const uint groups = a.kv_lora >> 5;
  const uint e0 = tid * 16u, wrow = e0 >> 5, wcol = e0 & 31u;
  const bool wlive = (n0 + wrow) < a.v_dim;
  const ulong row_idx = ulong(h * (a.nope + a.v_dim) + a.nope + min(n0 + wrow, a.v_dim - 1u));
  device const uchar* Wt = kvb_w + row_idx * a.kv_lora + wcol;
  device const uchar* Sn = kvb_s + row_idx * a.kvb_scale_cols;

  alignas(16) threadgroup bfloat sm_x[64 * 32];
  alignas(16) threadgroup bfloat sm_w[64 * 32];
  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(32, 64));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  const uint xr = tid >> 1, xc = (tid & 1u) << 4;
  for (uint g = 0u; g < groups; ++g) {
    if (r0 + xr < a.rows) {
      device const float* src = o_lat + (ulong(r0 + xr) * a.heads + h) * a.kv_lora + g * 32u + xc;
      _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 16u; ++j) sm_x[xr * 32u + xc + j] = bfloat(src[j]);
    } else gl_nax_zero16(sm_x + xr * 32u + xc);
    if (wlive) gl_stage16_mxfp8(sm_w + e0, gl_load_u32x4(Wt + g * 32u), Sn[g]); else gl_nax_zero16(sm_w + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, tw, tot);
    if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.v_dim) o_v[(ulong(rr) * a.heads + h) * a.v_dim + cc] = bfloat(tot[i]);
    }
  }
}


struct NaxRowMeta { uint slot, seq_pos, pos_t, pos_h, pos_w, pad0, pad1, pad2; };

inline float2 gl_nax_mrope(float even, float odd, NaxRowMeta rm, device const float* inv_freq,
                           device const uint* axis_map, uint pair_idx) {
  const uint axis = axis_map[pair_idx];
  const uint pos = (axis == 0u) ? rm.pos_t : ((axis == 1u) ? rm.pos_h : rm.pos_w);
  const float a = float(pos) * inv_freq[pair_idx];
  const float c = precise::cos(a), s = precise::sin(a);
  return float2(fma(even, c, -(odd * s)), fma(odd, c, even * s));
}

// 64x64x32 Metal 4 NAX MLA Q absorb (MXFP8 kv_b_proj [nope, kv_lora]) + MRoPE: grid (ceil(kv_lora/64), head
[[kernel, max_total_threads_per_threadgroup(128)]] void gl_nax_mla_q_absorb_mxfp8(
    device const bfloat* q_b_out [[buffer(0)]], device const uchar* kvb_w [[buffer(1)]],
    device const uchar* kvb_s [[buffer(2)]], device const float* inv_freq [[buffer(3)]],
    device const uint* axis_map [[buffer(4)]], device const NaxRowMeta* rows [[buffer(5)]],
    device float* q_lat [[buffer(6)]], device float* q_rope [[buffer(7)]], constant NaxMlaArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  using namespace mpp::tensor_ops;
  const uint n0 = tg.x * 64u, h = tg.y, r0 = tg.z * 64u;
  if (n0 >= a.kv_lora || h >= a.heads || r0 >= a.rows) return;
  const uint qk_dim = a.nope + a.rope;
  const uint head_row0 = h * (a.nope + a.v_dim);
  const uint groups = a.nope >> 5;

  // MRoPE for q_rope (only on tg.x == 0): 128 threads cover up to 64 rows x 32 rope pairs
  if (tg.x == 0u) {
    const uint half_r = a.rope >> 1;
    const uint nr = min(64u, a.rows - r0);
    for (uint idx = tid; idx < nr * half_r; idx += 128u) {
      const uint i = idx / half_r, p = idx % half_r;
      device const bfloat* qh = q_b_out + (ulong(r0 + i) * a.heads + h) * qk_dim;
      const float2 rot = gl_nax_mrope(float(qh[a.nope + 2u * p]), float(qh[a.nope + 2u * p + 1u]),
                                      rows[r0 + i], inv_freq, axis_map, p);
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * p] = float(bfloat(rot.x));
      q_rope[(ulong(r0 + i) * a.heads + h) * a.rope + 2u * p + 1u] = float(bfloat(rot.y));
    }
  }

  alignas(16) threadgroup bfloat sm_x[64 * 32];
  alignas(16) threadgroup bfloat sm_w[32 * 64];
  constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tx(sm_x, dextents<int32_t, 2>(32, 64));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tw(sm_w, dextents<int32_t, 2>(64, 32));
  auto tot = op.template get_destination_cooperative_tensor<decltype(tx), decltype(tw), float>();
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) tot[i] = 0.0f;

  // sm_w is [32, 64] row-major (K=32 rows, N=64 cols): 128 threads * 16 elems = 2048 exact!
  const uint e0 = tid * 16u, wrow = e0 >> 6, wcol = e0 & 63u;
  const bool wlive = (n0 + wcol) < a.kv_lora;
  const uint xr = tid >> 1, xc = (tid & 1u) << 4;
  for (uint g = 0u; g < groups; ++g) {
    if (r0 + xr < a.rows) {
      device const uchar* src = reinterpret_cast<device const uchar*>(q_b_out + (ulong(r0 + xr) * a.heads + h) * qk_dim + g * 32u + xc);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc) = gl_load_u32x4(src);
      *reinterpret_cast<threadgroup uint4*>(sm_x + xr * 32u + xc + 8u) = gl_load_u32x4(src + 16u);
    } else gl_nax_zero16(sm_x + xr * 32u + xc);
    if (wlive) {
      const ulong ri = ulong(head_row0 + g * 32u + wrow);
      const uint sblk = (n0 + wcol) >> 5;
      gl_stage16_mxfp8(sm_w + e0, gl_load_u32x4(kvb_w + ri * a.kv_lora + n0 + wcol), kvb_s[ri * a.kvb_scale_cols + sblk]);
    } else gl_nax_zero16(sm_w + e0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tx, tw, tot);
    if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  _Pragma("clang loop unroll(full)") for (ushort i = 0; i < tot.get_capacity(); ++i) {
    if (tot.is_valid_element(i)) {
      auto idx = tot.get_multidimensional_index(i);
      const uint rr = r0 + uint(idx[1]), cc = n0 + uint(idx[0]);
      if (rr < a.rows && cc < a.kv_lora) q_lat[(ulong(rr) * a.heads + h) * a.kv_lora + cc] = float(bfloat(tot[i]));
    }
  }
}

#endif
