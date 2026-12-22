//! Hardware-ceiling Day-0 Metal emitters: NAX/SGMM GEMM, fused SwiGLU GEMM, FlashAttn prefill, MoE.
const std = @import("std");
const open = @import("open_kernels.zig");

/// M5+ Metal 4 matmul2d NAX tiled BF16 GEMM (strictly gated on tensorUnits).
pub fn emitGemmNax(o: anytype, g: anytype) !void {
    const tg = @as(u32, g.sgs_per_tg) * 32;
    try o.print(
        \\// MYELIN_TG: {d}, 1, 1
        \\// MYELIN_TILE: {d},{d}
        \\#include <metal_stdlib>
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\using namespace metal;
        \\using namespace mpp::tensor_ops;
        \\struct GemmArgs {{ uint m, n, k, has_bias; }};
        \\kernel void day0_gemm_bf16(
        \\    const device bfloat* X [[buffer(0)]],
        \\    const device bfloat* W [[buffer(1)]],
        \\    const device bfloat* B [[buffer(2)]],
        \\    device bfloat* Y [[buffer(3)]],
        \\    constant GemmArgs& a [[buffer(4)]],
        \\    uint3 tgid [[threadgroup_position_in_grid]]) {{
        \\  const int r0 = int(tgid.y) * {d};
        \\  const int c0 = int(tgid.x) * {d};
        \\  if (r0 >= int(a.m) || c0 >= int(a.n)) return;
        \\  constexpr auto desc = matmul2d_descriptor({d}, {d}, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
        \\  matmul2d<desc, execution_simdgroups<{d}>> op;
        \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X, dextents<int32_t, 2>(int(a.k), int(a.m)));
        \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat*)W, dextents<int32_t, 2>(int(a.k), int(a.n)));
        \\  auto sa = tA.slice(0, r0);
        \\  auto sb = tB.slice(0, c0);
        \\  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sa)>, metal::remove_addrspace_t<decltype(sb)>, float>();
        \\  op.run(sa, sb, acc);
        \\  #pragma unroll
        \\  for (ushort i = 0; i < acc.get_capacity(); ++i) {{
        \\    if (acc.is_valid_element(i)) {{
        \\      auto coord = acc.get_multidimensional_index(i);
        \\      const int col = c0 + int(coord[0]);
        \\      const int row = r0 + int(coord[1]);
        \\      if (row < int(a.m) && col < int(a.n)) {{
        \\        float v = acc[i];
        \\        if (a.has_bias) v += float(B[col]);
        \\        Y[size_t(row) * a.n + col] = bfloat(v);
        \\      }}
        \\    }}
        \\  }}
        \\}}
        \\
    , .{ tg, g.tile_m, g.tile_n, g.tile_m, g.tile_n, g.tile_m, g.tile_n, g.sgs_per_tg });
}

/// Portable M1-M4 simdgroup_float8x8 tiled BF16 GEMM (fits within 32 KB Apple Silicon TGEM).
pub fn emitGemmSgmm(o: anytype, g: anytype) !void {
    const tg = @as(u32, g.sgs_per_tg) * 32;
    const tm: u32 = g.tile_m;
    const tn: u32 = g.tile_n;
    const sg_m_rows: u32 = tm / 2;
    const sg_n_cols: u32 = tn / 2;
    const m_tiles: u32 = sg_m_rows / 8;
    const n_tiles: u32 = sg_n_cols / 8;
    const tn_shift: u32 = @ctz(tn);
    const tn_mask: u32 = tn - 1;
    try o.print(
        \\// MYELIN_TG: {d}, 1, 1
        \\// MYELIN_TILE: {d},{d}
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct GemmArgs {{ uint m, n, k, has_bias; }};
        \\kernel void day0_gemm_bf16(
        \\    const device bfloat* X [[buffer(0)]],
        \\    const device bfloat* W [[buffer(1)]],
        \\    const device bfloat* B [[buffer(2)]],
        \\    device bfloat* Y [[buffer(3)]],
        \\    constant GemmArgs& a [[buffer(4)]],
        \\    uint tid [[thread_index_in_threadgroup]],
        \\    uint sg [[simdgroup_index_in_threadgroup]],
        \\    uint3 tgid [[threadgroup_position_in_grid]]) {{
        \\  const uint r0 = tgid.y * {d}u;
        \\  const uint c0 = tgid.x * {d}u;
        \\  if (r0 >= a.m || c0 >= a.n) return;
        \\  threadgroup float xs[{d} * 20];
        \\  threadgroup float ws[{d} * 20];
        \\  threadgroup float ot[{d} * {d}];
        \\  const uint sg_m = sg >> 1u;
        \\  const uint sg_n = sg & 1u;
        \\  simdgroup_float8x8 acc[{d}][{d}];
        \\  for (uint mi = 0; mi < {d}u; ++mi)
        \\    for (uint ni = 0; ni < {d}u; ++ni) acc[mi][ni] = simdgroup_float8x8(0.0f);
        \\
    , .{ tg, tm, tn, tm, tn, tm, tn, tm, tn, m_tiles, n_tiles, m_tiles, n_tiles });
    if (g.unroll > 1) try o.writeAll("  #pragma clang loop unroll_count(2)\n");
    try o.print(
        \\  for (uint k0 = 0; k0 < a.k; k0 += 16u) {{
        \\    for (uint i = tid; i < {d}u * 16u; i += {d}u) {{
        \\      const uint r = i >> 4u, c = i & 15u;
        \\      xs[r * 20u + c] = (r0 + r < a.m && k0 + c < a.k) ? float(X[size_t(r0 + r) * a.k + k0 + c]) : 0.0f;
        \\    }}
        \\    for (uint i = tid; i < {d}u * 16u; i += {d}u) {{
        \\      const uint n = i >> 4u, c = i & 15u;
        \\      ws[n * 20u + c] = (c0 + n < a.n && k0 + c < a.k) ? float(W[size_t(c0 + n) * a.k + k0 + c]) : 0.0f;
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint kk = 0; kk < 2u; ++kk) {{
        \\      simdgroup_float8x8 ma[{d}], mb[{d}];
        \\      for (uint mi = 0; mi < {d}u; ++mi) simdgroup_load(ma[mi], xs + (sg_m * {d}u + mi * 8u) * 20u + kk * 8u, 20u);
        \\      for (uint ni = 0; ni < {d}u; ++ni) simdgroup_load(mb[ni], ws + (sg_n * {d}u + ni * 8u) * 20u + kk * 8u, 20u, ulong2(0, 0), true);
        \\      for (uint mi = 0; mi < {d}u; ++mi)
        \\        for (uint ni = 0; ni < {d}u; ++ni) simdgroup_multiply_accumulate(acc[mi][ni], ma[mi], mb[ni], acc[mi][ni]);
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  }}
        \\  for (uint mi = 0; mi < {d}u; ++mi)
        \\    for (uint ni = 0; ni < {d}u; ++ni)
        \\      simdgroup_store(acc[mi][ni], ot + (sg_m * {d}u + mi * 8u) * {d}u + (sg_n * {d}u + ni * 8u), {d}u);
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  for (uint i = tid; i < {d}u * {d}u; i += {d}u) {{
        \\    const uint r = i >> {d}u, c = i & {d}u;
        \\    if (r0 + r < a.m && c0 + c < a.n) {{
        \\      float v = ot[i];
        \\      if (a.has_bias) v += float(B[c0 + c]);
        \\      Y[size_t(r0 + r) * a.n + c0 + c] = bfloat(v);
        \\    }}
        \\  }}
        \\}}
        \\
    , .{
        tm,      tg,       tn,      tg,      m_tiles,   n_tiles, m_tiles,   sg_m_rows, n_tiles, sg_n_cols,
        m_tiles, n_tiles,  m_tiles, n_tiles, sg_m_rows, tn,      sg_n_cols, tn,        tm,      tn,
        tg,      tn_shift, tn_mask,
    });
}

/// M5+ Metal 4 matmul2d NAX fused Gate+Up+SwiGLU prefill epilogue (strictly gated on tensorUnits).
pub fn emitGemmGateUpNax(o: anytype, g: anytype) !void {
    const tg = @as(u32, g.sgs_per_tg) * 32;
    try o.print(
        \\// MYELIN_TG: {d}, 1, 1
        \\// MYELIN_TILE: {d},{d}
        \\#include <metal_stdlib>
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\using namespace metal;
        \\using namespace mpp::tensor_ops;
        \\struct GemmArgs {{ uint m, n, k, has_bias; }};
        \\kernel void day0_gemm_gate_up_silu(
        \\    const device bfloat* X [[buffer(0)]],
        \\    const device bfloat* WG [[buffer(1)]],
        \\    const device bfloat* WU [[buffer(2)]],
        \\    device bfloat* Y [[buffer(3)]],
        \\    constant GemmArgs& a [[buffer(4)]],
        \\    uint3 tgid [[threadgroup_position_in_grid]]) {{
        \\  const int r0 = int(tgid.y) * {d};
        \\  const int c0 = int(tgid.x) * {d};
        \\  if (r0 >= int(a.m) || c0 >= int(a.n)) return;
        \\  constexpr auto desc = matmul2d_descriptor({d}, {d}, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
        \\  matmul2d<desc, execution_simdgroups<{d}>> op;
        \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X, dextents<int32_t, 2>(int(a.k), int(a.m)));
        \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tWG((device bfloat*)WG, dextents<int32_t, 2>(int(a.k), int(a.n)));
        \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tWU((device bfloat*)WU, dextents<int32_t, 2>(int(a.k), int(a.n)));
        \\  auto sa = tA.slice(0, r0);
        \\  auto sg = tWG.slice(0, c0);
        \\  auto su = tWU.slice(0, c0);
        \\  auto accG = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sa)>, metal::remove_addrspace_t<decltype(sg)>, float>();
        \\  auto accU = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sa)>, metal::remove_addrspace_t<decltype(su)>, float>();
        \\  op.run(sa, sg, accG);
        \\  op.run(sa, su, accU);
        \\  #pragma unroll
        \\  for (ushort i = 0; i < accG.get_capacity(); ++i) {{
        \\    if (accG.is_valid_element(i)) {{
        \\      auto coord = accG.get_multidimensional_index(i);
        \\      const int col = c0 + int(coord[0]);
        \\      const int row = r0 + int(coord[1]);
        \\      if (row < int(a.m) && col < int(a.n)) {{
        \\        const float gf = float(bfloat(accG[i]));
        \\        const float uf = float(bfloat(accU[i]));
        \\        Y[size_t(row) * a.n + col] = bfloat((gf / (1.0f + metal::exp(-gf))) * uf);
        \\      }}
        \\    }}
        \\  }}
        \\}}
        \\
    , .{ tg, g.tile_m, g.tile_n, g.tile_m, g.tile_n, g.tile_m, g.tile_n, g.sgs_per_tg });
}

/// Portable M1-M4 simdgroup_float8x8 fused Gate+Up+SwiGLU prefill epilogue (0-ULP bfloat rounding).
pub fn emitGemmGateUpSgmm(o: anytype, g: anytype) !void {
    const tg = @as(u32, g.sgs_per_tg) * 32;
    const tm: u32 = g.tile_m;
    const tn: u32 = g.tile_n;
    const sg_m_rows: u32 = tm / 2;
    const sg_n_cols: u32 = tn / 2;
    const m_tiles: u32 = sg_m_rows / 8;
    const n_tiles: u32 = sg_n_cols / 8;
    const tn_shift: u32 = @ctz(tn);
    const tn_mask: u32 = tn - 1;
    const per_thr: u32 = (tm * tn) / tg;
    try o.print(
        \\// MYELIN_TG: {d}, 1, 1
        \\// MYELIN_TILE: {d},{d}
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct GemmArgs {{ uint m, n, k, has_bias; }};
        \\kernel void day0_gemm_gate_up_silu(
        \\    const device bfloat* X [[buffer(0)]],
        \\    const device bfloat* WG [[buffer(1)]],
        \\    const device bfloat* WU [[buffer(2)]],
        \\    device bfloat* Y [[buffer(3)]],
        \\    constant GemmArgs& a [[buffer(4)]],
        \\    uint tid [[thread_index_in_threadgroup]],
        \\    uint sg [[simdgroup_index_in_threadgroup]],
        \\    uint3 tgid [[threadgroup_position_in_grid]]) {{
        \\  const uint r0 = tgid.y * {d}u;
        \\  const uint c0 = tgid.x * {d}u;
        \\  if (r0 >= a.m || c0 >= a.n) return;
        \\  threadgroup float xs[{d} * 20];
        \\  threadgroup float ws[{d} * 20];
        \\  threadgroup float ot[{d} * {d}];
        \\  const uint sg_m = sg >> 1u;
        \\  const uint sg_n = sg & 1u;
        \\  simdgroup_float8x8 accG[{d}][{d}], accU[{d}][{d}];
        \\  for (uint mi = 0; mi < {d}u; ++mi)
        \\    for (uint ni = 0; ni < {d}u; ++ni) {{
        \\      accG[mi][ni] = simdgroup_float8x8(0.0f);
        \\      accU[mi][ni] = simdgroup_float8x8(0.0f);
        \\    }}
        \\
    , .{ tg, tm, tn, tm, tn, tm, tn, tm, tn, m_tiles, n_tiles, m_tiles, n_tiles, m_tiles, n_tiles });
    if (g.unroll > 1) try o.writeAll("  #pragma clang loop unroll_count(2)\n");
    try o.print(
        \\  for (uint k0 = 0; k0 < a.k; k0 += 16u) {{
        \\    for (uint i = tid; i < {d}u * 16u; i += {d}u) {{
        \\      const uint r = i >> 4u, c = i & 15u;
        \\      xs[r * 20u + c] = (r0 + r < a.m && k0 + c < a.k) ? float(X[size_t(r0 + r) * a.k + k0 + c]) : 0.0f;
        \\    }}
        \\    for (uint i = tid; i < {d}u * 16u; i += {d}u) {{
        \\      const uint n = i >> 4u, c = i & 15u;
        \\      ws[n * 20u + c] = (c0 + n < a.n && k0 + c < a.k) ? float(WG[size_t(c0 + n) * a.k + k0 + c]) : 0.0f;
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    simdgroup_float8x8 ma0[{d}], ma1[{d}], mb[{d}];
        \\    for (uint mi = 0; mi < {d}u; ++mi) {{
        \\      simdgroup_load(ma0[mi], xs + (sg_m * {d}u + mi * 8u) * 20u, 20u);
        \\      simdgroup_load(ma1[mi], xs + (sg_m * {d}u + mi * 8u) * 20u + 8u, 20u);
        \\    }}
        \\    for (uint ni = 0; ni < {d}u; ++ni) simdgroup_load(mb[ni], ws + (sg_n * {d}u + ni * 8u) * 20u, 20u, ulong2(0, 0), true);
        \\    for (uint mi = 0; mi < {d}u; ++mi)
        \\      for (uint ni = 0; ni < {d}u; ++ni) simdgroup_multiply_accumulate(accG[mi][ni], ma0[mi], mb[ni], accG[mi][ni]);
        \\    for (uint ni = 0; ni < {d}u; ++ni) simdgroup_load(mb[ni], ws + (sg_n * {d}u + ni * 8u) * 20u + 8u, 20u, ulong2(0, 0), true);
        \\    for (uint mi = 0; mi < {d}u; ++mi)
        \\      for (uint ni = 0; ni < {d}u; ++ni) simdgroup_multiply_accumulate(accG[mi][ni], ma1[mi], mb[ni], accG[mi][ni]);
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint i = tid; i < {d}u * 16u; i += {d}u) {{
        \\      const uint n = i >> 4u, c = i & 15u;
        \\      ws[n * 20u + c] = (c0 + n < a.n && k0 + c < a.k) ? float(WU[size_t(c0 + n) * a.k + k0 + c]) : 0.0f;
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
    , .{
        tm,      tg,        tn,      tg,      m_tiles, m_tiles,   n_tiles, m_tiles, sg_m_rows, sg_m_rows,
        n_tiles, sg_n_cols, m_tiles, n_tiles, n_tiles, sg_n_cols, m_tiles, n_tiles, tn,        tg,
    });
    try o.print(
        \\    for (uint ni = 0; ni < {d}u; ++ni) simdgroup_load(mb[ni], ws + (sg_n * {d}u + ni * 8u) * 20u, 20u, ulong2(0, 0), true);
        \\    for (uint mi = 0; mi < {d}u; ++mi)
        \\      for (uint ni = 0; ni < {d}u; ++ni) simdgroup_multiply_accumulate(accU[mi][ni], ma0[mi], mb[ni], accU[mi][ni]);
        \\    for (uint ni = 0; ni < {d}u; ++ni) simdgroup_load(mb[ni], ws + (sg_n * {d}u + ni * 8u) * 20u + 8u, 20u, ulong2(0, 0), true);
        \\    for (uint mi = 0; mi < {d}u; ++mi)
        \\      for (uint ni = 0; ni < {d}u; ++ni) simdgroup_multiply_accumulate(accU[mi][ni], ma1[mi], mb[ni], accU[mi][ni]);
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  }}
        \\  for (uint mi = 0; mi < {d}u; ++mi)
        \\    for (uint ni = 0; ni < {d}u; ++ni)
        \\      simdgroup_store(accG[mi][ni], ot + (sg_m * {d}u + mi * 8u) * {d}u + (sg_n * {d}u + ni * 8u), {d}u);
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  float gv[{d}];
        \\  for (uint j = 0; j < {d}u; ++j) gv[j] = float(bfloat(ot[tid + j * {d}u]));
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  for (uint mi = 0; mi < {d}u; ++mi)
        \\    for (uint ni = 0; ni < {d}u; ++ni)
        \\      simdgroup_store(accU[mi][ni], ot + (sg_m * {d}u + mi * 8u) * {d}u + (sg_n * {d}u + ni * 8u), {d}u);
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  for (uint j = 0; j < {d}u; ++j) {{
        \\    const uint i = tid + j * {d}u;
        \\    const uint r = i >> {d}u, c = i & {d}u;
        \\    if (r0 + r < a.m && c0 + c < a.n) {{
        \\      const float gf = gv[j];
        \\      const float uf = float(bfloat(ot[i]));
        \\      Y[size_t(r0 + r) * a.n + c0 + c] = bfloat((gf / (1.0f + metal::exp(-gf))) * uf);
        \\    }}
        \\  }}
        \\}}
        \\
    , .{
        n_tiles,   sg_n_cols, m_tiles,   n_tiles, n_tiles, sg_n_cols, m_tiles, n_tiles, m_tiles, n_tiles,
        sg_m_rows, tn,        sg_n_cols, tn,      per_thr, per_thr,   tg,      m_tiles, n_tiles, sg_m_rows,
        tn,        sg_n_cols, tn,        per_thr, tg,      tn_shift,  tn_mask,
    });
}

/// Parameterized causal online-softmax GQA FlashAttention prefill tile kernel.
pub fn emitGqaPrefill(o: anytype, g: anytype) !void {
    const nsg_cap: u32 = std.math.clamp(@as(u32, g.sgs_per_tg), 1, 8);
    const tg = nsg_cap * 32;
    try o.print(
        \\// MYELIN_TG: {d}, 1, 1
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct AttnPrefillArgs {{ uint heads, kv_heads, head_dim, start_pos, m, max_seq; float scale; uint window; float softcap; }};
        \\kernel void day0_gqa_prefill(
        \\    const device bfloat* Q [[buffer(0)]],
        \\    const device bfloat* K_CACHE [[buffer(1)]],
        \\    const device bfloat* V_CACHE [[buffer(2)]],
        \\    device bfloat* OUT [[buffer(3)]],
        \\    constant AttnPrefillArgs& a [[buffer(4)]],
        \\    uint tid [[thread_index_in_threadgroup]],
        \\    uint3 tpg_v [[threads_per_threadgroup]],
        \\    uint sg [[simdgroup_index_in_threadgroup]],
        \\    uint lane [[thread_index_in_simdgroup]],
        \\    uint nsg [[simdgroups_per_threadgroup]],
        \\    uint3 tgid [[threadgroup_position_in_grid]]) {{
        \\  const uint tpg = tpg_v.x;
        \\  const uint qh = tgid.x, r = tgid.y;
        \\  if (qh >= a.heads || r >= a.m || a.head_dim == 0u || a.head_dim > 256u || a.kv_heads == 0u || a.heads < a.kv_heads || nsg > {d}u) return;
        \\  const uint seq_len = a.start_pos + r + 1u;
        \\  const uint t_start = (a.window > 0u && seq_len > a.window) ? (seq_len - a.window) : 0u;
        \\  const uint kh = qh / (a.heads / a.kv_heads);
        \\  const uint D = a.head_dim;
        \\  const device bfloat* q = Q + (size_t(r) * a.heads + qh) * D;
        \\  const device bfloat* kc = K_CACHE + size_t(kh) * a.max_seq * D;
        \\  const device bfloat* vc = V_CACHE + size_t(kh) * a.max_seq * D;
        \\  threadgroup float q_sh[256];
        \\  threadgroup float sg_out[{d} * 256];
        \\  threadgroup float sg_m[{d}];
        \\  threadgroup float sg_l[{d}];
        \\  for (uint d = tid; d < D; d += tpg) q_sh[d] = float(q[d]);
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  float m_sg = -INFINITY, l_sg = 0.0f;
        \\  if ((D & 3u) == 0u) {{
        \\    const uint n4 = D >> 2u;
        \\    float4 qr0 = (lane < n4) ? float4(q_sh[lane * 4u], q_sh[lane * 4u + 1u], q_sh[lane * 4u + 2u], q_sh[lane * 4u + 3u]) : float4(0.0f);
        \\    float4 qr1 = (lane + 32u < n4) ? float4(q_sh[(lane + 32u) * 4u], q_sh[(lane + 32u) * 4u + 1u], q_sh[(lane + 32u) * 4u + 2u], q_sh[(lane + 32u) * 4u + 3u]) : float4(0.0f);
        \\    float4 o0 = float4(0.0f), o1 = float4(0.0f);
        \\
    , .{ tg, nsg_cap, nsg_cap, nsg_cap, nsg_cap });
    if (g.unroll > 1) try o.print("    #pragma clang loop unroll_count({d})\n", .{g.unroll});
    try o.writeAll(
        \\    for (uint t = t_start + sg; t < seq_len; t += nsg) {
        \\      const device bfloat4* kt4 = (const device bfloat4*)(kc + size_t(t) * D);
        \\      float dotp = 0.0f;
        \\      if (lane < n4) dotp += dot(qr0, float4(kt4[lane]));
        \\      if (lane + 32u < n4) dotp += dot(qr1, float4(kt4[lane + 32u]));
        \\      float score = simd_sum(dotp) * a.scale;
        \\      if (a.softcap > 0.0f) score = a.softcap * metal::tanh(clamp(score / a.softcap, -15.0f, 15.0f));
        \\      const float m_new = max(m_sg, score);
        \\      const float alpha = (m_sg > -INFINITY) ? metal::exp(m_sg - m_new) : 0.0f;
        \\      const float p = metal::exp(score - m_new);
        \\      l_sg = l_sg * alpha + p;
        \\      m_sg = m_new;
        \\      const device bfloat4* vt4 = (const device bfloat4*)(vc + size_t(t) * D);
        \\      if (lane < n4) o0 = fma(float4(vt4[lane]), p, o0 * alpha);
        \\      if (lane + 32u < n4) o1 = fma(float4(vt4[lane + 32u]), p, o1 * alpha);
        \\    }
        \\    if (lane < n4) { const uint b = sg * 256u + lane * 4u; sg_out[b] = o0.x; sg_out[b + 1u] = o0.y; sg_out[b + 2u] = o0.z; sg_out[b + 3u] = o0.w; }
        \\    if (lane + 32u < n4) { const uint b = sg * 256u + (lane + 32u) * 4u; sg_out[b] = o1.x; sg_out[b + 1u] = o1.y; sg_out[b + 2u] = o1.z; sg_out[b + 3u] = o1.w; }
        \\  } else {
        \\    float os[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        \\    for (uint t = t_start + sg; t < seq_len; t += nsg) {
        \\      const device bfloat* kt = kc + size_t(t) * D;
        \\      float dotp = 0.0f;
        \\      for (uint d = lane; d < D; d += 32u) dotp = fma(q_sh[d], float(kt[d]), dotp);
        \\      float score = simd_sum(dotp) * a.scale;
        \\      if (a.softcap > 0.0f) score = a.softcap * metal::tanh(clamp(score / a.softcap, -15.0f, 15.0f));
        \\      const float m_new = max(m_sg, score);
        \\      const float alpha = (m_sg > -INFINITY) ? metal::exp(m_sg - m_new) : 0.0f;
        \\      const float p = metal::exp(score - m_new);
        \\      l_sg = l_sg * alpha + p;
        \\      m_sg = m_new;
        \\      const device bfloat* vt = vc + size_t(t) * D;
        \\      uint c = 0;
        \\      for (uint d = lane; d < D; d += 32u, ++c) os[c] = fma(p, float(vt[d]), os[c] * alpha);
        \\    }
        \\    uint c = 0;
        \\    for (uint d = lane; d < D; d += 32u, ++c) sg_out[sg * 256u + d] = os[c];
        \\  }
        \\  if (lane == 0u) { sg_m[sg] = m_sg; sg_l[sg] = l_sg; }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  float m_all = -INFINITY;
        \\  for (uint s = 0; s < nsg; ++s) if (sg_l[s] > 0.0f) m_all = max(m_all, sg_m[s]);
        \\  float sc[8];
        \\  float l_all = 0.0f;
        \\  for (uint s = 0; s < nsg; ++s) { sc[s] = (sg_l[s] > 0.0f) ? metal::exp(sg_m[s] - m_all) : 0.0f; l_all += sg_l[s] * sc[s]; }
        \\  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        \\  device bfloat* out_row = OUT + (size_t(r) * a.heads + qh) * D;
        \\  for (uint d = tid; d < D; d += tpg) {
        \\    float acc = 0.0f;
        \\    for (uint s = 0; s < nsg; ++s) acc = fma(sc[s], sg_out[s * 256u + d], acc);
        \\    out_row[d] = bfloat(acc * inv_l);
        \\  }
        \\}
        \\
    );
}

/// Parameterized grouped MoE BF16 projection kernel (multi-column + optional TG X staging + unroll).
pub fn emitMoeBf16(o: anytype, key: open.OpenKey, g: anytype) !void {
    const tg = @as(u32, g.sgs_per_tg) * 32;
    const tgem = g.tgemBytes(key);
    try o.print("// MYELIN_TG: {d}, 1, 1\n// MYELIN_COLS: {d}\n", .{ tg, g.cols_per_sg });
    if (tgem > 0) try o.print("// MYELIN_TGEM: {d}\n", .{tgem});
    try o.writeAll(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct MoeLinearArgs { uint n, k, bits, group, slot; ulong w_stride_elems, sb_stride_elems; };
        \\struct bf8 { bfloat4 a, b; };
        \\kernel void day0_moe_linear_bf16(
        \\    const device bfloat* X [[buffer(0)]],
        \\    const device bfloat* W [[buffer(1)]],
        \\    const device uint* IDS [[buffer(2)]],
        \\    device bfloat* Y [[buffer(3)]],
        \\    constant MoeLinearArgs& a [[buffer(4)]],
        \\
    );
    if (tgem > 0) {
        try o.writeAll(
            \\    threadgroup bfloat* x_sh [[threadgroup(0)]],
            \\    uint tid [[thread_index_in_threadgroup]],
            \\    uint3 tpg_v [[threads_per_threadgroup]],
            \\
        );
    }
    try o.writeAll(
        \\    uint sg [[simdgroup_index_in_threadgroup]],
        \\    uint nsg [[simdgroups_per_threadgroup]],
        \\    uint lane [[thread_index_in_simdgroup]],
        \\    uint3 tgid [[threadgroup_position_in_grid]]) {
        \\
    );
    if (tgem > 0) {
        try o.print(
            \\  const uint tpg = tpg_v.x;
            \\  const bool use_sh = (a.k <= {d}u);
            \\  if (use_sh) {{
            \\    const uint vec_end = a.k & ~3u;
            \\    for (uint i = tid * 4u; i < vec_end; i += tpg * 4u) {{
            \\      *(threadgroup bfloat4*)(x_sh + i) = *(const device bfloat4*)(X + i);
            \\    }}
            \\    for (uint i = vec_end + tid; i < a.k; i += tpg) x_sh[i] = X[i];
            \\  }}
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
            \\
        , .{key.k});
    }
    try o.print(
        \\  const uint base_row = (tgid.x * nsg + sg) * {d}u;
        \\  if (base_row >= a.n) return;
        \\  const uint eid = IDS[a.slot];
        \\  const device bfloat* ew = W + size_t(eid) * size_t(a.w_stride_elems);
        \\
    , .{g.cols_per_sg});
    for (0..g.cols_per_sg) |c| {
        try o.print("  const device bfloat* w{d} = ew + size_t(min(base_row + {d}u, a.n - 1u)) * a.k;\n  float acc{d} = 0.0f;\n", .{ c, c, c });
    }
    if (tgem > 0) {
        try o.writeAll("  if (use_sh) {\n");
        try emitMoeDotLoop(o, g.cols_per_sg, g.unroll, "threadgroup", "x_sh");
        try o.writeAll("  } else {\n");
        try emitMoeDotLoop(o, g.cols_per_sg, g.unroll, "device", "X");
        try o.writeAll("  }\n");
    } else {
        try emitMoeDotLoop(o, g.cols_per_sg, g.unroll, "device", "X");
    }
    for (0..g.cols_per_sg) |c| {
        try o.print("  {{ const float sum = simd_sum(acc{d}); const uint r = base_row + {d}u; if (lane == 0u && r < a.n) Y[r] = bfloat(sum); }}\n", .{ c, c });
    }
    try o.writeAll("}\n");
}

fn emitMoeDotLoop(o: anytype, cols: u8, unroll: u8, x_as: []const u8, x_ptr: []const u8) !void {
    try o.writeAll("    if ((a.k & 7u) == 0u) {\n");
    if (unroll > 1) try o.print("      #pragma clang loop unroll_count({d})\n", .{unroll});
    try o.writeAll("      for (uint j = lane * 8u; j < a.k; j += 256u) {\n");
    try o.print("        const bf8 xv = *(const {s} bf8*)({s} + j);\n        const float4 xa = float4(xv.a), xb = float4(xv.b);\n", .{ x_as, x_ptr });
    for (0..cols) |c| {
        try o.print("        const bf8 wv{d} = *(const device bf8*)(w{d} + j);\n        acc{d} += dot(xa, float4(wv{d}.a)) + dot(xb, float4(wv{d}.b));\n", .{ c, c, c, c, c });
    }
    try o.writeAll("      }\n    } else {\n      for (uint j = lane; j < a.k; j += 32u) {\n");
    try o.print("        const float xv = float({s}[j]);\n", .{x_ptr});
    for (0..cols) |c| {
        try o.print("        acc{d} = fma(xv, float(w{d}[j]), acc{d});\n", .{ c, c, c });
    }
    try o.writeAll("      }\n    }\n");
}
