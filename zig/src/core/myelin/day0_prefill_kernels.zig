//! Batched M>1 Metal 4 Tensor-Core (mpp::tensor_ops::matmul2d) prefill kernels for Day-0 Universal Block Graph.
const std = @import("std");
const mtl = @import("metal");

pub const max_prefill_chunk: u32 = 128;

pub const GemmArgs = extern struct { m: u32, n: u32, k: u32, has_bias: u32 };
pub const EmbedRowsArgs = extern struct { m: u32, hidden: u32 };
pub const RopePrefillArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    m: u32,
    max_seq: u32,
    theta: f32,
    rope_factor: f32,
    low_freq: f32,
    high_freq: f32,
    orig_max_pos: f32,
};
pub const AttnPrefillArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    m: u32,
    max_seq: u32,
    scale: f32,
};

pub const PrefillKernels = struct {
    lib: mtl.Library,
    embed_rows: mtl.Pipeline,
    add_rows: mtl.Pipeline,
    gemm_base: mtl.Pipeline,
    gemm_turbo: mtl.Pipeline,
    gemm_gate_up_silu: mtl.Pipeline,
    rope_kv_rows: mtl.Pipeline,
    gqa_prefill: mtl.Pipeline,

    pub fn init(device: mtl.Device) !PrefillKernels {
        const lib = try mtl.Library.fromSource(device, all_prefill_source, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const names = [_][:0]const u8{
            "day0_embed_rows",
            "day0_add_rows",
            "day0_gemm_bf16_base",
            "day0_gemm_bf16",
            "day0_gemm_gate_up_silu",
            "day0_rope_kv_rows",
            "day0_gqa_prefill",
        };
        var pipes: [names.len]mtl.Pipeline = undefined;
        var built: usize = 0;
        errdefer for (pipes[0..built]) |p| p.deinit();
        inline for (names, 0..) |nm, i| {
            pipes[i] = try mtl.Pipeline.init(device, lib, nm, false);
            built += 1;
        }
        return .{
            .lib = lib,
            .embed_rows = pipes[0],
            .add_rows = pipes[1],
            .gemm_base = pipes[2],
            .gemm_turbo = pipes[3],
            .gemm_gate_up_silu = pipes[4],
            .rope_kv_rows = pipes[5],
            .gqa_prefill = pipes[6],
        };
    }

    pub fn deinit(k: *PrefillKernels) void {
        inline for (.{ k.embed_rows, k.add_rows, k.gemm_base, k.gemm_turbo, k.gemm_gate_up_silu, k.rope_kv_rows, k.gqa_prefill }) |p| p.deinit();
        k.lib.deinit();
    }
};

/// Standalone editable source for OpenKind.day0_gemm (cooperative 4-simdgroup 32x64 Metal 4 Tensor-Core GEMM).
pub const gemm_source =
    \\#include <metal_stdlib>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
    \\struct GemmArgs { uint m, n, k, has_bias; };
    \\kernel void day0_gemm_bf16(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    const device bfloat* B [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant GemmArgs& a [[buffer(4)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const int r0 = int(tgid.y) * 32;
    \\  const int c0 = int(tgid.x) * 64;
    \\  if (r0 >= int(a.m) || c0 >= int(a.n)) return;
    \\  constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroups<4>> op;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X, dextents<int32_t, 2>(int(a.k), int(a.m)));
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat*)W, dextents<int32_t, 2>(int(a.k), int(a.n)));
    \\  auto sa = tA.slice(0, r0);
    \\  auto sb = tB.slice(0, c0);
    \\  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sa)>, metal::remove_addrspace_t<decltype(sb)>, float>();
    \\  op.run(sa, sb, acc);
    \\  #pragma unroll
    \\  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    \\    if (acc.is_valid_element(i)) {
    \\      auto coord = acc.get_multidimensional_index(i);
    \\      const int col = c0 + int(coord[0]);
    \\      const int row = r0 + int(coord[1]);
    \\      if (row < int(a.m) && col < int(a.n)) {
    \\        float v = acc[i];
    \\        if (a.has_bias) v += float(B[col]);
    \\        Y[size_t(row) * a.n + col] = bfloat(v);
    \\      }
    \\    }
    \\  }
    \\}
;

pub const all_prefill_source =
    \\#include <metal_stdlib>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
    \\struct GemmArgs { uint m, n, k, has_bias; };
    \\struct EmbedRowsArgs { uint m, hidden; };
    \\struct RopePrefillArgs { uint heads, kv_heads, head_dim, start_pos, m, max_seq; float theta, rope_factor, low_freq, high_freq, orig_max_pos; };
    \\struct AttnPrefillArgs { uint heads, kv_heads, head_dim, start_pos, m, max_seq; float scale; };
    \\
    \\inline float day0_pf_inv_freq(uint d, uint half_d, float theta, float factor, float low_f, float high_f, float orig_max) {
    \\  float inv = metal::pow(theta, -float(d) / float(half_d));
    \\  if (factor > 1.0f) {
    \\    const float wl = 6.2831853071795864769f / inv;
    \\    const float lo_wl = orig_max / low_f;
    \\    const float hi_wl = orig_max / high_f;
    \\    if (wl > lo_wl) {
    \\      inv /= factor;
    \\    } else if (wl > hi_wl) {
    \\      const float sm = (orig_max / wl - low_f) / (high_f - low_f);
    \\      inv = (1.0f - sm) * (inv / factor) + sm * inv;
    \\    }
    \\  }
    \\  return inv;
    \\}
    \\
    \\kernel void day0_embed_rows(
    \\    const device bfloat* E [[buffer(0)]],
    \\    const device uint* IDS [[buffer(1)]],
    \\    device bfloat* OUT [[buffer(2)]],
    \\    constant EmbedRowsArgs& a [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  if (gid.x >= a.hidden || gid.y >= a.m) return;
    \\  const uint tok = IDS[gid.y];
    \\  OUT[size_t(gid.y) * a.hidden + gid.x] = E[size_t(tok) * a.hidden + gid.x];
    \\}
    \\
    \\kernel void day0_add_rows(
    \\    const device bfloat* H [[buffer(0)]],
    \\    const device bfloat* R [[buffer(1)]],
    \\    device bfloat* HO [[buffer(2)]],
    \\    constant uint& total [[buffer(3)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\  if (gid < total) HO[gid] = bfloat(float(H[gid]) + float(R[gid]));
    \\}
    \\
    \\kernel void day0_gemm_bf16_base(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    const device bfloat* B [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant GemmArgs& a [[buffer(4)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const int r0 = int(tgid.y) * 16;
    \\  const int c0 = int(tgid.x) * 32;
    \\  if (r0 >= int(a.m) || c0 >= int(a.n)) return;
    \\  constexpr auto desc = matmul2d_descriptor(16, 32, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroup> op;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X, dextents<int32_t, 2>(int(a.k), int(a.m)));
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat*)W, dextents<int32_t, 2>(int(a.k), int(a.n)));
    \\  auto sa = tA.slice(0, r0);
    \\  auto sb = tB.slice(0, c0);
    \\  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sa)>, metal::remove_addrspace_t<decltype(sb)>, float>();
    \\  op.run(sa, sb, acc);
    \\  #pragma unroll
    \\  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    \\    if (acc.is_valid_element(i)) {
    \\      auto coord = acc.get_multidimensional_index(i);
    \\      const int col = c0 + int(coord[0]);
    \\      const int row = r0 + int(coord[1]);
    \\      if (row < int(a.m) && col < int(a.n)) {
    \\        float v = acc[i];
    \\        if (a.has_bias) v += float(B[col]);
    \\        Y[size_t(row) * a.n + col] = bfloat(v);
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\kernel void day0_gemm_bf16(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* W [[buffer(1)]],
    \\    const device bfloat* B [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant GemmArgs& a [[buffer(4)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const int r0 = int(tgid.y) * 32;
    \\  const int c0 = int(tgid.x) * 64;
    \\  if (r0 >= int(a.m) || c0 >= int(a.n)) return;
    \\  constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroups<4>> op;
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X, dextents<int32_t, 2>(int(a.k), int(a.m)));
    \\  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat*)W, dextents<int32_t, 2>(int(a.k), int(a.n)));
    \\  auto sa = tA.slice(0, r0);
    \\  auto sb = tB.slice(0, c0);
    \\  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(sa)>, metal::remove_addrspace_t<decltype(sb)>, float>();
    \\  op.run(sa, sb, acc);
    \\  #pragma unroll
    \\  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    \\    if (acc.is_valid_element(i)) {
    \\      auto coord = acc.get_multidimensional_index(i);
    \\      const int col = c0 + int(coord[0]);
    \\      const int row = r0 + int(coord[1]);
    \\      if (row < int(a.m) && col < int(a.n)) {
    \\        float v = acc[i];
    \\        if (a.has_bias) v += float(B[col]);
    \\        Y[size_t(row) * a.n + col] = bfloat(v);
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\kernel void day0_gemm_gate_up_silu(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device bfloat* WG [[buffer(1)]],
    \\    const device bfloat* WU [[buffer(2)]],
    \\    device bfloat* Y [[buffer(3)]],
    \\    constant GemmArgs& a [[buffer(4)]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const int r0 = int(tgid.y) * 32;
    \\  const int c0 = int(tgid.x) * 64;
    \\  if (r0 >= int(a.m) || c0 >= int(a.n)) return;
    \\  constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    \\  matmul2d<desc, execution_simdgroups<4>> op;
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
    \\  for (ushort i = 0; i < accG.get_capacity(); ++i) {
    \\    if (accG.is_valid_element(i)) {
    \\      auto coord = accG.get_multidimensional_index(i);
    \\      const int col = c0 + int(coord[0]);
    \\      const int row = r0 + int(coord[1]);
    \\      if (row < int(a.m) && col < int(a.n)) {
    \\        const float gf = float(bfloat(accG[i]));
    \\        const float uf = float(bfloat(accU[i]));
    \\        Y[size_t(row) * a.n + col] = bfloat((gf / (1.0f + metal::exp(-gf))) * uf);
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\kernel void day0_rope_kv_rows(
    \\    device bfloat* Q [[buffer(0)]],
    \\    const device bfloat* K [[buffer(1)]],
    \\    const device bfloat* V [[buffer(2)]],
    \\    device bfloat* K_CACHE [[buffer(3)]],
    \\    device bfloat* V_CACHE [[buffer(4)]],
    \\    constant RopePrefillArgs& a [[buffer(5)]],
    \\    uint3 gid [[thread_position_in_grid]]) {
    \\  const uint half_d = a.head_dim / 2;
    \\  const uint d = gid.x, h = gid.y, r = gid.z;
    \\  if (d >= half_d || h >= a.heads + a.kv_heads || r >= a.m) return;
    \\  const uint pos = a.start_pos + r;
    \\  const float angle = float(pos) * day0_pf_inv_freq(d, half_d, a.theta, a.rope_factor, a.low_freq, a.high_freq, a.orig_max_pos);
    \\  const float c = metal::cos(angle), s = metal::sin(angle);
    \\  if (h < a.heads) {
    \\    const size_t base = (size_t(r) * a.heads + h) * a.head_dim;
    \\    const float q0 = float(Q[base + d]), q1 = float(Q[base + d + half_d]);
    \\    Q[base + d] = bfloat(q0 * c - q1 * s);
    \\    Q[base + d + half_d] = bfloat(q1 * c + q0 * s);
    \\  } else {
    \\    const uint kh = h - a.heads;
    \\    const size_t kbase = (size_t(r) * a.kv_heads + kh) * a.head_dim;
    \\    const size_t dst = (size_t(kh) * a.max_seq + pos) * a.head_dim;
    \\    const float k0 = float(K[kbase + d]), k1 = float(K[kbase + d + half_d]);
    \\    K_CACHE[dst + d] = bfloat(k0 * c - k1 * s);
    \\    K_CACHE[dst + d + half_d] = bfloat(k1 * c + k0 * s);
    \\    V_CACHE[dst + d] = V[kbase + d];
    \\    V_CACHE[dst + d + half_d] = V[kbase + d + half_d];
    \\  }
    \\}
    \\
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
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint tpg = tpg_v.x;
    \\  const uint qh = tgid.x, r = tgid.y;
    \\  if (qh >= a.heads || r >= a.m) return;
    \\  const uint seq_len = a.start_pos + r + 1;
    \\  const uint kh = qh / (a.heads / a.kv_heads);
    \\  const uint D = a.head_dim;
    \\  const device bfloat* q = Q + (size_t(r) * a.heads + qh) * D;
    \\  const device bfloat* kc = K_CACHE + size_t(kh) * a.max_seq * D;
    \\  const device bfloat* vc = V_CACHE + size_t(kh) * a.max_seq * D;
    \\  threadgroup float smem[32];
    \\  threadgroup float q_sh[256];
    \\  for (uint d = tid; d < D; d += tpg) q_sh[d] = float(q[d]);
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float m_loc = -INFINITY;
    \\  for (uint t = tid; t < seq_len; t += tpg) {
    \\    const device bfloat* kt = kc + size_t(t) * D;
    \\    float dotp = 0.0f;
    \\    for (uint d = 0; d < D; ++d) dotp = fma(q_sh[d], float(kt[d]), dotp);
    \\    m_loc = max(m_loc, dotp * a.scale);
    \\  }
    \\  m_loc = simd_max(m_loc);
    \\  if (lane == 0) smem[sg] = m_loc;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float m_all = smem[0];
    \\  for (uint s = 1; s < nsg; ++s) m_all = max(m_all, smem[s]);
    \\  threadgroup float sg_out[4 * 256];
    \\  for (uint d = lane; d < D; d += 32) sg_out[sg * 256 + d] = 0.0f;
    \\  float l_loc = 0.0f;
    \\  for (uint t = sg; t < seq_len; t += nsg) {
    \\    const device bfloat* kt = kc + size_t(t) * D;
    \\    float dotp = 0.0f;
    \\    for (uint d = lane; d < D; d += 32) dotp = fma(q_sh[d], float(kt[d]), dotp);
    \\    const float w = metal::exp(simd_sum(dotp) * a.scale - m_all);
    \\    if (lane == 0) l_loc += w;
    \\    const device bfloat* vt = vc + size_t(t) * D;
    \\    for (uint d = lane; d < D; d += 32) sg_out[sg * 256 + d] = fma(w, float(vt[d]), sg_out[sg * 256 + d]);
    \\  }
    \\  if (lane == 0) smem[sg] = l_loc;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float l_all = 0.0f;
    \\  for (uint s = 0; s < nsg; ++s) l_all += smem[s];
    \\  const float inv_l = l_all > 0.0f ? (1.0f / l_all) : 0.0f;
    \\  device bfloat* out_row = OUT + (size_t(r) * a.heads + qh) * D;
    \\  for (uint d = tid; d < D; d += tpg) {
    \\    float acc = 0.0f;
    \\    for (uint s = 0; s < nsg; ++s) acc += sg_out[s * 256 + d];
    \\    out_row[d] = bfloat(acc * inv_l);
    \\  }
    \\}
;
