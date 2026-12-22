//! Batched M>1 prefill kernels for Day-0: Metal 4 matmul2d (M5+) and simdgroup_float8x8 GEMM (M1-M4).
const std = @import("std");
const mtl = @import("metal");
const sgmm = @import("day0_prefill_kernels_sgmm.zig");

pub const gemm_source_sgmm = sgmm.gemm_source_sgmm;
pub const all_prefill_source_sgmm = sgmm.all_prefill_source_sgmm;

pub const max_prefill_chunk: u32 = 128;

pub const GemmArgs = extern struct { m: u32, n: u32, k: u32, has_bias: u32 };
pub const EmbedRowsArgs = extern struct { m: u32, hidden: u32 };
pub const RopePrefillTblArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    start_pos: u32,
    m: u32,
    max_seq: u32,
    mscale: f32,
    no_rope: u32,
};
pub const AttnPrefillArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    m: u32,
    max_seq: u32,
    scale: f32,
    window: u32,
    softcap: f32,
};

pub const PrefillKernels = struct {
    lib: mtl.Library,
    embed_rows: mtl.Pipeline,
    add_rows: mtl.Pipeline,
    gemm_base: mtl.Pipeline,
    gemm_turbo: mtl.Pipeline,
    gemm_gate_up_silu: mtl.Pipeline,
    rope_kv_rows_tbl: mtl.Pipeline,
    gqa_prefill: mtl.Pipeline,
    use_tensor_units: bool,

    pub fn init(device: mtl.Device) !PrefillKernels {
        if (device.tensorUnits()) {
            if (initWithSource(device, all_prefill_source_m4, true)) |pk| return pk else |_| {}
        }
        return initWithSource(device, all_prefill_source_sgmm, false);
    }

    fn initWithSource(device: mtl.Device, src: []const u8, use_tu: bool) !PrefillKernels {
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const names = [_][:0]const u8{
            "day0_embed_rows",
            "day0_add_rows",
            "day0_gemm_bf16_base",
            "day0_gemm_bf16",
            "day0_gemm_gate_up_silu",
            "day0_rope_kv_rows_tbl",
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
            .rope_kv_rows_tbl = pipes[5],
            .gqa_prefill = pipes[6],
            .use_tensor_units = use_tu,
        };
    }

    pub fn activeGemmSource(k: *const PrefillKernels) []const u8 {
        return if (k.use_tensor_units) gemm_source else gemm_source_sgmm;
    }

    pub fn activeGemmGateUpSource(k: *const PrefillKernels) []const u8 {
        return if (k.use_tensor_units) all_prefill_source_m4 else all_prefill_source_sgmm;
    }

    pub fn activeGqaPrefillSource(_: *const PrefillKernels) []const u8 {
        return all_prefill_source_sgmm;
    }

    pub fn deinit(k: *PrefillKernels) void {
        inline for (.{ k.embed_rows, k.add_rows, k.gemm_base, k.gemm_turbo, k.gemm_gate_up_silu, k.rope_kv_rows_tbl, k.gqa_prefill }) |p| p.deinit();
        k.lib.deinit();
    }
};

/// Standalone editable source for OpenKind.day0_gemm (M5+ cooperative 4-simdgroup 32x64 Metal 4 Tensor-Core GEMM).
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

pub const all_prefill_source_m4 =
    \\#include <metal_stdlib>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
++ "\n" ++ sgmm.shared_prefill_kernels ++ "\n" ++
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
;
