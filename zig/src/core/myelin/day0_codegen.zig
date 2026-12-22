//! Parameterized Day-0 Metal 4 synthesizer: 0-ULP multi-column, TGEM, and tile kernel codegen.
const std = @import("std");
const open = @import("open_kernels.zig");
const qops = @import("day0_codegen_ops.zig");
const hw = @import("day0_codegen_hw.zig");
const Allocator = std.mem.Allocator;

pub const resolveQuant = qops.resolveQuant;

/// Matrix-tile codegen mode: `.nax` (M5+ tensorUnits only), `.sgmm` (M1-M4 fallback), or `.auto`.
pub const TileMode = enum(u8) {
    auto = 0,
    nax = 1,
    sgmm = 2,
};

/// Compact, serializable schedule genome for autonomous Day-0 Metal kernel evolution.
pub const Day0Genome = struct {
    sgs_per_tg: u8 = 4, // 2, 4, 8 (threads = sgs_per_tg * 32; 4, 8, 16 for add_norm/silu_mul)
    cols_per_sg: u8 = 1, // 1, 2, 4 output columns per simdgroup (reuses X loads!)
    unroll: u8 = 1, // 1, 2, 4 K-loop unroll
    tg_x_cache: bool = false, // stage X vector in threadgroup memory when k <= 8192 & cols_per_sg > 1
    tile_m: u8 = 32, // for GEMM/QMM: 16, 32, 64 (or 4, 8 for QMM)
    tile_n: u8 = 64, // for GEMM/QMM: 32, 64, 128
    vec_load: u8 = 8, // 4 or 8 elements per lane per step (BF16), or 1/2 words per lane (Quant)
    tile_mode: TileMode = .auto, // .nax (M5+ matmul2d), .sgmm (M1-M4 simdgroup_float8x8), or .auto

    pub fn eql(a: Day0Genome, b: Day0Genome) bool {
        return std.meta.eql(a, b);
    }

    pub fn resolveTileMode(g: Day0Genome, has_tensor_units: bool) ?TileMode {
        return switch (g.tile_mode) {
            .nax => if (has_tensor_units) .nax else null,
            .sgmm => .sgmm,
            .auto => if (has_tensor_units) .nax else if (g.tile_m <= 32 and g.tile_n <= 64 and g.sgs_per_tg == 4) .sgmm else null,
        };
    }

    pub fn baseline(kind: open.OpenKind) Day0Genome {
        return switch (kind) {
            .day0_gemv, .day0_moe_bf16 => .{ .sgs_per_tg = 4, .cols_per_sg = 1, .unroll = 1, .tg_x_cache = false, .tile_m = 32, .tile_n = 64, .vec_load = 8 },
            .day0_gate_up => .{ .sgs_per_tg = 2, .cols_per_sg = 1, .unroll = 1, .tg_x_cache = false, .tile_m = 32, .tile_n = 64, .vec_load = 8 },
            .day0_qmv => .{ .sgs_per_tg = 4, .cols_per_sg = 1, .unroll = 1, .tg_x_cache = false, .tile_m = 32, .tile_n = 64, .vec_load = 1 },
            .day0_qmv_gate_up => .{ .sgs_per_tg = 2, .cols_per_sg = 1, .unroll = 1, .tg_x_cache = false, .tile_m = 32, .tile_n = 64, .vec_load = 1 },
            .day0_gemm, .day0_gemm_gate_up => .{ .sgs_per_tg = 4, .cols_per_sg = 1, .unroll = 1, .tg_x_cache = false, .tile_m = 32, .tile_n = 64, .vec_load = 8 },
            .day0_gqa_prefill => .{ .sgs_per_tg = 4, .cols_per_sg = 1, .unroll = 1, .tg_x_cache = true, .tile_m = 1, .tile_n = 1, .vec_load = 4 },
            .day0_qmm => .{ .sgs_per_tg = 4, .cols_per_sg = 1, .unroll = 1, .tg_x_cache = false, .tile_m = 4, .tile_n = 1, .vec_load = 1 },
            .day0_add_norm => .{ .sgs_per_tg = 8, .cols_per_sg = 1, .unroll = 1, .tg_x_cache = false, .tile_m = 32, .tile_n = 64, .vec_load = 4 },
            .day0_silu_mul => .{ .sgs_per_tg = 8, .cols_per_sg = 1, .unroll = 1, .tg_x_cache = false, .tile_m = 32, .tile_n = 64, .vec_load = 1 },
            else => .{},
        };
    }

    /// Required dynamic threadgroup memory bytes (16-byte aligned) for staging X, or 0.
    pub fn tgemBytes(g: Day0Genome, key: open.OpenKey) u32 {
        if (!g.tg_x_cache or key.k == 0 or key.k > 8192) return 0;
        return std.mem.alignForward(u32, key.k * 2, 16);
    }

    pub fn isValid(g: Day0Genome, key: open.OpenKey, has_tensor_units: bool) bool {
        if (!key.kind.isDay0()) return false;
        switch (key.kind) {
            .day0_gemv, .day0_gate_up, .day0_moe_bf16 => {
                if (g.sgs_per_tg != 2 and g.sgs_per_tg != 4 and g.sgs_per_tg != 8) return false;
                if (g.cols_per_sg != 1 and g.cols_per_sg != 2 and g.cols_per_sg != 4) return false;
                if (g.unroll != 1 and g.unroll != 2 and g.unroll != 4) return false;
                if (g.vec_load != 4 and g.vec_load != 8) return false;
                if (g.tg_x_cache) {
                    if (key.k == 0 or key.k > 8192 or (key.k % 8) != 0) return false;
                    if (g.tgemBytes(key) > 32768) return false;
                }
                return key.k >= 8 and key.n >= 1;
            },
            .day0_qmv, .day0_qmv_gate_up => {
                const q = resolveQuant(key) orelse return false;
                if (key.k == 0 or key.k % q.group != 0 or (@as(usize, key.k) * q.bits) % 32 != 0) return false;
                if (g.sgs_per_tg != 2 and g.sgs_per_tg != 4 and g.sgs_per_tg != 8) return false;
                if (g.cols_per_sg != 1 and g.cols_per_sg != 2 and g.cols_per_sg != 4) return false;
                if (g.unroll != 1 and g.unroll != 2 and g.unroll != 4) return false;
                if (g.vec_load != 1 and g.vec_load != 2) return false;
                if (g.tg_x_cache) {
                    if (key.k > 8192 or (key.k % 8) != 0) return false;
                    if (g.tgemBytes(key) > 32768) return false;
                }
                return key.n >= 1;
            },
            .day0_gemm, .day0_gemm_gate_up => {
                const mode = g.resolveTileMode(has_tensor_units) orelse return false;
                if (mode == .nax) {
                    if (!has_tensor_units) return false;
                    if (g.sgs_per_tg != 4 and g.sgs_per_tg != 8) return false;
                    const valid_tile = (g.tile_m == 32 and g.tile_n == 64) or
                        (g.tile_m == 64 and g.tile_n == 64) or
                        (g.tile_m == 32 and g.tile_n == 128) or
                        (g.tile_m == 64 and g.tile_n == 128);
                    if (!valid_tile) return false;
                    return key.k >= 16 and key.n >= 16;
                }
                if (g.sgs_per_tg != 4) return false;
                if (g.unroll != 1 and g.unroll != 2) return false;
                const valid_sgmm = (g.tile_m == 16 and g.tile_n == 32) or
                    (g.tile_m == 32 and g.tile_n == 32) or
                    (g.tile_m == 32 and g.tile_n == 64);
                if (!valid_sgmm) return false;
                return key.k >= 16 and key.n >= 16;
            },
            .day0_gqa_prefill => {
                if (g.sgs_per_tg != 2 and g.sgs_per_tg != 4 and g.sgs_per_tg != 8) return false;
                if (g.unroll != 1 and g.unroll != 2) return false;
                return key.k >= 32 and key.k <= 256 and key.n >= 1;
            },
            .day0_qmm => {
                const q = resolveQuant(key) orelse return false;
                if (key.k == 0 or key.k % q.group != 0 or (@as(usize, key.k) * q.bits) % 32 != 0) return false;
                if (g.sgs_per_tg != 2 and g.sgs_per_tg != 4 and g.sgs_per_tg != 8) return false;
                if (g.cols_per_sg != 1 and g.cols_per_sg != 2) return false;
                if (g.tile_m != 4 and g.tile_m != 8) return false;
                if (g.unroll != 1 and g.unroll != 2 and g.unroll != 4) return false;
                return key.n >= 1;
            },
            .day0_add_norm => {
                // Keep 8-simdgroup (256-thread) vectorization matching baseline so reduction stays bit-exact.
                if (g.sgs_per_tg != 8) return false;
                const want_vec: u8 = if ((key.k & 3) == 0) 4 else 1;
                if (g.vec_load != want_vec) return false;
                if (g.unroll != 1 and g.unroll != 2) return false;
                return key.k >= 32;
            },
            .day0_silu_mul => {
                if (g.sgs_per_tg != 4 and g.sgs_per_tg != 8 and g.sgs_per_tg != 16) return false;
                return key.k >= 32;
            },
            else => return false,
        }
    }

    pub fn formatDna(g: Day0Genome, kind: open.OpenKind, buf: []u8) []const u8 {
        return switch (kind) {
            .day0_gemv => std.fmt.bufPrint(buf, "SG{d}·C{d}·U{d}·V{d}{s}", .{
                g.sgs_per_tg, g.cols_per_sg, g.unroll, g.vec_load,
                if (g.tg_x_cache) "·SHX" else "",
            }) catch "day0_gemv",
            .day0_gate_up => std.fmt.bufPrint(buf, "GU·SG{d}·C{d}·U{d}·V{d}{s}", .{
                g.sgs_per_tg, g.cols_per_sg, g.unroll, g.vec_load,
                if (g.tg_x_cache) "·SHX" else "",
            }) catch "day0_gu",
            .day0_qmv => std.fmt.bufPrint(buf, "QSG{d}·C{d}·U{d}·V{d}{s}", .{
                g.sgs_per_tg, g.cols_per_sg, g.unroll, g.vec_load,
                if (g.tg_x_cache) "·SHX" else "",
            }) catch "day0_qmv",
            .day0_qmv_gate_up => std.fmt.bufPrint(buf, "QGU·SG{d}·C{d}·U{d}·V{d}{s}", .{
                g.sgs_per_tg, g.cols_per_sg, g.unroll, g.vec_load,
                if (g.tg_x_cache) "·SHX" else "",
            }) catch "day0_qgu",
            .day0_gemm => std.fmt.bufPrint(buf, "{s}M{d}x{d}·SG{d}", .{
                if (g.tile_mode == .sgmm) "SGMM·" else if (g.tile_mode == .nax) "NAX·" else "",
                g.tile_m,
                g.tile_n,
                g.sgs_per_tg,
            }) catch "day0_gemm",
            .day0_gemm_gate_up => std.fmt.bufPrint(buf, "{s}GUM{d}x{d}·SG{d}", .{
                if (g.tile_mode == .sgmm) "SGMM·" else "NAX·",
                g.tile_m,
                g.tile_n,
                g.sgs_per_tg,
            }) catch "day0_gemm_gu",
            .day0_gqa_prefill => std.fmt.bufPrint(buf, "ATTNP·SG{d}·U{d}", .{
                g.sgs_per_tg, g.unroll,
            }) catch "day0_attnp",
            .day0_moe_bf16 => std.fmt.bufPrint(buf, "MOE·SG{d}·C{d}·U{d}{s}", .{
                g.sgs_per_tg, g.cols_per_sg, g.unroll,
                if (g.tg_x_cache) "·SHX" else "",
            }) catch "day0_moe",
            .day0_qmm => std.fmt.bufPrint(buf, "QM{d}·SG{d}·C{d}·U{d}", .{
                g.tile_m, g.sgs_per_tg, g.cols_per_sg, g.unroll,
            }) catch "day0_qmm",
            .day0_add_norm => std.fmt.bufPrint(buf, "NORM·TG{d}·V{d}{s}", .{
                @as(u32, g.sgs_per_tg) * 32, g.vec_load,
                if (g.unroll > 1) "·U2" else "",
            }) catch "day0_norm",
            .day0_silu_mul => std.fmt.bufPrint(buf, "SILU·TG{d}", .{
                @as(u32, g.sgs_per_tg) * 32,
            }) catch "day0_silu",
            else => "day0",
        };
    }
};

/// Synthesizes a valid, launch-annotated Day-0 Metal kernel matching exact Day-0 ABI and buffer bindings.
pub fn emit(a: Allocator, key: open.OpenKey, g: Day0Genome, has_tensor_units: bool) ![]u8 {
    if (!g.isValid(key, has_tensor_units)) return error.InvalidDay0Genome;
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;

    switch (key.kind) {
        .day0_gemv => try emitGemv(o, key, g),
        .day0_gate_up => try emitGateUp(o, key, g),
        .day0_qmv => try qops.emitQmv(o, key, g),
        .day0_qmv_gate_up => try qops.emitQmvGateUp(o, key, g),
        .day0_gemm => {
            const mode = g.resolveTileMode(has_tensor_units) orelse return error.InvalidDay0Genome;
            if (mode == .nax) try hw.emitGemmNax(o, g) else try hw.emitGemmSgmm(o, g);
        },
        .day0_gemm_gate_up => {
            const mode = g.resolveTileMode(has_tensor_units) orelse return error.InvalidDay0Genome;
            if (mode == .nax) try hw.emitGemmGateUpNax(o, g) else try hw.emitGemmGateUpSgmm(o, g);
        },
        .day0_gqa_prefill => try hw.emitGqaPrefill(o, g),
        .day0_moe_bf16 => try hw.emitMoeBf16(o, key, g),
        .day0_qmm => try qops.emitQmm(o, key, g),
        .day0_add_norm => try emitAddNorm(o, g),
        .day0_silu_mul => try emitSiluMul(o, g),
        else => return error.InvalidDay0Genome,
    }
    return try w.toOwnedSlice();
}

fn emitGemv(o: anytype, key: open.OpenKey, g: Day0Genome) !void {
    const tg = @as(u32, g.sgs_per_tg) * 32;
    const tgem = g.tgemBytes(key);
    try o.print("// MYELIN_TG: {d}, 1, 1\n// MYELIN_COLS: {d}\n", .{ tg, g.cols_per_sg });
    if (tgem > 0) try o.print("// MYELIN_TGEM: {d}\n", .{tgem});
    try o.writeAll(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct GemvArgs { uint n, k, has_bias; };
        \\struct bf8 { bfloat4 a, b; };
        \\kernel void day0_gemv_bf16(
        \\    const device bfloat* X [[buffer(0)]],
        \\    const device bfloat* W [[buffer(1)]],
        \\    const device bfloat* B [[buffer(2)]],
        \\    device bfloat* Y [[buffer(3)]],
        \\    constant GemvArgs& a [[buffer(4)]],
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
            \\  const uint k_sh = min(a.k, {d}u);
            \\  for (uint i = tid * 4u; i + 4u <= k_sh; i += tpg * 4u) {{
            \\    *(threadgroup bfloat4*)(x_sh + i) = *(const device bfloat4*)(X + i);
            \\  }}
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
            \\
        , .{key.k});
    }
    try o.print(
        \\  const uint base_row = (tgid.x * nsg + sg) * {d}u;
        \\  if (base_row >= a.n) return;
        \\
    , .{g.cols_per_sg});
    for (0..g.cols_per_sg) |c| {
        try o.print("  const device bfloat* w{d} = W + size_t(min(base_row + {d}u, a.n - 1u)) * a.k;\n", .{ c, c });
        try o.print("  float acc{d} = 0.0f;\n", .{c});
    }
    const x_as = if (tgem > 0) "threadgroup" else "device";
    const x_ptr = if (tgem > 0) "x_sh" else "X";
    try o.writeAll("  if ((a.k & 7u) == 0u) {\n");
    try o.writeAll("    uint j = lane * 8u;\n");
    if (g.unroll > 1) {
        try o.print("    for (; j + {d}u < a.k; j += {d}u) {{\n", .{ @as(u32, 256) * (g.unroll - 1), @as(u32, 256) * g.unroll });
        for (0..g.unroll) |u| {
            try emitBf16GemvStep(o, x_as, x_ptr, g.cols_per_sg, g.vec_load, @as(u32, @intCast(u)) * 256, false);
        }
        try o.writeAll("    }\n");
    }
    try o.writeAll("    for (; j < a.k; j += 256u) {\n");
    try emitBf16GemvStep(o, x_as, x_ptr, g.cols_per_sg, g.vec_load, 0, false);
    try o.writeAll("    }\n  } else {\n    const uint k4 = a.k & ~3u;\n    for (uint j = lane * 4u; j < k4; j += 128u) {\n");
    try o.print("      const float4 xv = float4(*(const {s} bfloat4*)({s} + j));\n", .{ x_as, x_ptr });
    for (0..g.cols_per_sg) |c| {
        try o.print("      acc{d} += dot(xv, float4(*(const device bfloat4*)(w{d} + j)));\n", .{ c, c });
    }
    try o.writeAll("    }\n    for (uint j = k4 + lane; j < a.k; j += 32u) {\n");
    try o.print("      const float xv = float({s}[j]);\n", .{x_ptr});
    for (0..g.cols_per_sg) |c| {
        try o.print("      acc{d} = fma(xv, float(w{d}[j]), acc{d});\n", .{ c, c, c });
    }
    try o.writeAll("    }\n  }\n");
    for (0..g.cols_per_sg) |c| {
        try o.print(
            \\  {{
            \\    float sum = simd_sum(acc{d});
            \\    const uint r = base_row + {d}u;
            \\    if (lane == 0u && r < a.n) {{
            \\      if (a.has_bias) sum += float(B[r]);
            \\      Y[r] = bfloat(sum);
            \\    }}
            \\  }}
            \\
        , .{ c, c });
    }
    try o.writeAll("}\n");
}

fn emitGateUp(o: anytype, key: open.OpenKey, g: Day0Genome) !void {
    const tg = @as(u32, g.sgs_per_tg) * 32;
    const tgem = g.tgemBytes(key);
    try o.print("// MYELIN_TG: {d}, 1, 1\n// MYELIN_COLS: {d}\n", .{ tg, g.cols_per_sg });
    if (tgem > 0) try o.print("// MYELIN_TGEM: {d}\n", .{tgem});
    try o.writeAll(
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct GemvArgs { uint n, k, has_bias; };
        \\struct bf8 { bfloat4 a, b; };
        \\kernel void day0_fused_gate_up_silu(
        \\    const device bfloat* X [[buffer(0)]],
        \\    const device bfloat* WG [[buffer(1)]],
        \\    const device bfloat* WU [[buffer(2)]],
        \\    device bfloat* OUT [[buffer(3)]],
        \\    constant GemvArgs& a [[buffer(4)]],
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
            \\  const uint k_sh = min(a.k, {d}u);
            \\  for (uint i = tid * 4u; i + 4u <= k_sh; i += tpg * 4u) {{
            \\    *(threadgroup bfloat4*)(x_sh + i) = *(const device bfloat4*)(X + i);
            \\  }}
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
            \\
        , .{key.k});
    }
    try o.print(
        \\  const uint base_row = (tgid.x * nsg + sg) * {d}u;
        \\  if (base_row >= a.n) return;
        \\
    , .{g.cols_per_sg});
    for (0..g.cols_per_sg) |c| {
        try o.print("  const size_t off{d} = size_t(min(base_row + {d}u, a.n - 1u)) * a.k;\n", .{ c, c });
        try o.print("  const device bfloat* wg{d} = WG + off{d};\n  const device bfloat* wu{d} = WU + off{d};\n", .{ c, c, c, c });
        try o.print("  float ag{d} = 0.0f, au{d} = 0.0f;\n", .{ c, c });
    }
    const x_as = if (tgem > 0) "threadgroup" else "device";
    const x_ptr = if (tgem > 0) "x_sh" else "X";
    try o.writeAll("  if ((a.k & 7u) == 0u) {\n    uint j = lane * 8u;\n");
    if (g.unroll > 1) {
        try o.print("    for (; j + {d}u < a.k; j += {d}u) {{\n", .{ @as(u32, 256) * (g.unroll - 1), @as(u32, 256) * g.unroll });
        for (0..g.unroll) |u| {
            try emitBf16GemvStep(o, x_as, x_ptr, g.cols_per_sg, g.vec_load, @as(u32, @intCast(u)) * 256, true);
        }
        try o.writeAll("    }\n");
    }
    try o.writeAll("    for (; j < a.k; j += 256u) {\n");
    try emitBf16GemvStep(o, x_as, x_ptr, g.cols_per_sg, g.vec_load, 0, true);
    try o.writeAll("    }\n  } else {\n    const uint k4 = a.k & ~3u;\n    for (uint j = lane * 4u; j < k4; j += 128u) {\n");
    try o.print("      const float4 xv = float4(*(const {s} bfloat4*)({s} + j));\n", .{ x_as, x_ptr });
    for (0..g.cols_per_sg) |c| {
        try o.print("      ag{d} += dot(xv, float4(*(const device bfloat4*)(wg{d} + j)));\n", .{ c, c });
        try o.print("      au{d} += dot(xv, float4(*(const device bfloat4*)(wu{d} + j)));\n", .{ c, c });
    }
    try o.writeAll("    }\n    for (uint j = k4 + lane; j < a.k; j += 32u) {\n");
    try o.print("      const float xv = float({s}[j]);\n", .{x_ptr});
    for (0..g.cols_per_sg) |c| {
        try o.print("      ag{d} = fma(xv, float(wg{d}[j]), ag{d});\n", .{ c, c, c });
        try o.print("      au{d} = fma(xv, float(wu{d}[j]), au{d});\n", .{ c, c, c });
    }
    try o.writeAll("    }\n  }\n");
    for (0..g.cols_per_sg) |c| {
        try o.print(
            \\  {{
            \\    const float sg_g = float(bfloat(simd_sum(ag{d})));
            \\    const float sg_u = float(bfloat(simd_sum(au{d})));
            \\    const uint r = base_row + {d}u;
            \\    if (lane == 0u && r < a.n) OUT[r] = bfloat((sg_g / (1.0f + metal::exp(-sg_g))) * sg_u);
            \\  }}
            \\
        , .{ c, c, c });
    }
    try o.writeAll("}\n");
}

fn emitBf16GemvStep(o: anytype, x_as: []const u8, x_ptr: []const u8, cols: u8, vec_load: u8, j_off: u32, is_gate_up: bool) !void {
    try o.print("      {{ const uint ju = j + {d}u;\n", .{j_off});
    if (vec_load == 8) {
        try o.print("        const bf8 xv = *(const {s} bf8*)({s} + ju);\n        const float4 xa = float4(xv.a), xb = float4(xv.b);\n", .{ x_as, x_ptr });
    } else {
        try o.print("        const float4 xa = float4(*(const {s} bfloat4*)({s} + ju));\n        const float4 xb = float4(*(const {s} bfloat4*)({s} + ju + 4u));\n", .{ x_as, x_ptr, x_as, x_ptr });
    }
    for (0..cols) |c| {
        if (is_gate_up) {
            if (vec_load == 8) {
                try o.print("        const bf8 g8_{d} = *(const device bf8*)(wg{d} + ju);\n        const bf8 u8_{d} = *(const device bf8*)(wu{d} + ju);\n", .{ c, c, c, c });
                try o.print("        ag{d} += dot(xa, float4(g8_{d}.a)) + dot(xb, float4(g8_{d}.b));\n", .{ c, c, c });
                try o.print("        au{d} += dot(xa, float4(u8_{d}.a)) + dot(xb, float4(u8_{d}.b));\n", .{ c, c, c });
            } else {
                try o.print("        ag{d} += dot(xa, float4(*(const device bfloat4*)(wg{d} + ju))) + dot(xb, float4(*(const device bfloat4*)(wg{d} + ju + 4u)));\n", .{ c, c, c });
                try o.print("        au{d} += dot(xa, float4(*(const device bfloat4*)(wu{d} + ju))) + dot(xb, float4(*(const device bfloat4*)(wu{d} + ju + 4u)));\n", .{ c, c, c });
            }
        } else {
            if (vec_load == 8) {
                try o.print("        const bf8 wv_{d} = *(const device bf8*)(w{d} + ju);\n", .{ c, c });
                try o.print("        acc{d} += dot(xa, float4(wv_{d}.a)) + dot(xb, float4(wv_{d}.b));\n", .{ c, c, c });
            } else {
                try o.print("        acc{d} += dot(xa, float4(*(const device bfloat4*)(w{d} + ju))) + dot(xb, float4(*(const device bfloat4*)(w{d} + ju + 4u)));\n", .{ c, c, c });
            }
        }
    }
    try o.writeAll("      }\n");
}

fn emitAddNorm(o: anytype, g: Day0Genome) !void {
    const tg = @as(u32, g.sgs_per_tg) * 32;
    try o.print(
        \\// MYELIN_TG: {d}, 1, 1
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\struct NormArgs {{ uint hidden, rows; float eps; }};
        \\kernel void day0_fused_add_norm(
        \\    const device bfloat* H [[buffer(0)]],
        \\    const device bfloat* R [[buffer(1)]],
        \\    const device bfloat* W [[buffer(2)]],
        \\    device bfloat* HO [[buffer(3)]],
        \\    device bfloat* XO [[buffer(4)]],
        \\    constant NormArgs& a [[buffer(5)]],
        \\    uint tid [[thread_index_in_threadgroup]],
        \\    uint3 tpg_v [[threads_per_threadgroup]],
        \\    uint sg [[simdgroup_index_in_threadgroup]],
        \\    uint lane [[thread_index_in_simdgroup]],
        \\    uint nsg [[simdgroups_per_threadgroup]],
        \\    uint3 tgid [[threadgroup_position_in_grid]]) {{
        \\  threadgroup float red[32];
        \\  const uint tpg = tpg_v.x;
        \\  const uint base = tgid.y * a.hidden;
        \\  float ss = 0.0f;
        \\
    , .{tg});
    if (g.vec_load == 4) {
        try o.writeAll(
            \\  float4 hreg4[8];
            \\  if ((a.hidden & 3u) == 0u) {
            \\    uint c = 0;
            \\    for (uint i = tid * 4u; i < a.hidden; i += tpg * 4u, ++c) {
            \\      const bfloat4 hv = *(const device bfloat4*)(H + base + i);
            \\      const bfloat4 rv = *(const device bfloat4*)(R + base + i);
            \\      const bfloat4 hb = bfloat4(float4(hv) + float4(rv));
            \\      *(device bfloat4*)(HO + base + i) = hb;
            \\      const float4 hf = float4(hb);
            \\      if (c < 8u) hreg4[c] = hf;
            \\      ss = fma(hf.x, hf.x, ss);
            \\      ss = fma(hf.y, hf.y, ss);
            \\      ss = fma(hf.z, hf.z, ss);
            \\      ss = fma(hf.w, hf.w, ss);
            \\    }
            \\    ss = simd_sum(ss);
            \\    if (lane == 0u) red[sg] = ss;
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    float total = 0.0f;
            \\    for (uint s = 0; s < nsg; ++s) total += red[s];
            \\    const float inv = metal::rsqrt(total / float(a.hidden) + a.eps);
            \\    c = 0;
            \\    for (uint i = tid * 4u; i < a.hidden; i += tpg * 4u, ++c) {
            \\      const float4 hf = (c < 8u) ? hreg4[c] : float4(*(const device bfloat4*)(HO + base + i));
            \\      const float4 wf = float4(*(const device bfloat4*)(W + i));
            \\      *(device bfloat4*)(XO + base + i) = bfloat4(wf * (hf * inv));
            \\    }
            \\    return;
            \\  }
            \\
        );
    }
    try o.writeAll(
        \\  float hreg[32];
        \\  uint c = 0;
        \\
    );
    if (g.unroll > 1) try o.writeAll("  #pragma clang loop unroll_count(2)\n");
    try o.writeAll(
        \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
        \\    const bfloat h = bfloat(float(H[base + i]) + float(R[base + i]));
        \\    HO[base + i] = h;
        \\    const float hf = float(h);
        \\    if (c < 32u) hreg[c] = hf;
        \\    ss = fma(hf, hf, ss);
        \\  }
        \\  ss = simd_sum(ss);
        \\  if (lane == 0u) red[sg] = ss;
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  float total = 0.0f;
        \\  for (uint s = 0; s < nsg; ++s) total += red[s];
        \\  const float inv = metal::rsqrt(total / float(a.hidden) + a.eps);
        \\  c = 0;
        \\
    );
    if (g.unroll > 1) try o.writeAll("  #pragma clang loop unroll_count(2)\n");
    try o.writeAll(
        \\  for (uint i = tid; i < a.hidden; i += tpg, ++c) {
        \\    const float hf = (c < 32u) ? hreg[c] : float(HO[base + i]);
        \\    XO[base + i] = bfloat(float(W[i]) * (hf * inv));
        \\  }
        \\}
        \\
    );
}

fn emitSiluMul(o: anytype, g: Day0Genome) !void {
    const tg = @as(u32, g.sgs_per_tg) * 32;
    try o.print(
        \\// MYELIN_TG: {d}, 1, 1
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void day0_silu_mul(
        \\    const device bfloat* G [[buffer(0)]],
        \\    const device bfloat* U [[buffer(1)]],
        \\    device bfloat* OUT [[buffer(2)]],
        \\    constant uint& N [[buffer(3)]],
        \\    uint gid [[thread_position_in_grid]]) {{
        \\  if (gid >= N) return;
        \\  const float gf = float(G[gid]);
        \\  OUT[gid] = bfloat((gf / (1.0f + metal::exp(-gf))) * float(U[gid]));
        \\}}
        \\
    , .{tg});
}
