//! TFQ v6 wave32 MoE launches (quant/tfq6_moe.hip) over HIP's (expert, first, nrows) items plan (A16 and A8 groups).

const std = @import("std");
const core = @import("core");
const tfq6_fmt = core.tfq6_format;
const runtime = @import("../runtime.zig");
const launch = @import("../launch.zig");
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const Stream = @import("../stream.zig").Stream;
const util = @import("util.zig");

const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;

/// Threads per block for standard TFQ6 MoE launches (8 wave32s, 128 output rows per block).
pub const block: u32 = 256;
/// Threads per block for 2x8 wave-tiled fused WMMA launches (16 wave32s, 64 or 128 rows).
pub const block_wmma_fused: u32 = 512;
pub const tile_rows: u32 = 128;

/// Minimum batch rows that route A8 TFQ6 MoE to the INT8 WMMA kernel on gfx11/gfx12.
pub const wmma_min_rows: usize = 16;

pub const Fns = struct {
    moe_gu_a16: Function,
    moe_down_a16: Function,
    moe_gu_a8: Function,
    moe_down_a8: Function,
    moe_gu_a8_bm8: Function,
    moe_down_a8_bm8: Function,
    moe_gu_a8_wmma: Function,
    moe_down_a8_wmma: Function,
    moe_prep_gu_a8: Function,
    moe_gu_a8_wmma_fused: Function,
    moe_down_a8_wmma_fused: Function,
    has_wmma: bool = false,

    pub fn configureWmma(fns: *Fns, chip: @import("../caps.zig").Caps, enabled: bool) void {
        fns.has_wmma = enabled and (chip.matrix == .wmma11 or chip.matrix == .wmma12);
    }

    pub fn load(m: Module) Error!Fns {
        return .{
            .moe_gu_a16 = try m.function("tf_tfq6_moe_gu_a16"),
            .moe_down_a16 = try m.function("tf_tfq6_moe_down_a16"),
            .moe_gu_a8 = try m.function("tf_tfq6_moe_gu_a8"),
            .moe_down_a8 = try m.function("tf_tfq6_moe_down_a8"),
            .moe_gu_a8_bm8 = try m.function("tf_tfq6_moe_gu_a8_bm8"),
            .moe_down_a8_bm8 = try m.function("tf_tfq6_moe_down_a8_bm8"),
            .moe_gu_a8_wmma = try m.function("tf_tfq6_moe_gu_a8_wmma"),
            .moe_down_a8_wmma = try m.function("tf_tfq6_moe_down_a8_wmma"),
            .moe_prep_gu_a8 = try m.function("tf_tfq6_moe_prep_gu_a8"),
            .moe_gu_a8_wmma_fused = try m.function("tf_tfq6_moe_gu_a8_wmma_fused"),
            .moe_down_a8_wmma_fused = try m.function("tf_tfq6_moe_down_a8_wmma_fused"),
        };
    }
};

/// Device pointers, geometry, and per-group activation mode for one TFQ6 MoE layer (routed + optional shared expert).
pub const Layer = struct {
    words: u64,
    scales: u64,
    su_sv: u64,
    metas: u64,
    dims: u32,
    inter: u32,
    experts: u32,
    /// Mirrors CUDA `MoeLayer.prefers_a8`: false keeps BF16/FP32 inputs (A16); true quantizes activations to INT8 (A8).
    prefers_a8: bool = false,
};

/// Input/output element types encoded into the kernel's flags argument (0 = BF16, 1 = FP32).
pub const Flags = struct {
    in_f32: bool = false,
    out_f32: bool = false,

    pub fn bits(f: Flags) u32 {
        return @as(u32, @intFromBool(f.in_f32)) | (@as(u32, @intFromBool(f.out_f32)) << 1);
    }
};

/// Validates that every tensor in a TFQ6 MoE group agrees on `hasA8()` (matching CUDA `tfq6_flags.uniformMoe`).
pub fn uniformMoe(metas: []align(1) const tfq6_fmt.Tfp6TensorMeta) error{ InvalidTfq6Shard, Tfq6MixedA8Group }!bool {
    if (metas.len == 0) return error.InvalidTfq6Shard;
    const a8 = metas[0].hasA8();
    for (metas[1..]) |*m| {
        if (m.hasA8() != a8) return error.Tfq6MixedA8Group;
    }
    return a8;
}

/// Validates 128-aligned dims/inter, non-empty expert table and launch grid bounds.
pub fn fits(dims: u32, inter: u32, experts: u32, item_count: usize, x_div: u32) bool {
    if (dims == 0 or (dims & 127) != 0 or inter == 0 or (inter & 127) != 0) return false;
    if (experts == 0 or x_div == 0 or item_count == 0 or item_count > std.math.maxInt(u32) / 3) return false;
    return true;
}

/// Returns true when the fused pre-quantized 2x8 WMMA path should run for this layer and row count.
pub fn useWmmaFused(fns: Fns, layer: Layer, max_rows: usize) bool {
    return layer.prefers_a8 and fns.has_wmma and max_rows >= wmma_min_rows;
}

/// Aliased pre-quantized gate/up A8 scratch buffers carved inside a caller-owned `y` buffer before `down` writes it.
pub const FusedGuScratch = struct { g_a8: u64, u_a8: u64, g_xsc: u64, u_xsc: u64 };

/// Pre-quantized down-projection A8 scratch buffers written by `moeGuA8WmmaFused` and read by `moeDownA8WmmaFused`.
pub const FusedDownScratch = struct { a8: u64, xsc: u64, bytes: usize };

fn alignUp16(n: usize) ?usize {
    const added = std.math.add(usize, n, 15) catch return null;
    return added & ~@as(usize, 15);
}

/// Computes non-overlapping, 16-byte-aligned gate/up A8 slices inside `[base, base + cap_bytes)`.
pub fn fusedGuScratch(base: u64, cap_bytes: usize, pairs: usize, dims: usize) ?FusedGuScratch {
    if (base == 0 or (base & 15) != 0 or pairs == 0 or dims == 0 or (dims & 127) != 0) return null;
    const a8_bytes = std.math.mul(usize, pairs, dims) catch return null;
    const xsc_elems = std.math.mul(usize, pairs, dims >> 7) catch return null;
    const xsc_raw = std.math.mul(usize, xsc_elems, @sizeOf(f32)) catch return null;
    const xsc_bytes = alignUp16(xsc_raw) orelse return null;
    const off_u_a8 = a8_bytes;
    const off_g_xsc = std.math.add(usize, off_u_a8, a8_bytes) catch return null;
    const off_u_xsc = std.math.add(usize, off_g_xsc, xsc_bytes) catch return null;
    const total = std.math.add(usize, off_u_xsc, xsc_bytes) catch return null;
    if (total > cap_bytes) return null;
    _ = std.math.add(u64, base, total) catch return null;
    return .{
        .g_a8 = base,
        .u_a8 = base + off_u_a8,
        .g_xsc = base + off_g_xsc,
        .u_xsc = base + off_u_xsc,
    };
}

/// Byte size required for the fused down A8 + scale buffer for `(pairs, inter)`.
pub fn fusedDownScratchBytes(pairs: usize, inter: usize) ?usize {
    if (pairs == 0 or inter == 0 or (inter & 127) != 0) return null;
    const a8_bytes = std.math.mul(usize, pairs, inter) catch return null;
    const xsc_elems = std.math.mul(usize, pairs, inter >> 7) catch return null;
    const xsc_bytes = std.math.mul(usize, xsc_elems, @sizeOf(f32)) catch return null;
    return std.math.add(usize, a8_bytes, xsc_bytes) catch null;
}

/// Splits a 16-byte-aligned buffer of at least `fusedDownScratchBytes(pairs, inter)` bytes into `(a8, xsc)`.
pub fn fusedDownScratch(base: u64, pairs: usize, inter: usize) ?FusedDownScratch {
    if (base == 0 or (base & 15) != 0) return null;
    const bytes = fusedDownScratchBytes(pairs, inter) orelse return null;
    _ = std.math.add(u64, base, bytes) catch return null;
    const a8_bytes = std.math.mul(usize, pairs, inter) catch return null;
    return .{
        .a8 = base,
        .xsc = base + a8_bytes,
        .bytes = bytes,
    };
}

/// Selects the gate+up production kernel matching the group's `prefers_a8` checkpoint property.
pub fn selectGu(fns: Fns, layer: Layer) Function {
    return selectGuFor(fns, layer, 1);
}

/// Selects the gate+up kernel for `max_rows`: WMMA for A8 >=16 rows (gfx11/12), BM8 for >=5, BM4 for <=4.
pub fn selectGuFor(fns: Fns, layer: Layer, max_rows: usize) Function {
    if (!layer.prefers_a8) return fns.moe_gu_a16;
    if (fns.has_wmma and max_rows >= wmma_min_rows) return fns.moe_gu_a8_wmma;
    return if (max_rows >= 5) fns.moe_gu_a8_bm8 else fns.moe_gu_a8;
}

/// Selects the down-projection production kernel matching the group's `prefers_a8` checkpoint property.
pub fn selectDown(fns: Fns, layer: Layer) Function {
    return selectDownFor(fns, layer, 1);
}

/// Selects the down-projection kernel for `max_rows`: WMMA for A8 >=16 rows (gfx11/12), BM8 for >=5, BM4 for <=4.
pub fn selectDownFor(fns: Fns, layer: Layer, max_rows: usize) Function {
    if (!layer.prefers_a8) return fns.moe_down_a16;
    if (fns.has_wmma and max_rows >= wmma_min_rows) return fns.moe_down_a8_wmma;
    return if (max_rows >= 5) fns.moe_down_a8_bm8 else fns.moe_down_a8;
}

/// Fused gate + up + activation TFQ6 MoE over `(items, members)`, routed by `layer.prefers_a8`.
pub fn moeGu(
    r: *const runtime.Runtime,
    fns: Fns,
    layer: Layer,
    x: u64,
    items: u64,
    members: u64,
    act_out: u64,
    item_count: usize,
    x_div: u32,
    x_stride: u32,
    act_mode: tfq6_fmt.MoeActMode,
    param0: f32,
    param1: f32,
    flags: Flags,
    s: S,
) Error!void {
    return moeGuWith(r, selectGu(fns, layer), layer, x, items, members, act_out, item_count, x_div, x_stride, act_mode, param0, param1, flags, s);
}

/// `moeGu` through an explicit function handle `f` (used by contract tests for planted controls).
pub fn moeGuWith(
    r: *const runtime.Runtime,
    f: Function,
    layer: Layer,
    x: u64,
    items: u64,
    members: u64,
    act_out: u64,
    item_count: usize,
    x_div: u32,
    x_stride: u32,
    act_mode: tfq6_fmt.MoeActMode,
    param0: f32,
    param1: f32,
    flags: Flags,
    s: S,
) Error!void {
    if (!fits(layer.dims, layer.inter, layer.experts, item_count, x_div) or x_stride < layer.dims) {
        return error.Invalid;
    }
    if (act_mode == .relu2 or (act_mode == .swiglu_softcap and (!(param0 > 0) or !(param1 > 0)))) {
        return error.Invalid;
    }
    if (x == 0 or items == 0 or members == 0 or act_out == 0 or layer.words == 0 or layer.scales == 0 or layer.metas == 0) {
        return error.Invalid;
    }
    if ((flags.in_f32 and ((x & 15) != 0 or (x_stride & 3) != 0)) or (flags.out_f32 and (act_out & 15) != 0)) {
        return error.Invalid;
    }
    if (s == util.counting) return;
    var a: Args = .{};
    try a.add(layer.words);
    try a.add(layer.scales);
    try a.add(layer.su_sv);
    try a.add(layer.metas);
    try a.add(x);
    try a.add(items);
    try a.add(members);
    try a.add(act_out);
    try a.add(layer.dims);
    try a.add(layer.inter);
    try a.add(layer.experts);
    try a.add(x_div);
    try a.add(x_stride);
    try a.add(@backingInt(act_mode));
    try a.add(param0);
    try a.add(param1);
    try a.add(flags.bits());
    try launch.launch(f, .{ .grid = dim(layer.inter / tile_rows, item_count, 1), .block = dim(block, 1, 1) }, Stream{ .r = r, .handle = s }, &a);
}

/// Down-projection TFQ6 MoE over `(items, members)`, routed by `layer.prefers_a8`.
pub fn moeDown(
    r: *const runtime.Runtime,
    fns: Fns,
    layer: Layer,
    act_in: u64,
    items: u64,
    members: u64,
    y_out: u64,
    item_count: usize,
    flags: Flags,
    s: S,
) Error!void {
    return moeDownWith(r, selectDown(fns, layer), layer, act_in, items, members, y_out, item_count, flags, s);
}

/// `moeDown` through an explicit function handle `f` (used by contract tests for planted controls).
pub fn moeDownWith(
    r: *const runtime.Runtime,
    f: Function,
    layer: Layer,
    act_in: u64,
    items: u64,
    members: u64,
    y_out: u64,
    item_count: usize,
    flags: Flags,
    s: S,
) Error!void {
    if (!fits(layer.dims, layer.inter, layer.experts, item_count, 1)) return error.Invalid;
    if (act_in == 0 or items == 0 or members == 0 or y_out == 0 or layer.words == 0 or layer.scales == 0 or layer.metas == 0) {
        return error.Invalid;
    }
    if ((flags.in_f32 and (act_in & 15) != 0) or (flags.out_f32 and (y_out & 15) != 0)) {
        return error.Invalid;
    }
    if (s == util.counting) return;
    var a: Args = .{};
    try a.add(layer.words);
    try a.add(layer.scales);
    try a.add(layer.su_sv);
    try a.add(layer.metas);
    try a.add(act_in);
    try a.add(items);
    try a.add(members);
    try a.add(y_out);
    try a.add(layer.dims);
    try a.add(layer.inter);
    try a.add(layer.experts);
    try a.add(flags.bits());
    try launch.launch(f, .{ .grid = dim(layer.dims / tile_rows, item_count, 1), .block = dim(block, 1, 1) }, Stream{ .r = r, .handle = s }, &a);
}

/// Pre-quantizes `x` into contiguous per-slot gate/up A8 buffers for `moeGuA8WmmaFused` (gfx11/gfx12).
pub fn moePrepGuA8(
    r: *const runtime.Runtime,
    fns: Fns,
    layer: Layer,
    x: u64,
    items: u64,
    members: u64,
    scratch: FusedGuScratch,
    item_count: usize,
    x_div: u32,
    x_stride: u32,
    flags: Flags,
    s: S,
) Error!void {
    if (!fns.has_wmma or !fits(layer.dims, layer.inter, layer.experts, item_count, x_div) or x_stride < layer.dims) {
        return error.Invalid;
    }
    if (x == 0 or items == 0 or members == 0 or layer.metas == 0) return error.Invalid;
    if (scratch.g_a8 == 0 or scratch.u_a8 == 0 or scratch.g_xsc == 0 or scratch.u_xsc == 0) return error.Invalid;
    if ((scratch.g_a8 & 3) != 0 or (scratch.u_a8 & 3) != 0 or (scratch.g_xsc & 3) != 0 or (scratch.u_xsc & 3) != 0) {
        return error.Invalid;
    }
    if (flags.in_f32 and ((x & 15) != 0 or (x_stride & 3) != 0)) return error.Invalid;
    if (s == util.counting) return;
    var a: Args = .{};
    try a.add(layer.su_sv);
    try a.add(layer.metas);
    try a.add(x);
    try a.add(items);
    try a.add(members);
    try a.add(scratch.g_a8);
    try a.add(scratch.g_xsc);
    try a.add(scratch.u_a8);
    try a.add(scratch.u_xsc);
    try a.add(layer.dims);
    try a.add(layer.experts);
    try a.add(x_div);
    try a.add(x_stride);
    try a.add(flags.bits());
    try launch.launch(fns.moe_prep_gu_a8, .{ .grid = dim(layer.dims / tile_rows, item_count, 1), .block = dim(block, 1, 1) }, Stream{ .r = r, .handle = s }, &a);
}

/// 2x8 wave-tiled gate+up WMMA reading `scratch` and emitting quantized down-projection inputs into `down`.
pub fn moeGuA8WmmaFused(
    r: *const runtime.Runtime,
    fns: Fns,
    layer: Layer,
    scratch: FusedGuScratch,
    items: u64,
    down: FusedDownScratch,
    item_count: usize,
    act_mode: tfq6_fmt.MoeActMode,
    param0: f32,
    param1: f32,
    flags: Flags,
    s: S,
) Error!void {
    if (!fns.has_wmma or !fits(layer.dims, layer.inter, layer.experts, item_count, 1)) return error.Invalid;
    if (act_mode == .relu2 or (act_mode == .swiglu_softcap and (!(param0 > 0) or !(param1 > 0)))) {
        return error.Invalid;
    }
    if (items == 0 or layer.words == 0 or layer.scales == 0 or layer.metas == 0) return error.Invalid;
    if (scratch.g_a8 == 0 or scratch.u_a8 == 0 or scratch.g_xsc == 0 or scratch.u_xsc == 0 or down.a8 == 0 or down.xsc == 0) {
        return error.Invalid;
    }
    if ((scratch.g_a8 & 3) != 0 or (scratch.u_a8 & 3) != 0 or (scratch.g_xsc & 3) != 0 or (scratch.u_xsc & 3) != 0 or
        (down.a8 & 3) != 0 or (down.xsc & 3) != 0)
    {
        return error.Invalid;
    }
    if (s == util.counting) return;
    var a: Args = .{};
    try a.add(layer.words);
    try a.add(layer.scales);
    try a.add(layer.su_sv);
    try a.add(layer.metas);
    try a.add(scratch.g_a8);
    try a.add(scratch.g_xsc);
    try a.add(scratch.u_a8);
    try a.add(scratch.u_xsc);
    try a.add(items);
    try a.add(down.a8);
    try a.add(down.xsc);
    try a.add(layer.dims);
    try a.add(layer.inter);
    try a.add(layer.experts);
    try a.add(@backingInt(act_mode));
    try a.add(param0);
    try a.add(param1);
    try a.add(flags.bits());
    try launch.launch(fns.moe_gu_a8_wmma_fused, .{ .grid = dim(layer.inter / tile_rows, item_count, 1), .block = dim(block_wmma_fused, 1, 1) }, Stream{ .r = r, .handle = s }, &a);
}

/// 2x8 wave-tiled down-projection WMMA consuming `down` from `moeGuA8WmmaFused` and writing `y_out`.
pub fn moeDownA8WmmaFused(
    r: *const runtime.Runtime,
    fns: Fns,
    layer: Layer,
    down: FusedDownScratch,
    items: u64,
    members: u64,
    y_out: u64,
    item_count: usize,
    flags: Flags,
    s: S,
) Error!void {
    if (!fns.has_wmma or !fits(layer.dims, layer.inter, layer.experts, item_count, 1)) return error.Invalid;
    if (down.a8 == 0 or down.xsc == 0 or items == 0 or members == 0 or y_out == 0 or layer.words == 0 or layer.scales == 0 or layer.metas == 0) {
        return error.Invalid;
    }
    if ((down.a8 & 3) != 0 or (down.xsc & 3) != 0 or (flags.out_f32 and (y_out & 15) != 0)) return error.Invalid;
    if (s == util.counting) return;
    var a: Args = .{};
    try a.add(layer.words);
    try a.add(layer.scales);
    try a.add(layer.su_sv);
    try a.add(layer.metas);
    try a.add(down.a8);
    try a.add(down.xsc);
    try a.add(items);
    try a.add(members);
    try a.add(y_out);
    try a.add(layer.dims);
    try a.add(layer.inter);
    try a.add(layer.experts);
    try a.add(flags.bits());
    try launch.launch(fns.moe_down_a8_wmma_fused, .{ .grid = dim(layer.dims / tile_rows, item_count, 1), .block = dim(block_wmma_fused, 1, 1) }, Stream{ .r = r, .handle = s }, &a);
}

test "tfq6 launches: geometry bounds, flags, uniformMoe validation and A16/A8 dispatch" {
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(tfq6_fmt.ExpertMeta));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(tfq6_fmt.ExpertMeta));
    try std.testing.expect(fits(2048, 512, 257, 9, 9));
    try std.testing.expect(fits(128, 128, 1, 1, 1));
    try std.testing.expect(!fits(0, 512, 257, 9, 9));
    try std.testing.expect(!fits(2000, 512, 257, 9, 9));
    try std.testing.expect(!fits(2048, 500, 257, 9, 9));
    try std.testing.expect(!fits(2048, 512, 0, 9, 9));
    try std.testing.expect(!fits(2048, 512, 257, 0, 9));
    try std.testing.expect(!fits(2048, 512, 257, std.math.maxInt(u32) / 3 + 1, 9));
    try std.testing.expect(!fits(2048, 512, 257, 9, 0));
    try std.testing.expectEqual(@as(u32, 0), (Flags{}).bits());
    try std.testing.expectEqual(@as(u32, 1), (Flags{ .in_f32 = true }).bits());
    try std.testing.expectEqual(@as(u32, 2), (Flags{ .out_f32 = true }).bits());
    try std.testing.expectEqual(@as(u32, 3), (Flags{ .in_f32 = true, .out_f32 = true }).bits());

    const m_a16 = std.mem.zeroes(tfq6_fmt.Tfp6TensorMeta);
    var m_a8 = std.mem.zeroes(tfq6_fmt.Tfp6TensorMeta);
    m_a8.flags = tfq6_fmt.flag_a8_hadamard;
    try std.testing.expectError(error.InvalidTfq6Shard, uniformMoe(&.{}));
    try std.testing.expectEqual(false, try uniformMoe(&.{ m_a16, m_a16 }));
    try std.testing.expectEqual(true, try uniformMoe(&.{ m_a8, m_a8 }));
    try std.testing.expectError(error.Tfq6MixedA8Group, uniformMoe(&.{ m_a16, m_a8 }));

    var r: runtime.Runtime = undefined;
    const fns: Fns = .{
        .moe_gu_a16 = .{ .r = &r, .handle = @ptrFromInt(16) },
        .moe_down_a16 = .{ .r = &r, .handle = @ptrFromInt(32) },
        .moe_gu_a8 = .{ .r = &r, .handle = @ptrFromInt(64) },
        .moe_down_a8 = .{ .r = &r, .handle = @ptrFromInt(96) },
        .moe_gu_a8_bm8 = .{ .r = &r, .handle = @ptrFromInt(128) },
        .moe_down_a8_bm8 = .{ .r = &r, .handle = @ptrFromInt(160) },
        .moe_gu_a8_wmma = .{ .r = &r, .handle = @ptrFromInt(192) },
        .moe_down_a8_wmma = .{ .r = &r, .handle = @ptrFromInt(224) },
        .moe_prep_gu_a8 = .{ .r = &r, .handle = @ptrFromInt(256) },
        .moe_gu_a8_wmma_fused = .{ .r = &r, .handle = @ptrFromInt(288) },
        .moe_down_a8_wmma_fused = .{ .r = &r, .handle = @ptrFromInt(320) },
        .has_wmma = false,
    };
    var fns_wmma = fns;
    fns_wmma.has_wmma = true;
    const layer_a16: Layer = .{ .words = 64, .scales = 64, .su_sv = 64, .metas = 64, .dims = 128, .inter = 128, .experts = 2, .prefers_a8 = false };
    const layer_a8: Layer = .{ .words = 64, .scales = 64, .su_sv = 64, .metas = 64, .dims = 128, .inter = 128, .experts = 2, .prefers_a8 = true };
    try std.testing.expectEqual(fns.moe_gu_a16.handle, selectGu(fns, layer_a16).handle);
    try std.testing.expectEqual(fns.moe_down_a16.handle, selectDown(fns, layer_a16).handle);
    try std.testing.expectEqual(fns.moe_gu_a8.handle, selectGu(fns, layer_a8).handle);
    try std.testing.expectEqual(fns.moe_down_a8.handle, selectDown(fns, layer_a8).handle);
    try std.testing.expectEqual(fns.moe_gu_a16.handle, selectGuFor(fns_wmma, layer_a16, 64).handle);
    try std.testing.expectEqual(fns.moe_down_a16.handle, selectDownFor(fns_wmma, layer_a16, 64).handle);
    try std.testing.expectEqual(fns.moe_gu_a8.handle, selectGuFor(fns_wmma, layer_a8, 4).handle);
    try std.testing.expectEqual(fns.moe_down_a8.handle, selectDownFor(fns_wmma, layer_a8, 4).handle);
    try std.testing.expectEqual(fns.moe_gu_a8_bm8.handle, selectGuFor(fns_wmma, layer_a8, 5).handle);
    try std.testing.expectEqual(fns.moe_down_a8_bm8.handle, selectDownFor(fns_wmma, layer_a8, 5).handle);
    try std.testing.expectEqual(fns.moe_gu_a8_bm8.handle, selectGuFor(fns_wmma, layer_a8, 15).handle);
    try std.testing.expectEqual(fns.moe_down_a8_bm8.handle, selectDownFor(fns_wmma, layer_a8, 15).handle);
    try std.testing.expectEqual(fns.moe_gu_a8_wmma.handle, selectGuFor(fns_wmma, layer_a8, 16).handle);
    try std.testing.expectEqual(fns.moe_down_a8_wmma.handle, selectDownFor(fns_wmma, layer_a8, 16).handle);
    try std.testing.expectEqual(fns.moe_gu_a8_bm8.handle, selectGuFor(fns, layer_a8, 64).handle);
    try std.testing.expectEqual(fns.moe_down_a8_bm8.handle, selectDownFor(fns, layer_a8, 64).handle);
    try std.testing.expect(!useWmmaFused(fns, layer_a8, 64));
    try std.testing.expect(!useWmmaFused(fns_wmma, layer_a16, 64));
    try std.testing.expect(!useWmmaFused(fns_wmma, layer_a8, 15));
    try std.testing.expect(useWmmaFused(fns_wmma, layer_a8, 16));

    const gu_sc = fusedGuScratch(64, 512, 1, 128).?;
    try std.testing.expectEqual(@as(u64, 64), gu_sc.g_a8);
    try std.testing.expectEqual(@as(u64, 192), gu_sc.u_a8);
    try std.testing.expectEqual(@as(u64, 320), gu_sc.g_xsc);
    try std.testing.expectEqual(@as(u64, 336), gu_sc.u_xsc);
    try std.testing.expect(fusedGuScratch(0, 512, 1, 128) == null);
    try std.testing.expect(fusedGuScratch(68, 512, 1, 128) == null);
    try std.testing.expect(fusedGuScratch(64, 280, 1, 128) == null);
    try std.testing.expect(fusedGuScratch(64, 512, 0, 128) == null);
    try std.testing.expect(fusedGuScratch(64, 512, 1, 100) == null);
    try std.testing.expect(fusedGuScratch(std.math.maxInt(u64) - 255, 512, 1, 128) == null);
    const dn_sc = fusedDownScratch(64, 1, 128).?;
    try std.testing.expectEqual(@as(u64, 64), dn_sc.a8);
    try std.testing.expectEqual(@as(u64, 192), dn_sc.xsc);
    try std.testing.expectEqual(@as(usize, 132), dn_sc.bytes);
    try std.testing.expect(fusedDownScratch(68, 1, 128) == null);
    try std.testing.expect(fusedDownScratch(std.math.maxInt(u64) - 127, 1, 128) == null);
    try std.testing.expect(fusedDownScratchBytes(0, 128) == null);

    try moePrepGuA8(&r, fns_wmma, layer_a8, 64, 64, 64, gu_sc, 1, 1, 128, .{ .in_f32 = true }, util.counting);
    try moeGuA8WmmaFused(&r, fns_wmma, layer_a8, gu_sc, 64, dn_sc, 1, .swiglu_plain, 0, 0, .{}, util.counting);
    try moeDownA8WmmaFused(&r, fns_wmma, layer_a8, dn_sc, 64, 64, 64, 1, .{ .out_f32 = true }, util.counting);
    try std.testing.expectError(error.Invalid, moePrepGuA8(&r, fns, layer_a8, 64, 64, 64, gu_sc, 1, 1, 128, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moeGuA8WmmaFused(&r, fns, layer_a8, gu_sc, 64, dn_sc, 1, .swiglu_plain, 0, 0, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moeDownA8WmmaFused(&r, fns, layer_a8, dn_sc, 64, 64, 64, 1, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moePrepGuA8(&r, fns_wmma, layer_a8, 68, 64, 64, gu_sc, 1, 1, 128, .{ .in_f32 = true }, util.counting));
    try std.testing.expectError(error.Invalid, moePrepGuA8(&r, fns_wmma, layer_a8, 64, 64, 64, gu_sc, 1, 1, 124, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moePrepGuA8(&r, fns_wmma, layer_a8, 64, 64, 64, .{ .g_a8 = 66, .u_a8 = 192, .g_xsc = 320, .u_xsc = 336 }, 1, 1, 128, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moeGuA8WmmaFused(&r, fns_wmma, layer_a8, gu_sc, 64, dn_sc, 1, .relu2, 0, 0, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moeGuA8WmmaFused(&r, fns_wmma, layer_a8, gu_sc, 64, dn_sc, 1, .swiglu_softcap, 0, 1, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moeGuA8WmmaFused(&r, fns_wmma, layer_a8, gu_sc, 64, .{ .a8 = 0, .xsc = 192, .bytes = 132 }, 1, .swiglu_plain, 0, 0, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moeDownA8WmmaFused(&r, fns_wmma, layer_a8, dn_sc, 64, 64, 68, 1, .{ .out_f32 = true }, util.counting));
    try std.testing.expectError(error.Invalid, moeDownA8WmmaFused(&r, fns_wmma, layer_a8, .{ .a8 = 66, .xsc = 192, .bytes = 132 }, 64, 64, 64, 1, .{}, util.counting));

    try moeGu(&r, fns, layer_a16, 64, 64, 64, 64, 1, 1, 128, .swiglu_plain, 0, 0, .{ .in_f32 = true, .out_f32 = true }, util.counting);
    try moeGu(&r, fns, layer_a8, 64, 64, 64, 64, 1, 1, 128, .swiglu_plain, 0, 0, .{ .in_f32 = true, .out_f32 = true }, util.counting);
    try std.testing.expectError(error.Invalid, moeGu(&r, fns, layer_a16, 64, 64, 64, 64, 1, 1, 128, .relu2, 0, 0, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moeGu(&r, fns, layer_a8, 64, 64, 64, 64, 1, 1, 128, .swiglu_softcap, 0, 1, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moeGu(&r, fns, layer_a16, 68, 64, 64, 64, 1, 1, 128, .swiglu_plain, 0, 0, .{ .in_f32 = true }, util.counting));
    try std.testing.expectError(error.Invalid, moeGu(&r, fns, layer_a16, 64, 64, 64, 64, 1, 1, 129, .swiglu_plain, 0, 0, .{ .in_f32 = true }, util.counting));
    try std.testing.expectError(error.Invalid, moeGu(&r, fns, layer_a16, 64, 64, 64, 68, 1, 1, 128, .swiglu_plain, 0, 0, .{ .out_f32 = true }, util.counting));
    try moeDown(&r, fns, layer_a16, 64, 64, 64, 64, 1, .{ .in_f32 = true, .out_f32 = true }, util.counting);
    try moeDown(&r, fns, layer_a8, 64, 64, 64, 64, 1, .{ .in_f32 = true, .out_f32 = true }, util.counting);
    try std.testing.expectError(error.Invalid, moeDown(&r, fns, layer_a16, 68, 64, 64, 64, 1, .{ .in_f32 = true }, util.counting));
    try std.testing.expectError(error.Invalid, moeDown(&r, fns, layer_a16, 64, 64, 64, 68, 1, .{ .out_f32 = true }, util.counting));
}
