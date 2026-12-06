//! TFQ v6 wave32 A8 Hadamard MoE launches (quant/tfq6_moe.hip) over HIP's (expert, first, nrows) items plan.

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

/// Threads per block for both TFQ6 A8 MoE launches (8 wave32s, 128 output rows per block).
pub const block: u32 = 256;
pub const tile_rows: u32 = 128;

pub const Fns = struct {
    moe_gu_a8: Function,
    moe_down_a8: Function,

    pub fn load(m: Module) Error!Fns {
        return .{
            .moe_gu_a8 = try m.function("tf_tfq6_moe_gu_a8"),
            .moe_down_a8 = try m.function("tf_tfq6_moe_down_a8"),
        };
    }
};

/// Device pointers and geometry for one TFQ6 A8 MoE layer (routed experts plus optional stacked shared expert).
pub const Layer = struct {
    words: u64,
    scales: u64,
    su_sv: u64,
    metas: u64,
    dims: u32,
    inter: u32,
    experts: u32,
};

/// Input/output element types encoded into the kernel's flags argument (0 = BF16, 1 = FP32).
pub const Flags = struct {
    in_f32: bool = false,
    out_f32: bool = false,

    pub fn bits(f: Flags) u32 {
        return @as(u32, @intFromBool(f.in_f32)) | (@as(u32, @intFromBool(f.out_f32)) << 1);
    }
};

/// Validates 128-aligned dims/inter, non-empty expert table and launch grid bounds.
pub fn fits(dims: u32, inter: u32, experts: u32, item_count: usize, x_div: u32) bool {
    if (dims == 0 or (dims & 127) != 0 or inter == 0 or (inter & 127) != 0) return false;
    if (experts == 0 or x_div == 0 or item_count == 0 or item_count > std.math.maxInt(u32) / 3) return false;
    return true;
}

/// Fused gate + up + activation A8 Hadamard MoE over `(items, members)` using the loaded production kernel.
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
    return moeGuWith(r, fns.moe_gu_a8, layer, x, items, members, act_out, item_count, x_div, x_stride, act_mode, param0, param1, flags, s);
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

/// Down-projection A8 Hadamard MoE over `(items, members)` using the loaded production kernel.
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
    return moeDownWith(r, fns.moe_down_a8, layer, act_in, items, members, y_out, item_count, flags, s);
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

test "tfq6 launches: geometry bounds, flags encoding and ExpertMeta ABI" {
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

    var r: runtime.Runtime = undefined;
    const f: Function = .{ .r = &r, .handle = @ptrFromInt(64) };
    const layer: Layer = .{ .words = 64, .scales = 64, .su_sv = 64, .metas = 64, .dims = 128, .inter = 128, .experts = 2 };
    try moeGuWith(&r, f, layer, 64, 64, 64, 64, 1, 1, 128, .swiglu_plain, 0, 0, .{ .in_f32 = true, .out_f32 = true }, util.counting);
    try std.testing.expectError(error.Invalid, moeGuWith(&r, f, layer, 64, 64, 64, 64, 1, 1, 128, .relu2, 0, 0, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moeGuWith(&r, f, layer, 64, 64, 64, 64, 1, 1, 128, .swiglu_softcap, 0, 1, .{}, util.counting));
    try std.testing.expectError(error.Invalid, moeGuWith(&r, f, layer, 68, 64, 64, 64, 1, 1, 128, .swiglu_plain, 0, 0, .{ .in_f32 = true }, util.counting));
    try std.testing.expectError(error.Invalid, moeGuWith(&r, f, layer, 64, 64, 64, 64, 1, 1, 129, .swiglu_plain, 0, 0, .{ .in_f32 = true }, util.counting));
    try std.testing.expectError(error.Invalid, moeGuWith(&r, f, layer, 64, 64, 64, 68, 1, 1, 128, .swiglu_plain, 0, 0, .{ .out_f32 = true }, util.counting));
    try moeDownWith(&r, f, layer, 64, 64, 64, 64, 1, .{ .in_f32 = true, .out_f32 = true }, util.counting);
    try std.testing.expectError(error.Invalid, moeDownWith(&r, f, layer, 68, 64, 64, 64, 1, .{ .in_f32 = true }, util.counting));
    try std.testing.expectError(error.Invalid, moeDownWith(&r, f, layer, 64, 64, 64, 68, 1, .{ .out_f32 = true }, util.counting));
}
