//! The wide-load adapter keeps main's off routes and forwards the captured TF_WO_* policy.
const std = @import("std");
const metal = @import("metal");
const core = @import("core");
const wo = core.weight_only;
const W = core.weight_only_wide.Adapter(wo, metal);
const T = std.testing;
const main_text = @embedFile("../../kernels/metal/core/weight_only.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast_math.metal") ++ @embedFile("../../kernels/metal/core/weight_only_fast.metal") ++ @embedFile("../../kernels/metal/core/weight_only_argmax.metal");
const opt_text = @embedFile("../../kernels/metal/core/weight_only_gemv.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg.metal") ++ @embedFile("../../kernels/metal/core/weight_only_gemv4.metal") ++ @embedFile("../../kernels/metal/core/weight_only_sg4.metal");

fn load(policy: W.Policy, with_opt: bool) !W.Kernels {
    const a = T.allocator;
    const header = @embedFile("../../kernels/metal/core/weight_only.h");
    const scalar = try W.scalarSource(a, header, if (with_opt) main_text ++ opt_text else main_text, false);
    defer a.free(scalar);
    const wide = try W.source(a, header, @embedFile("../../kernels/metal/core/weight_only_wide.h"), @embedFile("../../kernels/metal/core/weight_only_wide.metal"), false);
    defer a.free(wide);
    return W.Kernels.loadPolicy(.{}, scalar, wide, false, policy);
}

fn view(bytes: []u8) W.View {
    return .{ .buffer = .{ .bytes = bytes }, .len = bytes.len };
}

fn launch(k: *const W.Kernels, format: wo.Format, rows: c_int, cols: c_int) !void {
    var x: [64 * 64]u16 align(16) = @splat(0x3f80);
    var w: [16 * 64 * 2]u8 align(16) = @splat(0);
    var sb: [16 * 2]u8 align(16) = @splat(0);
    var out: [64 * 16]u16 align(16) = @splat(0xffff);
    const p: wo.Params = .{ .rows = rows, .n = 16, .k = cols, .format = format, .group = 64, .scale_kind = .bf16 };
    try k.encode(.{}, .wide, p, view(std.mem.sliceAsBytes(&x)), view(&w), view(&sb), view(&sb), view(std.mem.sliceAsBytes(&out)));
}

test "TF_WO wide launch: unset, zero and child-only policies retain main's pipeline list and row routes" {
    for ([_]W.Policy{ .{}, .{ .bf16_tiled = false, .affine_tiled = false }, .{ .bf16_sg = true, .affine_sg = true, .affine_sg64 = true, .affine_deepk_4r = true } }) |policy| {
        metal.attempt_count = 0;
        var k = try load(policy, policy.any());
        try T.expectEqual(@as(usize, 2), metal.attempt_count);
        try T.expectEqualStrings("tf_weight_only_projection", metal.attempts[0]);
        try T.expectEqualStrings("tf_weight_only_wide", metal.attempts[1]);
        for ([_]c_int{ 1, 4, 5, 16, 32, 64 }) |rows| {
            try launch(&k, .bf16, rows, 64);
            try T.expectEqualStrings(if (rows <= 4) "tf_weight_only_wide" else "tf_weight_only_projection", metal.picked);
        }
        k.deinit();
        try T.expectEqual(@as(usize, 0), metal.live);
    }
}

test "TF_WO wide launch: captured FAST policy reaches all formats before wide and keeps main's fallbacks" {
    const policy: W.Policy = .{ .bf16_fast = true, .affine_fast = true };
    var k = try load(policy, true);
    try T.expectEqual(policy, k.scalar.policy);
    for ([_]wo.Format{ .bf16, .mlx8, .mlx4 }) |format| for ([_]c_int{ 1, 4, 5, 16, 32, 64 }) |rows| {
        try launch(&k, format, rows, 64);
        const suffix: []const u8 = if (rows == 1) "gemv_wide" else "gemm_wide_4r";
        const want = try std.fmt.allocPrint(T.allocator, "tf_wo_{s}_{s}", .{ @tagName(format), suffix });
        defer T.allocator.free(want);
        try T.expectEqualStrings(want, metal.picked);
        try T.expectEqual(@as(usize, 1), metal.groups.width);
        try T.expectEqual(@as(usize, @intCast(@divTrunc(rows + 3, 4))), metal.groups.height);
    };
    try launch(&k, .bf16, 4, 56);
    try T.expectEqualStrings("tf_weight_only_wide", metal.picked);
    k.deinit();
    var bare = try load(policy, false);
    for ([_]c_int{ 1, 4, 5 }) |rows| {
        try launch(&bare, .bf16, rows, 64);
        try T.expectEqualStrings(if (rows <= 4) "tf_weight_only_wide" else "tf_weight_only_projection", metal.picked);
    }
    bare.deinit();
    try T.expectEqual(@as(usize, 0), metal.live);
}
