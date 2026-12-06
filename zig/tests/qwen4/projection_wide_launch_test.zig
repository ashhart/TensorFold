//! Qwen4's Metal projection picks the wide body only for aligned launches and matches today's body bit for bit.
const std = @import("std");
const metal = @import("metal");
const core = @import("core");
const wo = core.weight_only;
const W = core.weight_only_wide.Adapter(wo, metal);
extern fn tf_weight_only_cpu([*]const u16, [*]const u8, [*]const u8, [*]const u8, [*]u16, wo.Params, c_int, c_int) void;
const T = std.testing;
fn mv(bytes: []u8, offset: usize) W.View {
    return .{ .buffer = .{ .bytes = bytes }, .offset = offset, .len = bytes.len - offset };
}
fn load(a: std.mem.Allocator) !W.Kernels {
    const header = @embedFile("../../kernels/metal/core/weight_only.h");
    const scalar = try W.scalarSource(a, header, @embedFile("../../kernels/metal/core/weight_only.metal"), true);
    defer a.free(scalar);
    const wide = try W.source(a, header, @embedFile("../../kernels/metal/core/weight_only_wide.h"), @embedFile("../../kernels/metal/core/weight_only_wide.metal"), true);
    defer a.free(wide);
    try T.expect(std.mem.indexOf(u8, wide, "TF_WEIGHT_ONLY_WIDE_BODY") != null and std.mem.indexOf(u8, scalar, "TF_WEIGHT_ONLY_WIDE_BODY") == null);
    return W.Kernels.load(.{}, scalar, wide, true);
}
test "weight-only wide launch: aligned launches take the wide body, others and scalar take today's" {
    var k = try load(T.allocator);
    try T.expectEqual(@as(usize, 10), metal.live);
    var prng = std.Random.DefaultPrng.init(7);
    var x: [2 * 80 + 8]u16 align(16) = undefined;
    var w: [5 * 80 * 2 + 16]u8 align(16) = undefined;
    for (&x) |*v| v.* = (prng.random().int(u16) & 0x807f) | 0x3e00;
    for (0..w.len / 2) |i| std.mem.writeInt(u16, w[2 * i ..][0..2], (prng.random().int(u16) & 0x807f) | 0x3d80, .little);
    var empty: [16]u8 align(16) = @splat(0);
    var out: [10]u16 align(16) = undefined;
    var want: [10]u16 = undefined;
    for ([_]c_int{ 80, 72, 77 }) |kk| for ([_]usize{ 0, 2, 16 }) |shift| for ([_]core.weight_only_wide.Body{ .wide, .scalar }) |body| {
        const p: wo.Params = .{ .rows = 2, .n = 5, .k = kk, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        const xv = mv(std.mem.sliceAsBytes(&x), shift);
        const wv = mv(&w, shift);
        const expect: core.weight_only_wide.Body = if (body == .wide and @mod(kk, 8) == 0 and shift % 16 == 0) .wide else .scalar;
        try T.expectEqual(expect, k.pick(body, p, xv, wv));
        for (0..5) |control| {
            @memset(&out, 0xffff);
            try k.testEncode(.{}, body, p, xv, wv, mv(&empty, 0), mv(&empty, 0), mv(std.mem.sliceAsBytes(&out), 0), @fromBackingInt(@intCast(control)), 3);
            try T.expectEqual(if (expect == .wide) metal.Op.wide else metal.Op.projection, metal.selected_op);
            try T.expectEqual(@as(c_int, @intCast(control)), metal.selected);
            try T.expectEqual(@as(usize, 128), metal.threads.width);
            tf_weight_only_cpu(@ptrCast(@alignCast(std.mem.sliceAsBytes(&x)[shift..].ptr)), w[shift..].ptr, &empty, &empty, &want, p, @intCast(control), 3);
            try T.expectEqualSlices(u16, &want, &out);
        }
    };
    const count = metal.calls;
    const p: wo.Params = .{ .rows = 1, .n = 1, .k = 64, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    const xv = mv(std.mem.sliceAsBytes(&x), 0);
    try T.expectError(error.WeightOnlyAlias, k.encode(.{}, .wide, p, xv, mv(&w, 0), mv(&empty, 0), mv(&empty, 0), xv));
    try T.expectError(error.WeightOnlyContext, k.encode(.{ .owner = 2 }, .wide, p, xv, mv(&w, 0), mv(&empty, 0), mv(&empty, 0), mv(std.mem.sliceAsBytes(&out), 0)));
    try T.expectEqual(count, metal.calls);
    k.deinit();
    try T.expectEqual(@as(usize, 0), metal.live);
    metal.fail_pipe = 3;
    try T.expectError(error.PlantedPipelineFailure, load(T.allocator));
    metal.fail_pipe = null;
    try T.expectEqual(@as(usize, 0), metal.live);
}
