//! BiasCorr placement through the production loader (projectionSliced) on host memory, against the FP64 oracle.
const std = @import("std");
const builtin = @import("builtin");
const q = @import("qwen27.zig");
const loader = @import("load.zig");
const oracle = @import("fp64_bias_oracle.zig");
const fake = @import("ze_fake_test.zig");

const env = @import("sys").env;
const ff = q.FF;

/// A checkpoint of zero int4 weights for one MLP, then (from `sidecar`) its F32 bias_corr vectors.
const Fixture = struct {
    ckpt: q.Checkpoint = .{},
    zeros: []u8,
    names: std.ArrayList([]u8) = .empty,
    vectors: std.ArrayList([]f32) = .empty,
    sidecar: usize = 0,

    fn add(f: *Fixture, name: []const u8, dtype: []const u8, shape: []const u64, bytes: []const u8) !void {
        const owned = try std.fmt.allocPrint(q.alloc, "{s}", .{name});
        try f.names.append(q.alloc, owned);
        var t: q.Tensor = .{ .name = owned, .dtype = dtype, .shape = @splat(0), .rank = shape.len, .bytes = bytes };
        @memcpy(t.shape[0..shape.len], shape);
        try f.ckpt.tensors.append(q.alloc, t);
    }

    fn weight(f: *Fixture, comptime part: []const u8, n: u64, k: u64) !void {
        const p = "model.layers.0.mlp." ++ part;
        try f.add(p ++ ".weight", "U32", &.{ n, k / 8 }, f.zeros[0 .. n * k / 2]);
        try f.add(p ++ ".scales", "F16", &.{ n, k / 64 }, f.zeros[0 .. n * k / 32]);
        try f.add(p ++ ".biases", "F16", &.{ n, k / 64 }, f.zeros[0 .. n * k / 32]);
    }

    /// A finite, column-unique correction: 0.25 + c / 2 for the gate, -0.125 - c for the others.
    fn bias(f: *Fixture, comptime part: []const u8, n: usize, gate: bool) !void {
        const v = try q.alloc.alloc(f32, n);
        try f.vectors.append(q.alloc, v);
        for (v, 0..) |*x, i| x.* = if (gate) 0.25 + @as(f32, @floatFromInt(i)) / 2 else -0.125 - @as(f32, @floatFromInt(i));
        try f.add("model.layers.0.mlp." ++ part ++ ".bias_corr", "F32", &.{n}, std.mem.sliceAsBytes(v));
    }

    fn deinit(f: *Fixture) void {
        for (f.names.items) |n| q.alloc.free(n);
        for (f.vectors.items) |v| q.alloc.free(v);
        f.names.deinit(q.alloc);
        f.vectors.deinit(q.alloc);
        f.ckpt.deinit();
        q.alloc.free(f.zeros);
    }
};

/// Gives the fake device back a projection's weights (its bias stays for the comparison).
fn drop(d: *q.Dev, p: q.Proj) q.Proj {
    for ([_]*anyopaque{ p.w, p.s, p.bg }) |x| d.g.free(x);
    return p;
}

fn floats(p: ?*anyopaque, n: usize) []const f32 {
    return @as([*]const f32, @ptrCast(@alignCast(p.?)))[0..n];
}

test "xpu biascorr: the loader places gate|up and down corrections as the FP64 oracle does, once across ranks" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    if (std.c.getenv("XPU_BIASCORR_FILE") != null) return error.SkipZigTest; // the test owns the variable
    const tp = q.TP;
    defer q.TP = tp;
    q.TP = 1;
    var f: Fixture = .{ .zeros = try q.alloc.alloc(u8, ff * 5120 / 2) };
    defer f.deinit();
    @memset(f.zeros, 0);
    try f.weight("gate_proj", ff, 5120);
    try f.weight("up_proj", ff, 5120);
    try f.weight("down_proj", 5120, ff);
    f.sidecar = f.ckpt.tensors.items.len;
    try f.bias("gate_proj", ff, true);
    try f.bias("up_proj", ff, false);
    try f.bias("down_proj", 5120, false);
    var used: [3]bool = @splat(false);
    var bt: loader.BiasTracker = .{ .start = f.sidecar, .used = &used };
    var d: q.Dev = .{ .g = fake.gpu(), .list = null, .k = fake.kernels(@FieldType(q.Dev, "k")) };
    defer fake.release(&d.g);
    const staging = try q.alloc.alloc(u8, 1 << 20);
    defer q.alloc.free(staging);
    d.staging = staging;
    const stage = try d.alloc_(ff * 5120 / 2 + ff * 5120 / 16);
    const gu = [_]loader.PartSlice{ .{ .suffix = "gate_proj", .n_len = ff }, .{ .suffix = "up_proj", .n_len = ff } };
    const down = [_]loader.PartSlice{.{ .suffix = "down_proj", .k_len = ff }};
    // without a tracker, or with one whose sidecar range holds nothing, the bias stays null
    var none: loader.BiasTracker = .{ .start = f.ckpt.tensors.items.len, .used = &.{} };
    for ([_]?*loader.BiasTracker{ null, &none }) |t| {
        fake.reset();
        try std.testing.expect(drop(&d, try loader.projectionSliced(&d, &f.ckpt, "model.layers.0.mlp.", &gu, true, 0, true, stage, t)).bias == null);
    }
    fake.reset();
    const p_gu = drop(&d, try loader.projectionSliced(&d, &f.ckpt, "model.layers.0.mlp.", &gu, true, 0, true, stage, &bt));
    fake.reset();
    const p_down = drop(&d, try loader.projectionSliced(&d, &f.ckpt, "model.layers.0.mlp.", &down, false, 0, false, stage, &bt));
    try std.testing.expectEqualSlices(bool, &.{ true, true, true }, &used);
    _ = env.setenv("XPU_BIASCORR_FILE", "sidecar", 1); // the oracle's switch; it reads the checkpoint, not the file
    defer _ = env.unsetenv("XPU_BIASCORR_FILE");
    const want_gu = (try oracle.assemble(&f.ckpt, 0, 2, 2 * ff, f.sidecar)).?;
    defer q.alloc.free(want_gu);
    const want_down = (try oracle.assemble(&f.ckpt, 0, 3, 5120, f.sidecar)).?;
    defer q.alloc.free(want_down);
    try std.testing.expectEqualSlices(f32, want_gu, floats(p_gu.bias, 2 * ff));
    try std.testing.expectEqualSlices(f32, want_down, floats(p_down.bias, 5120));
    // TP=2 rank 1: its half of gate|up interleaved in blocks of 16, and no down correction (rank 0 adds it once)
    const half = ff / 2;
    const gu1 = [_]loader.PartSlice{ .{ .suffix = "gate_proj", .n_off = half, .n_len = half }, .{ .suffix = "up_proj", .n_off = half, .n_len = half } };
    const down1 = [_]loader.PartSlice{.{ .suffix = "down_proj", .k_off = half, .k_len = half }};
    fake.reset();
    const r1 = drop(&d, try loader.projectionSliced(&d, &f.ckpt, "model.layers.0.mlp.", &gu1, true, 0, true, stage, &bt));
    const got = floats(r1.bias, ff);
    for (0..half) |i| {
        const col = (i / 16) * 32 + i % 16;
        try std.testing.expectEqual(f.vectors.items[0][half + i], got[col]);
        try std.testing.expectEqual(f.vectors.items[1][half + i], got[col + 16]);
    }
    fake.reset();
    try std.testing.expect(drop(&d, try loader.projectionSliced(&d, &f.ckpt, "model.layers.0.mlp.", &down1, false, 0, false, stage, &bt)).bias == null);
}
