//! Actual target cache preparation, repacking and dispatch under recorded Metal boundaries.
const std = @import("std");
const family = @import("qwen4").family;
const M = @import("nax_recording.zig");
const t = std.testing;
const FixtureMatrix = struct {
    params: @import("core").weight_only.Params,
    weight: M.Buffer,
    scales: M.Buffer,
    biases: M.Buffer,
    exl3_halves: u32 = 0,
};
const Hc = struct { up: FixtureMatrix };
const Model = struct {
    pub const Matrix = FixtureMatrix;
    layers: []const struct { attention: Hc, mlp: Hc, mixer: union(enum) { linear: struct { qkv: FixtureMatrix, z: FixtureMatrix, out: FixtureMatrix }, indexed: struct { q: FixtureMatrix, k: FixtureMatrix, v: FixtureMatrix, index: FixtureMatrix, out: FixtureMatrix } }, ple: ?struct { key: FixtureMatrix, value: FixtureMatrix } = null },
    readout: Hc,
    head: FixtureMatrix,
};
const Cache = family.metal_nax_q8_cache.Cache(M, Model);
const Tensor = struct { buffer: M.Buffer, offset: usize = 0, rows: usize = 1, width: usize = 64 };
const Fast = struct {
    pub fn encode(_: *@This(), _: M.ComputeEncoder, _: @import("core").weight_only.Params, _: M.Buffer, _: usize, _: M.Buffer, _: M.Buffer, _: usize, _: usize, _: usize, _: bool) void {
        unreachable;
    }
};
const G = struct {
    bf16: ?Fast = null,
    pub fn encoder(_: *@This()) !M.ComputeEncoder {
        M.encoders += 1;
        return .{};
    }
};

test "Qwen4 target NAX: default preparation allocates and dispatches nothing; opt-in runs real cache" {
    const d: M.Device = .{};
    const w = try d.buffer(32 * 64, 0);
    defer w.deinit();
    const s = try d.buffer(32 * 2, 0);
    defer s.deinit();
    const b = try d.buffer(32 * 2, 0);
    defer b.deinit();
    const mat: FixtureMatrix = .{ .params = .{ .rows = 1, .n = 32, .k = 64, .format = .mlx8, .group = 64, .scale_kind = .bf16 }, .weight = w, .scales = s, .biases = b };
    const Layer = std.meta.Elem(@FieldType(Model, "layers"));
    const layers = [_]Layer{.{ .attention = .{ .up = mat }, .mlp = .{ .up = mat }, .mixer = .{ .linear = .{ .qkv = mat, .z = mat, .out = mat } } }};
    const model: Model = .{ .layers = &layers, .readout = .{ .up = mat }, .head = mat };
    const x: Tensor = .{ .buffer = w };
    const y: Tensor = .{ .buffer = w, .width = 32 };
    var off: Cache = .{};
    defer off.deinit();
    const baseline = M.allocations;
    off.prepare(t.allocator, d, &model);
    try t.expectEqual(baseline, M.allocations);
    try t.expectEqual(@as(usize, 0), M.pipelines);
    var g: G = .{};
    try t.expect(!try off.project(&g, mat, x, y));
    try t.expect(!try off.encodePacked(&g, &.{ mat, mat }, x, .{ .buffer = w, .offset = 0, .rows = 1, .width = 64 }));
    try t.expectEqual(@as(usize, 0), M.encoders);
    var on: Cache = .{};
    defer on.deinit();
    if (@hasField(Cache, "enabled")) on.enabled = true;
    on.prepare(t.allocator, d, &model);
    try t.expect(M.allocations > baseline);
    try t.expect(M.pipelines > 0);
    try t.expect(try on.project(&g, mat, x, y));
    try t.expectEqual(@as(usize, 1), M.encoders);
    try t.expectEqual(@as(usize, 1), M.dispatches);
    try t.expect(try on.encodePacked(&g, &.{ mat, mat }, x, .{ .buffer = w, .offset = 0, .rows = 1, .width = 64 }));
    try t.expectEqual(@as(usize, 2), M.encoders);
    try t.expectEqual(@as(usize, 2), M.dispatches);
    const before = M.allocations;
    on.prepare(t.allocator, d, &model);
    try t.expectEqual(before, M.allocations);
}
