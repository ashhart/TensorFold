//! Recording calls exercise the production one-row adapter without substituting its body.
const std = @import("std");
const adapter = @import("../../src/families/qwen4/cuda_tfq6_decode.zig");
const Mock = struct {
    pub const Driver = struct {};
    pub const Module = struct { d: *const Driver };
    pub const Function = u32;
    pub const Stream = struct { d: *const Driver };
    pub const tfq6 = struct {
        pub const MoeLayer = struct {
            words: u64 = 1,
            scales: u64 = 2,
            su_sv: u64 = 3,
            metas: u64 = 4,
            dims: u32 = 2048,
            inter: u32 = 512,
            experts: u32 = 256,
            prefers_a8: bool = true,
            has_gate: bool = true,
        };
    };
    pub const Args = struct {
        values: [10]u64 = undefined,
        n: usize = 0,
        pub fn add(a: *@This(), v: anytype) void {
            a.values[a.n] = @intCast(v);
            a.n += 1;
        }
    };
    const Dim = struct { x: u32 = 1, y: u32 = 1, z: u32 = 1 };
    const Grid = struct { grid: Dim, block: Dim };
    const Call = struct { function: u32, grid: Grid, args: Args };
    var calls: [2]Call = undefined;
    var n: usize = 0;
    pub const launch = struct {
        pub fn launch(f: Function, g: Grid, _: Stream, a: *Args) !void {
            if (n == calls.len) return error.UnexpectedLaunch;
            calls[n] = .{ .function = f, .grid = g, .args = a.* };
            n += 1;
        }
    };
};
test "Qwen4 MoE decode: exactly two launches preserve pointer order, BF16 boundaries and slot grids" {
    const d: Mock.Driver = .{};
    const k: adapter.Kernels(Mock) = .{ .module = .{ .d = &d }, .gu = 101, .down = 102 };
    for ([_]u32{ 1, 8 }) |slots| {
        Mock.n = 0;
        try k.encode(.{ .d = &d }, .{}, 10, 20, 30, 40, slots);
        try std.testing.expectEqual(@as(usize, 2), Mock.n);
        for (Mock.calls, 0..) |call, i| {
            try std.testing.expectEqual(@as(u32, @intCast(101 + i)), call.function);
            try std.testing.expectEqual(slots, call.grid.grid.x);
            try std.testing.expectEqual(@as(u32, if (i == 0) 4 else 16), call.grid.grid.y);
            try std.testing.expectEqual(@as(u32, 256), call.grid.block.x);
            const expected = [_]u64{ 1, 2, 3, 4, if (i == 0) 10 else 30, 20, if (i == 0) 30 else 40, 2048, 512, 256 };
            try std.testing.expectEqualSlices(u64, &expected, &call.args.values);
        }
    }
    Mock.n = 0;
    try std.testing.expectError(error.Qwen4MoeDecodeShape, k.encode(.{ .d = &d }, .{ .prefers_a8 = false }, 10, 20, 30, 40, 8));
    try std.testing.expectError(error.Qwen4MoeDecodeShape, k.encode(.{ .d = &d }, .{}, 10, 20, 30, 40, 9));
    try std.testing.expectEqual(@as(usize, 0), Mock.n);
}

test "Qwen4 MoE decode: load predicate and encoder guard share the complete Ultra envelope" {
    const d: Mock.Driver = .{};
    const k: adapter.Kernels(Mock) = .{ .module = .{ .d = &d }, .gu = 101, .down = 102 };
    const ultra: Mock.tfq6.MoeLayer = .{};
    const shared: Mock.tfq6.MoeLayer = .{ .experts = 1 };
    const plan = adapter.Plan.load(ultra, shared, 8, true);
    try std.testing.expect(plan.useDirect(1));
    try std.testing.expectEqual(@as(u32, 8), plan.top);
    try std.testing.expect(adapter.supports(shared, 1));
    try std.testing.expect(!adapter.Plan.load(ultra, shared, 8, false).useDirect(1));
    for ([_]usize{ 0, 2, 4, 16, 128 }) |rows| try std.testing.expect(!plan.useDirect(rows));
    const bad = [_]Mock.tfq6.MoeLayer{
        .{ .dims = 0 },    .{ .inter = 0 },          .{ .dims = 2049 },      .{ .inter = 704 },
        .{ .experts = 0 }, .{ .prefers_a8 = false }, .{ .has_gate = false },
    };
    Mock.n = 0;
    for (bad) |layer| {
        try std.testing.expect(!adapter.supports(layer, 8));
        try std.testing.expect(!adapter.Plan.load(layer, shared, 8, true).useDirect(1));
        try std.testing.expect(!adapter.Plan.load(ultra, layer, 8, true).useDirect(1));
        try std.testing.expectError(error.Qwen4MoeDecodeShape, k.encode(.{ .d = &d }, layer, 10, 20, 30, 40, 8));
    }
    for ([_]u32{ 0, 9, 10 }) |slots| {
        try std.testing.expect(!adapter.supports(ultra, slots));
        try std.testing.expect(!adapter.Plan.load(ultra, shared, slots, true).useDirect(1));
        try std.testing.expectError(error.Qwen4MoeDecodeShape, k.encode(.{ .d = &d }, ultra, 10, 20, 30, 40, slots));
    }
    try std.testing.expectEqual(@as(usize, 0), Mock.n);
}
