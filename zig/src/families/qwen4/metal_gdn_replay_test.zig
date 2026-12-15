//! Deferred DeltaNet frames, replay arguments and TF_QWEN4_GDN_DEFER over the real frame owner and layouts.
const std = @import("std");
const cfg = @import("config.zig");
const layout_ = @import("state_layout.zig");
const replay = @import("metal_gdn_replay.zig");
const frames = @import("state_test.zig");
const env = @import("sys").environment;
const t = std.testing;
const a = t.allocator;
const State = @import("state.zig").State(frames.Backend);
const defer_ = @import("state_gdn_defer.zig");
const Defer = defer_.Defer;
const Replay = defer_.Replay;

fn tiny() !cfg.Config {
    var problem: cfg.Problem = .{};
    return cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
}

fn currentIs(s: *State, value: u8) !void {
    const v = try s.current(.{ .bytes = s.layout.state_bytes });
    for (v.buffer[v.offset..][0..v.len]) |byte| try t.expectEqual(value, byte);
}

test "Qwen4 GDN deferred frames: State keeps main's shape and an unarmed record changes no keep" {
    try t.expect(!@hasField(State, "gdn_deferred") and !@hasField(State, "gdn_replay"));
    var c = try tiny();
    defer c.deinit();
    var b: frames.Backend = .{};
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer s.close() catch unreachable;
    var d: Defer = .{};
    for (0..5) |keep| {
        try d.reset(&s);
        try d.begin(&s, 4, false);
        try frames.complete(&s, &.{ 1, 2, 3, 4 });
        const copies = b.copies;
        try d.keep(&s, keep);
        try t.expectEqual(copies + 1, b.copies);
        try currentIs(&s, if (keep == 0) 0 else @intCast(17 + keep - 1));
        try t.expectEqual(@as(?Replay, null), d.take());
    }
}

test "Qwen4 GDN deferred frames: keep owes one replay of the kept rows from the base into the current frame" {
    var c = try tiny();
    defer c.deinit();
    var b: frames.Backend = .{};
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer s.close() catch unreachable;
    var d: Defer = .{};
    for (0..5) |keep| {
        try d.reset(&s);
        try d.begin(&s, 4, false);
        try d.arm(&s);
        try frames.complete(&s, &.{ 1, 2, 3, 4 });
        const copies = b.copies;
        try d.keep(&s, keep);
        try t.expectEqual(copies + 1, b.copies);
        try t.expectEqual(keep, s.pos);
        if (keep == 0) {
            try t.expectEqual(@as(?Replay, null), d.take());
            continue;
        }
        try t.expectError(error.Qwen4StateReplayPending, d.begin(&s, 1, false));
        try t.expectError(error.Qwen4StateReplayPending, d.begin(&s, 1, true));
        const owed = d.take().?;
        try t.expectEqual(Replay{ .src = 1, .dst = 0, .rows = keep }, owed);
        const range = s.layout.layers[0].conv;
        try t.expectEqual((try s.base(range)).offset - range.offset, s.layout.kv_bytes + owed.src * s.layout.state_bytes);
        try t.expectEqual((try s.current(range)).offset - range.offset, s.layout.kv_bytes + owed.dst * s.layout.state_bytes);
        try t.expectEqual(@as(?Replay, null), d.take());
        try d.begin(&s, 1, false);
        try frames.complete(&s, &.{5});
        try d.keep(&s, 1);
        try t.expectEqual(@as(?Replay, null), d.take());
    }
}

test "Qwen4 GDN deferred frames: arming needs a working run of at most 16 full rows; abort and reset drop it" {
    var c = try tiny();
    defer c.deinit();
    var b: frames.Backend = .{};
    var s = try State.open(a, &b, &c, 40, 20, std.math.maxInt(u64));
    defer s.close() catch unreachable;
    var d: Defer = .{};
    try d.reset(&s);
    try t.expectError(error.Qwen4StatePhase, d.arm(&s));
    try d.begin(&s, defer_.max_rows + 1, false);
    try t.expectError(error.Qwen4StatePhase, d.arm(&s));
    try d.abort(&s);
    try d.begin(&s, 3, true);
    try t.expectError(error.Qwen4StatePhase, d.arm(&s));
    try d.abort(&s);
    try d.begin(&s, defer_.max_rows, false);
    try d.arm(&s);
    try t.expect(d.armed);
    try d.abort(&s);
    try t.expect(!d.armed);
    try d.begin(&s, 2, false);
    try frames.complete(&s, &.{ 1, 2 });
    try t.expectError(error.Qwen4StatePhase, d.arm(&s));
    try d.keep(&s, 2);
    try t.expectEqual(@as(?Replay, null), d.take());
    try d.begin(&s, 2, false);
    try d.arm(&s);
    try frames.complete(&s, &.{ 3, 4 });
    try d.keep(&s, 1);
    try d.reset(&s);
    try t.expectEqual(@as(?Replay, null), d.take());
    try d.begin(&s, 2, false);
    try d.arm(&s);
    try frames.complete(&s, &.{ 5, 6 });
    b.fail_copy = true;
    try t.expectError(error.PlantedCopy, d.keep(&s, 2));
    b.fail_copy = false;
    try t.expectEqual(@as(?Replay, null), d.take());
    try d.reset(&s);
    try d.begin(&s, 1, false);
}

test "Qwen4 GDN deferred args: frame and layer offsets and record ordinals follow the real layout" {
    var c = try tiny();
    defer c.deinit();
    const layout = try layout_.Layout.of(&c, 32);
    const got = try replay.args(layout, 1, 0, 3, c.key_heads, c.value_heads);
    try t.expectEqual(@as(u64, layout.kv_bytes + layout.state_bytes), got.src);
    try t.expectEqual(@as(u64, layout.kv_bytes), got.dst);
    try t.expectEqual(@as(u32, 3), got.rows);
    try t.expectEqual(@as(u32, @intCast(c.key_heads)), got.nk);
    try t.expectEqual(@as(u32, @intCast(c.value_heads)), got.nv);
    var n: u32 = 0;
    for (layout.layers[0..layout.count], 0..) |l, i| {
        if (l.recurrent.bytes == 0) {
            try t.expectEqual(@as(?usize, null), replay.ordinal(layout, i));
            continue;
        }
        try t.expectEqual(@as(?usize, n), replay.ordinal(layout, i));
        try t.expectEqual(@as(u32, @intCast(l.recurrent.offset)), got.layer_off[n]);
        n += 1;
    }
    try t.expect(n > 0 and n < layout.count);
    try t.expectEqual(n, got.layers);
    for (got.layer_off[n..]) |off| try t.expectEqual(@as(u32, 0), off);
    try t.expectEqual(@as(?usize, null), replay.ordinal(layout, layout.count));
    for ([_]usize{ 0, replay.max_rows + 1 }) |rows| try t.expectError(error.Qwen4GdnShape, replay.args(layout, 1, 0, rows, c.key_heads, c.value_heads));
    try t.expectError(error.Qwen4GdnShape, replay.args(layout, 1, 0, 1, 3, c.value_heads));
}

test "Qwen4 GDN deferred args: heads must fit a record row and at most 32 layers are recorded" {
    try t.expect(replay.fits(16, 32));
    try t.expect(replay.fits(2, 4));
    for ([_][2]usize{ .{ 0, 4 }, .{ 4, 0 }, .{ 3, 4 }, .{ 17, 34 }, .{ 1, 33 }, .{ 2, 48 } }) |h| try t.expect(!replay.fits(h[0], h[1]));
    const Range = layout_.Range;
    const Fake = struct { count: usize, kv_bytes: usize, state_bytes: usize, layers: [40]struct { recurrent: Range } };
    var fake: Fake = .{ .count = 40, .kv_bytes = 64, .state_bytes = 1 << 20, .layers = @splat(.{ .recurrent = .{} }) };
    for (fake.layers[0..33], 0..) |*l, i| l.recurrent = .{ .offset = i * 256, .bytes = 256 };
    try t.expectError(error.Qwen4GdnShape, replay.args(fake, 1, 0, 1, 2, 4));
    try t.expectEqual(@as(?usize, 31), replay.ordinal(fake, 31));
    try t.expectEqual(@as(?usize, null), replay.ordinal(fake, 32));
    fake.layers[0].recurrent = .{};
    const got = try replay.args(fake, 2, 1, 16, 2, 4);
    try t.expectEqual(@as(u32, 32), got.layers);
    try t.expectEqual(@as(u32, 256), got.layer_off[0]);
    try t.expectEqual(@as(u32, 32 * 256), got.layer_off[31]);
    try t.expectEqual(@as(u64, 64 + (2 << 20)), got.src);
    try t.expectEqual(@as(u64, 64 + (1 << 20)), got.dst);
}

test "Qwen4 GDN deferred switch: TF_QWEN4_GDN_DEFER is strict 0 or 1, off when unset, and 1 is refused by name" {
    const rule = env.rule(replay.env_name);
    try t.expect(!rule.blank_default);
    try t.expectEqual(env.Scope.metal, rule.scope);
    try replay.unwired(null);
    try replay.unwired("0");
    try t.expectError(error.Qwen4GdnDeferUnwired, replay.unwired("1"));
    for ([_][]const u8{ "", " ", "2", "true", "on", " 1", "1 ", "01" }) |raw| {
        try t.expectError(error.InvalidEnvironment, replay.unwired(raw));
        try t.expectError(error.InvalidEnvironment, env.parse(replay.env_name, raw));
    }
    if (env.rawText(replay.env_name) == null) try replay.refuseUnwired();
}

test "Qwen4 GDN deferred layout: the record and replay arguments match gdn_fast_replay.metal" {
    try t.expectEqual(@as(usize, 160), @sizeOf(replay.Args));
    try t.expectEqual(@as(usize, 16), @offsetOf(replay.Args, "layer_off"));
    try t.expectEqual(@as(usize, 144), @offsetOf(replay.Args, "layers"));
    try t.expectEqual(@as(usize, replay.max_rows), defer_.max_rows);
    try t.expectEqual(@as(usize, 8 << 20), replay.record_bytes);
}

test "Qwen4 GDN deferred frames: a refused keep keeps the run armed and a valid retry still owes the replay" {
    var c = try tiny();
    defer c.deinit();
    var b: frames.Backend = .{};
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer s.close() catch unreachable;
    var d: Defer = .{};
    try d.reset(&s);
    try d.begin(&s, 4, false);
    try d.arm(&s);
    try t.expectError(error.Qwen4StatePhase, d.keep(&s, 2));
    try t.expect(d.armed and s.phase == .working);
    try frames.complete(&s, &.{ 1, 2, 3, 4 });
    const copies = b.copies;
    try t.expectError(error.Qwen4StatePhase, d.keep(&s, 5));
    try t.expect(d.armed and s.phase == .verified and b.copies == copies);
    try d.keep(&s, 3);
    try t.expect(!d.armed);
    try t.expectEqual(Replay{ .src = 1, .dst = 0, .rows = 3 }, d.take().?);
    try d.begin(&s, 2, false);
    try d.arm(&s);
    try frames.complete(&s, &.{ 5, 6 });
    b.fail_copy = true;
    try t.expectError(error.PlantedCopy, d.keep(&s, 2));
    b.fail_copy = false;
    try t.expectError(error.Qwen4StatePhase, d.keep(&s, 2));
    try d.abort(&s);
    try t.expect(!d.armed and s.phase == .ready and s.pos == 3);
    try t.expectEqual(@as(?Replay, null), d.take());
}

test "Qwen4 GDN deferred frames: a refused begin leaves the working run armed and its keep owes the replay" {
    var c = try tiny();
    defer c.deinit();
    var b: frames.Backend = .{};
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer s.close() catch unreachable;
    var d: Defer = .{};
    try d.reset(&s);
    try d.begin(&s, 4, false);
    try d.arm(&s);
    try t.expectError(error.Qwen4StatePhase, d.begin(&s, 1, false));
    try t.expectError(error.Qwen4StatePhase, d.begin(&s, 2, true));
    try t.expect(d.armed and s.phase == .working and s.rows == 4);
    try frames.complete(&s, &.{ 1, 2, 3, 4 });
    try t.expectError(error.Qwen4StatePhase, d.begin(&s, 1, false));
    try t.expect(d.armed and s.phase == .verified);
    try d.keep(&s, 4);
    try t.expectEqual(Replay{ .src = 1, .dst = 0, .rows = 4 }, d.take().?);
    for ([_]usize{ 0, 5 }) |rows| try t.expectError(error.Qwen4StateCapacity, d.begin(&s, rows, false));
    try t.expect(!d.armed and s.phase == .ready);
    try d.begin(&s, 1, false);
    try frames.complete(&s, &.{5});
    try d.keep(&s, 1);
    try t.expectEqual(@as(?Replay, null), d.take());
}

/// Counts library compiles: Kernels.load must refuse unsupported heads before compiling anything.
const Stub = struct {
    var compiles: usize = 0;
    pub const Buffer = struct {};
    pub const ResourceOptions = struct {
        pub const private: u32 = 0;
    };
    pub const CompileOptions = struct {
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Device = struct {
        id: u64 = 1,
        pub fn buffer(_: Device, _: usize, _: u32) !Buffer {
            return .{};
        }
    };
    pub const Library = struct {
        pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
            compiles += 1;
            return .{};
        }
        pub fn deinit(_: Library) void {}
    };
    pub const Pipeline = struct {
        pub fn init(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
            return .{};
        }
        pub fn deinit(_: Pipeline) void {}
        pub fn maxThreads(_: Pipeline) usize {
            return 1024;
        }
        pub fn simdWidth(_: Pipeline) usize {
            return 32;
        }
    };
};

test "Qwen4 GDN deferred args: head counts near usize overflow are refused by fits, args and load" {
    var c = try tiny();
    defer c.deinit();
    const layout = try layout_.Layout.of(&c, 32);
    const max = std.math.maxInt(usize);
    const huge = [_][2]usize{
        .{ 1, max },                       .{ max, max },
        .{ max / 256 + 1, max / 256 + 1 }, .{ 1, max / 256 + 1 },
        .{ 1, max / 16 + 1 },              .{ 1 << 63, 1 << 63 },
        .{ 17, 17 },                       .{ 1, 33 },
        .{ 16, 48 },
    };
    const K = replay.Kernels(Stub);
    for (huge) |h| {
        try t.expect(!replay.fits(h[0], h[1]));
        try t.expectError(error.Qwen4GdnShape, replay.args(layout, 1, 0, 1, h[0], h[1]));
        try t.expect(K.load(.{}, h[0], h[1], .silu) == null);
    }
    try t.expectEqual(@as(usize, 0), Stub.compiles);
    for ([_][2]usize{ .{ 16, 16 }, .{ 16, 32 }, .{ 1, 32 }, .{ 2, 4 } }) |h| {
        try t.expect(replay.fits(h[0], h[1]));
        var k = K.load(.{}, h[0], h[1], .sigmoid) orelse return error.TestUnexpectedResult;
        k.deinit();
    }
    try t.expectEqual(@as(usize, 4), Stub.compiles);
}
