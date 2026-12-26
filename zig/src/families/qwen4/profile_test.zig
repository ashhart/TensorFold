//! TF_QWEN4_PROFILE splits only one-row forwards, at each layer part, and the recording backend sees the same work.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const cfg = @import("config.zig");
const fake = @import("engine_test.zig");
const Profile = @import("profile.zig").Profile;
const Group = @import("profile.zig").Group;
const E = @import("engine.zig").Engine(fake.G);

fn expected(c: *const cfg.Config, out: []Group) []const Group {
    var n: usize = 0;
    out[n] = .embed;
    n += 1;
    for (0..c.layers) |i| {
        if (c.ple[i]) {
            out[n] = .ple;
            n += 1;
        }
        for ([_]Group{ .hc_attention, if (c.kinds[i] == .linear_attention) .gdn else .qsa, .hc_attention, .hc_mlp }) |g| {
            out[n] = g;
            n += 1;
        }
    }
    for ([_]Group{ .readout, .head, .draw }) |g| {
        out[n] = g;
        n += 1;
    }
    return out[0..n];
}

test "Qwen4 profile: off by default; a decode token splits at every part and queues the same operations" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const text = @embedFile("fixtures/native-dense.json");
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").write(tmp, mem, &c, false);
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var b: fake.B = .{};
    const o: @import("native_admission.zig").Options = .{ .capacity = 32, .window = 4, .streams = 2, .budget = std.math.maxInt(u64) };
    const e = try E.open(a, std.testing.io, path, &b, o, &p, fake.Loader{});
    defer e.close() catch unreachable;
    const plain = try e.lease();
    const timed = try e.lease();
    try t.expect(e.gpu.profile == null);
    try e.forward(&.{.{ .state = &plain.state, .tokens = &.{3} }}, E.NoDraw{}, &p);
    try t.expectEqual(@as(usize, 0), e.gpu.cut_count);
    // Unprofiled, each layer commits once at the recording backend's interval of one layer.
    try t.expectEqual(c.layers, e.gpu.flushes);
    const ops = e.gpu.ops;
    const order = e.gpu.order;
    e.gpu.ops = 0;
    e.gpu.order = 0;
    e.gpu.profile = .{ .every = 0 };
    try e.forward(&.{.{ .state = &timed.state, .tokens = &.{3} }}, E.NoDraw{}, &p);
    try t.expectEqual(ops, e.gpu.ops);
    try t.expectEqual(order, e.gpu.order);
    try t.expectEqual(c.layers, e.gpu.flushes);
    var want: [64]Group = undefined;
    try t.expectEqualSlices(Group, expected(&c, &want), e.gpu.cuts[0..e.gpu.cut_count]);
    try t.expectEqual(@as(usize, 2), e.gpu.submits);
    const q = &e.gpu.profile.?;
    try t.expectEqual(@as(u64, 1), q.tokens);
    try t.expect(q.current == null);
    var spans: u64 = 0;
    for (q.spans) |n| spans += n;
    try t.expectEqual(@as(u64, e.gpu.cut_count), spans);
    try t.expectEqual(@as(f64, 0.5) * @as(f64, @floatFromInt(spans)), blk: {
        var sum: f64 = 0;
        for (q.gpu) |x| sum += x;
        break :blk sum;
    });
    // A prompt window keeps its single command buffer.
    const cuts = e.gpu.cut_count;
    try e.keep(timed, 1);
    try e.forward(&.{.{ .state = &timed.state, .tokens = &.{ 5, 7 } }}, E.NoDraw{}, &p);
    try t.expectEqual(cuts, e.gpu.cut_count);
    try t.expectEqual(@as(u64, 1), q.tokens);
}

const Clock = struct {
    now: f64 = 0,
    cut: f64 = 0.25,
    fail: bool = false,
    starts: usize = 0,
    pub fn profileStart(k: *Clock) !void {
        k.starts += 1;
    }
    pub fn profileNow(k: *Clock) f64 {
        k.now += 1;
        return k.now;
    }
    pub fn profileCut(k: *Clock) !f64 {
        if (k.fail) return error.PlantedCut;
        return k.cut;
    }
};

test "Qwen4 profile: parts sum host and GPU time, wall counts between token starts, a failed cut is not counted" {
    var k: Clock = .{};
    var p: Profile = .{ .every = 0 };
    for (0..2) |_| {
        try p.enter(&k, .embed);
        try p.enter(&k, .hc_attention);
        try p.enter(&k, .hc_attention);
        try p.enter(&k, .gdn);
        try p.token(&k);
    }
    try t.expectEqual(@as(u64, 2), p.tokens);
    try t.expectEqual(@as(u64, 2), p.spans[@backingInt(Group.hc_attention)]);
    try t.expectEqual(@as(f64, 0.5), p.gpu[@backingInt(Group.gdn)]);
    try t.expectEqual(@as(f64, 2), p.host[@backingInt(Group.embed)]);
    try t.expectEqual(@as(u64, 1), p.gaps);
    try t.expectEqual(@as(f64, 6), p.wall);
    try p.enter(&k, .embed);
    k.fail = true;
    try t.expectError(error.PlantedCut, p.enter(&k, .ple));
    p.drop();
    try t.expectEqual(@as(u64, 2), p.spans[@backingInt(Group.embed)]);
    try t.expectEqual(@as(f64, 2), p.host[@backingInt(Group.embed)]);
    try t.expect(p.current == null and p.last == null);
    try t.expectEqual(@as(usize, 7), k.starts); // each part's start; the failed cut opened none
}

test "Qwen4 profile: TF_QWEN4_PROFILE is off at 0, every 64 tokens at 1, else every N" {
    const every = @import("profile.zig").every;
    try t.expectEqual(@as(?u64, null), every(0));
    try t.expectEqual(@as(?u64, 64), every(1));
    try t.expectEqual(@as(?u64, 256), every(256));
}

test "Qwen4 engine: a one-row forward stages host rows once and writes packed projections without copies" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const text = @embedFile("fixtures/native-dense.json");
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").write(tmp, mem, &c, false);
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var b: fake.B = .{};
    const o: @import("native_admission.zig").Options = .{ .capacity = 32, .window = 4, .streams = 1, .budget = std.math.maxInt(u64) };
    const e = try E.open(a, std.testing.io, path, &b, o, &p, fake.Loader{});
    defer e.close() catch unreachable;
    const slot = try e.lease();
    b.copies = 0;
    b.writes = 0;
    try e.forward(&.{.{ .state = &slot.state, .tokens = &.{3} }}, E.NoDraw{}, &p);
    // CUDA ping-pongs one row without a base copy; logits and mixer row copies remain; each PLE writes once.
    var copies: usize = if (fake.G.kind == .cuda) 1 else 2;
    for (0..c.layers) |i| copies += @as(usize, if (c.kinds[i] == .linear_attention) 2 else 0) + @intFromBool(c.ple[i]);
    try t.expectEqual(copies, b.copies);
    try t.expectEqual(1 + c.ple_count, b.writes);
}
