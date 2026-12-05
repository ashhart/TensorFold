//! A drafter in front of the actual Qwen4 adapter: drafted replies equal plain ones at every depth and acceptance.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const support = @import("engine_test.zig");
const E = @import("engine.zig").Engine(support.G);
const Tensor = E.Tensor;

/// The target's greedy pick is a fixed function of the draw position, so a plain reply is a known sequence.
pub fn pick(position: u64) u32 {
    return @intCast(3 + (position * 7 + position / 3) % 29);
}
pub const D = struct {
    rows: usize = 16,
    out: [256]u32 = @splat(0),
    pub fn bytes(vocab: usize, rows: usize, streams: usize) !usize {
        if (vocab == 0 or rows == 0 or streams == 0) return error.BadDrawShape;
        return rows * 8 + streams * 4;
    }
    pub fn deinitDrained(_: *D) void {}
    pub fn draw(d: *D, x: Tensor, off: usize, positions: []const u64, _: ?L.Sampling, _: []const u32) !void {
        try t.expectEqual(x.rows, positions.len);
        for (positions, 0..) |position, r| d.out[off / 4 + r] = pick(position);
    }
    pub fn read(d: *D, off: usize, out: []u32) !void {
        @memcpy(out, d.out[off / 4 ..][0..out.len]);
    }
};
const A = @import("lanes_adapter.zig").Adapter(E, D, L);

/// Right at depths the pattern marks, wrong elsewhere; it records every absorb to check positions stay in order.
const Drafter = struct {
    depth: u32,
    tap: u32,
    pattern: u32,
    end: u64 = 0,
    absorbed: usize = 0,
    held: [16]u32 = undefined,
    count: u32 = 0,
    fn of(p: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(p));
    }
    fn taps(p: *anyopaque) []const u32 {
        return @as(*const [1]u32, &of(p).tap);
    }
    fn facts(p: *anyopaque) L.drafter.Facts {
        return .{ .depth = of(p).depth, .step_ms = 0.01, .plain_guard = false };
    }
    fn open(p: *anyopaque, _: *L.Stream) !void {
        of(p).end = 0;
    }
    fn absorb(p: *anyopaque, items: []const L.drafter.Absorb) !void {
        const d = of(p);
        for (items) |item| {
            try t.expect(item.start <= d.end);
            try t.expectEqual(@as(usize, item.features.rows), item.follow.len);
            d.end = item.start + item.features.rows;
            d.absorbed += item.features.rows;
        }
    }
    fn hold(p: *anyopaque, items: []const L.drafter.Hold) !void {
        const d = of(p);
        for (items) |item| {
            d.count = item.depth;
            // Draft j guesses the target's pick at the j-th position after the pending token's.
            for (0..item.depth) |j| {
                const right = (d.pattern >> @intCast((item.position + j) % 31)) & 1 == 1;
                d.held[j] = if (right) pick(item.position + j) else 0;
            }
        }
    }
    fn heldOut(p: *anyopaque, streams: []const *L.Stream, out: []const []u32) !void {
        const d = of(p);
        for (streams, out) |_, o| {
            if (o.len > d.count) return error.NotHeld;
            @memcpy(o, d.held[0..o.len]);
        }
    }
    fn release(_: *anyopaque, _: *L.Stream) void {}
    const vtable: L.drafter.Drafter.VTable = .{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = heldOut, .release = release };
};

fn reply(drafts: bool, depth: u32, pattern: u32) ![]u32 {
    var mem: std.heap.ArenaAllocator = .init(a);
    defer mem.deinit();
    const m = mem.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const text = @embedFile("fixtures/native-dense.json");
    var p: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(a, text, &p);
    defer c.deinit();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").write(tmp, m, &c, false);
    const path = try std.fmt.allocPrint(m, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var b: support.B = .{};
    const e = try E.open(a, t.io, path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    var drafter: Drafter = .{ .depth = depth, .tap = adapter.finalTap(), .pattern = pattern };
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), .{ .ptr = &drafter, .vtable = &Drafter.vtable });
    defer wrap.deinit();
    var config = try L.Config.init(a, wrap.facts(adapter.facts()), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, wrap.backend(), clock.clock());
    defer core.deinit();
    var s = try L.Stream.init(a, .{ .id = "s", .prompt = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, .max_new = 24, .drafts = drafts });
    defer s.deinit(a);
    try core.addStream(&s);
    var steps: usize = 0;
    while (core.activeCount() > 0) : (steps += 1) {
        try t.expect(steps < 64);
        try core.step();
    }
    if (drafts) {
        try t.expect(drafter.absorbed >= s.prompt_len - 1);
        try t.expect(s.drafted > 0);
    }
    return a.dupe(u32, s.emitted());
}

test "Qwen4 drafted lanes: a drafter's replies equal plain ones at every depth and acceptance pattern" {
    const plain = try reply(false, 1, 0);
    defer a.free(plain);
    try t.expectEqual(@as(usize, 24), plain.len);
    for ([_]u32{ 1, 2, 3, 4, 7 }) |depth| for ([_]u32{ 0, 0x7fffffff, 0x55555555, 0x0f0f0f0f, 0x12345678 }) |pattern| {
        const drafted = try reply(true, depth, pattern);
        defer a.free(drafted);
        try t.expectEqualSlices(u32, plain, drafted);
    };
}
