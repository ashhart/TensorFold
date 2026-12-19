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
    shared_heads: bool = true,
    core: ?*const L.Engine = null,
    lone_holds: usize = 0, // drafts asked for in rounds of one live stream
    shared_holds: usize = 0, // and in rounds of more
    streams: [4]?*L.Stream = @splat(null),
    ends: [4]u64 = @splat(0),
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
        return .{ .depth = of(p).depth, .step_ms = 0.01, .plain_guard = false, .shared_heads = of(p).shared_heads };
    }
    fn end(d: *Drafter, s: *L.Stream) !*u64 {
        for (&d.streams, &d.ends) |*k, *e| {
            if (k.* == null) k.* = s;
            if (k.* == s) return e;
        }
        return error.TooManyStreams;
    }
    fn open(p: *anyopaque, s: *L.Stream) !void {
        (try of(p).end(s)).* = 0;
    }
    fn absorb(p: *anyopaque, items: []const L.drafter.Absorb) !void {
        const d = of(p);
        for (items) |item| {
            const e = try d.end(item.stream);
            try t.expect(item.start <= e.*);
            try t.expectEqual(@as(usize, item.features.rows), item.follow.len);
            e.* = item.start + item.features.rows;
            d.absorbed += item.features.rows;
        }
    }
    fn hold(p: *anyopaque, items: []const L.drafter.Hold) !void {
        const d = of(p);
        for (items) |item| {
            d.count = item.depth;
            if (item.depth > 0) {
                if (d.core.?.alone) d.lone_holds += 1 else d.shared_holds += 1;
            }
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
    var holds: Holds = .{};
    const out = try replies(1, drafts, depth, pattern, true, &holds);
    defer a.free(out);
    return out[0];
}

const Holds = struct { lone: usize = 0, shared: usize = 0 };

/// `streams` replies to one prompt decoded together; `shared_heads` false is the Qwen4 MTP head's default.
fn replies(streams: usize, drafts: bool, depth: u32, pattern: u32, shared_heads: bool, holds: *Holds) ![][]u32 {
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
    const e = try E.open(a, t.io, path, &b, .{ .capacity = 64, .window = 8, .streams = streams, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    var drafter: Drafter = .{ .depth = depth, .tap = adapter.finalTap(), .pattern = pattern, .shared_heads = shared_heads };
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), .{ .ptr = &drafter, .vtable = &Drafter.vtable });
    defer wrap.deinit();
    var config = try L.Config.init(a, wrap.facts(adapter.facts()), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, wrap.backend(), clock.clock());
    defer core.deinit();
    drafter.core = &core;
    const ss = try m.alloc(L.Stream, streams);
    for (ss, 0..) |*s, i| s.* = try L.Stream.init(a, .{ .id = "abcd"[i..][0..1], .prompt = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, .max_new = 24, .drafts = drafts });
    defer for (ss) |*s| s.deinit(a);
    for (ss) |*s| try core.addStream(s);
    var steps: usize = 0;
    while (core.activeCount() > 0) : (steps += 1) {
        try t.expect(steps < 64 * streams);
        try core.step();
    }
    if (drafts) try t.expect(drafter.absorbed >= ss[0].prompt_len - 1);
    if (drafts and streams == 1) try t.expect(ss[0].drafted > 0);
    holds.* = .{ .lone = drafter.lone_holds, .shared = drafter.shared_holds };
    const out = try a.alloc([]u32, streams);
    for (out, ss) |*o, *s| o.* = try a.dupe(u32, s.emitted());
    return out;
}

fn free(out: [][]u32) void {
    for (out) |o| a.free(o);
    a.free(out);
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

test "Qwen4 drafted lanes: by default a round of two or four live streams asks for no drafts, one stream does" {
    const plain = try reply(false, 1, 0);
    defer a.free(plain);
    for ([_]usize{ 1, 2, 4 }) |streams| for ([_]u32{ 0x7fffffff, 0x12345678 }) |pattern| {
        var holds: Holds = .{};
        const out = try replies(streams, true, 4, pattern, false, &holds);
        defer free(out);
        for (out) |o| try t.expectEqualSlices(u32, plain, o);
        try t.expectEqual(@as(usize, 0), holds.shared);
        if (streams == 1) try t.expect(holds.lone > 0);
    };
}

test "Qwen4 drafted lanes: an explicit depth drafts at four live streams, replies unchanged" {
    const plain = try reply(false, 1, 0);
    defer a.free(plain);
    for ([_]u32{ 0x7fffffff, 0x12345678 }) |pattern| {
        var holds: Holds = .{};
        const out = try replies(4, true, 4, pattern, true, &holds);
        defer free(out);
        for (out) |o| try t.expectEqualSlices(u32, plain, o);
        try t.expect(holds.shared > 0);
    }
}

test "Qwen4 drafted lanes: unpriced host-sync MTP defaults lone-only and keeps shared_heads false at explicit depth" {
    const M = @import("mtp_drafter.zig").Drafter(E, A, L);
    const nh = @import("native_host.zig");
    const cfg = @import("config.zig");
    var mem: std.heap.ArenaAllocator = .init(a);
    defer mem.deinit();
    const m = mem.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const text = try @import("mtp_fixture.zig").native(m, "\"mtp_num_hidden_layers\": 1");
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, text, &p);
    defer c.deinit();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").writeRouted(tmp.dir, t.io, m, &c, true);
    const path = try std.fmt.allocPrint(m, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var b: support.B = .{};
    const e = try E.open(a, t.io, path, &b, .{ .capacity = 64, .window = 8, .streams = 4, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, 4, e.o.window, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    try t.expect(head.lone_only);
    try t.expect(!head.drafter().facts().shared_heads);
    const target_facts = adapter.facts();
    for ([_]?u32{ null, 1, 4, 15 }) |depth| for ([_]@import("native_admission.zig").Backend{ .cuda, .metal }) |kind| {
        head.lone_only = false;
        nh.configureMtp(head, target_facts, depth, kind);
        try t.expect(head.lone_only);
        try t.expect(!head.drafter().facts().shared_heads);
    };
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), head.drafter());
    defer wrap.deinit();
    var wide_facts = wrap.facts(target_facts);
    wide_facts.max_streams = 16;
    wide_facts.streams_exact = true;
    try t.expect(!wide_facts.shared_heads);
    var wide_cfg = try L.Config.init(a, wide_facts, 8, 7);
    defer wide_cfg.deinit(a);
    try wide_cfg.checkSharedPrices();
    wide_facts.shared_heads = true;
    var forced_cfg = try L.Config.init(a, wide_facts, 8, 7);
    defer forced_cfg.deinit(a);
    try t.expectError(error.UnpricedSharedDrafts, forced_cfg.checkSharedPrices());
}

test "Qwen4 drafted lanes: configureMtp keeps concurrent rounds plain while lone rounds still draft" {
    const nh = @import("native_host.zig");
    const prices = [_]L.config.Cost{.{ .width = 1, .ms = 1 }};
    const Fake = struct { lone_only: bool = false };
    const plain = try reply(false, 1, 0);
    defer a.free(plain);
    var unpriced: Fake = .{};
    nh.configureMtp(&unpriced, L.Model{}, 4, .cuda);
    try t.expect(unpriced.lone_only);
    for ([_]usize{ 1, 4 }) |streams| {
        var holds: Holds = .{};
        const out = try replies(streams, true, 4, 0x7fffffff, !unpriced.lone_only, &holds);
        defer free(out);
        for (out) |o| try t.expectEqualSlices(u32, plain, o);
        try t.expectEqual(@as(usize, 0), holds.shared);
        if (streams == 1) try t.expect(holds.lone > 0);
    }
    var lone_priced: Fake = .{};
    nh.configureMtp(&lone_priced, L.Model{ .window_costs = &prices, .window_costs_lone = true }, 4, .cuda);
    try t.expect(lone_priced.lone_only);
    var shared_priced: Fake = .{};
    nh.configureMtp(&shared_priced, L.Model{ .shared_costs = &prices }, 4, .cuda);
    try t.expect(!shared_priced.lone_only);
    nh.configureMtp(&shared_priced, L.Model{ .shared_costs = &prices }, null, .cuda);
    try t.expect(shared_priced.lone_only);
}
