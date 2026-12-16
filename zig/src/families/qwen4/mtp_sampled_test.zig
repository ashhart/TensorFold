//! The MTP head on sampled streams: each draft is the target's own keyed draw at the row that verifies it.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const cfg = @import("config.zig");
const support = @import("engine_test.zig");
const fx = @import("mtp_drafter_test.zig");
const E = fx.E;

/// A sampled row's pick: never 0, the argmax of this engine's zero logits, so a greedy draft never lands.
fn keyed(seed: u64, position: u64) u32 {
    return @intCast(1 + (seed +% position *% 5) % 13);
}

/// The target's drawer, keyed by position and seed only; it logs the draws made inside a hold.
const D = struct {
    rows: usize = 16,
    out: [256]u32 = @splat(0),
    in_hold: bool = false,
    hold_positions: std.ArrayList(u64) = .empty,
    hold_bad: usize = 0, // hold draws off a single vocabulary row in the verify window, or under another rule
    want: ?L.Sampling = null,
    pub const bytes = @import("drafted_lanes_test.zig").D.bytes;
    pub fn deinitDrained(d: *D) void {
        d.hold_positions.deinit(a);
    }
    pub fn draw(d: *D, x: E.Tensor, off: usize, positions: []const u64, sampling: ?L.Sampling, bits: []const u32) !void {
        try @import("draw_inputs.zig").check(x.width, positions, sampling, bits);
        try t.expectEqual(x.rows, positions.len);
        for (positions, 0..) |position, r| d.out[off / 4 + r] = if (sampling) |s| (if (s.temperature > 0) keyed(s.seed, position) else 0) else 0;
        if (!d.in_hold) return;
        try d.hold_positions.appendSlice(a, positions);
        const same = if (sampling) |s| if (d.want) |w| std.meta.eql(s, w) else false else false;
        if (x.rows != 1 or off + 4 > d.rows * 4 or !same) d.hold_bad += 1;
    }
    pub fn read(d: *D, off: usize, out: []u32) !void {
        @memcpy(out, d.out[off / 4 ..][0..out.len]);
    }
};
const A = @import("lanes_adapter.zig").Adapter(E, D, L);
const M = @import("mtp_drafter.zig").Drafter(E, A, L);

/// Passes every call to the head; around a hold it marks the drawer and records the rows that verify its drafts.
const Watch = struct {
    inner: L.drafter.Drafter,
    d: *D,
    expected: std.ArrayList(u64) = .empty,
    drafts: std.ArrayList(u32) = .empty,
    fn of(p: *anyopaque) *Watch {
        return @ptrCast(@alignCast(p));
    }
    fn taps(p: *anyopaque) []const u32 {
        return of(p).inner.vtable.taps(of(p).inner.ptr);
    }
    fn facts(p: *anyopaque) L.drafter.Facts {
        return of(p).inner.vtable.facts(of(p).inner.ptr);
    }
    fn open(p: *anyopaque, s: *L.Stream) !void {
        return of(p).inner.vtable.open(of(p).inner.ptr, s);
    }
    fn absorb(p: *anyopaque, items: []const L.drafter.Absorb) !void {
        return of(p).inner.vtable.absorb(of(p).inner.ptr, items);
    }
    fn hold(p: *anyopaque, items: []const L.drafter.Hold) !void {
        const w = of(p);
        for (items) |item| for (0..@min(item.depth, M.max_depth)) |j| try w.expected.append(a, item.position + j);
        w.d.in_hold = true;
        defer w.d.in_hold = false;
        return w.inner.vtable.hold(w.inner.ptr, items);
    }
    fn held(p: *anyopaque, streams: []const *L.Stream, out: []const []u32) !void {
        const w = of(p);
        try w.inner.vtable.held(w.inner.ptr, streams, out);
        for (out) |o| try w.drafts.appendSlice(a, o);
    }
    fn release(p: *anyopaque, s: *L.Stream) void {
        of(p).inner.vtable.release(of(p).inner.ptr, s);
    }
    fn drafter(w: *Watch) L.drafter.Drafter {
        return .{ .kind = w.inner.kind, .ptr = w, .vtable = &.{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = held, .release = release } };
    }
    fn deinit(w: *Watch) void {
        w.expected.deinit(a);
        w.drafts.deinit(a);
    }
};

const Reply = struct {
    emitted: []u32,
    drafted: u64 = 0,
    accepted: u64 = 0,
    hold_draws: usize = 0,
    fn deinit(r: *Reply) void {
        a.free(r.emitted);
    }
};

/// One stream's reply under `sampling`: plain when `depth` is null, else drafted by the head at that depth.
fn reply(pack: *const fx.Pack, sampling: ?L.Sampling, depth: ?u32) !Reply {
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: D = .{ .want = sampling };
    defer d.deinitDrained();
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    var s = try L.Stream.init(a, .{ .id = "s", .prompt = &.{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, .max_new = 24, .drafts = depth != null, .sampling = sampling });
    defer s.deinit(a);
    var clock: L.backend.WallClock = .{ .io = t.io };
    var out: Reply = .{ .emitted = &.{} };
    if (depth) |k| {
        const head = try M.load(a, e, &adapter, k, e.o.window, std.math.maxInt(u64), &p);
        defer head.deinitDrained();
        var watch: Watch = .{ .inner = head.drafter(), .d = &d };
        defer watch.deinit();
        var wrap = try L.drafted.Drafted.init(a, adapter.backend(), watch.drafter());
        defer wrap.deinit();
        var config = try L.Config.init(a, wrap.facts(adapter.facts()), 8, 7);
        defer config.deinit(a);
        config.timed = false;
        var core = L.Engine.init(a, &config, wrap.backend(), clock.clock());
        defer core.deinit();
        try core.addStream(&s);
        while (core.activeCount() > 0) try core.step();
        try t.expect(watch.expected.items.len > 0);
        try t.expectEqual(watch.expected.items.len, watch.drafts.items.len);
        try t.expectEqual(@as(usize, 0), d.hold_bad);
        const greedy = if (sampling) |g| g.temperature <= 0 else true;
        if (greedy) {
            try t.expectEqual(@as(usize, 0), d.hold_positions.items.len);
            for (watch.drafts.items) |x| try t.expectEqual(@as(u32, 0), x);
        } else {
            try t.expectEqualSlices(u64, watch.expected.items, d.hold_positions.items);
            for (watch.drafts.items, watch.expected.items) |x, at| try t.expectEqual(keyed(sampling.?.seed, at), x);
        }
        out.hold_draws = d.hold_positions.items.len;
    } else {
        var config = try L.Config.init(a, adapter.facts(), 8, 7);
        defer config.deinit(a);
        config.timed = false;
        var core = L.Engine.init(a, &config, adapter.backend(), clock.clock());
        defer core.deinit();
        try core.addStream(&s);
        while (core.activeCount() > 0) try core.step();
    }
    out.drafted = s.drafted;
    out.accepted = s.accepted;
    out.emitted = try a.dupe(u32, s.emitted());
    return out;
}

const sampled: L.Sampling = .{ .seed = 7, .temperature = 0.8, .top_k = 0, .top_p = 1 };

test "Qwen4 MTP sampled drafts: each draft is the target's keyed draw at position + j, and lands" {
    var pack = try fx.Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    for ([_]L.Sampling{ sampled, .{ .seed = 0x7472, .temperature = 1.3, .top_k = 40, .top_p = 0.9 } }) |s| {
        var plain = try reply(&pack, s, null);
        defer plain.deinit();
        try t.expectEqual(@as(usize, 24), plain.emitted.len);
        for ([_]u32{ 1, 2, 4, 7 }) |k| {
            var drafted = try reply(&pack, s, k);
            defer drafted.deinit();
            try t.expectEqualSlices(u32, plain.emitted, drafted.emitted);
            try t.expect(drafted.drafted > 0 and drafted.hold_draws > 0);
            // only the last round's drafts past max_new may go unverified
            try t.expect(drafted.accepted + k >= drafted.drafted);
        }
    }
}

test "Qwen4 MTP sampled drafts: greedy and temperature-0 holds keep the argmax and never call the drawer" {
    var pack = try fx.Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    for ([_]?L.Sampling{ null, .{ .seed = 7, .temperature = 0, .top_k = 0, .top_p = 1 } }) |s| {
        var plain = try reply(&pack, s, null);
        defer plain.deinit();
        for ([_]u32{ 1, 3 }) |k| {
            var drafted = try reply(&pack, s, k);
            defer drafted.deinit();
            try t.expectEqualSlices(u32, plain.emitted, drafted.emitted);
            try t.expectEqual(@as(usize, 0), drafted.hold_draws);
            try t.expect(drafted.drafted > 0 and drafted.accepted + k >= drafted.drafted);
        }
    }
}
