//! TENSORFOLD_PREFILL_POLICY=unified on a host: one row budget a round, a whole chunk's debt, the same tokens.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const ends = @import("lane_host_end.zig");
const fill = @import("lane_host_fill.zig");
const unified = @import("lane_host_unified.zig");
const t = std.testing;

/// The fake target with prompt steps of exactly the rows asked for, or of `chunk` rows when none are.
const Steps = struct {
    target: lanes.fake.Fake,
    table: lanes.backend.Backend.VTable = undefined,
    chunk: u32 = 4096,
    cancels: bool = false, // each step finds its request cancelled
    sink: api.Sink = undefined,
    calls: [64]Call = undefined,
    n: usize = 0,

    const Call = struct { cap: u32, rows: u32 };

    fn backend(x: *Steps, invariant: bool) lanes.backend.Backend {
        x.table = x.target.stepped().vtable.*;
        x.table.prefill_step = step;
        return .{ .ptr = &x.target, .vtable = &x.table, .chunk_invariant = invariant };
    }

    fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) anyerror!bool {
        const target: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        const x: *Steps = @fieldParentPtr("target", target);
        if (x.cancels) return error.Cancelled;
        const len: u32 = @intCast(s.prompt_len);
        const at = s.fill_at.load(.monotonic);
        const rows = @min(len - at, if (max_rows == 0) x.chunk else max_rows);
        x.calls[x.n] = .{ .cap = max_rows, .rows = rows };
        x.n += 1;
        s.fill_at.store(at + rows, .monotonic);
        if (at + rows < len) return false;
        try x.target.stepped().vtable.prefill(ptr, s);
        return true;
    }

    /// The prompt rows of the calls since the last look, which it forgets.
    fn take(x: *Steps) u32 {
        var rows: u32 = 0;
        for (x.calls[0..x.n]) |c| rows += c.rows;
        x.n = 0;
        return rows;
    }
};

const Setup = struct {
    invariant: bool = true,
    chunk: u32 = 4096,
    decoders: u32 = 1,
    longs: []const u32,
    share: fill.Share = .{ .policy = .unified, .tokens = 1024 },
    replies: bool = false, // run every reply to its end instead of `body`
};

const reply = 12;

/// Each request's tokens, by its number.
const Sink = struct {
    tokens: [8][reply]u32 = undefined,
    n: [8]usize = @splat(0),
    over: usize = 0,

    fn event(ctx: *anyopaque, id: api.Id, e: *const api.Event) void {
        const s: *Sink = @ptrCast(@alignCast(ctx));
        switch (e.*) {
            .tokens => |tokens| for (tokens) |token| {
                s.tokens[@intCast(id)][s.n[@intCast(id)]] = token;
                s.n[@intCast(id)] += 1;
            },
            .finished => s.over += 1,
            else => {},
        }
    }
};

/// A host with live decoders and the long prompts admitted in order; `body` runs visits.
fn withHost(setup: Setup, out: *Sink, comptime body: fn (*LaneHost, *Steps) anyerror!void) !void {
    const gpa = t.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var steps: Steps = .{ .target = .{ .gpa = gpa }, .chunk = setup.chunk };
    defer steps.target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, steps.backend(setup.invariant), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 6 });
    defer {
        ends.closeAll(&host);
        host.stop();
    }
    const sink: api.Sink = .{ .ctx = out, .event = Sink.event };
    var prompts: [6][5000]u32 = undefined;
    var requests: [6]api.Request = undefined;
    for (0..setup.decoders + setup.longs.len) |i| {
        const live = i < setup.decoders;
        const len = if (live) 4 + i else setup.longs[i - setup.decoders];
        for (&prompts[i], 0..) |*token, k| token.* = @intCast((k * (i + 3)) % 89 + 2);
        requests[i] = .{ .prompt = prompts[i][0..len], .max_tokens = reply, .drafts = i == 1 };
        try host.engine().submit(@intCast(i), &requests[i], sink);
        try t.expect(host.admitOne());
        if (live) while (host.filling.items.len > 0) fill.run(&host);
    }
    try t.expectEqual(setup.decoders, fill.runnable(&host));
    steps.n = 0;
    steps.sink = sink;
    host.share = setup.share;
    host.share.counted = host.load.prefill_compute;
    if (!setup.replies) return body(&host, &steps);
    for (0..400) |_| {
        ends.takeCancels(&host);
        while (host.admitOne()) {}
        fill.run(&host);
        steps.n = 0;
        try core.sweep();
        ends.deliverPending(&host);
        if (core.activeCount() > 0) try core.step();
        ends.deliverPending(&host);
        if (out.over == setup.decoders + setup.longs.len) return;
    }
    return error.NeverFinished;
}

fn nothing(_: *LaneHost, _: *Steps) anyerror!void {}

test "unified: decode rows, held drafts and prompt rows add up to the budget, the fewest rows left first" {
    var sink: Sink = .{};
    try withHost(.{ .decoders = 2, .longs = &.{ 3000, 1500, 700 } }, &sink, struct {
        fn body(h: *LaneHost, x: *Steps) anyerror!void {
            h.core.live.items[0].next = .{ .count = 3 };
            try t.expectEqual(5, unified.decodeRows(h));
            fill.run(h);
            try t.expectEqual(Steps.Call{ .cap = 960, .rows = 700 }, x.calls[0]); // 1024 - 5, in whole 64s
            try t.expectEqual(Steps.Call{ .cap = 256, .rows = 256 }, x.calls[1]); // 1019 - 700 - its first decode
            for (0..6) |_| {
                try t.expectEqual(1024, x.take() + unified.decodeRows(h) + h.share.book.left);
                try t.expect(h.share.book.left < 256 or h.filling.items.len == 0);
                try t.expectEqual(0, h.share.book.owed);
                try t.expectEqual(0, h.share.call_rows); // no cap outlives its call
                try t.expectEqual(0, h.share.debt_ns); // and no time is owed
                fill.run(h);
            }
            try t.expectEqual(0, h.filling.items.len);
            h.share.book.owed = 700;
            fill.run(h); // no prompt waits, so this round pays all of it
            try t.expectEqual(0, h.share.book.owed);
            h.core.live.items[0].next = null;
        }
    }.body);
}

test "unified: a round starts no step with under a quarter left, and counts no paused reply or second forward" {
    var sink: Sink = .{};
    try withHost(.{ .decoders = 2, .longs = &.{ 3000, 900 } }, &sink, struct {
        fn body(h: *LaneHost, x: *Steps) anyerror!void {
            const first = h.core.live.items[0];
            first.next = .{ .count = 90 };
            try t.expectEqual(h.core.cfg.batch_rows, unified.decodeRows(h));
            first.next = null;
            first.paused = true;
            try t.expectEqual(1, unified.decodeRows(h));
            fill.run(h);
            try t.expectEqual(1, x.n); // 1023 - 900 - 1 leaves 122 rows, too few for the long prompt's next step
            try t.expectEqual(900, x.take());
            first.paused = false;
            h.share.tokens = 64; // the smallest budget: three decode rows leave 61, and prompts get 64
            fill.run(h);
            try t.expectEqual(1, x.n);
            try t.expectEqual(Steps.Call{ .cap = 64, .rows = 64 }, x.calls[0]);
        }
    }.body);
}

test "unified: a family that cuts its own chunks runs one whole, and later rounds pay the rows over the budget" {
    var sink: Sink = .{};
    try withHost(.{ .invariant = false, .chunk = 2048, .longs = &.{5000} }, &sink, struct {
        fn body(h: *LaneHost, x: *Steps) anyerror!void {
            const want = [_]u32{ 2048, 0, 2048, 0, 904, 0 };
            const owed = [_]u64{ 1025, 2, 1027, 4, 0, 0 };
            for (want, owed) |rows, debt| {
                fill.run(h);
                for (x.calls[0..x.n]) |c| try t.expectEqual(0, c.cap); // its own cut: a cap could change its bits
                try t.expectEqual(rows, x.take());
                try t.expectEqual(debt, h.share.book.owed);
            }
        }
    }.body);
}

test "unified: with nothing decoding a visit is one step at the engine's own cut, and no debt stays" {
    var sink: Sink = .{};
    try withHost(.{ .decoders = 0, .longs = &.{ 5000, 300 } }, &sink, struct {
        fn body(h: *LaneHost, x: *Steps) anyerror!void {
            h.share.book.owed = 9000; // owed to replies that ended
            fill.run(h);
            try t.expectEqual(1, x.n);
            try t.expectEqual(Steps.Call{ .cap = 0, .rows = 300 }, x.calls[0]);
            try t.expectEqual(0, h.share.book.owed);
            _ = x.take();
            fill.run(h); // the short one decodes now, so the long one gets what the budget leaves
            try t.expectEqual(960, x.take());
        }
    }.body);
}

test "unified: a step that cannot tell its rows spends what the round has left" {
    var sink: Sink = .{};
    try withHost(.{ .longs = &.{ 3000, 3000 } }, &sink, struct {
        fn body(h: *LaneHost, x: *Steps) anyerror!void {
            x.table.reports_fill = false;
            for ([_]u32{ 960, 960, 960, 120 }) |rows| {
                fill.run(h);
                try t.expectEqual(1, x.n);
                try t.expectEqual(rows, x.take());
                try t.expectEqualDeep(@TypeOf(h.share.book){}, h.share.book);
            }
        }
    }.body);
}

test "unified: a prompt cancelled in its step owes nothing for the rows it never ran" {
    var sink: Sink = .{};
    try withHost(.{ .longs = &.{ 5000, 3000 } }, &sink, struct {
        fn body(h: *LaneHost, x: *Steps) anyerror!void {
            x.cancels = true;
            fill.run(h);
            try t.expectEqual(1, h.filling.items.len);
            try t.expectEqual(0, h.share.book.left); // how far it got is unknown, so the round ends
            try t.expectEqual(0, h.share.book.owed);
            x.cancels = false;
            fill.run(h);
            try t.expectEqual(960, x.take()); // the other prompt's step
        }
    }.body);
}

const short_prompt: [200]u32 = @splat(7);
const short: api.Request = .{ .prompt = &short_prompt, .max_tokens = reply, .drafts = false };
const long_prompt: [2000]u32 = @splat(9);
const long: api.Request = .{ .prompt = &long_prompt, .max_tokens = reply, .drafts = false };

/// Two short prompts queued under `id` and the number after it, for one pass at the next admission.
fn queuePair(h: *LaneHost, x: *Steps, id: api.Id) !void {
    x.table.prefill_many = x.target.batchedSteps().vtable.prefill_many;
    x.table.many_rows = 512;
    try h.engine().submit(id, &short, x.sink);
    try h.engine().submit(id + 1, &short, x.sink);
}

test "unified: rows that ran at admission while no prompt waited are not charged to a later one" {
    var sink: Sink = .{};
    try withHost(.{ .longs = &.{} }, &sink, struct {
        fn body(h: *LaneHost, x: *Steps) anyerror!void {
            try queuePair(h, x, 1);
            while (h.admitOne()) {}
            try t.expectEqual(1, x.target.many_passes);
            fill.run(h); // no prompt waits
            try h.engine().submit(3, &long, x.sink);
            while (h.admitOne()) {}
            fill.run(h);
            try t.expectEqual(960, x.take()); // 1024 - 3, in whole 64s
        }
    }.body);
}

test "unified: short prompts that run together at admission come out of the same budget" {
    var sink: Sink = .{};
    try withHost(.{ .longs = &.{5000} }, &sink, struct {
        fn body(h: *LaneHost, x: *Steps) anyerror!void {
            try queuePair(h, x, 2);
            while (h.admitOne()) {} // the host's loop does this before its prompt steps
            fill.run(h);
            try t.expectEqual(576, x.take()); // 1024 - 3 - 2 x 200, in whole 64s
            try queuePair(h, x, 4);
            fill.run(h); // these run after the round's one step
            try t.expectEqual(960, x.take());
            try t.expectEqual(2, x.target.many_passes);
            try t.expectEqual(0, h.share.book.left);
            try t.expectEqual(0, h.share.book.owed); // the 341 rows past the budget are not
        }
    }.body);
}

test "unified: a waiting prompt gets its quarter of every round, however many rows ran at admission" {
    var sink: Sink = .{};
    try withHost(.{ .longs = &.{5000} }, &sink, struct {
        fn body(h: *LaneHost, x: *Steps) anyerror!void {
            for ([_]api.Id{ 2, 4 }) |id| {
                try queuePair(h, x, id);
                while (h.admitOne()) {}
            }
            try t.expectEqual(2, x.target.many_passes);
            fill.run(h);
            try t.expectEqual(256, x.take()); // 1024 - 5 - 4 x 200 leaves 219
            fill.run(h);
            try t.expectEqual(960, x.take()); // and the next round owes nothing for them
        }
    }.body);
}

test "unified: every reply has the tokens the default order gives it, at any budget and with either kind of family" {
    const longs = [_]u32{ 1200, 90, 2600, 700 };
    var want: Sink = .{};
    try withHost(.{ .decoders = 2, .longs = &longs, .share = .{}, .replies = true }, &want, nothing);
    for (want.n[0..6]) |n| try t.expectEqual(reply, n);
    for ([_]u32{ 64, 333, 1024, 16384 }) |tokens| for ([_]bool{ true, false }) |invariant| {
        var got: Sink = .{};
        const setup: Setup = .{
            .invariant = invariant,
            .chunk = 512,
            .decoders = 2,
            .longs = &longs,
            .share = .{ .policy = .unified, .tokens = tokens },
            .replies = true,
        };
        try withHost(setup, &got, nothing);
        for (want.tokens[0..6], got.tokens[0..6], got.n[0..6]) |a, b, n| {
            try t.expectEqual(reply, n);
            try t.expectEqualSlices(u32, &a, &b);
        }
    };
}
