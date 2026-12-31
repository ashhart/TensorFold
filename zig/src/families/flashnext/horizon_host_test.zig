//! A failed read under the real host: the requests it ends, those that go on, and what the freed slots serve next.
const std = @import("std");
const api = @import("../../core/engine_api.zig");
const folder = @import("horizon_folder.zig");
const rig = @import("horizon_rig.zig");
const Page = @import("horizon_page.zig").Page;
const WINDOW = rig.WINDOW;
const testing = std.testing;

/// A host over the rig's sessions. Its events run on the rounds' thread, so a test looks and acts there.
const Served = struct {
    g: rig.Rig = undefined,
    host: api.LaneHost = undefined,
    requests: []const api.Request, // number `n` is at `n - 1`
    act: *const fn (*Served, u64, *const api.Event) anyerror!void,
    replies: [8]Reply = @splat(.{}),
    unread: std.atomic.Value(u32) = .init(0), // tokens a slow reader has waiting
    damaged: bool = false, // a file has lost its rows
    wrong: ?anyerror = null, // the first error of `act`
    over: std.atomic.Value(usize) = .init(0), // replies that ended

    const Reply = struct { asked: bool = false, tokens: usize = 0, reason: ?api.Reason = null, lost: bool = false };

    /// Serves `first` requests at once and those `act` adds, until `all` have ended; then looks at what is left.
    fn run(x: *Served, slots: usize, first: usize, all: usize) !void {
        const level = folder.quiet();
        defer testing.log_level = level;
        try x.g.init(slots);
        defer x.g.deinit();
        x.g.b.fill_grows = true;
        x.host = api.LaneHost.init(testing.allocator, testing.io, &x.g.core, .{ .lanes = @intCast(slots) });
        {
            try x.host.start();
            defer x.host.stop();
            for (1..first + 1) |n| try x.submit(n);
            const began = std.Io.Clock.awake.now(testing.io);
            while (x.over.load(.acquire) < all) {
                if (began.durationTo(std.Io.Clock.awake.now(testing.io)).toNanoseconds() > 30 * std.time.ns_per_s) return error.RequestTimedOut;
                std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
        if (x.wrong) |e| return e;
        _ = try x.g.launches(); // every row read was its own conversation's
        try x.g.expectIdle();
        try testing.expect(x.g.b.by.count() == 0 and x.g.b.filling.count() == 0);
        for (0..slots) |i| try x.g.expectFree(i);
    }

    fn submit(x: *Served, n: u64) !void {
        if (x.replies[n].asked) return;
        x.replies[n].asked = true;
        try x.host.engine().submit(n, &x.requests[n - 1], .{ .ctx = x, .event = event });
    }

    fn event(ctx: *anyopaque, n: api.Id, e: *const api.Event) void {
        const x: *Served = @ptrCast(@alignCast(ctx));
        const r = &x.replies[n];
        switch (e.*) {
            .tokens => |ids| r.tokens += ids.len,
            .finished => |end| {
                r.reason = end.reason;
                r.lost = std.mem.eql(u8, end.message, "HorizonRead");
                if (r.lost) x.g.forget();
            },
            else => {},
        }
        x.act(x, n, e) catch |err| {
            x.wrong = x.wrong orelse err;
        };
        if (r.reason != null) _ = x.over.fetchAdd(1, .release);
    }

    fn job(x: *Served, n: u64) ?*api.LaneHost.Job {
        for ([_][]const *api.LaneHost.Job{ x.host.admitted.items, x.host.filling.items }) |jobs| for (jobs) |j| if (j.id == n) return j;
        return null;
    }

    fn page(x: *Served, n: u64) *Page {
        return &x.g.sessions[x.g.b.by.get(&x.job(n).?.stream).?].m.horizon.?.page;
    }

    fn expectWhole(x: *Served, n: u64) !void {
        try testing.expectEqual(api.Reason.length, x.replies[n].reason.?);
        try testing.expectEqual(@as(usize, x.requests[n - 1].max_tokens), x.replies[n].tokens);
    }

    fn expectLost(x: *Served, n: u64) !void {
        try testing.expect(x.replies[n].reason == .failed and x.replies[n].lost);
        try testing.expect(x.replies[n].tokens < x.requests[n - 1].max_tokens);
    }
};

const whole: api.Request = .{ .prompt = rig.text[0..WINDOW], .max_tokens = 4, .drafts = false }; // spills at once

test "horizon: a failed read ends every reply being written, a paused one too, and no prompt being read" {
    if (comptime !rig.recording) return error.SkipZigTest;
    const plan = struct {
        fn act(x: *Served, n: u64, e: *const api.Event) !void {
            switch (e.*) {
                .tokens => if (n < 4) {
                    for (x.replies[1..4]) |r| if (r.tokens < 3) return;
                    x.unread.store(x.host.unread_limits.limit, .monotonic); // the third is held from its next turn
                    try x.submit(4);
                },
                .progress => if (!x.damaged) { // the fourth is being read
                    try testing.expect(x.job(3).?.stream.paused and !x.job(2).?.stream.paused);
                    try testing.expect(x.page(2).from > 0);
                    try x.page(2).file.truncate();
                    x.damaged = true;
                },
                .finished => if (n < 4) {
                    try testing.expect(x.damaged and x.g.b.filling.count() == 1);
                    for (x.replies[1..4]) |r| if (r.reason == null) return;
                    for (5..8) |next| try x.submit(next); // one for each slot they had
                },
                else => {},
            }
        }
    };
    var long = whole;
    long.max_tokens = 1000;
    var requests = [_]api.Request{ long, long, long, .{ .prompt = rig.text[0..1000], .max_tokens = 4, .drafts = false, .return_progress = true }, whole, whole, whole };
    var x: Served = .{ .requests = &requests, .act = plan.act };
    requests[2].unread = &x.unread;
    try x.run(4, 3, 7);
    for (1..4) |n| try x.expectLost(n);
    for (4..8) |n| try x.expectWhole(n);
}

test "horizon: a failed read of a prompt ends that prompt alone" {
    if (comptime !rig.recording) return error.SkipZigTest;
    const plan = struct {
        fn act(x: *Served, n: u64, e: *const api.Event) !void {
            switch (e.*) {
                .tokens => if (n == 1) try x.submit(2),
                .progress => |p| if (!x.damaged and p.done > WINDOW) {
                    try testing.expect(p.done < p.total and x.page(2).from > 0);
                    try x.page(2).file.truncate();
                    x.damaged = true;
                },
                .finished => {
                    try testing.expect(x.damaged);
                    if (n != 1) try testing.expectEqual(null, x.replies[1].reason); // it writes beside both
                    if (n == 2) try x.submit(3); // in the slot the second had
                },
                else => {},
            }
        }
    };
    const requests = [_]api.Request{
        .{ .prompt = rig.text[0..600], .max_tokens = 400, .drafts = false },
        .{ .prompt = rig.text[0 .. WINDOW + 900], .max_tokens = 4, .drafts = false, .return_progress = true },
        whole,
    };
    var x: Served = .{ .requests = &requests, .act = plan.act };
    try x.run(2, 1, 3);
    try x.expectWhole(1);
    try x.expectLost(2);
    try x.expectWhole(3);
}
