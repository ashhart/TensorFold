const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Reason = api.Reason;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;

test "fair-share accounting: a piece's GPU time is charged to piece_s, not to the decode step" {
    try run(false);
}

test "a failed mixed-round synchronization ends the writer and the pending prompt" {
    try run(true);
}

fn run(fail_sync: bool) !void {
    // The fake queues 40 ms for each piece, spends 60 ms on the final and 10 ms on decode.
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    // Only the fake GPU advances this clock so host scheduling jitter cannot change work attribution.
    const Time = struct {
        var ns = std.atomic.Value(i64).init(0);
        fn now(_: ?*anyopaque, _: std.Io.Clock) std.Io.Timestamp {
            return .fromNanoseconds(ns.load(.monotonic));
        }
        fn advance(_: ?*anyopaque, timeout: std.Io.Timeout) std.Io.Cancelable!void {
            _ = ns.fetchAdd(@intCast(timeout.duration.raw.nanoseconds), .monotonic);
        }
    };
    Time.ns.store(0, .monotonic);
    var host_vtable = std.testing.io.vtable.*;
    host_vtable.now = Time.now;
    const host_io: std.Io = .{ .vtable = &host_vtable, .userdata = std.testing.io.userdata };
    var gpu_vtable = host_vtable;
    gpu_vtable.sleep = Time.advance;
    const gpu_io: std.Io = .{ .vtable = &gpu_vtable, .userdata = host_io.userdata };
    var target: lanes.fake.Fake = .{ .gpa = gpa, .piece_wait_ms = 40, .step_wait_ms = 10, .final_wait_ms = 60, .wait_io = gpu_io };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.pieceBackend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, host_io, &core, .{ .lanes = 2 });
    const Plan = struct {
        const Seq = struct { key: usize, n: u64, done: u64 = 0, decoding: bool = false };
        seqs: std.ArrayList(Seq) = .empty,
        target: *lanes.fake.Fake,
        fail_sync: bool,
        piece_beside_decode: bool = false,
        mixed_rounds: u32 = 0,
        mixed_piece_s: f64 = 0,
        mixed_decode_s: f64 = 0,
        most_piece_s: f64 = 0,
        most_decode_s: f64 = 0,
        fn self(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn beginAdmit(_: *anyopaque) void {}
        fn admit(ctx: *anyopaque, ask: api.Rounds.Ask, _: *[]const u8) api.Rounds.Verdict {
            const p = self(ctx);
            for (p.seqs.items) |x| if (!x.decoding) return .{ .wait = .engine_busy };
            p.seqs.append(gpa, .{ .key = ask.key, .n = ask.prompt.len }) catch return .refuse;
            return .admit;
        }
        fn admitted(_: *anyopaque) anyerror!void {}
        fn arm(_: *anyopaque, _: usize) void {}
        fn began(_: *anyopaque, _: usize, _: bool) void {}
        fn plan(ctx: *anyopaque, pieces: *std.ArrayList(api.Rounds.Piece), finals: *std.ArrayList(usize)) anyerror!void {
            const p = self(ctx);
            pieces.clearRetainingCapacity();
            finals.clearRetainingCapacity();
            var decoding = false;
            for (p.seqs.items) |x| decoding = decoding or x.decoding;
            p.piece_beside_decode = false;
            for (p.seqs.items) |*x| if (!x.decoding) {
                if (x.done < x.n - 1) {
                    const end = @min(x.done + 3, x.n - 1);
                    try pieces.append(gpa, .{ .key = x.key, .start = x.done, .end = end, .save = false });
                    x.done = end;
                    if (decoding) p.piece_beside_decode = true;
                    break; // one prompt prefills at a time
                }
            };
            for (p.seqs.items) |*x| if (!x.decoding and x.done == x.n - 1) {
                try finals.append(gpa, x.key);
                x.decoding = true;
            };
        }
        fn left(ctx: *anyopaque, key: usize) void {
            const p = self(ctx);
            for (p.seqs.items, 0..) |x, i| if (x.key == key) {
                _ = p.seqs.orderedRemove(i);
                return;
            };
        }
        fn after(ctx: *anyopaque, piece_s: f64, decode_s: f64) void {
            const p = self(ctx);
            if (p.piece_beside_decode) {
                p.mixed_rounds += 1;
                p.mixed_piece_s += piece_s;
                p.mixed_decode_s += decode_s;
                p.most_piece_s = @max(p.most_piece_s, piece_s);
                p.most_decode_s = @max(p.most_decode_s, decode_s);
            }
        }
        fn sync(ctx: *anyopaque) anyerror!void {
            if (self(ctx).fail_sync) return error.GpuFailed;
            self(ctx).target.syncPending();
        }
    };
    var pl: Plan = .{ .target = &target, .fail_sync = fail_sync };
    defer pl.seqs.deinit(gpa);
    host.rounds = .{ .ctx = &pl, .vtable = &.{ .begin_admit = Plan.beginAdmit, .admit = Plan.admit, .admitted = Plan.admitted, .arm = Plan.arm, .began = Plan.began, .plan = Plan.plan, .left = Plan.left, .after = Plan.after, .sync = Plan.sync } };
    const Box = struct {
        mutex: std.Io.Mutex = .init,
        tokens: usize = 0,
        done: ?Reason = null,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .tokens => |t| b.tokens += t.len,
                .finished => |f| b.done = f.reason,
                else => {},
            }
        }
        fn wait(b: *@This()) !Reason {
            for (0..10_000) |_| {
                b.mutex.lockUncancelable(std.testing.io);
                const d = b.done;
                b.mutex.unlock(std.testing.io);
                if (d) |r| return r;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
            return error.Timeout;
        }
    };
    const p1 = [_]u32{ 3, 1, 4, 1 };
    const p2 = [_]u32{ 2, 7, 1, 8, 2, 8, 4 };
    var b1: Box = .{};
    var b2: Box = .{};
    const r1: Request = .{ .prompt = &p1, .max_tokens = 40 };
    const r2: Request = .{ .prompt = &p2, .max_tokens = 12 };
    const e = host.engine();
    try e.submit(1, &r1, .{ .ctx = &b1, .event = Box.event });
    try e.submit(2, &r2, .{ .ctx = &b2, .event = Box.event });
    try host.start();
    {
        errdefer host.stop();
        const reason: Reason = if (fail_sync) .failed else .length;
        try std.testing.expectEqual(reason, try b1.wait());
        try std.testing.expectEqual(reason, try b2.wait());
    }
    host.stop();
    try std.testing.expectEqual(@as(usize, 0), pl.seqs.items.len);
    if (fail_sync) return;
    try std.testing.expect(pl.mixed_rounds >= 2);
    const avg_piece = pl.mixed_piece_s / @as(f64, @floatFromInt(pl.mixed_rounds));
    const avg_decode = pl.mixed_decode_s / @as(f64, @floatFromInt(pl.mixed_rounds));
    // without the wait piece_s is ~ 0 and the decode step is charged the piece's 40 ms
    try std.testing.expect(avg_piece > 0.035);
    try std.testing.expect(avg_piece > avg_decode);
    // the round of the last piece: its 40 ms and the last pass's 60 ms; charged to decode_s they would pay off the debt
    try std.testing.expect(pl.most_piece_s > 0.095);
    try std.testing.expect(pl.most_decode_s < 0.055);
    try std.testing.expectEqual(@as(usize, 40), b1.tokens);
    try std.testing.expectEqual(@as(usize, 12), b2.tokens);
}
