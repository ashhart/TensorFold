//! #8034: the real lane worker reports TF_ADAPTIVE_DEPTH in a reply's speculative.adaptive, alone or with the others.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const sys = @import("sys");
const a = std.testing.allocator;

const Box = struct {
    mutex: std.Io.Mutex = .init,
    done: ?api.Reason = null,
    ids: [16]u32 = undefined,
    used: usize = 0,
    stats: api.Stats = .{},

    fn event(ptr: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ptr));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (ev.*) {
            .tokens => |tokens| for (tokens) |t| {
                if (b.used < b.ids.len) b.ids[b.used] = t;
                b.used += 1;
            },
            .finished => |f| {
                b.stats = f.stats;
                b.done = f.reason;
            },
            else => {},
        }
    }

    fn wait(b: *Box) !void {
        for (0..10000) |_| {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |reason| return std.testing.expectEqual(api.Reason.length, reason);
            try std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake);
        }
        return error.WorkerTimedOut;
    }
};

const Cell = struct { depth: enum { off, env, set } = .off, vote: bool = false };

/// One greedy reply of 12 tokens on a head that misses every first draft: each verified head round moves one forecast.
fn serve(cell: Cell) !Box {
    const name = "TF_ADAPTIVE_DEPTH";
    if (cell.depth == .env) _ = sys.env.setenv(name, "1", 1) else _ = sys.env.unsetenv(name);
    const m: lanes.Model = .{ .exact_width = 8, .hidden_rows = true, .mtp = true, .shared_costs = &.{ .{ .width = 1, .ms = 1 }, .{ .width = 32, .ms = 32 } }, .speculate = true, .drafts = 7 };
    var cfg = try lanes.Config.init(a, m, 8, 7);
    defer cfg.deinit(a);
    _ = sys.env.unsetenv(name); // read once, at configuration
    if (cell.depth == .set) cfg.k.adaptive_depth = true;
    cfg.suffix_vote = cell.vote;
    var target = lanes.fake.Fake{ .gpa = a, .head_accepts = 0 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 1 });
    const prompt = [_]u32{ 5, 1, 2, 3, 4, 6, 7, 1, 2, 3, 4, 6, 8 };
    const req: api.Request = .{ .prompt = &prompt, .max_tokens = 12 };
    var box = Box{};
    try host.start();
    defer host.stop();
    try host.engine().submit(1, &req, .{ .ctx = &box, .event = Box.event });
    try box.wait();
    return box;
}

fn keepEnv(name: [:0]const u8) !?[:0]u8 {
    return if (sys.environment.rawText(name)) |raw| try a.dupeSentinel(u8, raw, 0) else null;
}

fn restoreEnv(name: [:0]const u8, old: ?[:0]u8) void {
    if (old) |raw| {
        _ = sys.env.setenv(name, raw.ptr, 1);
        a.free(raw);
    } else _ = sys.env.unsetenv(name);
}

test "adaptive depth telemetry: off leaves speculative.adaptive absent, and its tokens are the same with it on" {
    const old = try keepEnv("TF_ADAPTIVE_DEPTH");
    defer restoreEnv("TF_ADAPTIVE_DEPTH", old);
    const off = try serve(.{});
    try std.testing.expectEqual(@as(?api.Stats.Adaptive, null), off.stats.adaptive);
    try std.testing.expect(off.stats.drafted > 0 and off.stats.accepted == 0);
    const on = try serve(.{ .depth = .env });
    try std.testing.expectEqualSlices(u32, off.ids[0..off.used], on.ids[0..on.used]);
    const voted = try serve(.{ .vote = true });
    try std.testing.expect(!voted.stats.adaptive.?.adaptive_depth);
    try std.testing.expectEqual(@as(u64, 0), voted.stats.adaptive.?.adjusted_estimates);
}

test "adaptive depth telemetry: TF_ADAPTIVE_DEPTH=1 alone reports adaptive_depth and one adjusted estimate a head round" {
    const old = try keepEnv("TF_ADAPTIVE_DEPTH");
    defer restoreEnv("TF_ADAPTIVE_DEPTH", old);
    for ([_]Cell{ .{ .depth = .env }, .{ .depth = .set }, .{ .depth = .set, .vote = true } }) |cell| {
        const box = try serve(cell);
        const got = box.stats.adaptive orelse return error.TestExpectedAdaptive;
        try std.testing.expect(got.adaptive_depth and !got.edit_cache and got.suffix_vote == cell.vote);
        // every head draft misses at depth 1, so each verified head round tries draft 1 only: one forecast moved
        const head_rounds = box.stats.rounds - 1; // the prompt's round drafts nothing
        try std.testing.expectEqual(head_rounds, got.adjusted_estimates);
        try std.testing.expect(got.adjusted_estimates > 0);
    }
}
