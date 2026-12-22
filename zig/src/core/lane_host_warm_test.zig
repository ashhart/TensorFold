//! A background warm pass and the real request that arrives while it runs, through LaneHost.
test {
    _ = @import("lane_host_warm_handoff_test.zig");
    _ = @import("lane_host_cache_info_test.zig");
}
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const prompt_cache = @import("prompt_cache.zig");
const Reason = api.Reason;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const Engine = api.Engine;

/// A request's tokens and how it finished, as the host reports them.
const Box = struct {
    mutex: std.Io.Mutex = .init,
    done: ?Reason = null,
    tokens: usize = 0,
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
    fn wait(b: *@This()) Reason {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |r| return r;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

const FakeSnaps = struct {
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!prompt_cache.Saved {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        return f.save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: prompt_cache.Saved) anyerror!void {
        return error.BackendRestores;
    }
    fn drop(ptr: *anyopaque, saved: prompt_cache.Saved) void {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        f.drop(saved);
    }
};
const fake_snap_vtable: prompt_cache.Snapshots.VTable = .{ .bytes = FakeSnaps.bytes, .save = FakeSnaps.save, .restore = FakeSnaps.restore, .drop = FakeSnaps.drop };

/// Chunks the fake ran for prompt-only streams.
const WarmChunks = struct {
    n: std.atomic.Value(usize) = .init(0),
    fn hook(ctx: *anyopaque, s: *lanes.Stream, _: usize) void {
        const w: *@This() = @ptrCast(@alignCast(ctx));
        if (s.max_new == 0) _ = w.n.fetchAdd(1, .monotonic);
    }
};

test "a background warm pass steps aside for a request that arrives during it, and the request runs" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 3 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .warm_turns = true });
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/warm.jsonl", .{tmp.sub_path});
    defer gpa.free(path);
    host.trace = try @import("lane_trace.zig").Trace.open(gpa, std.testing.io, path);
    try host.start();
    defer host.stop();
    const prompt = [_]u32{ 2, 7, 1, 8 };
    var warm: Box = .{};
    var real: Box = .{};
    const warm_request: Request = .{ .prompt = &prompt, .max_tokens = 0, .background = true };
    const request: Request = .{ .prompt = &prompt, .max_tokens = 48 };
    const Arrival = struct { // the real request arrives during the warm pass's first chunk
        engine: Engine,
        request: *const Request,
        box: *Box,
        sent: bool = false,
        fn hook(ctx: *anyopaque, s: *lanes.Stream, chunk: usize) void {
            const a: *@This() = @ptrCast(@alignCast(ctx));
            if (a.sent or s.max_new != 0 or chunk != 0) return;
            a.sent = true;
            a.engine.submit(2, a.request, .{ .ctx = a.box, .event = Box.event }) catch {};
        }
    };
    var arrival: Arrival = .{ .engine = host.engine(), .request = &request, .box = &real };
    target.prefill_hook = Arrival.hook;
    target.prefill_hook_ctx = &arrival;
    try host.engine().submit(1, &warm_request, .{ .ctx = &warm, .event = Box.event });
    try std.testing.expectEqual(Reason.cancelled, warm.wait()); // it stepped aside at its next chunk
    try std.testing.expectEqual(Reason.length, real.wait());
    try std.testing.expectEqual(@as(usize, 48), real.tokens);
    const trace = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, gpa, .limited(1 << 20));
    defer gpa.free(trace);
    var lines = std.mem.tokenizeScalar(u8, trace, '\n');
    var start: i96 = 0;
    var end: i96 = 0;
    var foreground: i96 = 0;
    while (lines.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, line, .{});
        defer parsed.deinit();
        const v = parsed.value.object;
        if (std.mem.eql(u8, v.get("kind").?.string, "warm")) {
            start = @intCast(v.get("t0_ns").?.integer);
            end = @intCast(v.get("t1_ns").?.integer);
            if (end != 0) try std.testing.expect(!v.get("ok").?.bool);
        }
        if (std.mem.eql(u8, v.get("kind").?.string, "submit") and v.get("id").?.integer == 2)
            foreground = @intCast(v.get("t0_ns").?.integer);
    }
    try std.testing.expect(start > 0 and foreground >= start and end >= foreground);
}

test "a warm pass waits for a quiet engine: a request sent right after the reply goes first and the pass runs no chunk" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 3 };
    defer target.deinit();
    var chunks: WarmChunks = .{};
    target.prefill_hook = WarmChunks.hook;
    target.prefill_hook_ctx = &chunks;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .warm_turns = true });
    host.warm_quiet = 30 * std.time.ns_per_s; // far past the next request: it must step aside, not time out
    try host.start();
    defer host.stop();
    const prompt = [_]u32{ 2, 7, 1, 8 };
    var warm: Box = .{};
    var real: Box = .{};
    const warm_request: Request = .{ .prompt = &prompt, .max_tokens = 0, .background = true };
    const request: Request = .{ .prompt = &prompt, .max_tokens = 48 };
    try host.engine().submit(1, &warm_request, .{ .ctx = &warm, .event = Box.event });
    while (true) { // the engine thread has taken the pass: the request comes after it, as a client's next one does
        host.lock();
        const taken = host.queued.items.len == 0;
        host.unlock();
        if (taken) break;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    try host.engine().submit(2, &request, .{ .ctx = &real, .event = Box.event });
    try std.testing.expectEqual(Reason.length, real.wait());
    try std.testing.expectEqual(@as(usize, 48), real.tokens);
    try std.testing.expectEqual(Reason.cancelled, warm.wait());
    try std.testing.expectEqual(@as(usize, 0), chunks.n.load(.monotonic)); // the GPU never ran a chunk of it
}

test "a warm pass with no request after it runs once the engine has been quiet" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 3 };
    defer target.deinit();
    var chunks: WarmChunks = .{};
    target.prefill_hook = WarmChunks.hook;
    target.prefill_hook_ctx = &chunks;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .warm_turns = true });
    host.warm_quiet = 20 * std.time.ns_per_ms;
    try host.start();
    defer host.stop();
    const prompt = [_]u32{ 2, 7, 1, 8 };
    var warm: Box = .{};
    const warm_request: Request = .{ .prompt = &prompt, .max_tokens = 0, .background = true };
    const t0 = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
    try host.engine().submit(1, &warm_request, .{ .ctx = &warm, .event = Box.event });
    try std.testing.expectEqual(Reason.length, warm.wait());
    try std.testing.expect(std.Io.Clock.awake.now(std.testing.io).toNanoseconds() - t0 >= 20 * std.time.ns_per_ms);
    try std.testing.expectEqual(@as(usize, 3), chunks.n.load(.monotonic)); // every chunk ran
}

test "a warm pass its cache keeps nothing of runs no chunk: no planned mark, and the end a lookahead short" {
    const gpa = std.testing.allocator;
    const pc = api.prompt_cache;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 3 };
    defer target.deinit();
    var chunks: WarmChunks = .{};
    target.prefill_hook = WarmChunks.hook;
    target.prefill_hook_ctx = &chunks;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    const Snaps = struct {
        fn bytes(_: *anyopaque, at: u32) u64 {
            return 64 + 4 * @as(u64, at);
        }
        fn save(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!pc.Saved {
            return error.NothingToKeep;
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
            return error.BackendRestores;
        }
        fn drop(_: *anyopaque, _: pc.Saved) void {}
    };
    // Flash Next's rules: states at chunk starts only, a token of lookahead; a short prompt's only start is 0
    var store = pc.Store.init(gpa, .{ .ptr = &target, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .lookahead = 1, .planned = true, .warm = .on }, 400);
    defer store.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .warm_turns = true });
    host.cache = &store;
    try host.start();
    defer host.stop();
    const prompt = [_]u32{ 2, 7, 1, 8, 2, 8 };
    var warm: Box = .{};
    const warm_request: Request = .{ .prompt = &prompt, .max_tokens = 0, .background = true, .history_len = prompt.len, .born = 4 };
    try host.engine().submit(1, &warm_request, .{ .ctx = &warm, .event = Box.event });
    try std.testing.expectEqual(Reason.cancelled, warm.wait());
    try std.testing.expectEqual(@as(usize, 0), chunks.n.load(.monotonic)); // the GPU never ran a chunk of it
}

test "a warm_usable store keeps a warm pass's grid mark but not its end off the grid; without it, the end too" {
    const gpa = std.testing.allocator;
    for ([_]bool{ true, false }) |usable| {
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer core.deinit();
        // dots.mocr's rules, scaled down: a grid of 4 and no request starts, so only multiples of 4 resume
        var store = prompt_cache.Store.init(gpa, .{ .ptr = &target, .vtable = &fake_snap_vtable }, .{ .planned = true, .grid = 4, .warm = .on, .warm_usable = usable }, 400);
        defer store.deinit();
        var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .warm_turns = true });
        host.cache = &store;
        try host.start();
        defer host.stop();
        const prompt = [_]u32{ 2, 7, 1, 8, 2, 8 };
        var warm: Box = .{};
        const warm_request: Request = .{ .prompt = &prompt, .max_tokens = 0, .background = true, .history_len = prompt.len, .born = 4 };
        try host.engine().submit(1, &warm_request, .{ .ctx = &warm, .event = Box.event });
        try std.testing.expectEqual(Reason.length, warm.wait());
        host.engine().drain();
        var at4 = false;
        var at6 = false;
        for (store.entries.items) |e| {
            at4 = at4 or e.at == 4;
            at6 = at6 or e.at == 6;
        }
        try std.testing.expect(at4);
        try std.testing.expectEqual(!usable, at6);
    }
}

test "a one-snapshot store keeps the warm pass's usable mark over an unusable end; the next request resumes the mark" {
    const gpa = std.testing.allocator;
    for ([_]bool{ true, false }) |usable| {
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer core.deinit();

        // The 128-row cut and 192-row warm end, scaled to a grid of 4: the end at 6 is off it.

        // A budget of one snapshot (88 B) fits either state, never both.
        var store = prompt_cache.Store.init(gpa, .{ .ptr = &target, .vtable = &fake_snap_vtable }, .{ .planned = true, .grid = 4, .warm = .on, .warm_usable = usable }, 100);
        defer store.deinit();
        var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .warm_turns = true });
        host.cache = &store;
        try host.start();
        defer host.stop();
        const prompt = [_]u32{ 2, 7, 1, 8, 2, 8 };
        var warm: Box = .{};
        const warm_request: Request = .{ .prompt = &prompt, .max_tokens = 0, .background = true, .history_len = prompt.len, .born = 4 };
        try host.engine().submit(1, &warm_request, .{ .ctx = &warm, .event = Box.event });
        try std.testing.expectEqual(Reason.length, warm.wait());
        host.engine().drain();

        // The unusable end must not cost the usable mark: a follow-up resumes the grid mark, or nothing.
        const longer = [_]u32{ 2, 7, 1, 8, 2, 8, 3, 1 };
        const follow = try store.lookup(gpa, &longer, longer.len, &.{}, &.{}, &.{});
        defer gpa.free(follow.marks);
        try std.testing.expectEqual(if (usable) @as(u32, 4) else @as(u32, 0), if (follow.entry) |e| e.at else 0);
    }
}

/// Status polls taken at each prompt chunk, the warm pass's apart from the request's.
const FillPolls = struct {
    engine: Engine = undefined,
    warm: std.ArrayList(api.Status) = .empty,
    real: std.ArrayList(api.Status) = .empty,
    fn hook(ctx: *anyopaque, s: *lanes.Stream, _: usize) void {
        const p: *@This() = @ptrCast(@alignCast(ctx));
        var status: api.Status = .{};
        p.engine.status(&status, &.{});
        (if (s.max_new == 0) &p.warm else &p.real).append(std.testing.allocator, status) catch {};
    }
};

test "a warm pass is no fill on the status page: its chunks leave the fill keys empty, a request's own are counted" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 3 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .warm_turns = true });
    try host.start();
    defer host.stop();
    var polls: FillPolls = .{ .engine = host.engine() };
    defer polls.warm.deinit(gpa);
    defer polls.real.deinit(gpa);
    target.prefill_hook = FillPolls.hook;
    target.prefill_hook_ctx = &polls;
    const prompt = [_]u32{ 2, 7, 1, 8 };
    var warm: Box = .{};
    var real: Box = .{};
    const warm_request: Request = .{ .prompt = &prompt, .max_tokens = 0, .background = true };
    const request: Request = .{ .prompt = &prompt, .max_tokens = 4 };
    try host.engine().submit(1, &warm_request, .{ .ctx = &warm, .event = Box.event });
    try std.testing.expectEqual(Reason.length, warm.wait());
    try host.engine().submit(2, &request, .{ .ctx = &real, .event = Box.event });
    try std.testing.expectEqual(Reason.length, real.wait());
    try std.testing.expectEqual(@as(usize, 3), polls.warm.items.len); // one poll a chunk
    for (polls.warm.items) |s| {
        try std.testing.expect(s.fill_prompt_tokens == null and s.fill_tokens_left == null);
        try std.testing.expect(s.fill_run == 0 and !s.fill_unknown);
    }
    try std.testing.expectEqual(@as(usize, 3), polls.real.items.len);
    for (polls.real.items) |s| {
        try std.testing.expectEqual(@as(?u32, prompt.len), s.fill_prompt_tokens);
        try std.testing.expect(s.fill_run != 0);
    }
}

/// A paused turn on a warm host (bytes 64 + 4 a token, room for four 8-token states): the regenerate's cached tokens.
fn pausedTurn(lookahead: u32) !struct { cached: ?u32, same: bool } {
    const gpa = std.testing.allocator;
    const pc = api.prompt_cache;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    const Snaps = struct {
        fn bytes(_: *anyopaque, at: u32) u64 {
            return 64 + 4 * @as(u64, at);
        }
        fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
            const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            return f.save(@ptrCast(@alignCast(owner.?)), at);
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
            return error.BackendRestores;
        }
        fn drop(ptr: *anyopaque, saved: pc.Saved) void {
            const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
            f.drop(saved);
        }
    };
    var store = pc.Store.init(gpa, .{ .ptr = &target, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .lookahead = lookahead, .warm = if (lookahead == 0) .on else .waits, .min_prompt = 0, .min_gap = 4 }, 400);
    defer store.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .warm_turns = true });
    host.cache = &store;
    try host.start();
    defer host.stop();
    const Run = struct {
        mutex: std.Io.Mutex = .init,
        cached: ?u32 = null,
        tokens: [8]u32 = undefined,
        n: usize = 0,
        done: bool = false,
        fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
            const b: *@This() = @ptrCast(@alignCast(ctx));
            b.mutex.lockUncancelable(std.testing.io);
            defer b.mutex.unlock(std.testing.io);
            switch (e.*) {
                .prefilled => |c| b.cached = c,
                .tokens => |t| for (t) |x| if (b.n < b.tokens.len) {
                    b.tokens[b.n] = x;
                    b.n += 1;
                },
                .finished => b.done = true,
                else => {},
            }
        }
        fn go(b: *@This(), engine: Engine, id: Id, r: *const Request) !void {
            try engine.submit(id, r, .{ .ctx = b, .event = event });
            while (true) {
                b.mutex.lockUncancelable(std.testing.io);
                const d = b.done;
                b.mutex.unlock(std.testing.io);
                if (d) return;
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    };
    const e = host.engine();
    const x = [_]u32{ 100, 101, 102, 103, 104, 105, 106, 107, 108, 109 };
    const z = [_]u32{ 200, 201, 202, 203, 204, 205, 206, 207, 208, 209 };
    const y = [_]u32{ 300, 301, 302, 303, 304, 305, 306, 307, 308, 309 };
    const t1 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }; // history 8, then a two-token generation prompt
    const warm = t1[0..9].* ++ [_]u32{ 50, 51, 52, 53, 54, 55 }; // the reply as sent and the next turn's opening
    var runs: [6]Run = @splat(.{});
    for ([_][]const u32{ &x, &z }, 0..) |p, i| try runs[i].go(e, i + 1, &.{ .prompt = p, .max_tokens = 2, .history_len = 8 });
    try runs[2].go(e, 3, &.{ .prompt = &t1, .max_tokens = 2, .history_len = 8 });
    try runs[3].go(e, 4, &.{ .prompt = &warm, .max_tokens = 0, .background = true, .history_len = warm.len, .born = t1.len });
    try runs[4].go(e, 5, &.{ .prompt = &y, .max_tokens = 2, .history_len = 8 }); // its keep needs room too
    try runs[5].go(e, 6, &.{ .prompt = &t1, .max_tokens = 2, .history_len = 8 }); // regenerated
    try std.testing.expect(store.held <= store.budget);
    return .{ .cached = runs[5].cached, .same = runs[5].n == 2 and std.mem.eql(u32, runs[5].tokens[0..2], runs[2].tokens[0..2]) };
}

test "a kept warm end supersedes its history at either lookahead and regeneration stays token exact" {
    for ([_]u32{ 0, 1 }) |lookahead| { // the 27B keeps the pass's end; Nemotron on CUDA a mark one token before it
        const got = try pausedTurn(lookahead);
        try std.testing.expectEqual(@as(?u32, 0), got.cached);
        try std.testing.expect(got.same);
    }
}

test "a host advertises warm turns only beside a kept-state store that runs them" {
    var host: LaneHost = undefined;
    host.info_ = .{};
    host.advertiseCache(null);
    try std.testing.expect(!host.info_.prompt_cache and !host.info_.warm_turns);
    // Cache availability gates the cut without destroying the family's policy.
    try std.testing.expect(!host.info_.effectiveRewindCuts());
    try std.testing.expect(host.info_.rewind_cuts == .enabled);
    // a store resumes: the cut it resumes at is rendered; a store that warms nothing runs no warm pass
    host.info_ = .{};
    var quiet: prompt_cache.Store = undefined;
    quiet.rules = .{};
    host.advertiseCache(&quiet);
    try std.testing.expect(host.info_.prompt_cache and !host.info_.warm_turns);
    try std.testing.expect(host.info_.rewind_cuts == .enabled);
    host.info_ = .{};
    var store: prompt_cache.Store = undefined;
    store.rules = .{ .warm = .on };
    host.advertiseCache(&store);
    try std.testing.expect(host.info_.prompt_cache and host.info_.warm_turns);
    try std.testing.expect(host.info_.rewind_cuts == .enabled);
    // a family that clears the flag while building its store is not overruled by the advertisement
    host.info_ = .{ .rewind_cuts = .disabled };
    host.advertiseCache(&store);
    try std.testing.expect(host.info_.rewind_cuts == .disabled);
}

test "rewind policy defaults on and a family may opt out" {
    try std.testing.expect(@as(api.Info, .{}).rewind_cuts == .enabled); // every family before this flag keeps its marks
    try std.testing.expect((api.Info{ .prompt_cache = true }).rewind_cuts == .enabled); // a store is the state a cut resumes from
    try std.testing.expect((api.Info{ .prompt_cache = true, .rewind_cuts = .disabled }).rewind_cuts == .disabled); // one that clears it
}

/// At a filling request's first chunk a reply's warm pass is sent, as another client's reply ends; its chunks counted.
const Behind = struct {
    engine: Engine,
    warm: *const Request,
    box: *Box,
    real: *Box,
    sent: bool = false,
    chunks_during_fg: std.atomic.Value(usize) = .init(0),
    chunks: std.atomic.Value(usize) = .init(0),
    fn hook(ctx: *anyopaque, s: *lanes.Stream, chunk: usize) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        if (s.max_new == 0) {
            _ = b.chunks.fetchAdd(1, .monotonic);
            b.real.mutex.lockUncancelable(std.testing.io);
            const done = b.real.done != null;
            b.real.mutex.unlock(std.testing.io);
            if (!done) _ = b.chunks_during_fg.fetchAdd(1, .monotonic);
        }
        if (s.max_new == 0 or b.sent or chunk != 0) return;
        b.sent = true;
        b.engine.submit(1, b.warm, .{ .ctx = b.box, .event = Box.event }) catch {};
    }
};

test "a warm pass stays queued while a request fills or decodes, then runs only once idle" {
    const gpa = std.testing.allocator;
    for ([_]u64{ 0, 30 * std.time.ns_per_s }) |quiet| {
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 3 };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .warm_turns = true });
        host.warm_quiet = quiet;
        try host.start();
        defer host.stop();
        const prompt = [_]u32{ 2, 7, 1, 8 };
        var warm: Box = .{};
        var real: Box = .{};
        const warm_request: Request = .{ .prompt = &prompt, .max_tokens = 0, .background = true };
        const request: Request = .{ .prompt = &prompt, .max_tokens = 48 };
        var behind: Behind = .{ .engine = host.engine(), .warm = &warm_request, .box = &warm, .real = &real };
        target.prefill_hook = Behind.hook;
        target.prefill_hook_ctx = &behind;
        try host.engine().submit(2, &request, .{ .ctx = &real, .event = Box.event });
        try std.testing.expectEqual(Reason.length, real.wait());
        try std.testing.expectEqual(@as(usize, 48), real.tokens);
        try std.testing.expectEqual(@as(usize, 0), behind.chunks_during_fg.load(.monotonic));
        if (quiet > 0) host.engine().cancel(1);
        try std.testing.expectEqual(if (quiet == 0) Reason.length else Reason.cancelled, warm.wait());
        try std.testing.expectEqual(if (quiet == 0) @as(usize, 3) else @as(usize, 0), behind.chunks.load(.monotonic));
    }
}

test "a re-rendered tool history restores its rewind row and matches a fresh reply" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var store = prompt_cache.Store.init(gpa, .{ .ptr = &target, .vtable = &fake_snap_vtable }, .{ .chunk = 1, .min_prompt = 0, .warm = .waits }, 8192);
    defer store.deinit();

    const Reply = struct {
        box: Box = .{},
        ids: [4]u32 = undefined,
        cached: u32 = 0,

        fn event(ctx: *anyopaque, id: Id, e: *const Event) void {
            const reply: *@This() = @ptrCast(@alignCast(ctx));
            switch (e.*) {
                .prefilled => |count| reply.cached = count,
                .tokens => |ids| @memcpy(reply.ids[reply.box.tokens..][0..ids.len], ids),
                else => {},
            }
            Box.event(&reply.box, id, e);
        }
    };

    // The follow-up omits the assistant's reasoning, retaining the tool call and adding its result.
    const predicted = [_]u32{ 1, 2, 3, 4, 70, 71, 80, 81, 9 };
    const rendered = [_]u32{ 1, 2, 3, 4, 80, 81, 9, 90, 91, 10 };
    const diff: u32 = @intCast(std.mem.indexOfDiff(u32, &predicted, &rendered).?);
    const warm: Request = .{
        .prompt = &predicted,
        .max_tokens = 0,
        .background = true,
        .history_len = predicted.len,
        .rewind_len = diff,
        .born = 2,
        .decode_spans = &.{.{ 2, 8 }},
    };
    const next: Request = .{ .prompt = &rendered, .max_tokens = 4, .decode_spans = &.{.{ 2, 6 }} };
    var warm_reply: Reply = .{};
    var fresh_reply: Reply = .{};
    for ([_]?*prompt_cache.Store{ &store, null }, [_]*Reply{ &warm_reply, &fresh_reply }) |cache, reply| {
        var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 1 });
        host.decoded_rows = true;
        host.cache = cache;
        host.advertiseCache(cache);
        try host.start();
        defer host.stop();
        if (cache != null) {
            var box: Box = .{};
            try host.engine().submit(1, &warm, .{ .ctx = &box, .event = Box.event });
            try std.testing.expectEqual(Reason.length, box.wait());
            const continued = predicted ++ [_]u32{90};
            const kept = store.find(&continued, &.{}, warm.decode_spans) orelse return error.WarmEndMissing;
            try std.testing.expectEqual(@as(u32, predicted.len), kept.at);
        }
        try host.engine().submit(2, &next, .{ .ctx = reply, .event = Reply.event });
        try std.testing.expectEqual(Reason.length, reply.box.wait());
        try std.testing.expectEqual(reply.ids.len, reply.box.tokens);
    }
    try std.testing.expectEqual(diff, warm_reply.cached);
    try std.testing.expectEqual(@as(u32, 0), fresh_reply.cached);
    try std.testing.expectEqualSlices(u32, &fresh_reply.ids, &warm_reply.ids);
}
