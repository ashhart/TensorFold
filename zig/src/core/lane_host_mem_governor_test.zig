//! Actual lane hooks under allocator telemetry: disabled invariance, resource drops, admission and prefill pauses.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const mg = @import("mem_governor");
const hook = @import("lane_host_mem_governor.zig");
const pressure = @import("lane_host_pressure.zig");
const fill = @import("lane_host_fill.zig");
const pc = @import("prompt_cache.zig");
const a = std.testing.allocator;

const Meter = struct {
    active: u64 = 1000,
    reads: usize = 0,
    limit: ?u64 = null,
    snapshots: ?*@import("prompt_cache_fake.zig").Fake = null,
    bytes_per_snapshot: u64 = 16,
    fn read(ctx: ?*anyopaque, _: bool) ?api.Memory {
        const m: *Meter = @ptrCast(@alignCast(ctx.?));
        m.reads += 1;
        return .{ .active = m.active + if (m.snapshots) |s| @as(u64, @intCast(s.live)) * m.bytes_per_snapshot else 0, .limit = m.limit };
    }
    fn price(_: *anyopaque, prompt: u32, tokens: u32) u64 {
        return (@as(u64, prompt) + tokens) * 8;
    }
};

const Box = struct {
    tokens: [32]u32 = @splat(0),
    n: usize = 0,
    done: bool = false,
    progress: u32 = 0,
    fn event(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        switch (ev.*) {
            .tokens => |tokens| {
                @memcpy(b.tokens[b.n..][0..tokens.len], tokens);
                b.n += tokens.len;
            },
            .progress => |p| b.progress = p.done,
            .finished => b.done = true,
            else => {},
        }
    }
};

const Rig = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock = .{},
    core: lanes.Engine,
    host: api.LaneHost,
    meter: Meter = .{},
    fn init(r: *Rig, enabled: bool) !void {
        r.cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        r.target = .{ .gpa = a, .prefill_chunks = 4 };
        r.clock = .{};
        r.meter = .{};
        r.core = lanes.Engine.init(a, &r.cfg, r.target.stepped(), r.clock.clock());
        r.host = api.LaneHost.init(a, std.testing.io, &r.core, .{ .lanes = 3 });
        r.host.memory = .{ .ctx = &r.meter, .read = Meter.read };
        if (enabled) r.enable();
    }
    fn enable(r: *Rig) void {
        r.host.pressure = .{ .source = .kernel, .managed = .{ .governor = mg.Governor.init(.active(10_000)) catch unreachable } };
    }
    fn deinit(r: *Rig) void {
        @import("lane_host_end.zig").closeAll(&r.host);
        r.host.stop();
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(a);
    }
    fn submit(r: *Rig, id: api.Id, request: *const api.Request, b: *Box) !void {
        try r.host.engine().submit(id, request, .{ .ctx = b, .event = Box.event });
    }
};

test "serving governor: shortest prefill refuses an admission policy without a compatible memory scan" {
    var r: Rig = undefined;
    try r.init(true);
    defer r.deinit();
    r.core.backend.chunk_invariant = true;
    try std.testing.expectError(error.ShortestPrefillWithMemoryGovernor, @import("lane_host_admit.zig").configureSpf(&r.host, true));
    try std.testing.expect(!r.host.share.balance.spf_enabled);
}

fn workload(enabled: bool) !Box {
    var r: Rig = undefined;
    try r.init(enabled);
    defer r.deinit();
    var b: Box = .{};
    const request: api.Request = .{ .prompt = &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, .max_tokens = 8, .drafts = false, .return_progress = true };
    // Pool-backed engines account for their reserved pool in the allocator census.
    var unused: u8 = 0;
    r.host.info_.admit = .{ .ctx = &unused, .fits = struct {
        fn fits(_: *anyopaque, _: u32, _: u32) bool {
            return true;
        }
    }.fits };
    try r.submit(1, &request, &b);
    try std.testing.expect(r.host.admitOne());
    while (r.host.filling.items.len > 0) fill.run(&r.host);
    while (!b.done) {
        try r.core.step();
        @import("lane_host_end.zig").deliverPending(&r.host);
    }
    if (!enabled) try std.testing.expectEqual(@as(usize, 0), r.meter.reads);
    return b;
}

test "serving governor: default-off hooks read no telemetry and preserve tokens and progress" {
    const before = try workload(false);
    const after = try workload(true);
    try std.testing.expectEqualSlices(u32, before.tokens[0..before.n], after.tokens[0..after.n]);
    try std.testing.expectEqual(before.progress, after.progress);
}

test "serving governor: real admission refuses 503 before allocating a job and rechecks queued requests" {
    var r: Rig = undefined;
    try r.init(false);
    defer r.deinit();
    r.meter.active = 9500;
    var b: Box = .{};
    const request: api.Request = .{ .prompt = &.{ 1, 2, 3, 4 }, .max_tokens = 2, .drafts = false };
    // Disconnected V1 accepts the request at critical allocator pressure.
    try r.submit(1, &request, &b);
    r.enable();
    pressure.step(&r.host);
    try std.testing.expectError(error.MemoryPressure, r.submit(2, &request, &b));
    try std.testing.expectEqual(@as(usize, 1), r.host.queued.items.len);
    try std.testing.expect(!r.host.admitOne());
    r.meter.active = 1000;
    r.host.info_.ledger = .{ .ctx = &r.meter, .total = 10_000, .cost = Meter.price };
    const huge: [1100]u32 = @splat(1);
    const projected: api.Request = .{ .prompt = &huge, .max_tokens = 100 };
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    const original = r.host.gpa;
    r.host.gpa = failing.allocator();
    defer r.host.gpa = original;
    try std.testing.expectError(error.MemoryPressure, r.host.engine().submitWithBudget(10_000, 3, &projected, .{ .ctx = &b, .event = Box.event }));
    try std.testing.expectEqual(@as(usize, 0), failing.alloc_index);
}

test "serving governor: real idle snapshot drop is acknowledged by fresh allocator telemetry" {
    var r: Rig = undefined;
    try r.init(true);
    defer r.deinit();
    var snapshots: @import("prompt_cache_fake.zig").Fake = .{ .gpa = a };
    var store = pc.Store.init(a, snapshots.snapshots(), .{ .min_prompt = 0 }, 1000);
    defer store.deinit();
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6 };
    _ = snapshots.pass(&store, &prompt, try store.begin(arena.allocator(), &prompt, 4, &.{}, &.{}, null, &.{}));
    try std.testing.expectEqual(@as(usize, 1), snapshots.live);
    r.meter.snapshots = &snapshots;
    r.meter.active = 7490;
    r.host.cache = &store;
    defer r.host.cache = null;
    pressure.step(&r.host);
    try std.testing.expectEqual(@as(usize, 0), snapshots.live);
    try std.testing.expectEqual(@as(u64, 0), store.held);
    try std.testing.expect(r.meter.reads >= 2);
    try std.testing.expectEqual(@as(u64, 7490), r.host.engine().memory(false).?.active);
}

test "serving governor: committed chunk survives pause and resume while an active decode continues" {
    var r: Rig = undefined;
    try r.init(false);
    defer r.deinit();
    var decode: Box = .{};
    const short: api.Request = .{ .prompt = &.{ 1, 2, 3, 4 }, .max_tokens = 8, .drafts = false };
    try r.submit(1, &short, &decode);
    try std.testing.expect(r.host.admitOne());
    while (r.host.filling.items.len > 0) fill.run(&r.host);
    var long: Box = .{};
    const prompt: [1024]u32 = @splat(3);
    const request: api.Request = .{ .prompt = &prompt, .max_tokens = 1, .drafts = false, .return_progress = true };
    try r.submit(2, &request, &long);
    try std.testing.expect(r.host.admitOne());
    r.enable();
    const During = struct {
        host: *api.LaneHost,
        box: *Box,
        observed: bool = false,
        fn partial(ctx: *anyopaque, stream: *lanes.Stream, _: usize) void {
            const d: *@This() = @ptrCast(@alignCast(ctx));
            const filling_job = d.host.filling.items[0];
            const previous = hook.progress(d.host, filling_job);
            stream.fill_at.store(previous + 1, .monotonic);
            @import("lane_host_progress.zig").chunk(d.host, filling_job);
            d.observed = hook.progress(d.host, filling_job) == previous and d.box.progress <= previous;
        }
    };
    var during: During = .{ .host = &r.host, .box = &long };
    r.target.prefill_hook = During.partial;
    r.target.prefill_hook_ctx = &during;
    _ = fill.step(&r.host, 0);
    try std.testing.expect(during.observed);
    const job = r.host.filling.items[0];
    const committed = hook.progress(&r.host, job);
    try std.testing.expectEqual(@as(u32, 256), committed);
    const calls = r.target.prefill_count;
    r.meter.active = 9500;
    pressure.step(&r.host);
    fill.run(&r.host);
    try std.testing.expectEqual(calls, r.target.prefill_count);
    try std.testing.expectEqual(committed, hook.progress(&r.host, job));
    const old_tokens = decode.n;
    try r.core.step();
    @import("lane_host_end.zig").deliverPending(&r.host);
    try std.testing.expect(decode.n > old_tokens);
    r.meter.active = 1000;
    for (0..4) |_| pressure.step(&r.host);
    try std.testing.expect(!hook.holds(&r.host));
    while (r.host.filling.items.len > 0) fill.run(&r.host);
    try std.testing.expectEqual(calls + 3, r.target.prefill_count);
    try std.testing.expectEqual(@as(u32, 1024), long.progress);
    try std.testing.expectEqual(@as(usize, 1), long.n);
    try std.testing.expectEqual(lanes.fake.next(&prompt, null, prompt.len), long.tokens[0]);
}

fn priced(r: *Rig, standing: @import("kv_ledger.zig").Standing) void {
    r.host.info_.ledger = .{ .ctx = &r.meter, .total = 30_000, .cost = Meter.price, .standing = standing };
    r.host.kv = @import("lane_host_ledger.zig").of(r.host.info_);
}

test "serving governor: admitted jobs' unallocated leases count before the next dispatch" {
    var r: Rig = undefined;
    try r.init(true);
    defer r.deinit();
    priced(&r, .{});
    r.meter.active = 4000;
    var b: Box = .{};
    const prompt: [496]u32 = @splat(1);
    const request: api.Request = .{ .prompt = &prompt, .max_tokens = 4, .drafts = false };
    try r.submit(1, &request, &b);
    try r.submit(2, &request, &b);
    try std.testing.expect(r.host.admitOne());
    try std.testing.expectEqual(@as(u64, 4000), r.host.kv.?.promised);
    // 4000 used + 4000 promised + 4000 asked is past the budget, though the allocator still reads 4000.
    try std.testing.expect(!r.host.admitOne());
    try std.testing.expectEqual(@as(usize, 1), r.host.filling.items.len);
    try std.testing.expectEqual(@as(usize, 1), r.host.queued.items.len);
    r.host.engine().cancel(1);
    @import("lane_host_end.zig").takeCancels(&r.host);
    try std.testing.expectEqual(@as(u64, 0), r.host.kv.?.promised);
    try std.testing.expect(r.host.admitOne());
}

test "serving governor: a standing stream's prepaid bytes are charged once at submission and dispatch" {
    var r: Rig = undefined;
    try r.init(true);
    defer r.deinit();
    priced(&r, .{ .each = 4000, .streams = 1 });
    r.meter.active = 6000;
    var b: Box = .{};
    const prompt: [496]u32 = @splat(1);
    const request: api.Request = .{ .prompt = &prompt, .max_tokens = 4, .drafts = false };
    try r.host.engine().submitWithBudget(10_000, 1, &request, .{ .ctx = &b, .event = Box.event });
    try r.submit(2, &request, &b);
    try std.testing.expect(r.host.admitOne());
    try std.testing.expect(r.host.filling.items[0].lease.bound);
    try std.testing.expectEqual(@as(u64, 0), r.host.kv.?.promised);
    try std.testing.expect(!r.host.admitOne());
}

test "serving governor: a reported zero limit refuses when enabled and is never read when disabled" {
    var r: Rig = undefined;
    try r.init(false);
    defer r.deinit();
    priced(&r, .{});
    r.meter.active = 0;
    r.meter.limit = 0;
    var b: Box = .{};
    const request: api.Request = .{ .prompt = &.{1}, .max_tokens = 1, .drafts = false };
    try r.submit(1, &request, &b);
    try std.testing.expectEqual(@as(usize, 0), r.meter.reads);
    try std.testing.expectError(error.MemoryPressure, r.host.engine().submitWithBudget(10_000, 2, &request, .{ .ctx = &b, .event = Box.event }));
    r.enable();
    pressure.step(&r.host);
    try std.testing.expectEqual(mg.PressureStage.critical, hook.state(&r.host).?.currentStage());
    try std.testing.expect(!r.host.admitOne());
}

const Poll = struct {
    active: std.atomic.Value(u64) = .init(9500),
    reads: std.atomic.Value(u32) = .init(0),
    done: std.atomic.Value(bool) = .init(false),
    fn read(ctx: ?*anyopaque, _: bool) ?api.Memory {
        const p: *Poll = @ptrCast(@alignCast(ctx.?));
        _ = p.reads.fetchAdd(1, .monotonic);
        return .{ .active = p.active.load(.acquire) };
    }
    fn event(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
        if (ev.* == .finished) @as(*Poll, @ptrCast(@alignCast(ctx))).done.store(true, .release);
    }
    fn wait(p: *Poll) !void {
        for (0..200) |_| {
            if (p.done.load(.acquire)) return;
            try std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake);
        }
        return error.WorkerDidNotFinish;
    }
};

test "serving governor: held prefills with no decoder wait, then resume on recovery or end on cancel" {
    for ([_]bool{ false, true }) |cancel| {
        var r: Rig = undefined;
        try r.init(false);
        var started = false;
        defer if (started) {
            r.host.stop();
            r.core.deinit();
            r.target.deinit();
            r.cfg.deinit(a);
        } else r.deinit();
        var p: Poll = .{};
        const prompt: [1024]u32 = @splat(3);
        const request: api.Request = .{ .prompt = &prompt, .max_tokens = 1, .drafts = false };
        try r.host.engine().submit(1, &request, .{ .ctx = &p, .event = Poll.event });
        try std.testing.expect(r.host.admitOne());
        r.enable();
        r.host.memory = .{ .ctx = &p, .read = Poll.read };
        r.cfg.shared_heads = false;
        try r.host.start();
        started = true;
        try std.Io.sleep(std.testing.io, .fromMilliseconds(250), .awake);
        const reads = p.reads.load(.acquire);
        try std.testing.expect(reads > 0 and reads <= 20);
        try std.testing.expect(!p.done.load(.acquire));
        if (cancel) r.host.engine().cancel(1) else p.active.store(1000, .release);
        try p.wait();
    }
}

const MemoryBank = struct {
    at: u32 = 500,
    routes: u32 = 0,
    drops: u32 = 0,
    execs: std.atomic.Value(u32) = .init(0),
    snap: u8 = 0,
    fn of(ctx: *anyopaque) *MemoryBank {
        return @ptrCast(@alignCast(ctx));
    }
    fn controller(b: *MemoryBank) api.MemoryController {
        return .{ .ctx = b, .hasUnits = has, .routeAndCompose = route, .dropSnap = drop, .exec = exec };
    }
    fn has(_: *anyopaque) bool {
        return true;
    }
    fn route(ctx: *anyopaque, _: []const u32) anyerror!?api.MemorySnapHandle {
        const b = of(ctx);
        b.routes += 1;
        return .{ .saved = &b.snap, .at = b.at };
    }
    fn drop(ctx: *anyopaque, _: *anyopaque) void {
        of(ctx).drops += 1;
    }
    fn exec(ctx: *anyopaque, _: *const api.MemoryOp) api.MemoryResult {
        _ = of(ctx).execs.fetchAdd(1, .release);
        return .{};
    }
};

test "serving governor: folded-memory growth checks the governor before prompt allocation and releases ownership" {
    for ([_]bool{ false, true }) |enabled| {
        var r: Rig = undefined;
        try r.init(enabled);
        defer r.deinit();
        priced(&r, .{});
        r.meter.active = 4000;
        var bank: MemoryBank = .{};
        r.host.folded_memory = bank.controller();
        r.host.info_.folded_memory = true;
        r.host.info_.context_window = 2048;
        var b: Box = .{};
        const prompt: [496]u32 = @splat(1);
        const request: api.Request = .{ .prompt = &prompt, .max_tokens = 4, .drafts = false, .memory_query = &.{1} };
        try r.submit(1, &request, &b);
        const before = r.meter.reads;
        const calls = r.target.prefill_count;
        if (enabled) {
            const job = switch (r.host.takeJob()) {
                .job => |j| j,
                else => return error.JobNotAdmitted,
            };
            var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
            const allocator = r.host.gpa;
            r.host.gpa = failing.allocator();
            const opened = r.host.setup(job);
            r.host.gpa = allocator;
            try std.testing.expect(opened == null);
            try std.testing.expect(!failing.has_induced_failure);
            try std.testing.expectEqual(@as(usize, 0), failing.alloc_index);
        } else try std.testing.expect(r.host.admitOne());
        try std.testing.expectEqual(@as(u32, 1), bank.routes);
        if (enabled) {
            try std.testing.expect(b.done);
            try std.testing.expectEqual(@as(usize, 0), r.host.admitted.items.len);
            try std.testing.expectEqual(@as(usize, 0), r.host.filling.items.len);
            try std.testing.expect(r.host.kv.?.idle());
        } else {
            try std.testing.expectEqual(before, r.meter.reads);
            const job = r.host.filling.items[0];
            try std.testing.expectEqual(@as(usize, 996), job.memory_prompt.len);
            try std.testing.expectEqual(@as(u64, 8000), job.lease.bytes);
            r.host.engine().cancel(1);
            @import("lane_host_end.zig").takeCancels(&r.host);
            try std.testing.expect(b.done and r.host.kv.?.idle());
        }
        try std.testing.expectEqual(@as(u32, 1), bank.drops);
        try std.testing.expectEqual(calls, r.target.prefill_count);
        try std.testing.expectEqual(@as(usize, 0), b.n);
    }
}

test "serving governor: lease growth counts only the increase with bound credit and other commitments" {
    for ([_]bool{ false, true }) |standing| {
        var r: Rig = undefined;
        try r.init(true);
        defer r.deinit();
        priced(&r, if (standing) .{ .each = 4000, .streams = 1 } else .{});
        r.meter.active = if (standing) 6000 else 1000;
        var b: Box = .{};
        const prompt: [496]u32 = @splat(1);
        const request: api.Request = .{ .prompt = &prompt, .max_tokens = 4, .drafts = false };
        try r.submit(1, &request, &b);
        try std.testing.expect(r.host.admitOne());
        const job = r.host.filling.items[0];
        const ledger = @import("lane_host_ledger.zig");
        // Both projections reach 8000: the current lease and its standing credit must be counted once.
        try std.testing.expect(ledger.grow(&r.host, job, if (standing) 746 else 871));
        const promised = r.host.kv.?.promised;
        const lease = job.lease;
        var other: @import("kv_ledger.zig").Lease = .{};
        try r.host.kv.?.promise(&other, 2000);
        const accepted = ledger.grow(&r.host, job, if (standing) 871 else 996);
        const after = job.lease;
        const total = r.host.kv.?.promised;
        r.host.kv.?.finish(&other);
        try std.testing.expect(!accepted);
        try std.testing.expectEqual(lease.bytes, after.bytes);
        try std.testing.expectEqual(lease.bound, after.bound);
        try std.testing.expectEqual(promised + 2000, total);
    }
}

test "serving governor: held full lanes wait behind GPU memory work and recover, cancel or close cleanly" {
    const memory = @import("lane_host_memory.zig");
    for ([_]enum { recover, cancel, close, cpu }{ .recover, .cancel, .close, .cpu }) |action| {
        var r: Rig = undefined;
        try r.init(false);
        var started = false;
        var stopped = false;
        defer if (started) {
            if (!stopped) r.host.stop();
            r.core.deinit();
            r.target.deinit();
            r.cfg.deinit(a);
        } else r.deinit();
        var bank: MemoryBank = .{};
        r.host.folded_memory = bank.controller();
        var polls: [3]Poll = @splat(.{});
        const prompt: [1024]u32 = @splat(3);
        const request: api.Request = .{ .prompt = &prompt, .max_tokens = 1, .drafts = false };
        for (&polls, 1..) |*p, id| {
            try r.host.engine().submit(id, &request, .{ .ctx = p, .event = Poll.event });
            try std.testing.expect(r.host.admitOne());
        }
        try std.testing.expectEqual(r.host.info_.lanes, r.host.admitted.items.len);
        const op: api.MemoryOp = if (action == .cpu) .stats else .{ .init = .{ .cal_ids = &.{}, .prefix_ids = &.{}, .suffix_ids = &.{} } };
        const stats: api.MemoryOp = .stats;
        var ask: memory.Ask = .{ .op = &op };
        var behind: memory.Ask = .{ .op = &stats };
        try r.host.mem_ops.asks.append(a, &ask);
        try r.host.mem_ops.asks.append(a, &behind);
        r.enable();
        r.host.memory = .{ .ctx = &polls[0], .read = Poll.read };
        r.cfg.shared_heads = false;
        try r.host.start();
        started = true;
        try std.Io.sleep(std.testing.io, .fromMilliseconds(250), .awake);
        const reads = polls[0].reads.load(.acquire);
        try std.testing.expect(reads > 0 and reads <= 20);
        for (&polls) |*p| try std.testing.expect(!p.done.load(.acquire));
        r.host.lock();
        const count = r.host.mem_ops.asks.items.len;
        const done = ask.done and behind.done;
        r.host.unlock();
        try std.testing.expectEqual(@as(usize, if (action == .cpu) 0 else 2), count);
        try std.testing.expectEqual(action == .cpu, done);
        try std.testing.expectEqual(@as(u32, if (action == .cpu) 2 else 0), bank.execs.load(.acquire));
        if (action == .recover) polls[0].active.store(1000, .release);
        if (action == .cancel or action == .cpu) for (1..4) |id| r.host.engine().cancel(id);
        if (action != .close) {
            for (&polls) |*p| try p.wait();
            for (0..200) |_| {
                if (bank.execs.load(.acquire) == 2) break;
                try std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake);
            }
            try std.testing.expectEqual(@as(u32, 2), bank.execs.load(.acquire));
            r.host.lock();
            const remaining = r.host.mem_ops.asks.items.len;
            r.host.unlock();
            try std.testing.expectEqual(@as(usize, 0), remaining);
        }
        r.host.stop();
        stopped = true;
        try std.testing.expect(ask.done and behind.done);
        if (action == .close) {
            try std.testing.expectEqual(@as(u32, 0), bank.execs.load(.acquire));
            try std.testing.expectEqualStrings("the engine closed", ask.result.err.?);
            try std.testing.expectEqualStrings("the engine closed", behind.result.err.?);
        } else {
            try std.testing.expect(ask.result.err == null and behind.result.err == null);
        }
    }
}

test "serving governor: pressure recovering after one drop preserves other idle prefixes" {
    var r: Rig = undefined;
    try r.init(true);
    defer r.deinit();
    var snapshots: @import("prompt_cache_fake.zig").Fake = .{ .gpa = a };
    var store = pc.Store.init(a, snapshots.snapshots(), .{ .min_prompt = 0 }, 1000);
    defer store.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    for (0..3) |i| {
        const prompt = [_]u32{ @intCast(i + 1), 2, 3, 4, 5, 6 };
        _ = snapshots.pass(&store, &prompt, try store.begin(arena.allocator(), &prompt, 4, &.{}, &.{}, null, &.{}));
    }
    try std.testing.expectEqual(@as(usize, 3), snapshots.live);
    r.meter.snapshots = &snapshots;
    r.meter.active = 5976;
    r.meter.bytes_per_snapshot = 512;
    r.host.cache = &store;
    defer r.host.cache = null;
    pressure.step(&r.host);
    try std.testing.expectEqual(@as(usize, 2), snapshots.live);
    try std.testing.expectEqual(@as(usize, 2), store.entries.items.len);
    try std.testing.expectEqual(@as(u64, 1), store.counts.evicted);
    try std.testing.expect(r.meter.reads >= 2);
}

test "serving governor: warm prefill-ahead (max_tokens=0) admits under headroom and refuses under pressure" {
    var r: Rig = undefined;
    try r.init(true);
    defer r.deinit();
    priced(&r, .{});
    r.meter.active = 1000;
    var b: Box = .{};
    const prompt: [16]u32 = @splat(7);
    const warm_req: api.Request = .{ .prompt = &prompt, .max_tokens = 0, .drafts = false };
    // Without warm_turns support, max_tokens=0 fails closed even with ample memory headroom.
    r.host.info_.warm_turns = false;
    try std.testing.expectError(error.MemoryPressure, r.host.engine().submitWithBudget(10_000, 1, &warm_req, .{ .ctx = &b, .event = Box.event }));
    // With warm_turns enabled and headroom, max_tokens=0 warm prefill admits through budget check and LaneHost queue.
    r.host.info_.warm_turns = true;
    try r.host.engine().submitWithBudget(10_000, 2, &warm_req, .{ .ctx = &b, .event = Box.event });
    try std.testing.expect(r.host.admitOne());
    try std.testing.expect(b.done and b.n == 0);
    try std.testing.expectEqual(@as(u64, 0), r.host.kv.?.promised);
    // Oversized prompt or real allocator pressure still refuses fail-closed with MemoryPressure.
    const huge: [1200]u32 = @splat(7);
    const too_big: api.Request = .{ .prompt = &huge, .max_tokens = 0, .drafts = false };
    try std.testing.expectError(error.MemoryPressure, r.host.engine().submitWithBudget(10_000, 3, &too_big, .{ .ctx = &b, .event = Box.event }));
    r.meter.active = 9500;
    try std.testing.expectError(error.MemoryPressure, r.host.engine().submitWithBudget(10_000, 4, &warm_req, .{ .ctx = &b, .event = Box.event }));
}
