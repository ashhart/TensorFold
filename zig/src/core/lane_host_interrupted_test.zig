//! Interrupted prompt passes retain completed state through the real host and prompt store.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const t = std.testing;
const a = t.allocator;

const Reply = struct {
    ids: std.ArrayList(u32) = .empty,
    cached: ?u32 = null,
    reason: api.Reason = .failed,
    message: []const u8 = "",
    done: std.atomic.Value(bool) = .init(false),
    cancel_engine: ?api.Engine = null,
    status_engine: ?api.Engine = null, // read inside the finished event
    status: api.Status = .{},

    fn event(ctx: *anyopaque, id: api.Id, e: *const api.Event) void {
        const r: *Reply = @ptrCast(@alignCast(ctx));
        switch (e.*) {
            .prefilled => |n| r.cached = n,
            .tokens => |ids| {
                r.ids.appendSlice(a, ids) catch @panic("test allocation failed");
                if (r.cancel_engine) |engine| engine.cancel(id);
                r.cancel_engine = null;
            },
            .finished => |f| {
                var contexts: [2]u32 = undefined;
                if (r.status_engine) |engine| engine.status(&r.status, &contexts);
                r.reason = f.reason;
                r.message = f.message;
                r.done.store(true, .release);
            },
            else => {},
        }
    }

    fn wait(r: *Reply) !api.Reason {
        const until = std.Io.Clock.awake.now(t.io).toNanoseconds() + 5 * std.time.ns_per_s;
        while (!r.done.load(.acquire)) {
            if (std.Io.Clock.awake.now(t.io).toNanoseconds() >= until) return error.RequestTimedOut;
            try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
        }
        return r.reason;
    }

    fn exact(r: *const Reply, input: []const u32) !void {
        var history: std.ArrayList(u32) = .empty;
        defer history.deinit(a);
        try history.appendSlice(a, input);
        try t.expectEqual(@as(usize, 12), r.ids.items.len);
        for (r.ids.items) |id| {
            try t.expectEqual(lanes.fake.next(history.items, null, history.items.len), id);
            try history.append(a, id);
        }
    }
};

const Driver = struct {
    target: *lanes.fake.Fake,
    engine: api.Engine,
    id: api.Id = 1,
    stop_at: ?usize = 4,
    started_at: u32 = 0,
    saves: usize = 0,
    steps: usize = 0,
    cancels: usize = 0,
    fail_prefill: bool = false,
    cancel_before_failure: bool = false,
    fail_save: bool = false,
    fail_cancel: bool = false,
    /// Rows a step takes, and whether the prompt's last row runs alone (the E4B's serial windows: 128, then 129).
    rows: usize = 4,
    lone_last: bool = false,

    fn of(ctx: *anyopaque) *Driver {
        return @ptrCast(@alignCast(ctx));
    }

    fn prefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        while (!try step(ptr, s, 0)) {}
    }

    fn step(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) !bool {
        _ = max_rows; // the fake's chunk count already bounds each step
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        const d = of(f.prefill_hook_ctx.?);
        d.steps += 1;
        const got = try f.lanes.getOrPut(a, s);
        if (!got.found_existing) got.value_ptr.* = .{};
        const h = &got.value_ptr.history;
        if (!got.found_existing) {
            if (s.reuse.saved) |saved| {
                const kept: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
                try h.appendSlice(a, kept.items);
                s.cached = s.reuse.at;
            }
            d.started_at = s.cached;
        }
        if (d.stop_at == h.items.len) {
            if (d.fail_prefill) {
                if (d.cancel_before_failure) d.engine.cancel(d.id);
                return error.GpuFailed;
            }
            d.engine.cancel(d.id);
        }
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(@intCast(h.items.len));
            return error.Cancelled;
        }
        const last = s.prompt_len - 1;
        const end = if (d.lone_last and h.items.len < last) @min(h.items.len + d.rows, last) else @min(h.items.len + d.rows, s.prompt_len);
        try h.appendSlice(a, s.prompt()[h.items.len..end]);
        s.fill_at.store(@intCast(end), .monotonic);
        if (d.stop_at == end and !d.fail_prefill) d.engine.cancel(d.id);
        return end == s.prompt_len;
    }

    fn cancelPrefill(ptr: *anyopaque, s: *lanes.Stream) !void {
        const f: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        of(f.prefill_hook_ctx.?).cancels += 1;
        if (of(f.prefill_hook_ctx.?).fail_cancel) return error.PeerFailed;
        const l = f.lanes.getPtr(s) orelse return;
        s.keepInterruptedPrefill(@intCast(l.history.items.len));
    }

    fn bytes(_: *anyopaque, _: u32) u64 {
        return 100;
    }
    fn save(ctx: *anyopaque, owner: ?*anyopaque, at: u32) !pc.Saved {
        const d = of(ctx);
        if (d.fail_save) return error.SnapshotFailed;
        const saved = try d.target.save(@ptrCast(@alignCast(owner.?)), at);
        d.saves += 1;
        return saved;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
        return error.BackendRestores;
    }
    fn drop(ctx: *anyopaque, saved: pc.Saved) void {
        of(ctx).target.drop(saved);
    }

    fn submit(d: *Driver, request: *const api.Request, reply: *Reply) !void {
        try d.engine.submit(d.id, request, .{ .ctx = reply, .event = Reply.event });
    }
};

const snapshots: pc.Snapshots.VTable = .{
    .bytes = Driver.bytes,
    .save = Driver.save,
    .restore = Driver.restore,
    .drop = Driver.drop,
};
const long_prompt: [1024]u32 = @splat(3);
const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3 };

fn repeated(stepped: bool, reserved: bool, cancel_hook: bool) !void {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var vt = target.backend().vtable.*;
    vt.prefill = Driver.prefill;
    vt.prefill_step = if (stepped) Driver.step else null;
    vt.cancel_prefill = if (cancel_hook) Driver.cancelPrefill else null;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, .{ .ptr = &target, .vtable = &vt }, clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, t.io, &core, .{ .lanes = 2 });
    var driver: Driver = .{ .target = &target, .engine = host.engine() };
    target.prefill_hook_ctx = &driver;
    var store = pc.Store.init(a, .{ .ptr = &driver, .vtable = &snapshots }, .{ .min_prompt = 0 }, if (reserved) 100 else 200);
    defer store.deinit();
    host.cache = &store;
    try host.start();
    defer host.stop();
    const request: api.Request = .{ .prompt = &prompt, .max_tokens = 12, .history_len = if (reserved) 12 else 0 };
    const stops = [_]usize{ 4, 4, 8 };
    const starts = [_]u32{ 0, 4, 4 };
    const saves = [_]usize{ 1, 1, 2 };
    for (stops, starts, saves) |stop, start, count| {
        driver.stop_at = stop;
        var reply: Reply = .{};
        defer reply.ids.deinit(a);
        try driver.submit(&request, &reply);
        try t.expectEqual(api.Reason.cancelled, try reply.wait());
        try t.expectEqual(start, driver.started_at);
        try t.expectEqual(count, driver.saves);
        try t.expectEqual(@as(usize, 0), reply.ids.items.len);
        driver.id += 1;
    }
    driver.stop_at = null;
    var resumed: Reply = .{};
    defer resumed.ids.deinit(a);
    var plain: Reply = .{};
    defer plain.ids.deinit(a);
    var plain_request = request;
    plain_request.drafts = false;
    try driver.submit(&request, &resumed);
    driver.id += 1;
    try driver.submit(&plain_request, &plain);
    try t.expectEqual(api.Reason.length, try resumed.wait());
    try t.expectEqual(api.Reason.length, try plain.wait());
    try t.expectEqual(@as(?u32, 8), resumed.cached);
    try t.expectEqual(@as(?u32, 8), plain.cached);
    try resumed.exact(&prompt);
    try t.expectEqualSlices(u32, resumed.ids.items, plain.ids.items);
    var edited = prompt;
    edited[0] += 1;
    var changed = request;
    changed.prompt = &edited;
    var reply: Reply = .{};
    defer reply.ids.deinit(a);
    driver.id += 1;
    try driver.submit(&changed, &reply);
    try t.expectEqual(api.Reason.length, try reply.wait());
    try t.expectEqual(@as(?u32, 0), reply.cached);
    try reply.exact(&edited);
}

test "interrupted prefill: whole passes retain repeated progress and concurrent retries equal fresh" {
    try repeated(false, false, true);
}

test "interrupted prefill: cancellation between host steps retains progress and concurrent retries equal fresh" {
    try repeated(true, false, true);
}

test "interrupted prefill: cache refusals, zero progress and backend failures leave clean retries" {
    for ([_]bool{ false, true }) |stepped| for ([_][]const u32{ &prompt, &long_prompt }) |input| {
        try cleanRetries(input, stepped);
    };
}

fn cleanRetries(input: []const u32, stepped: bool) !void {
    for (0..8) |mode| {
        var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(a);
        var target: lanes.fake.Fake = .{ .gpa = a };
        defer target.deinit();
        var vt = target.backend().vtable.*;
        vt.prefill = Driver.prefill;
        vt.prefill_step = if (stepped or mode >= 5) Driver.step else null;
        vt.cancel_prefill = Driver.cancelPrefill;
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, .{ .ptr = &target, .vtable = &vt }, clock.clock());
        defer core.deinit();
        var host = api.LaneHost.init(a, t.io, &core, .{ .lanes = 2 });
        var driver: Driver = .{
            .target = &target,
            .engine = host.engine(),
            .stop_at = if (mode == 6) null else if (mode == 3) 0 else 4,
            .fail_save = mode == 2,
            .fail_prefill = mode == 4 or mode == 7,
            .cancel_before_failure = mode == 7,
            .fail_cancel = mode == 5 or mode == 6,
        };
        target.prefill_hook_ctx = &driver;
        var store = pc.Store.init(a, .{ .ptr = &driver, .vtable = &snapshots }, .{ .min_prompt = 0 }, if (mode == 1) 0 else 200);
        defer store.deinit();
        if (mode != 0) host.cache = &store;
        try host.start();
        defer host.stop();
        const request: api.Request = .{ .prompt = input, .max_tokens = 12 };
        var stopped: Reply = .{ .cancel_engine = if (mode == 6) driver.engine else null, .status_engine = driver.engine };
        defer stopped.ids.deinit(a);
        try driver.submit(&request, &stopped);
        try t.expectEqual(if (mode == 4 or mode == 5 or mode == 7) api.Reason.failed else .cancelled, try stopped.wait());
        try t.expectEqualStrings(if (mode == 4 or mode == 7) "GpuFailed" else if (mode == 5) "PeerFailed" else "", stopped.message);
        if (mode == 4 or mode == 5 or mode == 7) try t.expectEqual(@as(usize, @intFromBool(mode == 5)), driver.cancels);
        try t.expectEqual(@as(u32, 0), stopped.status.running); // cancelled or failed, it left the status before the event
        try t.expectEqual(@as(usize, 0), stopped.status.streams);
        try t.expectEqual(@as(u64, 0), stopped.status.generation_tokens);
        try t.expectEqual(@as(usize, 0), store.entries.items.len);
        try t.expectEqual(@as(usize, 0), driver.saves);
        driver.stop_at = null;
        driver.id += 1;
        var retry: Reply = .{};
        defer retry.ids.deinit(a);
        try driver.submit(&request, &retry);
        try t.expectEqual(api.Reason.length, try retry.wait());
        try t.expectEqual(@as(?u32, 0), retry.cached);
        try retry.exact(input);
    }
}

test "interrupted prefill: uncancelled whole and stepped paths do no retention work" {
    for ([_]bool{ false, true }) |stepped| {
        for ([_]bool{ false, true }) |enabled| {
            var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
            defer cfg.deinit(a);
            var target: lanes.fake.Fake = .{ .gpa = a };
            defer target.deinit();
            var vt = target.backend().vtable.*;
            vt.prefill = Driver.prefill;
            vt.prefill_step = if (stepped) Driver.step else null;
            vt.cancel_prefill = if (enabled) Driver.cancelPrefill else null;
            var clock: lanes.fake.FixedClock = .{};
            var core = lanes.Engine.init(a, &cfg, .{ .ptr = &target, .vtable = &vt }, clock.clock());
            defer core.deinit();
            var host = api.LaneHost.init(a, t.io, &core, .{ .lanes = 2 });
            var driver: Driver = .{ .target = &target, .engine = host.engine(), .stop_at = null };
            target.prefill_hook_ctx = &driver;
            var store = pc.Store.init(a, .{ .ptr = &driver, .vtable = &snapshots }, .{ .min_prompt = 0 }, 200);
            defer store.deinit();
            host.cache = &store;
            try host.start();
            defer host.stop();
            const request: api.Request = .{ .prompt = &prompt, .max_tokens = 12 };
            var reply: Reply = .{};
            defer reply.ids.deinit(a);
            try driver.submit(&request, &reply);
            try t.expectEqual(api.Reason.length, try reply.wait());
            try reply.exact(&prompt);
            try t.expectEqual(@as(?u32, 0), reply.cached);
            try t.expectEqual(@as(usize, 4), driver.steps);
            try t.expectEqual(@as(usize, 0), driver.cancels);
            try t.expectEqual(@as(usize, 0), driver.saves);
        }
    }
}

test "interrupted prefill: cancellation spends its unneeded future promise on completed progress" {
    try repeated(false, true, true);
    try repeated(true, true, true);
}

test "preempt prefill: completed chunks survive cancellation without an optional backend cancel hook" {
    try repeated(true, false, false);
    try repeated(true, true, false);
}

test "interrupted prefill: a planned pass cancelled off its resume grid keeps no state lookup rejects" {
    const words: [130]u32 = @splat(3);
    for ([_]bool{ false, true }) |stepped| for ([_]usize{ 128, 129 }) |stop| {
        var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(a);
        var target: lanes.fake.Fake = .{ .gpa = a };
        defer target.deinit();
        var vt = target.backend().vtable.*;
        vt.prefill = Driver.prefill;
        vt.prefill_step = if (stepped) Driver.step else null;
        vt.cancel_prefill = Driver.cancelPrefill;
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, .{ .ptr = &target, .vtable = &vt }, clock.clock());
        defer core.deinit();
        var host = api.LaneHost.init(a, t.io, &core, .{ .lanes = 2 });
        var driver: Driver = .{ .target = &target, .engine = host.engine(), .stop_at = stop, .rows = 128, .lone_last = true };
        target.prefill_hook_ctx = &driver;
        // gemma4.zig's E4B rules: resume and keep only on the 128-row grid
        var store = pc.Store.init(a, .{ .ptr = &driver, .vtable = &snapshots }, .{ .planned = true, .grid = 128, .min_prompt = 0 }, 200);
        defer store.deinit();
        host.cache = &store;
        try host.start();
        defer host.stop();
        const request: api.Request = .{ .prompt = &words, .max_tokens = 12 };
        var stopped: Reply = .{};
        defer stopped.ids.deinit(a);
        try driver.submit(&request, &stopped);
        try t.expectEqual(api.Reason.cancelled, try stopped.wait());
        for (store.entries.items) |e| try t.expect(store.usable(e.at, &.{}));
        try t.expectEqual(@as(usize, @intFromBool(stop == 128)), driver.saves);
        driver.stop_at = null;
        driver.id += 1;
        var retry: Reply = .{};
        defer retry.ids.deinit(a);
        try driver.submit(&request, &retry);
        try t.expectEqual(api.Reason.length, try retry.wait());
        try t.expectEqual(@as(?u32, if (stop == 128) 128 else 0), retry.cached);
        try retry.exact(&words);
    };
}

test "interrupted prefill: a cancelled pass is kept where its own lookup resumes, for planned and unplanned families alike" {
    // the request's chunk starts; the fake steps every 4 rows, so 8 is a cut but no start
    const starts = [_]u32{ 4, 12 };
    for ([_]bool{ false, true }) |planned| for ([_]bool{ false, true }) |stepped| for ([_]usize{ 4, 8, 12 }) |stop| {
        var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(a);
        var target: lanes.fake.Fake = .{ .gpa = a };
        defer target.deinit();
        var vt = target.backend().vtable.*;
        vt.prefill = Driver.prefill;
        vt.prefill_step = if (stepped) Driver.step else null;
        vt.cancel_prefill = Driver.cancelPrefill;
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, .{ .ptr = &target, .vtable = &vt }, clock.clock());
        defer core.deinit();
        var host = api.LaneHost.init(a, t.io, &core, .{ .lanes = 2 });
        var driver: Driver = .{ .target = &target, .engine = host.engine(), .stop_at = stop };
        target.prefill_hook_ctx = &driver;
        var store = pc.Store.init(a, .{ .ptr = &driver, .vtable = &snapshots }, .{ .planned = planned, .grid = 128, .min_prompt = 0 }, 200);
        defer store.deinit();
        host.cache = &store;
        try host.start();
        defer host.stop();
        const request: api.Request = .{ .prompt = &prompt, .max_tokens = 12, .chunks = &starts };
        var stopped: Reply = .{};
        defer stopped.ids.deinit(a);
        try driver.submit(&request, &stopped);
        try t.expectEqual(api.Reason.cancelled, try stopped.wait());
        // kept when lookup would resume it: an unplanned store anywhere, a planned one at a start
        const kept = !planned or stop != 8;
        try t.expectEqual(kept, store.usable(@intCast(stop), &starts));
        try t.expectEqual(@as(usize, @intFromBool(kept)), driver.saves);
        try t.expectEqual(@as(usize, @intFromBool(kept)), store.entries.items.len);
        driver.stop_at = null;
        driver.id += 1;
        var retry: Reply = .{};
        defer retry.ids.deinit(a);
        try driver.submit(&request, &retry);
        try t.expectEqual(api.Reason.length, try retry.wait());
        try t.expectEqual(@as(?u32, if (kept) @intCast(stop) else 0), retry.cached);
        try retry.exact(&prompt);
    };
}
