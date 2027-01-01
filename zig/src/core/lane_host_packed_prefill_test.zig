//! Live LaneHost integration tests for packed multi-request bit-exact prefill (B >= 2) vs serial B=1.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const lpp = @import("lane_host_packed_prefill.zig");
const pc = api.prompt_cache;
const pp = @import("packed_prefill/root.zig");
const t = std.testing;
const gpa = std.testing.allocator;

const Box = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    cached: ?u32 = null,
    done: ?api.Reason = null,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(t.io);
        defer b.mutex.unlock(t.io);
        switch (e.*) {
            .prefilled => |c| b.cached = c,
            .tokens => |toks| b.tokens.appendSlice(gpa, toks) catch {},
            .finished => |f| b.done = f.reason,
            else => {},
        }
    }

    fn wait(b: *Box) !api.Reason {
        const began = std.Io.Clock.awake.now(t.io).toNanoseconds();
        while (true) {
            b.mutex.lockUncancelable(t.io);
            const d = b.done;
            b.mutex.unlock(t.io);
            if (d) |r| return r;
            if (std.Io.Clock.awake.now(t.io).toNanoseconds() - began > 4 * std.time.ns_per_s) return error.RequestTimedOut;
            std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

fn fillPrompt(buf: []u32, seed: u32) void {
    for (buf, 0..) |*slot, i| slot.* = @intCast((seed * 17 + @as(u32, @intCast(i)) * 7 + 3) % lanes.fake.vocab);
}

/// Runs `requests` strictly serially (lanes = 1, packed_prefill off) to obtain exact B=1 reference replies.
fn collectSerial(requests: []const api.Request, image_words: bool, out_tokens: []std.ArrayList(u32)) !void {
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .image_words = image_words };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 1 });
    try host.start();
    defer host.stop();
    const eng = host.engine();
    for (requests, 0..) |*req, i| {
        var box: Box = .{};
        defer box.tokens.deinit(gpa);
        try eng.submit(@intCast(i + 1), req, .{ .ctx = &box, .event = Box.event });
        try t.expectEqual(api.Reason.length, try box.wait());
        try out_tokens[i].appendSlice(gpa, box.tokens.items);
    }
}

test "packed prefill live: accepted and declined cohorts match serial B=1 token-for-token" {
    const lens = [_]usize{ 36, 48, 64, 40, 56, 44 };
    var storage: [6][64]u32 = undefined;
    var requests: [6]api.Request = undefined;
    var serial_out: [6]std.ArrayList(u32) = @splat(.empty);
    defer for (&serial_out) |*s| s.deinit(gpa);
    for (lens, 0..) |len, i| {
        fillPrompt(storage[i][0..len], @intCast(10 + i));
        requests[i] = .{ .prompt = storage[i][0..len], .max_tokens = 12, .drafts = false };
    }
    try collectSerial(&requests, false, &serial_out);

    for ([_]bool{ false, true }) |decline| {
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var backend = target.batched();
        var table = backend.vtable.*;
        if (decline) table.prefill_many = DeclinedCohort.prefill;
        backend.vtable = &table;
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, backend, clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 8 });
        try t.expect(lpp.configureNative(&host));

        var boxes: [6]Box = @splat(.{});
        defer for (&boxes) |*b| b.tokens.deinit(gpa);
        const eng = host.engine();
        for (&requests, &boxes, 0..) |*req, *box, i| {
            try eng.submit(@intCast(i + 1), req, .{ .ctx = box, .event = Box.event });
        }
        try host.start();
        defer host.stop();
        for (&boxes, &serial_out) |*box, *ref| {
            try t.expectEqual(api.Reason.length, try box.wait());
            try t.expectEqualSlices(u32, ref.items, box.tokens.items);
        }
        try t.expectEqual(@as(usize, 6), target.many_streams);
        if (decline) {
            try t.expectEqual(@as(u64, 0), host.packed_prefill.stats.cohorts_dispatched);
            try t.expectEqual(@as(u64, 0), host.packed_prefill.stats.packed_tokens);
            try t.expectEqual(@as(u64, 6), host.packed_prefill.stats.solo_fallbacks);
        } else {
            try t.expect(host.packed_prefill.stats.cohorts_dispatched >= 1);
            try t.expectEqual(@as(u64, 6), host.packed_prefill.stats.packed_lanes);
            try t.expectEqual(@as(u64, 288), host.packed_prefill.stats.packed_tokens);
            try t.expect(target.many_passes >= 1);
        }
    }
}

const DeclinedCohort = struct {
    fn prefill(ptr: *anyopaque, streams: []const *lanes.Stream) anyerror!bool {
        const target: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        target.many_streams += streams.len; // in this control, count attempts instead of accepted work
        return false;
    }
};

const FakePackedExec = struct {
    target: *lanes.fake.Fake,
    calls: usize = 0,
    total_lanes: usize = 0,
    total_active_tokens: u64 = 0,

    fn execute(
        ctx: *anyopaque,
        batch: *const pp.PackedPrefillBatch,
        streams: []const *lanes.Stream,
        report: *lpp.ExecutionReport,
    ) anyerror!bool {
        const self: *FakePackedExec = @ptrCast(@alignCast(ctx));
        try batch.validate();
        if (batch.lane_count != streams.len or batch.lane_count < pp.min_batch) return error.InvalidBatch;
        for (streams) |s| if (s.images.len != 0 or s.audios.len != 0) return error.VisionLeaked;
        const ok = try self.target.batched().vtable.prefill_many.?(self.target, streams);
        if (ok) {
            for (0..streams.len) |i| report.markPrefilled(i);
            self.calls += 1;
            self.total_lanes += batch.lane_count;
            self.total_active_tokens += batch.active_tokens;
        }
        return ok;
    }
};

test "packed prefill live: vision request fails closed to solo while text peers execute via PackedExecutor" {
    var storage: [5][64]u32 = undefined;
    var requests: [5]api.Request = undefined;
    const pixels = [_]f32{ 0.5, 0.25, 0.75, 1.0 };
    const imgs = [_]api.Image{.{ .pixels = &pixels, .gh = 1, .gw = 2, .at = 4, .tokens = 8, .hash = 0x1234_5678_9abc_def0 }};
    var serial_out: [5]std.ArrayList(u32) = @splat(.empty);
    defer for (&serial_out) |*s| s.deinit(gpa);
    for (0..5) |i| {
        fillPrompt(&storage[i], @intCast(50 + i));
        requests[i] = .{ .prompt = &storage[i], .max_tokens = 10, .drafts = false, .images = if (i == 2) &imgs else &.{} };
    }
    try collectSerial(&requests, true, &serial_out);

    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .image_words = true };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 8 });
    var exec: FakePackedExec = .{ .target = &target };
    host.packed_prefill.enable(.{ .max_concurrency = 8, .min_efficiency_bps = 5000 }, pp.CostModel.moeBandwidthBound());
    host.packed_prefill.setExecutor(.{ .ctx = &exec, .execute = FakePackedExec.execute });

    var boxes: [5]Box = @splat(.{});
    defer for (&boxes) |*b| b.tokens.deinit(gpa);
    const eng = host.engine();
    for (&requests, &boxes, 0..) |*req, *box, i| {
        try eng.submit(@intCast(i + 1), req, .{ .ctx = box, .event = Box.event });
    }
    try host.start();
    defer host.stop();
    for (&boxes, &serial_out) |*box, *ref| {
        try t.expectEqual(api.Reason.length, try box.wait());
        try t.expectEqualSlices(u32, ref.items, box.tokens.items);
    }
    try t.expectEqual(@as(usize, 1), exec.calls);
    try t.expectEqual(@as(usize, 4), exec.total_lanes);
    try t.expectEqual(@as(u64, 256), exec.total_active_tokens);
    try t.expectEqual(@as(u64, 1), host.packed_prefill.stats.vision_fallbacks);
    try t.expectEqual(@as(u64, 1), host.packed_prefill.stats.cohorts_dispatched);
    try t.expectEqual(@as(u64, 4), host.packed_prefill.stats.packed_lanes);
}

test "packed prefill live: max_concurrency 1 disables packing completely with exact serial parity" {
    var storage: [4][64]u32 = undefined;
    var requests: [4]api.Request = undefined;
    var serial_out: [4]std.ArrayList(u32) = @splat(.empty);
    defer for (&serial_out) |*s| s.deinit(gpa);
    for (0..4) |i| {
        fillPrompt(&storage[i], @intCast(80 + i));
        requests[i] = .{ .prompt = &storage[i], .max_tokens = 8, .drafts = false };
    }
    try collectSerial(&requests, false, &serial_out);

    for ([_]struct { lanes: u32, max_c: u32 }{ .{ .lanes = 1, .max_c = 8 }, .{ .lanes = 4, .max_c = 1 } }) |case| {
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, target.batched(), clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = case.lanes });
        host.packed_prefill.enable(.{ .max_concurrency = case.max_c, .min_efficiency_bps = 5000 }, pp.CostModel.moeBandwidthBound());
        var boxes: [4]Box = @splat(.{});
        defer for (&boxes) |*b| b.tokens.deinit(gpa);
        const eng = host.engine();
        for (&requests, &boxes, 0..) |*req, *box, i| {
            try eng.submit(@intCast(i + 1), req, .{ .ctx = box, .event = Box.event });
        }
        try host.start();
        defer host.stop();
        for (&boxes, &serial_out) |*box, *ref| {
            try t.expectEqual(api.Reason.length, try box.wait());
            try t.expectEqualSlices(u32, ref.items, box.tokens.items);
        }
        try t.expectEqual(@as(u64, 0), host.packed_prefill.stats.cohorts_dispatched);
        try t.expectEqual(@as(usize, 0), target.many_passes);
    }
}

test "packed prefill live: per-lane failure isolation and empirical EMA regression guard preserve replies" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;

    var storage: [4][64]u32 = undefined;
    var requests: [4]api.Request = undefined;
    var serial_out: [4]std.ArrayList(u32) = @splat(.empty);
    defer for (&serial_out) |*s| s.deinit(gpa);
    for (0..4) |i| {
        fillPrompt(&storage[i], @intCast(120 + i));
        requests[i] = .{ .prompt = &storage[i], .max_tokens = 8, .drafts = false };
    }
    try collectSerial(&requests, false, &serial_out);

    // Part A: lane 2 fails inside cohort -> lane 2 fails cleanly, peers 0, 1, 3 finish matching serial B=1.
    {
        var reqs_fail = requests;
        reqs_fail[2].sampling = .{ .seed = 9, .temperature = 0.7, .top_k = 5 };
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa, .refuse_sampled = true };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, target.batched(), clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 4 });
        host.packed_prefill.enable(.{ .max_concurrency = 4, .min_efficiency_bps = 5000 }, pp.CostModel.moeBandwidthBound());
        var boxes: [4]Box = @splat(.{});
        defer for (&boxes) |*b| b.tokens.deinit(gpa);
        const eng = host.engine();
        for (&reqs_fail, &boxes, 0..) |*req, *box, i| {
            try eng.submit(@intCast(i + 1), req, .{ .ctx = box, .event = Box.event });
        }
        {
            try host.start();
            defer host.stop();
            for (&boxes, &serial_out, 0..) |*box, *ref, i| {
                if (i == 2) {
                    try t.expectEqual(api.Reason.failed, try box.wait());
                } else {
                    try t.expectEqual(api.Reason.length, try box.wait());
                    try t.expectEqualSlices(u32, ref.items, box.tokens.items);
                }
            }
        }
        try t.expectEqual(@as(u64, 1), host.packed_prefill.stats.isolated_failures);
        try t.expectEqual(@as(usize, 0), target.lanes.count());
        try t.expectEqual(@as(usize, 0), core.activeCount());
    }

    // Part B: empirical EMA showing packed shapes slower than serial forces solo fallback with zero regression.
    {
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, target.batched(), clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 4 });
        host.packed_prefill.enable(.{ .max_concurrency = 4, .min_efficiency_bps = 5000 }, pp.CostModel.moeBandwidthBound());
        for (0..6) |_| {
            host.packed_prefill.cost.observeSolo(64, 100_000);
            for (pp.default_shapes) |s| host.packed_prefill.cost.observePacked(s.id, 128, 2, 5_000_000);
        }
        var boxes: [4]Box = @splat(.{});
        defer for (&boxes) |*b| b.tokens.deinit(gpa);
        const eng = host.engine();
        for (&requests, &boxes, 0..) |*req, *box, i| {
            try eng.submit(@intCast(i + 1), req, .{ .ctx = box, .event = Box.event });
        }
        try host.start();
        defer host.stop();
        for (&boxes, &serial_out) |*box, *ref| {
            try t.expectEqual(api.Reason.length, try box.wait());
            try t.expectEqualSlices(u32, ref.items, box.tokens.items);
        }
        try t.expectEqual(@as(u64, 0), host.packed_prefill.stats.cohorts_dispatched);
        try t.expect(host.packed_prefill.stats.cost_fallbacks >= 4);
        try t.expectEqual(@as(usize, 0), target.many_passes);
    }
}

test "packed prefill live: mixed warm-prefix resumed and cold turns pack with exact pos_offset and serial parity" {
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
    const WarmExec = struct {
        target: *lanes.fake.Fake,
        warm_lanes: usize = 0,
        cold_lanes: usize = 0,
        active_tokens: u64 = 0,
        fn execute(
            ctx: *anyopaque,
            batch: *const pp.PackedPrefillBatch,
            streams: []const *lanes.Stream,
            report: *lpp.ExecutionReport,
        ) anyerror!bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try batch.validate();
            for (batch.lanes) |l| {
                if (l.pos_offset > 0) self.warm_lanes += 1 else self.cold_lanes += 1;
            }
            self.active_tokens += batch.active_tokens;
            const ok = try self.target.batched().vtable.prefill_many.?(self.target, streams);
            if (ok) for (0..streams.len) |i| report.markPrefilled(i);
            return ok;
        }
    };

    var prefix: [64]u32 = undefined;
    fillPrompt(&prefix, 200);
    var seed_prompt: [68]u32 = undefined;
    @memcpy(seed_prompt[0..64], &prefix);
    fillPrompt(seed_prompt[64..], 205);
    var p0: [104]u32 = undefined;
    var p1: [112]u32 = undefined;
    var p2: [52]u32 = undefined;
    var p3: [56]u32 = undefined;
    @memcpy(p0[0..64], &prefix);
    fillPrompt(p0[64..], 201);
    @memcpy(p1[0..64], &prefix);
    fillPrompt(p1[64..], 202);
    fillPrompt(&p2, 203);
    fillPrompt(&p3, 204);

    const requests = [_]api.Request{
        .{ .prompt = &p0, .max_tokens = 10, .drafts = false, .history_len = 64 },
        .{ .prompt = &p1, .max_tokens = 10, .drafts = false, .history_len = 64 },
        .{ .prompt = &p2, .max_tokens = 10, .drafts = false },
        .{ .prompt = &p3, .max_tokens = 10, .drafts = false },
    };
    var serial_out: [4]std.ArrayList(u32) = @splat(.empty);
    defer for (&serial_out) |*s| s.deinit(gpa);
    try collectSerial(&requests, false, &serial_out);

    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var store = pc.Store.init(gpa, .{ .ptr = &target, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_gap = 4, .min_prompt = 0 }, 1 << 20);
    defer store.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    // Seed the shared 64-token prefix into prompt_cache before launching the mixed concurrent burst.
    {
        var seed_host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 2 });
        seed_host.cache = &store;
        try seed_host.start();
        defer seed_host.stop();
        const seed_req: api.Request = .{ .prompt = &seed_prompt, .max_tokens = 1, .drafts = false, .history_len = 64 };
        var seed_box: Box = .{};
        defer seed_box.tokens.deinit(gpa);
        try seed_host.engine().submit(99, &seed_req, .{ .ctx = &seed_box, .event = Box.event });
        try t.expectEqual(api.Reason.length, try seed_box.wait());
        try t.expect(store.entries.items.len >= 1);
    }

    var boxes: [4]Box = @splat(.{});
    defer for (&boxes) |*b| b.tokens.deinit(gpa);
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 4 });
    host.cache = &store;
    var exec: WarmExec = .{ .target = &target };
    host.packed_prefill.enable(.{ .max_concurrency = 4, .allow_resumed = true, .min_efficiency_bps = 5000 }, pp.CostModel.moeBandwidthBound());
    host.packed_prefill.setExecutor(.{ .ctx = &exec, .execute = WarmExec.execute });
    for (&requests, &boxes, 0..) |*req, *box, i| {
        try host.engine().submit(@intCast(10 + i), req, .{ .ctx = box, .event = Box.event });
    }
    try host.start();
    defer host.stop();
    for (&boxes, &serial_out, 0..) |*box, *ref, i| {
        try t.expectEqual(api.Reason.length, try box.wait());
        try t.expectEqualSlices(u32, ref.items, box.tokens.items);
        if (i < 2) {
            try t.expectEqual(@as(?u32, 64), box.cached);
        } else {
            try t.expectEqual(@as(?u32, 0), box.cached);
        }
    }
    try t.expectEqual(@as(usize, 2), exec.warm_lanes);
    try t.expectEqual(@as(usize, 2), exec.cold_lanes);
    try t.expectEqual(@as(u64, 40 + 48 + 52 + 56), exec.active_tokens);
    try t.expectEqual(@as(u64, 1), host.packed_prefill.stats.cohorts_dispatched);
    try t.expectEqual(@as(u64, 4), host.packed_prefill.stats.packed_lanes);
}

test "packed prefill live: partial executor OOM rolls back owned lanes cleanly before solo retry" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;

    const StrictBackend = struct {
        fake: *lanes.fake.Fake,
        duplicate_attempts: usize = 0,
        release_calls: usize = 0,

        const vtable: lanes.backend.Backend.VTable = .{
            .prefill = prefillStrict,
            .first = firstFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .keep = keepFn,
            .draft = draftFn,
            .release = releaseTracked,
            .reports_fill = true,
        };

        fn backend(self: *@This()) lanes.backend.Backend {
            return .{ .ptr = self, .vtable = &vtable, .chunk_invariant = true };
        }

        fn prefillStrict(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (self.fake.lanes.contains(s)) {
                self.duplicate_attempts += 1;
                return error.DuplicateLane;
            }
            return self.fake.backend().prefill(s);
        }

        fn firstFn(ptr: *anyopaque, s: *lanes.Stream, pos: u64) anyerror!u64 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().first(s, pos);
        }

        fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: lanes.backend.Feed, pos: u64) anyerror!u64 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().queue(s, feed, pos);
        }

        fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().read(handle);
        }

        fn verifyFn(ptr: *anyopaque, ws: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().verify(ws, out);
        }

        fn keepFn(ptr: *anyopaque, ws: []const lanes.backend.Window, paths: []const []const u32) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().keep(ws, paths);
        }

        fn draftFn(ptr: *anyopaque, reqs: []const lanes.backend.DraftRequest) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().draft(reqs);
        }

        fn releaseTracked(ptr: *anyopaque, s: *lanes.Stream) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (self.fake.lanes.contains(s)) self.release_calls += 1;
            self.fake.backend().release(s);
        }
    };

    const PartialOomExec = struct {
        strict: *StrictBackend,
        report_owned: bool,
        calls: usize = 0,

        fn execute(
            ctx: *anyopaque,
            batch: *const pp.PackedPrefillBatch,
            streams: []const *lanes.Stream,
            report: *lpp.ExecutionReport,
        ) anyerror!bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try batch.validate();
            self.calls += 1;
            try self.strict.backend().prefill(streams[0]);
            if (self.report_owned) report.markPrefilled(0);
            return error.OutOfMemory;
        }
    };

    var storage: [4][64]u32 = undefined;
    var base_reqs: [4]api.Request = undefined;
    var serial_out: [4]std.ArrayList(u32) = @splat(.empty);
    defer for (&serial_out) |*s| s.deinit(gpa);
    for (0..4) |i| {
        fillPrompt(&storage[i], @intCast(310 + i));
        base_reqs[i] = .{ .prompt = &storage[i], .max_tokens = 8, .drafts = false };
    }
    try collectSerial(&base_reqs, false, &serial_out);

    for ([_]bool{ true, false }) |report_owned| {
        var reqs = base_reqs;
        reqs[1].sampling = .{ .seed = 5, .temperature = 0.7, .top_k = 4 };
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa, .refuse_sampled = true };
        defer target.deinit();
        var strict: StrictBackend = .{ .fake = &target };
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, strict.backend(), clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 4 });
        var exec: PartialOomExec = .{ .strict = &strict, .report_owned = report_owned };
        host.packed_prefill.enable(.{ .max_concurrency = 4, .min_efficiency_bps = 5000 }, pp.CostModel.moeBandwidthBound());
        host.packed_prefill.setExecutor(.{ .ctx = &exec, .execute = PartialOomExec.execute });

        var boxes: [4]Box = @splat(.{});
        defer for (&boxes) |*b| b.tokens.deinit(gpa);
        for (&reqs, &boxes, 0..) |*req, *box, i| {
            try host.engine().submit(@intCast(1 + i), req, .{ .ctx = box, .event = Box.event });
        }
        {
            try host.start();
            defer host.stop();
            for (&boxes, &serial_out, 0..) |*box, *ref, i| {
                if (i == 1) {
                    try t.expectEqual(api.Reason.failed, try box.wait());
                } else {
                    try t.expectEqual(api.Reason.length, try box.wait());
                    try t.expectEqualSlices(u32, ref.items, box.tokens.items);
                }
            }
        }
        try t.expectEqual(@as(usize, 1), exec.calls);
        try t.expectEqual(@as(usize, 0), strict.duplicate_attempts);
        try t.expect(strict.release_calls >= 4);
        try t.expectEqual(@as(u64, 1), host.packed_prefill.stats.partial_rollbacks);
        try t.expectEqual(@as(usize, 0), target.lanes.count());
        try t.expectEqual(@as(usize, 0), core.activeCount());
    }
}

test {
    _ = @import("lane_host_batch_isolation_test.zig");
}
