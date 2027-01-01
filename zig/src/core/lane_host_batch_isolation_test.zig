//! Deterministic host regressions for mixed-length padding invariance and failed-prefill sibling isolation.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const lpp = @import("lane_host_packed_prefill.zig");
const pp = @import("packed_prefill/root.zig");
const t = std.testing;
const gpa = std.testing.allocator;

const Box = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    done: ?api.Reason = null,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(t.io);
        defer b.mutex.unlock(t.io);
        switch (e.*) {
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
    for (buf, 0..) |*slot, i| slot.* = @intCast((seed * 19 + @as(u32, @intCast(i)) * 7 + 5) % lanes.fake.vocab);
}

fn collectSerial(requests: []const api.Request, out_tokens: []std.ArrayList(u32)) !void {
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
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

test "packed prefill live: partial executor prefill failure isolates failed lane while mixed siblings decode" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;

    var p0: [8]u32 = undefined;
    var p1: [24]u32 = undefined;
    var p2: [40]u32 = undefined;
    var p3: [64]u32 = undefined;
    fillPrompt(&p0, 31);
    fillPrompt(&p1, 47);
    fillPrompt(&p2, 61);
    fillPrompt(&p3, 73);
    const reqs = [_]api.Request{
        .{ .prompt = &p0, .max_tokens = 8, .drafts = false },
        .{ .prompt = &p1, .max_tokens = 8, .drafts = false },
        .{ .prompt = &p2, .max_tokens = 8, .drafts = false },
        .{ .prompt = &p3, .max_tokens = 8, .drafts = false },
    };
    var serial_out: [4]std.ArrayList(u32) = @splat(.empty);
    defer for (&serial_out) |*s| s.deinit(gpa);
    try collectSerial(&reqs, &serial_out);

    const PartialBackend = struct {
        fake: *lanes.fake.Fake,
        bad_stream: ?*const lanes.Stream = null,
        opened_bad: usize = 0,
        rollback_masks: std.ArrayList(u16) = .empty,

        const vtable: lanes.backend.Backend.VTable = .{
            .prefill = prefillFn,
            .first = firstFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .keep = keepFn,
            .draft = draftFn,
            .release = releaseFn,
            .reports_fill = true,
        };

        fn backend(self: *@This()) lanes.backend.Backend {
            return .{ .ptr = self, .vtable = &vtable, .chunk_invariant = true };
        }
        fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().prefill(s);
        }
        fn firstFn(ptr: *anyopaque, s: *lanes.Stream, pos: u64) anyerror!u64 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (self.bad_stream == s) self.opened_bad += 1;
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
        fn draftFn(ptr: *anyopaque, req_list: []const lanes.backend.DraftRequest) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().draft(req_list);
        }
        fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.fake.backend().release(s);
        }
        fn execute(
            ctx: *anyopaque,
            batch: *const pp.PackedPrefillBatch,
            streams: []const *lanes.Stream,
            report: *lpp.ExecutionReport,
        ) anyerror!bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            try batch.validate();
            try t.expect(batch.padded_tokens > batch.active_tokens);
            // Lanes 0, 2, 3 complete prefill; lane 1 acquires ownership then fails before prefill completes.
            for (streams, 0..) |s, i| {
                try self.fake.backend().prefill(s);
                if (i == 1) {
                    self.bad_stream = s;
                    report.markOwned(i);
                    continue;
                }
                report.markPrefilled(i);
            }
            return true;
        }
        fn rollback(ctx: *anyopaque, streams: []const *lanes.Stream, mask: u16) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.rollback_masks.append(gpa, mask) catch {};
            for (streams, 0..) |s, i| {
                if ((mask & (@as(u16, 1) << @intCast(i))) != 0) self.fake.backend().release(s);
            }
        }
    };

    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var pb: PartialBackend = .{ .fake = &target };
    defer pb.rollback_masks.deinit(gpa);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, pb.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 4 });
    const shapes = [_]pp.PackedShape{.{ .id = 1, .packed_tokens = 256, .max_lanes = 4, .max_req_tokens = 128 }};
    host.packed_prefill.enable(.{ .max_concurrency = 4, .min_efficiency_bps = 1000, .max_skew_ratio = 16 }, pp.CostModel.moeBandwidthBound());
    host.packed_prefill.setShapes(&shapes);
    host.packed_prefill.setExecutor(.{ .ctx = &pb, .execute = PartialBackend.execute, .rollback = PartialBackend.rollback });

    var boxes: [4]Box = @splat(.{});
    defer for (&boxes) |*b| b.tokens.deinit(gpa);
    for (&reqs, &boxes, 0..) |*req, *box, i| {
        try host.engine().submit(@intCast(i + 1), req, .{ .ctx = box, .event = Box.event });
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
    try t.expectEqual(@as(usize, 0), pb.opened_bad);
    try t.expectEqual(@as(usize, 1), pb.rollback_masks.items.len);
    try t.expectEqual(@as(u16, 0b0010), pb.rollback_masks.items[0]);
    try t.expectEqual(@as(u64, 1), host.packed_prefill.stats.isolated_failures);
    try t.expectEqual(@as(usize, 0), target.lanes.count());
    try t.expectEqual(@as(usize, 0), core.activeCount());
}

test "packed prefill live: failed prefill_many resets dirty stream progress before solo sibling recovery" {
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;

    var p0: [6]u32 = undefined;
    var p1: [20]u32 = undefined;
    var p2: [14]u32 = undefined;
    fillPrompt(&p0, 11);
    fillPrompt(&p1, 22);
    fillPrompt(&p2, 33);
    const reqs = [_]api.Request{
        .{ .prompt = &p0, .max_tokens = 6, .drafts = false },
        .{ .prompt = &p1, .max_tokens = 6, .drafts = false },
        .{ .prompt = &p2, .max_tokens = 6, .drafts = false },
    };
    var serial_out: [3]std.ArrayList(u32) = @splat(.empty);
    defer for (&serial_out) |*s| s.deinit(gpa);
    try collectSerial(&reqs, &serial_out);

    const DirtyMany = struct {
        fake: *lanes.fake.Fake,
        seen_dirty: usize = 0,

        const vtable: lanes.backend.Backend.VTable = .{
            .prefill = prefillFn,
            .prefill_many = prefillManyFn,
            .first = firstFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .keep = keepFn,
            .draft = draftFn,
            .release = releaseFn,
            .reports_fill = true,
        };
        fn backend(self: *@This()) lanes.backend.Backend {
            return .{ .ptr = self, .vtable = &vtable, .chunk_invariant = true };
        }
        fn prefillManyFn(_: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
            // Simulate partial progress mutation on healthy streams before stream 1 overflows context.
            for (ss) |s| {
                s.cached = 3;
                s.reuse_failed = true;
                s.fill_at.store(3, .release);
            }
            return error.PromptTooLong;
        }
        fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (s.cached != 0 or s.reuse_failed or s.fill_at.load(.acquire) != 0) self.seen_dirty += 1;
            if (s.prompt_len == 20) return error.PromptTooLong;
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
        fn draftFn(ptr: *anyopaque, req_list: []const lanes.backend.DraftRequest) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().draft(req_list);
        }
        fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.fake.backend().release(s);
        }
    };

    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var dm: DirtyMany = .{ .fake = &target };
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, dm.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 3 });
    var boxes: [3]Box = @splat(.{});
    defer for (&boxes) |*b| b.tokens.deinit(gpa);
    for (&reqs, &boxes, 0..) |*req, *box, i| {
        try host.engine().submit(@intCast(i + 1), req, .{ .ctx = box, .event = Box.event });
    }
    {
        try host.start();
        defer host.stop();
        try t.expectEqual(api.Reason.length, try boxes[0].wait());
        try t.expectEqual(api.Reason.failed, try boxes[1].wait());
        try t.expectEqual(api.Reason.length, try boxes[2].wait());
        try t.expectEqualSlices(u32, serial_out[0].items, boxes[0].tokens.items);
        try t.expectEqualSlices(u32, serial_out[2].items, boxes[2].tokens.items);
    }
    try t.expectEqual(@as(usize, 0), dm.seen_dirty);
    try t.expectEqual(@as(usize, 0), target.lanes.count());
    try t.expectEqual(@as(usize, 0), core.activeCount());
}

test "packed prefill live: LaneMemory during opened releases prefilled lane so requeue and siblings succeed" {
    var p0: [8]u32 = undefined;
    var p1: [10]u32 = undefined;
    fillPrompt(&p0, 91);
    fillPrompt(&p1, 97);
    const reqs = [_]api.Request{
        .{ .prompt = &p0, .max_tokens = 6, .drafts = false },
        .{ .prompt = &p1, .max_tokens = 6, .drafts = false },
    };
    var serial_out: [2]std.ArrayList(u32) = @splat(.empty);
    defer for (&serial_out) |*s| s.deinit(gpa);
    try collectSerial(&reqs, &serial_out);

    const PostPrefillMem = struct {
        fake: *lanes.fake.Fake,
        fail_once: bool = true,
        leaked_on_retry: usize = 0,

        const vtable: lanes.backend.Backend.VTable = .{
            .prefill = prefillFn,
            .prefill_many = prefillManyFn,
            .first = firstFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .keep = keepFn,
            .draft = draftFn,
            .release = releaseFn,
            .reports_fill = true,
        };
        fn backend(self: *@This()) lanes.backend.Backend {
            return .{ .ptr = self, .vtable = &vtable, .chunk_invariant = true };
        }
        fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (self.fake.lanes.contains(s)) self.leaked_on_retry += 1;
            return self.fake.backend().prefill(s);
        }
        fn prefillManyFn(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.batched().vtable.prefill_many.?(self.fake, ss);
        }
        fn firstFn(ptr: *anyopaque, s: *lanes.Stream, pos: u64) anyerror!u64 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (self.fail_once and s.prompt_len == 10) {
                self.fail_once = false;
                return error.LaneMemory;
            }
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
        fn draftFn(ptr: *anyopaque, req_list: []const lanes.backend.DraftRequest) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().draft(req_list);
        }
        fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.fake.backend().release(s);
        }
    };

    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var ppm: PostPrefillMem = .{ .fake = &target };
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, ppm.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 2 });
    var boxes: [2]Box = @splat(.{});
    defer for (&boxes) |*b| b.tokens.deinit(gpa);
    for (&reqs, &boxes, 0..) |*req, *box, i| {
        try host.engine().submit(@intCast(i + 1), req, .{ .ctx = box, .event = Box.event });
    }
    {
        try host.start();
        defer host.stop();
        for (&boxes, &serial_out) |*box, *ref| {
            try t.expectEqual(api.Reason.length, try box.wait());
            try t.expectEqualSlices(u32, ref.items, box.tokens.items);
        }
    }
    try t.expectEqual(@as(usize, 0), ppm.leaked_on_retry);
    try t.expectEqual(@as(usize, 0), target.lanes.count());
    try t.expectEqual(@as(usize, 0), core.activeCount());
}

test "packed prefill live: pipelined openedCommitted error drains inflight handle without poisoning sibling" {
    var p0: [8]u32 = undefined;
    var p1: [12]u32 = undefined;
    fillPrompt(&p0, 105);
    fillPrompt(&p1, 109);

    const PipeFail = struct {
        fake: *lanes.fake.Fake,
        fail_read_handle: ?u64 = null,
        queued_handle: ?u64 = null,
        drained_queued: bool = false,

        const vtable: lanes.backend.Backend.VTable = .{
            .prefill = prefillFn,
            .prefill_many = prefillManyFn,
            .first = firstFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .keep = keepFn,
            .draft = draftFn,
            .release = releaseFn,
            .reports_fill = true,
        };
        fn backend(self: *@This()) lanes.backend.Backend {
            return .{ .ptr = self, .vtable = &vtable, .chunk_invariant = true };
        }
        fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().prefill(s);
        }
        fn prefillManyFn(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.batched().vtable.prefill_many.?(self.fake, ss);
        }
        fn firstFn(ptr: *anyopaque, s: *lanes.Stream, pos: u64) anyerror!u64 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const h = try self.fake.backend().first(s, pos);
            if (s.prompt_len == 8) self.fail_read_handle = h;
            return h;
        }
        fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: lanes.backend.Feed, pos: u64) anyerror!u64 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            const h = try self.fake.backend().queue(s, feed, pos);
            if (s.prompt_len == 8) self.queued_handle = h;
            return h;
        }
        fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (self.fail_read_handle == handle) {
                self.fail_read_handle = null;
                _ = self.fake.backend().read(handle) catch 0;
                return error.DeviceDrawFailed;
            }
            if (self.queued_handle == handle) self.drained_queued = true;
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
        fn draftFn(ptr: *anyopaque, req_list: []const lanes.backend.DraftRequest) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return self.fake.backend().draft(req_list);
        }
        fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.fake.backend().release(s);
        }
    };

    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    cfg.pipelined = true;
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var pf: PipeFail = .{ .fake = &target };
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, pf.backend(), clock.clock());
    defer core.deinit();

    var s0 = try lanes.Stream.init(gpa, .{ .id = "s0", .prompt = &p0, .max_new = 4, .drafts = false });
    defer s0.deinit(gpa);
    var s1 = try lanes.Stream.init(gpa, .{ .id = "s1", .prompt = &p1, .max_new = 4, .drafts = false });
    defer s1.deinit(gpa);

    var errs: [2]?anyerror = .{ null, null };
    var done: [2]bool = .{ false, false };
    core.addStreams(&.{ &s0, &s1 }, &errs, &done);
    try t.expectEqual(@as(?anyerror, error.DeviceDrawFailed), errs[0]);
    try t.expectEqual(@as(?anyerror, null), errs[1]);
    try t.expect(pf.drained_queued);
    try t.expectEqual(@as(?u64, null), s0.inflight);
    core.release(&s0);
    try t.expectEqual(@as(usize, 1), core.activeCount());
    while (!s1.finished) _ = try core.step();
    try t.expectEqual(@as(usize, 4), s1.emitted().len);
    try t.expectEqual(@as(usize, 0), target.lanes.count());
}
