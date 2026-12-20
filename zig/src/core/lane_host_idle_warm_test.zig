//! Idle-only warm admission: zero warm acquire, settleOrKeep or prefill while foreground work exists.
const std = @import("std");
const api = @import("engine_api.zig");
const lanes = @import("lanes");
const admit = @import("lane_host_admit.zig");
const warm_mod = @import("lane_host_warm.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Event = api.Event;
const Id = api.Id;
const Reason = api.Reason;
const Request = api.Request;
const t = std.testing;

const Box = struct {
    mutex: std.Io.Mutex = .init,
    done: ?Reason = null,
    tokens: usize = 0,
    cached: u32 = 0,

    fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (e.*) {
            .prefilled => |c| b.cached = c,
            .tokens => |toks| b.tokens += toks.len,
            .finished => |f| b.done = f.reason,
            else => {},
        }
    }

    fn wait(b: *@This()) Reason {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const r = b.done;
            b.mutex.unlock(std.testing.io);
            if (r) |reason| return reason;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

const Recorder = struct {
    inner: lanes.backend.Backend,
    host: *LaneHost = undefined,
    warm_calls: std.atomic.Value(usize) = .init(0),
    warm_during_fg: std.atomic.Value(usize) = .init(0),
    fg_done: std.atomic.Value(bool) = .init(false),
    warm_req: ?*const Request = null,
    warm_box: ?*Box = null,
    submitted_warm: std.atomic.Value(bool) = .init(false),
    submit_on_decode: bool = false,
    vtable: lanes.backend.Backend.VTable = undefined,

    fn backend(r: *Recorder) lanes.backend.Backend {
        r.vtable = .{
            .prefill = prefill,
            .prefill_step = if (r.inner.vtable.prefill_step != null) prefillStep else null,
            .cancel_prefill = if (r.inner.vtable.cancel_prefill != null) cancelPrefill else null,
            .first = first,
            .queue = queue,
            .read = read,
            .verify = verify,
            .keep = keep,
            .draft = draft,
            .release = release,
            .reports_fill = r.inner.vtable.reports_fill,
        };
        return .{
            .ptr = r,
            .vtable = &r.vtable,
            .first_before_draft = r.inner.first_before_draft,
            .penalties = r.inner.penalties,
            .chunk_invariant = r.inner.chunk_invariant,
            .warm_images = r.inner.warm_images,
        };
    }

    fn of(ptr: *anyopaque) *Recorder {
        return @ptrCast(@alignCast(ptr));
    }

    fn noteWarm(r: *Recorder) void {
        _ = r.warm_calls.fetchAdd(1, .monotonic);
        if (!r.fg_done.load(.acquire)) _ = r.warm_during_fg.fetchAdd(1, .monotonic);
    }

    fn maybeSubmitWarm(r: *Recorder) void {
        if (r.warm_req == null or r.submitted_warm.swap(true, .acq_rel)) return;
        r.host.engine().submit(99, r.warm_req.?, .{ .ctx = r.warm_box.?, .event = Box.event }) catch {};
    }

    fn prefill(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const r = of(ptr);
        if (s.max_new == 0) r.noteWarm() else if (!r.submit_on_decode) r.maybeSubmitWarm();
        return r.inner.vtable.prefill(r.inner.ptr, s);
    }

    fn prefillStep(ptr: *anyopaque, s: *lanes.Stream, cap: u32) anyerror!bool {
        const r = of(ptr);
        if (s.max_new == 0) r.noteWarm() else if (!r.submit_on_decode) r.maybeSubmitWarm();
        return r.inner.vtable.prefill_step.?(r.inner.ptr, s, cap);
    }

    fn cancelPrefill(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const r = of(ptr);
        return r.inner.vtable.cancel_prefill.?(r.inner.ptr, s);
    }

    fn first(ptr: *anyopaque, s: *lanes.Stream, pos: u64) anyerror!u64 {
        const r = of(ptr);
        return r.inner.vtable.first(r.inner.ptr, s, pos);
    }

    fn queue(ptr: *anyopaque, s: *lanes.Stream, feed: lanes.backend.Feed, pos: u64) anyerror!u64 {
        const r = of(ptr);
        if (r.submit_on_decode and s.max_new > 0) r.maybeSubmitWarm();
        return r.inner.vtable.queue(r.inner.ptr, s, feed, pos);
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const r = of(ptr);
        return r.inner.vtable.read(r.inner.ptr, handle);
    }

    fn verify(ptr: *anyopaque, windows: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
        const r = of(ptr);
        if (r.submit_on_decode) for (windows) |w| if (w.stream.max_new > 0) r.maybeSubmitWarm();
        return r.inner.vtable.verify(r.inner.ptr, windows, out);
    }

    fn keep(ptr: *anyopaque, windows: []const lanes.backend.Window, paths: []const []const u32) anyerror!void {
        const r = of(ptr);
        return r.inner.vtable.keep(r.inner.ptr, windows, paths);
    }

    fn draft(ptr: *anyopaque, reqs: []const lanes.backend.DraftRequest) anyerror!void {
        const r = of(ptr);
        return r.inner.vtable.draft(r.inner.ptr, reqs);
    }

    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const r = of(ptr);
        if (s.max_new > 0) r.fg_done.store(true, .release);
        r.inner.vtable.release(r.inner.ptr, s);
    }
};

test "idle-only warm: zero prefill calls while foreground fills or decodes, then runs immediately on idle" {
    const gpa = t.allocator;
    for ([_]bool{ false, true }) |submit_on_decode| {
        var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        defer cfg.deinit(gpa);
        var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 3 };
        defer target.deinit();
        var rec: Recorder = .{ .inner = target.stepped(), .submit_on_decode = submit_on_decode };
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, rec.backend(), clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 2, .warm_turns = true });
        rec.host = &host;
        try host.start();
        defer host.stop();

        const prompt = [_]u32{ 2, 7, 1, 8, 2, 8 };
        const warm_req: Request = .{ .prompt = &prompt, .max_tokens = 0, .background = true };
        const fg_req: Request = .{ .prompt = &prompt, .max_tokens = 24 };
        var warm_box: Box = .{};
        var fg_box: Box = .{};
        rec.warm_req = &warm_req;
        rec.warm_box = &warm_box;

        try host.engine().submit(1, &fg_req, .{ .ctx = &fg_box, .event = Box.event });
        try t.expectEqual(Reason.length, fg_box.wait());
        try t.expectEqual(@as(usize, 24), fg_box.tokens);
        try t.expectEqual(Reason.length, warm_box.wait());
        try t.expectEqual(@as(usize, 0), rec.warm_during_fg.load(.acquire));
        try t.expect(rec.warm_calls.load(.acquire) >= 1);
    }
}

test "idle-only warm: held behind waiting foreground even with priority aging, never busy-spins" {
    const gpa = t.allocator;
    var cfg = try lanes.Config.init(gpa, .{}, 1, 0);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 2, .warm_turns = true });
    defer host.queued.deinit(gpa);
    defer host.admitted.deinit(gpa);
    host.priority_age_ns = 1 * std.time.ns_per_s;

    const p = [_]u32{ 1, 2, 3, 4 };
    const fg_req: Request = .{ .prompt = &p, .max_tokens = 4 };
    const warm_req: Request = .{ .prompt = &p, .max_tokens = 0, .background = true };
    var fg_box: Box = .{};
    var warm_box: Box = .{};
    var fg_job: LaneHost.Job = .{ .host = &host, .id = 1, .request = &fg_req, .sink = .{ .ctx = &fg_box, .event = Box.event }, .submitted = 10 * std.time.ns_per_s };
    var warm_job: LaneHost.Job = .{ .host = &host, .id = 2, .request = &warm_req, .sink = .{ .ctx = &warm_box, .event = Box.event }, .submitted = 1 * std.time.ns_per_s };
    const Remote = @import("lane_remote.zig");
    var ticket: Remote.Ticket = .{ .prompt = &.{}, .cached = 0, .host = &host, .source = undefined };
    fg_job.ticket = &ticket;
    try host.queued.append(gpa, &fg_job);
    try host.queued.append(gpa, &warm_job);

    host.lock();
    const all_held = admit.holds(&host);
    host.unlock();
    try t.expect(all_held);
    try t.expect(!host.admitOne());
    try t.expectEqual(@as(usize, 2), host.queued.items.len);
    try t.expectEqual(@import("wait_reason.zig").Wait.engine_busy, warm_job.wait_reason);

    _ = host.queued.orderedRemove(0);
    host.lock();
    const idle_held = admit.holds(&host);
    host.unlock();
    try t.expect(!idle_held);
}

test "idle-only warm: warm.pass yields before settleOrKeep when foreground work arrives mid-handoff" {
    const gpa = t.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 4, .gpu_tokens = false }, 4, 3);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var rec: Recorder = .{ .inner = target.backend() };
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, rec.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 2, .warm_turns = true });
    rec.host = &host;
    defer host.queued.deinit(gpa);
    defer host.admitted.deinit(gpa);

    const p = [_]u32{ 1, 2, 3, 4 };
    const fg_req: Request = .{ .prompt = &p, .max_tokens = 4 };
    const warm_req: Request = .{ .prompt = &p, .max_tokens = 0, .background = true };
    var fg_box: Box = .{};
    var warm_box: Box = .{};
    const warm_job = try gpa.create(LaneHost.Job);
    warm_job.* = .{ .host = &host, .id = 1, .request = &warm_req, .sink = .{ .ctx = &warm_box, .event = Box.event } };
    var fg_job: LaneHost.Job = .{ .host = &host, .id = 2, .request = &fg_req, .sink = .{ .ctx = &fg_box, .event = Box.event } };
    try host.admitted.append(gpa, warm_job);
    try host.queued.append(gpa, &fg_job);

    var live_fg = try lanes.Stream.init(gpa, .{ .id = "live-fg", .prompt = &p, .max_new = 4 });
    defer live_fg.deinit(gpa);
    try core.live.append(gpa, &live_fg);
    core.stage.count = 1;

    try t.expect(warm_mod.pass(&host, warm_job, 0));
    try t.expectEqual(@as(usize, 1), core.stage.count);
    try t.expectEqual(@as(usize, 0), rec.warm_calls.load(.acquire));
    try t.expectEqual(Reason.cancelled, warm_box.done.?);
    try t.expectEqual(@as(u64, 1), host.load.yields);
    core.stage.count = 0;
}

test "idle-only warm: populates prompt cache on idle transition for bit-exact follow-up resume" {
    const gpa = t.allocator;
    const pc = @import("prompt_cache.zig");
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 2 };
    defer target.deinit();
    var rec: Recorder = .{ .inner = target.stepped() };
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, rec.backend(), clock.clock());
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
    var store = pc.Store.init(gpa, .{ .ptr = &target, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .chunk = 1, .min_prompt = 0, .warm = .waits }, 4096);
    defer store.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 2, .warm_turns = true, .prompt_cache = true });
    host.cache = &store;
    rec.host = &host;
    try host.start();
    defer host.stop();

    const p1 = [_]u32{ 1, 2, 3, 4 };
    const warm_p = [_]u32{ 1, 2, 3, 4, 10, 11, 12 };
    const p2 = [_]u32{ 1, 2, 3, 4, 10, 11, 12, 20, 21 };
    const fg1_req: Request = .{ .prompt = &p1, .max_tokens = 8 };
    const warm_req: Request = .{ .prompt = &warm_p, .max_tokens = 0, .background = true, .history_len = warm_p.len, .born = p1.len };
    var fg1_box: Box = .{};
    var warm_box: Box = .{};
    rec.warm_req = &warm_req;
    rec.warm_box = &warm_box;

    try host.engine().submit(1, &fg1_req, .{ .ctx = &fg1_box, .event = Box.event });
    try t.expectEqual(Reason.length, fg1_box.wait());
    try t.expectEqual(Reason.length, warm_box.wait());
    try t.expectEqual(@as(usize, 0), rec.warm_during_fg.load(.acquire));

    const fg2_req: Request = .{ .prompt = &p2, .max_tokens = 4 };
    var fg2_box: Box = .{};
    try host.engine().submit(2, &fg2_req, .{ .ctx = &fg2_box, .event = Box.event });
    try t.expectEqual(Reason.length, fg2_box.wait());
    try t.expectEqual(@as(u32, warm_p.len), fg2_box.cached);
}

test "idle-only warm: queued warm passes never pin cached states or block foreground eviction (#10865)" {
    const gpa = t.allocator;
    const pc = @import("prompt_cache.zig");
    const queue = @import("lane_cache_queue.zig");
    const Fake = @import("prompt_cache_fake.zig").Fake;

    var f: Fake = .{ .gpa = gpa };
    // Exact 2-state budget: Fake.bytes(8) = 100 + 8 = 108 bytes (budget=216 holds exactly 2 states).
    var store = pc.Store.init(gpa, f.snapshots(), .{ .min_prompt = 0, .warm = .waits }, 216);
    defer store.deinit();

    const conv_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    const conv_b = [_]u32{ 21, 22, 23, 24, 25, 26, 27, 28, 29, 30 };
    const conv_c = [_]u32{ 41, 42, 43, 44, 45, 46, 47, 48, 49, 50 };
    const warm_a_p = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const warm_b_p = [_]u32{ 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32 };

    _ = f.pass(&store, conv_a[0..8], .{});
    try t.expect(store.keepBorn(&conv_a, 8, 8, null, &.{}, &.{}));
    _ = f.pass(&store, conv_b[0..8], .{});
    try t.expect(store.keepBorn(&conv_b, 8, 8, null, &.{}, &.{}));
    try t.expectEqual(@as(usize, 2), store.entries.items.len);
    try t.expectEqual(@as(u64, 216), store.held);

    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, t.io, &core, .{ .lanes = 2, .warm_turns = true, .prompt_cache = true });
    defer host.queued.deinit(gpa);
    host.cache = &store;

    const warm_a_req: Request = .{ .prompt = &warm_a_p, .max_tokens = 0, .background = true, .history_len = warm_a_p.len, .born = 8 };
    const warm_b_req: Request = .{ .prompt = &warm_b_p, .max_tokens = 0, .background = true, .history_len = warm_b_p.len, .born = 8 };
    const fg_c_req: Request = .{ .prompt = &conv_c, .max_tokens = 4, .history_len = 8 };
    var warm_a: LaneHost.Job = .{ .host = &host, .id = 1, .request = &warm_a_req, .sink = undefined };
    var warm_b: LaneHost.Job = .{ .host = &host, .id = 2, .request = &warm_b_req, .sink = undefined };
    var fg_c: LaneHost.Job = .{ .host = &host, .id = 3, .request = &fg_c_req, .sink = undefined };
    try host.queued.append(gpa, &warm_a);
    try host.queued.append(gpa, &warm_b);

    const l = try queue.lookup(&host, &fg_c);
    defer gpa.free(l.marks);
    defer if (l.entry) |e| store.release(e);
    try t.expectEqual(@as(u64, 1), store.counts.evicted);
    try t.expectEqual(@as(u64, 0), store.counts.trimmed);
    try t.expectEqual(@as(usize, 1), l.marks.len);
    try t.expectEqual(@as(u32, 8), l.marks[0]);
    fg_c.marks = l.marks;
    _ = f.pass(&store, conv_c[0..8], .{});
    queue.keep(&host, &fg_c, undefined, 8);
    try t.expectEqual(@as(u64, 0), store.counts.failed);
    try t.expectEqual(@as(usize, 2), store.entries.items.len);
    try t.expect(store.find(&conv_c, &.{}, &.{}) != null);
}
