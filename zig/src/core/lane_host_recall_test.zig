//! LaneHost with Recall's record on disk: a request read again after a restart, read-only, and a resumed turn's writes.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const LaneHost = api.LaneHost;
const Id = api.Id;
const Event = api.Event;
const Request = api.Request;
const Reason = api.Reason;
const Store = lanes.recall_store.Store;
const gpa = std.testing.allocator;

const Box = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    cached: ?u32 = null,
    rounds: u64 = 0,
    telemetry: [256]u8 = undefined,
    telemetry_len: usize = 0,
    done: ?Reason = null,

    fn event(ctx: *anyopaque, _: Id, e: *const Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (e.*) {
            .prefilled => |c| b.cached = c,
            .progress => {},
            .logprobs, .prompt_logprobs, .audio => {},
            .tokens => |t| b.tokens.appendSlice(gpa, t) catch {},
            .finished => |f| {
                b.rounds = f.stats.rounds;
                b.telemetry_len = @min(b.telemetry.len, f.stats.telemetry_json.len);
                @memcpy(b.telemetry[0..b.telemetry_len], f.stats.telemetry_json[0..b.telemetry_len]);
                b.done = f.reason;
            },
        }
    }

    fn wait(b: *Box) !Reason {
        const deadline = std.Io.Clock.awake.now(std.testing.io).toNanoseconds() + 30 * std.time.ns_per_s;
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |r| return r;
            if (std.Io.Clock.awake.now(std.testing.io).toNanoseconds() >= deadline) return error.RecallWaiterStranded;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }

    fn deinit(b: *Box) void {
        b.tokens.deinit(gpa);
    }
};

/// A served fake model: its lane core with a draft head, a host, and optionally a prompt cache.
const Served = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock = .{},
    core: lanes.Engine,
    host: LaneHost,

    fn init(s: *Served) !void {
        var costs: [16]lanes.config.Cost = undefined;
        for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 5.0 + 0.8 * @as(f64, @floatFromInt(w)) };
        s.cfg = try lanes.Config.init(gpa, .{
            .exact_width = 16,
            .gpu_tokens = true,
            .mtp = true,
            .speculate = true,
            .speculate_early = false,
            .drafts = 4,
            .window_costs = &costs,
            .mtp_step_ms = 0.5,
            .hidden_rows = true,
            .batch_rows = 32,
            .max_streams = 8,
            .draft_streams = true,
        }, 16, 15);
        s.target = .{ .gpa = gpa };
        s.clock = .{};
        s.core = lanes.Engine.init(gpa, &s.cfg, s.target.backend(), s.clock.clock());
        s.host = LaneHost.init(gpa, std.testing.io, &s.core, .{ .lanes = 2 });
    }

    fn deinit(s: *Served) void {
        s.host.stop();
        s.core.deinit();
        s.target.deinit();
        s.cfg.deinit(gpa);
    }

    fn run(s: *Served, r: *const Request, id: Id, b: *Box) !Reason {
        try s.host.engine().submit(id, r, .{ .ctx = b, .event = Box.event });
        return b.wait();
    }
};

fn openStore(path: []const u8, read_only: bool) !*Store {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var problem: []const u8 = "";
    const id: lanes.recall_store.Identity = .{ .digest = @splat(9), .vocab = lanes.fake.vocab, .name = "fake" };
    const o: lanes.recall_store.Options = .{ .dir = path, .cap_bytes = 64 << 20, .read_only = read_only };
    const store = (try Store.open(gpa, std.testing.io, id, o, &problem, arena.allocator())) orelse return error.TestRefused;
    store.admission.floor = 1 << 20;
    return store;
}

fn prompt(comptime n: usize, seed: u32) [n]u32 {
    var out: [n]u32 = undefined;
    var x: u32 = seed;
    for (&out) |*t| {
        x = x *% 1103515245 +% 12345;
        t.* = (x >> 16) % 90;
    }
    return out;
}

test "a request read again after a restart copies its earlier reply: the same tokens, fewer rounds, counters in stats" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/recall", .{tmp.sub_path});
    defer gpa.free(path);
    const p = prompt(200, 5);
    const r: Request = .{ .prompt = &p, .max_tokens = 120 };
    var first: Box = .{};
    defer first.deinit();
    {
        const store = try openStore(path, false);
        defer store.close();
        var s: Served = undefined;
        try s.init();
        defer s.deinit();
        try std.testing.expect(s.host.engine().attachRecall(store));
        try s.host.start();
        try std.testing.expectEqual(Reason.length, try s.run(&r, 1, &first));
        try std.testing.expectEqual(@as(u64, 200 + 64 + 120), store.added);
    }
    const store = try openStore(path, false); // a new server process: the record is all it has
    defer store.close();
    var s: Served = undefined;
    try s.init();
    defer s.deinit();
    try std.testing.expect(s.host.engine().attachRecall(store));
    try s.host.start();
    var again: Box = .{};
    defer again.deinit();
    try std.testing.expectEqual(Reason.length, try s.run(&r, 2, &again));
    try std.testing.expectEqualSlices(u32, first.tokens.items, again.tokens.items);
    try std.testing.expect(again.rounds < first.rounds);
    try std.testing.expect(std.mem.indexOf(u8, again.telemetry[0..again.telemetry_len], "\"accepted\": 0") == null);
    try std.testing.expectEqual(@as(u64, 0), store.added); // all of it was held already
    var plain: Box = .{};
    defer plain.deinit();
    const ref: Request = .{ .prompt = &p, .max_tokens = 120, .drafts = false };
    try std.testing.expectEqual(Reason.length, try s.run(&ref, 3, &plain));
    try std.testing.expectEqualSlices(u32, first.tokens.items, plain.tokens.items);
}

test "a read-only record serves copies and adds nothing" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/recall", .{tmp.sub_path});
    defer gpa.free(path);
    const p = prompt(150, 6);
    const r: Request = .{ .prompt = &p, .max_tokens = 100 };
    var first: Box = .{};
    defer first.deinit();
    {
        const store = try openStore(path, false);
        defer store.close();
        var s: Served = undefined;
        try s.init();
        defer s.deinit();
        _ = s.host.engine().attachRecall(store);
        try s.host.start();
        _ = try s.run(&r, 1, &first);
    }
    const store = try openStore(path, true);
    defer store.close();
    var s: Served = undefined;
    try s.init();
    defer s.deinit();
    _ = s.host.engine().attachRecall(store);
    try s.host.start();
    var again: Box = .{};
    defer again.deinit();
    const other = prompt(120, 7);
    const r2: Request = .{ .prompt = &other, .max_tokens = 40 };
    var fresh: Box = .{};
    defer fresh.deinit();
    _ = try s.run(&r, 2, &again);
    _ = try s.run(&r2, 3, &fresh);
    try std.testing.expectEqualSlices(u32, first.tokens.items, again.tokens.items);
    try std.testing.expect(again.rounds < first.rounds);
    try std.testing.expectEqual(@as(u64, 0), store.added);
}

test "a turn resumed from the prompt cache adds the ids past its resume point and the overlap before it" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/recall", .{tmp.sub_path});
    defer gpa.free(path);
    const store = try openStore(path, false);
    defer store.close();
    var s: Served = undefined;
    try s.init();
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
    const snaps: pc.Snapshots.VTable = .{
        .bytes = Snaps.bytes,
        .save = Snaps.save,
        .restore = Snaps.restore,
        .drop = Snaps.drop,
    };
    const family: pc.Snapshots = .{ .ptr = &s.target, .vtable = &snaps };
    var cache = pc.Store.init(gpa, family, .{ .min_gap = 4, .min_prompt = 0 }, 1 << 20);
    defer cache.deinit();
    defer s.deinit();
    _ = &s;
    s.host.cache = &cache;
    _ = s.host.engine().attachRecall(store);
    try s.host.start();
    const t1 = prompt(300, 8);
    var b1: Box = .{};
    defer b1.tokens.deinit(gpa);
    const r1: Request = .{ .prompt = &t1, .max_tokens = 50, .history_len = 290 };
    _ = try s.run(&r1, 1, &b1);
    const after1 = store.added;
    var t2: std.ArrayList(u32) = .empty;
    defer t2.deinit(gpa);
    try t2.appendSlice(gpa, &t1);
    try t2.appendSlice(gpa, b1.tokens.items[0..40]);
    try t2.appendSlice(gpa, &.{ 7, 7, 5, 3 });
    var b2: Box = .{};
    defer b2.tokens.deinit(gpa);
    const r2: Request = .{ .prompt = t2.items, .max_tokens = 20, .history_len = 340 };
    _ = try s.run(&r2, 2, &b2);
    try std.testing.expectEqual(@as(?u32, 290), b2.cached);
    // the prompt from 290 less the overlap (118 ids), then the prompt's last 64 with the reply's 20
    try std.testing.expectEqual(after1 + (344 - (290 - 64)) + 64 + 20, store.added);
}

test "a prompt with an image gets the same reply drafted and plain, each prefill holding the image" {
    var s: Served = undefined;
    try s.init();
    defer s.deinit();
    const Seen = struct {
        n: usize = 0,
        fn hook(ptr: *anyopaque, stream: *lanes.Stream, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (stream.images.len == 1 and stream.images[0].at == 2 and
                stream.images[0].pixels[0] == 0.25) self.n += 1;
        }
    };
    var seen: Seen = .{};
    s.target.prefill_hook = Seen.hook;
    s.target.prefill_hook_ctx = &seen;
    try s.host.start();
    var drafted: Box = .{};
    defer drafted.deinit();
    var plain: Box = .{};
    defer plain.deinit();
    const image = api.Image{ .pixels = &.{0.25}, .gh = 2, .gw = 2, .at = 2, .tokens = 1 };
    const request: Request = .{ .prompt = &.{ 3, 4, 9, 5, 6 }, .images = &.{image}, .max_tokens = 24 };
    try std.testing.expectEqual(Reason.length, try s.run(&request, 1, &drafted));
    var serial = request;
    serial.drafts = false;
    try std.testing.expectEqual(Reason.length, try s.run(&serial, 2, &plain));
    try std.testing.expectEqualSlices(u32, drafted.tokens.items, plain.tokens.items);
    try std.testing.expectEqual(@as(usize, 2), seen.n);
    try std.testing.expect(drafted.rounds < plain.rounds);
}

test "restore scale: Recall allocation faults fall back and release the job reader" {
    const recalls = @import("lane_host_recall.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/recall", .{tmp.sub_path});
    defer gpa.free(path);
    const store = try openStore(path, false);
    defer store.close();
    var s: Served = undefined;
    try s.init();
    defer s.deinit();
    recalls.attach(&s.host, store);
    const p = prompt(200, 17);
    const request: Request = .{ .prompt = &p, .max_tokens = 4 };
    var job: LaneHost.Job = .{ .host = &s.host, .id = 1, .request = &request, .sink = undefined };
    job.stream = try lanes.Stream.init(gpa, .{ .id = "recall-fault", .prompt = &p, .max_new = 4 });
    defer job.stream.deinit(gpa);
    defer recalls.release(&job);
    recalls.prompted(&s.host, &job);
    var fa = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    const reader = recalls.reader(&s.host, &job).?;
    reader.gpa = fa.allocator();
    try std.testing.expectEqual(@as(usize, 0), reader.propose(p[0..64], 4, 0).len);
    try std.testing.expect(fa.has_induced_failure);
    recalls.release(&job);
    recalls.release(&job);
    try std.testing.expect(!job.recall.reading);
    try std.testing.expectEqual(fa.allocated_bytes, fa.freed_bytes);
    const healthy = recalls.reader(&s.host, &job).?;
    try std.testing.expect(healthy.propose(p[0..64], 4, 0).len > 0);
    _ = try job.stream.commit(gpa, &.{ 7, 8, 9, 10 }, &.{});
    var write_fault = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    store.gpa = write_fault.allocator();
    defer store.gpa = gpa;
    _ = recalls.finished(&s.host, &job, .failed, .{});
    try std.testing.expect(!write_fault.has_induced_failure);
    const told = recalls.finished(&s.host, &job, .length, .{});
    try std.testing.expect(write_fault.has_induced_failure);
    try std.testing.expect(told.telemetry_json.len > 0);
    store.gpa = gpa;
    recalls.release(&job);
    try std.testing.expect(!job.recall.reading);
}

test "restore scale: Recall survives a failed round and a queued cancellation without stranding the next job" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/recall", .{tmp.sub_path});
    defer gpa.free(path);
    const store = try openStore(path, false);
    defer store.close();
    var s: Served = undefined;
    try s.init();
    defer s.deinit();
    _ = s.host.engine().attachRecall(store);
    const p = prompt(200, 19);
    const request: Request = .{ .prompt = &p, .max_tokens = 32 };
    var cancelled: Box = .{};
    defer cancelled.deinit();
    try s.host.engine().submit(1, &request, .{ .ctx = &cancelled, .event = Box.event });
    s.host.engine().cancel(1);
    s.target.fail_round = 1;
    try s.host.start();
    try std.testing.expectEqual(Reason.cancelled, try cancelled.wait());
    var failed: Box = .{};
    defer failed.deinit();
    const reason = blk: {
        // This round's injected failure is expected; keep the failure comparison without its warning receipt.
        const level = std.testing.log_level;
        std.testing.log_level = .err;
        defer std.testing.log_level = level;
        break :blk try s.run(&request, 2, &failed);
    };
    try std.testing.expectEqual(Reason.failed, reason);
    s.target.fail_round = null;
    var after: Box = .{};
    defer after.deinit();
    try std.testing.expectEqual(Reason.length, try s.run(&request, 3, &after));
    const plain_request: Request = .{ .prompt = &p, .max_tokens = 32, .drafts = false };
    var plain: Box = .{};
    defer plain.deinit();
    try std.testing.expectEqual(Reason.length, try s.run(&plain_request, 4, &plain));
    try std.testing.expectEqualSlices(u32, after.tokens.items, plain.tokens.items);
    s.host.lock();
    const queued = s.host.queued.items.len;
    const admitted = s.host.admitted.items.len;
    s.host.unlock();
    try std.testing.expectEqual(@as(usize, 0), queued + admitted);
}

test "a salted request neither drafts from Recall's record nor adds to it, and its tokens are the same" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/recall", .{tmp.sub_path});
    defer gpa.free(path);
    const store = try openStore(path, false);
    defer store.close();
    var s: Served = undefined;
    try s.init();
    defer s.deinit();
    try std.testing.expect(s.host.engine().attachRecall(store));
    try s.host.start();
    const p = prompt(200, 8);
    var first: Box = .{};
    defer first.deinit();
    try std.testing.expectEqual(Reason.length, try s.run(&.{ .prompt = &p, .max_tokens = 120 }, 1, &first));
    const added = store.added;
    try std.testing.expect(added > 0 and first.telemetry_len > 0);
    const key = try @import("cache_salt_key.zig").salted(gpa, &p, 0x5a17);
    defer gpa.free(key);
    var again: Box = .{};
    defer again.deinit();
    try std.testing.expectEqual(Reason.length, try s.run(&.{ .prompt = &p, .max_tokens = 120, .cache_key = key, .salted = true }, 2, &again));
    try std.testing.expectEqualSlices(u32, first.tokens.items, again.tokens.items);
    try std.testing.expectEqual(@as(usize, 0), again.telemetry_len); // no reader: nothing drafted from the record
    const q = prompt(150, 9);
    const other = try @import("cache_salt_key.zig").salted(gpa, &q, 0x5a17);
    defer gpa.free(other);
    var fresh: Box = .{};
    defer fresh.deinit();
    try std.testing.expectEqual(Reason.length, try s.run(&.{ .prompt = &q, .max_tokens = 60, .cache_key = other, .salted = true }, 3, &fresh));
    try std.testing.expectEqual(added, store.added); // its prompt and reply stay out of the shared record
    var plain: Box = .{};
    defer plain.deinit();
    try std.testing.expectEqual(Reason.length, try s.run(&.{ .prompt = &p, .max_tokens = 120 }, 4, &plain));
    try std.testing.expect(plain.rounds < first.rounds); // the record serves an unsalted repeat, as before
}

test "a scoped request does not read the shared Recall record" {
    const recalls = @import("lane_host_recall.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/recall", .{tmp.sub_path});
    defer gpa.free(path);
    const store = try openStore(path, false);
    defer store.close();
    var s: Served = undefined;
    try s.init();
    defer s.deinit();
    recalls.attach(&s.host, store);
    const p = prompt(200, 21);
    const shared: Request = .{ .prompt = &p, .max_tokens = 4 };
    var job0: LaneHost.Job = .{ .host = &s.host, .id = 1, .request = &shared, .sink = undefined };
    defer recalls.release(&job0);
    const reader0 = recalls.reader(&s.host, &job0);
    try std.testing.expect(reader0 != null);
    try std.testing.expect(job0.recall.reading);
    const scoped: Request = .{ .prompt = &p, .max_tokens = 4, .scope = 1 };
    var job1: LaneHost.Job = .{ .host = &s.host, .id = 2, .request = &scoped, .sink = undefined };
    try std.testing.expect(recalls.reader(&s.host, &job1) == null);
    try std.testing.expect(!job1.recall.reading);
}

test "LaneHost preserves legacy head=2, sets short_head=1 on no-MTP models, and keeps privacy gates for short Recall" {
    const recalls = @import("lane_host_recall.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/recall", .{tmp.sub_path});
    defer gpa.free(path);
    const store = try openStore(path, false);
    defer store.close();
    store.shared.params = .{ .min_match = 8, .short_max = 6 };
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 64, .hidden_rows = true, .batch_rows = 128 }, 64, 63);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    defer host.stop();
    recalls.attach(&host, store);
    const p = prompt(40, 29);
    const req: Request = .{ .prompt = &p, .max_tokens = 8 };
    var job: LaneHost.Job = .{ .host = &host, .id = 1, .request = &req, .sink = undefined };
    defer recalls.release(&job);
    const r = recalls.reader(&host, &job).?;
    try std.testing.expectEqual(@as(f64, 2), r.head);
    try std.testing.expectEqual(@as(?f64, 1.0), r.short_head);
    try std.testing.expectEqual(@as(u32, 8), r.params.min_match);
    try std.testing.expectEqual(@as(u32, 6), r.params.short_max);
    // Privacy/scope gates stay closed when short Recall is enabled.
    const salted: Request = .{ .prompt = &p, .max_tokens = 8, .salted = true };
    var job_s: LaneHost.Job = .{ .host = &host, .id = 2, .request = &salted, .sink = undefined };
    try std.testing.expect(recalls.reader(&host, &job_s) == null);
    const scoped: Request = .{ .prompt = &p, .max_tokens = 8, .scope = 1 };
    var job_c: LaneHost.Job = .{ .host = &host, .id = 3, .request = &scoped, .sink = undefined };
    try std.testing.expect(recalls.reader(&host, &job_c) == null);
}
