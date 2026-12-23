//! #2349: a scoped request looks up and keeps only in its scope's store, never the shared cache, never a fallback.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const a = std.testing.allocator;

pub const Box = struct {
    reason: api.Reason = .failed,
    cached: usize = 0,
    sent: usize = 0, // tokens that reached the client
    said: [160]u8 = @splat(0),
    done: std.atomic.Value(bool) = .init(false),
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        switch (e.*) {
            .prefilled => |n| b.cached = n,
            .tokens => |t| b.sent += t.len,
            .finished => |f| {
                b.reason = f.reason;
                const n = @min(f.message.len, b.said.len);
                @memcpy(b.said[0..n], f.message[0..n]);
                b.done.store(true, .release);
            },
            else => {},
        }
    }
    pub fn message(b: *const Box) []const u8 {
        return std.mem.sliceTo(&b.said, 0);
    }
    fn wait(b: *Box) !api.Reason {
        const began = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
        while (!b.done.load(.acquire)) {
            if (std.Io.Clock.awake.now(std.testing.io).toNanoseconds() - began > 2 * std.time.ns_per_s) return error.RequestTimedOut;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
        return b.reason;
    }
};

pub const Snaps = struct {
    f: *lanes.fake.Fake,
    live: usize = 0,
    fn of(ctx: *anyopaque) *Snaps {
        return @ptrCast(@alignCast(ctx));
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 1;
    }
    fn save(ctx: *anyopaque, owner: ?*anyopaque, at: u32) !pc.Saved {
        const s = of(ctx);
        const saved = try s.f.save(@ptrCast(@alignCast(owner.?)), at);
        s.live += 1;
        return saved;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
        return error.BackendRestores;
    }
    fn drop(ctx: *anyopaque, saved: pc.Saved) void {
        const s = of(ctx);
        s.live -= 1;
        s.f.drop(saved);
    }
    fn kept(saved: pc.Saved) *std.ArrayList(u32) {
        return @ptrCast(@alignCast(saved));
    }
    fn parts(_: *anyopaque, at: u32, out: *std.ArrayList(pc.rows.image.Part), alloc: std.mem.Allocator) !void {
        try out.append(alloc, .{ .bytes = @as(u64, at) * 4, .row = 4 });
    }
    fn gather(_: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, out: []u8) !void {
        const src = std.mem.sliceAsBytes(kept(saved).items);
        var o: usize = 0;
        for (ranges) |r| {
            @memcpy(out[o..][0..@intCast(r.len)], src[@intCast(r.off)..][0..@intCast(r.len)]);
            o += @intCast(r.len);
        }
    }
    fn blank(ctx: *anyopaque, at: u32) !pc.Saved {
        const s = of(ctx);
        const k = try s.f.gpa.create(std.ArrayList(u32));
        k.* = .empty;
        try k.appendNTimes(s.f.gpa, 0, at);
        s.live += 1;
        return k;
    }
    fn scatter(_: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, in: []const u8) !void {
        const dst = std.mem.sliceAsBytes(kept(saved).items);
        var o: usize = 0;
        for (ranges) |r| {
            @memcpy(dst[@intCast(r.off)..][0..@intCast(r.len)], in[o..][0..@intCast(r.len)]);
            o += @intCast(r.len);
        }
    }
    pub const rows_img: pc.rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter };

    /// The family over `f`, its kept states writable to a rows store (a disk tier or a handover bundle).
    pub fn family(s: *Snaps) pc.Snapshots {
        return .{ .ptr = s, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop, .rows = &rows_img } };
    }
};

pub fn run(host: *api.LaneHost, id: api.Id, r: *const api.Request) !Box {
    var box: Box = .{};
    try host.engine().submit(id, r, .{ .ctx = &box, .event = Box.event });
    _ = try box.wait();
    return box;
}

test "a scoped request never reaches the shared cache, and an unknown scope fails instead of falling back" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    var store = pc.Store.init(a, .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_prompt = 0 }, 1000);
    defer store.deinit();
    store.most = 16;
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 1 });
    host.cache = &store;
    const scope7 = try host.scoped.open(a, &store, 7); // before the engine thread runs: scopes are engine-thread state
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();

    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const shared: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 4 };
    const scoped: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 4, .scope = 7 };
    const unknown: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 4, .scope = 9 };

    try std.testing.expectEqual(api.Reason.length, (try run(&host, 1, &shared)).reason);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);

    // the shared cache holds this very prompt's state; the scoped request must not resume from it
    const first = try run(&host, 2, &scoped);
    try std.testing.expectEqual(api.Reason.length, first.reason);
    try std.testing.expectEqual(@as(usize, 0), first.cached);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len); // nothing scoped was added to the shared cache
    try std.testing.expectEqual(@as(usize, 1), scope7.store.entries.items.len);

    // its own next turn resumes from its own store
    const again = try run(&host, 3, &scoped);
    try std.testing.expectEqual(api.Reason.length, again.reason);
    try std.testing.expect(again.cached > 0);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);

    // an ordinary request still resumes from the shared cache only
    const plain = try run(&host, 4, &shared);
    try std.testing.expect(plain.cached > 0);

    // a scope with no store on this host: the request fails, nothing is looked up or kept anywhere
    const held = snaps.live;
    const refused = try run(&host, 5, &unknown);
    try std.testing.expectEqual(api.Reason.failed, refused.reason);
    try std.testing.expectEqual(@as(usize, 0), refused.cached);
    try std.testing.expectEqual(held, snaps.live);

    host.stop();
    stopped = true;
    try std.testing.expectEqual(@as(usize, 0), host.scoped.slots.items.len);
    try std.testing.expectEqual(store.entries.items.len, snaps.live); // the scope's states went with its store
}

/// One lane's memory for two: the scoped request is admitted, finds no memory, is requeued and later readmitted.
fn requeued(drop_while_waiting: bool) !void {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a, .memory_lanes = 1, .prefill_chunks = 12 };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    var store = pc.Store.init(a, .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_prompt = 0 }, 1000);
    defer store.deinit();
    store.most = 16;
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    host.cache = &store;
    const slot = try host.scoped.open(a, &store, 7);
    const Watch = struct {
        host: *api.LaneHost,
        store: *pc.Store,
        drop: bool,
        saw_waiter: bool = false,
        fn chunk(ctx: *anyopaque, _: *lanes.Stream, _: usize) void {
            const w: *@This() = @ptrCast(@alignCast(ctx));
            var status: api.Status = .{};
            w.host.engine().status(&status, &.{});
            if (status.waiting != 1 or w.saw_waiter) return;
            w.saw_waiter = true;
            if (w.drop) w.host.scoped.drop(a, w.store, 7); // on the engine thread, while the scoped request waits
        }
    };
    var watch: Watch = .{ .host = &host, .store = &store, .drop = drop_while_waiting };
    target.prefill_hook = Watch.chunk;
    target.prefill_hook_ctx = &watch;
    const short = [_]u32{ 1, 2, 3, 4, 5, 6 };
    var long: [40]u32 = undefined;
    for (&long, 0..) |*t, i| t.* = @intCast(10 + i);
    const requests = [_]api.Request{
        .{ .prompt = &short, .max_tokens = 4, .drafts = false },
        .{ .prompt = &long, .max_tokens = 4, .drafts = false, .scope = 7 },
    };
    var boxes: [2]Box = .{ .{}, .{} };
    for (&requests, &boxes, 1..) |*request, *box, id| try host.engine().submit(id, request, .{ .ctx = box, .event = Box.event });
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();
    try std.testing.expectEqual(api.Reason.length, try boxes[0].wait());
    const scoped = try boxes[1].wait();
    try std.testing.expect(watch.saw_waiter);
    if (drop_while_waiting) {
        try std.testing.expectEqual(api.Reason.failed, scoped);
        try std.testing.expect(std.mem.indexOf(u8, boxes[1].message(), "handover_not_loaded") != null);
        try std.testing.expectEqual(@as(usize, 0), host.scoped.slots.items.len); // its last job let go of it
        try std.testing.expectEqual(@as(usize, 16), store.most); // its states went back to the shared store
    } else {
        try std.testing.expectEqual(api.Reason.length, scoped);
        try std.testing.expectEqual(@as(u32, 0), slot.refs); // one reference for the whole job, through the requeue
    }
    host.stop();
    stopped = true;
}

test "a requeued scoped request holds one reference through its readmission" {
    try requeued(false);
}

test "a scope dropped while its request waits fails the request on readmission and frees its store" {
    try requeued(true);
}

test "a scoped request whose handed-over state won't restore fails before any token" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    var store = pc.Store.init(a, .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_prompt = 0 }, 1000);
    defer store.deinit();
    store.most = 16;
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 1 });
    host.cache = &store;
    const scope7 = try host.scoped.open(a, &store, 7);
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const scoped: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 4, .scope = 7 };
    const kept = try run(&host, 1, &scoped);
    try std.testing.expectEqual(api.Reason.length, kept.reason);
    try std.testing.expectEqual(@as(usize, 1), scope7.store.entries.items.len);
    const shared_before = store.entries.items.len;
    const scoped_before = scope7.store.entries.items.len;
    target.refuse_restores = true; // the next restore of a kept state fails, as a corrupt or lost one would
    const refused = try run(&host, 2, &scoped);
    try std.testing.expectEqual(api.Reason.failed, refused.reason);
    try std.testing.expect(std.mem.indexOf(u8, refused.message(), "handover_not_loaded") != null);
    try std.testing.expectEqual(@as(usize, 0), refused.sent); // nothing of the fresh prefill reached the client
    try std.testing.expectEqual(shared_before, store.entries.items.len); // the fallback kept nothing, shared or scoped
    try std.testing.expect(scope7.store.entries.items.len <= scoped_before);
    target.refuse_restores = false;
    // the same request again, now with an empty store: it fails again, it does not prefill in the handover's place
    const again = try run(&host, 4, &scoped);
    try std.testing.expectEqual(api.Reason.failed, again.reason);
    try std.testing.expect(std.mem.indexOf(u8, again.message(), "handover_not_loaded") != null);
    try std.testing.expectEqual(@as(usize, 0), again.sent);
    try std.testing.expectEqual(shared_before, store.entries.items.len);
    const plain: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 4 };
    target.refuse_restores = true;
    const shared = try run(&host, 3, &plain); // an ordinary request is unaffected (the shared cache holds no state for it)
    try std.testing.expectEqual(api.Reason.length, shared.reason);
    try std.testing.expect(shared.sent > 0);
    host.stop();
    stopped = true;
}

test "a shorter RAM state of the same prompt is never a fallback when the handed-over one fails to restore" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    var store = pc.Store.init(a, .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop } }, .{ .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    store.most = 16;
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 1 });
    host.cache = &store;
    const scope7 = try host.scoped.open(a, &store, 7);
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();
    const short = [_]u32{ 1, 2, 3, 4 };
    const long = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const short_req: api.Request = .{ .prompt = &short, .max_tokens = 2, .history_len = 2, .scope = 7 };
    const long_req: api.Request = .{ .prompt = &long, .max_tokens = 2, .history_len = 4, .scope = 7 };
    try std.testing.expectEqual(api.Reason.length, (try run(&host, 1, &short_req)).reason);
    try std.testing.expectEqual(@as(usize, 1), scope7.store.entries.items.len);
    const short_at = scope7.store.entries.items[0].at;
    try std.testing.expectEqual(api.Reason.length, (try run(&host, 2, &long_req)).reason);
    try std.testing.expectEqual(@as(usize, 2), scope7.store.entries.items.len); // shorter RAM beside the longer state
    var long_at: u32 = 0;
    for (scope7.store.entries.items) |e| long_at = @max(long_at, e.at);
    try std.testing.expect(long_at > short_at);
    const shared_before = store.entries.items.len;
    target.refuse_restore_at = long_at; // the longer handed-over state fails; the shorter would still restore
    const refused = try run(&host, 3, &long_req);
    try std.testing.expectEqual(api.Reason.failed, refused.reason);
    try std.testing.expect(std.mem.indexOf(u8, refused.message(), "handover_not_loaded") != null);
    try std.testing.expectEqual(@as(usize, 0), refused.cached); // never the shorter state's length
    try std.testing.expectEqual(@as(usize, 0), refused.sent);
    try std.testing.expect(scope7.lost);
    try std.testing.expectEqual(shared_before, store.entries.items.len);
    const again = try run(&host, 4, &long_req);
    try std.testing.expectEqual(api.Reason.failed, again.reason);
    try std.testing.expect(std.mem.indexOf(u8, again.message(), "handover_not_loaded") != null);
    try std.testing.expectEqual(@as(usize, 0), again.sent);
    const plain: api.Request = .{ .prompt = &long, .max_tokens = 2, .history_len = 4 };
    const shared = try run(&host, 5, &plain);
    try std.testing.expectEqual(api.Reason.length, shared.reason);
    try std.testing.expect(shared.sent > 0);
    host.stop();
    stopped = true;
}

test "a shorter RAM state of the same prompt is never a fallback when the handed-over bundle fails to read" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    const family: pc.Snapshots = .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop, .rows = &Snaps.rows_img } };
    const disk = try pc.rows.Rows.open(a, family, .{ .root = base, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30 });
    defer disk.deinit();
    var store = pc.Store.init(a, family, .{ .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    store.most = 16;
    store.disk = disk;
    var host = api.LaneHost.init(a, io, &core, .{ .lanes = 1 });
    host.cache = &store;
    const scope7 = try host.scoped.open(a, &store, 7);
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();
    const short = [_]u32{ 1, 2, 3, 4 };
    const long = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const short_req: api.Request = .{ .prompt = &short, .max_tokens = 2, .history_len = 2, .scope = 7 };
    try std.testing.expectEqual(api.Reason.length, (try run(&host, 1, &short_req)).reason);
    try std.testing.expectEqual(@as(usize, 1), scope7.store.entries.items.len);
    try std.testing.expect(!scope7.lost);
    const id = "00112233445566778899aabbccddeeff";
    const digest = "aabbccdd00112233445566778899abcdaabbccdd00112233445566778899abcd";
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/s1.st", .data = "state metadata" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/b1.blk", .data = "rows of block one" });
    const src_dir = try std.fs.path.join(a, &.{ base, "src" });
    defer a.free(src_dir);
    const handovers = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(handovers);
    const bundle = @import("handover_bundle.zig");
    try bundle.write(io, a, handovers, .{ .dir = src_dir, .names = &.{ "s1.st", "b1.blk" } }, .{
        .id = id,
        .token_sha256 = digest,
        .identity = 7,
        .store = "0123abcd",
        .model = "t",
        .tokens = 4,
        .created_ms = 1,
        .expires_ms = 1000,
        .files = &.{},
    });
    const b1 = try std.fs.path.join(a, &.{ handovers, id, "0123abcd", "b1.blk" });
    defer a.free(b1);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = b1, .data = "rows of block onE" }); // one byte flipped
    var ask: api.ImprintAsk = .{ .op = .import_state, .scope = 7, .id_hex = id, .token_sha256 = digest, .prompt = &long, .now_ms = 5 };
    try std.testing.expect(host.engine().imprintAsk(&ask));
    try std.testing.expect(ask.wait(io, 60_000));
    try std.testing.expectEqual(error.HandoverCorrupt, ask.failed.?);
    try std.testing.expect(scope7.lost); // shorter RAM remains, but the scope is gone
    try std.testing.expectEqual(@as(usize, 1), scope7.store.entries.items.len);
    const shared_before = store.entries.items.len;
    const long_req: api.Request = .{ .prompt = &long, .max_tokens = 2, .history_len = 4, .scope = 7 };
    const refused = try run(&host, 2, &long_req);
    try std.testing.expectEqual(api.Reason.failed, refused.reason);
    try std.testing.expect(std.mem.indexOf(u8, refused.message(), "handover_not_loaded") != null);
    try std.testing.expectEqual(@as(usize, 0), refused.cached);
    try std.testing.expectEqual(@as(usize, 0), refused.sent);
    try std.testing.expectEqual(shared_before, store.entries.items.len);
    const again = try run(&host, 3, &long_req);
    try std.testing.expectEqual(api.Reason.failed, again.reason);
    try std.testing.expectEqual(@as(usize, 0), again.sent);
    const plain: api.Request = .{ .prompt = &long, .max_tokens = 2, .history_len = 4 };
    const shared = try run(&host, 4, &plain);
    try std.testing.expectEqual(api.Reason.length, shared.reason);
    try std.testing.expect(shared.sent > 0);
    host.stop();
    stopped = true;
}

test "a handover of a prompt holding a decoded reply is keyed as the host's lookups are, on a host that keeps no reply rows" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    const disk = try pc.rows.Rows.open(a, snaps.family(), .{ .root = base, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30 });
    defer disk.deinit();
    var store = pc.Store.init(a, snaps.family(), .{ .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    store.most = 16;
    store.disk = disk;
    var host = api.LaneHost.init(a, io, &core, .{ .lanes = 1 });
    host.cache = &store;
    try std.testing.expect(!host.decoded_rows); // as on CUDA Nemotron: kept states carry no reply spans
    _ = try host.scoped.open(a, &store, 7);
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const reply = [_][2]u32{.{ 3, 5 }}; // the chat template found an earlier reply at 3..5
    const turn: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 6, .scope = 7, .decode_spans = &reply };
    try std.testing.expectEqual(api.Reason.length, (try run(&host, 1, &turn)).reason);
    const id = "00112233445566778899aabbccddeeff";
    const digest = "aabbccdd00112233445566778899abcdaabbccdd00112233445566778899abcd";
    var out: api.ImprintAsk = .{ .op = .export_state, .scope = 7, .id_hex = id, .token_sha256 = digest, .model = "t", .prompt = &prompt, .spans = &reply, .now_ms = 1, .expires_ms = 1000 };
    try std.testing.expect(host.engine().imprintAsk(&out));
    try std.testing.expect(out.wait(io, 60_000));
    try std.testing.expectEqual(@as(?anyerror, null), out.failed);
    try std.testing.expect(out.at > 0);
    var in: api.ImprintAsk = .{ .op = .import_state, .scope = 8, .id_hex = id, .token_sha256 = digest, .prompt = &prompt, .spans = &reply, .now_ms = 5 };
    try std.testing.expect(host.engine().imprintAsk(&in));
    try std.testing.expect(in.wait(io, 60_000));
    try std.testing.expectEqual(@as(?anyerror, null), in.failed);
    try std.testing.expectEqual(out.at, in.at);
    const next: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 6, .scope = 8, .decode_spans = &reply };
    const resumed = try run(&host, 2, &next);
    try std.testing.expectEqual(api.Reason.length, resumed.reason);
    try std.testing.expectEqual(@as(usize, in.at), resumed.cached);
    host.stop();
    stopped = true;
}

test "a handover never exports a KV-spliced scoped state, and a scoped keep on a spliced prefix stays spliced" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    const disk = try pc.rows.Rows.open(a, snaps.family(), .{ .root = base, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30 });
    defer disk.deinit();
    var store = pc.Store.init(a, snaps.family(), .{ .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    store.most = 16;
    store.disk = disk;
    var host = api.LaneHost.init(a, io, &core, .{ .lanes = 1 });
    host.cache = &store;
    const scope7 = try host.scoped.open(a, &store, 7);
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try std.testing.expectEqual(api.Reason.length, (try run(&host, 1, &.{ .prompt = &prompt, .max_tokens = 2, .history_len = 6, .scope = 7 })).reason);
    try std.testing.expect(scope7.store.entries.items.len > 0);
    for (scope7.store.entries.items) |e| e.spliced = true; // as a zero-RoPE KV splice leaves them
    const longer = prompt ++ [_]u32{ 9, 10, 11, 12 };
    const next = try run(&host, 2, &.{ .prompt = &longer, .max_tokens = 2, .history_len = 10, .scope = 7 });
    try std.testing.expectEqual(api.Reason.length, next.reason);
    try std.testing.expect(next.cached > 0); // resumed from the spliced state
    for (scope7.store.entries.items) |e| try std.testing.expect(e.spliced); // its keeps stand on it: spliced too
    const id = "00112233445566778899aabbccddeeff";
    const digest = "aabbccdd00112233445566778899abcdaabbccdd00112233445566778899abcd";
    var out: api.ImprintAsk = .{ .op = .export_state, .scope = 7, .id_hex = id, .token_sha256 = digest, .model = "t", .prompt = &longer, .now_ms = 1, .expires_ms = 1000 };
    try std.testing.expect(host.engine().imprintAsk(&out));
    try std.testing.expect(out.wait(io, 60_000));
    try std.testing.expectEqual(@as(?anyerror, error.HandoverNoState), out.failed);
    host.stop();
    stopped = true;
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "handovers/" ++ id, .{}));
}

test "an import after a swap of a bundle file never loads the swapped bytes" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var snaps: Snaps = .{ .f = &target };
    const family: pc.Snapshots = .{ .ptr = &snaps, .vtable = &.{ .bytes = Snaps.bytes, .save = Snaps.save, .restore = Snaps.restore, .drop = Snaps.drop, .rows = &Snaps.rows_img } };
    const disk = try pc.rows.Rows.open(a, family, .{ .root = base, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30 });
    defer disk.deinit();
    var store = pc.Store.init(a, family, .{ .min_prompt = 0, .min_gap = 1 }, 1000);
    defer store.deinit();
    store.most = 16;
    store.disk = disk;
    var host = api.LaneHost.init(a, io, &core, .{ .lanes = 1 });
    host.cache = &store;
    const scope7 = try host.scoped.open(a, &store, 7);
    try host.start();
    var stopped = false;
    defer if (!stopped) host.stop();
    const id = "00112233445566778899aabbccddeeff";
    const digest = "aabbccdd00112233445566778899abcdaabbccdd00112233445566778899abcd";
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/s1.st", .data = "state metadata" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/b1.blk", .data = "rows of block one" });
    const src_dir = try std.fs.path.join(a, &.{ base, "src" });
    defer a.free(src_dir);
    const handovers = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(handovers);
    const bundle = @import("handover_bundle.zig");
    const copy = @import("handover_copy.zig");
    try bundle.write(io, a, handovers, .{ .dir = src_dir, .names = &.{ "s1.st", "b1.blk" } }, .{
        .id = id,
        .token_sha256 = digest,
        .identity = 7,
        .store = "0123abcd",
        .model = "t",
        .tokens = 4,
        .created_ms = 1,
        .expires_ms = 1000,
        .files = &.{},
    });
    const Swap = struct {
        var path: []const u8 = &.{};
        fn go(_: []const u8) void {
            std.Io.Dir.cwd().writeFile(std.testing.io, .{ .sub_path = path, .data = "EVIL-FILE" }) catch return;
        }
    };
    Swap.path = try std.fs.path.join(a, &.{ handovers, id, "0123abcd", "b1.blk" });
    defer a.free(Swap.path);
    bundle.after_open = &Swap.go;
    defer bundle.after_open = null;
    var ask: api.ImprintAsk = .{ .op = .import_state, .scope = 7, .id_hex = id, .token_sha256 = digest, .prompt = &.{ 1, 2, 3, 4 }, .now_ms = 5 };
    try std.testing.expect(host.engine().imprintAsk(&ask));
    try std.testing.expect(ask.wait(io, 60_000));
    try std.testing.expectEqual(error.HandoverCorrupt, ask.failed.?);
    try std.testing.expect(scope7.lost);
    try std.testing.expectEqual(@as(usize, 0), try copy.leftovers(io, handovers));
    host.stop();
    stopped = true;
}
