//! Adversarial audit regressions for imprint write cadence: chains, spill reset, failure fallback, and LaneHost warm.
const std = @import("std");
const platform = @import("sys");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const waits = @import("rows_test_wait.zig");
const fx = @import("rows_async_fixture.zig");
const Fake = @import("rows_fake.zig").Fake;
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const LaneHost = api.LaneHost;
const t = std.testing;
const gpa = t.allocator;

fn makeSeq(seed: u32, comptime len: usize) [len]u32 {
    var out: [len]u32 = undefined;
    for (&out, 0..) |*x, i| x.* = seed *% 10007 +% @as(u32, @intCast(i));
    return out;
}

const Harness = struct {
    root: []u8,
    f: Fake,
    s: pc.Store,
    r: *rows.Rows,

    fn open(tag: []const u8, spill: rows.Spill, sync: bool, planned: bool, most: usize, policy: rows.cadence.Policy) !*Harness {
        const h = try gpa.create(Harness);
        errdefer gpa.destroy(h);
        const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
        const root = try std.fmt.allocPrint(gpa, "{s}/tf-cad-audit-{s}-{d}", .{ tmp, tag, platform.c.getpid() });
        errdefer gpa.free(root);
        h.* = .{ .root = root, .f = .{ .gpa = gpa, .planned = planned }, .s = undefined, .r = undefined };
        h.s = pc.Store.init(gpa, h.f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1, .planned = planned }, 1 << 30);
        h.s.most = most;
        errdefer h.s.deinit();
        h.r = try rows.attach(gpa, &h.s, .{
            .root = root,
            .identity = 41,
            .cap = 1 << 30,
            .floor = 0,
            .daily = 1 << 30,
            .lookahead = 1,
            .planned = planned,
            .spill = spill,
            .sync_writes = sync,
            // Async spills admit the fixed two-slot handoff; sync and ordinary sliced fixtures keep their limits.
            .staging_bytes = if (!sync and spill != .off) 9 << 20 else 4 << 20,
            .cadence = policy,
        });
        return h;
    }

    fn close(h: *Harness) void {
        h.s.deinit();
        h.r.deinit();
        rmTree(h.root);
        gpa.free(h.root);
        gpa.destroy(h);
    }

    fn keepAt(h: *Harness, tokens: []const u32, at: u32, gen: u64) !void {
        h.s.request_gen = gen;
        h.f.prompt = tokens;
        h.f.at = at;
        try t.expect(h.s.keepBorn(tokens, @intCast(tokens.len), at, null, &.{}, h.f.spans));
    }

    fn drainSync(h: *Harness) void {
        while (rows.write.step(h.r)) {}
    }
};

test "rows cadence: >64 interleaved evicted conversations still honor min_turns without starvation" {
    const h = try Harness.open("interleaved-evict", .off, true, false, 4, .{ .min_tokens = 200, .min_turns = 2 });
    defer h.close();
    var seqs: [70][600]u32 = undefined;
    for (&seqs, 0..) |*s, i| s.* = makeSeq(@intCast(1000 + i), 600);
    var gen: u64 = 1;
    // 70 conversations x 7 turns with RAM capped at 4 entries (evicting deferred entries every round).
    for (0..7) |turn| {
        const at: u32 = @intCast(220 + turn * 40);
        for (&seqs) |*s| {
            try h.keepAt(s, at, gen);
            gen += 1;
            h.drainSync();
        }
    }
    // Seed + 3 cadence writes per conversation = 70 * 4 = 280 writes.
    try t.expectEqual(@as(u64, 280), h.r.counts.writes);
    try t.expect(h.r.cadence.chains.items.len <= 70);
}

test "rows cadence: 20 multi-mark evicted conversations honor min_turns with 1 chain slot each" {
    const h = try Harness.open("multimark-evict", .off, true, false, 4, .{ .min_tokens = 200, .min_turns = 2 });
    defer h.close();
    var seqs: [20][900]u32 = undefined;
    for (&seqs, 0..) |*s, i| s.* = makeSeq(@intCast(2000 + i), 900);
    var gen: u64 = 1;
    for (0..7) |turn| {
        for (&seqs) |*s| {
            for (0..4) |m| {
                const at: u32 = @intCast(220 + turn * 80 + m * 10);
                try h.keepAt(s, at, gen);
                h.drainSync();
            }
            gen += 1;
        }
    }
    try t.expectEqual(@as(u64, 80), h.r.counts.writes);
    try t.expect(h.r.cadence.chains.items.len <= 40);
    // One more deferred turn prunes the prior turn's admitted slots back to 1 slot per conversation.
    for (&seqs) |*s| {
        try h.keepAt(s, 220 + 7 * 80, gen);
        gen += 1;
        h.drainSync();
    }
    try t.expectEqual(@as(u64, 80), h.r.counts.writes);
    try t.expect(h.r.cadence.chains.items.len <= 20);
}

test "rows cadence: deferred tip written by spill resets turn count at new persisted base" {
    const h = try Harness.open("spill-reset", .finish, true, false, 64, .{ .min_tokens = 200, .min_turns = 3 });
    defer h.close();
    const p = makeSeq(300, 900);
    // T1: cold seed at 500.
    try h.keepAt(&p, 500, 1);
    h.drainSync();
    try t.expectEqual(@as(u64, 1), h.r.counts.writes);
    // T2@540 (turn 1) and T3@580 (turn 2) stay deferred.
    try h.keepAt(&p, 540, 2);
    try h.keepAt(&p, 580, 3);
    try t.expectEqual(@as(u64, 1), h.r.counts.writes);
    // Evict T3@580 so spill persists 580 as the new base.
    const idx_580 = for (h.s.entries.items, 0..) |e, i| {
        if (e.at == 580) break i;
    } else unreachable;
    h.s.remove(idx_580);
    try t.expectEqual(@as(u64, 2), h.r.counts.writes);
    // T4@620 is turn 1 past 580, T5@660 is turn 2 (both deferred), T6@700 is turn 3 (writes).
    try h.keepAt(&p, 620, 4);
    h.drainSync();
    try t.expectEqual(@as(u64, 2), h.r.counts.writes);
    try h.keepAt(&p, 660, 5);
    h.drainSync();
    try t.expectEqual(@as(u64, 2), h.r.counts.writes);
    try h.keepAt(&p, 700, 6);
    h.drainSync();
    try t.expectEqual(@as(u64, 3), h.r.counts.writes);
}

test "rows cadence: equal-length keep while first copy is queued survives if first copy drops" {
    const h = try Harness.open("equal-queued", .off, true, false, 64, .{ .min_tokens = 200, .min_turns = 5 });
    defer h.close();
    const p = makeSeq(400, 900);
    // Tenant 1 cold-seeds @600 and stays queued (not yet written).
    h.s.salt = 1;
    try h.keepAt(&p, 600, 1);
    try t.expectEqual(@as(usize, 1), h.r.queue.items.len);
    // Tenant 2 keeps identical @600 while tenant 1 is only queued: stays tracked in deferred.
    h.s.salt = 2;
    try h.keepAt(&p, 600, 2);
    try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
    // Tenant 1 is evicted unwritten (spill off): drops from queue; tenant 2 flushes on drain.
    h.s.remove(0);
    try t.expectEqual(@as(usize, 0), h.r.queue.items.len);
    try t.expectEqual(@as(usize, 0), rows.write.drain(h.r, waits.deadline()));
    try t.expectEqual(@as(u64, 1), h.r.counts.writes);
}

fn runInflightFailureCase(sync: bool, spill_evict: bool, fail_700: bool) !void {
    const tag = if (sync)
        (if (spill_evict) "inflight-sync-spill" else if (fail_700) "inflight-sync-drain-fail" else "inflight-sync-drain-ok")
    else
        (if (spill_evict) "inflight-async-spill" else if (fail_700) "inflight-async-drain-fail" else "inflight-async-drain-ok");
    const spill: rows.Spill = if (spill_evict) .finish else .off;
    const h = try Harness.open(tag, spill, sync, false, 64, .{ .min_tokens = 200, .min_new_tokens = 350 });
    defer h.close();
    // Advance admission clock per check so unit test verifies fallback recovery without sleeping 1s for floor cooldown.
    h.r.admission.clock = struct {
        var tick: u64 = 100;
        fn now() ?u64 {
            tick += 100;
            return tick;
        }
    }.now;
    // Attach the IO gate before Turn 1 so the async worker captures it at open time.
    var gate: fx.Gate = .{ .mode = .good };
    gate.release.store(true, .release);
    defer gate.release.store(true, .release);
    h.r.file_io = gate.io();
    const p = makeSeq(500, 800);
    // Seed 300 on disk.
    try h.keepAt(&p, 300, 1);
    if (sync) h.drainSync() else try waits.published(h.r);
    try t.expectEqual(@as(u64, 1), h.r.counts.writes);
    // Defer 500 (delta=200 < 350).
    try h.keepAt(&p, 500, 2);
    try t.expectEqual(@as(usize, 1), h.r.cadence.deferred.items.len);
    // Arm the gate for 700 (delta=400 >= 350).
    gate.calls = 0;
    gate.entered.store(false, .release);
    gate.left.store(false, .release);
    gate.mode = if (fail_700) .first_fails else .good;
    if (!sync) gate.release.store(false, .release);
    try h.keepAt(&p, 700, 3);
    if (sync) {
        try t.expect(rows.write.step(h.r));
        try t.expect(h.r.job != null);
    } else {
        try t.expect(rows.write.step(h.r));
        try fx.Gate.wait(&gate.entered);
    }
    if (spill_evict) {
        // Evict 500 while 700 is live in-flight: 500 must promote and persist instead of trusting 700.
        const idx_500 = for (h.s.entries.items, 0..) |e, i| {
            if (e.at == 500) break i;
        } else unreachable;
        gate.release.store(true, .release);
        h.s.remove(idx_500);
        try t.expectEqual(@as(usize, 0), rows.write.drain(h.r, waits.deadline()));
        var has_500 = false;
        for (h.r.states.items) |st| if (st.at == 500) {
            has_500 = true;
        };
        try t.expect(has_500);
        return;
    }
    gate.release.store(true, .release);
    try t.expectEqual(@as(usize, 0), rows.write.drain(h.r, waits.deadline()));
    if (fail_700) {
        try t.expect(h.r.counts.failed >= 1);
        var has_500 = false;
        for (h.r.states.items) |st| if (st.at == 500) {
            has_500 = true;
        };
        try t.expect(has_500);
    } else {
        // When 700 succeeds, retained 500 is dropped on pass 2 without an extra write (2 states total: 300 & 700).
        try t.expectEqual(@as(u64, 2), h.r.counts.writes);
        try t.expectEqual(@as(usize, 2), h.r.states.items.len);
    }
}

test "rows cadence: drain and spill recover deferred fallback on in-flight failure without hurting coalescing" {
    for ([_]bool{ true, false }) |sync| {
        try runInflightFailureCase(sync, false, false);
        try runInflightFailureCase(sync, false, true);
        try runInflightFailureCase(sync, true, true);
    }
}

const FakeSnaps = struct {
    fn of(ptr: *anyopaque) *lanes.fake.Fake {
        return @ptrCast(@alignCast(ptr));
    }
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
        return of(ptr).save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {
        return error.BackendRestores;
    }
    fn drop(ptr: *anyopaque, saved: pc.Saved) void {
        of(ptr).drop(saved);
    }
    fn kept(saved: pc.Saved) *std.ArrayList(u32) {
        return @ptrCast(@alignCast(saved));
    }
    fn parts(_: *anyopaque, at: u32, out: *std.ArrayList(pc.rows.image.Part), a: std.mem.Allocator) anyerror!void {
        try out.append(a, .{ .bytes = @as(u64, at) * 4, .row = 4 });
    }
    fn gather(_: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, out: []u8) anyerror!void {
        const src = std.mem.sliceAsBytes(kept(saved).items);
        var o: usize = 0;
        for (ranges) |r| {
            @memcpy(out[o..][0..@intCast(r.len)], src[@intCast(r.off)..][0..@intCast(r.len)]);
            o += @intCast(r.len);
        }
    }
    fn blank(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
        const k = try of(ptr).gpa.create(std.ArrayList(u32));
        k.* = .empty;
        try k.appendNTimes(of(ptr).gpa, 0, at);
        return k;
    }
    fn scatter(_: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, in: []const u8) anyerror!void {
        const dst = std.mem.sliceAsBytes(kept(saved).items);
        var o: usize = 0;
        for (ranges) |r| {
            @memcpy(dst[@intCast(r.off)..][0..@intCast(r.len)], in[o..][0..@intCast(r.len)]);
            o += @intCast(r.len);
        }
    }
    const vtable: pc.Snapshots.VTable = .{ .bytes = bytes, .save = save, .restore = restore, .drop = drop, .rows = &.{ .parts = parts, .gather = gather, .blank = blank, .scatter = scatter } };
};

const WaitBox = struct {
    mutex: std.Io.Mutex = .init,
    done: ?api.Reason = null,
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        if (e.* != .finished) return;
        b.mutex.lockUncancelable(std.testing.io);
        b.done = e.finished.reason;
        b.mutex.unlock(std.testing.io);
    }
    fn wait(b: *@This()) api.Reason {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |r| return r;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

fn runLaneHostWarmCadence(with_warm: bool, min_gap: u32) ![3]u32 {
    const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
    var dir_buf: [256]u8 = undefined;
    const root = try std.fmt.bufPrint(&dir_buf, "{s}/tf-cad-warm-{s}-{d}-{d}", .{ tmp, if (with_warm) "on" else "off", min_gap, platform.c.getpid() });
    rmTree(root);
    defer rmTree(root);
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    const family: pc.Snapshots = .{ .ptr = &target, .vtable = &FakeSnaps.vtable };
    const r = try pc.rows.Rows.open(gpa, family, .{
        .root = root,
        .identity = 63,
        .cap = 1 << 30,
        .floor = 0,
        .daily = 1 << 30,
        .sync_writes = true,
        .cadence = .{ .min_turns = 2 },
    });
    defer r.deinit();
    var store = pc.Store.init(gpa, family, .{ .min_gap = min_gap, .min_prompt = 0 }, 1 << 20);
    defer store.deinit();
    store.disk = r;
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2, .warm_turns = true });
    host.cache = &store;
    try host.start();
    defer host.stop();

    const full = makeSeq(777, 780);
    var id: api.Id = 1;
    var deepest: [3]u32 = .{ 0, 0, 0 };
    const lens = [_]usize{ 610, 640, 670 };
    const hists = [_]u32{ 600, 630, 660 };
    for (0..3) |turn| {
        var box: WaitBox = .{};
        const req: api.Request = .{ .prompt = full[0..lens[turn]], .history_len = hists[turn], .max_tokens = 2 };
        try host.engine().submit(id, &req, .{ .ctx = &box, .event = WaitBox.event });
        id += 1;
        _ = box.wait();
        if (with_warm) {
            var wbox: WaitBox = .{};
            const warm_len = lens[turn] + 10;
            const wreq: api.Request = .{
                .prompt = full[0..warm_len],
                .max_tokens = 0,
                .background = true,
                .born = @intCast(lens[turn]),
                .history_len = @intCast(warm_len),
            };
            try host.engine().submit(id, &wreq, .{ .ctx = &wbox, .event = WaitBox.event });
            id += 1;
            _ = wbox.wait();
        }
        // Let background write-behind settle, then query deepest disk state via ImprintAsk.
        var done_write = false;
        for (0..200) |_| {
            var ask: api.ImprintAsk = .{ .op = .where, .prompt = full[0..780] };
            try t.expect(host.engine().imprintAsk(&ask));
            try t.expect(ask.wait(std.testing.io, 5000));
            deepest[turn] = ask.out.disk;
            if (turn == 0 and deepest[turn] >= 600) {
                done_write = true;
                break;
            }
            if (turn == 2 and deepest[turn] > deepest[0]) {
                done_write = true;
                break;
            }
            std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
        }
        if (turn == 0 or turn == 2) try t.expect(done_write);
    }
    return deepest;
}

test "rows cadence: LaneHost post-reply warm pass counts each user turn once on both long and short turns" {
    // Long turns (min_gap=4: foreground keeps prompt marks + warm pass extends same born): no double-count.
    const without_warm = try runLaneHostWarmCadence(false, 4);
    const with_warm_long = try runLaneHostWarmCadence(true, 4);
    try t.expect(without_warm[0] >= 600);
    try t.expectEqual(without_warm[0], without_warm[1]);
    try t.expect(without_warm[2] > without_warm[1]);
    try t.expect(with_warm_long[0] >= 600);
    try t.expectEqual(with_warm_long[0], with_warm_long[1]);
    try t.expect(with_warm_long[2] > with_warm_long[1]);
    // Short turns (min_gap=256: foreground keeps 0 prompt marks, only warm pass keeps clean states): still writes T3!
    const with_warm_short = try runLaneHostWarmCadence(true, 256);
    try t.expect(with_warm_short[0] >= 600);
    try t.expectEqual(with_warm_short[0], with_warm_short[1]);
    try t.expect(with_warm_short[2] > with_warm_short[1]);
}

test "rows cadence: handover bundle export bypasses TF_IMPRINT_MIN_TOKENS floor" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const saved = if (platform.c.getenv("TF_IMPRINT_MIN_TOKENS")) |p| try gpa.dupeSentinel(u8, std.mem.span(p), 0) else null;
    defer {
        if (saved) |v| {
            _ = platform.env.setenv("TF_IMPRINT_MIN_TOKENS", v.ptr, 1);
            gpa.free(v);
        } else _ = platform.env.unsetenv("TF_IMPRINT_MIN_TOKENS");
    }
    try t.expectEqual(@as(c_int, 0), platform.env.setenv("TF_IMPRINT_MIN_TOKENS", "4096", 1));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const base = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(base);
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    const family: pc.Snapshots = .{ .ptr = &target, .vtable = &FakeSnaps.vtable };
    const disk = try pc.rows.Rows.open(gpa, family, .{ .root = base, .identity = 71, .cap = 1 << 30, .floor = 0, .daily = 1 << 30 });
    defer disk.deinit();
    try t.expectEqual(@as(u32, 4096), disk.cadence.policy.min_tokens);
    var store = pc.Store.init(gpa, family, .{ .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    defer store.deinit();
    store.most = 16;
    store.disk = disk;
    var host = LaneHost.init(gpa, io, &core, .{ .lanes = 1 });
    host.cache = &store;
    _ = try host.scoped.open(gpa, &store, 7);
    try host.start();
    defer host.stop();

    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var box: WaitBox = .{};
    const turn: api.Request = .{ .prompt = &prompt, .max_tokens = 2, .history_len = 6, .scope = 7 };
    try host.engine().submit(1, &turn, .{ .ctx = &box, .event = WaitBox.event });
    try t.expectEqual(api.Reason.length, box.wait());

    const id = "11223344556677889900aabbccddeeff";
    const digest = "aabbccdd00112233445566778899abcdaabbccdd00112233445566778899abcd";
    var out: api.ImprintAsk = .{ .op = .export_state, .scope = 7, .id_hex = id, .token_sha256 = digest, .model = "t", .prompt = &prompt, .now_ms = 1, .expires_ms = 1000 };
    try t.expect(host.engine().imprintAsk(&out));
    try t.expect(out.wait(io, 60_000));
    try t.expectEqual(@as(?anyerror, null), out.failed);
    try t.expect(out.at > 0 and out.at < 4096);
}
