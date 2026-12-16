//! Deterministic exclusion tests for granted snapshot drops, off-thread restore waiters, and Myelin maintenance.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const owner_mod = @import("peer_shadow_owner.zig");
const myelin_host = @import("lane_host_myelin.zig");
const testing = std.testing;

const DropSnaps = struct {
    gpa: std.mem.Allocator,
    hold_next: std.atomic.Value(bool) = .init(false),
    drop_entered: std.atomic.Value(bool) = .init(false),
    drop_release: std.atomic.Value(bool) = .init(false),
    in_drop: std.atomic.Value(bool) = .init(false),
    drops: std.atomic.Value(u32) = .init(0),

    const row_image: pc.rows.Image = .{
        .parts = partsFn,
        .gather = gatherFn,
        .blank = blankFn,
        .scatter = scatterFn,
    };
    const vt: pc.Snapshots.VTable = .{
        .bytes = bytesFn,
        .save = saveFn,
        .restore = restoreFn,
        .drop = dropFn,
        .rows = &row_image,
    };

    fn snapshots(s: *DropSnaps) pc.Snapshots {
        return .{ .ptr = s, .vtable = &vt };
    }
    fn bytesFn(_: *anyopaque, pos: u32) u64 {
        return @as(u64, pos) * 8;
    }
    fn saveFn(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!pc.Saved {
        return error.Unsupported;
    }
    fn restoreFn(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
    fn partsFn(_: *anyopaque, at: u32, out: *std.ArrayList(pc.rows.image.Part), a: std.mem.Allocator) anyerror!void {
        try out.append(a, .{ .bytes = @as(u64, at) * 4 });
    }
    fn gatherFn(_: *anyopaque, _: pc.Saved, _: []const pc.rows.image.Range, _: []u8) anyerror!void {}
    fn blankFn(_: *anyopaque, _: u32) anyerror!pc.Saved {
        return error.Unsupported;
    }
    fn scatterFn(_: *anyopaque, _: pc.Saved, _: []const pc.rows.image.Range, _: []const u8) anyerror!void {}

    fn dropFn(ptr: *anyopaque, saved: pc.Saved) void {
        const s: *DropSnaps = @ptrCast(@alignCast(ptr));
        const tok: *u32 = @ptrCast(@alignCast(saved));
        s.in_drop.store(true, .release);
        if (s.hold_next.swap(false, .acq_rel)) {
            s.drop_entered.store(true, .release);
            while (!s.drop_release.load(.acquire)) std.Thread.yield() catch {};
        }
        s.in_drop.store(false, .release);
        s.gpa.destroy(tok);
        _ = s.drops.fetchAdd(1, .acq_rel);
    }
};

const Harness = struct {
    snaps: *DropSnaps,
    arm_fail_restore: std.atomic.Value(bool) = .init(true),
    restore_pending: std.atomic.Value(u32) = .init(0),
    in_restore: std.atomic.Value(bool) = .init(false),
    restores: std.atomic.Value(u32) = .init(0),
    restore_overlap: std.atomic.Value(u32) = .init(0),
    myelin_armed: std.atomic.Value(bool) = .init(false),
    myelin_steps: std.atomic.Value(u32) = .init(0),
    myelin_overlap: std.atomic.Value(u32) = .init(0),

    fn weightRestore(ctx: *anyopaque) anyerror!void {
        const h: *@This() = @ptrCast(@alignCast(ctx));
        if (!h.arm_fail_restore.load(.acquire)) return;
        h.in_restore.store(true, .release);
        defer {
            h.in_restore.store(false, .release);
            _ = h.restore_pending.fetchSub(1, .acq_rel);
        }
        if (h.snaps.in_drop.load(.acquire)) _ = h.restore_overlap.fetchAdd(1, .acq_rel);
        std.Io.sleep(testing.io, .fromMilliseconds(4), .awake) catch {};
        _ = h.restores.fetchAdd(1, .acq_rel);
        return error.RestoreFailed;
    }
    fn weightIdle(_: *anyopaque) void {}

    fn hasWork(ctx: *anyopaque) bool {
        const h: *@This() = @ptrCast(@alignCast(ctx));
        return h.myelin_armed.load(.acquire);
    }

    fn myelinStep(ctx: *anyopaque, _: ?*anyopaque, _: *const fn (?*anyopaque) bool) bool {
        const h: *@This() = @ptrCast(@alignCast(ctx));
        if (h.myelin_armed.swap(false, .acq_rel)) {
            if (h.snaps.in_drop.load(.acquire) or h.in_restore.load(.acquire) or h.restore_pending.load(.acquire) > 0) {
                _ = h.myelin_overlap.fetchAdd(1, .acq_rel);
            }
            _ = h.myelin_steps.fetchAdd(1, .acq_rel);
        }
        return false;
    }
};

fn noopEvent(_: *anyopaque, _: api.Id, _: *const api.Event) void {}

test "peer shadow prefill: granted drop + arriving restore waiter excludes Myelin until restore ends" {
    var cfg = try lanes.Config.init(testing.allocator, .{}, 2, 0);
    defer cfg.deinit(testing.allocator);
    var fake0: lanes.fake.Fake = .{ .gpa = testing.allocator };
    defer fake0.deinit();
    var fake1: lanes.fake.Fake = .{ .gpa = testing.allocator };
    defer fake1.deinit();
    var clk0: lanes.fake.FixedClock = .{};
    var clk1: lanes.fake.FixedClock = .{};
    var core0 = lanes.Engine.init(testing.allocator, &cfg, fake0.backend(), clk0.clock());
    defer core0.deinit();
    var core1 = lanes.Engine.init(testing.allocator, &cfg, fake1.backend(), clk1.clock());
    defer core1.deinit();

    var snaps0: DropSnaps = .{ .gpa = testing.allocator };
    var snaps1: DropSnaps = .{ .gpa = testing.allocator };
    var store0 = pc.Store.init(testing.allocator, snaps0.snapshots(), .{}, 1024 * 1024);
    defer store0.deinit();
    var store1 = pc.Store.init(testing.allocator, snaps1.snapshots(), .{}, 1024 * 1024);
    defer store1.deinit();

    var harness: Harness = .{ .snaps = &snaps1 };
    var host0 = api.LaneHost.init(testing.allocator, testing.io, &core0, .{ .lanes = 2, .prompt_cache = true });
    host0.cache = &store0;
    var host1 = api.LaneHost.init(testing.allocator, testing.io, &core1, .{ .lanes = 2, .prompt_cache = true });
    host1.cache = &store1;
    host1.weight_release = .{ .ctx = &harness, .restore = Harness.weightRestore, .idle = Harness.weightIdle };
    host1.myelin = .{
        .api = .{ .ctx = &harness, .vtable = undefined },
        .has_work = Harness.hasWork,
        .step = Harness.myelinStep,
    };

    try host0.start();
    var h0_stopped = false;
    defer if (!h0_stopped) host0.stop();

    const owner = try owner_mod.PeerShadowOwner.attachPair(testing.allocator, testing.io, &host0, &host1, snaps1.snapshots(), .{
        .cfg = .{ .chunk_grid = 32 },
        .primary_compat_id = 0x7777,
        .peer_compat_id = 0x7777,
    });
    var owner_closed = false;
    defer if (!owner_closed) owner.close();

    const DropRunner = struct {
        tr: @import("peer_shadow_prefill.zig").PeerTransport,
        tok: *u32,
        fn run(r: @This()) void {
            r.tr.vtable.drop(r.tr.ptr, @ptrCast(r.tok));
        }
    };
    const RestoreRunner = struct {
        host: *api.LaneHost,
        req: *const api.Request,
        got_busy: std.atomic.Value(bool) = .init(false),
        fn run(r: *@This()) void {
            var dummy: u8 = 0;
            r.host.engine().submit(55, r.req, .{ .ctx = &dummy, .event = noopEvent }) catch |err| {
                if (err == error.Busy) r.got_busy.store(true, .release);
            };
        }
    };
    const EngineStepRunner = struct {
        host: *api.LaneHost,
        ready: std.atomic.Value(bool) = .init(false),
        go: std.atomic.Value(bool) = .init(false),
        fn run(r: *@This()) void {
            r.host.st.engine_id = std.Thread.getCurrentId();
            r.host.st.engine_running.store(true, .release);
            r.ready.store(true, .release);
            while (!r.go.load(.acquire)) std.Thread.yield() catch {};
            r.host.lock();
            if (!myelin_host.idle(r.host)) r.host.unlock();
            r.host.st.engine_running.store(false, .release);
        }
    };

    const prompt = [_]u32{ 1, 2, 3, 4 };
    const fg_req: api.Request = .{ .prompt = &prompt, .max_tokens = 1 };
    const rounds: u32 = 8;
    var expected_drops: u32 = 0;

    for (0..rounds) |round| {
        const two_drops = (round == rounds - 1);
        // Step 1: Park engine thread outside idle, ready to enter myelin_host.idle -> h.unlock() -> hook.step.
        var eng: EngineStepRunner = .{ .host = &host1 };
        const eng_t = try std.Thread.spawn(.{}, EngineStepRunner.run, .{&eng});
        while (!eng.ready.load(.acquire)) std.Thread.yield() catch {};

        // Step 2: Queue mandatory drop(s) while engine is outside idle park so acquireDrop waits for grant.
        snaps1.drop_entered.store(false, .release);
        snaps1.drop_release.store(false, .release);
        snaps1.hold_next.store(true, .release);
        const tok1 = try testing.allocator.create(u32);
        tok1.* = @intCast(round);
        const d1 = try std.Thread.spawn(.{}, DropRunner.run, .{DropRunner{
            .tr = owner.peer_transport.transport(),
            .tok = tok1,
        }});
        var d2: ?std.Thread = null;
        if (two_drops) {
            const tok2 = try testing.allocator.create(u32);
            tok2.* = 999;
            d2 = try std.Thread.spawn(.{}, DropRunner.run, .{DropRunner{
                .tr = owner.peer_transport.transport(),
                .tok = tok2,
            }});
        }
        const want_waiters: usize = if (two_drops) 2 else 1;
        while (true) {
            host1.mutex.lockUncancelable(testing.io);
            const ok = host1.handoff.peer_drop_waiting == want_waiters and !host1.handoff.peer_engine_idle;
            host1.mutex.unlock(testing.io);
            if (ok) break;
            std.Thread.yield() catch {};
        }

        // Step 3: Arm Myelin and let engine enter myelin_host.idle -> h.unlock() -> publish grants drop.
        harness.myelin_armed.store(true, .release);
        eng.go.store(true, .release);
        while (!snaps1.drop_entered.load(.acquire)) std.Thread.yield() catch {};

        // Step 4: While drop owns GPU under peer_drop_granted, start restore waiters so engine contends.
        harness.restore_pending.store(2, .release);
        var rr1: RestoreRunner = .{ .host = &host1, .req = &fg_req };
        var rr2: RestoreRunner = .{ .host = &host1, .req = &fg_req };
        const rt1 = try std.Thread.spawn(.{}, RestoreRunner.run, .{&rr1});
        const rt2 = try std.Thread.spawn(.{}, RestoreRunner.run, .{&rr2});
        while (true) {
            host1.mutex.lockUncancelable(testing.io);
            const waiting = host1.handoff.peer_restore_waiting == 2 and host1.handoff.peer_drop_granted;
            host1.mutex.unlock(testing.io);
            if (waiting) break;
            std.Thread.yield() catch {};
        }

        // Step 5: Release held drop; engine must wait until ALL restores finish before MyelinHook.step runs.
        if (round % 2 == 1) {
            host1.mutex.lockUncancelable(testing.io);
            host1.handoff.peer_engine_park_cond.signal(testing.io);
            host1.mutex.unlock(testing.io);
            try std.Io.sleep(testing.io, .fromMilliseconds(1), .awake);
        }
        snaps1.drop_release.store(true, .release);
        d1.join();
        rt1.join();
        rt2.join();
        if (d2) |t2| t2.join();
        eng_t.join();
        try testing.expect(rr1.got_busy.load(.acquire) and rr2.got_busy.load(.acquire));
        expected_drops += if (two_drops) 2 else 1;
    }

    try testing.expectEqual(@as(u32, 0), harness.myelin_overlap.load(.acquire));
    try testing.expectEqual(@as(u32, 0), harness.restore_overlap.load(.acquire));
    try testing.expectEqual(rounds * 2, harness.restores.load(.acquire));
    try testing.expectEqual(rounds, harness.myelin_steps.load(.acquire));
    try testing.expectEqual(expected_drops, snaps1.drops.load(.acquire));

    host0.stop();
    h0_stopped = true;
    owner.close();
    owner_closed = true;
}
