//! Live dual-LaneHost tests for PeerShadowOwner: portable image import, load arbitration, and privacy.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const owner_mod = @import("peer_shadow_owner.zig");
const testing = std.testing;

fn makeSeq(gpa: std.mem.Allocator, len: usize, base: u32) ![]u32 {
    const out = try gpa.alloc(u32, len);
    for (out, 0..) |*slot, i| slot.* = base + @as(u32, @intCast(i));
    return out;
}

const FakeSnaps = struct {
    fake: *lanes.fake.Fake,
    saves: std.atomic.Value(u32) = .init(0),
    drops: std.atomic.Value(u32) = .init(0),
    gathers: std.atomic.Value(u32) = .init(0),
    blanks: std.atomic.Value(u32) = .init(0),
    portable: bool = true,

    const hdr_magic: u32 = 0x5446_5053;
    const row_image: pc.rows.Image = .{
        .header = .{ .bytes = 8, .check = checkHdr },
        .parts = partsFn,
        .gather = gatherFn,
        .blank = blankFn,
        .scatter = scatterFn,
    };

    fn snapshots(s: *FakeSnaps) pc.Snapshots {
        return .{
            .ptr = s,
            .vtable = if (s.portable) &portable_vt else &nonportable_vt,
        };
    }
    const portable_vt: pc.Snapshots.VTable = .{
        .bytes = bytes,
        .save = save,
        .restore = restore,
        .drop = drop,
        .rows = &row_image,
    };
    const nonportable_vt: pc.Snapshots.VTable = .{
        .bytes = bytes,
        .save = save,
        .restore = restore,
        .drop = drop,
    };
    fn checkHdr(buf: []const u8) anyerror!void {
        if (buf.len < 8 or std.mem.readInt(u32, buf[0..4], .little) != hdr_magic) return error.BadHeader;
    }
    fn partsFn(_: *anyopaque, at: u32, out: *std.ArrayList(pc.rows.image.Part), a: std.mem.Allocator) anyerror!void {
        try out.append(a, .{ .bytes = 8 + @as(u64, at) * @sizeOf(u32) });
    }
    fn gatherFn(ptr: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, out: []u8) anyerror!void {
        const s: *FakeSnaps = @ptrCast(@alignCast(ptr));
        _ = s.gathers.fetchAdd(1, .acq_rel);
        const list: *const std.ArrayList(u32) = @ptrCast(@alignCast(saved));
        var tmp = try s.fake.gpa.alloc(u8, 8 + list.items.len * @sizeOf(u32));
        defer s.fake.gpa.free(tmp);
        std.mem.writeInt(u32, tmp[0..4], hdr_magic, .little);
        std.mem.writeInt(u32, tmp[4..8], @intCast(list.items.len), .little);
        @memcpy(tmp[8..], std.mem.sliceAsBytes(list.items));
        var o: usize = 0;
        for (ranges) |r| {
            const len: usize = @intCast(r.len);
            @memcpy(out[o..][0..len], tmp[@intCast(r.off)..][0..len]);
            o += len;
        }
    }
    fn blankFn(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
        const s: *FakeSnaps = @ptrCast(@alignCast(ptr));
        const list = try s.fake.gpa.create(std.ArrayList(u32));
        errdefer s.fake.gpa.destroy(list);
        list.* = .empty;
        errdefer list.deinit(s.fake.gpa);
        try list.resize(s.fake.gpa, at);
        @memset(list.items, 0);
        _ = s.blanks.fetchAdd(1, .acq_rel);
        return @ptrCast(list);
    }
    fn scatterFn(ptr: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, in: []const u8) anyerror!void {
        const s: *FakeSnaps = @ptrCast(@alignCast(ptr));
        const list: *std.ArrayList(u32) = @ptrCast(@alignCast(saved));
        var tmp = try s.fake.gpa.alloc(u8, 8 + list.items.len * @sizeOf(u32));
        defer s.fake.gpa.free(tmp);
        var o: usize = 0;
        for (ranges) |r| {
            const len: usize = @intCast(r.len);
            @memcpy(tmp[@intCast(r.off)..][0..len], in[o..][0..len]);
            o += len;
        }
        try checkHdr(tmp[0..8]);
        @memcpy(std.mem.sliceAsBytes(list.items), tmp[8..]);
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 0;
    }
    fn save(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const s: *FakeSnaps = @ptrCast(@alignCast(ptr));
        _ = s.saves.fetchAdd(1, .acq_rel);
        return s.fake.save(@ptrCast(@alignCast(owner.?)), at);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
    fn drop(ptr: *anyopaque, saved: pc.Saved) void {
        const s: *FakeSnaps = @ptrCast(@alignCast(ptr));
        _ = s.drops.fetchAdd(1, .acq_rel);
        s.fake.drop(saved);
    }
};

const HostSink = struct {
    gpa: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: u32 = 0,
    emitted: std.ArrayList(u32) = .empty,
    pulled_prefix: u32 = 0,
    remote_prefix: u32 = 0,
    reason: ?api.Reason = null,
    fn deinit(s: *HostSink) void {
        s.emitted.deinit(s.gpa);
    }
    fn onEvent(ctx: *anyopaque, _: api.Id, ev: *const api.Event) void {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        s.mutex.lockUncancelable(testing.io);
        defer s.mutex.unlock(testing.io);
        switch (ev.*) {
            .tokens => |toks| s.emitted.appendSlice(s.gpa, toks) catch {},
            .finished => |f| {
                s.reason = f.reason;
                s.pulled_prefix = f.stats.pulled_prefix;
                s.remote_prefix = f.stats.remote_prefix;
                s.done += 1;
                s.cond.broadcast(testing.io);
            },
            else => {},
        }
    }
    fn waitFor(s: *HostSink, want: u32) void {
        s.mutex.lockUncancelable(testing.io);
        while (s.done < want) s.cond.waitUncancelable(testing.io, &s.mutex);
        s.mutex.unlock(testing.io);
    }
};

test "peer shadow prefill: PeerShadowOwner pairs two live LaneHosts with scheduler arbitration and 0ms handoff" {
    var cfg0 = try lanes.Config.init(testing.allocator, .{}, 1, 0);
    defer cfg0.deinit(testing.allocator);
    var fake0: lanes.fake.Fake = .{ .gpa = testing.allocator };
    defer fake0.deinit();
    var clock0: lanes.fake.FixedClock = .{};
    var core0 = lanes.Engine.init(testing.allocator, &cfg0, fake0.backend(), clock0.clock());
    defer core0.deinit();
    var host0 = api.LaneHost.init(testing.allocator, testing.io, &core0, .{ .lanes = 1 });

    // Peer GPU 1 runs its own live LaneHost whose unlock publishes drive PeerLoad + notifyPeerForeground.
    const PeerHook = struct {
        entered: std.atomic.Value(bool) = .init(false),
        release: std.atomic.Value(bool) = .init(false),
        active: std.atomic.Value(bool) = .init(false),
        fn chunk(ctx: *anyopaque, _: *lanes.Stream, _: usize) void {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            if (!h.active.load(.acquire)) return;
            h.entered.store(true, .release);
            while (!h.release.load(.acquire)) std.Thread.yield() catch {};
        }
    };
    var peer_hook: PeerHook = .{};
    var cfg1 = try lanes.Config.init(testing.allocator, .{}, 1, 0);
    defer cfg1.deinit(testing.allocator);
    var fake1: lanes.fake.Fake = .{ .gpa = testing.allocator, .prefill_hook = PeerHook.chunk, .prefill_hook_ctx = &peer_hook };
    defer fake1.deinit();
    var clock1: lanes.fake.FixedClock = .{};
    var core1 = lanes.Engine.init(testing.allocator, &cfg1, fake1.backend(), clock1.clock());
    defer core1.deinit();
    var host1 = api.LaneHost.init(testing.allocator, testing.io, &core1, .{ .lanes = 1 });
    var bind_calls: std.atomic.Value(u32) = .init(0);
    const Binder = struct {
        fn run(ctx: *anyopaque) anyerror!void {
            _ = @as(*std.atomic.Value(u32), @ptrCast(@alignCast(ctx))).fetchAdd(1, .acq_rel);
        }
    };
    host1.on_thread = .{ .ctx = &bind_calls, .run = Binder.run };
    var primary_snaps: FakeSnaps = .{ .fake = &fake0 };
    var peer_snaps: FakeSnaps = .{ .fake = &fake1 };
    var nonportable_snaps: FakeSnaps = .{ .fake = &fake1, .portable = false };

    // Finding 4: unpaired Work scope holds only backend/sentinel (zero peer atomics).
    comptime {
        const fields = @typeInfo(@import("lane_activity.zig").Work).@"struct".field_names;
        std.debug.assert(fields.len == 2);
    }

    // Compatibility, portability, confidential-policy, and self-pair validation.
    try testing.expectError(error.SameHost, owner_mod.PeerShadowOwner.attachPair(testing.allocator, testing.io, &host0, &host0, peer_snaps.snapshots(), .{}));
    try testing.expectError(error.SnapshotIncompatible, owner_mod.PeerShadowOwner.attachPair(testing.allocator, testing.io, &host0, &host1, peer_snaps.snapshots(), .{ .primary_compat_id = 1, .peer_compat_id = 2 }));
    try testing.expectError(error.SnapshotNotPortable, owner_mod.PeerShadowOwner.attachPair(testing.allocator, testing.io, &host0, &host1, peer_snaps.snapshots(), .{ .primary_compat_id = 7, .peer_compat_id = 7 }));

    var primary_store = pc.Store.init(testing.allocator, primary_snaps.snapshots(), .{}, 1024 * 1024);
    defer primary_store.deinit();
    host0.cache = &primary_store;
    try testing.expectError(error.SnapshotNotPortable, owner_mod.PeerShadowOwner.attachPair(testing.allocator, testing.io, &host0, &host1, nonportable_snaps.snapshots(), .{ .primary_compat_id = 7, .peer_compat_id = 7 }));

    primary_store.confidential_keep = true;
    try testing.expectError(error.UnsupportedPeerPolicy, owner_mod.PeerShadowOwner.attachPair(testing.allocator, testing.io, &host0, &host1, peer_snaps.snapshots(), .{ .primary_compat_id = 7, .peer_compat_id = 7 }));
    primary_store.confidential_keep = false;

    const owner = try owner_mod.PeerShadowOwner.attachPair(testing.allocator, testing.io, &host0, &host1, peer_snaps.snapshots(), .{
        .cfg = .{ .chunk_grid = 32 },
        .primary_compat_id = 7,
        .peer_compat_id = 7,
    });
    var owner_closed = false;
    defer if (!owner_closed) owner.close();

    try host1.start();
    var h1_stopped = false;
    defer if (!h1_stopped) host1.stop();
    try host0.start();
    var h0_stopped = false;
    defer if (!h0_stopped) host0.stop();

    // Turn 1 on GPU 0 followed IMMEDIATELY by Turn 2 with NO manual rt.drain() call.
    const t1_prompt = try makeSeq(testing.allocator, 40, 1);
    defer testing.allocator.free(t1_prompt);
    var s1: HostSink = .{ .gpa = testing.allocator };
    defer s1.deinit();
    const t1_req: api.Request = .{ .prompt = t1_prompt, .max_tokens = 74, .history_len = 32, .think_budget = 4, .think_close = &.{88}, .think_end = 88 };
    try host0.engine().submit(1, &t1_req, .{ .ctx = &s1, .event = HostSink.onEvent });
    s1.waitFor(1);

    const t2_prompt = try testing.allocator.alloc(u32, 104);
    defer testing.allocator.free(t2_prompt);
    @memcpy(t2_prompt[0..32], t1_prompt[0..32]);
    @memcpy(t2_prompt[32..96], s1.emitted.items[4..68]);
    @memset(t2_prompt[96..], 15);
    var s2: HostSink = .{ .gpa = testing.allocator };
    defer s2.deinit();
    const t2_req: api.Request = .{ .prompt = t2_prompt, .max_tokens = 4 };
    try host0.engine().submit(2, &t2_req, .{ .ctx = &s2, .event = HostSink.onEvent });
    s2.waitFor(1);
    try testing.expect(s2.pulled_prefix == 96 and s2.remote_prefix == 96 and bind_calls.load(.acquire) >= 3);
    try testing.expect(peer_snaps.gathers.load(.acquire) >= 1 and primary_snaps.blanks.load(.acquire) == 1);

    // Privacy: salted and untaught requests bypass shadow tracking and never claim unsalted branches.
    const saves_before_priv = peer_snaps.saves.load(.acquire);
    var s_salted: HostSink = .{ .gpa = testing.allocator };
    defer s_salted.deinit();
    const t1_salted: api.Request = .{ .prompt = t1_prompt, .max_tokens = 74, .history_len = 32, .think_budget = 4, .think_close = &.{88}, .think_end = 88, .salted = true, .cache_salt = 42 };
    try host0.engine().submit(20, &t1_salted, .{ .ctx = &s_salted, .event = HostSink.onEvent });
    s_salted.waitFor(1);
    var s_untaught: HostSink = .{ .gpa = testing.allocator };
    defer s_untaught.deinit();
    const t1_untaught: api.Request = .{ .prompt = t1_prompt, .max_tokens = 74, .history_len = 32, .think_budget = 4, .think_close = &.{88}, .think_end = 88, .untaught = true };
    try host0.engine().submit(21, &t1_untaught, .{ .ctx = &s_untaught, .event = HostSink.onEvent });
    s_untaught.waitFor(1);
    owner.runtime.?.drain();
    try testing.expectEqual(saves_before_priv, peer_snaps.saves.load(.acquire));

    // Unsalted branch published on Turn 1 must NOT be claimed by salted or untaught Turn 2.
    var s1b: HostSink = .{ .gpa = testing.allocator };
    defer s1b.deinit();
    try host0.engine().submit(22, &t1_req, .{ .ctx = &s1b, .event = HostSink.onEvent });
    s1b.waitFor(1);
    var s2_salted: HostSink = .{ .gpa = testing.allocator };
    defer s2_salted.deinit();
    const t2_salted: api.Request = .{ .prompt = t2_prompt, .max_tokens = 2, .salted = true, .cache_salt = 42 };
    try host0.engine().submit(23, &t2_salted, .{ .ctx = &s2_salted, .event = HostSink.onEvent });
    s2_salted.waitFor(1);
    try testing.expectEqual(@as(u32, 0), s2_salted.pulled_prefix);
    var s2_untaught: HostSink = .{ .gpa = testing.allocator };
    defer s2_untaught.deinit();
    const t2_untaught: api.Request = .{ .prompt = t2_prompt, .max_tokens = 2, .untaught = true };
    try host0.engine().submit(24, &t2_untaught, .{ .ctx = &s2_untaught, .event = HostSink.onEvent });
    s2_untaught.waitFor(1);
    try testing.expectEqual(@as(u32, 0), s2_untaught.pulled_prefix);

    // Foreground arrival on peer GPU 1 updates PeerLoad and preempts runtime automatically via lane_host_load.
    peer_hook.active.store(true, .release);
    var sp: HostSink = .{ .gpa = testing.allocator };
    defer sp.deinit();
    const peer_req: api.Request = .{ .prompt = t1_prompt[0..16], .max_tokens = 2 };
    try host1.engine().submit(3, &peer_req, .{ .ctx = &sp, .event = HostSink.onEvent });
    while (!peer_hook.entered.load(.acquire)) std.Thread.yield() catch {};
    try testing.expect(!owner.load.isIdle() and owner.runtime.?.peer_preempt.load(.acquire));
    peer_hook.release.store(true, .release);
    sp.waitFor(1);
    while (!owner.load.isIdle()) std.Thread.yield() catch {};
    try testing.expect(!owner.runtime.?.peer_preempt.load(.acquire));

    // Deterministic teardown order: stop primary, close owner before peer backend/snapshots end, stop peer.
    host0.stop();
    h0_stopped = true;
    owner.close();
    owner_closed = true;
    host1.stop();
    h1_stopped = true;
    try testing.expectEqual(peer_snaps.saves.load(.acquire), peer_snaps.drops.load(.acquire));
}

test "peer shadow prefill: restore waiter + engine Myelin wake cannot overlap held shadow callback" {
    const ShadowHold = struct {
        active: std.atomic.Value(bool) = .init(true),
        entered: std.atomic.Value(bool) = .init(false),
        release: std.atomic.Value(bool) = .init(false),
        in_callback: std.atomic.Value(bool) = .init(false),

        fn hook(ctx: *anyopaque, _: *lanes.Stream, _: usize) void {
            const h: *@This() = @ptrCast(@alignCast(ctx));
            if (!h.active.load(.acquire)) return;
            h.in_callback.store(true, .release);
            h.entered.store(true, .release);
            while (!h.release.load(.acquire)) std.Thread.yield() catch {};
            h.in_callback.store(false, .release);
        }
    };

    const RestoreProbe = struct {
        shadow_in_cb: *std.atomic.Value(bool),
        armed: std.atomic.Value(bool) = .init(false),
        in_restore: std.atomic.Value(bool) = .init(false),
        calls: std.atomic.Value(u32) = .init(0),
        overlap_with_shadow: std.atomic.Value(u32) = .init(0),

        fn restore(ctx: *anyopaque) anyerror!void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            if (!p.armed.load(.acquire)) return;
            p.in_restore.store(true, .release);
            defer p.in_restore.store(false, .release);
            if (p.shadow_in_cb.load(.acquire)) _ = p.overlap_with_shadow.fetchAdd(1, .acq_rel);
            _ = p.calls.fetchAdd(1, .acq_rel);
            return error.RestoreFailed;
        }
        fn idle(_: *anyopaque) void {}
    };

    const MyelinProbe = struct {
        ready: std.atomic.Value(bool) = .init(false),
        shadow_in_cb: *std.atomic.Value(bool),
        restore_in_cb: *std.atomic.Value(bool),
        steps: std.atomic.Value(u32) = .init(0),
        overlap_with_shadow: std.atomic.Value(u32) = .init(0),
        overlap_with_restore: std.atomic.Value(u32) = .init(0),

        fn hasWork(ctx: *anyopaque) bool {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            return p.ready.load(.acquire) and p.steps.load(.acquire) == 0;
        }
        fn step(ctx: *anyopaque, _: ?*anyopaque, _: *const fn (?*anyopaque) bool) bool {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            if (p.shadow_in_cb.load(.acquire)) _ = p.overlap_with_shadow.fetchAdd(1, .acq_rel);
            if (p.restore_in_cb.load(.acquire)) _ = p.overlap_with_restore.fetchAdd(1, .acq_rel);
            _ = p.steps.fetchAdd(1, .acq_rel);
            return false;
        }
    };

    var shadow_hold: ShadowHold = .{};
    var restore_probe: RestoreProbe = .{ .shadow_in_cb = &shadow_hold.in_callback };
    var myelin_probe: MyelinProbe = .{
        .shadow_in_cb = &shadow_hold.in_callback,
        .restore_in_cb = &restore_probe.in_restore,
    };

    var cfg = try lanes.Config.init(testing.allocator, .{}, 2, 0);
    defer cfg.deinit(testing.allocator);
    var fake0: lanes.fake.Fake = .{ .gpa = testing.allocator, .pattern = &.{ 11, 12, 13, 14 } };
    defer fake0.deinit();
    var fake1: lanes.fake.Fake = .{
        .gpa = testing.allocator,
        .prefill_hook = ShadowHold.hook,
        .prefill_hook_ctx = &shadow_hold,
    };
    defer fake1.deinit();
    var clk0: lanes.fake.FixedClock = .{};
    var clk1: lanes.fake.FixedClock = .{};
    var core0 = lanes.Engine.init(testing.allocator, &cfg, fake0.backend(), clk0.clock());
    defer core0.deinit();
    var core1 = lanes.Engine.init(testing.allocator, &cfg, fake1.backend(), clk1.clock());
    defer core1.deinit();

    var primary_snaps: FakeSnaps = .{ .fake = &fake0 };
    var peer_snaps: FakeSnaps = .{ .fake = &fake1 };
    var store0 = pc.Store.init(testing.allocator, primary_snaps.snapshots(), .{}, 1024 * 1024);
    defer store0.deinit();
    var store1 = pc.Store.init(testing.allocator, peer_snaps.snapshots(), .{}, 1024 * 1024);
    defer store1.deinit();

    var host0 = api.LaneHost.init(testing.allocator, testing.io, &core0, .{ .lanes = 2, .prompt_cache = true });
    host0.cache = &store0;
    var host1 = api.LaneHost.init(testing.allocator, testing.io, &core1, .{ .lanes = 2, .prompt_cache = true });
    host1.cache = &store1;
    host1.weight_release = .{ .ctx = &restore_probe, .restore = RestoreProbe.restore, .idle = RestoreProbe.idle };
    host1.myelin = .{
        .api = .{ .ctx = &myelin_probe, .vtable = undefined },
        .has_work = MyelinProbe.hasWork,
        .step = MyelinProbe.step,
    };

    try host0.start();
    var h0_stopped = false;
    defer if (!h0_stopped) host0.stop();
    try host1.start();
    var h1_stopped = false;
    defer if (!h1_stopped) host1.stop();

    const owner = try owner_mod.PeerShadowOwner.attachPair(testing.allocator, testing.io, &host0, &host1, peer_snaps.snapshots(), .{
        .cfg = .{ .chunk_grid = 32 },
        .primary_compat_id = 0x9999,
        .peer_compat_id = 0x9999,
    });
    var owner_closed = false;
    defer if (!owner_closed) owner.close();
    defer shadow_hold.release.store(true, .release);

    const t1_prompt = try makeSeq(testing.allocator, 40, 100);
    defer testing.allocator.free(t1_prompt);
    var s1: HostSink = .{ .gpa = testing.allocator };
    defer s1.deinit();
    const t1_req: api.Request = .{ .prompt = t1_prompt, .max_tokens = 42, .history_len = 32, .think_budget = 4, .think_close = &.{88}, .think_end = 88 };
    try host0.engine().submit(1, &t1_req, .{ .ctx = &s1, .event = HostSink.onEvent });
    while (!shadow_hold.entered.load(.acquire)) std.Thread.yield() catch {};
    restore_probe.armed.store(true, .release);

    const Submitter = struct {
        host: *api.LaneHost,
        req: *const api.Request,
        sink: *HostSink,
        got_busy: std.atomic.Value(bool) = .init(false),

        fn run(st: *@This()) void {
            st.host.engine().submit(99, st.req, .{ .ctx = st.sink, .event = HostSink.onEvent }) catch |err| {
                if (err == error.Busy) st.got_busy.store(true, .release);
            };
        }
    };
    var peer_sink: HostSink = .{ .gpa = testing.allocator };
    defer peer_sink.deinit();
    const fg_req: api.Request = .{ .prompt = t1_prompt[0..8], .max_tokens = 1 };
    var sub: Submitter = .{ .host = &host1, .req = &fg_req, .sink = &peer_sink };
    const sub_thread = try std.Thread.spawn(.{}, Submitter.run, .{&sub});
    var joined = false;
    defer if (!joined) {
        shadow_hold.release.store(true, .release);
        sub_thread.join();
    };

    // Wait until off-thread submitter enters beginPeerRestoreLocked and clears peer_engine_idle.
    while (true) {
        host1.mutex.lockUncancelable(testing.io);
        const waiting = host1.handoff.peer_restore_waiting > 0 and !host1.handoff.peer_engine_idle;
        host1.mutex.unlock(testing.io);
        if (waiting) break;
        std.Thread.yield() catch {};
    }

    // Wake peer engine with Myelin maintenance ready while shadow callback is STILL held.
    myelin_probe.ready.store(true, .release);
    @import("lane_host_myelin.zig").wake(&host1);
    try std.Io.sleep(testing.io, .fromMilliseconds(20), .awake);
    @import("lane_host_myelin.zig").wake(&host1);
    try std.Io.sleep(testing.io, .fromMilliseconds(20), .awake);

    // Neither Myelin maintenance nor WeightRelease.restore may enter while shadow callback owns GPU.
    try testing.expectEqual(@as(u32, 0), myelin_probe.steps.load(.acquire));
    try testing.expectEqual(@as(u32, 0), restore_probe.calls.load(.acquire));

    // Release the held shadow callback: restore runs after exit, then Myelin maintenance proceeds.
    shadow_hold.active.store(false, .release);
    shadow_hold.release.store(true, .release);
    sub_thread.join();
    joined = true;
    try testing.expect(sub.got_busy.load(.acquire));
    s1.waitFor(1);

    const deadline = std.Io.Clock.awake.now(testing.io).toNanoseconds() + 3 * std.time.ns_per_s;
    while (myelin_probe.steps.load(.acquire) == 0) {
        if (std.Io.Clock.awake.now(testing.io).toNanoseconds() > deadline) return error.MyelinNeverRan;
        try std.Io.sleep(testing.io, .fromMilliseconds(1), .awake);
    }
    try testing.expectEqual(@as(u32, 1), restore_probe.calls.load(.acquire));
    try testing.expectEqual(@as(u32, 0), restore_probe.overlap_with_shadow.load(.acquire));
    try testing.expectEqual(@as(u32, 0), myelin_probe.overlap_with_shadow.load(.acquire));
    try testing.expectEqual(@as(u32, 0), myelin_probe.overlap_with_restore.load(.acquire));

    host0.stop();
    h0_stopped = true;
    owner.close();
    owner_closed = true;
    host1.stop();
    h1_stopped = true;
}
