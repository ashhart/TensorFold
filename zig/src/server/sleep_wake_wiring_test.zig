//! Live integration tests verifying model_sleep_wake wired into idle_unload.Manager and request_gate.
const std = @import("std");
const api = @import("engine_api");
const idle = @import("idle_unload.zig");
const msw = @import("model_sleep_wake.zig");
const sleep_bridge = @import("sleep_wake_bridge.zig");
const request_gate = @import("request_gate.zig");
const http_conn = @import("http_conn.zig");
const Harness = @import("idle_unload_test.zig").Harness;
const t = std.testing;

fn waitParked(man: *idle.Manager, max_ms: u32) bool {
    var elapsed: u32 = 0;
    while (elapsed < max_ms) : (elapsed += 10) {
        if (man.isParked()) return idle.parkedSettled(man);
        std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
    }
    return man.isParked() and idle.parkedSettled(man);
}

test "sleep/wake wiring: idle park and wakeReload drive SleepWakeMachine health and automatic spill hooks" {
    var h: Harness = .{};
    try h.setup(1);
    defer h.deinit();
    const man = h.man.?;
    const srv = h.srv.?;

    const gib: u64 = 1 << 30;
    const key: msw.SpillKey = .{
        .slot_hash = msw.hashBytes("auto-hook-slot"),
        .binding = .{
            .weight_revision_hash = msw.hashBytes("rev-auto"),
            .kv_layout_hash = msw.hashBytes("layout-auto"),
            .loop_gear_tag = msw.hashTag("gear-auto"),
        },
    };
    const HookState = struct {
        captured: std.atomic.Value(u32) = .init(0),
        restored_ok: std.atomic.Value(u32) = .init(0),
        fn capture(ctx: *anyopaque, alloc: std.mem.Allocator) std.mem.Allocator.Error!?[]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.captured.fetchAdd(1, .acq_rel);
            return try alloc.dupe(u8, "auto-park-prefix-frame");
        }
        fn onRestore(ctx: *anyopaque, outcome: *const sleep_bridge.OwnedVerifyOutcome) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            switch (outcome.*) {
                .hit => |bytes| if (std.mem.eql(u8, bytes, "auto-park-prefix-frame")) {
                    _ = self.restored_ok.fetchAdd(1, .acq_rel);
                },
                .miss => {},
            }
        }
    };
    var hook_state: HookState = .{};
    man.lifecycle.lockedAttachSpillGuard(&man.mutex, man.io, man.gpa, .{ .enabled = true, .min_free_headroom_bytes = 4 * gib }, .{ .fs_kind = .ext4, .media = .nvme, .free_bytes = 64 * gib });
    man.lifecycle.lockedSetSpillHook(&man.mutex, man.io, .{
        .ctx = &hook_state,
        .key = key,
        .capture = HookState.capture,
        .on_restore = HookState.onRestore,
    });

    const h0 = man.lifecycleHealth();
    try t.expectEqual(msw.LifecycleState.resident, h0.state);
    try t.expect(h0.live and h0.ready_for_inference and h0.accepts_requests and h0.healthy_invariant_ok);

    man.begin();
    try t.expectEqual(@as(u32, 1), man.lifecycleHealth().active_requests);
    man.end();
    try t.expectEqual(@as(u32, 0), man.lifecycleHealth().active_requests);

    // Wait for the live idle timer to run onParkSpill and park the engine.
    try t.expect(waitParked(man, 5_000));
    try t.expectEqual(@as(u32, 1), hook_state.captured.load(.acquire));
    const h1 = man.lifecycleHealth();
    try t.expectEqual(msw.LifecycleState.sleeping_disk, h1.state);
    try t.expect(h1.live and !h1.ready_for_inference and h1.accepts_requests and h1.healthy_invariant_ok);

    var reply: std.heap.ArenaAllocator = .init(t.allocator);
    defer reply.deinit();
    man.begin();
    defer man.end();
    try t.expectEqualStrings("", try idle.wakeReload(man, srv, reply.allocator()));
    try t.expectEqual(@as(u32, 1), hook_state.restored_ok.load(.acquire));
    const h2 = man.lifecycleHealth();
    try t.expectEqual(msw.LifecycleState.resident, h2.state);
    try t.expect(h2.ready_for_inference and h2.healthy_invariant_ok);
    try t.expectEqual(@as(u32, 1), h2.active_requests);
}

test "sleep/wake wiring: live request_gate.enterConn client disconnect triggers automatic wake rollback" {
    var h: Harness = .{};
    try h.setup(1);
    defer h.deinit();
    const man = h.man.?;
    const srv = h.srv.?;

    try t.expect(waitParked(man, 5_000));
    man.lifecycle.lockedSetDisconnectPolicy(&man.mutex, man.io, .rollback_to_sleep);
    h.gate_open.store(true, .release);

    const PeerFlag = struct {
        gone: std.atomic.Value(bool) = .init(false),
        fn check(ctx: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.gone.load(.acquire);
        }
    };
    var peer_flag: PeerFlag = .{};
    var conn = try http_conn.Conn.init(t.allocator, -1, "127.0.0.1");
    defer conn.deinit();
    conn.gone_hook = .{ .ctx = &peer_flag, .call = PeerFlag.check };

    const GateRunner = struct {
        srv: *@import("server.zig").Server,
        conn: *http_conn.Conn,
        arena: std.heap.ArenaAllocator = .init(t.allocator),
        refusal_problem: []const u8 = "",

        fn run(self: *@This()) void {
            var entered = request_gate.enterConn(self.srv, self.conn, self.arena.allocator(), null, .chat_completions, .{ .text = true, .embedding = false, .rerank = false, .systemone = false });
            defer entered.held.release();
            if (entered.refusal) |ref| switch (ref) {
                .waiting => |w| self.refusal_problem = w.problem,
                else => self.refusal_problem = "other",
            };
        }
    };
    var runner: GateRunner = .{ .srv = srv, .conn = &conn };
    defer runner.arena.deinit();

    const th = try std.Thread.spawn(.{}, GateRunner.run, .{&runner});
    h.open_entered.waitUncancelable(t.io);

    // Flip live Conn.peerGone mid-wake without manually calling any bridge disconnect helper.
    peer_flag.gone.store(true, .release);
    h.open_release.set(t.io);
    th.join();

    try t.expect(std.mem.indexOf(u8, runner.refusal_problem, "rolled back") != null);
    try t.expect(man.isParked());
    try t.expectEqual(msw.LifecycleState.sleeping_host, man.lifecycleHealth().state);
    try t.expectEqual(@as(u64, 1), man.lifecycleStats().wakes_rolled_back);
    try t.expectEqual(@as(u32, 1), h.candidate_closes.load(.acquire));
}

test "sleep/wake wiring: overlapping second wake blocks until rollback close finishes and keeps generation isolated" {
    var h: Harness = .{};
    try h.setup(1);
    defer h.deinit();
    const man = h.man.?;
    const srv = h.srv.?;

    try t.expect(waitParked(man, 5_000));
    man.lifecycle.lockedSetDisconnectPolicy(&man.mutex, man.io, .rollback_to_sleep);

    // Wrap reopen so candidate close blocks on close_entered/close_release while wake 2 arrives.
    const RollbackGate = struct {
        inner: idle.Reopen,
        open_entered: std.Io.Event = .unset,
        open_release: std.Io.Event = .unset,
        close_entered: std.Io.Event = .unset,
        close_release: std.Io.Event = .unset,
        active_candidates: std.atomic.Value(u32) = .init(0),
        overlap_detected: std.atomic.Value(bool) = .init(false),
        open_calls: std.atomic.Value(u32) = .init(0),

        const Self = @This();
        const CandWrap = struct {
            gate: *Self,
            inner_close: *const fn (*anyopaque) void,
            inner_ctx: *anyopaque,
            gpa: std.mem.Allocator,
            fn closeFn(ctx: *anyopaque) void {
                const w: *CandWrap = @ptrCast(@alignCast(ctx));
                const g = w.gate;
                g.close_entered.set(t.io);
                g.close_release.waitUncancelable(t.io);
                w.inner_close(w.inner_ctx);
                _ = g.active_candidates.fetchSub(1, .acq_rel);
                w.gpa.destroy(w);
            }
        };

        fn openFn(ctx: *anyopaque, a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, dir: []const u8, mt: []const u8, args: @import("cli.zig").Args, prob: *[]const u8) anyerror!?api.Opened {
            const g: *@This() = @ptrCast(@alignCast(ctx));
            const n = g.open_calls.fetchAdd(1, .acq_rel) + 1;
            const live = g.active_candidates.fetchAdd(1, .acq_rel);
            if (live > 0) g.overlap_detected.store(true, .release);
            if (n == 1) {
                g.open_entered.set(io);
                g.open_release.waitUncancelable(io);
            }
            const opened = (try g.inner.open(g.inner.ctx, a, gpa, io, dir, mt, args, prob)) orelse {
                _ = g.active_candidates.fetchSub(1, .acq_rel);
                return null;
            };
            if (n == 1) {
                const w = try gpa.create(CandWrap);
                w.* = .{ .gate = g, .inner_close = opened.close, .inner_ctx = opened.ctx, .gpa = gpa };
                return .{ .engine = opened.engine, .close = CandWrap.closeFn, .ctx = w };
            }
            return opened;
        }
        fn closeHeld(ctx: *anyopaque) void {
            const g: *@This() = @ptrCast(@alignCast(ctx));
            g.inner.close_held(g.inner.ctx);
        }
        fn replaceFn(ctx: *anyopaque, opened: api.Opened, scratch: *std.heap.ArenaAllocator) void {
            const g: *@This() = @ptrCast(@alignCast(ctx));
            g.inner.replace(g.inner.ctx, opened, scratch);
        }
    };
    var gate: RollbackGate = .{ .inner = man.re };
    man.mutex.lockUncancelable(man.io);
    man.re = .{ .ctx = &gate, .open = RollbackGate.openFn, .close_held = RollbackGate.closeHeld, .replace = RollbackGate.replaceFn };
    man.mutex.unlock(man.io);

    const DisconnectFlag = struct {
        gone: std.atomic.Value(bool) = .init(false),
        fn check(ctx: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.gone.load(.acquire);
        }
    };
    var disc: DisconnectFlag = .{};

    const Worker = struct {
        man: *idle.Manager,
        srv: *@import("server.zig").Server,
        cancel: ?idle.WakeCancel = null,
        problem: []const u8 = "",
        arena: std.heap.ArenaAllocator = .init(t.allocator),
        fn run(self: *@This()) void {
            self.problem = idle.wakeReloadWithCancel(self.man, self.srv, self.arena.allocator(), self.cancel) catch "oom";
        }
    };
    var w1: Worker = .{ .man = man, .srv = srv, .cancel = .{ .ctx = &disc, .gone = DisconnectFlag.check } };
    defer w1.arena.deinit();
    var w2: Worker = .{ .man = man, .srv = srv };
    defer w2.arena.deinit();

    const t1 = try std.Thread.spawn(.{}, Worker.run, .{&w1});
    gate.open_entered.waitUncancelable(t.io);
    disc.gone.store(true, .release);
    gate.open_release.set(t.io);
    gate.close_entered.waitUncancelable(t.io);

    // Wake 1 is inside .rolling_back closing its rejected candidate; launch wake 2 concurrently.
    const t2 = try std.Thread.spawn(.{}, Worker.run, .{&w2});
    std.Io.sleep(t.io, .fromMilliseconds(40), .awake) catch {};
    // Wake 2 MUST still be blocked until candidate 1 finishes closing (no overlapping open!).
    try t.expectEqual(@as(u32, 1), gate.open_calls.load(.acquire));

    gate.close_release.set(t.io);
    t1.join();
    t2.join();

    try t.expect(!gate.overlap_detected.load(.acquire));
    try t.expect(std.mem.indexOf(u8, w1.problem, "rolled back") != null);
    try t.expectEqualStrings("", w2.problem);
    try t.expectEqual(msw.LifecycleState.resident, man.lifecycleHealth().state);
    try t.expect(man.lifecycleHealth().healthy_invariant_ok);
}

test "sleep/wake wiring: concurrent restorePrefix owns payload across slot replacement, quarantine, and guard swap" {
    var h: Harness = .{};
    try h.setup(60);
    defer h.deinit();
    const man = h.man.?;

    const gib: u64 = 1 << 30;
    const target: msw.SpillTarget = .{ .fs_kind = .ext4, .media = .nvme, .free_bytes = 64 * gib };
    const policy: msw.SpillPolicy = .{ .enabled = true, .min_free_headroom_bytes = 4 * gib };
    const key: msw.SpillKey = .{
        .slot_hash = msw.hashBytes("race-slot"),
        .binding = .{
            .weight_revision_hash = msw.hashBytes("rev-1"),
            .kv_layout_hash = msw.hashBytes("kv-1"),
            .loop_gear_tag = msw.hashTag("gear-1"),
        },
    };
    var stale_key = key;
    stale_key.binding.weight_revision_hash = msw.hashBytes("rev-stale");
    const payload_a = "owned-payload-alpha-0123456789abcdef";
    const payload_b = "owned-payload-bravo-fedcba9876543210";

    man.lifecycle.lockedAttachSpillGuard(&man.mutex, man.io, man.gpa, policy, target);
    _ = try man.lifecycle.lockedSpillPrefix(&man.mutex, man.io, key, payload_a, .explicit_sleep);

    const Mutator = struct {
        man: *idle.Manager,
        stop: std.atomic.Value(bool) = .init(false),
        key: msw.SpillKey,
        stale: msw.SpillKey,
        policy: msw.SpillPolicy,
        target: msw.SpillTarget,
        fn run(self: *@This()) void {
            var i: usize = 0;
            while (!self.stop.load(.acquire)) : (i += 1) {
                const body = if (i % 2 == 0) payload_a else payload_b;
                _ = self.man.lifecycle.lockedSpillPrefix(&self.man.mutex, self.man.io, self.key, body, .explicit_sleep) catch {};
                if (i % 7 == 0) {
                    var stale_res = self.man.lifecycle.lockedRestorePrefix(&self.man.mutex, self.man.io, t.allocator, self.stale) catch continue;
                    stale_res.deinit(t.allocator);
                }
                if (i % 19 == 0) {
                    self.man.lifecycle.lockedAttachSpillGuard(&self.man.mutex, self.man.io, self.man.gpa, self.policy, self.target);
                    _ = self.man.lifecycle.lockedSpillPrefix(&self.man.mutex, self.man.io, self.key, payload_a, .explicit_sleep) catch {};
                }
            }
        }
    };
    var mut: Mutator = .{ .man = man, .key = key, .stale = stale_key, .policy = policy, .target = target };
    const th = try std.Thread.spawn(.{}, Mutator.run, .{&mut});
    defer {
        mut.stop.store(true, .release);
        th.join();
    }

    var hits: usize = 0;
    for (0..250) |_| {
        var got = try man.lifecycle.lockedRestorePrefix(&man.mutex, man.io, t.allocator, key);
        defer got.deinit(t.allocator);
        switch (got) {
            .hit => |bytes| {
                // Verify owned payload remains valid and uncorrupted well after mutex unlock.
                const ok = std.mem.eql(u8, bytes, payload_a) or std.mem.eql(u8, bytes, payload_b);
                try t.expect(ok);
                hits += 1;
            },
            .miss => {},
        }
    }
    try t.expect(hits > 0);
}

test "sleep/wake wiring: SpillGuard refuses tmpfs/ramfs/HDD and quarantines torn or stale frames" {
    var h: Harness = .{};
    try h.setup(60);
    defer h.deinit();
    const man = h.man.?;

    const gib: u64 = 1 << 30;
    const key: msw.SpillKey = .{
        .slot_hash = msw.hashBytes("agent-prefix-slot-0"),
        .binding = .{
            .weight_revision_hash = msw.hashBytes("rev-v1"),
            .kv_layout_hash = msw.hashBytes("kv-bf16-gqa"),
            .loop_gear_tag = msw.hashTag("gear-steady"),
        },
    };
    const payload = "bit-exact-kv-prefix-bytes-0123456789";

    const bad_targets = [_]struct { target: msw.SpillTarget, want: msw.AdmissionDenial }{
        .{ .target = .{ .fs_kind = .tmpfs, .media = .ram_backed, .free_bytes = 64 * gib }, .want = .tmpfs_refused },
        .{ .target = .{ .fs_kind = .ramfs, .media = .unknown, .free_bytes = 64 * gib }, .want = .ramfs_refused },
        .{ .target = .{ .fs_kind = .ext4, .media = .rotational_hdd, .free_bytes = 64 * gib }, .want = .rotational_hdd_refused },
    };
    for (bad_targets) |tc| {
        man.lifecycle.lockedAttachSpillGuard(&man.mutex, man.io, man.gpa, .{ .enabled = true, .min_free_headroom_bytes = 4 * gib }, tc.target);
        const res = try man.lifecycle.lockedSpillPrefix(&man.mutex, man.io, key, payload, .explicit_sleep);
        try t.expectEqual(msw.StoreOutcome{ .denied = tc.want }, res);
    }

    man.lifecycle.lockedAttachSpillGuard(&man.mutex, man.io, man.gpa, .{ .enabled = true, .min_free_headroom_bytes = 4 * gib }, .{ .fs_kind = .ext4, .media = .nvme, .free_bytes = 64 * gib });
    try t.expect((try man.lifecycle.lockedSpillPrefix(&man.mutex, man.io, key, payload, .explicit_sleep)) == .stored);

    var ok = try man.lifecycle.lockedRestorePrefix(&man.mutex, man.io, t.allocator, key);
    defer ok.deinit(t.allocator);
    try t.expectEqualStrings(payload, ok.hit);

    var stale_key = key;
    stale_key.binding.weight_revision_hash = msw.hashBytes("rev-v2");
    var stale = try man.lifecycle.lockedRestorePrefix(&man.mutex, man.io, t.allocator, stale_key);
    defer stale.deinit(t.allocator);
    try t.expectEqual(msw.MissReason.stale_binding, stale.miss);

    try man.lifecycle.lockedPutRawSpillFrame(&man.mutex, man.io, key.slot_hash, "TFKVSPIL\x01\x00\x00\x00short");
    var torn = try man.lifecycle.lockedRestorePrefix(&man.mutex, man.io, t.allocator, key);
    defer torn.deinit(t.allocator);
    try t.expectEqual(msw.MissReason.torn_header, torn.miss);
}

test "sleep/wake wiring: production idle_unload spills and restores real server prompt_memo without test hooks" {
    var h: Harness = .{};
    try h.setup(1);
    defer h.deinit();
    const man = h.man.?;
    const srv = h.srv.?;

    // Production startServer already attached default SpillGuard with zero test-only guard/hook setup.
    try t.expect(man.lifecycle.lockedSpillStats(&man.mutex, man.io) != null);
    srv.prompt_memo = .{ .gpa = t.allocator, .enabled = true };
    defer srv.prompt_memo.deinit();
    const prompt_ids = [_]u32{ 101, 202, 303, 404 };
    const msg_starts = [_]u32{ 0, 2 };
    srv.prompt_memo.put(t.io, "agent-session-key", .{
        .ids = &prompt_ids,
        .history_len = 2,
        .rewind_len = 1,
        .user_end = 4,
        .message_starts = &msg_starts,
    });
    const before = (try srv.prompt_memo.get(t.io, t.allocator, "agent-session-key")).?;
    t.allocator.free(before.ids);
    t.allocator.free(before.message_starts);

    // Parking automatically captures srv.prompt_memo outside m.mutex, stores verified frame, and clears memo RAM.
    try t.expectEqual(idle.CloseResult.closed, idle.closeForSwitch(man, .{}));
    try t.expect((try srv.prompt_memo.get(t.io, t.allocator, "agent-session-key")) == null);
    const st1 = man.lifecycle.lockedSpillStats(&man.mutex, man.io).?;
    try t.expectEqual(@as(u64, 1), st1.stores);

    // Same-model wake automatically restores owned prompt_memo snapshot bit-for-bit.
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var problem: []const u8 = "";
    try idle.reload(man, srv, arena.allocator(), &problem);
    const restored = (try srv.prompt_memo.get(t.io, t.allocator, "agent-session-key")).?;
    defer t.allocator.free(restored.ids);
    defer t.allocator.free(restored.message_starts);
    try t.expectEqualSlices(u32, &prompt_ids, restored.ids);
    try t.expectEqualSlices(u32, &msg_starts, restored.message_starts);
    try t.expectEqual(@as(usize, 2), restored.history_len);
    try t.expectEqual(@as(usize, 1), restored.rewind_len);
    try t.expectEqual(@as(usize, 4), restored.user_end);

    // Park again and wake under a different checkpoint directory: SpillGuard must quarantine stale binding.
    try t.expectEqual(idle.CloseResult.closed, idle.closeForSwitch(man, .{}));
    try t.expect((try srv.prompt_memo.get(t.io, t.allocator, "agent-session-key")) == null);
    var outcome: idle.ReloadOutcome = .opened;
    try idle.reloadAt(man, srv, arena.allocator(), "different-model-dir", "qwen", &problem, null, &outcome);
    try t.expect((try srv.prompt_memo.get(t.io, t.allocator, "agent-session-key")) == null);
    const st2 = man.lifecycle.lockedSpillStats(&man.mutex, man.io).?;
    try t.expect(st2.quarantined_stale >= 1);
}

test "sleep/wake wiring: an unload and wake give back each memo entry's reasoning boundary and the cache's cut" {
    var h: Harness = .{};
    try h.setup(1);
    defer h.deinit();
    const man = h.man.?;
    const srv = h.srv.?;
    const snap = @import("prompt_memo_snapshot_test.zig");
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kept = try snap.fixtures(a);
    srv.prompt_memo = .{ .gpa = t.allocator, .enabled = true };
    defer srv.prompt_memo.deinit();
    for (kept) |k| srv.prompt_memo.put(t.io, k.key, k.r);
    const marks = try snap.plannedMarks(a, kept[2].r);

    // the park spills the memo and clears it; the same model's wake restores every field
    try t.expectEqual(idle.CloseResult.closed, idle.closeForSwitch(man, .{}));
    try t.expect((try srv.prompt_memo.get(t.io, t.allocator, kept[1].key)) == null);
    var problem: []const u8 = "";
    try idle.reload(man, srv, a, &problem);
    try snap.expectKept(&srv.prompt_memo, &kept);
    const got = (try srv.prompt_memo.get(t.io, a, kept[2].key)).?;
    try t.expectEqualSlices(u32, marks, try snap.plannedMarks(a, got));
}
