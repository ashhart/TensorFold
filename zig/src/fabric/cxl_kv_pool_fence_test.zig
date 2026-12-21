//! Concurrency, commit-time clock fencing, non-coherent arbiter, and slot-recovery tests for cxl_shm.
const std = @import("std");
const pool_mod = @import("cxl_kv_pool.zig");
const t = std.testing;

const SharedFabric = struct {
    lock: pool_mod.NodeLock = .{},
    mem: []u8,

    fn ops(self: *SharedFabric) pool_mod.CacheOps {
        return .{ .ctx = self, .flush_fn = onFlush, .invalidate_fn = onInvalidate, .fence_fn = onFence };
    }

    fn onFlush(ctx: ?*anyopaque, region: []u8, offset: u64, len: usize) void {
        const self: *SharedFabric = @ptrCast(@alignCast(ctx.?));
        self.lock.lock();
        defer self.lock.unlock();
        const off: usize = @intCast(offset);
        @memcpy(self.mem[off..][0..len], region[off..][0..len]);
    }

    fn onInvalidate(ctx: ?*anyopaque, region: []u8, offset: u64, len: usize) void {
        const self: *SharedFabric = @ptrCast(@alignCast(ctx.?));
        self.lock.lock();
        defer self.lock.unlock();
        const off: usize = @intCast(offset);
        @memcpy(region[off..][0..len], self.mem[off..][0..len]);
    }

    fn onFence(_: ?*anyopaque) void {}
};

fn makeKey(seed: u8) [32]u8 {
    var out: [32]u8 = undefined;
    for (&out, 0..) |*b, i| b.* = seed +% @as(u8, @truncate(i *% 13 +% 7));
    return out;
}

fn bf16Spec(key: [32]u8, vocab: [32]u8, tokens: u32) pool_mod.PublishSpec {
    return .{
        .key_hash = key,
        .vocab_fingerprint = vocab,
        .dtype = .bf16,
        .state_kind = .full_attn,
        .rope_style = .neox,
        .head_order = .canonical,
        .total_tokens = tokens,
    };
}

test "cxl_shm: non-coherent views require a fabric-wide arbiter and refuse silent in-region CAS" {
    const a = t.allocator;
    const size: usize = @intCast(try pool_mod.requiredRegionBytes(4, 1024));
    const view1 = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(view1);
    const view2 = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(view2);
    const fabric_mem = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(fabric_mem);
    @memset(fabric_mem, 0);

    var fabric: SharedFabric = .{ .mem = fabric_mem };
    // Non-coherent custom cache callbacks without a fabric-wide arbiter fail closed.
    try t.expectError(error.ArbiterRequired, pool_mod.Pool.format(view1, 4, 1, fabric.ops()));
    try t.expectError(error.ArbiterRequired, pool_mod.Pool.attach(view2, 2, fabric.ops()));
    try t.expectError(error.ArbiterRequired, pool_mod.Pool.formatWith(view1, 4, 1, .{
        .cache = fabric.ops(),
        .arbiter = pool_mod.LeaseArbiter.in_region_cas,
    }));
    try t.expectError(error.ArbiterRequired, pool_mod.Pool.formatWith(view1, 4, 1, .{
        .cache = .{ .coherent_view = false },
    }));

    var controller: pool_mod.FabricLeaseController = .{};
    var p1 = try pool_mod.Pool.formatWith(view1, 4, 1, .{
        .cache = fabric.ops(),
        .arbiter = controller.arbiter(),
    });
    var p2 = try pool_mod.Pool.attachWith(view2, 2, .{
        .cache = fabric.ops(),
        .arbiter = controller.arbiter(),
    });
    const tok = try p1.acquireLease(5 * std.time.ns_per_s);
    try t.expectEqual(@as(u64, 1), tok.lease_epoch);
    try t.expectError(error.LeaseHeld, p2.acquireLease(5 * std.time.ns_per_s));
}

test "cxl_shm: competing cross-node and same-node acquireLease grants strictly one exclusive epoch" {
    const a = t.allocator;
    const size: usize = @intCast(try pool_mod.requiredRegionBytes(4, 1024));
    const shared_buf = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(shared_buf);

    var clk = pool_mod.ManualClock.init(1_000);
    var n1 = try pool_mod.Pool.formatWith(shared_buf, 4, 1, .{ .clock = clk.clock() });
    var n2 = try pool_mod.Pool.attachWith(shared_buf, 2, .{ .clock = clk.clock() });

    const RaceCtx = struct {
        pool: *pool_mod.Pool,
        ready: *std.atomic.Value(u32),
        go: *std.atomic.Value(u32),
        won: bool = false,
        epoch: u64 = 0,
        err: ?pool_mod.PoolError = null,
        fn run(self: *@This()) void {
            _ = self.ready.fetchAdd(1, .acq_rel);
            while (self.go.load(.acquire) == 0) std.atomic.spinLoopHint();
            if (self.pool.acquireLease(500)) |tok| {
                self.won = true;
                self.epoch = tok.lease_epoch;
            } else |e| {
                self.err = e;
            }
        }
    };

    var round: u64 = 1;
    while (round <= 24) : (round += 1) {
        clk.set(round * 1_000);
        var ready: std.atomic.Value(u32) = .init(0);
        var go: std.atomic.Value(u32) = .init(0);
        var c1: RaceCtx = .{ .pool = &n1, .ready = &ready, .go = &go };
        var c2: RaceCtx = .{ .pool = &n2, .ready = &ready, .go = &go };
        const t1 = try std.Thread.spawn(.{}, RaceCtx.run, .{&c1});
        const t2 = try std.Thread.spawn(.{}, RaceCtx.run, .{&c2});
        while (ready.load(.acquire) < 2) std.atomic.spinLoopHint();
        go.store(1, .release);
        t1.join();
        t2.join();

        const granted: u32 = @as(u32, @intFromBool(c1.won)) + @as(u32, @intFromBool(c2.won));
        try t.expectEqual(@as(u32, 1), granted);
        const winner = if (c1.won) c1 else c2;
        const loser = if (c1.won) c2 else c1;
        try t.expectEqual(round, winner.epoch);
        try t.expectEqual(@as(?pool_mod.PoolError, error.LeaseHeld), loser.err);
    }

    // Out-of-band FabricLeaseController across non-coherent views + shared NodeLock on same node.
    const view1 = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(view1);
    const view2 = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(view2);
    const fabric_mem = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(fabric_mem);
    @memset(fabric_mem, 0);
    @memset(view2, 0xaa);

    var fabric: SharedFabric = .{ .mem = fabric_mem };
    var controller: pool_mod.FabricLeaseController = .{};
    var local_lock: pool_mod.NodeLock = .{};
    var fclk = pool_mod.ManualClock.init(100);
    var peer1 = try pool_mod.Pool.formatWith(view1, 4, 1, .{
        .cache = fabric.ops(),
        .arbiter = controller.arbiter(),
        .shared_local_lock = &local_lock,
        .clock = fclk.clock(),
    });
    var peer2 = try pool_mod.Pool.attachWith(view2, 2, .{
        .cache = fabric.ops(),
        .arbiter = controller.arbiter(),
        .clock = fclk.clock(),
    });
    var local_sib = try pool_mod.Pool.attachWith(view1, 1, .{
        .cache = fabric.ops(),
        .arbiter = controller.arbiter(),
        .shared_local_lock = &local_lock,
        .clock = fclk.clock(),
    });

    var ready2: std.atomic.Value(u32) = .init(0);
    var go2: std.atomic.Value(u32) = .init(0);
    var fc1: RaceCtx = .{ .pool = &peer1, .ready = &ready2, .go = &go2 };
    var fc2: RaceCtx = .{ .pool = &peer2, .ready = &ready2, .go = &go2 };
    const ft1 = try std.Thread.spawn(.{}, RaceCtx.run, .{&fc1});
    const ft2 = try std.Thread.spawn(.{}, RaceCtx.run, .{&fc2});
    while (ready2.load(.acquire) < 2) std.atomic.spinLoopHint();
    go2.store(1, .release);
    ft1.join();
    ft2.join();
    try t.expectEqual(@as(u32, 1), @as(u32, @intFromBool(fc1.won)) + @as(u32, @intFromBool(fc2.won)));
    try t.expectEqual(@as(u64, 1), if (fc1.won) fc1.epoch else fc2.epoch);
    try t.expectEqual(@as(?pool_mod.PoolError, error.LeaseHeld), if (fc1.won) fc2.err else fc1.err);
    fclk.set(150);
    try t.expectError(error.LeaseHeld, local_sib.acquireLease(500));
}

test "cxl_shm: no-hook real monotonic flush crossing TTL fails Phase B with LeaseExpired" {
    const a = t.allocator;
    const size: usize = @intCast(try pool_mod.requiredRegionBytes(2, 1024));
    const buf = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(buf);

    const dir_off: u64 = @sizeOf(pool_mod.Superblock) + @sizeOf(pool_mod.LeaseRecord);
    const slab_off: u64 = dir_off + 2 * @sizeOf(pool_mod.SlotEntry);

    const SlowFlush = struct {
        delay_ms: i64,
        slab_off: u64,
        fn ops(self: *@This()) pool_mod.CacheOps {
            return .{
                .ctx = self,
                .flush_fn = onFlush,
                .invalidate_fn = pool_mod.hwInvalidate,
                .fence_fn = pool_mod.hwFence,
                .coherent_view = true,
            };
        }
        fn onFlush(ctx: ?*anyopaque, region: []u8, offset: u64, len: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            pool_mod.hwFlush(null, region, offset, len);
            if (offset >= self.slab_off) {
                std.Io.sleep(t.io, .fromMilliseconds(self.delay_ms), .awake) catch {};
            }
        }
    };
    var slow: SlowFlush = .{ .delay_ms = 40, .slab_off = slab_off };

    // Uses default real monotonic clock and plain publish() with NO hook.
    var p = try pool_mod.Pool.formatWith(buf, 2, 1, .{ .cache = slow.ops() });
    const tok = try p.acquireLease(15 * std.time.ns_per_ms);
    const vocab = makeKey(0xe1);
    const spec = bf16Spec(makeKey(0xe2), vocab, 8);
    try t.expectError(error.LeaseExpired, p.publish(tok, spec, "slow-real-flush-exceeds-ttl"));

    var out: [64]u8 = undefined;
    try t.expectError(error.UncommittedEpoch, p.readByIndex(0, .{}, &out));
    try t.expectError(error.SlotNotFound, p.lookupAndRead(spec.key_hash, vocab, .{}, &out));
}

test "cxl_shm: Phase-B samples fresh clock AFTER acquiring arbiter lock (lock-wait expiry)" {
    const a = t.allocator;
    const size: usize = @intCast(try pool_mod.requiredRegionBytes(2, 1024));
    const buf = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(buf);

    var clk = pool_mod.ManualClock.init(1_000);
    var controller: pool_mod.FabricLeaseController = .{};
    var p = try pool_mod.Pool.formatWith(buf, 2, 1, .{
        .arbiter = controller.arbiter(),
        .clock = clk.clock(),
    });
    const tok = try p.acquireLease(500);

    const Blocker = struct {
        controller: *pool_mod.FabricLeaseController,
        clk: *pool_mod.ManualClock,
        arm: std.atomic.Value(u32) = .init(0),
        locked: std.atomic.Value(u32) = .init(0),
        fn run(self: *@This()) void {
            while (self.arm.load(.acquire) == 0) std.atomic.spinLoopHint();
            self.controller.gate.lock();
            self.locked.store(1, .release);
            // Hold arbiter while writer blocks on Phase-B entry, then expire clock before unlocking.
            std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
            self.clk.set(1_600);
            self.controller.gate.unlock();
        }
        fn afterFlush(ctx: ?*anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            // Lease is still valid (1_100 < 1_500) when payload flush finishes; hand lock to blocker.
            self.clk.set(1_100);
            self.arm.store(1, .release);
            while (self.locked.load(.acquire) == 0) std.atomic.spinLoopHint();
        }
    };
    var blocker: Blocker = .{ .controller = &controller, .clk = &clk };
    const th = try std.Thread.spawn(.{}, Blocker.run, .{&blocker});
    const spec = bf16Spec(makeKey(0xf1), makeKey(0xf2), 8);
    const res = p.publishFenced(tok, spec, "expired-while-waiting-on-arbiter", .{
        .ctx = &blocker,
        .after_payload_flush = Blocker.afterFlush,
    });
    th.join();
    try t.expectError(error.LeaseExpired, res);
    var out: [64]u8 = undefined;
    try t.expectError(error.UncommittedEpoch, p.readByIndex(0, .{}, &out));
}

test "cxl_shm: 1-slot pool reclaims rejected Phase-B expiry and stale mid-flush takeover cleanly" {
    const a = t.allocator;
    const size: usize = @intCast(try pool_mod.requiredRegionBytes(1, 2048));
    const buf = try a.alignedAlloc(u8, .fromByteUnits(64), size);
    defer a.free(buf);

    var clk = pool_mod.ManualClock.init(100);
    var node1 = try pool_mod.Pool.formatWith(buf, 1, 1, .{ .clock = clk.clock() });
    var node2 = try pool_mod.Pool.attachWith(buf, 2, .{ .clock = clk.clock() });
    const vocab = makeKey(0xa1);

    // Part A: 1-slot pool Phase-B LeaseExpired aborts slot 0 so a fresh lease publishes without DirectoryFull.
    const tok1 = try node1.acquireLease(400);
    const ExpireHook = struct {
        clk: *pool_mod.ManualClock,
        fn after(ctx: ?*anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.clk.set(500);
        }
    };
    var exp_ctx: ExpireHook = .{ .clk = &clk };
    const s1 = bf16Spec(makeKey(0xb1), vocab, 8);
    try t.expectError(error.LeaseExpired, node1.publishFenced(tok1, s1, "aborted-payload", .{
        .ctx = &exp_ctx,
        .after_payload_flush = ExpireHook.after,
    }));

    clk.set(600);
    const tok2 = try node2.acquireLease(400);
    const s2 = bf16Spec(makeKey(0xb2), vocab, 16);
    const idx2 = try node2.publish(tok2, s2, "recovered-after-expiry-in-1-slot-pool");
    try t.expectEqual(@as(u32, 0), idx2);
    var out: [128]u8 = undefined;
    const got2 = try node1.readByIndex(0, .{}, &out);
    try t.expectEqualStrings("recovered-after-expiry-in-1-slot-pool", out[0..got2.payload_len]);

    // Part B: 1-slot pool mid-flush peer takeover reclaims stale writing slot into disjoint slab.
    var clk_b = pool_mod.ManualClock.init(100);
    var p1 = try pool_mod.Pool.formatWith(buf, 1, 1, .{ .clock = clk_b.clock() });
    var p2 = try pool_mod.Pool.attachWith(buf, 2, .{ .clock = clk_b.clock() });
    const stale_tok = try p1.acquireLease(400);

    const Takeover = struct {
        clk: *pool_mod.ManualClock,
        peer: *pool_mod.Pool,
        vocab: [32]u8,
        peer_slot: ?u32 = null,
        fn after(ctx: ?*anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.clk.set(600);
            const peer_tok = self.peer.acquireLease(500) catch unreachable;
            self.peer_slot = self.peer.publish(
                peer_tok,
                bf16Spec(makeKey(0xc2), self.vocab, 16),
                "peer-epoch-2-wins-only-slot",
            ) catch unreachable;
        }
    };
    var tk: Takeover = .{ .clk = &clk_b, .peer = &p2, .vocab = vocab };
    const res_stale = p1.publishFenced(
        stale_tok,
        bf16Spec(makeKey(0xc1), vocab, 16),
        "stale-epoch-1-must-not-clobber-peer",
        .{ .ctx = &tk, .after_payload_flush = Takeover.after },
    );
    try t.expectError(error.StaleEpoch, res_stale);
    try t.expectEqual(@as(?u32, 0), tk.peer_slot);
    const got_peer = try p2.readByIndex(0, .{}, &out);
    try t.expectEqual(@as(u64, 1), got_peer.publish_epoch);
    try t.expectEqualStrings("peer-epoch-2-wins-only-slot", out[0..got_peer.payload_len]);
    try t.expectError(error.SlotNotFound, p2.lookupAndRead(makeKey(0xc1), vocab, .{}, &out));
}
