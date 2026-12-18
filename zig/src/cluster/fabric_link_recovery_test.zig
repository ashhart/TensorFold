//! Multi-rank tests for fail-closed TwoSided collectives, coordinated epoch recovery, and MCDMA link guards.
const std = @import("std");
const fabric = @import("fabric");
const tr = @import("transport.zig");
const fl = @import("fabric_link.zig");
const sr = fabric.sendrecv;
const fake = fabric.sendrecv_fake;
const lr = fabric.link_recovery;
const t = std.testing;

const FaultLink = struct {
    inner: sr.Link,
    fail_flush: bool = false,
    fail_send: bool = false,
    releases: u32 = 0,

    const vtable: sr.Link.VTable = .{
        .rank = rankFn,
        .size = sizeFn,
        .send = sendFn,
        .next = nextFn,
        .release = releaseFn,
        .flush = flushFn,
    };

    fn link(self: *FaultLink) sr.Link {
        return .{ .ptr = self, .vtable = &vtable };
    }
    fn selfPtr(ptr: *anyopaque) *FaultLink {
        return @ptrCast(@alignCast(ptr));
    }
    fn rankFn(ptr: *anyopaque) u32 {
        return selfPtr(ptr).inner.rank();
    }
    fn sizeFn(ptr: *anyopaque) u32 {
        return selfPtr(ptr).inner.size();
    }
    fn sendFn(ptr: *anyopaque, peer: u32, bytes: []const u8) sr.Error!void {
        const self = selfPtr(ptr);
        if (self.fail_send) {
            self.fail_send = false;
            return error.PeerDown;
        }
        return self.inner.send(peer, bytes);
    }
    fn nextFn(ptr: *anyopaque, peer: u32) sr.Error!?[]const u8 {
        return selfPtr(ptr).inner.next(peer);
    }
    fn releaseFn(ptr: *anyopaque, peer: u32) sr.Error!void {
        const self = selfPtr(ptr);
        self.releases += 1;
        return self.inner.release(peer);
    }
    fn flushFn(ptr: *anyopaque) sr.Error!void {
        const self = selfPtr(ptr);
        if (self.fail_flush) {
            self.fail_flush = false;
            return error.PeerDown;
        }
        return self.inner.flush();
    }
};

const ClusterReconnect = struct {
    fresh: sr.Link,
    identity: lr.EndpointIdentity,
    clock_ms: u64 = 100,
    drained: u32 = 0,

    fn hooks(self: *ClusterReconnect) lr.ReconnectHooks {
        return .{
            .ctx = self,
            .reconnect = reconnectFn,
            .now_ms = nowMsFn,
            .sleep_ms = sleepMsFn,
            .on_endpoint_drained = drainedFn,
        };
    }
    fn reconnectFn(ctx: *anyopaque, _: u32) sr.Error!lr.Reconnected {
        const self: *ClusterReconnect = @ptrCast(@alignCast(ctx));
        return .{ .link = self.fresh, .identity = self.identity };
    }
    fn nowMsFn(ctx: *anyopaque) u64 {
        return @as(*ClusterReconnect, @ptrCast(@alignCast(ctx))).clock_ms;
    }
    fn sleepMsFn(ctx: *anyopaque, delay_ms: u64) void {
        @as(*ClusterReconnect, @ptrCast(@alignCast(ctx))).clock_ms += delay_ms;
    }
    fn drainedFn(ctx: *anyopaque, _: sr.Link) void {
        @as(*ClusterReconnect, @ptrCast(@alignCast(ctx))).drained += 1;
    }
};

const rdma_id: lr.EndpointIdentity = .{
    .iface = "en5",
    .transport = .thunderbolt_rdma,
    .peer_id = 0x55aa112233445566,
    .subnet_hash = 0x9988776655443322,
    .local_mtu = 4096,
    .peer_mtu = 4096,
};

test "cluster TwoSided recovery: asymmetric flush fault fails closed and catches advanced peer step mismatch" {
    const old_data = try fake.Cluster.init(t.allocator, 2, false);
    defer old_data.deinit();
    const new_data = try fake.Cluster.init(t.allocator, 2, false);
    defer new_data.deinit();
    const fresh_data = try fake.Cluster.init(t.allocator, 2, false);
    defer fresh_data.deinit();
    const ctrl = try fake.Cluster.init(t.allocator, 2, false);
    defer ctrl.deinit();

    var faulty0: FaultLink = .{ .inner = old_data.link(0), .fail_flush = true };
    var stub0: ClusterReconnect = .{ .fresh = new_data.link(0), .identity = rdma_id };
    var stub1: ClusterReconnect = .{ .fresh = new_data.link(1), .identity = rdma_id };
    var ctrl_stub0: ClusterReconnect = .{ .fresh = ctrl.link(0), .identity = rdma_id };
    var ctrl_stub1: ClusterReconnect = .{ .fresh = ctrl.link(1), .identity = rdma_id };

    var d0 = lr.RecoveringLink.init(faulty0.link(), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, stub0.hooks());
    var d1 = lr.RecoveringLink.init(old_data.link(1), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, stub1.hooks());
    var c0 = lr.RecoveringLink.initMode(ctrl.link(0), rdma_id, .{}, ctrl_stub0.hooks(), .point_to_point);
    var c1 = lr.RecoveringLink.initMode(ctrl.link(1), rdma_id, .{}, ctrl_stub1.hooks(), .point_to_point);

    var ts0 = fl.TwoSided.initRecovering(&d0, &c0);
    var ts1 = fl.TwoSided.initRecovering(&d1, &c1);

    // Step 0: both real peer state machines run; rank 1 completes step 0 while rank 0 fails on flush.
    const Peer0 = struct {
        ts: *fl.TwoSided,
        got_p0: [32]u8 = undefined,
        got_len: usize = 0,
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            var out: [2][]const u8 = undefined;
            self.ts.steps().exchange(&.{ "r1-to-r0-step0", "r1-self-step0" }, &out) catch |e| {
                self.err = e;
                return;
            };
            self.got_len = out[0].len;
            @memcpy(self.got_p0[0..out[0].len], out[0]);
        }
    };
    var peer1: Peer0 = .{ .ts = &ts1 };
    const th1 = try std.Thread.spawn(.{}, Peer0.run, .{&peer1});
    var out0: [2][]const u8 = undefined;
    const r0_res = ts0.steps().exchange(&.{ "r0-self-step0", "r0-to-r1-step0" }, &out0);
    th1.join();

    // Rank 1 advanced to completed_steps == 1; rank 0 failed closed, released its view, and marked dirty.
    try t.expect(peer1.err == null);
    try t.expectEqualStrings("r0-to-r1-step0", peer1.got_p0[0..peer1.got_len]);
    try t.expectEqual(@as(u64, 1), ts1.completed_steps);
    try t.expectError(error.PeerTimeout, r0_res);
    try t.expectEqual(@as(u32, 1), faulty0.releases);
    try t.expect(ts0.collective_dirty);
    try t.expectEqual(@as(u64, 0), ts0.completed_steps);

    // Uncoordinated retry on dirty rank 0 MUST fail closed and report link down.
    try t.expectError(error.PeerTimeout, ts0.steps().exchange(&.{ "r0-self-step0", "r0-to-r1-step0" }, &out0));
    var links: [2]tr.Link = undefined;
    try t.expectEqual(@as(usize, 1), ts0.transport().links(&links));
    try t.expect(!links[0].up);

    // Coordinated recovery with mismatched step (rank 0 wants step 0, advanced rank 1 is at step 1) MUST reject.
    const RecPeer = struct {
        ts: *fl.TwoSided,
        epoch: u64,
        step: u64,
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            self.ts.coordinateRecovery(self.epoch, self.step, 500 * std.time.ns_per_ms) catch |e| {
                self.err = e;
            };
        }
    };
    var rec1_bad: RecPeer = .{ .ts = &ts1, .epoch = 1, .step = 1 };
    const th_bad = try std.Thread.spawn(.{}, RecPeer.run, .{&rec1_bad});
    const rec0_bad = ts0.coordinateRecovery(1, 0, 500 * std.time.ns_per_ms);
    th_bad.join();
    try t.expectError(error.Corrupt, rec0_bad);
    try t.expectEqual(@as(?anyerror, error.Corrupt), rec1_bad.err);
    // Both participants (including previously clean rank 1) MUST be fenced dirty after failed recovery.
    try t.expect(ts0.collective_dirty and ts1.collective_dirty);
    try t.expectError(error.PeerTimeout, ts0.steps().exchange(&.{ "blocked0", "blocked0" }, &out0));
    var out1_blk: [2][]const u8 = undefined;
    try t.expectError(error.PeerTimeout, ts1.steps().exchange(&.{ "blocked1", "blocked1" }, &out1_blk));

    // Once both peers stage fresh_data and agree on (epoch=2, step=1), recovery succeeds cleanly.
    stub0.fresh = fresh_data.link(0);
    stub1.fresh = fresh_data.link(1);
    var rec1_ok: RecPeer = .{ .ts = &ts1, .epoch = 2, .step = 1 };
    const th_ok = try std.Thread.spawn(.{}, RecPeer.run, .{&rec1_ok});
    try ts0.coordinateRecovery(2, 1, 500 * std.time.ns_per_ms);
    th_ok.join();
    try t.expect(rec1_ok.err == null);
    try t.expect(!ts0.collective_dirty);
    try t.expectEqual(@as(u64, 2), ts0.collective_epoch);
    try t.expectEqual(@as(u32, 2), stub0.drained);
    try t.expectEqual(@as(usize, 1), ts0.transport().links(&links));
    try t.expect(links[0].up);

    var peer1_s1: Peer0 = .{ .ts = &ts1 };
    const th_s1 = try std.Thread.spawn(.{}, Peer0.run, .{&peer1_s1});
    try ts0.steps().exchange(&.{ "r0-self-step1", "r0-to-r1-step1" }, &out0);
    th_s1.join();
    try t.expect(peer1_s1.err == null);
    try t.expectEqualStrings("r0-self-step1", out0[0]);
    try t.expectEqualStrings("r1-to-r0-step0", out0[1]);
    try t.expectEqualStrings("r0-to-r1-step1", peer1_s1.got_p0[0..peer1_s1.got_len]);
}

test "cluster TwoSided recovery: 3-rank partial progress fails closed then completes coordinated epoch recovery" {
    const old_data = try fake.Cluster.init(t.allocator, 3, false);
    defer old_data.deinit();
    const new_data = try fake.Cluster.init(t.allocator, 3, false);
    defer new_data.deinit();
    const ctrl = try fake.Cluster.init(t.allocator, 3, false);
    defer ctrl.deinit();

    var f0: FaultLink = .{ .inner = old_data.link(0) };
    var stubs: [3]ClusterReconnect = undefined;
    var cstubs: [3]ClusterReconnect = undefined;
    var drecs: [3]lr.RecoveringLink = undefined;
    var crecs: [3]lr.RecoveringLink = undefined;
    var sides: [3]fl.TwoSided = undefined;
    for (0..3) |r| {
        stubs[r] = .{ .fresh = new_data.link(@intCast(r)), .identity = rdma_id };
        cstubs[r] = .{ .fresh = ctrl.link(@intCast(r)), .identity = rdma_id };
        const base_link = if (r == 0) f0.link() else old_data.link(@intCast(r));
        drecs[r] = lr.RecoveringLink.init(base_link, rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, stubs[r].hooks());
        crecs[r] = lr.RecoveringLink.initMode(ctrl.link(@intCast(r)), rdma_id, .{}, cstubs[r].hooks(), .point_to_point);
        sides[r] = fl.TwoSided.initRecovering(&drecs[r], &crecs[r]);
        sides[r].x.timeout_ns = 40 * std.time.ns_per_ms;
    }

    const StepWorker = struct {
        ts: *fl.TwoSided,
        rank: usize,
        chunks: [3][]const u8,
        got: [3][32]u8 = undefined,
        lens: [3]usize = @splat(0),
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            var out: [3][]const u8 = undefined;
            self.ts.steps().exchange(&self.chunks, &out) catch |e| {
                self.err = e;
                return;
            };
            for (0..3) |p| {
                self.lens[p] = out[p].len;
                @memcpy(self.got[p][0..out[p].len], out[p]);
            }
        }
    };

    // Round 0 succeeds across all 3 ranks with exact 3x3 payload delivery.
    var w0 = [_]StepWorker{
        .{ .ts = &sides[0], .rank = 0, .chunks = .{ "0->0:r0", "0->1:r0", "0->2:r0" } },
        .{ .ts = &sides[1], .rank = 1, .chunks = .{ "1->0:r0", "1->1:r0", "1->2:r0" } },
        .{ .ts = &sides[2], .rank = 2, .chunks = .{ "2->0:r0", "2->1:r0", "2->2:r0" } },
    };
    const t0a = try std.Thread.spawn(.{}, StepWorker.run, .{&w0[1]});
    const t0b = try std.Thread.spawn(.{}, StepWorker.run, .{&w0[2]});
    w0[0].run();
    t0a.join();
    t0b.join();
    for (0..3) |r| try t.expect(w0[r].err == null);
    try t.expectEqualStrings("2->0:r0", w0[0].got[2][0..w0[0].lens[2]]);
    try t.expectEqualStrings("0->2:r0", w0[2].got[0][0..w0[2].lens[0]]);

    // Round 1 partial fault: rank 0 fails send; ranks 1 & 2 time out cleanly and all 3 mark dirty.
    f0.fail_send = true;
    var w1 = [_]StepWorker{
        .{ .ts = &sides[0], .rank = 0, .chunks = .{ "0->0:r1", "0->1:r1", "0->2:r1" } },
        .{ .ts = &sides[1], .rank = 1, .chunks = .{ "1->0:r1", "1->1:r1", "1->2:r1" } },
        .{ .ts = &sides[2], .rank = 2, .chunks = .{ "2->0:r1", "2->1:r1", "2->2:r1" } },
    };
    const t1a = try std.Thread.spawn(.{}, StepWorker.run, .{&w1[1]});
    const t1b = try std.Thread.spawn(.{}, StepWorker.run, .{&w1[2]});
    w1[0].run();
    t1a.join();
    t1b.join();
    for (0..3) |r| {
        try t.expectEqual(@as(?anyerror, error.PeerTimeout), w1[r].err);
        try t.expect(sides[r].collective_dirty);
        try t.expectEqual(@as(u32, 0), drecs[r].total_outstanding_views);
    }

    // Coordinated epoch 1 / step 1 recovery swaps all 3 ranks onto new_data and drains old_data.
    const Coord = struct {
        ts: *fl.TwoSided,
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            self.ts.coordinateRecovery(1, 1, 500 * std.time.ns_per_ms) catch |e| {
                self.err = e;
            };
        }
    };
    var coords = [_]Coord{ .{ .ts = &sides[0] }, .{ .ts = &sides[1] }, .{ .ts = &sides[2] } };
    const tc1 = try std.Thread.spawn(.{}, Coord.run, .{&coords[1]});
    const tc2 = try std.Thread.spawn(.{}, Coord.run, .{&coords[2]});
    coords[0].run();
    tc1.join();
    tc2.join();
    for (0..3) |r| {
        try t.expect(coords[r].err == null);
        try t.expect(!sides[r].collective_dirty);
        try t.expectEqual(@as(u32, 1), stubs[r].drained);
        sides[r].x.timeout_ns = 500 * std.time.ns_per_ms;
    }

    // Replayed round 1 on fresh verified cluster delivers exact 3x3 payloads across all ranks.
    var w1_ok = [_]StepWorker{
        .{ .ts = &sides[0], .rank = 0, .chunks = .{ "0->0:r1", "0->1:r1", "0->2:r1" } },
        .{ .ts = &sides[1], .rank = 1, .chunks = .{ "1->0:r1", "1->1:r1", "1->2:r1" } },
        .{ .ts = &sides[2], .rank = 2, .chunks = .{ "2->0:r1", "2->1:r1", "2->2:r1" } },
    };
    const t2a = try std.Thread.spawn(.{}, StepWorker.run, .{&w1_ok[1]});
    const t2b = try std.Thread.spawn(.{}, StepWorker.run, .{&w1_ok[2]});
    w1_ok[0].run();
    t2a.join();
    t2b.join();
    for (0..3) |r| {
        try t.expect(w1_ok[r].err == null);
        try t.expectEqual(@as(u64, 2), sides[r].completed_steps);
    }
    try t.expectEqualStrings("0->1:r1", w1_ok[1].got[0][0..w1_ok[1].lens[0]]);
    try t.expectEqualStrings("2->1:r1", w1_ok[1].got[2][0..w1_ok[1].lens[2]]);
    try t.expectEqualStrings("1->2:r1", w1_ok[2].got[1][0..w1_ok[2].lens[1]]);
}

test "cluster TwoSided recovery: rejects null data_recovery, reused link pointer, and queued stale data" {
    const old_data = try fake.Cluster.init(t.allocator, 2, false);
    defer old_data.deinit();
    const dirty_fresh = try fake.Cluster.init(t.allocator, 2, false);
    defer dirty_fresh.deinit();
    const ctrl = try fake.Cluster.init(t.allocator, 2, false);
    defer ctrl.deinit();

    // Case A: ordinary TwoSided.init (data_recovery == null) MUST refuse coordinateRecovery and stay dirty.
    var plain = fl.TwoSided.init(old_data.link(0), ctrl.link(0));
    try t.expectError(error.Corrupt, plain.coordinateRecovery(1, 0, 50 * std.time.ns_per_ms));
    try t.expect(plain.collective_dirty);
    var out: [2][]const u8 = undefined;
    try t.expectError(error.PeerTimeout, plain.steps().exchange(&.{ "a", "b" }, &out));

    // Case B: reconnect returning the SAME underlying link pointer MUST fail with .stale_endpoint.
    var same_stub: ClusterReconnect = .{ .fresh = old_data.link(0), .identity = rdma_id };
    var cstub: ClusterReconnect = .{ .fresh = ctrl.link(0), .identity = rdma_id };
    var d_same = lr.RecoveringLink.init(old_data.link(0), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, same_stub.hooks());
    var c_same = lr.RecoveringLink.initMode(ctrl.link(0), rdma_id, .{}, cstub.hooks(), .point_to_point);
    var ts_same = fl.TwoSided.initRecovering(&d_same, &c_same);
    try t.expectError(error.Corrupt, ts_same.coordinateRecovery(1, 0, 50 * std.time.ns_per_ms));
    try t.expect(ts_same.collective_dirty);
    try t.expectEqual(@as(?lr.IdentityRejection, .stale_endpoint), d_same.controller.last_rejection);

    // Case C: distinct candidate cluster carrying undrained queued data MUST also fail with .stale_endpoint.
    try dirty_fresh.link(1).send(0, "leftover-old-round-chunk");
    var dirty_stub: ClusterReconnect = .{ .fresh = dirty_fresh.link(0), .identity = rdma_id };
    var d_dirty = lr.RecoveringLink.init(old_data.link(0), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, dirty_stub.hooks());
    var ts_dirty = fl.TwoSided.initRecovering(&d_dirty, &c_same);
    try t.expectError(error.Corrupt, ts_dirty.coordinateRecovery(1, 0, 50 * std.time.ns_per_ms));
    try t.expect(ts_dirty.collective_dirty);
    try t.expectEqual(@as(?lr.IdentityRejection, .stale_endpoint), d_dirty.controller.last_rejection);
}

test "cluster TwoSided recovery: delayed stale in-flight data on shared transport is rejected after recovery" {
    const queued_data = try fake.Cluster.init(t.allocator, 2, true);
    defer queued_data.deinit();
    const ctrl = try fake.Cluster.init(t.allocator, 2, false);
    defer ctrl.deinit();

    // Initial wrappers hide the shared transport pointer while reconnect returns the raw links underneath.
    var wrap0: FaultLink = .{ .inner = queued_data.link(0) };
    var wrap1: FaultLink = .{ .inner = queued_data.link(1) };
    var stub0: ClusterReconnect = .{ .fresh = queued_data.link(0), .identity = rdma_id };
    var stub1: ClusterReconnect = .{ .fresh = queued_data.link(1), .identity = rdma_id };
    var cstub0: ClusterReconnect = .{ .fresh = ctrl.link(0), .identity = rdma_id };
    var cstub1: ClusterReconnect = .{ .fresh = ctrl.link(1), .identity = rdma_id };
    var d0 = lr.RecoveringLink.init(wrap0.link(), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, stub0.hooks());
    var d1 = lr.RecoveringLink.init(wrap1.link(), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, stub1.hooks());
    var c0 = lr.RecoveringLink.initMode(ctrl.link(0), rdma_id, .{}, cstub0.hooks(), .point_to_point);
    var c1 = lr.RecoveringLink.initMode(ctrl.link(1), rdma_id, .{}, cstub1.hooks(), .point_to_point);
    var ts0 = fl.TwoSided.initRecovering(&d0, &c0);
    var ts1 = fl.TwoSided.initRecovering(&d1, &c1);
    ts0.x.timeout_ns = 25 * std.time.ns_per_ms;
    ts1.x.timeout_ns = 25 * std.time.ns_per_ms;

    // Failed round (epoch 0, step 0) posts framed sends into inflight while delivery is paused and times out.
    const FailRun = struct {
        ts: *fl.TwoSided,
        chunks: [2][]const u8,
        out: [2][]const u8 = .{ "sentinel-0", "sentinel-1" },
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            self.ts.steps().exchange(&self.chunks, &self.out) catch |e| {
                self.err = e;
            };
        }
    };
    var fail0: FailRun = .{ .ts = &ts0, .chunks = .{ "r0-stale-self", "r0-stale-to-r1" } };
    var fail1: FailRun = .{ .ts = &ts1, .chunks = .{ "r1-stale-to-r0", "r1-stale-self" } };
    const tf1 = try std.Thread.spawn(.{}, FailRun.run, .{&fail1});
    fail0.run();
    tf1.join();
    try t.expectEqual(@as(?anyerror, error.PeerTimeout), fail0.err);
    try t.expectEqual(@as(?anyerror, error.PeerTimeout), fail1.err);
    try t.expect(ts0.collective_dirty and ts1.collective_dirty);
    try t.expectEqual(@as(u32, 0), d0.total_outstanding_views);
    try t.expectEqual(@as(u32, 0), d1.total_outstanding_views);

    // Both ranks swap onto the raw underlying links (distinct pointers, empty boxes) and agree on epoch 1.
    const Coord = struct {
        ts: *fl.TwoSided,
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            self.ts.coordinateRecovery(1, 0, 500 * std.time.ns_per_ms) catch |e| {
                self.err = e;
            };
        }
    };
    var rec0: Coord = .{ .ts = &ts0 };
    var rec1: Coord = .{ .ts = &ts1 };
    const tr1 = try std.Thread.spawn(.{}, Coord.run, .{&rec1});
    rec0.run();
    tr1.join();
    try t.expect(rec0.err == null and rec1.err == null);
    try t.expect(!ts0.collective_dirty and !ts1.collective_dirty);
    try t.expectEqual(@as(u64, 1), ts0.collective_epoch);
    try t.expectEqual(@as(u64, 1), ts1.collective_epoch);

    // Deliver the two delayed epoch-0 in-flight messages only after recovery cleared both collective fences.
    try t.expect(queued_data.deliverOne());
    try t.expect(queued_data.deliverOne());
    try t.expect(!queued_data.deliverOne());

    // Recovered round (epoch 1, step 0) MUST reject stale epoch-0 frames, never surface them, and re-fence dirty.
    var post0: FailRun = .{ .ts = &ts0, .chunks = .{ "r0-fresh-self", "r0-fresh-to-r1" } };
    var post1: FailRun = .{ .ts = &ts1, .chunks = .{ "r1-fresh-to-r0", "r1-fresh-self" } };
    const tp1 = try std.Thread.spawn(.{}, FailRun.run, .{&post1});
    post0.run();
    tp1.join();
    try t.expectEqual(@as(?anyerror, error.Corrupt), post0.err);
    try t.expectEqual(@as(?anyerror, error.Corrupt), post1.err);
    try t.expectEqualStrings("sentinel-1", post0.out[1]);
    try t.expectEqualStrings("sentinel-0", post1.out[0]);
    try t.expectEqual(@as(u64, 1), d0.stale_frames_rejected);
    try t.expectEqual(@as(u64, 1), d1.stale_frames_rejected);
    try t.expectEqual(@as(?lr.IdentityRejection, .stale_endpoint), d0.controller.last_rejection);
    try t.expectEqual(@as(?lr.IdentityRejection, .stale_endpoint), d1.controller.last_rejection);
    try t.expect(ts0.collective_dirty and ts1.collective_dirty);
    try t.expectEqual(@as(u64, 0), ts0.completed_steps);
    try t.expectEqual(@as(u64, 0), ts1.completed_steps);
    try t.expectEqual(@as(u32, 0), d0.total_outstanding_views);
    try t.expectEqual(@as(u32, 0), d1.total_outstanding_views);
    var blocked: [2][]const u8 = undefined;
    try t.expectError(error.PeerTimeout, ts0.steps().exchange(&.{ "a", "b" }, &blocked));
    try t.expectError(error.PeerTimeout, ts1.steps().exchange(&.{ "c", "d" }, &blocked));

    // A recovering adapter without epoch framing MUST be refused by coordinateRecovery, keeping the dirty fence.
    const clean_data = try fake.Cluster.init(t.allocator, 2, false);
    defer clean_data.deinit();
    var unframed_stub: ClusterReconnect = .{ .fresh = clean_data.link(0), .identity = rdma_id };
    var d_unframed = lr.RecoveringLink.init(queued_data.link(0), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, unframed_stub.hooks());
    var ts_unframed = fl.TwoSided.init(d_unframed.link(), c0.link());
    ts_unframed.data_recovery = &d_unframed;
    try t.expectError(error.Corrupt, ts_unframed.coordinateRecovery(1, 0, 50 * std.time.ns_per_ms));
    try t.expect(ts_unframed.collective_dirty);
}

test "RecoveringLink framed reject preserves earlier held views and drains FIFO on caller release" {
    const old_c = try fake.Cluster.init(t.allocator, 2, false);
    defer old_c.deinit();
    const new_c = try fake.Cluster.init(t.allocator, 2, false);
    defer new_c.deinit();

    var stub0: ClusterReconnect = .{ .fresh = new_c.link(0), .identity = rdma_id };
    var stub1: ClusterReconnect = .{ .fresh = new_c.link(1), .identity = rdma_id };
    var d0 = lr.RecoveringLink.init(old_c.link(0), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, stub0.hooks());
    var d1 = lr.RecoveringLink.init(old_c.link(1), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, stub1.hooks());
    d0.enableEpochFraming(1, 0);
    d1.enableEpochFraming(1, 0);

    // Enqueue valid (epoch 1), stale (epoch 0), and valid (epoch 1) frames from rank 1 to rank 0.
    try d1.link().send(0, "valid-first");
    d1.setEpochStep(0, 0);
    try d1.link().send(0, "stale-second");
    d1.setEpochStep(1, 0);
    try d1.link().send(0, "valid-third");

    // Hold v1, then reject stale-second while v1 stays owned: v1 MUST remain intact and unfreed.
    const v1 = (try d0.link().next(1)).?;
    try t.expectEqualStrings("valid-first", v1);
    try t.expectEqual(@as(usize, 1), old_c.boxes[1].returned);
    try t.expectError(error.Protocol, d0.link().next(1));
    try t.expectEqualStrings("valid-first", v1);
    try t.expectEqual(@as(u64, 1), d0.stale_frames_rejected);
    try t.expectEqual(@as(?lr.IdentityRejection, .stale_endpoint), d0.controller.last_rejection);
    try t.expectEqual(@as(u32, 2), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 2), old_c.boxes[1].returned);
    try t.expectError(error.Outstanding, d0.recoverAtBoundary());

    // Rejection quarantines reads until reset; after reset, v3 reads cleanly behind deferred stale-second.
    try t.expectError(error.PeerDown, d0.link().next(1));
    d0.controller.resetQuarantine();
    const v3 = (try d0.link().next(1)).?;
    try t.expectEqualStrings("valid-first", v1);
    try t.expectEqualStrings("valid-third", v3);
    try t.expectEqual(@as(u32, 3), d0.total_outstanding_views);
    try d0.link().release(1);
    try t.expectEqualStrings("valid-third", v3);
    try t.expectEqual(@as(u32, 1), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 1), old_c.boxes[1].returned);
    try t.expectEqual(@as(usize, 1), old_c.boxes[1].msgs.items.len);

    // Queue stale-fourth behind v3, retire slot 0 via recoverManual, and verify slot 1 rejects immediately.
    d1.setEpochStep(0, 0);
    try d1.link().send(0, "stale-fourth");
    try t.expectError(error.Protocol, d0.link().next(1));
    try t.expectEqualStrings("valid-third", v3);
    try t.expectEqual(@as(u32, 2), d0.total_outstanding_views);
    try t.expectEqual(@as(?lr.IdentityRejection, null), d0.recoverManual(new_c.link(0), rdma_id));
    try t.expectEqual(@as(usize, 1), d0.retainedEndpointCount());
    try new_c.link(1).send(0, "unframed-on-new-slot");
    try t.expectError(error.Protocol, d0.link().next(1));
    try t.expectEqualStrings("valid-third", v3);
    try t.expectEqual(@as(usize, 0), new_c.boxes[1].returned);
    try t.expectEqual(@as(usize, 0), new_c.boxes[1].msgs.items.len);
    try t.expectEqual(@as(u32, 2), d0.total_outstanding_views);

    // Releasing v3 drains the retired endpoint and leaves zero wrapper or underlying returned views.
    try d0.link().release(1);
    try t.expectEqual(@as(u32, 0), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 0), d0.retainedEndpointCount());
    try t.expectEqual(@as(u32, 1), stub0.drained);
    try t.expectEqual(@as(usize, 0), old_c.boxes[1].returned);
    try t.expectEqual(@as(usize, 0), old_c.boxes[1].msgs.items.len);
    try t.expectError(error.Protocol, d0.link().release(1));
}

test {
    _ = @import("fabric_link_lifetime_test.zig");
}
