//! Failure-injection and same-pointer retirement lifetime tests for RecoveringLink.
const std = @import("std");
const fabric = @import("fabric");
const sr = fabric.sendrecv;
const fake = fabric.sendrecv_fake;
const lr = fabric.link_recovery;
const t = std.testing;

const ReleaseFaultLink = struct {
    inner: sr.Link,
    fail_on_call: u32 = 0,
    fail_always: bool = false,
    release_calls: u32 = 0,
    release_ok: u32 = 0,

    const vtable: sr.Link.VTable = .{
        .rank = rankFn,
        .size = sizeFn,
        .send = sendFn,
        .next = nextFn,
        .release = releaseFn,
        .flush = flushFn,
    };

    fn link(self: *ReleaseFaultLink) sr.Link {
        return .{ .ptr = self, .vtable = &vtable };
    }
    fn selfPtr(ptr: *anyopaque) *ReleaseFaultLink {
        return @ptrCast(@alignCast(ptr));
    }
    fn rankFn(ptr: *anyopaque) u32 {
        return selfPtr(ptr).inner.rank();
    }
    fn sizeFn(ptr: *anyopaque) u32 {
        return selfPtr(ptr).inner.size();
    }
    fn sendFn(ptr: *anyopaque, peer: u32, bytes: []const u8) sr.Error!void {
        return selfPtr(ptr).inner.send(peer, bytes);
    }
    fn nextFn(ptr: *anyopaque, peer: u32) sr.Error!?[]const u8 {
        return selfPtr(ptr).inner.next(peer);
    }
    fn releaseFn(ptr: *anyopaque, peer: u32) sr.Error!void {
        const self = selfPtr(ptr);
        self.release_calls += 1;
        if (self.fail_always or (self.fail_on_call > 0 and self.release_calls == self.fail_on_call)) {
            return error.PeerDown;
        }
        try self.inner.release(peer);
        self.release_ok += 1;
    }
    fn flushFn(ptr: *anyopaque) sr.Error!void {
        return selfPtr(ptr).inner.flush();
    }
};

const DrainObserver = struct {
    fresh: sr.Link,
    identity: lr.EndpointIdentity,
    clock_ms: u64 = 100,
    drained: u32 = 0,
    last_drained_ptr: ?*anyopaque = null,
    watched_link: ?*const lr.RecoveringLink = null,
    active_ref_on_drain: bool = false,

    fn hooks(self: *DrainObserver) lr.ReconnectHooks {
        return .{
            .ctx = self,
            .reconnect = reconnectFn,
            .now_ms = nowMsFn,
            .sleep_ms = sleepMsFn,
            .on_endpoint_drained = drainedFn,
        };
    }
    fn reconnectFn(ctx: *anyopaque, _: u32) sr.Error!lr.Reconnected {
        const self: *DrainObserver = @ptrCast(@alignCast(ctx));
        return .{ .link = self.fresh, .identity = self.identity };
    }
    fn nowMsFn(ctx: *anyopaque) u64 {
        return @as(*DrainObserver, @ptrCast(@alignCast(ctx))).clock_ms;
    }
    fn sleepMsFn(ctx: *anyopaque, delay_ms: u64) void {
        @as(*DrainObserver, @ptrCast(@alignCast(ctx))).clock_ms += delay_ms;
    }
    fn drainedFn(ctx: *anyopaque, retired: sr.Link) void {
        const self: *DrainObserver = @ptrCast(@alignCast(ctx));
        self.drained += 1;
        self.last_drained_ptr = retired.ptr;
        if (self.watched_link) |rl| {
            for (rl.endpoints) |ep| {
                if (ep.active and ep.link.ptr == retired.ptr) self.active_ref_on_drain = true;
            }
        }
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

test "RecoveringLink release failures keep FIFO head, counters, and retired slot until consumed" {
    const c = try fake.Cluster.init(t.allocator, 2, false);
    defer c.deinit();
    const fresh_c = try fake.Cluster.init(t.allocator, 2, false);
    defer fresh_c.deinit();

    // Cases (a)+(b): accepted release failure and deferred rejected release failure preserve FIFO and counters.
    var fl0: ReleaseFaultLink = .{ .inner = c.link(0) };
    var obs0: DrainObserver = .{ .fresh = fresh_c.link(0), .identity = rdma_id };
    var obs1: DrainObserver = .{ .fresh = fresh_c.link(1), .identity = rdma_id };
    var d0 = lr.RecoveringLink.init(fl0.link(), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, obs0.hooks());
    var d1 = lr.RecoveringLink.init(c.link(1), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, obs1.hooks());
    d0.enableEpochFraming(1, 0);
    d1.enableEpochFraming(1, 0);

    try d1.link().send(0, "msg-A");
    d1.setEpochStep(0, 0);
    try d1.link().send(0, "stale-B");
    d1.setEpochStep(1, 0);
    try d1.link().send(0, "msg-C");

    const va = (try d0.link().next(1)).?;
    try t.expectError(error.Protocol, d0.link().next(1));
    d0.controller.resetQuarantine();
    const vc = (try d0.link().next(1)).?;
    try t.expectEqualStrings("msg-A", va);
    try t.expectEqualStrings("msg-C", vc);
    try t.expectEqual(@as(u32, 3), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 3), c.boxes[1].returned);

    // Case (a): accepted release of A fails -> head stays A, counts stay 3, and fault blocks further I/O.
    fl0.fail_on_call = 1;
    try t.expectError(error.PeerDown, d0.link().release(1));
    try t.expectEqualStrings("msg-A", va);
    try t.expectEqualStrings("msg-C", vc);
    try t.expectEqual(@as(u32, 3), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 3), c.boxes[1].returned);
    try t.expect(d0.hasFaultedEndpoint());
    try t.expectEqual(@as(u64, 1), d0.release_failures);
    try t.expectEqual(@as(lr.LinkState, .quarantined), d0.controller.state);
    try t.expectError(error.PeerDown, d0.link().next(1));
    try t.expectEqual(@as(?lr.IdentityRejection, .stale_endpoint), d0.recoverManual(fl0.link(), rdma_id));

    // Case (b): retry A succeeds (call 2), deferred B fails (call 3) -> B stays at head, counts stay 2.
    try t.expect(!d0.hasPendingRejected(1));
    fl0.fail_on_call = 3;
    try t.expectError(error.PeerDown, d0.link().release(1));
    try t.expect(d0.hasPendingRejected(1));
    try t.expectEqualStrings("msg-C", vc);
    try t.expectEqual(@as(u32, 2), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 2), c.boxes[1].returned);
    try t.expectEqual(@as(u64, 2), d0.release_failures);

    // Explicit drainRejected consumes retained B without touching held C; caller release then frees C.
    fl0.fail_on_call = 0;
    try t.expectEqual(@as(usize, 1), try d0.drainRejected(1));
    try t.expect(!d0.hasPendingRejected(1));
    try t.expectEqualStrings("msg-C", vc);
    try t.expectEqual(@as(u32, 1), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 1), c.boxes[1].returned);
    try d0.link().release(1);
    try t.expectEqual(@as(u32, 0), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 0), c.boxes[1].returned);
    try t.expectEqual(@as(usize, 0), c.boxes[1].msgs.items.len);

    // Case (c): immediate rejected release failure retains ownership, blocks boundary recovery, drains on retry.
    const c_imm = try fake.Cluster.init(t.allocator, 2, false);
    defer c_imm.deinit();
    var fl_imm: ReleaseFaultLink = .{ .inner = c_imm.link(0), .fail_always = true };
    var obs_imm: DrainObserver = .{ .fresh = fresh_c.link(0), .identity = rdma_id };
    var d_imm = lr.RecoveringLink.init(fl_imm.link(), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, obs_imm.hooks());
    d_imm.enableEpochFraming(1, 0);
    try c_imm.link(1).send(0, "unframed-immediate");
    try t.expectError(error.Protocol, d_imm.link().next(1));
    try t.expectEqual(@as(u32, 1), d_imm.total_outstanding_views);
    try t.expectEqual(@as(usize, 1), c_imm.boxes[1].returned);
    try t.expect(d_imm.hasFaultedEndpoint());
    try t.expectError(error.Outstanding, d_imm.recoverAtBoundary());
    fl_imm.fail_always = false;
    try t.expectEqual(@as(usize, 1), try d_imm.drainRejected(1));
    try t.expectEqual(@as(u32, 0), d_imm.total_outstanding_views);
    try t.expectEqual(@as(usize, 0), c_imm.boxes[1].returned);
    try t.expectEqual(@as(usize, 0), c_imm.boxes[1].msgs.items.len);

    // Case (d): final retired-slot deferred release failure suppresses drain callback until retry consumes it.
    const c_ret = try fake.Cluster.init(t.allocator, 2, false);
    defer c_ret.deinit();
    var fl_ret: ReleaseFaultLink = .{ .inner = c_ret.link(0) };
    var obs_ret: DrainObserver = .{ .fresh = fresh_c.link(0), .identity = rdma_id };
    var d_ret = lr.RecoveringLink.init(fl_ret.link(), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, obs_ret.hooks());
    obs_ret.watched_link = &d_ret;
    var d_ret1 = lr.RecoveringLink.init(c_ret.link(1), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, obs1.hooks());
    d_ret.enableEpochFraming(1, 0);
    d_ret1.enableEpochFraming(1, 0);
    try d_ret1.link().send(0, "retired-A");
    d_ret1.setEpochStep(0, 0);
    try d_ret1.link().send(0, "retired-stale-B");
    const vra = (try d_ret.link().next(1)).?;
    try t.expectEqualStrings("retired-A", vra);
    try t.expectError(error.Protocol, d_ret.link().next(1));
    try t.expectEqual(@as(?lr.IdentityRejection, null), d_ret.recoverManual(fresh_c.link(0), rdma_id));
    try t.expectEqual(@as(usize, 1), d_ret.retainedEndpointCount());
    try t.expect(!d_ret.discardFaultedEndpoint(fl_ret.link().ptr));
    fl_ret.fail_on_call = 2;
    try t.expectError(error.PeerDown, d_ret.link().release(1));
    try t.expectEqual(@as(u32, 0), obs_ret.drained);
    try t.expectEqual(@as(usize, 1), d_ret.retainedEndpointCount());
    try t.expectEqual(@as(u32, 1), d_ret.total_outstanding_views);
    try t.expectEqual(@as(usize, 1), c_ret.boxes[1].returned);
    fl_ret.fail_on_call = 0;
    try t.expectEqual(@as(usize, 1), try d_ret.drainRejected(1));
    try t.expectEqual(@as(u32, 1), obs_ret.drained);
    try t.expect(!obs_ret.active_ref_on_drain);
    try t.expectEqual(@as(usize, 0), d_ret.retainedEndpointCount());
    try t.expectEqual(@as(u32, 0), d_ret.total_outstanding_views);
    try t.expectEqual(@as(usize, 0), c_ret.boxes[1].returned);
}

test "RecoveringLink partial-repost faulted retired endpoint discards cleanly without harming active views" {
    const dead_c = try fake.Cluster.init(t.allocator, 2, false);
    defer dead_c.deinit();
    const live_c = try fake.Cluster.init(t.allocator, 2, false);
    defer live_c.deinit();

    var fl_dead: ReleaseFaultLink = .{ .inner = dead_c.link(0), .fail_always = true };
    var obs: DrainObserver = .{ .fresh = live_c.link(0), .identity = rdma_id };
    var obs1: DrainObserver = .{ .fresh = live_c.link(1), .identity = rdma_id };
    var d0 = lr.RecoveringLink.init(fl_dead.link(), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, obs.hooks());
    obs.watched_link = &d0;
    var d_dead1 = lr.RecoveringLink.init(dead_c.link(1), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, obs1.hooks());
    var d_live1 = lr.RecoveringLink.init(live_c.link(1), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, obs1.hooks());
    d0.enableEpochFraming(1, 0);
    d_dead1.enableEpochFraming(1, 0);
    d_live1.enableEpochFraming(1, 0);

    // Final accepted release on a retired faulted endpoint fails: no drain callback fires prematurely.
    try d_dead1.link().send(0, "dead-view");
    const v_dead = (try d0.link().next(1)).?;
    try t.expectEqualStrings("dead-view", v_dead);
    try t.expectEqual(@as(?lr.IdentityRejection, null), d0.recoverManual(live_c.link(0), rdma_id));
    try d_live1.link().send(0, "live-view");
    const v_live = (try d0.link().next(1)).?;
    try t.expectEqualStrings("live-view", v_live);
    try t.expectError(error.PeerDown, d0.link().release(1));
    try t.expectEqual(@as(u32, 0), obs.drained);
    try t.expectEqual(@as(u32, 2), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 1), dead_c.boxes[1].returned);

    // Active endpoint cannot be discarded; discarding retired faulted dead_c fires one drain and keeps v_live.
    try t.expect(!d0.discardFaultedEndpoint(live_c.link(0).ptr));
    try t.expect(d0.discardFaultedEndpoint(fl_dead.link().ptr));
    try t.expectEqual(@as(u32, 1), obs.drained);
    try t.expectEqual(@as(?*anyopaque, fl_dead.link().ptr), obs.last_drained_ptr);
    try t.expect(!obs.active_ref_on_drain);
    try t.expectEqual(@as(usize, 0), d0.retainedEndpointCount());
    try t.expectEqual(@as(u32, 1), d0.total_outstanding_views);
    try t.expectEqualStrings("live-view", v_live);
    try d0.link().release(1);
    try t.expectEqual(@as(u32, 0), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 0), live_c.boxes[1].returned);
}

test "RecoveringLink same-pointer manual recovery never fires on_endpoint_drained while views stay held" {
    const p_cluster = try fake.Cluster.init(t.allocator, 2, false);
    defer p_cluster.deinit();
    const q_cluster = try fake.Cluster.init(t.allocator, 2, false);
    defer q_cluster.deinit();

    var obs0: DrainObserver = .{ .fresh = q_cluster.link(0), .identity = rdma_id };
    var obs1: DrainObserver = .{ .fresh = q_cluster.link(1), .identity = rdma_id };
    var d0 = lr.RecoveringLink.init(p_cluster.link(0), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, obs0.hooks());
    obs0.watched_link = &d0;
    var d1 = lr.RecoveringLink.init(p_cluster.link(1), rdma_id, .{ .initial_ms = 1, .max_ms = 5 }, obs1.hooks());
    d0.enableEpochFraming(1, 0);
    d1.enableEpochFraming(1, 0);

    try d1.link().send(0, "same-ptr-A");
    d1.setEpochStep(0, 0);
    try d1.link().send(0, "same-ptr-stale-B");
    d1.setEpochStep(1, 0);
    try d1.link().send(0, "same-ptr-C");

    // Hold A on P, reject stale B on P, then re-admit same verified link P via recoverManual.
    const va = (try d0.link().next(1)).?;
    try t.expectEqualStrings("same-ptr-A", va);
    try t.expectError(error.Protocol, d0.link().next(1));
    try t.expectEqual(@as(?lr.IdentityRejection, null), d0.recoverManual(p_cluster.link(0), rdma_id));
    try t.expectEqual(@as(usize, 0), d0.retainedEndpointCount());

    // Hold C on P, then release A (draining B): on_endpoint_drained(P) MUST NOT fire while C is still held.
    const vc = (try d0.link().next(1)).?;
    try t.expectEqualStrings("same-ptr-C", vc);
    try d0.link().release(1);
    try t.expectEqualStrings("same-ptr-C", vc);
    try t.expectEqual(@as(u32, 0), obs0.drained);
    try t.expect(!obs0.active_ref_on_drain);
    try t.expectEqual(@as(u32, 1), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 1), p_cluster.boxes[1].returned);

    // Swap to distinct Q while C is held on P, reactivate P (draining idle Q), then swap to Q and drain P.
    try t.expectEqual(@as(?lr.IdentityRejection, null), d0.recoverManual(q_cluster.link(0), rdma_id));
    try t.expectEqual(@as(usize, 1), d0.retainedEndpointCount());
    try t.expectEqual(@as(u32, 0), obs0.drained);
    try t.expectEqual(@as(?lr.IdentityRejection, null), d0.recoverManual(p_cluster.link(0), rdma_id));
    try t.expectEqual(@as(usize, 0), d0.retainedEndpointCount());
    try t.expectEqual(@as(u32, 1), obs0.drained);
    try t.expectEqual(@as(?*anyopaque, q_cluster.link(0).ptr), obs0.last_drained_ptr);
    try t.expect(!obs0.active_ref_on_drain);
    try t.expectEqual(@as(?lr.IdentityRejection, null), d0.recoverManual(q_cluster.link(0), rdma_id));
    try t.expectEqual(@as(usize, 1), d0.retainedEndpointCount());
    try d0.link().release(1);
    try t.expectEqual(@as(u32, 2), obs0.drained);
    try t.expectEqual(@as(?*anyopaque, p_cluster.link(0).ptr), obs0.last_drained_ptr);
    try t.expect(!obs0.active_ref_on_drain);
    try t.expectEqual(@as(usize, 0), d0.retainedEndpointCount());
    try t.expectEqual(@as(u32, 0), d0.total_outstanding_views);
    try t.expectEqual(@as(usize, 0), p_cluster.boxes[1].returned);
}
