//! Tests for RecoveringLink per-view endpoint ownership, strict identity/communicator checks, and quarantine.
const std = @import("std");
const sr = @import("sendrecv.zig");
const fake = @import("sendrecv_fake.zig");
const vl = @import("verbs_link.zig");
const lr = @import("link_recovery.zig");
const t = std.testing;

const TrackingLink = struct {
    inner: sr.Link,
    fail_sends: u32 = 0,
    fail_err: sr.Error = error.PeerDown,
    releases: u32 = 0,

    const vtable: sr.Link.VTable = .{
        .rank = rankFn,
        .size = sizeFn,
        .send = sendFn,
        .next = nextFn,
        .release = releaseFn,
        .flush = flushFn,
    };

    fn link(self: *TrackingLink) sr.Link {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn selfPtr(ptr: *anyopaque) *TrackingLink {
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
        if (self.fail_sends > 0) {
            self.fail_sends -= 1;
            return self.fail_err;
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
        return selfPtr(ptr).inner.flush();
    }
};

const ReconnectStub = struct {
    fresh: sr.Link,
    identity: lr.EndpointIdentity,
    transient_failures: u32 = 0,
    clock_ms: u64 = 1_000,
    sleeps: [8]u64 = @splat(0),
    sleep_count: usize = 0,
    drained_ptrs: [8]*anyopaque = undefined,
    drained_count: usize = 0,

    fn hooks(self: *ReconnectStub) lr.ReconnectHooks {
        return .{
            .ctx = self,
            .reconnect = reconnectFn,
            .now_ms = nowMsFn,
            .sleep_ms = sleepMsFn,
            .on_endpoint_drained = drainedFn,
        };
    }

    fn reconnectFn(ctx: *anyopaque, _: u32) sr.Error!lr.Reconnected {
        const self: *ReconnectStub = @ptrCast(@alignCast(ctx));
        if (self.transient_failures > 0) {
            self.transient_failures -= 1;
            return error.PeerTimeout;
        }
        return .{ .link = self.fresh, .identity = self.identity };
    }

    fn nowMsFn(ctx: *anyopaque) u64 {
        const self: *ReconnectStub = @ptrCast(@alignCast(ctx));
        return self.clock_ms;
    }

    fn sleepMsFn(ctx: *anyopaque, delay_ms: u64) void {
        const self: *ReconnectStub = @ptrCast(@alignCast(ctx));
        if (self.sleep_count < self.sleeps.len) self.sleeps[self.sleep_count] = delay_ms;
        self.sleep_count += 1;
        self.clock_ms += delay_ms;
    }

    fn drainedFn(ctx: *anyopaque, retired: sr.Link) void {
        const self: *ReconnectStub = @ptrCast(@alignCast(ctx));
        if (self.drained_count < self.drained_ptrs.len) self.drained_ptrs[self.drained_count] = retired.ptr;
        self.drained_count += 1;
    }
};

const expected_rdma: lr.EndpointIdentity = .{
    .iface = "en5",
    .transport = .thunderbolt_rdma,
    .peer_id = 0x1122334455667788,
    .subnet_hash = 0xabcdef0123456789,
    .local_mtu = 4096,
    .peer_mtu = 4096,
};

test "fabric link recovery: distinct old vs new endpoints retain view ownership across swap and quarantine" {
    const cluster_a = try fake.Cluster.init(t.allocator, 2, false);
    defer cluster_a.deinit();
    const cluster_b = try fake.Cluster.init(t.allocator, 2, false);
    defer cluster_b.deinit();

    var ep_a: TrackingLink = .{ .inner = cluster_a.link(0) };
    var ep_b: TrackingLink = .{ .inner = cluster_b.link(0) };
    var stub: ReconnectStub = .{ .fresh = ep_b.link(), .identity = expected_rdma };
    var rec = lr.RecoveringLink.init(ep_a.link(), expected_rdma, .{
        .initial_ms = 50,
        .max_ms = 200,
        .max_attempts_per_op = 2,
        .max_flaps_in_window = 5,
    }, stub.hooks());

    // Deliver a message on old Cluster A and acquire its view without releasing yet.
    try cluster_a.link(1).send(0, "view-from-old-A");
    const v_old = (try rec.link().next(1)).?;
    try t.expectEqualStrings("view-from-old-A", v_old);
    try t.expectEqual(@as(u32, 1), rec.total_outstanding_views);

    // Collective-boundary recovery MUST refuse swapping while any view is still held.
    try t.expectError(error.Outstanding, rec.recoverAtBoundary());

    // Explicit endpoint swap retains old endpoint A alive until its acquired view is released.
    try rec.recoverEndpoint();
    try t.expectEqual(@as(usize, 1), rec.retainedEndpointCount());
    try t.expectEqual(@as(usize, 0), stub.drained_count);

    // Deliver a second message on new Cluster B and acquire its view too.
    try cluster_b.link(1).send(0, "view-from-new-B");
    const v_new = (try rec.link().next(1)).?;
    try t.expectEqualStrings("view-from-new-B", v_new);
    try t.expectEqual(@as(u32, 2), rec.total_outstanding_views);

    // Even after link quarantine, releasing both views routes strictly to A first, then B!
    rec.controller.state = .quarantined;
    try t.expectError(error.PeerDown, rec.link().send(1, "blocked-while-quarantined"));

    // First release frees old A's view on ep_a and fires on_endpoint_drained for ep_a!
    try rec.link().release(1);
    try t.expectEqual(@as(u32, 1), ep_a.releases);
    try t.expectEqual(@as(u32, 0), ep_b.releases);
    try t.expectEqual(@as(usize, 0), rec.retainedEndpointCount());
    try t.expectEqual(@as(usize, 1), stub.drained_count);
    try t.expectEqual(@as(*anyopaque, &ep_a), stub.drained_ptrs[0]);

    // Second release frees new B's view on ep_b while still quarantined.
    try rec.link().release(1);
    try t.expectEqual(@as(u32, 1), ep_a.releases);
    try t.expectEqual(@as(u32, 1), ep_b.releases);
    try t.expectEqual(@as(u32, 0), rec.total_outstanding_views);
}

test "fabric link recovery: strict ASCII iface, iface match, communicator rank/size, and RDMA MTU enforcement" {
    const cluster_2 = try fake.Cluster.init(t.allocator, 2, false);
    defer cluster_2.deinit();
    const cluster_4 = try fake.Cluster.init(t.allocator, 4, false);
    defer cluster_4.deinit();

    var bad_non_ascii = expected_rdma;
    bad_non_ascii.iface = "en5\xff";
    var bad_iface = expected_rdma;
    bad_iface.iface = "en6";
    var bad_id = expected_rdma;
    bad_id.peer_id = 0xdeadbeef;
    var bad_mtu = expected_rdma;
    bad_mtu.peer_mtu = 1500;
    var bad_subnet = expected_rdma;
    bad_subnet.subnet_hash = 0x0000111122223333;

    const cases = [_]struct { observed: lr.EndpointIdentity, fresh: sr.Link, want: lr.IdentityRejection }{
        .{ .observed = bad_non_ascii, .fresh = cluster_2.link(0), .want = .invalid_iface },
        .{ .observed = bad_iface, .fresh = cluster_2.link(0), .want = .iface_mismatch },
        .{ .observed = bad_id, .fresh = cluster_2.link(0), .want = .peer_id_mismatch },
        .{ .observed = bad_mtu, .fresh = cluster_2.link(0), .want = .mtu_too_small },
        .{ .observed = bad_subnet, .fresh = cluster_2.link(0), .want = .subnet_mismatch },
        .{ .observed = expected_rdma, .fresh = cluster_2.link(1), .want = .communicator_mismatch },
        .{ .observed = expected_rdma, .fresh = cluster_4.link(0), .want = .communicator_mismatch },
    };

    for (cases) |c| {
        var stub: ReconnectStub = .{ .fresh = c.fresh, .identity = c.observed };
        var rec = lr.RecoveringLink.init(cluster_2.link(0), expected_rdma, .{}, stub.hooks());
        try t.expectError(error.Protocol, rec.recoverAtBoundary());
        try t.expectEqual(lr.LinkState.quarantined, rec.controller.state);
        try t.expectEqual(c.want, rec.controller.last_rejection.?);
        try t.expectEqual(@as(u64, 1), rec.controller.stats.identity_rejections);
    }

    // Verify verbs_link.Fabric.recoveringLink constructor defaults to Thunderbolt RDMA + 4096 MTU.
    var peers = [_]?*vl.Peer{ null, null };
    var vf: vl.Fabric = .{ .me = 0, .peers = &peers };
    var stub: ReconnectStub = .{ .fresh = cluster_2.link(0), .identity = expected_rdma };
    const vrec = vf.recoveringLink("en5", expected_rdma.peer_id, expected_rdma.subnet_hash, .{}, stub.hooks(), .boundary_only);
    try t.expectEqual(lr.TransportKind.thunderbolt_rdma, vrec.controller.expected.transport);
    try t.expectEqual(@as(u32, 4096), vrec.controller.expected.local_mtu);
    try t.expectEqual(@as(u32, 0), vrec.expected_rank);
    try t.expectEqual(@as(u32, 2), vrec.expected_size);
}

test "fabric link recovery: flap storm trips quarantine circuit breaker until explicit operator reset" {
    const cluster_a = try fake.Cluster.init(t.allocator, 2, false);
    defer cluster_a.deinit();
    const cluster_b = try fake.Cluster.init(t.allocator, 2, false);
    defer cluster_b.deinit();

    var ep_a: TrackingLink = .{ .inner = cluster_a.link(0), .fail_sends = 1 };
    var stub: ReconnectStub = .{ .fresh = ep_a.link(), .identity = expected_rdma };
    var rec = lr.RecoveringLink.initMode(ep_a.link(), expected_rdma, .{
        .initial_ms = 50,
        .max_ms = 100,
        .multiplier = 2,
        .max_attempts_per_op = 2,
        .max_flaps_in_window = 2,
        .flap_window_ms = 5_000,
    }, stub.hooks(), .point_to_point);

    // First flap recovers cleanly in point-to-point mode (0 held views).
    try rec.link().send(1, "msg-1");
    try t.expectEqual(lr.LinkState.healthy, rec.controller.state);
    try t.expectEqual(@as(u64, 1), rec.controller.stats.flaps_detected);

    // Second flap inside the 5s window trips quarantine immediately.
    ep_a.fail_sends = 1;
    try t.expectError(error.PeerDown, rec.link().send(1, "msg-2"));
    try t.expectEqual(lr.LinkState.quarantined, rec.controller.state);
    try t.expectEqual(@as(u64, 1), rec.controller.stats.quarantined_events);

    // Operator reset onto distinct Cluster B restores verified traffic.
    try t.expectEqual(@as(?lr.IdentityRejection, null), rec.recoverManual(cluster_b.link(0), expected_rdma));
    try t.expectEqual(lr.LinkState.healthy, rec.controller.state);
    try rec.link().send(1, "msg-3");
    const got3 = (try cluster_b.link(1).next(0)).?;
    try t.expectEqualStrings("msg-3", got3);
    try cluster_b.link(1).release(0);
}
