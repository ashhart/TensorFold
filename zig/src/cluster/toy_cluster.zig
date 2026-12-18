//! In-process toy clusters for tests: rank 0 leads in the caller's thread, the others follow on threads.
const std = @import("std");
const fabric = @import("fabric");
const exchange = @import("exchange.zig");
const round = @import("round.zig");
const toy = @import("toy.zig");
const backend = @import("backend.zig");
const fabric_link = @import("fabric_link.zig");

/// How the ranks compute and exchange: every variant but `naive` gives the same bits.
pub const Variant = struct {
    naive: bool = false,
    split_sums: bool = false,
    by_streams: bool = false,
    fabric: bool = false,
    /// Thunderbolt's two-sided links (the fabric's fake, messages delivered in random interleavings by a pump thread).
    two_sided: bool = false,
    split_experts: bool = false,
};

pub fn shardOf(r: *toy.Rank) backend.Shard {
    return .{ .ptr = r, .vtable = &.{ .forward = forward, .keep = keep, .release = release, .vocab = vocab } };
}

fn forward(ptr: *anyopaque, a: std.mem.Allocator, x: exchange.Exchange, rows: []const round.Row, logits: ?[]f32) anyerror!void {
    const r: *toy.Rank = @ptrCast(@alignCast(ptr));
    return r.forward(a, x, rows, logits);
}

fn keep(ptr: *anyopaque, slot: u32, len: u32) void {
    const r: *toy.Rank = @ptrCast(@alignCast(ptr));
    r.keep(slot, len);
}

fn release(ptr: *anyopaque, slot: u32) void {
    const r: *toy.Rank = @ptrCast(@alignCast(ptr));
    r.release(slot);
}

fn vocab(ptr: *anyopaque) u32 {
    const r: *toy.Rank = @ptrCast(@alignCast(ptr));
    return r.w.dims.vocab;
}

pub const Cluster = struct {
    gpa: std.mem.Allocator,
    mem: *exchange.Mem,
    fab: ?*fabric.fake.Cluster = null,
    links: []fabric_link.Link = &.{},
    sr: ?*fabric.sendrecv_fake.Cluster = null,
    next_sr: ?*fabric.sendrecv_fake.Cluster = null,
    ctrl_sr: ?*fabric.sendrecv_fake.Cluster = null,
    rec_ctx: []ToyRecCtx = &.{},
    rec_data: []fabric.link_recovery.RecoveringLink = &.{},
    rec_ctrl: []fabric.link_recovery.RecoveringLink = &.{},
    sides: []fabric_link.TwoSided = &.{},
    pump: ?std.Thread = null,
    stop: std.atomic.Value(bool) = .init(false),
    ranks: []toy.Rank,
    threads: []std.Thread,
    leader: backend.Leader,

    fn endpoint(c: *Cluster, r: u32) exchange.Exchange {
        if (c.sr != null) return c.sides[r].steps();
        return if (c.fab != null) c.links[r].steps() else c.mem.endpoint(r);
    }

    pub fn init(gpa: std.mem.Allocator, w: *const toy.Weights, n: u32, v: Variant) !*Cluster {
        const c = try gpa.create(Cluster);
        c.* = .{ .gpa = gpa, .mem = try exchange.Mem.init(gpa, n), .ranks = &.{}, .threads = &.{}, .leader = undefined };
        if (v.fabric) {
            const layout = fabric_link.Layout.init(n, 1 << 20, 4096);
            c.fab = try fabric.fake.Cluster.init(gpa, n, layout.total, .immediate, null);
            c.links = try gpa.alloc(fabric_link.Link, n);
            for (c.links, 0..) |*l, i| l.* = try fabric_link.Link.init(gpa, c.fab.?.endpoint(@intCast(i)), layout);
        }
        if (v.two_sided) {
            c.sr = try fabric.sendrecv_fake.Cluster.init(gpa, n, true);
            c.ctrl_sr = try fabric.sendrecv_fake.Cluster.init(gpa, n, false);
            c.rec_ctx = try gpa.alloc(ToyRecCtx, n);
            c.rec_data = try gpa.alloc(fabric.link_recovery.RecoveringLink, n);
            c.rec_ctrl = try gpa.alloc(fabric.link_recovery.RecoveringLink, n);
            c.sides = try gpa.alloc(fabric_link.TwoSided, n);
            for (0..n) |i| {
                const id = toyIdentity(@intCast(i));
                c.rec_ctx[i] = .{ .cluster = c, .rank = @intCast(i) };
                const hooks = c.rec_ctx[i].hooks();
                c.rec_data[i] = fabric.link_recovery.RecoveringLink.init(c.sr.?.link(@intCast(i)), id, .{ .initial_ms = 1, .max_ms = 5 }, hooks);
                c.rec_ctrl[i] = fabric.link_recovery.RecoveringLink.initMode(c.ctrl_sr.?.link(@intCast(i)), id, .{}, hooks, .point_to_point);
                c.sides[i] = fabric_link.TwoSided.initRecovering(&c.rec_data[i], &c.rec_ctrl[i]);
            }
            c.pump = try std.Thread.spawn(.{}, fabric.sendrecv_fake.Cluster.pump, .{ c.sr.?, &c.stop });
        }
        c.ranks = try gpa.alloc(toy.Rank, n);
        for (c.ranks, 0..) |*r, i| {
            r.* = try toy.Rank.init(gpa, w, @intCast(i), n);
            r.naive = v.naive;
            r.split_sums = v.split_sums;
            r.by_streams = v.by_streams;
            r.split_experts = v.split_experts;
        }
        c.threads = try gpa.alloc(std.Thread, n - 1);
        for (c.threads, 1..) |*t, i| t.* = try std.Thread.spawn(.{}, follow, .{ gpa, c.endpoint(@intCast(i)), &c.ranks[i] });
        c.leader = .{ .gpa = gpa, .x = c.endpoint(0), .shard = shardOf(&c.ranks[0]) };
        return c;
    }

    fn follow(gpa: std.mem.Allocator, x: exchange.Exchange, r: *toy.Rank) void {
        backend.follow(gpa, x, shardOf(r)) catch |err| std.debug.panic("follower: {s}", .{@errorName(err)});
    }

    pub fn deinit(c: *Cluster) void {
        const gpa = c.gpa;
        c.leader.stop() catch unreachable;
        for (c.threads) |t| t.join();
        c.leader.deinit();
        for (c.ranks) |*r| r.deinit();
        gpa.free(c.ranks);
        gpa.free(c.threads);
        c.mem.deinit();
        for (c.links) |*l| l.deinit();
        if (c.fab) |f| {
            gpa.free(c.links);
            f.deinit();
        }
        if (c.sr) |f| {
            c.stop.store(true, .release);
            c.pump.?.join();
            gpa.free(c.sides);
            gpa.free(c.rec_data);
            gpa.free(c.rec_ctrl);
            gpa.free(c.rec_ctx);
            if (c.next_sr) |nf| nf.deinit();
            if (c.ctrl_sr) |cf| cf.deinit();
            f.deinit();
        }
        gpa.destroy(c);
    }
};

fn toyIdentity(rank: u32) fabric.link_recovery.EndpointIdentity {
    return .{
        .iface = "tb0",
        .transport = .thunderbolt_rdma,
        .peer_id = @as(u64, rank) + 1,
        .subnet_hash = 0x74_6f_79_32,
        .local_mtu = 4096,
        .peer_mtu = 4096,
    };
}

const ToyRecCtx = struct {
    cluster: *Cluster,
    rank: u32,

    fn hooks(self: *ToyRecCtx) fabric.link_recovery.ReconnectHooks {
        return .{ .ctx = self, .reconnect = reconnectFn, .now_ms = nowMsFn, .sleep_ms = sleepMsFn };
    }
    fn reconnectFn(ctx: *anyopaque, _: u32) fabric.sendrecv.Error!fabric.link_recovery.Reconnected {
        const self: *ToyRecCtx = @ptrCast(@alignCast(ctx));
        const fresh = self.cluster.next_sr orelse return error.PeerDown;
        return .{ .link = fresh.link(self.rank), .identity = toyIdentity(self.rank) };
    }
    fn nowMsFn(_: *anyopaque) u64 {
        return fabric.words.nowNs() / std.time.ns_per_ms;
    }
    fn sleepMsFn(_: *anyopaque, _: u64) void {}
};
