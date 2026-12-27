//! `roce_pick` on four ranks over a real bootstrap: a switchless relay ring, the same ring without the relay, a switch.
const std = @import("std");
const pick = @import("roce_pick.zig");
const rv = @import("roce_verbs.zig");
const bootstrap = @import("bootstrap.zig");
const sock = @import("sock.zig");
const topology = @import("roce_relay_topology.zig");
const Config = @import("config.zig").Config;

const timeout_ns = 10 * std.time.ns_per_s;

fn port(name: []const u8, ipv4: ?[4]u8) rv.Port {
    var p: rv.Port = .{ .active = ipv4 != null, .ethernet = true, .ipv4 = ipv4 };
    p.spec.name_len = @intCast(name.len);
    @memcpy(p.spec.name[0..name.len], name);
    p.spec.gid = 3;
    return p;
}

/// Rank r of the ring 0-1-2-3-0: port f0 cabled to rank r+1 (link r), f1 to rank r+3; functions on 10.41.L, 10.42.L.
fn ringHost(r: u8) [4]rv.Port {
    const next = r;
    const prev = (r + 3) % 4;
    return .{
        port("rocep1s0f0", .{ 10, 41, next, r + 1 }),
        port("rocep1s0f1", .{ 10, 41, prev, r + 1 }),
        port("roceP2p1s0f0", .{ 10, 42, next, r + 1 }),
        port("roceP2p1s0f1", .{ 10, 42, prev, r + 1 }),
    };
}

fn ring() [4][4]rv.Port {
    return .{ ringHost(0), ringHost(1), ringHost(2), ringHost(3) };
}

/// Four Sparks on one switch: port f0's functions on its two /24s, port f1 down.
fn switchHost(r: u8) [4]rv.Port {
    return .{
        port("rocep1s0f0", .{ 10, 41, 9, r + 1 }),
        port("rocep1s0f1", null),
        port("roceP2p1s0f0", .{ 10, 42, 9, r + 1 }),
        port("roceP2p1s0f1", null),
    };
}

/// One rank's `selectFrom` (rank 0 accepts on `l`): the pick and its devices, or the error.
const Rank = struct {
    specs: [rv.max_hcas]rv.HcaSpec = undefined,
    got: pick.Pick = .{ .n = 0, .shared = false },
    err: ?anyerror = null,
    line_buf: [pick.list_bytes + 16]u8 = undefined,
    name_buf: [pick.list_bytes]u8 = undefined,

    fn run(r: *Rank, cfg: Config, l: ?sock.Fd, ports: []const rv.Port) void {
        var b = (if (l) |fd| bootstrap.Bootstrap.acceptOn(fd, 4, timeout_ns) else bootstrap.Bootstrap.open(cfg)) catch |e| {
            r.err = e;
            return;
        };
        defer b.close();
        r.got = pick.selectFrom(cfg, &b, ports, &r.specs) catch |e| {
            r.err = e;
            return;
        };
    }

    fn names(r: *Rank) []const u8 {
        return pick.joinNames(r.specs[0..r.got.n], false, &r.name_buf) catch unreachable;
    }

    fn line(r: *Rank) pick.HcaError![]const u8 {
        return pick.hcaLine(r.got, &r.specs, &r.line_buf);
    }
};

/// Every rank's `selectFrom` at once over a four-rank bootstrap; `base` is each rank's settings before rank and world.
fn pickAll(base: [4]Config, hosts: *const [4][4]rv.Port, ranks: *[4]Rank) !void {
    const l = try bootstrap.testListener();
    defer sock.close(l.fd);
    ranks.* = @splat(.{});
    var threads: [3]std.Thread = undefined;
    var started: usize = 0;
    defer for (threads[0..started]) |t| t.join();
    for (&threads, 1..) |*t, r| {
        var c = base[r];
        c.world = 4;
        c.rank = @intCast(r);
        c.link_port = l.port;
        c.connect_timeout_ns = timeout_ns;
        t.* = try std.Thread.spawn(.{}, Rank.run, .{ &ranks[r], c, null, &hosts[r] });
        started = r;
    }
    var c0 = base[0];
    c0.world = 4;
    c0.rank = 0;
    ranks[0].run(c0, l.fd, &hosts[0]);
    for (threads) |t| t.join();
    started = 0;
    for (ranks) |r| if (r.err) |e| return e;
}

fn gidOf(host: []const rv.Port, s: rv.HcaSpec) ![16]u8 {
    for (host) |p| if (std.mem.eql(u8, p.spec.name[0..p.spec.name_len], s.name[0..s.name_len])) {
        var g: [16]u8 = @splat(0);
        g[10] = 0xff;
        g[11] = 0xff;
        g[12..16].* = p.ipv4 orelse return error.TestUnexpectedResult;
        return g;
    };
    return error.TestUnexpectedResult;
}

/// The relay wire's record fields its topology check reads; only the picked devices' GIDs vary.
const Record = struct {
    magic: u32 = topology.magic,
    world: u32 = 4,
    rank: u32,
    n_hca: u32 = 2,
    region: u64 = 1 << 20,
    region_len: u64 = 1 << 16,
    slot_bytes: u64 = 1 << 12,
    gid: [2][16]u8,
    qpn: [2][4]u32 = @splat(@splat(1)),
    rkey: [2]u32 = @splat(1),
};

const relay: [4]Config = @splat(.{ .roce_relay = true });
const mesh: [4]Config = @splat(.{});

test "four-rank relay ring: each rank picks one port toward each neighbour, the opposite rank on no /24 of ours" {
    const hosts = ring();
    var ranks: [4]Rank = undefined;
    try pickAll(relay, &hosts, &ranks);
    const want = [4][]const u8{ "rocep1s0f0,rocep1s0f1", "rocep1s0f1,rocep1s0f0", "rocep1s0f1,rocep1s0f0", "rocep1s0f0,rocep1s0f1" };
    for (&ranks, want) |*r, w| {
        try std.testing.expect(r.got.shared and !r.got.explicit);
        try std.testing.expectEqualStrings(w, r.names());
        var expect_line: [64]u8 = undefined;
        try std.testing.expectEqualStrings(try std.fmt.bufPrint(&expect_line, "NCCL_IB_HCA={s}\n", .{w}), try r.line());
    }
    // the relay wire's own topology check takes these picks: one HCA pair to each neighbour, none to the opposite
    var records: [4]Record = undefined;
    for (&records, &ranks, 0..) |*rec, *r, i| {
        rec.* = .{ .rank = @intCast(i), .gid = .{ try gidOf(&hosts[i], r.specs[0]), try gidOf(&hosts[i], r.specs[1]) } };
    }
    for (0..4) |me| {
        const p = try topology.plan(&records, @intCast(me));
        try std.testing.expectEqual(@as(u32, 0), p.pairs[(me + 2) % 4].n);
        try std.testing.expectEqual(@as(u32, 1), p.pairs[(me + 1) % 4].n);
        try std.testing.expectEqual(@as(u32, 1), p.pairs[(me + 3) % 4].n);
    }
}

test "four-rank ring without the relay: the opposite rank on no /24 still refuses every rank's pick" {
    const hosts = ring();
    var ranks: [4]Rank = undefined;
    try pickAll(mesh, &hosts, &ranks);
    for (&ranks) |*r| {
        try std.testing.expect(!r.got.shared);
        try std.testing.expectEqualStrings("rocep1s0f0,rocep1s0f1", r.names());
        try std.testing.expectError(error.NoSharedSubnet, r.line());
    }
}

test "broken relay ring: a direct neighbour on no shared /24 refuses both its ends; an explicit list still wins" {
    var hosts = ring();
    // rank 1's port f1 (toward rank 0) on other /24s: rank 0 loses its next neighbour, rank 1 its previous one
    hosts[1][1].ipv4 = .{ 10, 43, 0, 2 };
    hosts[1][3].ipv4 = .{ 10, 44, 0, 2 };
    var ranks: [4]Rank = undefined;
    try pickAll(relay, &hosts, &ranks);
    for ([_]usize{ 0, 1 }) |i| {
        try std.testing.expect(!ranks[i].got.shared);
        try std.testing.expectError(error.NoSharedSubnet, ranks[i].line());
    }
    try std.testing.expectEqualStrings("NCCL_IB_HCA=rocep1s0f1,rocep1s0f0\n", try ranks[2].line());
    try std.testing.expectEqualStrings("NCCL_IB_HCA=rocep1s0f0,rocep1s0f1\n", try ranks[3].line());
    // TF_TP_ROCE_HCA on both broken ends: their lists as given, while every rank still sends its ports
    var named = relay;
    named[0].roce_hca = "rocep1s0f0:3,rocep1s0f1:3";
    named[1].roce_hca = "rocep1s0f0:3";
    try pickAll(named, &hosts, &ranks);
    try std.testing.expect(ranks[0].got.explicit and ranks[1].got.explicit);
    try std.testing.expectEqualStrings("NCCL_IB_HCA=rocep1s0f0,rocep1s0f1\n", try ranks[0].line());
    try std.testing.expectEqualStrings("NCCL_IB_HCA=rocep1s0f0\n", try ranks[1].line());
    try std.testing.expectEqualStrings("NCCL_IB_HCA=rocep1s0f1,rocep1s0f0\n", try ranks[2].line());
}

test "four ranks on a switch: the relay setting picks the same two shared ports as without it" {
    const hosts: [4][4]rv.Port = .{ switchHost(0), switchHost(1), switchHost(2), switchHost(3) };
    for ([_][4]Config{ relay, mesh }) |base| {
        var ranks: [4]Rank = undefined;
        try pickAll(base, &hosts, &ranks);
        for (&ranks) |*r| {
            try std.testing.expect(r.got.shared);
            try std.testing.expectEqualStrings("NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0\n", try r.line());
        }
    }
}
