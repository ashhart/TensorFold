//! Which HCA carries each stripe to each peer on `roce.zig`'s path: `roce_pair_rule.zig`'s /24 rule, agreed by all.
const std = @import("std");
const verbs = @import("roce_verbs.zig");
const layout = @import("roce_layout.zig");
const pair_rule = @import("roce_pair_rule.zig");

pub const max_hcas = verbs.max_hcas;
pub const max_world = layout.max_world;
const rule = pair_rule.Rule(max_hcas, max_world);

const Pairs = rule.Pairs;
const pairsOf = rule.pairsOf;
const plan = rule.plan;
const sameNet = pair_rule.sameNet;

/// Every peer's pairs by rank (this rank's unused), each peer with `stripes` of them: the kernel's flags a peer.
pub const Plan = rule.Plan;

/// What a refused queue pair or a failed probe warns with: on a switchless mesh each HCA reaches one peer.
pub const reach_rule = std.fmt.comptimePrint("Every rank must reach every other: on a switch or a cable the same HCA index, on a switchless mesh the HCA on each peer's /24 (TF_ROCE_HCA naming one function a port), so with at most {d} HCAs a rank reaches at most {d} peers there and a switchless mesh holds at most {d} ranks. TF_ROCE=0 keeps this quiet", .{ max_hcas, max_hcas, max_hcas + 1 });

/// Whether stripe `s` leaves on our HCA `h` toward any peer (`post` makes room on that HCA first).
pub fn uses(p: *const Plan, s: usize, h: usize) bool {
    for (p.pairs) |pp| if (s < pp.n and pp.mine[s] == h) return true;
    return false;
}

/// Every rank's plan from every rank's GIDs: the /24 pairs when they hold on every rank, else the same-numbered HCAs.
pub fn agreed(all: anytype, me: usize) Plan {
    for (0..all.len) |r| _ = planOf(all, r) catch return sameNumbered(all.len, me, all[me].n_hca);
    return planOf(all, me) catch unreachable;
}

/// What every rank's IPv4 /24 GID table proves before touching QPs or running the 5 s connect probe.
pub const Mesh = enum { full_mesh, partial_mesh, other };

/// Classifies `all` ranks' GIDs identically on every rank before QP connect or the 5 s connect probe.
pub fn classify(all: anytype) Mesh {
    if (all.len < 2 or all.len > max_world) return .other;
    var full = true;
    for (0..all.len) |r| {
        _ = planOf(all, r) catch {
            full = false;
            break;
        };
    }
    if (full) return .full_mesh;
    var any_pair = false;
    for (all, 0..) |*a, r| {
        if (a.n_hca == 0 or a.n_hca > max_hcas) return .other;
        for (a.gid[0..a.n_hca]) |g| if (!v4(g)) return .other;
        for (all[r + 1 ..]) |*b| {
            if (b.n_hca == 0 or b.n_hca > max_hcas) return .other;
            if (pairsOf(a.gid[0..a.n_hca], b.gid[0..b.n_hca]).n > 0) any_pair = true;
        }
    }
    return if (any_pair) .partial_mesh else .other;
}

/// Startup policy from `world` and `TF_ROCE`: world 2 defaults on, world 3 auto-enables on /24 mesh, 4+ needs 1.
pub const Mode = enum(u32) { off = 0, auto_mesh = 1, explicit = 2 };

/// Cross-rank agreed mode from exchanged Blob.ok tags (0=off, 1=auto_mesh, 2=explicit): strictest tag wins.
pub fn agreedMode(all: anytype) Mode {
    if (all.len < 2 or all.len > max_world) return .off;
    var out: Mode = .explicit;
    for (all) |b| {
        switch (b.ok) {
            @backingInt(Mode.explicit) => {},
            @backingInt(Mode.auto_mesh) => out = .auto_mesh,
            else => return .off,
        }
    }
    return out;
}

pub fn modeOf(world: usize, value: ?[]const u8) Mode {
    if (world < 2 or world > max_world) return .off;
    if (value) |v| {
        if (std.mem.eql(u8, v, "0")) return .off;
        if (std.mem.eql(u8, v, "1")) return .explicit;
        return if (world < 3) .explicit else .off;
    }
    return switch (world) {
        2 => .explicit,
        3 => .auto_mesh,
        else => .off,
    };
}

/// Whether `mode` proceeds to QP connect and probe given `mesh`; false falls back to NCCL in 0 ms.
pub fn admitMesh(mode: Mode, mesh: Mesh) bool {
    return switch (mode) {
        .off => false,
        .auto_mesh => mesh == .full_mesh,
        .explicit => true,
    };
}

/// Rank `me`'s /24 plan from `all[r].gid[0..all[r].n_hca]`; refused unless every GID is IPv4 (RoCE v2) and it holds.
fn planOf(all: anytype, me: usize) error{BadRecord}!Plan {
    if (all.len > max_world) return error.BadRecord;
    var per: [max_world]Pairs = @splat(.{});
    for (all, 0..) |*b, r| {
        if (b.n_hca == 0 or b.n_hca > max_hcas) return error.BadRecord;
        for (b.gid[0..b.n_hca]) |g| if (!v4(g)) return error.BadRecord;
        if (r != me) per[r] = pairsOf(all[me].gid[0..all[me].n_hca], b.gid[0..b.n_hca]);
    }
    return plan(per[0..all.len], me, all[me].n_hca);
}

/// A GID carrying an IPv4 address (::ffff:a.b.c.d), the only kind whose /24 the rule can read.
fn v4(g: [16]u8) bool {
    return std.mem.allEqual(u8, g[0..10], 0) and g[10] == 0xff and g[11] == 0xff;
}

/// The layout this path always used: every peer's stripe h from our HCA h to its HCA h.
pub fn sameNumbered(world: usize, me: usize, n_hca: u32) Plan {
    var out: Plan = .{ .stripes = n_hca };
    for (0..world) |r| if (r != me) {
        out.pairs[r].n = n_hca;
        for (0..n_hca) |h| {
            out.pairs[r].mine[h] = @intCast(h);
            out.pairs[r].theirs[h] = @intCast(h);
        }
    };
    return out;
}

const t = std.testing;

/// What a rank's record brings to the plan (`roce.zig`'s Blob carries the same two fields).
const Rec = struct { n_hca: u32 = 2, gid: [max_hcas][16]u8 };

fn gid(a: u8, b: u8, c: u8, d: u8) [16]u8 {
    return .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, a, b, c, d };
}

fn expectSameNumbered(all: []const Rec) !void {
    for (0..all.len) |me| try t.expectEqualDeep(sameNumbered(all.len, me, all[me].n_hca), agreed(all, me));
}

// HCA 0 is port 0's function, HCA 1 port 1's; cables 0-1, 1-2 and 2-0 are each their own /24 (third octet 20, 21, 22)
const tri = [3]Rec{
    .{ .gid = .{ gid(10, 41, 22, 1), gid(10, 41, 20, 1) } },
    .{ .gid = .{ gid(10, 41, 20, 2), gid(10, 41, 21, 2) } },
    .{ .gid = .{ gid(10, 41, 21, 3), gid(10, 41, 22, 3) } },
};

test "a switch, two rails and two ranks on cables keep the same-numbered HCAs: queue pairs, flags and kernel stride" {
    var sw: [4]Rec = undefined;
    for (&sw, 0..) |*r, i| r.* = .{ .gid = .{ gid(192, 0, 2, @intCast(10 + 2 * i)), gid(192, 0, 2, @intCast(11 + 2 * i)) } };
    try expectSameNumbered(&sw);
    var rails: [4]Rec = undefined;
    for (&rails, 0..) |*r, i| r.* = .{ .gid = .{ gid(198, 51, 100, @intCast(10 + i)), gid(198, 51, 101, @intCast(10 + i)) } };
    try expectSameNumbered(&rails);
    try expectSameNumbered(&.{ .{ .gid = .{ gid(10, 9, 0, 1), gid(10, 9, 1, 1) } }, .{ .gid = .{ gid(10, 9, 0, 2), gid(10, 9, 1, 2) } } });
    const one = [2]Rec{ .{ .n_hca = 1, .gid = .{ gid(10, 9, 0, 1), @splat(0) } }, .{ .n_hca = 1, .gid = .{ gid(10, 9, 0, 2), @splat(0) } } };
    try expectSameNumbered(&one);
    // stripes equal n_hca and stripe h is HCA h, so the flag offsets and the kernel's stride are the old ones
    const p = agreed(&sw, 1);
    const l = layout.Layout.of(64 << 10, 4);
    try t.expectEqual(@as(u32, 2), p.stripes);
    for (0..4) |r| if (r != 1) for (0..p.stripes) |s| {
        const q = layout.peerIndex(1, r);
        try t.expectEqual(l.flagAt(1, q, p.pairs[r].mine[s], 2), l.flagAt(1, q, s, p.stripes));
    };
    for (0..2) |s| for (0..2) |h| try t.expectEqual(s == h, uses(&p, s, h));
}

test "a switchless triangle of GB10s, the same names everywhere, each cable a port 0 to a port 1: a stripe a peer" {
    for (0..3) |me| {
        // the same-numbered layout cannot connect it: some peer's same-numbered HCA is on another cable
        const old = sameNumbered(3, me, 2);
        var crossed = false;
        for (0..3) |r| if (r != me) for (0..2) |s| {
            crossed = crossed or !sameNet(tri[me].gid[old.pairs[r].mine[s]], tri[r].gid[old.pairs[r].theirs[s]]);
        };
        try t.expect(crossed);
        const p = agreed(&tri, me);
        try t.expectEqual(@as(u32, 1), p.stripes);
        for (0..3) |r| if (r != me) {
            const s = p.pairs[r];
            try t.expect(sameNet(tri[me].gid[s.mine[0]], tri[r].gid[s.theirs[0]]));
            // the peer's plan uses the same cable from its end
            const back = agreed(&tri, r).pairs[me];
            try t.expectEqual(s.mine[0], back.theirs[0]);
            try t.expectEqual(s.theirs[0], back.mine[0]);
        };
        // stripe 0 leaves on both HCAs, one peer each
        try t.expect(uses(&p, 0, 0) and uses(&p, 0, 1));
    }
}

test "a ring of four and a plan one rank alone could keep stay same-numbered on every rank, as does an IPv6 GID" {
    // rank r's HCA 0 is cabled to rank r + 1's HCA 1: the far ranks share no cable, so the probe then keeps NCCL
    var ring: [4]Rec = undefined;
    for (&ring, 0..) |*r, i| r.* = .{ .gid = .{ gid(10, 41, @intCast(i), 1), gid(10, 41, @intCast((i + 3) % 4), 2) } };
    try expectSameNumbered(&ring);
    // rank 0 reaches both peers on its own cables, but ranks 1 and 2 share none: rank 0 alone must not pair by /24
    const lone = [3]Rec{
        .{ .gid = .{ gid(10, 7, 1, 1), gid(10, 7, 2, 1) } },
        .{ .gid = .{ gid(10, 7, 1, 2), gid(10, 7, 3, 2) } },
        .{ .gid = .{ gid(10, 7, 2, 3), gid(10, 7, 4, 3) } },
    };
    _ = try planOf(&lone, 0);
    try t.expectError(error.BadRecord, planOf(&lone, 1));
    try expectSameNumbered(&lone);
    // the triangle again, with one GID that is not IPv4 (TF_ROCE_GID_INDEX naming another entry): no /24 to read
    var six = tri;
    six[2].gid[1][10] = 0;
    try expectSameNumbered(&six);
}

test "TF_ROCE_HCA past max_hcas names is refused by name instead of cut, and NCCL_IB_HCA is left to NCCL" {
    const environment = @import("sys").environment;
    try t.expectEqual(@as(u64, max_hcas), environment.rule("TF_ROCE_HCA").max);
    try t.expectEqual(@as(?u64, 2), try environment.parse("TF_ROCE_HCA", "rocep1s0f0,rocep1s0f1"));
    try t.expectError(error.InvalidEnvironment, environment.parse("TF_ROCE_HCA", "rocep1s0f0,roceP2p1s0f0,rocep1s0f1"));
    var names: [max_hcas][64]u8 = undefined;
    var lens: [max_hcas]usize = undefined;
    try t.expectEqual(@as(u32, 2), try verbs.hcaNames("a,b,c,d", &names, &lens));
}

test "the reach rule names how many peers and ranks max_hcas allows a switchless mesh" {
    try t.expect(std.mem.indexOf(u8, reach_rule, "with at most 2 HCAs a rank reaches at most 2 peers there") != null);
    try t.expect(std.mem.indexOf(u8, reach_rule, "a switchless mesh holds at most 3 ranks") != null);
}

test "classify and admitMesh auto-enable 3-Spark triangles, skip non-mesh auto_mesh in 0 ms, and preserve explicit TF_ROCE=1" {
    // 3-Spark switchless triangle, switched 4-rank, and dual-rail fabrics classify as full /24 meshes.
    try t.expectEqual(Mesh.full_mesh, classify(&tri));
    var sw: [4]Rec = undefined;
    for (&sw, 0..) |*r, i| r.* = .{ .gid = .{ gid(192, 0, 2, @intCast(10 + 2 * i)), gid(192, 0, 2, @intCast(11 + 2 * i)) } };
    try t.expectEqual(Mesh.full_mesh, classify(&sw));
    var rails: [3]Rec = undefined;
    for (&rails, 0..) |*r, i| r.* = .{ .gid = .{ gid(198, 51, 100, @intCast(10 + i)), gid(198, 51, 101, @intCast(10 + i)) } };
    try t.expectEqual(Mesh.full_mesh, classify(&rails));
    // 4-Spark ring and broken 3-Spark chain are partial_mesh (auto_mesh skips in 0 ms; explicit probes).
    var ring: [4]Rec = undefined;
    for (&ring, 0..) |*r, i| r.* = .{ .gid = .{ gid(10, 41, @intCast(i), 1), gid(10, 41, @intCast((i + 3) % 4), 2) } };
    try t.expectEqual(Mesh.partial_mesh, classify(&ring));
    const broken = [3]Rec{
        .{ .gid = .{ gid(10, 7, 1, 1), gid(10, 7, 2, 1) } },
        .{ .gid = .{ gid(10, 7, 1, 2), gid(10, 7, 3, 2) } },
        .{ .gid = .{ gid(10, 7, 2, 3), gid(10, 7, 4, 3) } },
    };
    try t.expectEqual(Mesh.partial_mesh, classify(&broken));
    // Routed two-leaf world=4 (ranks 0-1 on 10.1.x, 2-3 on 10.2.x) is partial_mesh; explicit TF_ROCE=1 probes.
    const two_leaf = [4]Rec{
        .{ .gid = .{ gid(10, 1, 0, 1), gid(10, 1, 1, 1) } },
        .{ .gid = .{ gid(10, 1, 0, 2), gid(10, 1, 1, 2) } },
        .{ .gid = .{ gid(10, 2, 0, 1), gid(10, 2, 1, 1) } },
        .{ .gid = .{ gid(10, 2, 0, 2), gid(10, 2, 1, 2) } },
    };
    try expectSameNumbered(&two_leaf);
    try t.expectEqual(Mesh.partial_mesh, classify(&two_leaf));
    try t.expect(admitMesh(.explicit, classify(&two_leaf)));
    try t.expect(!admitMesh(.auto_mesh, classify(&two_leaf)));
    try t.expect(!admitMesh(.off, classify(&two_leaf)));
    // Disjoint L3-routed /24s and IPv6 GIDs classify as .other: allowed under explicit TF_ROCE=1, skipped by auto_mesh.
    const routed = [3]Rec{
        .{ .gid = .{ gid(10, 1, 0, 1), gid(10, 1, 1, 1) } },
        .{ .gid = .{ gid(10, 2, 0, 1), gid(10, 2, 1, 1) } },
        .{ .gid = .{ gid(10, 3, 0, 1), gid(10, 3, 1, 1) } },
    };
    try t.expectEqual(Mesh.other, classify(&routed));
    var v6 = tri;
    v6[2].gid[1][10] = 0;
    try t.expectEqual(Mesh.other, classify(&v6));
    // Startup policy matrix across worlds 1..max_world+1 and TF_ROCE values.
    try t.expectEqual(Mode.off, modeOf(1, null));
    try t.expectEqual(Mode.off, modeOf(1, "1"));
    try t.expectEqual(Mode.explicit, modeOf(2, null));
    try t.expectEqual(Mode.explicit, modeOf(2, "1"));
    try t.expectEqual(Mode.off, modeOf(2, "0"));
    try t.expectEqual(Mode.auto_mesh, modeOf(3, null));
    try t.expectEqual(Mode.off, modeOf(3, "0"));
    try t.expectEqual(Mode.off, modeOf(3, ""));
    try t.expectEqual(Mode.explicit, modeOf(3, "1"));
    try t.expectEqual(Mode.off, modeOf(4, null));
    try t.expectEqual(Mode.off, modeOf(4, "0"));
    try t.expectEqual(Mode.explicit, modeOf(4, "1"));
    try t.expectEqual(Mode.off, modeOf(5, null));
    try t.expectEqual(Mode.explicit, modeOf(5, "1"));
    try t.expectEqual(Mode.off, modeOf(max_world, null));
    try t.expectEqual(Mode.explicit, modeOf(max_world, "1"));
    try t.expectEqual(Mode.off, modeOf(max_world + 1, "1"));
    // Admission matrix: auto_mesh needs full_mesh; explicit always probes; off rejects all.
    try t.expect(admitMesh(.auto_mesh, .full_mesh));
    try t.expect(!admitMesh(.auto_mesh, .partial_mesh));
    try t.expect(!admitMesh(.auto_mesh, .other));
    try t.expect(admitMesh(.explicit, .full_mesh));
    try t.expect(admitMesh(.explicit, .partial_mesh));
    try t.expect(admitMesh(.explicit, .other));
    for ([_]Mesh{ .full_mesh, .partial_mesh, .other }) |m| try t.expect(!admitMesh(.off, m));
}

test "agreedMode prevents 3-rank asymmetric TF_ROCE deadlock on non-mesh topologies" {
    const Tag = struct { ok: u32 };
    // Asymmetric TF_ROCE (rank 0 explicit=2, ranks 1-2 auto_mesh=1): agreedMode=.auto_mesh so non-mesh falls back.
    const asym = [_]Tag{ .{ .ok = 2 }, .{ .ok = 1 }, .{ .ok = 1 } };
    const got = agreedMode(&asym);
    try t.expectEqual(Mode.auto_mesh, got);
    try t.expect(!admitMesh(got, .other));
    try t.expect(!admitMesh(got, .partial_mesh));
    try t.expect(admitMesh(got, .full_mesh));
    // All ranks explicit (2) preserves explicit admission on routed and partial_mesh fabrics; off/invalid forces .off.
    const all_exp = [_]Tag{ .{ .ok = 2 }, .{ .ok = 2 }, .{ .ok = 2 } };
    try t.expectEqual(Mode.explicit, agreedMode(&all_exp));
    try t.expect(admitMesh(agreedMode(&all_exp), .other));
    try t.expect(admitMesh(agreedMode(&all_exp), .partial_mesh));
    try t.expectEqual(Mode.off, agreedMode(&[_]Tag{ .{ .ok = 2 }, .{ .ok = 0 }, .{ .ok = 2 } }));
    try t.expectEqual(Mode.off, agreedMode(&[_]Tag{ .{ .ok = 2 }, .{ .ok = 3 }, .{ .ok = 2 } }));
    try t.expectEqual(Mode.off, agreedMode(&[_]Tag{.{ .ok = 2 }}));
}
