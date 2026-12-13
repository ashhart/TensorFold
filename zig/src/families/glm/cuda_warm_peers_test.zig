//! The production warm-up posts through fake NCCL: topology, offsets, selectors and failure closure.
const std = @import("std");
const cuda = @import("cuda");
const warm = @import("cuda_warm_peers.zig");
const ranks = @import("cuda_ranks.zig");
const t = std.testing;

const Fake = struct {
    const Kind = enum { start, end, send, recv, gather, bcast };
    const Call = struct { kind: Kind, peer: usize = 0, pointer: u64 = 0, bytes: usize = 0, to: u64 = 0, comm: usize = 0 };
    var calls: [64]Call = undefined;
    var count: usize = 0;
    var fail: ?usize = null;
    var end_fails = false;
    var mode: ?[]const u8 = null;

    fn note(c: Call) cuda.nccl.Result {
        calls[count] = c;
        count += 1;
        return if (fail == count - 1 or (end_fails and c.kind == .end)) 1 else 0;
    }
    fn start() callconv(.c) cuda.nccl.Result {
        return note(.{ .kind = .start });
    }
    fn end() callconv(.c) cuda.nccl.Result {
        return note(.{ .kind = .end });
    }
    fn send(ptr: u64, n: usize, _: cuda.nccl.DataType, peer: c_int, _: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        return note(.{ .kind = .send, .peer = @intCast(peer), .pointer = ptr, .bytes = n });
    }
    fn recv(ptr: u64, n: usize, _: cuda.nccl.DataType, peer: c_int, _: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        return note(.{ .kind = .recv, .peer = @intCast(peer), .pointer = ptr, .bytes = n });
    }
    fn allGather(mine: u64, all: u64, n: usize, _: cuda.nccl.DataType, _: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        return note(.{ .kind = .gather, .pointer = mine, .bytes = n, .to = all });
    }
    fn bcast(src: u64, dst: u64, n: usize, _: cuda.nccl.DataType, root: c_int, comm: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        return note(.{ .kind = .bcast, .peer = @intCast(root), .pointer = src, .bytes = n, .to = dst, .comm = @intFromPtr(comm) });
    }
    const links: cuda.ring_links.Links = .{ .prev = @ptrFromInt(0x10), .next = @ptrFromInt(0x20) };
    fn group(rank: usize, world: usize) cuda.tp_group.Group {
        var api: cuda.nccl.Api = undefined;
        api.ncclGroupStart = start;
        api.ncclGroupEnd = end;
        api.ncclSend = send;
        api.ncclRecv = recv;
        api.ncclAllGather = allGather;
        api.ncclBroadcast = bcast;
        return .{ .rank = rank, .world = world, .comm = null, .lib = .{ .lib = undefined, .api = api } };
    }
    fn reset() void {
        count = 0;
        fail = null;
        end_fails = false;
    }
    fn get(name: [:0]const u8) ?[]const u8 {
        return if (std.mem.eql(u8, name, "TF_GLM_PREFILL_REDUCE")) mode else null;
    }
    fn run(g: *const cuda.tp_group.Group, peers: warm.Peers) !void {
        try warm.post(g, .{ .d = undefined, .handle = null }, 0x4000, peers);
    }
};

const posting = [_]warm.Peers{ .every, .neighbours };

test "GLM warm peers: ring has only neighbours, direct has every peer, all postings match and buffers stay distinct" {
    for (2..9) |world| for (posting) |peers| {
        const ring = peers == .neighbours;
        var sends: [8][8]u8 = @splat(@splat(0));
        var recvs: [8][8]u8 = @splat(@splat(0));
        for (0..world) |rank| {
            const g = Fake.group(rank, world);
            Fake.reset();
            try Fake.run(&g, peers);
            const n = if (ring) @min(world - 1, 2) else world - 1;
            try t.expectEqual(2 + 2 * n, Fake.count);
            try t.expectEqual(Fake.Kind.start, Fake.calls[0].kind);
            try t.expectEqual(Fake.Kind.end, Fake.calls[Fake.count - 1].kind);
            for (Fake.calls[1 .. Fake.count - 1]) |c| {
                try t.expect(c.peer != rank and c.peer < world);
                if (ring) try t.expect(c.peer == (rank + 1) % world or c.peer == (rank + world - 1) % world);
                try t.expectEqual(@as(usize, 4 << 20), c.bytes);
                switch (c.kind) {
                    .send => {
                        sends[rank][c.peer] += 1;
                        try t.expectEqual(@as(u64, 0x4000 + c.peer * warm.bytes), c.pointer);
                    },
                    .recv => {
                        recvs[rank][c.peer] += 1;
                        try t.expectEqual(@as(u64, 0x4000 + (world + c.peer) * warm.bytes), c.pointer);
                    },
                    else => return error.UnexpectedGroup,
                }
            }
        }
        for (0..world) |rank| for (0..world) |peer| {
            try t.expect(sends[rank][peer] <= 1);
            try t.expectEqual(sends[rank][peer], recvs[peer][rank]);
            const wanted = peer != rank and (!ring or peer == (rank + 1) % world or peer == (rank + world - 1) % world);
            try t.expectEqual(@as(u8, @intFromBool(wanted)), sends[rank][peer]);
        };
    };
}

test "GLM warm peers: gather posts no send or receive, one all-gather of every rank's 4 MiB into the buffer's head" {
    for (2..9) |world| for (0..world) |rank| {
        const g = Fake.group(rank, world);
        Fake.reset();
        try Fake.run(&g, .gather);
        try t.expectEqual(@as(usize, 1), Fake.count);
        const c = Fake.calls[0];
        try t.expectEqual(Fake.Kind.gather, c.kind);
        try t.expectEqual(@as(usize, warm.bytes), c.bytes);
        try t.expectEqual(@as(u64, 0x4000 + rank * warm.bytes), c.pointer);
        try t.expectEqual(@as(u64, 0x4000), c.to);
        Fake.reset();
        Fake.fail = 0;
        try t.expectError(error.NcclFailed, Fake.run(&g, .gather));
        try t.expectEqual(@as(usize, 1), Fake.count);
    };
}

test "GLM warm peers: failure at every posting closes only an opened group and sends nothing after the failure" {
    for (2..9) |world| for (0..world) |rank| for (posting) |peers| {
        const g = Fake.group(rank, world);
        Fake.reset();
        try Fake.run(&g, peers);
        const total = Fake.count;
        const clean = Fake.calls;
        for (0..total) |fail| {
            Fake.reset();
            Fake.fail = fail;
            try t.expectError(error.NcclFailed, Fake.run(&g, peers));
            const posted = clean[fail].kind == .send or clean[fail].kind == .recv;
            try t.expectEqual(fail + 1 + @intFromBool(posted), Fake.count);
            for (Fake.calls[0 .. fail + 1], clean[0 .. fail + 1]) |got, wanted| try t.expectEqualDeep(wanted, got);
            if (posted) try t.expectEqual(Fake.Kind.end, Fake.calls[Fake.count - 1].kind);
        }
        Fake.reset();
        Fake.fail = 1;
        Fake.end_fails = true;
        try t.expectError(error.NcclFailed, Fake.run(&g, peers));
        try t.expectEqual(@as(usize, 3), Fake.count);
    };
}

test "GLM warm peers: a split warm-up of four ranks or more that NCCL fails at its group's end refuses split by name first; fewer ranks, ring and gather do not" {
    for (2..9) |world| for (0..world) |rank| for ([_]warm.Peers{ .every, .neighbours, .gather }) |peers| {
        const g = Fake.group(rank, world);
        Fake.reset();
        warm.refused_rank = null;
        try Fake.run(&g, peers);
        try t.expectEqual(@as(?usize, null), warm.refused_rank);
        Fake.reset();
        if (peers == .gather) Fake.fail = 0 else Fake.end_fails = true;
        try t.expectError(error.NcclFailed, Fake.run(&g, peers));
        try t.expectEqual(if (peers == .every and world >= 4) @as(?usize, rank) else null, warm.refused_rank);
    };
    warm.refused_rank = null;
}

test "GLM warm peers: one rank does nothing and malformed placement refuses before NCCL" {
    Fake.reset();
    var g = Fake.group(0, 1);
    for ([_]warm.Peers{ .every, .neighbours, .gather }) |peers| try Fake.run(&g, peers);
    try t.expectEqual(@as(usize, 0), Fake.count);
    g.world = 0;
    try t.expectError(error.BadWorld, Fake.run(&g, .neighbours));
    try t.expectError(error.BadWorld, Fake.run(&g, .gather));
    g.world = 2;
    g.rank = 2;
    try t.expectError(error.BadWorld, Fake.run(&g, .every));
    try t.expectError(error.BadWorld, Fake.run(&g, .gather));
    try t.expectEqual(@as(usize, 0), Fake.count);
}

test "GLM warm peers: the prefill selector picks the warm-up, ring and bi their neighbours, gather its all-gather, split every peer" {
    for ([_]?[]const u8{ null, "split", "gather", "ring", "bi" }) |mode| {
        Fake.mode = mode;
        var why: []const u8 = "";
        const settings = try ranks.Settings.read(Fake.get, &why);
        const want: warm.Peers = if (mode == null or std.mem.eql(u8, mode.?, "split")) .every else if (std.mem.eql(u8, mode.?, "gather")) .gather else .neighbours;
        const peers = warm.Peers.of(settings.split, settings.ring);
        try t.expectEqual(want, peers);
        if (mode != null and std.mem.eql(u8, mode.?, "bi")) { // bi is split on the ring, its fingerprint (4) apart from ring's (2)
            try t.expect(settings.split and settings.ring and settings.bi);
            try t.expectEqual(@as(u32, 4), ranks.Fingerprint.of(4, 0, settings, 8192, true, @splat(0), @splat(0), ranks.hashBytes("/c")).split);
        }
        const g = Fake.group(0, 4);
        Fake.reset();
        try Fake.run(&g, peers);
        try t.expectEqual(@as(usize, switch (want) {
            .every => 8,
            .neighbours => 6,
            .gather => 1,
        }), Fake.count);
    }
    Fake.mode = null;
}

test "GLM warm peers: on links the ring posts the world's all-gather, then one in-place broadcast from root 0 a link" {
    for (0..4) |rank| {
        var g = Fake.group(rank, 4);
        g.links = Fake.links;
        Fake.reset();
        try Fake.run(&g, .neighbours);
        try t.expectEqual(@as(usize, 3), Fake.count);
        try t.expectEqual(Fake.Kind.gather, Fake.calls[0].kind);
        try t.expectEqual(@as(u64, 0x4000 + rank * warm.bytes), Fake.calls[0].pointer);
        // an even rank's next link first, an odd rank's previous: (0,1) and (2,3) meet, then (1,2) and (3,0)
        const first = if (rank % 2 == 0) @intFromPtr(Fake.links.next) else @intFromPtr(Fake.links.prev);
        const second = if (rank % 2 == 0) @intFromPtr(Fake.links.prev) else @intFromPtr(Fake.links.next);
        for (Fake.calls[1..3], [_]usize{ first, second }, 0..) |c, link, i| {
            try t.expectEqual(Fake.Kind.bcast, c.kind);
            try t.expectEqual(link, c.comm);
            try t.expectEqual(@as(usize, 0), c.peer);
            try t.expectEqual(@as(usize, warm.bytes), c.bytes);
            try t.expectEqual(c.pointer, c.to);
            try t.expectEqual(@as(u64, 0x4000 + (4 + i) * warm.bytes), c.pointer); // past the all-gather's rows
        }
        for (0..3) |fail| { // a failed posting is the last
            Fake.reset();
            Fake.fail = fail;
            try t.expectError(error.NcclFailed, Fake.run(&g, .neighbours));
            try t.expectEqual(fail + 1, Fake.count);
        }
        Fake.reset();
        try Fake.run(&g, .every); // links carry only ring and bi
        try t.expectEqual(2 + 2 * 3, Fake.count);
    }
}

test "GLM warm peers: TF_GLM_LINK_GRAPHS names two files, the previous link's then the next one's; blank is unset" {
    for ([_]?[]const u8{ null, "", " ", " \t\r\n" }) |unset| try t.expectEqual(@as(?[2][]const u8, null), try warm.graphs(unset));
    const both = (try warm.graphs(" /a/prev.xml,/a/next.xml\n")).?;
    try t.expectEqualStrings("/a/prev.xml", both[0]);
    try t.expectEqualStrings("/a/next.xml", both[1]);
    for ([_][]const u8{ "a", "a,", ",b", "a,b,c", ",", " , " }) |bad| try t.expectError(error.LinkGraphs, warm.graphs(bad));
}

test "GLM warm peers: link graphs outside a ring of four refuse before NCCL; unnamed, nothing opens" {
    for ([_]warm.Peers{ .every, .gather, .neighbours }) |peers| for ([_]usize{ 2, 3, 4, 8 }) |world| {
        if (peers == .neighbours and world == 4) continue;
        var g = Fake.group(0, world);
        Fake.reset();
        var why: []const u8 = "";
        for ([_]?[]const u8{ null, " " }) |unset| try warm.openLinks(t.io, undefined, &g, peers, unset, &why);
        try t.expectEqualStrings("", why);
        try t.expectError(error.LinkGraphsUnused, warm.openLinks(t.io, undefined, &g, peers, "p.xml,n.xml", &why));
        try t.expect(std.mem.indexOf(u8, why, "TF_GLM_PREFILL_REDUCE=ring") != null);
        try t.expectError(error.LinkGraphs, warm.openLinks(t.io, undefined, &g, peers, "p.xml", &why));
        try t.expect(std.mem.indexOf(u8, why, "prev.xml,next.xml") != null);
        try t.expectEqual(@as(usize, 0), Fake.count);
        try t.expect(g.links == null);
    };
}

test "GLM warm peers: the links' vote opens on every rank's fitting files, none on none, and refuses any unfit rank" {
    const tally = cuda.ring_links.tally;
    try t.expect(try tally(&.{ 1, 1, 1, 1 }));
    try t.expect(!try tally(&.{ 0, 0, 0, 0 }));
    try t.expectError(error.LinkGraphsDiffer, tally(&.{ 1, 0, 1, 1 }));
    try t.expectError(error.LinkGraphsUnfit, tally(&.{ 1, 1, 2, 1 }));
    try t.expectError(error.LinkGraphsUnfit, tally(&.{ 0, 2, 0, 0 }));
}

test "GLM warm peers: a link file's gpu entries name its end of the link, or no rank" {
    const next =
        \\<graphs version="1">
        \\  <graph id="0" pattern="4" crossnic="1" nchannels="2">
        \\    <channel>
        \\      <net dev="1"/>
        \\      <gpu dev="0" rank="0"/>
        \\      <net dev="1"/>
        \\    </channel>
        \\    <channel>
        \\      <net dev="3"/>
        \\      <gpu dev="0" rank="0"/>
        \\      <net dev="3"/>
        \\    </channel>
        \\  </graph>
        \\</graphs>
    ;
    try t.expect(warm.names(next, 0));
    try t.expect(!warm.names(next, 1));
    try t.expect(warm.names("<gpu dev='0' rank='1'/>", 1));
    try t.expect(warm.names("<gpu dev=\"0\"/>", 1)); // NCCL finds this rank's GPU by dev
    try t.expect(!warm.names("<gpu dev=\"0\" rank=\"0\"/><gpu dev=\"0\" rank=\"1\"/>", 0));
    for ([_][]const u8{ "<gpu dev=\"0\" rank=0/>", "<gpu dev=\"0\" rank=\"x\"/>", "<gpu dev=\"0\" rank=\"0" }) |bad|
        try t.expect(!warm.names(bad, 0));
}

test "GLM warm peers: a gpu entry's rank reads as XML writes it, any whitespace and either quote, and only its own attribute" {
    for ([_][]const u8{ "<gpu dev=\"0\"\trank=\"1\"/>", "<gpu\n  rank = '1'\r\n  dev=\"0\"/>", "<gpu rank\t=\t\"1\"></gpu>", "<gpu rank='0x1'/>" }) |ok| {
        try t.expect(warm.names(ok, 1));
        try t.expect(!warm.names(ok, 0)); // the wrong end of the link
    }
    try t.expect(warm.names("<gpu nrank=\"0\" dev=\"0\"/>", 1)); // not a rank attribute
    try t.expect(warm.names("<gpu dev=\"0\" note=\" rank='0'\"/>", 1)); // inside another attribute's value
    try t.expect(warm.names("<gpus rank=\"0\"/>", 1)); // another element
    try t.expect(!warm.names("<gpu nrank=\"1\" rank=\"0\"/>", 1));
    for ([_][]const u8{ "<gpu rank\"1\"/>", "<gpu rank= 1/>", "<gpu rank=\"1'/>", "<gpu rank=\"1\"" }) |bad| try t.expect(!warm.names(bad, 1));
}

/// Four ranks' sides through one vote: each rank's verdict, an error's name or "open" or "none".
fn verdicts(sides: *[4]cuda.ring_links.Side) [4][]const u8 {
    var votes: [4]u8 = undefined;
    for (sides, &votes) |*s, *v| v.* = s.mine;
    var out: [4][]const u8 = undefined;
    for (sides, &out) |*s, *o| o.* = if (s.verdict(&votes)) |all| (if (all) "open" else "none") else |err| @errorName(err);
    return out;
}

test "GLM warm peers: every rank's bad text, path or files reaches the one vote, so all four refuse together before a split" {
    const Local = cuda.ring_links.Local;
    const pair = [2][]const u8{ "/g/prev.xml", "/g/next.xml" };
    const long_path: [600]u8 = @splat('x');
    const long: []const u8 = &long_path;
    var sides: [4]cuda.ring_links.Side = undefined;
    for (&sides) |*s| s.init(pair, .fit, null);
    for (verdicts(&sides)) |v| try t.expectEqualStrings("open", v);
    try t.expectEqualStrings("/g/next.xml", sides[3].named[1]);
    // links unnamed everywhere: a long NCCL_GRAPH_FILE is not copied, so nothing refuses
    for (&sides) |*s| s.init(null, .none, long);
    for (verdicts(&sides)) |v| try t.expectEqualStrings("none", v);
    // one rank's malformed text or unfit files (Local.unfit), its long path, or its long NCCL_GRAPH_FILE
    for (0..3) |how| {
        for (&sides, 0..) |*s, r| {
            if (r != 2) s.init(pair, .fit, "/g/world.xml") else switch (how) {
                0 => s.init(null, Local.unfit, null),
                1 => s.init(.{ pair[0], long }, .fit, null),
                else => s.init(pair, .fit, long),
            }
        }
        const got = verdicts(&sides);
        for (got, 0..) |v, r| try t.expectEqualStrings(if (r == 2 and how > 0) "GraphPathTooLong" else "LinkGraphsUnfit", v);
        try t.expectEqual(@as(u8, 2), sides[2].mine);
    }
    var one: cuda.ring_links.Side = undefined;
    one.init(pair, .fit, "/g/world.xml");
    try t.expectEqualStrings("/g/world.xml", one.was.?);
}

test "GLM warm peers: a rank's own vote is unfit for malformed text, none when unset" {
    var why: []const u8 = "";
    try t.expectEqual(cuda.ring_links.Local.unfit, warm.localOf(t.io, warm.graphs("p.xml"), &why));
    try t.expect(std.mem.indexOf(u8, why, "prev.xml,next.xml") != null);
    why = "";
    try t.expectEqual(cuda.ring_links.Local.none, warm.localOf(t.io, warm.graphs(" "), &why));
    try t.expectEqualStrings("", why);
}

test "GLM warm peers: each rank reads its two link files before the vote; swapped, missing or empty doesn't fit" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "prev.xml", .data = "<gpu dev=\"0\" rank=\"1\"/>" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "next.xml", .data = "<gpu dev=\"0\" rank=\"0\"/>" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "empty.xml", .data = "" });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var paths: [4][]const u8 = undefined;
    for (&paths, [_][]const u8{ "prev.xml", "next.xml", "empty.xml", "gone.xml" }) |*p, name| p.* = try std.fs.path.join(t.allocator, &.{ dir, name });
    defer for (paths) |p| t.allocator.free(p);
    const prev, const next, const empty, const gone = paths;
    var why: []const u8 = "";
    try t.expect(warm.fits(t.io, .{ prev, next }, &why));
    try t.expectEqualStrings("", why);
    try t.expect(!warm.fits(t.io, .{ next, prev }, &why));
    try t.expect(std.mem.indexOf(u8, why, "needs rank=\"1\"") != null);
    try t.expect(!warm.fits(t.io, .{ prev, prev }, &why));
    try t.expect(std.mem.indexOf(u8, why, "needs rank=\"0\"") != null);
    for ([_][]const u8{ empty, gone }) |bad| {
        why = "";
        try t.expect(!warm.fits(t.io, .{ prev, bad }, &why));
        try t.expect(std.mem.indexOf(u8, why, "missing, empty") != null);
    }
}

test {
    _ = @import("cuda_warm_timeout_test.zig");
}
