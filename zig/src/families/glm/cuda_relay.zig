//! GLM's split exchanges over NCCL: straight to every rank, or passed along the ring (TF_GLM_PREFILL_REDUCE=ring).

const std = @import("std");
const cuda = @import("cuda");

/// The ring's plan, shared with every family's row-split exchange (cuda/relay_plan.zig).
pub const Relay = cuda.relay_plan.Relay;
/// A ring of four with no opposite links: each send and receive is a broadcast on that neighbour's own link.
pub const Links = cuda.ring_links.Links;

/// A piece's partials (`part`: this rank's fp32 rows) into `room`'s slots on `side`; NCCL keeps a pair's posting order.
pub fn partials(lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, links: ?Links, side: cuda.Stream, x: Relay, room: u64, part: u64, lo: usize, dims: usize) !void {
    for (1..x.world) |s| try lib.group(Step{ .lib = lib, .comm = comm, .links = links, .side = side, .x = x, .s = s, .base = room, .part = part, .lo = lo, .dims = dims }, Step.partials);
}

/// A piece's glued rows (`rows_of`, bf16) to every rank, each step sending on what the last one brought in.
pub fn glued(lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, links: ?Links, side: cuda.Stream, x: Relay, rows_of: u64, lo: usize, dims: usize) !void {
    for (1..x.world) |s| try lib.group(Step{ .lib = lib, .comm = comm, .links = links, .side = side, .x = x, .s = s, .base = rows_of, .lo = lo, .dims = dims }, Step.glued);
}

/// bi (four ranks): the partials along both ring directions in two steps, every slot left as the relay leaves it.
pub fn biPartials(lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, links: ?Links, side: cuda.Stream, x: Relay, room: u64, part: u64, lo: usize, dims: usize) !void {
    for (1..3) |s| try lib.group(Step{ .lib = lib, .comm = comm, .links = links, .side = side, .x = x, .s = s, .base = room, .part = part, .lo = lo, .dims = dims }, Step.bi);
}

/// bi's posting `s` (1 or 2) in rows; `backward`: to or from the previous rank. One definition for code and test.
pub const BiOp = struct { send: bool, backward: bool, from_part: bool, row: usize, rows: usize, source: usize, owner: usize };

/// The postings of bi's step `s` for this rank; at most six.
pub fn biOps(x: Relay, s: usize, out: *[6]BiOp) usize {
    const mine = x.rows(x.rank);
    const own = mine[1] - mine[0];
    const a = x.rows(x.next()); // one ahead: its block of its rows goes forward and arrives
    const b = x.rows((x.rank + 2) % x.world); // two ahead: its block goes forward through next
    const c = x.rows(x.prev()); // one behind: its block goes backward and arrives
    var n: usize = 0;
    if (s == 1) {
        out[n] = .{ .send = true, .backward = false, .from_part = true, .row = a[0], .rows = a[1] - a[0], .source = x.rank, .owner = x.next() };
        n += 1;
        out[n] = .{ .send = true, .backward = false, .from_part = true, .row = b[0], .rows = b[1] - b[0], .source = x.rank, .owner = (x.rank + 2) % x.world };
        n += 1;
        out[n] = .{ .send = true, .backward = true, .from_part = true, .row = c[0], .rows = c[1] - c[0], .source = x.rank, .owner = x.prev() };
        n += 1;
        out[n] = .{ .send = false, .backward = false, .from_part = false, .row = x.prev() * own, .rows = own, .source = x.prev(), .owner = x.rank };
        n += 1;
        out[n] = .{ .send = false, .backward = true, .from_part = false, .row = x.next() * own, .rows = own, .source = x.next(), .owner = x.rank };
        n += 1;
        out[n] = .{ .send = false, .backward = false, .from_part = false, .row = x.transit(0), .rows = a[1] - a[0], .source = x.prev(), .owner = x.next() };
        n += 1;
    } else {
        out[n] = .{ .send = true, .backward = false, .from_part = false, .row = x.transit(0), .rows = a[1] - a[0], .source = x.prev(), .owner = x.next() };
        n += 1;
        out[n] = .{ .send = false, .backward = false, .from_part = false, .row = ((x.rank + 2) % x.world) * own, .rows = own, .source = (x.rank + 2) % x.world, .owner = x.rank };
        n += 1;
    }
    return n;
}

/// Step `s` of an exchange: its postings, which `Library.group` puts in one group.
const Step = struct {
    lib: *const cuda.nccl.Library,
    comm: cuda.nccl.Comm,
    links: ?Links = null,
    side: cuda.Stream,
    x: Relay,
    s: usize,
    base: u64, // the piece's room (partials) or the glued rows
    part: u64 = 0, // this rank's partial (partials)
    lo: usize,
    dims: usize,

    fn send(t: Step, src: u64, count: usize, ty: cuda.nccl.DataType) !void {
        if (t.links) |l| return t.lib.check(t.lib.api.ncclBroadcast(src, src, count, ty, 0, l.next, t.side.handle), "ncclBroadcast");
        try t.lib.check(t.lib.api.ncclSend(src, count, ty, @intCast(t.x.next()), t.comm, t.side.handle), "ncclSend");
    }
    fn recv(t: Step, dst: u64, count: usize, ty: cuda.nccl.DataType) !void {
        if (t.links) |l| return t.lib.check(t.lib.api.ncclBroadcast(dst, dst, count, ty, 0, l.prev, t.side.handle), "ncclBroadcast");
        try t.lib.check(t.lib.api.ncclRecv(dst, count, ty, @intCast(t.x.prev()), t.comm, t.side.handle), "ncclRecv");
    }
    fn sendBack(t: Step, src: u64, count: usize, ty: cuda.nccl.DataType) !void {
        try t.lib.check(t.lib.api.ncclSend(src, count, ty, @intCast(t.x.prev()), t.comm, t.side.handle), "ncclSend");
    }
    fn recvBack(t: Step, dst: u64, count: usize, ty: cuda.nccl.DataType) !void {
        try t.lib.check(t.lib.api.ncclRecv(dst, count, ty, @intCast(t.x.next()), t.comm, t.side.handle), "ncclRecv");
    }
    fn bi(t: Step) anyerror!void {
        var ops: [6]BiOp = undefined;
        const all = ops[0..biOps(t.x, t.s, &ops)];
        if (t.links) |l| { // per link its forward broadcasts (root 0, the sender), then its backward ones (root 1)
            for ([2]bool{ t.receivesFirst(), !t.receivesFirst() }) |on_prev| for ([2]bool{ false, true }) |backward| for (all) |o| {
                if (o.backward != backward or (o.send == o.backward) != on_prev) continue;
                const ptr = t.biAt(o);
                try t.lib.check(t.lib.api.ncclBroadcast(ptr, ptr, o.rows * t.dims, .f32, @intFromBool(backward), if (on_prev) l.prev else l.next, t.side.handle), "ncclBroadcast");
            };
            return;
        }
        for (all) |o| {
            const ptr = t.biAt(o);
            if (o.send) {
                if (o.backward) try t.sendBack(ptr, o.rows * t.dims, .f32) else try t.send(ptr, o.rows * t.dims, .f32);
            } else if (o.backward) try t.recvBack(ptr, o.rows * t.dims, .f32) else try t.recv(ptr, o.rows * t.dims, .f32);
        }
    }
    fn biAt(t: Step, o: BiOp) u64 {
        return (if (o.from_part) t.part + t.lo * t.dims * 4 else t.base) + o.row * t.dims * 4;
    }
    /// On links an odd rank posts its receives first: run one link after the other, no wait circles the ring.
    fn receivesFirst(t: Step) bool {
        return t.links != null and t.x.rank % 2 == 1;
    }
    fn partials(t: Step) anyerror!void {
        if (t.receivesFirst()) {
            try t.partialsIn();
            return t.partialsOut();
        }
        try t.partialsOut();
        try t.partialsIn();
    }
    fn partialsOut(t: Step) !void {
        const x = t.x;
        const from = x.transit((t.s - 1) % 2); // what step s - 1 kept (step 1 sends from this rank's partial)
        for (0..x.world - t.s) |i| {
            const p = x.rows(x.owner(i));
            const src = if (t.s == 1) t.part + (t.lo + p[0]) * t.dims * 4 else t.base + (from + x.at(i)) * t.dims * 4;
            try t.send(src, (p[1] - p[0]) * t.dims, .f32);
        }
    }
    fn partialsIn(t: Step) !void {
        const x = t.x;
        const mine = x.rows(x.rank);
        const own = mine[1] - mine[0];
        const into = x.transit(t.s % 2);
        try t.recv(t.base + x.takenFrom(t.s) * own * t.dims * 4, own * t.dims, .f32);
        for (0..x.world - t.s - 1) |i| {
            const p = x.rows(x.owner(i));
            try t.recv(t.base + (into + x.at(i)) * t.dims * 4, (p[1] - p[0]) * t.dims, .f32);
        }
    }
    fn glued(t: Step) anyerror!void {
        const out = t.x.rows(t.x.sentFrom(t.s));
        const got = t.x.rows(t.x.takenFrom(t.s));
        const o = .{ t.base + (t.lo + out[0]) * t.dims * 2, (out[1] - out[0]) * t.dims };
        const g = .{ t.base + (t.lo + got[0]) * t.dims * 2, (got[1] - got[0]) * t.dims };
        if (t.receivesFirst()) try t.recv(g[0], g[1], .bf16);
        try t.send(o[0], o[1], .bf16);
        if (!t.receivesFirst()) try t.recv(g[0], g[1], .bf16);
    }
};

/// Split's direct exchange of a piece's partials: each rank's block of every owner's rows straight to that owner.
pub fn splitPartials(lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, side: cuda.Stream, x: Relay, room: u64, part: u64, lo: usize, dims: usize) !void {
    try lib.group(Direct{ .lib = lib, .comm = comm, .side = side, .x = x, .base = room, .part = part, .lo = lo, .dims = dims }, Direct.partials);
}

/// Split's direct exchange of a piece's glued rows (`rows_of`, bf16): each rank's own rows straight to every rank.
pub fn splitGlued(lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, side: cuda.Stream, x: Relay, rows_of: u64, lo: usize, dims: usize) !void {
    try lib.group(Direct{ .lib = lib, .comm = comm, .side = side, .x = x, .base = rows_of, .lo = lo, .dims = dims }, Direct.glued);
}

/// A direct exchange's postings, every peer's send and receive, which `Library.group` puts in one group.
const Direct = struct {
    lib: *const cuda.nccl.Library,
    comm: cuda.nccl.Comm,
    side: cuda.Stream,
    x: Relay,
    base: u64, // the piece's room (partials) or the glued rows
    part: u64 = 0, // this rank's partial (partials)
    lo: usize,
    dims: usize,

    fn post(t: Direct, peer: usize, src: u64, out: usize, dst: u64, in: usize, ty: cuda.nccl.DataType) !void {
        try t.lib.check(t.lib.api.ncclSend(src, out, ty, @intCast(peer), t.comm, t.side.handle), "ncclSend");
        try t.lib.check(t.lib.api.ncclRecv(dst, in, ty, @intCast(peer), t.comm, t.side.handle), "ncclRecv");
    }
    fn partials(t: Direct) anyerror!void {
        const x = t.x;
        const mine = x.rows(x.rank);
        const own = mine[1] - mine[0];
        for (0..x.world) |peer| if (peer != x.rank) {
            const theirs = x.rows(peer);
            try t.post(peer, t.part + (t.lo + theirs[0]) * t.dims * 4, (theirs[1] - theirs[0]) * t.dims, t.base + peer * own * t.dims * 4, own * t.dims, .f32);
        };
    }
    fn glued(t: Direct) anyerror!void {
        const x = t.x;
        const mine = x.rows(x.rank);
        for (0..x.world) |peer| if (peer != x.rank) {
            const theirs = x.rows(peer);
            try t.post(peer, t.base + (t.lo + mine[0]) * t.dims * 2, (mine[1] - mine[0]) * t.dims, t.base + (t.lo + theirs[0]) * t.dims * 2, (theirs[1] - theirs[0]) * t.dims, .bf16);
        };
    }
};

/// NCCL for the relay's postings: each call in order, and the call numbered `fail` returns an error.
const Fake = struct {
    const Kind = enum { start, end, send, recv, bcast };
    const Call = struct { kind: Kind, peer: c_int = -1, count: usize = 0, comm: usize = 0 };
    var calls: [64]Call = undefined;
    var n: usize = 0;
    var fail: ?usize = null;

    fn note(c: Call) cuda.nccl.Result {
        if (n < calls.len) calls[n] = c;
        n += 1;
        return if (fail == n - 1) 1 else 0;
    }
    fn start() callconv(.c) cuda.nccl.Result {
        return note(.{ .kind = .start });
    }
    fn end() callconv(.c) cuda.nccl.Result {
        return note(.{ .kind = .end });
    }
    fn send(_: cuda.abi.DevicePtr, _: usize, _: cuda.nccl.DataType, peer: c_int, _: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        return note(.{ .kind = .send, .peer = peer });
    }
    fn recv(_: cuda.abi.DevicePtr, _: usize, _: cuda.nccl.DataType, peer: c_int, _: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        return note(.{ .kind = .recv, .peer = peer });
    }
    fn bcast(src: cuda.abi.DevicePtr, dst: cuda.abi.DevicePtr, count: usize, _: cuda.nccl.DataType, root: c_int, comm: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        if (src != dst) return 1; // in place: the root's rows stay, the other end's land where a receive put them
        return note(.{ .kind = .bcast, .peer = root, .count = count, .comm = @intFromPtr(comm) });
    }
    const links: Links = .{ .prev = @ptrFromInt(0x10), .next = @ptrFromInt(0x20) };
    fn library() cuda.nccl.Library {
        var api: cuda.nccl.Api = undefined;
        api.ncclGroupStart = &start;
        api.ncclGroupEnd = &end;
        api.ncclSend = &send;
        api.ncclRecv = &recv;
        api.ncclBroadcast = &bcast;
        return .{ .lib = undefined, .api = api };
    }
    const Mode = enum { ring_partials, ring_glued, split_partials, split_glued, bi_partials };
    /// One exchange's whole schedule on `lib`: a piece's partials or glued rows, along the ring or direct.
    fn run(lib: *const cuda.nccl.Library, x: Relay, mode: Mode) !void {
        return runOn(lib, x, mode, null);
    }
    fn runOn(lib: *const cuda.nccl.Library, x: Relay, mode: Mode, on: ?Links) !void {
        const side: cuda.Stream = .{ .d = undefined, .handle = null };
        switch (mode) {
            .ring_partials => try partials(lib, null, on, side, x, 0, 0, 0, 8),
            .ring_glued => try glued(lib, null, on, side, x, 0, 0, 8),
            .split_partials => try splitPartials(lib, null, side, x, 0, 0, 0, 8),
            .split_glued => try splitGlued(lib, null, side, x, 0, 0, 8),
            .bi_partials => try biPartials(lib, null, on, side, x, 0, 0, 0, 8),
        }
    }
};

test "a posting that fails, at each posting in turn, ends its group and posts nothing after it, ring or direct" {
    const lib = Fake.library();
    for (2..7) |w| for (0..w) |r| for ([_]Fake.Mode{ .ring_partials, .ring_glued, .split_partials, .split_glued }) |mode| {
        const x: Relay = .{ .world = w, .rank = r, .n = 2 * w + 1 };
        const ring = mode == .ring_partials or mode == .ring_glued;
        Fake.n = 0;
        Fake.fail = null;
        try Fake.run(&lib, x, mode);
        const total = Fake.n;
        const clean = Fake.calls; // each failing run below writes over the calls
        var peers: usize = 0; // a direct exchange sends to and takes from every other rank once
        for (clean[0..total]) |c| switch (c.kind) {
            .send => if (ring) try std.testing.expectEqual(@as(c_int, @intCast(x.next())), c.peer) else {
                try std.testing.expect(c.peer >= 0 and c.peer < w and c.peer != r);
                peers += 1;
            },
            .recv => if (ring) try std.testing.expectEqual(@as(c_int, @intCast(x.prev())), c.peer),
            else => {},
        };
        if (!ring) try std.testing.expectEqual(w - 1, peers);
        for (0..total) |k| {
            const failed = clean[k].kind;
            Fake.n = 0;
            Fake.fail = k;
            try std.testing.expectError(error.NcclFailed, Fake.run(&lib, x, mode));
            var opened: usize = 0; // a failed GroupStart opens nothing
            var ended: usize = 0;
            for (Fake.calls[0..Fake.n], 0..) |c, i| switch (c.kind) {
                .start => opened += @intFromBool(i != k),
                .end => ended += 1,
                else => {},
            };
            try std.testing.expectEqual(opened, ended);
            try std.testing.expectEqual(if (failed == .send or failed == .recv) k + 2 else k + 1, Fake.n);
        }
    };
}

test "on links every send is a broadcast from root 0 on the next link, every receive one on the previous; the ends agree" {
    const lib = Fake.library();
    for ([_]Fake.Mode{ .ring_partials, .ring_glued }) |mode| for ([_]usize{ 5, 8, 9, 13, 119, 375, 768, 1408 }) |n| {
        var next_counts: [4][32]usize = undefined; // each rank's next-link counts in posting order
        var prev_counts: [4][32]usize = undefined;
        var nexts: [4]usize = @splat(0);
        var prevs: [4]usize = @splat(0);
        for (0..4) |r| {
            const x: Relay = .{ .world = 4, .rank = r, .n = n };
            Fake.n = 0;
            Fake.fail = null;
            try Fake.runOn(&lib, x, mode, Fake.links);
            var last: usize = 0; // the link of the group's last broadcast: 0 none, else the comm
            for (Fake.calls[0..Fake.n]) |c| switch (c.kind) {
                .send, .recv => return error.PointToPointOnLinks,
                .start => last = 0,
                .bcast => {
                    try std.testing.expectEqual(@as(c_int, 0), c.peer);
                    const on_next = c.comm == @intFromPtr(Fake.links.next);
                    try std.testing.expect(on_next or c.comm == @intFromPtr(Fake.links.prev));
                    // within a group an even rank's next-link posts come first, an odd rank's previous-link posts
                    const first = if (r % 2 == 0) @intFromPtr(Fake.links.next) else @intFromPtr(Fake.links.prev);
                    if (last != 0 and last != c.comm) try std.testing.expect(last == first);
                    last = c.comm;
                    if (on_next) {
                        next_counts[r][nexts[r]] = c.count;
                        nexts[r] += 1;
                    } else {
                        prev_counts[r][prevs[r]] = c.count;
                        prevs[r] += 1;
                    }
                },
                else => {},
            };
        }
        for (0..4) |r| { // rank r sends on its next link what rank r + 1 receives on its previous one, in order
            const q = (r + 1) % 4;
            try std.testing.expectEqualSlices(usize, next_counts[r][0..nexts[r]], prev_counts[q][0..prevs[q]]);
        }
    };
}

test "on links a broadcast that fails ends its group and posts nothing after it" {
    const lib = Fake.library();
    for (0..4) |r| for ([_]Fake.Mode{ .ring_partials, .ring_glued, .bi_partials }) |mode| {
        const x: Relay = .{ .world = 4, .rank = r, .n = 9 };
        Fake.n = 0;
        Fake.fail = null;
        try Fake.runOn(&lib, x, mode, Fake.links);
        const total = Fake.n;
        const clean = Fake.calls;
        for (0..total) |k| {
            Fake.n = 0;
            Fake.fail = k;
            try std.testing.expectError(error.NcclFailed, Fake.runOn(&lib, x, mode, Fake.links));
            var opened: usize = 0;
            var ended: usize = 0;
            for (Fake.calls[0..Fake.n], 0..) |c, i| switch (c.kind) {
                .start => opened += @intFromBool(i != k),
                .end => ended += 1,
                else => {},
            };
            try std.testing.expectEqual(opened, ended);
            try std.testing.expectEqual(if (clean[k].kind == .bcast) k + 2 else k + 1, Fake.n);
        }
    };
}

test "bi on links: each link's two ends post one list of broadcasts (root, count), forward ones first in a step" {
    const lib = Fake.library();
    const next = @intFromPtr(Fake.links.next);
    const prev = @intFromPtr(Fake.links.prev);
    for ([_]usize{ 4, 5, 8, 9, 13, 119, 375, 768, 1408 }) |n| {
        var posts: [4][2][16]usize = undefined; // rank, link (0 next, 1 previous): root << 32 | count, in order
        var lens: [4][2]usize = @splat(.{ 0, 0 });
        for (0..4) |r| {
            const x: Relay = .{ .world = 4, .rank = r, .n = n };
            Fake.n = 0;
            Fake.fail = null;
            try Fake.runOn(&lib, x, .bi_partials, Fake.links);
            var last: usize = 0; // the group's last link, 0 at a group's start
            var root_on: [2]c_int = .{ 0, 0 }; // the group's last root on each link
            for (Fake.calls[0..Fake.n]) |c| switch (c.kind) {
                .send, .recv => return error.PointToPointOnLinks,
                .start => {
                    last = 0;
                    root_on = .{ 0, 0 };
                },
                .bcast => {
                    try std.testing.expect(c.comm == next or c.comm == prev);
                    if (last != 0 and last != c.comm) try std.testing.expectEqual(if (r % 2 == 0) next else prev, last);
                    last = c.comm;
                    const l = @intFromBool(c.comm == prev);
                    try std.testing.expect(c.peer >= root_on[l] and c.peer <= 1); // root 0 posts first, then root 1
                    root_on[l] = c.peer;
                    posts[r][l][lens[r][l]] = @as(usize, @intCast(c.peer)) << 32 | c.count;
                    lens[r][l] += 1;
                },
                else => {},
            };
        }
        for (0..4) |r| { // rank r's next link is rank r + 1's previous one
            const q = (r + 1) % 4;
            try std.testing.expectEqualSlices(usize, posts[r][0][0..lens[r][0]], posts[q][1][0..lens[q][1]]);
        }
    }
}
