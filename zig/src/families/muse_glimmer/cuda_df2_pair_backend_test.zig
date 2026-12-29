//! Shared DFlash-2 passes through the backend's draft calls: which rounds share, and what every round leaves behind.
const std = @import("std");
const lanes = @import("lanes");
const backend = @import("cuda_backend.zig");
const fwd = @import("cuda_forward.zig");
const fake = @import("cuda_df2_pair_fake_test.zig");
const rig = @import("cuda_df2_pair_test.zig");
const Rig = rig.Rig;
const both = rig.both;
const done = rig.done;
const slots = rig.slots;
const chunk = rig.chunk;
const c = rig.c;
const D = rig.D;
const t = std.testing;

/// Two or three real backend lanes over a rig, fed the state a verify round leaves.
pub const Host = struct {
    r: *Rig,
    engine: fwd.Engine,
    mg: backend.MuseGlimmer,
    streams: [slots]lanes.Stream,
    ids: [slots]u64 = @splat(1),
    ats: [slots]u32 = @splat(1),
    len: [slots]u64,

    pub fn open(r: *Rig, lens: []const u64) !*Host {
        const h = try t.allocator.create(Host);
        h.* = .{ .r = r, .engine = undefined, .mg = undefined, .streams = undefined, .len = undefined };
        h.engine.d = &r.g.drv;
        h.engine.s = r.g.stream();
        h.engine.w = &r.w;
        h.engine.drafter = &r.dr;
        h.engine.tree_ops = null;
        h.engine.use_graphs = true;
        h.engine.sc.positions = try r.buffer(chunk * 8);
        h.mg = .{ .gpa = t.allocator, .d = &r.g.drv, .engine = &h.engine, .free_slots = try t.allocator.alloc(bool, slots), .slot_logits = &.{}, .slot_snap_id = &h.ids, .slot_snap_at = &h.ats, .host_logits = &.{} };
        for (lens, 0..) |n, i| {
            h.len[i] = n;
            try h.mg.lanes_map.put(t.allocator, &h.streams[i], .{ .slot = i, .len = n, .last_logits = 0 });
        }
        return h;
    }

    pub fn close(h: *Host) void {
        var it = h.mg.lanes_map.valueIterator();
        while (it.next()) |l| l.rows.deinit(t.allocator);
        h.mg.lanes_map.deinit(t.allocator);
        t.allocator.free(h.mg.free_slots);
        t.allocator.destroy(h);
    }

    pub fn lane(h: *Host, i: usize) *backend.Lane {
        return h.mg.lanes_map.getPtr(&h.streams[i]).?;
    }

    /// What verify leaves for streams `who`: their windows' taps and positions packed in order, kept rows not applied.
    fn verified(h: *Host, who: []const usize, rows: []const u32, seed: u64) !void {
        var rng = std.Random.DefaultPrng.init(seed);
        rng.random().bytes(h.r.g.span(u8, h.r.dr.taps_buf, chunk * c.hidden * 2));
        const pos = h.r.g.span(i64, h.engine.sc.positions, chunk);
        var off: u32 = 0;
        for (who, rows) |i, n| {
            const l = h.lane(i);
            l.base = h.len[i];
            l.last_row_off = off;
            l.last_wrote_taps = true;
            l.kept_applied = false;
            try l.rows.resize(t.allocator, n);
            for (0..n) |r| pos[off + r] = @intCast(l.base + r);
            off += n;
        }
    }

    pub fn draft(h: *Host, requests: []const lanes.backend.DraftRequest) !void {
        const b = h.mg.backend();
        return b.vtable.draft(b.ptr, requests);
    }

    fn held(h: *Host, i: usize, out: []u32) !void {
        const b = h.mg.backend();
        return b.vtable.held.?(b.ptr, &h.streams[i], out);
    }
};

const path = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };

pub fn ask(h: *Host, i: usize, kept: []const u32, follow: []const u32, depth: u32) lanes.backend.DraftRequest {
    h.len[i] += kept.len;
    return .{ .stream = &h.streams[i], .follow = follow, .rows = kept, .start = h.len[i] - kept.len, .position = h.len[i] + 1, .depth = depth };
}

test "pair: backend rounds that share a pass hold the drafts and KV of rounds that do not, whatever each stream keeps" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const hosts = [2]*Host{ try Host.open(stock, &.{ 20, 4090 }), try Host.open(lab, &.{ 20, 4090 }) };
    // each round: rows verified and kept, drafts asked, by stream; swapped rounds list stream 1 first
    const Round = struct { rows: [2]u32, kept: [2]u32, depth: [2]u32, swapped: bool = false };
    const rounds = [_]Round{
        .{ .rows = .{ 16, 16 }, .kept = .{ 1, 16 }, .depth = .{ 15, 15 } },
        .{ .rows = .{ 16, 16 }, .kept = .{ 7, 3 }, .depth = .{ 15, 1 } },
        .{ .rows = .{ 5, 2 }, .kept = .{ 5, 1 }, .depth = .{ 3, 15 }, .swapped = true },
        .{ .rows = .{ 16, 4 }, .kept = .{ 2, 4 }, .depth = .{ 0, 9 } }, // one stream takes no drafts: stock
        .{ .rows = .{ 1, 10 }, .kept = .{ 1, 10 }, .depth = .{ 15, 40 } }, // deeper than the block holds
        .{ .rows = .{ 16, 16 }, .kept = .{ 16, 16 }, .depth = .{ 15, 15 }, .swapped = true },
        .{ .rows = .{ 8, 8 }, .kept = .{ 4, 4 }, .depth = .{ 0, 0 } }, // rows absorbed only
        .{ .rows = .{ 16, 16 }, .kept = .{ 9, 1 }, .depth = .{ 15, 15 } },
        .{ .rows = .{ 16, 16 }, .kept = .{ 9, 1 }, .depth = .{ 15, 15 } },
    };
    for (rounds, 0..) |round, n| {
        const order: [2]usize = if (round.swapped) .{ 1, 0 } else .{ 0, 1 };
        const follow = [2]u32{ @intCast(3 * n + 1), @intCast(5 * n + 2) };
        for (hosts) |h| {
            try h.verified(&order, &.{ round.rows[order[0]], round.rows[order[1]] }, 77 + n);
            h.ids = @splat(1);
            var asks: [2]lanes.backend.DraftRequest = undefined;
            for (order, &asks) |i, *a| a.* = ask(h, i, path[0..round.kept[i]], follow[i..][0..1], round.depth[i]);
            try h.draft(&asks);
        }
        for (0..2) |i| {
            const d = @min(round.depth[i], D);
            var out: [2][D]u32 = @splat(@splat(0));
            for (hosts, &out) |h, *o| {
                const l = h.lane(i);
                try t.expectEqual(@as(usize, d), l.held_count);
                try t.expect(l.kept_applied and !l.held_is_tree);
                try t.expectEqual(h.len[i], l.len);
                // drafting writes the slot's ring, so a resident prompt snapshot no longer matches it
                try t.expectEqual(@as(u64, if (d > 0) 0 else 1), h.ids[i]);
                try h.held(i, o[0..d]);
                try t.expectError(error.NoHeldDrafts, h.held(i, @constCast(&@as([16]u32, @splat(0)))));
            }
            try t.expectEqual(out[0], out[1]);
        }
        try t.expectEqual(stock.ringDigest(null), lab.ringDigest(null));
    }
    try t.expectEqual(@as(u64, 7), lab.dr.pair.?.passes);
    try t.expectEqual(@as(u64, 3), lab.dr.draft_graphs.captures); // both slot orders, and the lone stream's chain
    try t.expectEqual(@as(u64, 5), lab.dr.draft_graphs.replays);
    for (hosts) |h| h.close();
    try done(g.?, .{ stock, lab });
}

test "pair: one, three, bystander, handle and malformed requests keep the stock path and its errors" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const p = &lab.dr.pair.?;
    const h = try Host.open(lab, &.{ 20, 300, 41 });
    const f = [_]u32{ 6, 7, 8 };
    // a third live stream, drafting or not
    try h.verified(&.{ 0, 1, 2 }, &.{ 4, 4, 4 }, 1);
    try h.draft(&.{ ask(h, 0, path[0..1], f[0..1], 15), ask(h, 1, path[0..2], f[1..2], 15), ask(h, 2, path[0..3], f[2..3], 15) });
    try h.verified(&.{ 0, 1 }, &.{ 4, 4 }, 2);
    try h.draft(&.{ ask(h, 0, path[0..1], f[0..1], 15), ask(h, 1, path[0..2], f[1..2], 15) });
    try t.expectEqual(@as(u64, 0), p.passes);
    // it is released (one stream ends early) and the other two pair; then one ends and the last drafts alone
    const b = h.mg.backend();
    var gone = h.lane(2).rows;
    h.lane(2).rows = .empty;
    gone.deinit(t.allocator);
    b.vtable.release(b.ptr, &h.streams[2]);
    try h.verified(&.{ 0, 1 }, &.{ 4, 4 }, 3);
    try h.draft(&.{ ask(h, 0, path[0..1], f[0..1], 15), ask(h, 1, path[0..2], f[1..2], 15) });
    try t.expectEqual(@as(u64, 1), p.passes);
    // the prompt's first token comes as a drawn-token handle with no rows to absorb
    h.mg.drawn[0] = 44;
    h.mg.next_handle = 1;
    var first = ask(h, 0, &.{}, &.{}, 15);
    first.rows = null;
    first.first = .{ .handle = 0 };
    var other = ask(h, 1, &.{}, f[0..1], 15);
    other.rows = null;
    try h.draft(&.{ first, other });
    try t.expectEqual(@as(u64, 2), p.passes);
    try t.expectEqual(@as(u32, 44), p.host.anchor[0]);
    // what the stock loop refuses it still refuses, with its own error, and no shared pass runs
    var bad = first;
    bad.first = .{ .handle = 9 };
    try t.expectError(error.NoSuchToken, h.draft(&.{ bad, other }));
    bad.first = null;
    try t.expectError(error.NoSuchToken, h.draft(&.{ bad, other }));
    bad = first;
    const shape: std.meta.Child(std.meta.Child(@TypeOf(bad.lanes))) = undefined;
    bad.lanes = &shape;
    try t.expectError(error.ChainsOnly, h.draft(&.{ other, bad }));
    bad = first;
    bad.stream = &h.streams[2];
    try t.expectError(error.UnknownStream, h.draft(&.{ other, bad }));
    bad.stream = other.stream;
    try h.draft(&.{ other, bad }); // the same stream twice is two stock drafts
    try t.expectEqual(@as(u64, 2), p.passes);
    b.vtable.release(b.ptr, &h.streams[1]);
    try h.verified(&.{0}, &.{4}, 4);
    try h.draft(&.{ask(h, 0, path[0..4], f[0..1], 15)});
    try t.expectEqual(@as(u64, 2), p.passes);
    h.close();
    try done(g.?, .{ stock, lab });
}

test "pair: drafts and every stream's KV equal stock rounds as streams come and go around the shared passes" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const lens = [_]u64{ 20, 4090, 300 };
    const hosts = [2]*Host{ try Host.open(stock, &lens), try Host.open(lab, &lens) };
    // the slots live each round, in request order: one, two, one, two again, three, the last two, and each alone
    const rounds = [_][]const usize{ &.{0}, &.{ 0, 1 }, &.{ 0, 1 }, &.{1}, &.{ 1, 0 }, &.{ 0, 1, 2 }, &.{ 1, 2 }, &.{ 2, 1 }, &.{2}, &.{ 0, 2 }, &.{0} };
    var shared: u64 = 0;
    for (0..3) |lap| for (rounds, 0..) |who, n| {
        const depth = [_]u32{ 15, 4, 9 };
        for (hosts) |h| {
            var away: [slots]?backend.Lane = @splat(null);
            for (&away, 0..) |*l, i| if (std.mem.indexOfScalar(usize, who, i) == null) {
                l.* = h.mg.lanes_map.fetchRemove(&h.streams[i]).?.value;
            };
            try h.verified(who, ([_]u32{ 16, 5, 9 })[0..who.len], 1000 * lap + n);
            var asks: [slots]lanes.backend.DraftRequest = undefined;
            var pending: [slots]u32 = undefined;
            for (&pending, 0..) |*tok, i| tok.* = @intCast(7 * n + 31 * i + lap);
            for (who, asks[0..who.len], 0..) |i, *a, k| a.* = ask(h, i, path[0 .. 1 + (n + 3 * k + lap) % 5], pending[i..][0..1], depth[(i + n) % 3]);
            try h.draft(asks[0..who.len]);
            for (away, 0..) |l, i| if (l) |lane| try h.mg.lanes_map.put(t.allocator, &h.streams[i], lane);
        }
        shared += @intFromBool(who.len == 2);
        for (who) |i| {
            const want = hosts[0].lane(i);
            const got = hosts[1].lane(i);
            try t.expectEqual(want.held_count, got.held_count);
            try t.expectEqualSlices(u32, want.held[0..want.held_count], got.held[0..got.held_count]);
            try t.expectEqual(want.len, got.len);
        }
        try t.expectEqual(stock.ringDigest(null), lab.ringDigest(null));
        try t.expectEqual(shared, lab.dr.pair.?.passes);
    };
    try t.expectEqual(@as(u64, 5 + slots), lab.dr.draft_graphs.captures); // the ordered slot pairs above, and each slot's chain
    for (hosts) |h| h.close();
    try done(g.?, .{ stock, lab });
}
