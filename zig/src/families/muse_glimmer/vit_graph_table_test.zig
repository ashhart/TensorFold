//! Host proofs of the ViT graph guard, keys and LRU table, and of replays that match eager encodes end to end.
const std = @import("std");
const t = std.testing;
const vg = @import("vit_graph.zig");
const vp = @import("vit_graph_program.zig");
const vx = @import("vit_graph_expand.zig");
const base = @import("vit_graph_test.zig");

test "ViT graph guard: off by default; refusals first; caps, pageable weights and cold plans run eagerly" {
    const g = try base.geo();
    const ready: vg.Env = .{ .pinned_weights = true, .warm_plans = true };
    try t.expectEqual(vg.Route{ .eager = .off }, try vg.route(.{}, &g, .{ .gh = 4, .gw = 4 }, ready));
    try t.expectError(error.InvalidVisionGrid, vg.route(.{}, &g, .{ .gh = 1, .gw = 1 }, ready));
    try t.expectError(error.InvalidVisionGrid, vg.route(.{ .on = true }, &g, .{ .gh = 4, .gw = 6, .pool = 2 }, ready));
    const on: vg.Settings = .{ .on = true, .max_patches = 64 };
    // 64 patches: the bucket cap itself still takes a graph
    try t.expectEqual(vg.Route{ .graph = {} }, try vg.route(on, &g, .{ .gh = 8, .gw = 8 }, ready));
    try t.expectEqual(vg.Route{ .eager = .over_cap }, try vg.route(on, &g, .{ .gh = 8, .gw = 10 }, ready));
    try t.expectEqual(vg.Route{ .eager = .pageable_weights }, try vg.route(on, &g, .{ .gh = 4, .gw = 4 }, .{ .warm_plans = true }));
    try t.expectEqual(vg.Route{ .eager = .cold_plans }, try vg.route(on, &g, .{ .gh = 4, .gw = 4 }, .{ .pinned_weights = true }));
    try t.expectEqual(vg.Route{ .eager = .pageable_weights }, try vg.route(on, &g, .{ .gh = 4, .gw = 4 }, .{}));
    const s: vg.Settings = .{};
    try t.expect(!s.on);
    try t.expectEqual(@as(u32, 16384), s.max_patches);
}

test "ViT graph keys: shape, pool, every fixed address and the epoch tell graphs apart; the output pointer does not" {
    const g = try base.geo();
    const b = base.bind;
    const k = try vg.Key.of(&g, .{ .gh = 4, .gw = 8 }, b, 0);
    try t.expect(!k.eql(try vg.Key.of(&g, .{ .gh = 8, .gw = 4 }, b, 0))); // same patch count, another grid
    try t.expect(!k.eql(try vg.Key.of(&g, .{ .gh = 4, .gw = 8, .pool = 2 }, b, 0)));
    try t.expect(!k.eql(try vg.Key.of(&g, .{ .gh = 4, .gw = 8 }, b, 1)));
    for ([_]vg.Bindings{
        .{ .arena = b.arena + 256, .slab = b.slab, .workspace = b.workspace, .dst = b.dst },
        .{ .arena = b.arena, .slab = b.slab + 256, .workspace = b.workspace, .dst = b.dst },
        .{ .arena = b.arena, .slab = b.slab, .workspace = b.workspace + 256, .dst = b.dst },
    }) |moved| try t.expect(!k.eql(try vg.Key.of(&g, .{ .gh = 4, .gw = 8 }, moved, 0)));
    var other = b;
    other.dst += 4096;
    try t.expect(k.eql(try vg.Key.of(&g, .{ .gh = 4, .gw = 8 }, other, 0)));
    try t.expectEqual(@as(u32, 32), k.patches);
    try t.expectEqual(@as(u32, 2), k.grid_t);
    try t.expectEqual(@as(u32, 1536), k.hidden);
}

fn keyOf(gh: u32) !vg.Key {
    const g = try base.geo();
    return vg.Key.of(&g, .{ .gh = gh, .gw = 4 }, base.bind, 0);
}

test "ViT graph table: capture, hit, miss and least-recently-used eviction in a fixed order" {
    var tb: vg.Table(u32, 3) = .{};
    for ([_]u32{ 2, 4, 6 }, 0..) |gh, i| {
        const l = tb.lookup(try keyOf(gh));
        try t.expectEqual(i, l.miss.slot);
        try t.expectEqual(@as(?u32, null), l.miss.evicted);
        tb.fill(l.miss.slot, try keyOf(gh), gh * 10);
    }
    try t.expectEqual(@as(usize, 3), tb.count());
    try t.expectEqual(@as(usize, 0), tb.lookup(try keyOf(2)).hit); // 2 is now the newest; 4 the oldest
    try t.expectEqual(@as(u32, 20), tb.get(0).*);
    const l = tb.lookup(try keyOf(8));
    try t.expectEqual(@as(usize, 1), l.miss.slot);
    try t.expectEqual(@as(?u32, 40), l.miss.evicted);
    try t.expectEqual(@as(usize, 2), tb.count()); // a failed capture leaves the slot free
    tb.fill(l.miss.slot, try keyOf(8), 80);
    try t.expectEqual(@as(usize, 2), tb.lookup(try keyOf(4)).miss.slot); // 6 was oldest after 8 came in
    try t.expectEqual(@as(u64, 1), tb.stats.hits);
    try t.expectEqual(@as(u64, 5), tb.stats.misses);
    try t.expectEqual(@as(u64, 2), tb.stats.evictions);
    var out: [3]u32 = undefined;
    const dropped = tb.advance(&out);
    try t.expectEqualSlices(u32, &.{ 20, 80 }, dropped);
    try t.expectEqual(@as(u64, 1), tb.epoch);
    try t.expectEqual(@as(usize, 0), tb.count());
}

const Held = struct {
    body: []vp.Node,
    slots: []vp.Slot,

    fn free(h: Held) void {
        t.allocator.free(h.body);
        t.allocator.free(h.slots);
    }
};

const Request = struct { shape: vg.Shape, arena: u64 = base.bind.arena, dst: u64, epoch: bool = false };

/// Serves requests through the table: a miss captures the eager body, a hit replays the held body rebound.
fn serve(tb: *vg.Table(Held, 4), r: Request) !enum { captured, replayed } {
    const g = try base.geo();
    if (r.epoch) {
        var out: [4]Held = undefined;
        for (tb.advance(&out)) |h| h.free();
    }
    const b: vg.Bindings = .{ .arena = r.arena, .slab = base.bind.slab, .workspace = base.bind.workspace, .dst = r.dst };
    const eager = try vx.expand(t.allocator, &g, r.shape, b);
    defer t.allocator.free(eager);
    const want = (try vp.split(eager)).body;
    const key = try vg.Key.of(&g, r.shape, b, tb.epoch);
    switch (tb.lookup(key)) {
        .hit => |i| {
            const h = tb.get(i);
            const body = try t.allocator.dupe(vp.Node, h.body);
            defer t.allocator.free(body);
            vp.rebind(body, h.slots, r.dst);
            try t.expectEqual(want.len, body.len);
            for (body, want) |x, y| try t.expect(std.meta.eql(x, y)); // a replay launches exactly the eager nodes
            return .replayed;
        },
        .miss => |m| {
            if (m.evicted) |h| h.free();
            const body = try t.allocator.dupe(vp.Node, want);
            errdefer t.allocator.free(body);
            const slots = try vp.slots(t.allocator, try vp.split(eager));
            tb.fill(m.slot, key, .{ .body = body[0..], .slots = slots });
            return .captured;
        },
    }
}

test "ViT graph table: mixed images, videos, moved workspaces and epochs replay only what the eager encode runs" {
    var tb: vg.Table(Held, 4) = .{};
    defer for (tb.entries) |e| if (e) |x| x.payload.free();
    const a2 = base.bind.arena + (1 << 20);
    const reqs = [_]struct { Request, bool }{
        .{ .{ .shape = .{ .gh = 4, .gw = 8 }, .dst = 0x1000 }, false },
        .{ .{ .shape = .{ .gh = 8, .gw = 4 }, .dst = 0x2000 }, false }, // same patches, other grid: never a hit
        .{ .{ .shape = .{ .gh = 4, .gw = 8 }, .dst = 0x3000 }, true },
        .{ .{ .shape = .{ .gh = 8, .gw = 8, .pool = 2 }, .dst = 0x4000 }, false },
        .{ .{ .shape = .{ .gh = 8, .gw = 8 }, .dst = 0x5000 }, false },
        .{ .{ .shape = .{ .gh = 4, .gw = 8 }, .arena = a2, .dst = 0x6000 }, false }, // moved workspace: recapture
        .{ .{ .shape = .{ .gh = 8, .gw = 4 }, .dst = 0x7000 }, false }, // evicted by the move: captured again
        .{ .{ .shape = .{ .gh = 8, .gw = 8, .pool = 2 }, .dst = 0x8000 }, true },
        .{ .{ .shape = .{ .gh = 8, .gw = 8, .pool = 2 }, .dst = 0x9000, .epoch = true }, false },
        .{ .{ .shape = .{ .gh = 8, .gw = 8, .pool = 2 }, .dst = 0xa000 }, true },
    };
    for (reqs) |r| try t.expectEqual(r[1], try serve(&tb, r[0]) == .replayed);
    try t.expectEqual(@as(u64, 3), tb.stats.hits);
    try t.expectEqual(@as(u64, 7), tb.stats.misses);
    try t.expectEqual(@as(u64, 2), tb.stats.evictions);
    try t.expectEqual(@as(u64, 4), tb.stats.dropped);
}
