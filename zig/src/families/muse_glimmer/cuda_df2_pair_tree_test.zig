//! Shared DFlash-2 passes that end in tree walks, on the host emulator against each stream's own tree passes.
const std = @import("std");
const lanes = @import("lanes");
const df2 = @import("cuda_dflash2.zig");
const pair = @import("cuda_df2_pair.zig");
const tree_mod = @import("cuda_tree.zig");
const kv_mod = @import("cuda_kv.zig");
const fake = @import("cuda_df2_pair_fake_test.zig");
const rig = @import("cuda_df2_pair_test.zig");
const host = @import("cuda_df2_pair_backend_test.zig");
const t = std.testing;
const D = rig.D;
const both = rig.both;
const params_bytes = @sizeOf(tree_mod.TreeParams);
const parents_bytes = pair.block * @sizeOf(i32);

fn paramsAt(p: *const pair.Pair) u64 {
    return p.sc.in_dev + @offsetOf(pair.Inputs, "tree");
}

fn parentsAt(p: *const pair.Pair) u64 {
    return p.sc.out + @offsetOf(pair.Outputs, "parents");
}

/// `side` walking a tree of at most `nodes`, sampled streams at their own temperature.
fn grown(side: pair.Side, nodes: usize, sampled: bool) pair.Side {
    var out = side;
    out.tree = tree_mod.makeParams(side.pos0, if (sampled) .{ .seed = side.pos0 + 9, .temperature = 0.7 } else null, nodes);
    return out;
}

/// Trees on both sides, on one, and chains, by turns; node limits and sampling change with every case.
fn planted(sides: [2]pair.Side, turn: usize) [2]pair.Side {
    var out = sides;
    for (&out, 0..) |*s, i| if ((turn >> @intCast(i)) & 1 == 0) {
        s.* = grown(s.*, 1 + (turn * 5 + i * 7) % D, (turn + i) % 3 == 0);
    };
    return out;
}

test "pair trees: a shared pass gives each stream its own passes' tree or chain and KV, eagerly and through replays" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    var seed: u64 = 2;
    var turn: usize = 0;
    var seen: [4]usize = @splat(0); // passes of chains, one tree, two; and walks that came back empty
    for ([_]bool{ false, true, true, true, true, true }) |graph| for (rig.cases) |case| {
        seed += 1;
        turn += 1;
        const sides = planted(case, turn);
        stock.fillRings(seed);
        lab.fillRings(seed);
        const want = try stock.serial(sides, false);
        try t.expectEqual(want, try lab.shared(sides, graph));
        try t.expectEqual(stock.ringDigest(null), lab.ringDigest(null));
        var trees: usize = 0;
        for (sides, want) |s, o| if (s.tree) |tr| {
            trees += 1;
            seen[3] += @intFromBool(o.count == 0);
            try t.expect(o.count <= @as(usize, @intCast(tr.max_nodes)));
        };
        seen[trees] += 1;
    };
    for (seen) |n| try t.expect(n > 3);
    // an ordered slot pair has a chain graph and a tree graph, whatever its nodes, seeds and positions
    const n = &lab.dr.draft_graphs;
    try t.expect(n.captures > 6 and n.captures <= 12 and n.replays > n.captures);
    try rig.done(g.?, .{ stock, lab });
}

test "pair trees: a tree pass is the chain pass but for its walks, and an empty walk costs one more walk, no pass" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const p = &lab.dr.pair.?;
    const log = &g.?.log;
    log.clearRetainingCapacity();
    _ = try lab.shared(rig.cases[0], false);
    const chain = try t.allocator.dupe(fake.Op, log.items);
    defer t.allocator.free(chain);
    var empties: usize = 0;
    for (0..40) |seed| {
        lab.fillRings(seed);
        log.clearRetainingCapacity();
        const got = try lab.shared(.{ grown(rig.cases[0][0], 15, false), grown(rig.cases[0][1], 9, true) }, false);
        const empty = @as(usize, @intFromBool(got[0].count == 0)) + @intFromBool(got[1].count == 0);
        empties += empty;
        const ops = log.items;
        try t.expectEqual(chain.len + empty, ops.len);
        for (chain[0 .. chain.len - 2], ops[0 .. chain.len - 2]) |a, b| try t.expectEqual(a, b);
        for (chain[chain.len - 2 ..], ops[chain.len - 2 ..][0..2], 0..) |a, b, i| {
            try t.expectEqual(fake.Id.tree_walk, b.id);
            try t.expectEqualSlices(u64, a.a[0..6], b.a[0..6]); // the same candidates, selector rows and anchor
            try t.expectEqualSlices(u64, &.{ paramsAt(p) + i * params_bytes, a.a[6], parentsAt(p) + i * parents_bytes }, b.a[6..9]);
        }
        for (ops[chain.len..]) |op| try t.expectEqual(fake.Id.walk, op.id);
    }
    try t.expect(empties > 5);
    try rig.done(g.?, .{ stock, lab });
}

/// Faults between the two streams of a tree pass; `lost`: an upload that never lands, so a replay reads older inputs.
fn treeFaults(p: *const pair.Pair) [7]fake.Fault {
    const params = paramsAt(p);
    const parents = parentsAt(p);
    const ui = p.sc.ui + D * 16 * 4;
    return .{
        .{ .alias = .{ .from = params + params_bytes, .to = params } },
        .{ .swap = .{ params, params + params_bytes } },
        .{ .alias = .{ .from = parents + parents_bytes, .to = parents } },
        .{ .swap = .{ parents, parents + parents_bytes } },
        .{ .alias = .{ .from = ui, .to = p.sc.ui } },
        .{ .stray = .{ .out = p.sc.out + D * 4, .to = parents } }, // the second walk rewrites the first tree's first parent
        .{ .lost = p.sc.in_dev },
    };
}

test "pair trees: planted faults between the streams' parameters, parents, candidates and rows are caught" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const p = &lab.dr.pair.?;
    const warm = [2]pair.Side{ grown(rig.side(0, 3, 30), 4, false), grown(rig.side(1, 5, 44), 6, true) };
    const sides = [2]pair.Side{ grown(rig.side(0, 7, 70), 15, false), grown(rig.side(1, 9, 200), 11, true) };
    const seed: u64 = for (0..64) |n| {
        stock.fillRings(n);
        const o = try stock.serial(sides, false);
        if (o[0].count > 2 and o[1].count > 2) break n; // rings from which both sides grow trees
    } else unreachable;
    for (rig.faults(p.sc) ++ treeFaults(p), 0..) |fault, i| for ([_]bool{ false, true }) |graph| {
        _ = try lab.shared(warm, graph); // older inputs on the device, and the graph a replay runs
        stock.fillRings(seed);
        lab.fillRings(seed);
        const want = try stock.serial(sides, false);
        g.?.fault = fault;
        const got = try lab.shared(sides, graph);
        g.?.fault = .none;
        if (std.meta.eql(want, got) and stock.ringDigest(null) == lab.ringDigest(null)) {
            std.debug.print("planted fault {d} went unseen\n", .{i});
            return error.FaultUnseen;
        }
    };
    // a count past what a side asked for never reaches past its own nodes, as in the stock pass
    const few = [2]pair.Side{ grown(sides[0], 2, false), sides[1] };
    const want = for (0..64) |n| {
        for ([_]*rig.Rig{ stock, lab }) |r| r.fillRings(n);
        const o = try stock.serial(few, false);
        if (o[0].count == 2) break o;
    } else unreachable;
    g.?.fault = .{ .stray = .{ .out = p.sc.out + D * 4, .to = parentsAt(p) + D * 4 + 1 } };
    try t.expectEqual(want, try lab.shared(few, false));
    g.?.fault = .none;
    try rig.done(g.?, .{ stock, lab });
}

/// Lets a backend host draft trees: what treeNodes reads.
fn growHost(h: *host.Host, kv: *kv_mod.KvCache) void {
    kv.plan.context = 1 << 20;
    h.engine.kv = kv;
    h.engine.nv = .{ .rows = 32 };
    h.engine.tree_ops = @as(tree_mod.TreeOps, undefined);
}

test "pair trees: a lane holds what its stream's own tree pass drafts, in either order, at any depth and temperature" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const h = try host.Host.open(lab, &.{ 20, 300 });
    var kv: kv_mod.KvCache = undefined;
    growHost(h, &kv);
    var chains: usize = 0;
    for (0..60) |n| {
        const order: [2]usize = if (n % 4 == 2) .{ 1, 0 } else .{ 0, 1 };
        const pending = [2]u32{ @intCast(n * 13 % 500), @intCast((n * 13 + 101) % 500) };
        var asks: [2]lanes.backend.DraftRequest = undefined;
        var sides: [2]pair.Side = undefined;
        for (order, &asks, &sides) |s, *a, *side| {
            h.streams[s].sampling = if (n % 2 == s) .{ .seed = n, .temperature = 0.8 } else null;
            a.* = host.ask(h, s, &.{}, pending[s..][0..1], 1 + @as(u32, @intCast((n + s) % 15)));
            a.rows = null;
            h.len[s] += 1; // nothing was verified between: the next request only stands one row on
            side.* = rig.side(@intCast(s), pending[s], a.position - 1);
            side.tree = tree_mod.makeParams(side.pos0, h.streams[s].sampling, 15);
        }
        for ([_]*rig.Rig{ stock, lab }) |r| r.fillRings(n);
        try h.draft(&asks);
        const want = try stock.serial(sides, false);
        for (order, want, asks) |s, w, a| {
            const l = h.lane(s);
            chains += @intFromBool(w.count == 0);
            const held = if (w.count > 0) w.count else a.depth;
            try t.expectEqual(held, l.held_count);
            try t.expectEqual(w.count > 0, l.held_is_tree);
            try t.expectEqualSlices(u32, w.tokens[0..held], l.held[0..held]);
            try t.expectEqualSlices(i32, w.parents[0..w.count], l.held_parents[0..w.count]);
        }
        try t.expectEqual(stock.ringDigest(null), lab.ringDigest(null));
    }
    try t.expect(chains > 5);
    try t.expectEqual(@as(u64, 60), lab.dr.pair.?.passes);
    h.close();
    try rig.done(g.?, .{ stock, lab });
}

test "pair trees: each stream's room sets its own nodes; without any it takes the chain and the other keeps its tree" {
    var g: ?*fake.Gpu = null;
    const stock, const lab = try both(&g);
    const h = try host.Host.open(lab, &.{ 20, 300 });
    var kv: kv_mod.KvCache = undefined;
    growHost(h, &kv);
    h.engine.use_graphs = false; // the log holds no replays
    const p = &lab.dr.pair.?;
    const f = [_]u32{ 6, 7 };
    for ([_]struct { context: usize, nodes: [2]i32, rows: usize = 32, kernels: bool = true }{
        .{ .context = 1 << 20, .nodes = .{ 15, 15 } },
        .{ .context = 300 + 9, .nodes = .{ 15, 8 } }, // the pending token's row, then eight
        .{ .context = 300 + 6, .nodes = .{ 15, 0 } }, // five rows, fewer than the six drafts asked for
        .{ .context = 1 << 20, .nodes = .{ 9, 9 }, .rows = 10 },
        .{ .context = 1 << 20, .nodes = .{ 0, 0 }, .kernels = false },
    }) |x| {
        kv.plan.context = x.context;
        h.engine.nv.rows = x.rows;
        h.engine.tree_ops = if (x.kernels) @as(tree_mod.TreeOps, undefined) else null;
        var asks = [2]lanes.backend.DraftRequest{ host.ask(h, 0, &.{}, f[0..1], 6), host.ask(h, 1, &.{}, f[1..2], 6) };
        for (&asks) |*a| a.rows = null;
        for (&h.streams) |*s| s.sampling = null;
        const passes = p.passes;
        g.?.log.clearRetainingCapacity();
        try h.draft(&asks);
        try t.expectEqual(passes + 1, p.passes);
        var walks: usize = 0;
        for (g.?.log.items) |op| walks += @intFromBool(op.id == .tree_walk);
        try t.expect((walks == 0) == !x.kernels);
        for (x.nodes, 0..) |n, i| {
            try t.expectEqual(n, p.host.tree[i].max_nodes);
            const l = h.lane(i);
            if (n == 0) try t.expect(!l.held_is_tree and l.held_count == 6) else try t.expect(l.held_count <= @as(usize, @intCast(n)) or !l.held_is_tree);
        }
    }
    h.close();
    try rig.done(g.?, .{ stock, lab });
}
