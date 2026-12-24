//! GLM-5.4 (glm_loop) on CUDA: each layer run's stored layer, key banks and top-k source, as Metal runs them.
const std = @import("std");
const loop_config = @import("config_loop.zig");

/// The most layer runs a plan holds: the release's 106 with room for smaller checkpoints' and longer loops.
pub const max_runs = 192;

/// Where one layer run writes its new key row and reads the keys it attends.
pub const Run = struct {
    /// The stored layer whose weights the run executes.
    layer: u32,
    /// 0 for the prelude, the first pass of the loop and the coda; 1 and up for the loop's later passes.
    cycle: u32,
    /// The full key bank (one per stored layer) the run reads its top-k keys from: always its own layer's.
    full_bank: u32,
    /// A later pass's ring of its own newest keys, written and read besides the full bank; null on cycle 0.
    ring: ?u32,
    /// The run whose indexer picked the top-k keys this run attends: itself when it runs its own indexer.
    anchor: u32,
    /// The dense index of `anchor` among the runs that run an indexer: the top-k bank this run reads.
    pick_bank: u32,
    /// Whether this run runs its own indexer (a cycle-0 run of a layer with a full indexer).
    indexer: bool,

    /// A later pass attends two banks: the top-k of cycle 0's keys and the window of its own newest keys.
    pub fn dual(r: Run) bool {
        return r.ring != null;
    }
};

/// Every run of one token through the checkpoint, in order, and the banks those runs need.
pub const Plan = struct {
    runs: [max_runs]Run = undefined,
    len: u32 = 0,
    /// Full key banks: one per stored layer.
    full_banks: u32 = 0,
    /// Later-pass rings: one per run of the loop after its first pass.
    rings: u32 = 0,
    /// Top-k banks: one per run that runs an indexer.
    pick_banks: u32 = 0,
    /// The newest keys a later pass adds to the first pass's top-k.
    window: u32 = 0,

    pub fn slice(p: *const Plan) []const Run {
        return p.runs[0..p.len];
    }

    /// A ring's rows: the window and the most rows one launch stores, so a chunk never laps a key it still reads.
    pub fn ringCap(p: *const Plan, max_rows: u32) u32 {
        return p.window + @max(max_rows, 1);
    }
};

pub const Error = error{ TooManyLoopRuns, LoopWithoutIndexer, BadLoopShape };

/// The plan of `l` where layer i shares the indexer of the last full layer before it when `shared` holds i.
pub fn plan(l: loop_config.Loop, shared: anytype) Error!Plan {
    if (l.cycles == 0 or l.body == 0 or l.window == 0) return error.BadLoopShape;
    const runs = l.runs();
    if (runs > max_runs) return error.TooManyLoopRuns;
    const layers = l.prelude + l.body + l.coda;
    const loop_end = l.prelude + l.body; // the first run after the loop's first pass
    const coda_run = l.prelude + l.body * l.cycles; // the first run of the coda
    var p: Plan = .{ .len = runs, .full_banks = layers, .window = l.window };
    var anchor: ?u32 = null;
    var banks: u32 = 0;
    for (0..runs) |i_usize| {
        const i: u32 = @intCast(i_usize);
        const layer = l.layerOf(i);
        const later = i >= loop_end and i < coda_run;
        if (later) {
            // a later pass reads its layer's first-pass picks: run `layer` is that pass (earlier runs map 1:1)
            const first = p.runs[layer];
            p.runs[i] = .{
                .layer = layer,
                .cycle = (i - l.prelude) / l.body,
                .full_bank = layer,
                .ring = p.rings,
                .anchor = first.anchor,
                .pick_bank = first.pick_bank,
                .indexer = false,
            };
            p.rings += 1;
            continue;
        }
        const own = !shared.isSet(layer);
        if (own) {
            anchor = i;
            banks += 1;
        }
        const a = anchor orelse return error.LoopWithoutIndexer;
        p.runs[i] = .{ .layer = layer, .cycle = 0, .full_bank = layer, .ring = null, .anchor = a, .pick_bank = banks - 1, .indexer = own };
    }
    p.pick_banks = banks;
    return p;
}

/// The plan of a parsed GLM-5.4 checkpoint.
pub fn fromConfig(c: @import("config.zig").Config) Error!Plan {
    return plan(c.loop, c.shared);
}

/// Refuses a plan off the loop rules: layers, full banks, rings on later passes only, and each run's top-k source.
pub fn check(p: *const Plan, l: loop_config.Loop, shared: anytype) error{BrokenLoopPlan}!void {
    if (p.len != l.runs()) return error.BrokenLoopPlan;
    const loop_end = l.prelude + l.body;
    const coda_run = l.prelude + l.body * l.cycles;
    var newest: ?u32 = null;
    var banks: u32 = 0;
    var rings: u32 = 0;
    for (p.slice(), 0..) |r, i_usize| {
        const i: u32 = @intCast(i_usize);
        if (r.layer != l.layerOf(i) or r.full_bank != r.layer) return error.BrokenLoopPlan;
        if (i >= loop_end and i < coda_run) {
            const first = p.runs[r.layer];
            if (r.ring != rings or r.indexer or r.cycle != (i - l.prelude) / l.body) return error.BrokenLoopPlan;
            if (r.anchor != first.anchor or r.pick_bank != first.pick_bank) return error.BrokenLoopPlan;
            rings += 1;
            continue;
        }
        if (r.ring != null or r.cycle != 0 or r.indexer == shared.isSet(r.layer)) return error.BrokenLoopPlan;
        if (r.indexer) {
            newest = i;
            banks += 1;
        }
        if (newest == null or r.anchor != newest.? or r.pick_bank + 1 != banks) return error.BrokenLoopPlan;
    }
    if (rings != p.rings or banks != p.pick_banks or p.full_banks != l.prelude + l.body + l.coda) return error.BrokenLoopPlan;
}

const t = std.testing;
const Shared = std.StaticBitSet(96);

/// The release's indexer pattern: full on layers 0-2, every fourth from 6, and the loop's and coda's first layers.
fn releaseShared(l: loop_config.Loop) Shared {
    var s: Shared = .empty;
    for (0..l.prelude + l.body + l.coda) |i| {
        const full = i < 3 or (i >= 6 and (i - 6) % 4 == 0) or i == l.prelude or i == l.prelude + l.body;
        if (!full) s.set(i);
    }
    return s;
}

test "GLM-5.4 CUDA loop: the release runs 106 layers, the loop's 28 twice, with one ring per later run" {
    const l: loop_config.Loop = .{ .prelude = 26, .body = 28, .coda = 24 };
    const p = try plan(l, releaseShared(l));
    try t.expectEqual(@as(u32, 106), p.len);
    try t.expectEqual(@as(u32, 78), p.full_banks);
    try t.expectEqual(@as(u32, 28), p.rings);
    try t.expectEqual(@as(u32, 128 + 16), p.ringCap(16));
    try t.expectEqual(@as(u32, 129), p.ringCap(0));
    for (p.slice(), 0..) |r, i| {
        try t.expectEqual(l.layerOf(@intCast(i)), r.layer);
        try t.expectEqual(r.layer, r.full_bank);
        const later = i >= 54 and i < 82;
        try t.expectEqual(later, r.dual());
        try t.expectEqual(@as(u32, if (later) 1 else 0), r.cycle);
        if (later) try t.expectEqual(@as(u32, @intCast(i - 54)), r.ring.?);
    }
}

test "GLM-5.4 CUDA loop: the released config.json plans 106 runs that keep the loop rules" {
    var problem: @import("config_fields").Problem = .{};
    const c = try loop_config.parse(t.allocator, @embedFile("glm54_config_fixture.json"), &problem);
    const p = try fromConfig(c);
    try check(&p, c.loop, c.shared);
    try t.expectEqual(@as(u32, 106), p.len);
    try t.expectEqual(@as(u32, 28), p.rings);
}

test "GLM-5.4 CUDA loop: a later pass reads its first pass's picks and runs no indexer of its own" {
    const l: loop_config.Loop = .{ .prelude = 26, .body = 28, .coda = 24 };
    const p = try plan(l, releaseShared(l));
    const runs = p.slice();
    for (runs[54..82], 26..) |r, first| {
        try t.expect(!r.indexer);
        try t.expectEqual(runs[first].anchor, r.anchor);
        try t.expectEqual(runs[first].pick_bank, r.pick_bank);
        try t.expectEqual(runs[first].layer, r.layer);
    }
    // the coda opens on its own indexer: no run of the coda reads a pick the loop made
    try t.expect(runs[82].indexer);
    for (runs[82..]) |r| try t.expect(r.anchor >= 82);
}

test "GLM-5.4 CUDA loop: each cycle-0 run reads the newest indexer at or before it, one top-k bank per indexer" {
    const l: loop_config.Loop = .{ .prelude = 26, .body = 28, .coda = 24 };
    const shared = releaseShared(l);
    const p = try plan(l, shared);
    var banks: u32 = 0;
    for (p.slice(), 0..) |r, i| {
        if (r.dual()) continue;
        try t.expectEqual(!shared.isSet(r.layer), r.indexer);
        if (r.indexer) {
            try t.expectEqual(@as(u32, @intCast(i)), r.anchor);
            try t.expectEqual(banks, r.pick_bank);
            banks += 1;
        } else {
            try t.expect(r.anchor < i);
            try t.expect(p.runs[r.anchor].indexer);
            for (r.anchor + 1..i) |j| try t.expect(p.runs[j].dual() or !p.runs[j].indexer);
        }
    }
    try t.expectEqual(banks, p.pick_banks);
}

test "GLM-5.4 CUDA loop: three passes keep one ring per later run, each pass reading the first pass's picks" {
    const l: loop_config.Loop = .{ .prelude = 2, .body = 3, .coda = 2, .cycles = 3, .window = 4 };
    var shared: Shared = .empty;
    shared.set(3);
    shared.set(6);
    const p = try plan(l, shared);
    try t.expectEqual(@as(u32, 2 + 9 + 2), p.len);
    try t.expectEqual(@as(u32, 6), p.rings);
    const want_layers = [_]u32{ 0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6 };
    const want_cycle = [_]u32{ 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0 };
    for (p.slice(), want_layers, want_cycle) |r, layer, cycle| {
        try t.expectEqual(layer, r.layer);
        try t.expectEqual(cycle, r.cycle);
    }
    // run 3 (layer 3) shares run 2's indexer; its later passes read that bank too
    try t.expectEqual(@as(u32, 2), p.runs[3].anchor);
    try t.expectEqual(@as(u32, 2), p.runs[6].anchor);
    try t.expectEqual(@as(u32, 2), p.runs[9].anchor);
    try t.expectEqual(@as(u32, 11), p.runs[12].anchor);
}

test "GLM-5.4 CUDA loop: no indexer before a run, no loop, no window or too many runs are refused" {
    const l: loop_config.Loop = .{ .prelude = 2, .body = 2, .coda = 2 };
    var first_shared: Shared = .empty;
    first_shared.set(0);
    try t.expectError(error.LoopWithoutIndexer, plan(l, first_shared));
    try t.expectError(error.BadLoopShape, plan(.{ .prelude = 2, .body = 0, .coda = 2 }, Shared.empty));
    try t.expectError(error.BadLoopShape, plan(.{ .prelude = 2, .body = 2, .coda = 2, .cycles = 0 }, Shared.empty));
    try t.expectError(error.BadLoopShape, plan(.{ .prelude = 2, .body = 2, .coda = 2, .window = 0 }, Shared.empty));
    try t.expectError(error.TooManyLoopRuns, plan(.{ .prelude = 30, .body = 30, .coda = 30, .cycles = 8 }, Shared.empty));
}

test "GLM-5.4 CUDA loop: plans of every shape pass the loop rules; planted routing faults are each refused" {
    const l: loop_config.Loop = .{ .prelude = 26, .body = 28, .coda = 24 };
    const shared = releaseShared(l);
    const good = try plan(l, shared);
    try check(&good, l, shared);
    for ([_]loop_config.Loop{
        .{ .prelude = 1, .body = 1, .coda = 1 },
        .{ .prelude = 2, .body = 3, .coda = 2, .cycles = 3, .window = 4 },
        .{ .prelude = 4, .body = 5, .coda = 6, .cycles = 4 },
    }) |small| {
        const s = releaseShared(small);
        try check(&try plan(small, s), small, s);
    }
    const Fault = enum { run_bank, no_ring, newer_picks, own_indexer, extra_cycle, older_indexer };
    for (std.enums.values(Fault)) |fault| {
        var bad = good;
        switch (fault) {
            .run_bank => bad.runs[60].full_bank = 60, // a later pass on the bank of its run index, not its layer's
            .no_ring => bad.runs[60].ring = null, // a later pass without its ring: its own newest keys are lost
            .newer_picks => bad.runs[60].pick_bank += 9, // a later pass on newer picks than its first pass's
            .own_indexer => bad.runs[60].indexer = true, // a later pass running an indexer over cycle 0's keys
            .extra_cycle => { // a coda run on a loop layer: one cycle too many
                bad.runs[83].layer -= 28;
                bad.runs[83].full_bank -= 28;
            },
            .older_indexer => bad.runs[7].anchor -= 1, // a shared run on an older indexer's picks
        }
        try t.expectError(error.BrokenLoopPlan, check(&bad, l, shared));
    }
}
