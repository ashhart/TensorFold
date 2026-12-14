//! TF_QWEN4_DFLASH_SHARED_2: rounds of exactly two drafting readers share one 8-row pass; replies stay plain.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const fixtures = @import("qwen27_dflash").fixtures;
const lt = @import("dflash2_lanes_test.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const D = @import("numeric_lanes_test.zig").D;
const A = @import("lanes_adapter.zig").Adapter(@import("engine.zig").Engine(n.G), D, L);
const drafter_ = @import("dflash2_drafter.zig");
const Drafter = drafter_.Drafter(L);

test "Qwen4 DFlash2 shared 2: the pass takes exactly two readers each under the pair rows" {
    var s: L.Stream = undefined;
    const Case = struct { pair: u32 = drafter_.pair_rows, stock: u32 = 8, depths: []const u32, want: ?u32 };
    const cases = [_]Case{
        .{ .depths = &.{ 3, 3 }, .want = 4 },
        .{ .depths = &.{ 1, 3 }, .want = 4 },
        .{ .pair = 0, .depths = &.{ 3, 3 }, .want = null },
        .{ .depths = &.{3}, .want = null },
        .{ .depths = &.{ 3, 3, 3 }, .want = null },
        .{ .depths = &.{ 3, 3, 3, 3 }, .want = null },
        .{ .depths = &.{ 4, 3 }, .want = null },
        .{ .depths = &.{ 3, 7 }, .want = null },
        .{ .depths = &.{ 0, 3 }, .want = null },
        .{ .stock = 4, .depths = &.{ 3, 3 }, .want = null },
    };
    try t.expectEqual(@as(u32, 4), drafter_.pair_rows);
    for (cases) |c| {
        var holds: [4]L.drafter.Hold = undefined;
        for (holds[0..c.depths.len], c.depths) |*h, depth| h.* = .{ .stream = &s, .pending = 1, .position = 1, .depth = depth };
        try t.expectEqual(c.want, Drafter.pairBlock(c.pair, c.stock, holds[0..c.depths.len]));
    }
}

/// What each draft round held, and whether it took the shared pair pass.
const Seen = struct {
    inner: *const fn (ptr: *anyopaque, absorbs: []const L.drafter.Absorb, holds: []const L.drafter.Hold) anyerror!void = undefined,
    drafter: *Drafter = undefined,
    readers: [5]u32 = @splat(0),
    paired: u32 = 0,
    two_deepest: u32 = 0,
    wrong: u32 = 0,
    fn round(p: *anyopaque, absorbs: []const L.drafter.Absorb, holds: []const L.drafter.Hold) anyerror!void {
        const before = seen.drafter.pair_rounds;
        try seen.inner(p, absorbs, holds);
        const took = seen.drafter.pair_rounds - before;
        seen.readers[@min(holds.len, 4)] += 1;
        if (holds.len == 2) for (holds) |h| {
            seen.two_deepest = @max(seen.two_deepest, h.depth);
        };
        const want = Drafter.pairBlock(seen.drafter.pair_block, seen.drafter.graph.config.block, holds) != null;
        if (took > @intFromBool(want)) seen.wrong += 1;
        seen.paired += @intCast(took);
    }
};
var seen: Seen = .{};

/// Readers join at rounds 0, 2 and 4 (1, 2, then 3 drafting) and leave as their replies end (2, then 1).
fn staggered(on: bool) !void {
    var f = try lt.Fx.open(3);
    defer f.deinit();
    var none: lt.Taps = .{ .adapter = undefined };
    defer none.deinit();
    const plain = try lt.replies(&f, 1, .{}, &none);
    defer lt.free(plain);
    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();
    var drawer: D = .{};
    var adapter = try A.init(a, f.e, &drawer);
    defer adapter.deinitDrained();
    var platform: lt.Platform = .{ .b = f.b };
    const serve = try lt.Serve.open(a, &platform, f.e, &adapter, &graph, 7, 0.01);
    defer serve.deinit();
    try t.expectEqual(@as(u32, 0), serve.drafter.pair_block);
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), serve.drafter.drafter());
    defer wrap.deinit();
    var facts = wrap.facts(adapter.facts());
    facts.copy_drafts = false;
    try t.expectEqual(@as(u32, 0), facts.pair_drafts);
    if (on) {
        serve.drafter.pair_block = drafter_.pair_rows;
        facts.pair_drafts = drafter_.pair_rows - 1;
    }
    var vtable = serve.drafter.drafter().vtable.*;
    seen = .{ .inner = vtable.draft_round.?, .drafter = &serve.drafter };
    vtable.draft_round = Seen.round;
    wrap.drafter.vtable = &vtable;
    var cfg = try L.Config.init(a, facts, 8, 7);
    defer cfg.deinit(a);
    cfg.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &cfg, wrap.backend(), clock.clock());
    defer core.deinit();
    const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const max_new = [_]u32{ 20, 20, 8 };
    var streams: [3]L.Stream = undefined;
    for (&streams, max_new, 0..) |*st, most, i| st.* = try L.Stream.init(a, .{ .id = "abc"[i..][0..1], .prompt = &prompt, .max_new = most, .drafts = true });
    defer for (&streams) |*st| st.deinit(a);
    var added: usize = 0;
    var steps: usize = 0;
    while (added < streams.len or core.activeCount() > 0) : (steps += 1) {
        try t.expect(steps < 200);
        if (added < streams.len and steps == 2 * added) {
            try core.addStream(&streams[added]);
            added += 1;
        }
        if (core.activeCount() > 0) try core.step();
    }
    for (&streams, max_new) |*st, most| try t.expectEqualSlices(u32, plain[0][0..most], st.emitted());
}

test "Qwen4 DFlash2 shared 2: off by default, two readers keep the stock block and replies equal plain" {
    try staggered(false);
    try t.expectEqual(@as(u32, 0), seen.paired);
    try t.expectEqual(@as(u32, 0), seen.wrong);
    try t.expect(seen.readers[2] > 0);
    // the stock rounds of two draft past the pair rows, so the cap below is the flag's own
    try t.expect(seen.two_deepest >= drafter_.pair_rows);
}

test "Qwen4 DFlash2 shared 2: on, rounds of two share an 8-row pass through 1, 2, 3 readers; replies equal plain" {
    try staggered(true);
    try t.expect(seen.readers[1] > 0 and seen.readers[2] > 0 and seen.readers[3] > 0);
    try t.expect(seen.paired > 0);
    try t.expectEqual(@as(u32, 0), seen.wrong);
    try t.expect(seen.two_deepest > 0 and seen.two_deepest < drafter_.pair_rows);
    try t.expect(2 * drafter_.pair_rows == 8);
}
