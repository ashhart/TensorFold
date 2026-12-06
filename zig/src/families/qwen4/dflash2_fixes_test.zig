//! #6604 review fixes: a failed context submit, more live streams than 16, and the target tap rings in the charge.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const op = @import("../qwen27/dflash/operators.zig");
const execution = @import("../qwen27/dflash/execution.zig");
const fixtures = @import("../qwen27/dflash/fixtures.zig");
const lt = @import("dflash2_lanes_test.zig");
const ops_ = @import("dflash2_ops.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const D = @import("numeric_lanes_test.zig").D;
const A = @import("lanes_adapter.zig").Adapter(@import("engine.zig").Engine(n.G), D, L);

const Drafting = struct {
    f: lt.Fx,
    drawer: D = .{},
    adapter: A = undefined,
    store: fixtures.Store,
    graph: @import("../qwen27/dflash/weights.zig").Graph = undefined,
    platform: lt.Platform = undefined,
    s: *lt.Serve = undefined,
    fn open(x: *Drafting) !void {
        x.adapter = try A.init(a, x.f.e, &x.drawer);
        lt.seed(&x.store);
        x.graph = try x.store.graph(a);
        x.platform = .{ .b = x.f.b };
        x.s = try lt.Serve.open(a, &x.platform, x.f.e, &x.adapter, &x.graph, 7, 0.01);
    }
    fn close(x: *Drafting) void {
        x.s.deinit();
        x.graph.deinit();
        x.adapter.deinitDrained();
        x.store.deinit();
        x.f.deinit();
    }
    fn append(x: *Drafting, context: op.Context, rows: u32) !void {
        var positions: [8]u64 = undefined;
        for (positions[0..rows], 0..) |*p, i| p.* = context.end + i;
        const c = lt.draftConfig();
        const view: op.View = .{ .handle = 1, .rows = rows, .width = c.tapWidth(), .stride = c.tapWidth(), .dtype = .bf16 };
        const next: op.Context = .{ .cache = context.cache, .begin = context.begin, .end = context.end + rows };
        try execution.append(x.s.o.ops(), &x.graph, .{ .mode = .bf16_reference }, context, view, positions[0..rows], next);
    }
};

test "Qwen4 DFlash2 context: a failed append submit fails, keeps the kept range, and later draft use fails closed" {
    var x: Drafting = .{ .f = try lt.Fx.open(1), .store = try fixtures.Store.initConfig(a, lt.draftConfig()) };
    defer x.close();
    try x.open();
    const h = try x.s.o.reset(0);
    try x.append(.{ .cache = h, .begin = 0, .end = 0 }, 4);
    const kept = x.s.o.caches[0];
    try t.expectEqual([2]u64{ 0, 4 }, [2]u64{ kept.begin, kept.end });
    x.f.e.gpu.fail_submit = true;
    try t.expectError(error.PlantedSubmit, x.append(.{ .cache = h, .begin = 0, .end = 4 }, 4));
    // rows 4..8 were never written: the cache still keeps [0, 4)
    try t.expectEqual([2]u64{ 0, 4 }, [2]u64{ x.s.o.caches[0].begin, x.s.o.caches[0].end });
    x.f.e.gpu.fail_submit = false;
    // a retry, or a draft over the kept rows, fails closed after failed device work
    try t.expectError(error.DFlash2DeviceFailed, x.append(.{ .cache = h, .begin = 0, .end = 4 }, 4));
    try t.expectError(error.DFlash2DeviceFailed, execution.forwardBlock(x.s.o.ops(), &x.graph, .{ .mode = .bf16_reference }, .{ .cache = h, .begin = 0, .end = 4 }, 3, x.graph.config.block));
    try t.expectEqual([2]u64{ 0, 4 }, [2]u64{ x.s.o.caches[0].begin, x.s.o.caches[0].end });
}

test "Qwen4 DFlash2 lanes: 17 live drafting streams on 17 slots draft and equal plain, twice on the same slots" {
    var f = try lt.Fx.open(17);
    defer f.deinit();
    var none: lt.Taps = .{ .adapter = undefined };
    defer none.deinit();
    const plain = try lt.replies(&f, 17, .{}, &none);
    defer lt.free(plain);
    // the second run reuses every slot and drafter entry the first released
    for (0..2) |_| {
        var unused: lt.Taps = .{ .adapter = undefined };
        defer unused.deinit();
        const out = try lt.replies(&f, 17, .{ .depth = 3, .real = true }, &unused);
        defer lt.free(out);
        for (out, plain) |o, want| try t.expectEqualSlices(u32, want, o);
    }
}

test "Qwen4 DFlash2 budget: the charge holds the target tap rings the engine allocates, at 1, 2, 4 and 8 slots" {
    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    for ([_]usize{ 1, 2, 4, 8 }) |slots| {
        var f = try lt.Fx.openWindow(slots, 16); // the serving window
        defer f.deinit();
        const before = f.b.held;
        try f.e.keepFeatures(graph.config.tapIds());
        const rings = f.b.held - before;
        // 32 rows (twice the window) of two 256-wide bf16 taps, per slot
        try t.expectEqual(slots * 32 * 2 * 256 * 2, rings);
        try t.expectEqual(ops_.deviceBytes(&graph, slots) + rings, lt.Serve.deviceBytes(&graph, slots));
    }
}

test "Qwen4 DFlash2 budget: a ring allocation failing part way frees nothing early, leaks nothing, and a retry completes" {
    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    var f = try lt.Fx.openWindow(4, 16);
    defer f.deinit();
    const before = f.b.held;
    f.b.fail_alloc = f.b.allocs + 3; // the third slot's ring
    try t.expectError(error.PlantedAllocation, f.e.keepFeatures(graph.config.tapIds()));
    try t.expect(!f.e.features);
    try t.expectEqual(@as(usize, 2 * 32 * 2 * 256 * 2), f.b.held - before);
    f.b.fail_alloc = 0;
    try f.e.keepFeatures(graph.config.tapIds());
    try t.expectEqual(@as(usize, 4 * 32 * 2 * 256 * 2), f.b.held - before);
}

/// The draft graph with layer `layer`'s `which` tensor made rank 3, so its encode fails there by name.
fn broken(x: *Drafting, layer: usize, comptime which: []const u8) !@import("../qwen27/dflash/weights.zig").Graph {
    var g = x.graph;
    const layers = try a.dupe(@TypeOf(x.graph.layers[0]), x.graph.layers);
    @field(layers[layer].attention, which).rank = 3;
    g.layers = layers;
    return g;
}

test "Qwen4 DFlash2 context: an append failing after its first layer, or a stage whose frame fails, keeps the range" {
    var x: Drafting = .{ .f = try lt.Fx.open(1), .store = try fixtures.Store.initConfig(a, lt.draftConfig()) };
    defer x.close();
    try x.open();
    const h = try x.s.o.reset(0);
    try x.append(.{ .cache = h, .begin = 0, .end = 0 }, 4);
    // layer 0's rows sit past the kept end when layer 1 fails: the abort keeps [0, 4) and the next append works
    const bad = try broken(&x, 1, "k");
    defer a.free(bad.layers);
    const good = x.graph;
    x.graph = bad;
    try t.expectError(error.DraftOperatorShape, x.append(.{ .cache = h, .begin = 0, .end = 4 }, 4));
    x.graph = good;
    try t.expectEqual([2]u64{ 0, 4 }, [2]u64{ x.s.o.caches[0].begin, x.s.o.caches[0].end });
    try x.append(.{ .cache = h, .begin = 0, .end = 4 }, 4);
    try t.expectEqual([2]u64{ 0, 8 }, [2]u64{ x.s.o.caches[0].begin, x.s.o.caches[0].end });
    // a stage, then the block's forward fails on the host: the abort takes the range back, nothing is failed
    var positions = [_]u64{ 8, 9, 10, 11 };
    const c = lt.draftConfig();
    const view: op.View = .{ .handle = 1, .rows = 4, .width = c.tapWidth(), .stride = c.tapWidth(), .dtype = .bf16 };
    const prep: op.Preparation = .{ .mode = .bf16_reference };
    const from: op.Context = .{ .cache = h, .begin = 0, .end = 8 };
    const next: op.Context = .{ .cache = h, .begin = 0, .end = 12 };
    const forward = try broken(&x, 1, "q");
    defer a.free(forward.layers);
    try t.expectError(error.DraftOperatorShape, execution.appendBlock(x.s.o.ops(), &forward, prep, from, view, &positions, next, 3, c.block));
    try t.expectEqual([2]u64{ 0, 8 }, [2]u64{ x.s.o.caches[0].begin, x.s.o.caches[0].end });
    // a stage whose frame then fails to submit: the range goes back and later draft use fails closed
    x.f.e.gpu.fail_submit = true;
    try t.expectError(error.PlantedSubmit, execution.appendBlock(x.s.o.ops(), &x.graph, prep, from, view, &positions, next, 3, c.block));
    x.f.e.gpu.fail_submit = false;
    try t.expectEqual([2]u64{ 0, 8 }, [2]u64{ x.s.o.caches[0].begin, x.s.o.caches[0].end });
    try t.expectError(error.DFlash2DeviceFailed, x.append(from, 4));
}

test "Qwen4 DFlash2 drafter: entries follow the slots: 17 open, an 18th is refused by name, a released one is reused" {
    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    var ops: lt.Ops = .{};
    const Unused = struct {
        fn cache(_: *anyopaque, _: *L.Stream) !u64 {
            return 1;
        }
    };
    var d = try @import("dflash2_drafter.zig").Drafter(L).init(a, ops.ops(), &graph, .{ .ptr = &ops, .taps = undefined, .cache = Unused.cache }, 1, 0.01, 17);
    defer d.deinit();
    const v = d.drafter();
    var ss: [18]L.Stream = undefined;
    for (&ss, 0..) |*s, i| s.* = try L.Stream.init(a, .{ .id = "abcdefghijklmnopqr"[i..][0..1], .prompt = &.{ 1, 2 }, .max_new = 2, .drafts = true });
    defer for (&ss) |*s| s.deinit(a);
    for (ss[0..17]) |*s| try v.vtable.open(v.ptr, s);
    try t.expectError(error.DFlash2TooManyStreams, v.vtable.open(v.ptr, &ss[17]));
    v.vtable.release(v.ptr, &ss[3]); // a released or cancelled stream's entry goes back
    try v.vtable.open(v.ptr, &ss[17]);
    try t.expectError(error.DFlash2TooManyStreams, v.vtable.open(v.ptr, &ss[3]));
}
