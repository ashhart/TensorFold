//! #6604 review fixes: a failed context submit, more live streams than 16, and the target tap rings in the charge.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const op = @import("qwen27_dflash").operators;
const execution = @import("qwen27_dflash").execution;
const fixtures = @import("qwen27_dflash").fixtures;
const dcfg = @import("qwen27_dflash").config;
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
    graph: @import("qwen27_dflash").weights.Graph = undefined,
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

fn draftConfig64() dcfg.Config {
    var c = fixtures.toy;
    c.hidden = 256;
    c.target_layers = 2;
    c.taps = .{ 0, 1, 0, 0, 0, 0, 0, 0 };
    c.tap_count = 2;
    return c;
}

fn openFx64(streams: usize) !lt.Fx {
    var arena: std.heap.ArenaAllocator = .init(a);
    errdefer arena.deinit();
    const mem = arena.allocator();
    const base = @embedFile("fixtures/native-dense.json");
    const text = try std.mem.replaceOwned(u8, mem, base, "\"vocab_size\": 32", "\"vocab_size\": 64");
    var p: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(a, text, &p);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    errdefer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").writeNonzero(tmp, mem, &c);
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const b = try mem.create(n.B);
    b.* = .{};
    const e = try @import("engine.zig").Engine(n.G).open(a, t.io, path, b, .{ .capacity = 48, .window = 8, .streams = streams, .budget = std.math.maxInt(u64) }, &p, n.Loader{});
    return .{ .arena = arena, .tmp = tmp, .b = b, .e = e };
}

fn putBf16(bytes: []u8, element: usize, bits: u16) void {
    std.mem.writeInt(u16, bytes[element * 2 ..][0..2], bits, .little);
}

test "Qwen4 DFlash2 budget: the pruned draft-head copy is charged in admission" {
    const env_name = "TF_QWEN4_DFLASH_VOCAB";
    const sys = @import("sys");
    const saved = if (sys.getenv(env_name)) |v| try a.dupeSentinel(u8, v, 0) else null;
    defer {
        if (saved) |v| {
            _ = sys.env.setenv(env_name, v, 1);
            a.free(v);
        } else _ = sys.env.unsetenv(env_name);
    }
    _ = sys.env.unsetenv(env_name);
    var store = try fixtures.Store.init(a);
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    const full = ops_.deviceBytes(&graph, 1);
    try t.expectEqual(@as(usize, 0), ops_.prunedHeadBytes(graph.config.vocab, graph.config.hidden, true));
    try t.expectEqual(@as(c_int, 0), sys.env.setenv(env_name, "32", 1));
    const pruned = @as(usize, 32) * graph.config.hidden * 2;
    try t.expectEqual(pruned, ops_.prunedHeadBytes(graph.config.vocab, graph.config.hidden, true));
    try t.expectEqual(@as(usize, 0), ops_.prunedHeadBytes(graph.config.vocab, graph.config.hidden, false));
    try t.expectEqual(full + pruned, ops_.deviceBytes(&graph, 1));
    try t.expectEqual(full, ops_.deviceBytesHead(&graph, 1, false));
    try t.expectEqual(@as(c_int, 0), sys.env.setenv(env_name, "98592", 1));
    try t.expectEqual(@as(usize, 403_832_832), ops_.prunedHeadBytes(248320, 2048, true));
    try t.expectEqual(@as(usize, 0), ops_.prunedHeadBytes(248320, 2048, false));
    try t.expectEqual(@as(c_int, 0), sys.env.setenv(env_name, "0", 1));
    try t.expectEqual(full, ops_.deviceBytes(&graph, 1));
}

test "Qwen4 DFlash2 pruned head: scalar and batched lattice candidates are remapped to full target IDs" {
    const env_name = "TF_QWEN4_DFLASH_VOCAB";
    const sys = @import("sys");
    const saved = if (sys.getenv(env_name)) |v| try a.dupeSentinel(u8, v, 0) else null;
    defer {
        if (saved) |v| {
            _ = sys.env.setenv(env_name, v, 1);
            a.free(v);
        } else _ = sys.env.unsetenv(env_name);
    }
    _ = sys.env.unsetenv(env_name);
    var f = try openFx64(1);
    defer f.deinit();
    var store = try fixtures.Store.initConfig(a, draftConfig64());
    defer store.deinit();
    lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();
    var drawer: D = .{};
    var adapter = try A.init(a, f.e, &drawer);
    defer adapter.deinitDrained();
    var platform: lt.Platform = .{ .b = f.b };
    try t.expectEqual(@as(c_int, 0), sys.env.setenv(env_name, "32", 1));
    const serve = try lt.Serve.open(a, &platform, f.e, &adapter, &graph, 7, 0.01);
    defer serve.deinit();
    _ = sys.env.unsetenv(env_name);

    const c = graph.config;
    const ph = &(serve.o.pruned_head orelse return error.TestExpectedPrunedHead);
    try t.expectEqual(@as(c_int, 32), ph.params.n);
    try t.expectEqual(@as(c_int, @intCast(c.hidden)), ph.params.k);
    // Keep the prefix plan's 32-row shape, but test a two-span mapping: compact 5 -> full 9, compact 0 -> full 2.
    serve.o.pruned_plan = .{ .spans = .{ .{ 2, 7 }, .{ 9, 36 } }, .width = 32 };
    @memset(ph.weight, 0);
    putBf16(ph.weight, 0 * c.hidden, 0x4080); // compact row 0: 4.0
    putBf16(ph.weight, 5 * c.hidden, 0x4100); // compact row 5: 8.0

    var ops = serve.o.ops();
    const frame = try ops.vtable.begin(ops.ptr);
    defer ops.vtable.release(ops.ptr, frame);
    var x = try serve.o.take(1, c.hidden);
    @memset(x.buffer[x.offset..][0 .. c.hidden * 2], 0);
    putBf16(x.buffer[x.offset..], 0, 0x3f80);
    const xv = try serve.o.view(x);
    var projected = try serve.o.take(1, c.rank);
    @memset(projected.buffer[projected.offset..][0 .. c.rank * 2], 0);
    const pv = try serve.o.view(projected);
    const h = try ops.vtable.head(ops.ptr, frame, xv);
    try t.expect(h.token_ids != null);
    try t.expectEqual(@as(u32, 32), h.logits.width);
    var lattice = try ops.vtable.lattice(ops.ptr, frame, h, pv, c);
    defer lattice.deinit();
    try t.expectEqualSlices(u32, &.{ 9, 2 }, lattice.candidates);

    const frame_batch = try ops.vtable.begin(ops.ptr);
    defer ops.vtable.release(ops.ptr, frame_batch);
    var xb = try serve.o.take(2, c.hidden);
    @memset(xb.buffer[xb.offset..][0 .. 2 * c.hidden * 2], 0);
    putBf16(xb.buffer[xb.offset..], c.hidden, 0x3f80); // row 1: batched lattices skip each block's anchor row
    const xbv = try serve.o.view(xb);
    var projected_b = try serve.o.take(2, c.rank);
    @memset(projected_b.buffer[projected_b.offset..][0 .. 2 * c.rank * 2], 0);
    const pbv = try serve.o.view(projected_b);
    const hb = try ops.vtable.head(ops.ptr, frame_batch, xbv);
    var out: [1]op.Lattice = undefined;
    try ops.vtable.lattices(ops.ptr, frame_batch, hb, pbv, c, 2, &out);
    defer out[0].deinit();
    try t.expectEqualSlices(u32, &.{ 9, 2 }, out[0].candidates);
}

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
fn broken(x: *Drafting, layer: usize, comptime which: []const u8) !@import("qwen27_dflash").weights.Graph {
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

test "Qwen4 DFlash2 drafter: lone_only keeps shared_heads false and fixed_block true, matching plain on 2 streams" {
    var f = try lt.Fx.open(2);
    defer f.deinit();
    var none: lt.Taps = .{ .adapter = undefined };
    defer none.deinit();
    const plain = try lt.replies(&f, 2, .{}, &none);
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
    try t.expect(serve.drafter.drafter().facts().shared_heads);
    try t.expect(serve.drafter.drafter().facts().fixed_block);
    serve.drafter.lone_only = true;
    try t.expect(!serve.drafter.drafter().facts().shared_heads);
    var wrap = try L.drafted.Drafted.init(a, adapter.backend(), serve.drafter.drafter());
    defer wrap.deinit();
    var facts = wrap.facts(adapter.facts());
    facts.copy_drafts = false;
    try t.expect(!facts.shared_heads);
    try t.expect(facts.fixed_draft_block);
    var cfg = try L.Config.init(a, facts, 8, 7);
    defer cfg.deinit(a);
    cfg.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &cfg, wrap.backend(), clock.clock());
    defer core.deinit();
    const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    var streams: [2]L.Stream = undefined;
    for (&streams, 0..) |*st, i| {
        st.* = try L.Stream.init(a, .{ .id = "ab"[i..][0..1], .prompt = &prompt, .max_new = 20, .drafts = true });
        try core.addStream(st);
    }
    defer for (&streams) |*st| st.deinit(a);
    while (core.activeCount() > 0) try core.step();
    for (&streams, plain) |*st, want| try t.expectEqualSlices(u32, want, st.emitted());
}

test "Qwen4 DFlash2 drafter: draft_round fuses decode absorb and hold into one frame" {
    var f_plain = try lt.Fx.open(1);
    defer f_plain.deinit();
    var none: lt.Taps = .{ .adapter = undefined };
    defer none.deinit();
    const plain = try lt.replies(&f_plain, 1, .{}, &none);
    defer lt.free(plain);
    var x: Drafting = .{ .f = try lt.Fx.open(1), .store = try fixtures.Store.initConfig(a, lt.draftConfig()) };
    defer x.close();
    try x.open();
    var wrap = try L.drafted.Drafted.init(a, x.adapter.backend(), x.s.drafter.drafter());
    defer wrap.deinit();
    var facts = wrap.facts(x.adapter.facts());
    facts.copy_drafts = false;
    var cfg = try L.Config.init(a, facts, 8, 7);
    defer cfg.deinit(a);
    cfg.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &cfg, wrap.backend(), clock.clock());
    defer core.deinit();
    const prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    var stream = try L.Stream.init(a, .{ .id = "f", .prompt = &prompt, .max_new = 20, .drafts = true });
    defer stream.deinit(a);
    try core.addStream(&stream);
    var rounds: u64 = 0;
    while (core.activeCount() > 0) {
        try core.step();
        rounds += 1;
    }
    try t.expectEqualSlices(u32, plain[0], stream.emitted());
    // Prefill absorbs once; every subsequent decode draft round uses one fused frame (not two).
    try t.expect(x.s.o.frame > 0 and x.s.o.frame <= rounds + 2);
}

test "Qwen4 DFlash2 ops: optional kernel project hook intercepts multi-row projections and lm_head, else falls back" {
    const BaseK = @import("dflash2_host_kernels.zig").Kernels(n.B);
    const HookK = struct {
        const Self = @This();
        pub const Attend_ = BaseK.Attend_;
        inner: BaseK,
        intercept: bool = true,
        calls: usize = 0,
        hits: usize = 0,
        pub fn deinit(k: *Self) void {
            k.inner.a.destroy(k);
        }
        pub fn rms(k: *Self, x: anytype, w: anytype, heads: u32, dim: u32, eps: f32, y: anytype) !void {
            return k.inner.rms(x, w, heads, dim, eps, y);
        }
        pub fn rope(k: *Self, x: anytype, positions: []const u64, heads: u32, dim: u32, theta: f64, y: anytype) !void {
            return k.inner.rope(x, positions, heads, dim, theta, y);
        }
        pub fn conv(k: *Self, x: anytype, dynamic: anytype, base: anytype, residual: anytype, branch: u32, group: u32, block: u32, y: anytype) !void {
            return k.inner.conv(x, dynamic, base, residual, branch, group, block, y);
        }
        pub fn attend(k: *Self, s: BaseK.Attend_, scratch: anytype, y: anytype) !void {
            return k.inner.attend(s, scratch, y);
        }
        pub fn topk(k: *Self, logits: anytype, kk: u32, ids: []u32, values: []f32) !void {
            return k.inner.topk(logits, kk, ids, values);
        }
        pub fn project(k: *Self, w: anytype, x: anytype, scratch: anytype) !?@TypeOf(x) {
            k.calls += 1;
            if (!k.intercept or x.rows <= 1) return null;
            k.hits += 1;
            const y = try scratch.take(x.rows, @intCast(w.params.n), .bf16);
            @memset(y.buffer[y.offset..][0 .. y.rows * y.width * 2], 0);
            return y;
        }
    };
    const O = ops_.Ops(@import("engine.zig").Engine(n.G), HookK);
    var f = try lt.Fx.open(1);
    defer f.deinit();
    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();
    var k: HookK = .{ .inner = .{ .a = a, .b = f.b } };
    const o = try O.init(a, f.e, &k, &graph, 1);
    defer o.deinit();
    const h = try o.reset(0);
    const c = lt.draftConfig();
    const view: op.View = .{ .handle = 1, .rows = 2, .width = c.tapWidth(), .stride = c.tapWidth(), .dtype = .bf16 };
    const prep: op.Preparation = .{ .mode = .bf16_reference };
    var positions = [_]u64{ 0, 1 };
    try execution.append(o.ops(), &graph, prep, .{ .cache = h, .begin = 0, .end = 0 }, view, &positions, .{ .cache = h, .begin = 0, .end = 2 });
    var l1 = try execution.forwardBlock(o.ops(), &graph, prep, .{ .cache = h, .begin = 0, .end = 2 }, 3, c.block);
    defer l1.deinit();
    try t.expect(k.calls > 10 and k.hits == k.calls);
    const prev_hits = k.hits;
    k.intercept = false;
    var l2 = try execution.forwardBlock(o.ops(), &graph, prep, .{ .cache = h, .begin = 0, .end = 2 }, 3, c.block);
    defer l2.deinit();
    try t.expect(k.calls > prev_hits and k.hits == prev_hits);
}

test "Qwen4 DFlash2 drafter: sampled hold wires keyed-Gumbel noise while greedy stays unchanged" {
    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    var graph = try store.graph(a);
    defer graph.deinit();
    var ops: lt.Ops = .{};
    const Src = struct {
        fn taps(_: *anyopaque, _: *L.Stream, start: u64, count: u32) !op.View {
            const c = lt.draftConfig();
            return .{ .handle = 1 + start, .rows = count, .width = c.tapWidth(), .stride = c.tapWidth(), .dtype = .bf16 };
        }
        fn cache(_: *anyopaque, _: *L.Stream) !u64 {
            return 1;
        }
    };
    var d = try @import("dflash2_drafter.zig").Drafter(L).init(a, ops.ops(), &graph, .{ .ptr = &ops, .taps = Src.taps, .cache = Src.cache }, 4, 0.01, 2);
    defer d.deinit();
    const v = d.drafter();
    var s = try L.Stream.init(a, .{ .id = "g", .prompt = &.{ 1, 2 }, .max_new = 4, .drafts = true });
    defer s.deinit(a);
    try v.vtable.open(v.ptr, &s);
    try v.vtable.absorb(v.ptr, &.{.{ .stream = &s, .start = 0, .follow = &.{ 2, 3 }, .features = .{ .buffer = 1, .rows = 2, .row_bytes = 2, .space = .host, .dtype = .bf16 } }});
    var greedy_null: [4]u32 = undefined;
    try v.vtable.hold(v.ptr, &.{.{ .stream = &s, .pending = 2, .position = 3, .depth = 4, .sampling = null }});
    try v.vtable.held(v.ptr, &.{&s}, &.{&greedy_null});
    var greedy_zero: [4]u32 = undefined;
    try v.vtable.hold(v.ptr, &.{.{ .stream = &s, .pending = 2, .position = 3, .depth = 4, .sampling = .{ .temperature = 0, .seed = 42 } }});
    try v.vtable.held(v.ptr, &.{&s}, &.{&greedy_zero});
    try t.expectEqualSlices(u32, &greedy_null, &greedy_zero);
    var sampled_a: [4]u32 = undefined;
    var sampled_b: [4]u32 = undefined;
    const samp: L.Sampling = .{ .temperature = 2.0, .seed = 42 };
    try v.vtable.hold(v.ptr, &.{.{ .stream = &s, .pending = 2, .position = 3, .depth = 4, .sampling = samp }});
    try v.vtable.held(v.ptr, &.{&s}, &.{&sampled_a});
    try v.vtable.hold(v.ptr, &.{.{ .stream = &s, .pending = 2, .position = 3, .depth = 4, .sampling = samp }});
    try v.vtable.held(v.ptr, &.{&s}, &.{&sampled_b});
    try t.expectEqualSlices(u32, &sampled_a, &sampled_b);
    var differed = false;
    for (1..32) |seed| {
        var other: [4]u32 = undefined;
        try v.vtable.hold(v.ptr, &.{.{ .stream = &s, .pending = 2, .position = 3, .depth = 4, .sampling = .{ .temperature = 2.0, .seed = seed } }});
        try v.vtable.held(v.ptr, &.{&s}, &.{&other});
        if (!std.mem.eql(u32, &other, &greedy_null)) {
            differed = true;
            break;
        }
    }
    try t.expect(differed);
}

comptime {
    _ = @import("dflash2_startup_test.zig");
    _ = @import("dflash2_pruned_head.zig");
}
