//! Inkling 2's XPU forward over a recording device: the 48 visits' launch order, the staged tables and the refusals.
const std = @import("std");
const config = @import("config.zig");
const fixtures = @import("config_test.zig");
const plan_ = @import("plan.zig");
const weights = @import("weights.zig");
const fwd = @import("xpu_forward.zig");
const glue = @import("xpu_glue.zig");
const loop = @import("xpu_loop.zig");
const attention = @import("xpu_attention.zig");
const proj = @import("xpu_proj.zig");
const sc = @import("xpu_forward_scratch.zig");
const st_ = @import("xpu_state.zig");
const fstate = @import("xpu_forward_state.zig");
const t = std.testing;

const Launch = struct { name: []const u8, grid: [3]u32 };

/// A device that records each launch by kernel name, and the host-to-device and device-to-device copies.
const Dev = struct {
    pub const Context = u8;
    pub const Module = u8;
    pub const Kernel = struct { id: usize };
    pub const Stream = u8;
    var names: [64][]const u8 = undefined;
    var made: usize = 0;
    var launches: std.ArrayList(Launch) = .empty;
    var copies: usize = 0;
    var puts: std.ArrayList(usize) = .empty;
    const Move = struct { dst: usize, src: usize, n: usize, after: usize }; // `after`: launches before the copy
    var moves: [4096]Move = undefined;
    var n_moves: usize = 0;

    fn reset() void {
        made = 0;
        launches.clearRetainingCapacity();
        puts.clearRetainingCapacity();
        n_moves = 0;
        copies = 0;
    }

    pub fn load(_: *const Context, _: []const u8) !Module {
        return 0;
    }
    pub fn unload(_: *Module) void {}
    pub fn kernel(_: Module, name: [:0]const u8, _: [3]u32) !Kernel {
        names[made] = name;
        made += 1;
        return .{ .id = made - 1 };
    }
    pub fn deinit(_: *Kernel) void {}
    pub fn indirect(_: *const Context, _: Kernel) !void {}
    pub fn dispatch(kern: Kernel, _: Stream, grid: [3]u32, _: anytype) !void {
        try launches.append(t.allocator, .{ .name = names[kern.id], .grid = grid });
    }
    pub fn copy(_: Stream, dst: ?*anyopaque, src: ?*anyopaque, n: usize) !void {
        copies += 1;
        moves[n_moves] = .{ .dst = @intFromPtr(dst), .src = @intFromPtr(src), .n = n, .after = launches.items.len };
        n_moves += 1;
    }
    pub fn put(_: Stream, _: ?*anyopaque, bytes: []const u8) !void {
        try puts.append(t.allocator, bytes.len);
    }

    /// The recorded step as the card's graphs give it (xpu_replay.zig): `play` and `record` answer as a test says.
    pub const replay = struct {
        pub const Taps = struct { base: u64, plane: usize, rows: u32, visits: [3]u32, chains: u32, slots: [8]u8, lens: [8]u8 };
        pub const Key = struct {
            taps: ?Taps,
            rows: u32,
            streams: u32,
            tiles: u32,
            max_rows: u32,
            heads: u32,
            head0: u32,
            record: bool,
            global_stride: u32,
            sliding_stride: u32,
        };
        var want_play = false;
        var want_record = false;
        var plays: usize = 0;
        var finished: usize = 0;
        var key: ?Key = null;

        pub fn play(_: Stream, k: Key) !bool {
            key = k;
            if (want_play) plays += 1;
            return want_play;
        }
        pub fn record(_: Stream, k: Key) bool {
            key = k;
            return want_record;
        }
        pub fn finish(_: Stream) !bool {
            finished += 1;
            return true;
        }
        pub fn drop(_: Stream) void {}
        pub fn healthy() !void {}
    };
};
const F = fwd.Forward(Dev);

/// Device memory that is only addresses.
const Bump = struct {
    next: usize = 1 << 40,
    pub fn alloc(b: *Bump, n: usize) !fwd.Ptr {
        const at = b.next;
        b.next += std.mem.alignForward(usize, n, 256);
        return @ptrFromInt(at);
    }
    fn addr(b: *Bump, n: usize) u64 {
        return @intFromPtr(b.alloc(n) catch unreachable);
    }
};

const Buf = struct {
    pub fn free(_: *Buf) void {}
};

const Loaded = struct { text: weights.Weights(Buf), attn: []const @import("xpu_weights.zig").Joined, wo_tiles: u64, head_tiles: u64 };

fn fakeLoaded(a: std.mem.Allocator, bump: *Bump, json: []const u8) !Loaded {
    var why: config.Why = .{};
    const c = try config.parse(a, json, &why);
    const h: usize = c.text.hidden;
    const precs = try a.alloc(plan_.Precision, c.text.layers);
    @memset(precs, .nvfp4);
    var w: weights.Weights(Buf) = .{ .gpa = a, .c = c, .p = try plan_.build(&c.text, precs) };
    w.embed = bump.addr(1 << 12);
    w.embed_norm = bump.addr(1 << 12);
    w.norm = bump.addr(h * 2);
    w.unembed = bump.addr(1 << 12);
    w.output_query = bump.addr(h * 4);
    w.cross_qm = bump.addr(1 << 12);
    w.cross_kv = bump.addr(1 << 12);
    w.attn_queries = try a.alloc(u64, c.text.layers);
    w.mlp_queries = try a.alloc(u64, c.text.layers);
    w.layers = try a.alloc(weights.Layer, c.text.layers);
    const joined = try a.alloc(@import("xpu_weights.zig").Joined, c.text.layers);
    for (0..c.text.layers) |i| {
        const l = &w.layers[i];
        w.attn_queries[i] = if (i == 0) 0 else bump.addr(3 * h * 4);
        w.mlp_queries[i] = bump.addr(h * 4);
        const n0 = bump.addr(h * 2);
        const n1 = bump.addr(h * 2);
        const n2 = bump.addr(h * 2);
        l.attn = .{
            .wq = 0,
            .wk = 0,
            .wv = 0,
            .wr = 0,
            .gate = 0,
            .sink = 0,
            .wo = bump.addr(1 << 12),
            .q_scale = bump.addr(256),
            .rel_scale = bump.addr(256),
            .rel_proj = bump.addr(256),
            .k_conv = bump.addr(1 << 12),
            .v_conv = bump.addr(1 << 12),
            .norms = if (config.isGlobal(@intCast(i))) .{ n0, n1, n2 } else .{ n0, n0, n0 },
        };
        l.attn_conv = bump.addr(1 << 12);
        l.mlp_norm = bump.addr(h * 2);
        l.mlp_conv = bump.addr(1 << 12);
        l.router = bump.addr(1 << 12);
        l.router_bias = bump.addr(256);
        l.experts = undefined;
        const lg = try loop.Geometry.fromText(c.text);
        const down = bump.addr(4 * (lg.downBytes() / loop.per_layer));
        const up = [2]u64{ bump.addr(lg.upBytes()), bump.addr(lg.upBytes()) };
        for (&l.controllers, 0..) |*g, r| g.* = .{ .down = down + r * (lg.downBytes() / loop.per_layer), .forget = up[0] + r * (lg.upBytes() / loop.per_layer), .gain = up[1] + r * (lg.upBytes() / loop.per_layer) };
        var buf: [8]proj.Seg = undefined;
        const segs = proj.attention(c.text.local.q, c.text.local.kv, config.isGlobal(@intCast(i)), &buf);
        joined[i] = .{ .w = bump.addr(1 << 12), .tiles = bump.addr(1 << 12), .n_tiles = @intCast(proj.rows(segs) / 16) };
    }
    return .{ .text = w, .attn = joined, .wo_tiles = bump.addr(1 << 12), .head_tiles = bump.addr(1 << 12) };
}

const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    bump: Bump = .{},
    loaded: Loaded,
    k: F.Kernels,
    st: fwd.State,
    x: fwd.Scratch,

    fn init(rows: u32, context: u32) !*Fixture {
        const f = try t.allocator.create(Fixture);
        f.arena = .init(t.allocator);
        const a = f.arena.allocator();
        f.bump = .{};
        f.loaded = try fakeLoaded(a, &f.bump, fixtures.mini);
        const c = f.loaded.text.c.text;
        Dev.reset();
        const ctx: u8 = 0;
        f.k = try F.load(&ctx, .{ .glue = "g", .loop = "l", .attention = .{ "a", "a" }, .proj_p = "p" }, c, true);
        const visits = c.visitCount();
        const ks = try a.alloc(fwd.Ptr, visits);
        const vs = try a.alloc(fwd.Ptr, visits);
        const cv = try a.alloc([4]fwd.Ptr, visits);
        for (0..visits) |i| {
            ks[i] = try f.bump.alloc(1 << 20);
            vs[i] = try f.bump.alloc(1 << 20);
            for (&cv[i]) |*p| p.* = try f.bump.alloc(1 << 16);
        }
        f.st = .{
            .k = ks,
            .v = vs,
            .conv = cv,
            .global = attention.Layer.global(context),
            .sliding = attention.Layer.sliding(c.window, rows),
            .slot_elems = .{ 1 << 18, 1 << 18 },
        };
        f.x = try fwd.Scratch.init(&f.bump, c, .{ .rows = rows, .entries = 1 << 16 });
        try F.stackNorms(0, f.loaded, &f.x, &f.bump);
        Dev.reset();
        return f;
    }

    fn deinit(f: *Fixture) void {
        f.arena.deinit();
        t.allocator.destroy(f);
    }
};

fn noExperts(_: *anyopaque, _: u32, _: fwd.Ptr, _: fwd.Ptr, _: u32, _: fwd.Ptr) anyerror!void {
    try Dev.launches.append(t.allocator, .{ .name = "experts", .grid = .{ 0, 0, 0 } });
}

fn count(name: []const u8) usize {
    var n: usize = 0;
    for (Dev.launches.items) |l| n += @intFromBool(std.mem.eql(u8, l.name, name));
    return n;
}

test "inkling2 xpu forward: Mini's 48 visits in the engine's order, one decode row" {
    const f = try Fixture.init(4, 4096);
    defer f.deinit();
    defer Dev.launches.clearAndFree(t.allocator);
    defer Dev.puts.clearAndFree(t.allocator);
    const ex: fwd.Experts = .{ .ctx = f, .run = noExperts, .decode_rows = 8 };
    const c = f.loaded.text.c.text;
    const lp = c.loop.?;
    const chains = [_]fwd.Chain{.{ .slot = 0, .p0 = 7, .tokens = &.{5} }};
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, .{ .head0 = 0, .heads = 1 });
    const visits = c.visitCount();
    try t.expectEqual(@as(usize, 48), visits);
    try t.expectEqual(@as(usize, 1), count("ink2_embed"));
    try t.expectEqual(@as(usize, lp.passes - 1), count("ink2_message"));
    try t.expectEqual(@as(usize, visits), count("experts"));
    try t.expectEqual(@as(usize, visits), count("ink2_topk"));
    try t.expectEqual(@as(usize, visits), count("ink2_attn"));
    try t.expectEqual(@as(usize, visits), count("ink2_merge"));
    try t.expectEqual(@as(usize, visits), count("ink2_prep"));
    try t.expectEqual(@as(usize, 4 * visits), count("ink2_conv")); // key, value, attention, mlp
    try t.expectEqual(@as(usize, 2 * visits + 1), count("ink2_proj")); // joined weight, output projection, head
    try t.expectEqual(@as(usize, 0), count("ink2_proj_p"));
    const messaged = (lp.passes - 1) * (lp.core_end - lp.core_start);
    // attention, key and value in one, then mlp
    try t.expectEqual(@as(usize, 2 * messaged), count("ink2_gate_down"));
    try t.expectEqual(@as(usize, 2 * messaged), count("ink2_gate_out"));
    try t.expectEqual(@as(usize, 1), count("ink2_softcap"));
    try t.expectEqual(@as(usize, 1), count("ink2_top1"));
    // a plain visit is mix, projection, conv, attention, output projection, conv, mix, router, top-k, experts, conv
    const L = Dev.launches.items;
    try t.expectEqualStrings("ink2_embed", L[0].name);
    try t.expectEqualStrings("ink2_mix_norm", L[1].name); // layer 0 has no query: the norm alone
    try t.expectEqualStrings("ink2_proj", L[2].name);
    try t.expectEqualStrings("ink2_conv", L[3].name);
    try t.expectEqualStrings("ink2_conv", L[4].name);
    try t.expectEqualStrings("ink2_prep", L[5].name);
    try t.expectEqualStrings(L[L.len - 1].name, "ink2_top1");
    // the first message visit: messages, mix, three gates, the norm of their outputs, then a plain visit's work
    const want = [_][]const u8{
        "ink2_message", "ink2_mix",  "ink2_mix_norm", "ink2_gate_down", "ink2_gate_out", "ink2_mix_norm",  "ink2_proj",     "ink2_conv",     "ink2_conv",  "ink2_prep", "ink2_rel_table", "ink2_attn",
        "ink2_merge",   "ink2_proj", "ink2_conv",     "ink2_mix",       "ink2_mix_norm", "ink2_gate_down", "ink2_gate_out", "ink2_mix_norm", "ink2_dense", "ink2_topk", "experts",        "ink2_conv",
    };
    const at = for (L, 0..) |l, i| {
        if (std.mem.eql(u8, l.name, "ink2_message")) break i;
    } else return error.NoMessage;
    for (want, L[at .. at + want.len]) |w, l| try t.expectEqualStrings(w, l.name);
}

test "inkling2 xpu forward: a prompt of 60 rows takes the prompt projection and the prompt attention" {
    const f = try Fixture.init(64, 4096);
    defer f.deinit();
    defer Dev.launches.clearAndFree(t.allocator);
    defer Dev.puts.clearAndFree(t.allocator);
    const ex: fwd.Experts = .{ .ctx = f, .run = noExperts, .decode_rows = 8 };
    var tokens: [60]u32 = undefined;
    for (&tokens, 0..) |*tk, i| tk.* = @intCast(i);
    const chains = [_]fwd.Chain{.{ .slot = 0, .p0 = 0, .tokens = &tokens }};
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, .{});
    try t.expect(count("ink2_proj_p") >= 2 * 48);
    try t.expectEqual(@as(usize, 48), count("ink2_attn_pf"));
    try t.expectEqual(@as(usize, 0), count("ink2_attn_pq"));
    try t.expectEqual(@as(usize, 0), count("ink2_merge"));
    try t.expectEqual(@as(usize, 0), count("ink2_softcap")); // no head rows: the final mix is not run either
}

test "inkling2 xpu forward: refusals" {
    const f = try Fixture.init(4, 4096);
    defer f.deinit();
    defer Dev.launches.clearAndFree(t.allocator);
    defer Dev.puts.clearAndFree(t.allocator);
    const ex: fwd.Experts = .{ .ctx = f, .run = noExperts, .decode_rows = 8 };
    const two = [_]fwd.Chain{ .{ .slot = 0, .p0 = 0, .tokens = &.{1} }, .{ .slot = 0, .p0 = 0, .tokens = &.{2} } };
    try t.expectError(error.Inkling2Streams, F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &two, .{}));
    const bad = [_]fwd.Chain{.{ .slot = 0, .p0 = 0, .tokens = &.{c_vocab} }};
    try t.expectError(error.Inkling2Token, F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &bad, .{}));
    try t.expectError(error.Inkling2Streams, F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &.{}, .{}));
    const wide = [_]fwd.Chain{.{ .slot = 0, .p0 = 0, .tokens = &.{ 1, 2, 3, 4, 5 } }};
    try t.expectError(error.Inkling2Rows, F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &wide, .{}));
    var why: config.Why = .{};
    const tiny = try config.parse(t.allocator, fixtures.tiny_mini, &why);
    const ctx: u8 = 0;
    var odd = tiny.text;
    odd.local.q = 48;
    odd.global.q = 48;
    try t.expectError(error.Inkling2Geometry, F.load(&ctx, .{ .glue = "g", .loop = "l", .attention = .{ "a", "a" }, .proj_p = "p" }, odd, false));
    // global and sliding heads must match: the tile table is cut once for both kinds
    var mixed = tiny.text;
    mixed.global.q = 24;
    mixed.global.kv = 8;
    try t.expectError(error.Inkling2Geometry, F.load(&ctx, .{ .glue = "g", .loop = "l", .attention = .{ "a", "a" }, .proj_p = "p" }, mixed, false));
    // the image is chosen by the variant, so a window or relative extent other than the image's extent is refused
    var narrow = tiny.text;
    narrow.rel_extent = 128; // the global image's EXTENT is 256
    try t.expectError(error.Inkling2Geometry, F.load(&ctx, .{ .glue = "g", .loop = "l", .attention = .{ "a", "b" }, .proj_p = "p" }, narrow, false));
    var wide_window = tiny.text;
    wide_window.window = 256; // the sliding image's EXTENT is 128
    try t.expectError(error.Inkling2Geometry, F.load(&ctx, .{ .glue = "g", .loop = "l", .attention = .{ "a", "b" }, .proj_p = "p" }, wide_window, false));
    // tiny has two extents, so two attention images
    var ok = try F.load(&ctx, .{ .glue = "g", .loop = "l", .attention = .{ "a", "b" }, .proj_p = "p" }, tiny.text, false);
    F.unload(&ok);
    try t.expectEqual(@as(usize, 0), count("ink2_message"));
}

const c_vocab: u32 = 201024;

const window_base: usize = 1 << 50;
const plane: usize = 64 * 2304 * 2;

/// The copies into the taps' planes, in order.
fn tapMoves(a: std.mem.Allocator) ![]Dev.Move {
    var out: std.ArrayList(Dev.Move) = .empty;
    for (Dev.moves[0..Dev.n_moves]) |m| if (m.dst >= window_base and m.dst < window_base + 8 * 4 * plane) try out.append(a, m);
    return out.items;
}

test "inkling2 xpu forward: the taps are each wanted chain's rows before visits 5, 23 and 41 and after the final norm" {
    const f = try Fixture.init(4, 4096);
    defer f.deinit();
    f.st.slots = 3;
    defer Dev.launches.clearAndFree(t.allocator);
    defer Dev.puts.clearAndFree(t.allocator);
    const ex: fwd.Experts = .{ .ctx = f, .run = noExperts, .decode_rows = 8 };
    const h: usize = 2304;
    const taps: fwd.Taps = .{ .base = window_base, .plane = plane, .rows = 64, .visits = .{ 5, 23, 41 } };
    const chains = [_]fwd.Chain{ .{ .slot = 2, .p0 = 7, .tokens = &.{ 5, 6, 7 } }, .{ .slot = 0, .p0 = 3, .tokens = &.{9} } };
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, .{ .heads = 4, .record = true, .taps = taps });
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try tapMoves(arena.allocator());
    try t.expectEqual(@as(usize, 8), m.len); // four taps of two chains, a tap at a time
    for (0..4) |tap| {
        try t.expectEqual(window_base + (2 * 4 + tap) * plane, m[2 * tap].dst);
        try t.expectEqual(@as(usize, 3 * h * 2), m[2 * tap].n);
        try t.expectEqual(window_base + (0 * 4 + tap) * plane, m[2 * tap + 1].dst);
        try t.expectEqual(@as(usize, h * 2), m[2 * tap + 1].n);
        try t.expectEqual(m[2 * tap].src + 3 * h * 2, m[2 * tap + 1].src); // chain 2's row follows chain 1's
    }
    // the visits are in order, the last tap after every visit's work and the first three at their visits
    try t.expect(m[0].after < m[2].after and m[2].after < m[4].after and m[4].after < m[6].after);
    // the last tap is the final mix's output: the head's launches (projection, soft cap, top1) come after it
    try t.expectEqual(Dev.launches.items.len, m[6].after + 3);
}

test "inkling2 xpu forward: unwanted chains leave no tap, no taps leave no copy, and a prompt chunk's taps need the final mix" {
    const f = try Fixture.init(64, 4096);
    defer f.deinit();
    f.st.slots = 2;
    defer Dev.launches.clearAndFree(t.allocator);
    defer Dev.puts.clearAndFree(t.allocator);
    const ex: fwd.Experts = .{ .ctx = f, .run = noExperts, .decode_rows = 8 };
    var tokens: [60]u32 = undefined;
    for (&tokens, 0..) |*tk, i| tk.* = @intCast(i);
    const chains = [_]fwd.Chain{.{ .slot = 1, .p0 = 0, .tokens = &tokens }};
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, .{});
    try t.expectEqual(@as(usize, 0), (try tapMoves(arena.allocator())).len);
    const finals = count("ink2_mix_norm");
    Dev.reset();
    const taps: fwd.Taps = .{ .base = window_base, .plane = plane, .rows = 64, .visits = .{ 5, 23, 41 } };
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, .{ .taps = taps });
    const m = try tapMoves(arena.allocator());
    try t.expectEqual(@as(usize, 4), m.len);
    try t.expectEqual(window_base + (4 + 3) * plane, m[3].dst);
    try t.expectEqual(@as(usize, 60 * 2304 * 2), m[3].n);
    try t.expectEqual(finals + 1, count("ink2_mix_norm")); // the final mix ran for taps alone, and no head
    try t.expectEqual(@as(usize, 0), count("ink2_softcap"));
    Dev.reset();
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, .{ .taps = .{ .base = window_base, .plane = plane, .rows = 64, .visits = .{ 5, 23, 41 }, .chains = 0 } });
    try t.expectEqual(@as(usize, 0), (try tapMoves(arena.allocator())).len);
    try t.expectError(error.Inkling2Taps, F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, .{ .taps = .{ .base = window_base, .plane = plane, .rows = 32, .visits = .{ 5, 23, 41 } } }));
}

test {
    _ = loop;
    _ = glue;
}

/// Host memory as the state's device.
const Host = struct {
    pub const Context = u8;
    pub const Stream = u8;
    pub const Memory = struct { bytes: []u8 };
    pub fn alloc(_: *const Context, len: usize) !Memory {
        return .{ .bytes = try t.allocator.alloc(u8, len) };
    }
    pub fn addr(m: Memory) u64 {
        return @intFromPtr(m.bytes.ptr);
    }
    pub fn free(_: *const Context, m: *Memory) void {
        t.allocator.free(m.bytes);
    }
    pub fn copy(_: *const Context, _: Stream, _: u64, _: u64, _: u64) !void {}
    pub fn zero(_: *const Context, _: Stream, _: u64, _: u64) !void {}
    pub fn sync(_: *const Context, _: Stream) !void {}
};

test "inkling2 xpu forward: the state's view gives each visit its rings and conv states, and the log only when recording" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = (try config.parse(arena.allocator(), fixtures.mini, &why)).text;
    var prec: [config.max_layers]plan_.Precision = @splat(.nvfp4);
    const p = try plan_.build(&c, prec[0..c.layers]);
    const shape = try st_.Shape.init(&c, &p, 4096);
    const ctx: u8 = 0;
    var s = try st_.State(Host).init(t.allocator, .{ .ctx = &ctx, .stream = 0 }, shape, 2);
    defer s.deinit();
    var o = try fstate.view(t.allocator, &s);
    defer o.deinit();
    try t.expectEqual(@as(usize, 48), o.state.k.len);
    try t.expectEqual(@as(u64, @intFromPtr(o.state.v[7])), s.ring(7, 1, 0));
    try t.expectEqual(@as(u64, @intFromPtr(o.state.conv[9][2])), s.conv(2, 9, 0));
    try t.expectEqual(@as(u32, 0), o.state.global.window);
    try t.expectEqual(c.window, o.state.sliding.window);
    try t.expectEqual(@as(usize, shape.ringBytes(0) / 2), o.state.slot_elems[1]);
    try t.expectEqual(@as(u32, 2), o.state.slots);
    try t.expect(o.state.log != null);
}

test "inkling2 xpu forward: a picture's rows fit the chunk, an overflowing row and count do not wrap past the check" {
    try std.testing.expect(fwd.imageFits(0, 64, 64));
    try std.testing.expect(fwd.imageFits(58, 6, 64));
    try std.testing.expect(!fwd.imageFits(59, 6, 64));
    try std.testing.expect(!fwd.imageFits(3, 0, 64));
    // 0xFFFF_FFF0 + 0x20 wraps to 0x10 in u32: the sum would pass, the difference refuses
    try std.testing.expect(!fwd.imageFits(0xFFFF_FFF0, 0x20, 64));
    try std.testing.expect(!fwd.imageFits(8, std.math.maxInt(u32), 64));
}

test "inkling2 xpu forward: the prompt chunk is fitted to the card, partials stay one window wide" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var why: config.Why = .{};
    const c = try config.parse(arena.allocator(), fixtures.mini, &why);
    const q = c.text.local.q;
    try t.expectEqual(attention.window_rows * q * 7, sc.partialEntries(2048, q, 7));
    try t.expectEqual(@as(usize, 64) * q * 7, sc.partialEntries(64, q, 7));
    try t.expectEqual(attention.decode_rows * q * 7, sc.partialEntries(8, q, 7));
    const Cost = struct {
        t: config.Text,
        pub fn bytes(self: @This(), rows: u32) u64 {
            return sc.bytes(self.t, .{ .rows = rows, .entries = sc.partialEntries(rows, self.t.local.q, 274) }) catch unreachable;
        }
    };
    const cost: Cost = .{ .t = c.text };
    try t.expect(cost.bytes(2048) > 8 * cost.bytes(64) / 2); // scratch grows with the rows
    try t.expectEqual(@as(u32, 2048), sc.fitRows(2048, cost.bytes(2048), cost));
    try t.expectEqual(@as(u32, 1024), sc.fitRows(2048, cost.bytes(2048) - 1, cost));
    try t.expectEqual(@as(u32, 64), sc.fitRows(2048, 0, cost));
    try t.expectEqual(@as(u32, 16), sc.fitRows(16, 0, cost));
    try t.expectEqual(@as(u32, 2048), sc.shareRows(2048, 1));
    try t.expectEqual(@as(u32, 512), sc.shareRows(2048, 4));
    try t.expectEqual(@as(u32, 128), sc.shareRows(2048, 16));
    try t.expectEqual(@as(u32, 64), sc.shareRows(64, 4));
    try t.expectEqual(@as(u32, 16), sc.shareRows(16, 4));
}

test "inkling2 xpu forward: a decode step is recorded once, then replayed while its shape holds" {
    const f = try Fixture.init(16, 4096);
    defer f.deinit();
    defer Dev.launches.clearAndFree(t.allocator);
    defer Dev.puts.clearAndFree(t.allocator);
    defer Dev.replay.want_play = false;
    defer Dev.replay.want_record = false;
    const ex: fwd.Experts = .{ .ctx = f, .run = noExperts, .decode_rows = 8 };
    const chains = [_]fwd.Chain{.{ .slot = 0, .p0 = 7, .tokens = &.{5} }};
    const head: fwd.Head = .{ .head0 = 0, .heads = 1 };
    Dev.reset();
    Dev.replay.finished = 0;
    Dev.replay.want_record = true;
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, head);
    const launched = Dev.launches.items.len;
    try t.expect(launched > 48);
    try t.expectEqual(@as(usize, 1), Dev.replay.finished);
    const key = Dev.replay.key.?;
    try t.expectEqual(@as(u32, 1), key.rows);
    try t.expect(key.taps == null);
    Dev.reset();
    Dev.replay.want_record = false;
    Dev.replay.want_play = true;
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, head);
    try t.expectEqual(@as(usize, 0), Dev.launches.items.len); // the graph stands for the launches
    try t.expectEqual(@as(usize, 1), Dev.replay.plays);
    try t.expectEqualDeep(key, Dev.replay.key.?);
    // a position past the first chunk of keys widens the global layers' stride: another graph
    const later = [_]fwd.Chain{.{ .slot = 0, .p0 = 300, .tokens = &.{5} }};
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &later, head);
    try t.expect(Dev.replay.key.?.global_stride > key.global_stride);
    // the taps' copies are baked: a call that taps keys on its slots and rows
    const tp: fwd.Taps = .{ .base = 1 << 36, .plane = 64, .rows = 64, .visits = .{ 5, 23, 41 } };
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, .{ .head0 = 0, .heads = 1, .taps = tp });
    try t.expectEqual(@as(u8, 1), Dev.replay.key.?.taps.?.lens[0]);
    // a window wider than the grouped experts take is queued launch by launch
    var wide: [9]u32 = @splat(5);
    Dev.replay.key = null;
    const long = [_]fwd.Chain{.{ .slot = 0, .p0 = 7, .tokens = &wide }};
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &long, head);
    try t.expect(Dev.replay.key == null);
}

test "inkling2 xpu forward: at topk 16 a call of 5 to 8 rows reads picks back, so it gets no replay key" {
    const f = try Fixture.init(16, 4096);
    defer f.deinit();
    defer Dev.launches.clearAndFree(t.allocator);
    defer Dev.puts.clearAndFree(t.allocator);
    defer Dev.replay.want_record = false;
    var text = f.loaded.text.c.text;
    text.topk = 16;
    const g = try @import("xpu_experts_config.zig").geometry(text);
    try t.expectEqual(@as(u32, 4), g.maxRows());
    const ex: fwd.Experts = .{ .ctx = f, .run = noExperts, .decode_rows = g.maxRows() };
    var tokens: [8]u32 = @splat(5);
    Dev.replay.want_record = true;
    for (1..9) |n| {
        Dev.reset();
        Dev.replay.key = null;
        const chains = [_]fwd.Chain{.{ .slot = 0, .p0 = 7, .tokens = tokens[0..n] }};
        try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, .{ .head0 = 0, .heads = 1 });
        if (n <= 4) try t.expectEqual(@as(u32, @intCast(n)), Dev.replay.key.?.rows) else try t.expect(Dev.replay.key == null);
    }
}

test "inkling2 xpu forward: gates whose weights are apart take a launch pair each" {
    const f = try Fixture.init(4, 4096);
    defer f.deinit();
    defer Dev.launches.clearAndFree(t.allocator);
    defer Dev.puts.clearAndFree(t.allocator);
    for (f.loaded.text.layers) |*l| l.controllers[1].down += 256;
    const ex: fwd.Experts = .{ .ctx = f, .run = noExperts, .decode_rows = 8 };
    const lp = f.loaded.text.c.text.loop.?;
    const chains = [_]fwd.Chain{.{ .slot = 0, .p0 = 7, .tokens = &.{5} }};
    try F.run(&f.k, 0, f.loaded, &f.st, &f.x, ex, &chains, .{ .head0 = 0, .heads = 1 });
    const messaged = (lp.passes - 1) * (lp.core_end - lp.core_start);
    try t.expectEqual(@as(usize, 4 * messaged), count("ink2_gate_down"));
    try t.expectEqual(@as(usize, 4 * messaged), count("ink2_gate_out"));
}
