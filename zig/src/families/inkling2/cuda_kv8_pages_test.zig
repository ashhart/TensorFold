//! Host checks of Inkling 2 Mini's opt-in CUDA FP8 KV pages, pass bounds and a chunked write-then-read oracle.
const std = @import("std");
const t = std.testing;
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const fixtures = @import("config_test.zig");
const kv8 = @import("cuda_kv8.zig");
const kl = @import("cuda_kv8_layout.zig");
const pg = @import("cuda_kv8_pages.zig");

const Model = struct { text: config.Text, plan: plan_.Plan };

fn parse(a: std.mem.Allocator, json: []const u8) !Model {
    var why: config.Why = .{};
    const c = try config.parse(a, json, &why);
    const prec = try a.alloc(plan_.Precision, c.text.layers);
    @memset(prec, .nvfp4);
    return .{ .text = c.text, .plan = try plan_.build(&c.text, prec) };
}

/// The first visit of each kind.
fn firstOf(p: *const plan_.Plan, kind: plan_.Kind) u32 {
    for (p.visits[0..p.n_visits], 0..) |v, i| if (p.layers[v.layer].kind == kind) return @intCast(i);
    unreachable;
}

const contexts = [_]u32{ 1, 63, 64, 65, 2047, 2048, 2049, 3072, 3073, 4096, 131_072, 1_048_576 };

test "Inkling 2 kv8 pages: each head's pages tile its codes and scales, 256-byte aligned, as kl.Slot.row places rows" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try parse(arena.allocator(), fixtures.mini);
    for (contexts) |context| {
        const l = try kl.Layout.init(&m.text, &m.plan, context);
        for (0..l.n) |vi| {
            const s = try l.at(@intCast(vi));
            try t.expectEqual(s.ring, pg.count(s) * pg.page_rows);
            var covered: u64 = 0;
            for ([_]kl.Side{ .key, .value }) |side| for (0..s.kv) |h| {
                const head: u32 = @intCast(h);
                var prev: ?pg.Page = null;
                for (0..pg.count(s)) |i| {
                    const p = try pg.page(s, side, head, @intCast(i));
                    try t.expectEqual(@as(u64, 0), p.codes % 256);
                    try t.expectEqual(@as(u64, 0), p.scales % 256);
                    try t.expectEqual(@as(u32, @intCast(i)) * pg.page_rows, p.row);
                    if (prev) |q| {
                        try t.expectEqual(q.codes + pg.page_rows * s.dim, p.codes);
                        try t.expectEqual(q.scales + pg.page_rows * 4, p.scales);
                    }
                    if (i == 0 or i + 1 == pg.count(s)) for ([_]u32{ 0, 1, 62, 63 }) |r| {
                        const want = try s.row(side, head, p.row + r);
                        try t.expectEqual(p.codes + r * s.dim, want.codes);
                        try t.expectEqual(p.scales + r * 4, want.scale);
                    };
                    covered += pg.page_rows * (s.dim + 4);
                    prev = p;
                }
                try t.expectError(error.KvRowOutOfRange, pg.page(s, side, head, pg.count(s)));
            };
            try t.expectEqual(s.bytes(), covered);
            try t.expectError(error.KvRowOutOfRange, pg.page(s, .key, s.kv, 0));
        }
    }
}

test "Inkling 2 kv8 pages: Mini at 1M places positions by hand, wrapping a local ring at 3072" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try parse(arena.allocator(), fixtures.mini);
    const l = try kl.Layout.init(&m.text, &m.plan, 1_048_576);
    const local = try l.at(0);
    try t.expectEqual(@as(u32, 48), pg.count(local));
    try t.expectEqual(pg.At{ .page = 47, .row = 63 }, pg.pageOf(local, 3071));
    try t.expectEqual(pg.At{ .page = 0, .row = 0 }, pg.pageOf(local, 3072));
    try t.expectEqual(pg.At{ .page = 1, .row = 1 }, pg.pageOf(local, 3072 * 5 + 65));
    const p = try pg.page(local, .value, 7, 47);
    try t.expectEqual((try local.row(.value, 7, 3071)).codes - 63 * 128, p.codes);
    try t.expectEqual(local.offset + 2 * local.codeBytes() + local.scaleBytes() + (7 * 3072 + 47 * 64) * 4, p.scales);
    const global = try l.at(5);
    try t.expectEqual(@as(u32, 16384), pg.count(global));
    try t.expectEqual(pg.At{ .page = 16383, .row = 63 }, pg.pageOf(global, 1_048_575));
}

test "Inkling 2 kv8 pages: windows follow the layer kind; a row reads its window or everything before it" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try parse(arena.allocator(), fixtures.mini);
    var globals: u32 = 0;
    for (0..m.plan.n_visits) |v| {
        const w = try pg.windowOf(&m.text, &m.plan, @intCast(v));
        const global = m.plan.layers[m.plan.visits[v].layer].kind == .global;
        try t.expectEqual(if (global) @as(u32, 0) else m.text.window, w);
        globals += @intFromBool(global);
    }
    try t.expectEqual(m.plan.visitCount(.global), globals);
    try t.expectError(error.KvRowOutOfRange, pg.windowOf(&m.text, &m.plan, m.plan.n_visits));
    try t.expectEqual(@as(u32, 1024), m.text.window);
    for ([_][3]u32{ .{ 0, 0, 0 }, .{ 0, 5000, 0 }, .{ 1024, 0, 0 }, .{ 1024, 1022, 0 }, .{ 1024, 1023, 0 }, .{ 1024, 1024, 1 }, .{ 1024, 5000, 3977 }, .{ 1, 9, 9 } }) |c| {
        try t.expectEqual(c[2], pg.first(c[0], c[1]));
        if (c[0] > 0) try t.expectEqual(@min(c[0], c[1] + 1), c[1] - pg.first(c[0], c[1]) + 1);
    }
}

test "Inkling 2 kv8 pages: every pass the served rings admit fits; a ring one page short refuses the widest" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    for ([_][]const u8{ fixtures.mini, fixtures.tiny_mini }) |json| {
        const m = try parse(arena.allocator(), json);
        const local = firstOf(&m.plan, .local);
        const global = firstOf(&m.plan, .global);
        for (contexts) |context| {
            const l = try kl.Layout.init(&m.text, &m.plan, context);
            const widest = @min(pg.pass_rows, context);
            for ([_]u32{ local, global }) |v| {
                const w = try pg.windowOf(&m.text, &m.plan, v);
                for ([_]u32{ 0, 1, m.text.window - 1, m.text.window, context / 2, context - 1 }) |p0| {
                    if (p0 >= context) continue;
                    for ([_]u32{ 1, 2, 64, widest }) |n| if (n <= context - p0) try pg.pass(&l, w, v, p0, n);
                }
                try t.expectError(error.KvPassOutOfRange, pg.pass(&l, w, v, 0, 0));
                try t.expectError(error.KvPassOutOfRange, pg.pass(&l, w, v, context, 1));
                try t.expectError(error.KvPassOutOfRange, pg.pass(&l, w, v, context - 1, 2));
                if (context > pg.pass_rows) try t.expectError(error.KvPassOutOfRange, pg.pass(&l, w, v, 0, pg.pass_rows + 1));
            }
            try t.expectError(error.KvRowOutOfRange, pg.pass(&l, 0, l.n, 0, 1));
            if (context < m.text.window + widest) continue;
            var short = l;
            short.slots[local].ring -= pg.page_rows;
            const p0 = m.text.window - 1;
            try t.expectError(error.KvPassOutOfRange, pg.pass(&short, m.text.window, local, p0, widest));
            try pg.pass(&short, m.text.window, local, p0, widest - pg.page_rows);
        }
    }
}

test "Inkling 2 kv8 pages: runs cover a span's ring rows in position order, split once at the wrap" {
    const s: kl.Slot = .{ .offset = 0, .kv = 1, .dim = 32, .ring = 128 };
    try t.expectEqual([2]pg.Run{ .{ .row = 5, .n = 10 }, .{ .row = 0, .n = 0 } }, try pg.runs(s, 5, 14));
    try t.expectEqual([2]pg.Run{ .{ .row = 120, .n = 8 }, .{ .row = 0, .n = 2 } }, try pg.runs(s, 248, 257));
    try t.expectEqual([2]pg.Run{ .{ .row = 0, .n = 128 }, .{ .row = 0, .n = 0 } }, try pg.runs(s, 256, 383));
    try t.expectEqual([2]pg.Run{ .{ .row = 1, .n = 127 }, .{ .row = 0, .n = 1 } }, try pg.runs(s, 129, 256));
    try t.expectEqual([2]pg.Run{ .{ .row = 127, .n = 1 }, .{ .row = 0, .n = 0 } }, try pg.runs(s, 127, 127));
    try t.expectError(error.KvPassOutOfRange, pg.runs(s, 129, 257));
    try t.expectError(error.KvPassOutOfRange, pg.runs(s, 9, 8));
    var rng = std.Random.DefaultPrng.init(0x7a9e);
    for (0..2000) |_| {
        const lo = rng.random().uintLessThan(u32, 100_000);
        const hi = lo + rng.random().uintLessThan(u32, s.ring);
        const r = try pg.runs(s, lo, hi);
        var pos = lo;
        for (r) |run| for (0..run.n) |k| {
            try t.expectEqual(pos % s.ring, run.row + @as(u32, @intCast(k)));
            pos += 1;
        };
        try t.expectEqual(hi + 1, pos);
    }
}

/// A deterministic row for (visit, side, head, pos): its spread changes with the position, so scales differ.
fn rowOf(seed: u64, out: []f32) void {
    var rng = std.Random.DefaultPrng.init(seed);
    const spread = std.math.ldexp(@as(f32, 1), @as(i32, @intCast(seed % 23)) - 11);
    for (out) |*x| x.* = (rng.random().float(f32) * 2 - 1) * spread;
}

fn seedOf(visit: u32, side: kl.Side, head: u32, pos: u32) u64 {
    return (@as(u64, visit) << 40) ^ (@as(u64, @backingInt(side)) << 36) ^ (@as(u64, head) << 32) ^ pos;
}

/// Writes passes of `sizes`, then single rows, and checks sampled reads against the codec bit for bit.
fn oracle(a: std.mem.Allocator, m: *const Model, l: *const kl.Layout, cache: []u8, visit: u32, sizes: []const u32) !u64 {
    const s = try l.at(visit);
    const w = try pg.windowOf(&m.text, &m.plan, visit);
    const dim = s.dim;
    const want = try a.alloc(f32, @as(usize, l.context) * 2 * s.kv * dim);
    const got = try a.alloc(f32, @as(usize, l.context) * dim);
    var x: [1024]f32 = undefined;
    var codes: [1024]u8 = undefined;
    var p0: u32 = 0;
    var i: usize = 0;
    var checked: u64 = 0;
    while (p0 < l.context) : (i += 1) {
        const n = @min(if (i < sizes.len) sizes[i] else 1, l.context - p0);
        try pg.pass(l, w, visit, p0, n);
        for (p0..p0 + n) |pos| for ([_]kl.Side{ .key, .value }) |side| for (0..s.kv) |h| {
            const head: u32 = @intCast(h);
            rowOf(seedOf(visit, side, head, @intCast(pos)), x[0..dim]);
            try kl.store(cache, l, visit, side, head, @intCast(pos), x[0..dim]);
            const scale = try kv8.quantRow(x[0..dim], codes[0..dim]);
            const at = ((pos * 2 + @backingInt(side)) * s.kv + h) * dim;
            try kv8.dequantRow(codes[0..dim], scale, want[at..][0..dim]);
        };
        for (p0..p0 + n) |q| {
            const pos: u32 = @intCast(q);
            if (pos != p0 and pos + 1 != p0 + n and pos % 61 != 0) continue;
            const lo = pg.first(w, pos);
            for ([_]kl.Side{ .key, .value }) |side| for (0..s.kv) |h| {
                const keys = try pg.gather(cache, l, visit, side, @intCast(h), w, pos, got[0 .. (pos - lo + 1) * dim]);
                try t.expectEqual(pos - lo + 1, keys);
                for (0..keys) |k| {
                    const at = (((lo + k) * 2 + @backingInt(side)) * s.kv + h) * dim;
                    for (want[at..][0..dim], got[k * dim ..][0..dim]) |e, g| try t.expectEqual(@as(u32, @bitCast(e)), @as(u32, @bitCast(g)));
                }
                checked += keys;
            };
        }
        p0 += n;
    }
    return checked;
}

const prompt = [_]u32{ 5, 64, 2048, 120 };

test "Inkling 2 kv8 pages: chunked passes then single rows read back every window row bit for bit, rings wrapping" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m = try parse(a, fixtures.tiny_mini);
    try t.expectEqual(@as(u32, 128), m.text.window);
    const l = try kl.Layout.init(&m.text, &m.plan, 2300);
    const local = firstOf(&m.plan, .local);
    const global = firstOf(&m.plan, .global);
    try t.expect((try l.at(local)).ring < l.context);
    try t.expect((try l.at(global)).ring >= l.context);
    const cache = try a.alloc(u8, @intCast(l.bytes));
    @memset(cache, 0);
    try t.expectEqual(@as(u64, 52_544), try oracle(a, &m, &l, cache, local, &prompt));
    try t.expectEqual(@as(u64, 760_928), try oracle(a, &m, &l, cache, global, &prompt));
    var out: [128]f32 = undefined;
    try t.expectError(error.KvRowOutOfRange, pg.gather(cache, &l, local, .key, 0, 128, l.context, &out));
    try t.expectError(error.KvPassOutOfRange, pg.gather(cache, &l, local, .key, 0, 128, 0, out[0..127]));
    var wide: [129]f32 = undefined;
    try t.expectError(error.KvPassOutOfRange, pg.gather(cache, &l, local, .key, 0, 128, 0, &wide));
    try t.expectError(error.BadKvCache, pg.gather(cache[1..], &l, local, .key, 0, 128, 0, &out));
}

test "Inkling 2 kv8 pages: a ring one page short is refused by pass, and writing through it reads overwritten rows" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m = try parse(a, fixtures.tiny_mini);
    var l = try kl.Layout.init(&m.text, &m.plan, 2300);
    const local = firstOf(&m.plan, .local);
    l.slots[local].ring -= pg.page_rows;
    const cache = try a.alloc(u8, @intCast(l.bytes));
    @memset(cache, 0);
    try t.expectError(error.KvPassOutOfRange, oracle(a, &m, &l, cache, local, &.{ 127, 2048 }));
    var x: [128]f32 = undefined;
    for (0..127 + 2048) |pos| {
        rowOf(seedOf(local, .key, 0, @intCast(pos)), &x);
        try kl.store(cache, &l, local, .key, 0, @intCast(pos), &x);
    }
    var got: [128 * 128]f32 = undefined;
    _ = try pg.gather(cache, &l, local, .key, 0, 128, 127, &got);
    var codes: [128]u8 = undefined;
    rowOf(seedOf(local, .key, 0, 0), &x);
    var want: [128]f32 = undefined;
    try kv8.dequantRow(&codes, try kv8.quantRow(&x, &codes), &want);
    try t.expect(!std.mem.eql(f32, &want, got[0..128]));
}
