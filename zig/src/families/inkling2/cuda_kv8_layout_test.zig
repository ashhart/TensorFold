//! Host checks of Inkling 2 Mini's opt-in CUDA FP8 KV addresses against the served BF16 layout and the row codec.
const std = @import("std");
const t = std.testing;
const config = @import("config.zig");
const plan_ = @import("plan.zig");
const loop = @import("loop.zig");
const kv8 = @import("cuda_kv8.zig");
const lay = @import("cuda_kv8_layout.zig");

const Mini = struct { text: config.Text, plan: plan_.Plan };

fn mini(a: std.mem.Allocator) !Mini {
    return miniWith(a, &.{});
}

/// Mini parsed after replacing each `edits[i][0]`, which must occur once in its config.json, with `edits[i][1]`.
fn miniWith(a: std.mem.Allocator, edits: []const [2][]const u8) !Mini {
    var json: []const u8 = @import("config_test.zig").mini;
    for (edits) |e| {
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, json, e[0]));
        json = try std.mem.replaceOwned(u8, a, json, e[0], e[1]);
    }
    var why: config.Why = .{};
    const c = try config.parse(a, json, &why);
    var prec: [24]plan_.Precision = @splat(.nvfp4);
    return .{ .text = c.text, .plan = try plan_.build(&c.text, &prec) };
}

const contexts = [_]u32{ 1, 63, 64, 65, 2047, 2048, 2049, 4096, 131_072, 1_048_576 };

test "Inkling 2 kv8 layout: totals equal cuda_kv8.bytes and each visit keeps the served BF16 ring" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try mini(arena.allocator());
    for (contexts) |context| {
        if (context > m.text.max_context) continue;
        const l = try lay.Layout.init(&m.text, &m.plan, context);
        const served = try loop.CacheLayout.init(&m.text, &m.plan, context);
        try t.expectEqual(served.n, l.n);
        try t.expectEqual(try kv8.bytes(&m.text, &m.plan, context, true), l.bytes);
        var end: u64 = 0;
        for (0..l.n) |i| {
            const v: u32 = @intCast(i);
            const s = try l.at(v);
            const bf = served.at(v);
            const layer = m.plan.layers[m.plan.visits[i].layer];
            try t.expectEqual(layer.heads.kv, s.kv);
            try t.expectEqual(layer.heads.dim, s.dim);
            try t.expectEqual(bf.kv_bytes, 2 * @as(u64, s.kv) * s.ring * s.dim * 2);
            try t.expectEqual(try kv8.kvBytes(s.ring, layer.heads, true), s.bytes());
            try t.expectEqual(end, s.offset);
            try t.expectEqual(@as(u64, 0), s.offset % 4);
            end += s.bytes();
            try t.expectEqual(bf.conv_bytes, l.conv_bytes);
            try t.expectEqual(l.conv_offset + (bf.conv_offset - served.at(0).conv_offset), try l.convAt(v));
        }
        try t.expectEqual(end, l.conv_offset);
        try t.expectEqual(l.bytes, (try l.convAt(l.n - 1)) + l.conv_bytes);
        try t.expect(l.bytes < served.bytes);
    }
}

test "Inkling 2 kv8 layout: Mini's first local and first global visits at 1M context, by hand" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try mini(arena.allocator());
    const l = try lay.Layout.init(&m.text, &m.plan, 1_048_576);
    const local = try l.at(0);
    try t.expectEqual(lay.Slot{ .offset = 0, .kv = 8, .dim = 128, .ring = 3072 }, local);
    try t.expectEqual(@as(u64, 3072 * 8 * 128), local.codeBytes());
    try t.expectEqual(@as(u64, 3072 * 8 * 4), local.scaleBytes());
    try t.expectEqual(@as(u64, 2 * 3072 * 8 * 132), local.bytes());
    try t.expectEqual(lay.Row{ .codes = 0, .scale = 2 * 3072 * 8 * 128 }, try l.row(0, .key, 0, 0));
    const r = try l.row(0, .value, 7, 3071);
    try t.expectEqual(@as(u64, 3072 * 8 * 128 + (7 * 3072 + 3071) * 128), r.codes);
    try t.expectEqual(@as(u64, 2 * 3072 * 8 * 128 + 3072 * 8 * 4 + (7 * 3072 + 3071) * 4), r.scale);
    try t.expectEqual(local.bytes(), r.scale + 4);
    try t.expectEqual(try l.row(0, .key, 2, 5), try l.row(0, .key, 2, 5 + 3072));
    const global = try l.at(5);
    try t.expectEqual(@as(u32, 1_048_576), global.ring);
    try t.expectEqual(@as(u64, 2 * 1_048_576 * 8 * 132), global.bytes());
    const last = try l.row(5, .value, 7, 1_048_575);
    try t.expectEqual(global.offset + global.bytes() - 4, last.scale);
}

test "Inkling 2 kv8 layout: every row's codes and scale are disjoint and tile the visit's block exactly" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try mini(arena.allocator());
    const l = try lay.Layout.init(&m.text, &m.plan, 100);
    for ([_]u32{ 0, 5, l.n - 1 }) |v| {
        const s = try l.at(v);
        const seen = try t.allocator.alloc(u8, @intCast(s.bytes()));
        defer t.allocator.free(seen);
        @memset(seen, 0);
        for ([_]lay.Side{ .key, .value }) |side| for (0..s.kv) |h| for (0..s.ring) |p| {
            const r = try s.row(side, @intCast(h), @intCast(p));
            try t.expectEqual(@as(u64, 0), r.scale % 4);
            for (seen[@intCast(r.codes - s.offset)..][0..s.dim]) |*b| b.* += 1;
            for (seen[@intCast(r.scale - s.offset)..][0..4]) |*b| b.* += 1;
        };
        for (seen) |b| try t.expectEqual(@as(u8, 1), b);
    }
}

test "Inkling 2 kv8 layout: rows store and load through the codec and touch only their own bytes" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try mini(arena.allocator());
    const l = try lay.Layout.init(&m.text, &m.plan, 64);
    const cache = try t.allocator.alloc(u8, @intCast(l.bytes));
    defer t.allocator.free(cache);
    @memset(cache, 0x33);
    var rng = std.Random.DefaultPrng.init(0x1448);
    var x: [128]f32 = undefined;
    var codes: [128]u8 = undefined;
    var want: [128]f32 = undefined;
    var got: [128]f32 = undefined;
    for (0..40) |trial| {
        const v: u32 = @intCast(rng.random().uintLessThan(u32, l.n));
        const side: lay.Side = if (trial % 2 == 0) .key else .value;
        const s = try l.at(v);
        const h = rng.random().uintLessThan(u32, s.kv);
        const p = rng.random().uintLessThan(u32, l.context);
        for (&x) |*e| e.* = (rng.random().float(f32) * 2 - 1) * std.math.ldexp(@as(f32, 1), @as(i32, @intCast(trial % 30)) - 15);
        const lo: usize = @intCast(if (s.offset >= 64) s.offset - 64 else 0);
        const hi: usize = @intCast(@min(l.bytes, s.offset + s.bytes() + 64));
        const before = try t.allocator.dupe(u8, cache[lo..hi]);
        defer t.allocator.free(before);
        try lay.store(cache, &l, v, side, h, p, &x);
        const r = try l.row(v, side, h, p);
        const c0: usize = @intCast(r.codes - lo);
        const s0: usize = @intCast(r.scale - lo);
        try t.expect(c0 + 128 <= s0);
        try t.expectEqualSlices(u8, before[0..c0], cache[lo..][0..c0]);
        try t.expectEqualSlices(u8, before[c0 + 128 .. s0], cache[lo + c0 + 128 .. lo + s0]);
        try t.expectEqualSlices(u8, before[s0 + 4 ..], cache[lo + s0 + 4 .. hi]);
        const scale = try kv8.quantRow(&x, &codes);
        try t.expectEqualSlices(u8, &codes, cache[@intCast(r.codes)..][0..128]);
        try t.expectEqual(@as(u32, @bitCast(scale)), std.mem.readInt(u32, cache[@intCast(r.scale)..][0..4], .little));
        try lay.load(cache, &l, v, side, h, p, &got);
        try kv8.dequantRow(&codes, scale, &want);
        for (want, got) |a, b| try t.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }
}

test "Inkling 2 kv8 layout: bad contexts, visits, heads, positions, widths, caches, codes and scales refuse" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const m = try mini(arena.allocator());
    try t.expectError(error.BadLoopCache, lay.Layout.init(&m.text, &m.plan, 0));
    try t.expectError(error.BadLoopCache, lay.Layout.init(&m.text, &m.plan, m.text.max_context + 1));
    var short = m.plan;
    short.n_visits -= 1;
    try t.expectError(error.BadLoopCache, lay.Layout.init(&m.text, &short, 64));
    var odd = m.plan;
    odd.layers[odd.visits[3].layer].heads.dim = 48;
    try t.expectError(error.UnsupportedKvWidth, lay.Layout.init(&m.text, &odd, 64));
    const l = try lay.Layout.init(&m.text, &m.plan, 64);
    try t.expectError(error.KvRowOutOfRange, l.at(l.n));
    try t.expectError(error.KvRowOutOfRange, l.convAt(l.n));
    try t.expectError(error.KvRowOutOfRange, l.row(0, .key, 8, 0));
    try t.expectError(error.KvRowOutOfRange, l.row(0, .key, 0, 64));
    const long = try t.allocator.alloc(u8, @intCast(l.bytes + 1));
    defer t.allocator.free(long);
    @memset(long, 0x5a);
    const cache = long[0..@intCast(l.bytes)];
    var x: [128]f32 = @splat(1);
    var out: [128]f32 = @splat(-3);
    try t.expectError(error.BadKvCache, lay.store(cache[1..], &l, 0, .key, 0, 0, &x));
    try t.expectError(error.BadKvCache, lay.store(long, &l, 0, .key, 0, 0, &x));
    try t.expectError(error.UnsupportedKvWidth, lay.store(cache, &l, 0, .key, 0, 0, x[0..96]));
    x[17] = std.math.nan(f32);
    try t.expectError(error.NonFiniteKvRow, lay.store(cache, &l, 0, .key, 0, 0, &x));
    try t.expect(std.mem.indexOfNone(u8, long, &.{0x5a}) == null);
    x[17] = 1;
    try lay.store(cache, &l, 4, .value, 3, 9, &x);
    const r = try l.row(4, .value, 3, 9);
    cache[@intCast(r.codes + 77)] = 0xff;
    try t.expectError(error.InvalidKvCode, lay.load(cache, &l, 4, .value, 3, 9, &out));
    cache[@intCast(r.codes + 77)] = 0x7e;
    for ([_]f32{ 0, -1, std.math.inf(f32), std.math.nan(f32) }) |bad| {
        std.mem.writeInt(u32, cache[@intCast(r.scale)..][0..4], @bitCast(bad), .little);
        try t.expectError(error.InvalidKvScale, lay.load(cache, &l, 4, .value, 3, 9, &out));
    }
    try t.expectError(error.BadKvCache, lay.load(cache[0 .. cache.len - 1], &l, 4, .value, 3, 9, &out));
    try t.expectError(error.BadKvCache, lay.load(long, &l, 4, .value, 3, 9, &out));
    for (out) |e| try t.expectEqual(@as(f32, -3), e);
}

/// The largest ring a u32 can hold that is still a whole number of 64-row tiles.
const top_ring: u32 = std.mem.alignBackward(u32, std.math.maxInt(u32), 64);

fn windowEdit(a: std.mem.Allocator, window: u32) ![2][]const u8 {
    const swa = "\"swa_num_key_value_heads\": 8,\n    \"sliding_window_size\": ";
    return .{ swa ++ "1024,", try std.fmt.allocPrint(a, swa ++ "{d},", .{window}) };
}

test "Inkling 2 kv8 layout: a global ring past u32 refuses and the largest aligned one is built" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    try t.expectEqual(@as(u32, 4_294_967_232), top_ring);
    const base = try mini(arena.allocator());
    const m = try miniWith(arena.allocator(), &.{.{ "\"model_max_length\": 1048576,", "\"model_max_length\": 4294967295," }});
    try t.expectEqual(std.math.maxInt(u32), m.text.max_context);
    const mini_1m = try lay.Layout.init(&base.text, &base.plan, 1_048_576);
    const wide_1m = try lay.Layout.init(&m.text, &m.plan, 1_048_576);
    try t.expectEqual(mini_1m.bytes, wide_1m.bytes);
    for (0..mini_1m.n) |v| try t.expectEqual(try mini_1m.at(@intCast(v)), try wide_1m.at(@intCast(v)));
    for ([_]u32{ top_ring + 1, top_ring + 2, std.math.maxInt(u32) - 1, std.math.maxInt(u32) }) |context| {
        try t.expectError(error.BadLoopCache, lay.Layout.init(&m.text, &m.plan, context));
    }
    for ([_]u32{ top_ring - 63, top_ring - 1, top_ring }) |context| {
        const l = try lay.Layout.init(&m.text, &m.plan, context);
        try t.expectEqual(try kv8.bytes(&m.text, &m.plan, context, true), l.bytes);
        for (0..l.n) |v| {
            const s = try l.at(@intCast(v));
            const want = if (m.plan.layers[m.plan.visits[v].layer].kind == .global) top_ring else mini_1m.slots[0].ring;
            try t.expectEqual(want, s.ring);
        }
        try t.expectEqual(mini_1m.slots[0], try l.at(0));
        const global = try l.at(5);
        const scale = global.offset + 2 * global.codeBytes() + global.scaleBytes() + (7 * @as(u64, top_ring) + context - 1) * 4;
        try t.expectEqual(scale, (try l.row(5, .value, 7, context - 1)).scale);
        if (context == top_ring) try t.expectEqual(global.offset + global.bytes() - 4, scale);
    }
}

test "Inkling 2 kv8 layout: a local ring past u32 refuses and the largest aligned one is built" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const late = try miniWith(a, &.{try windowEdit(a, std.math.maxInt(u32))});
    try t.expectEqual(std.math.maxInt(u32), late.text.window);
    for ([_]u32{ 1, 64, 2047, 2048, 4096 }) |context| {
        const rows = @min(2048, context);
        try t.expectError(error.BadLoopCache, lay.Layout.init(&late.text, &late.plan, context));
        const over = try miniWith(a, &.{try windowEdit(a, top_ring - rows + 2)});
        try t.expectError(error.BadLoopCache, lay.Layout.init(&over.text, &over.plan, context));
        const m = try miniWith(a, &.{try windowEdit(a, top_ring - rows + 1)});
        const l = try lay.Layout.init(&m.text, &m.plan, context);
        try t.expectEqual(try kv8.bytes(&m.text, &m.plan, context, true), l.bytes);
        try t.expectEqual(top_ring, (try l.at(0)).ring);
        try t.expectEqual(std.mem.alignForward(u32, context, 64), (try l.at(5)).ring);
        try t.expectEqual((try l.at(0)).bytes(), (try l.at(1)).offset);
    }
}

test "Inkling 2 kv8 layout: conv states of 2^25 local KV heads are counted in u64" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const heads = "\"swa_num_attention_heads\": 24,\n    \"swa_num_key_value_heads\": 8,";
    const wide = "\"swa_num_attention_heads\": 33554432,\n    \"swa_num_key_value_heads\": 33554432,";
    const m = try miniWith(arena.allocator(), &.{.{ heads, wide }});
    const l = try lay.Layout.init(&m.text, &m.plan, 64);
    try t.expectEqual(@as(u64, 4 * 3 * (2 * (1 << 25) * 128 + 2 * 2304)), l.conv_bytes);
    try t.expectEqual(l.conv_offset + l.n * l.conv_bytes, l.bytes);
    try t.expectEqual(@as(u32, 1 << 25), (try l.at(0)).kv);
}
