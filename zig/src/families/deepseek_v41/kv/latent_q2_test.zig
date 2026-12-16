//! TFQ latent Q2 budget, admission, spans and whole-cache round trips; the codec's own tests are imported below.

const std = @import("std");
const q2 = @import("latent_q2.zig");
const t = std.testing;

test {
    _ = @import("latent_q2_codec_test.zig");
    _ = q2;
}

test "latent q2: the default row sizes are codes, scales and key, and an FP16 sink row" {
    const g: q2.Geometry = .{};
    try g.check();
    try t.expectEqual(@as(u64, 128), g.codeBytes());
    try t.expectEqual(@as(u64, 4), g.scaleBytes());
    try t.expectEqual(@as(u64, 128), g.ropeBytes());
    try t.expectEqual(@as(u64, 260), g.rowBytes());
    try t.expectEqual(@as(u64, 1152), g.sinkBytes());
    try t.expectEqual(@as(u64, 1152), g.rowLen(3));
    try t.expectEqual(@as(u64, 260), g.rowLen(4));
}

test "latent q2: 1M tokens on 60 layers is 15600214080 bytes, refused under 0.89 GB" {
    const g: q2.Geometry = .{};
    const a = try q2.admit(g, 1_000_000, q2.target_bytes);
    try t.expectEqual(@as(u64, 60 * (4 * 1152 + 999_996 * 260)), a.bytes);
    try t.expectEqual(@as(u64, 15_600_214_080), a.bytes);
    try t.expectEqual(q2.target_bytes, a.cap);
    try t.expectEqual(false, a.fits);
    try t.expectEqual(@as(u64, 7_680_000_000), 60 * 1_000_000 * g.codeBytes());
    const one = try q2.admit(.{ .layers = 3 }, 1_000_000, q2.target_bytes);
    try t.expectEqual(@as(u64, 780_010_704), one.bytes);
    try t.expect(one.fits);
    try t.expect(!(try q2.admit(.{ .layers = 4 }, 1_000_000, q2.target_bytes)).fits);
}

test "latent q2: the most tokens strictly under 0.89 GB is 57037" {
    const g: q2.Geometry = .{};
    const n = try q2.maxTokens(g, q2.target_bytes);
    try t.expectEqual(@as(u64, 57_037), n);
    try t.expectEqual(@as(u64, 889_991_280), try g.totalBytes(n));
    try t.expect((try q2.admit(g, n, q2.target_bytes)).fits);
    try t.expectEqual(@as(u64, 890_006_880), try g.totalBytes(n + 1));
    try t.expect(!(try q2.admit(g, n + 1, q2.target_bytes)).fits);
}

test "latent q2: admission is strict at the cap and maxTokens agrees on every edge" {
    const g: q2.Geometry = .{ .layers = 2, .sinks = 3 };
    for ([_]u64{ 0, 1, 2, 3, 4, 5, 9, 1000 }) |n| {
        const bytes = try g.totalBytes(n);
        try t.expect(!(try q2.admit(g, n, bytes)).fits);
        if (n > 0) try t.expectEqual(n - 1, try q2.maxTokens(g, bytes));
        try t.expect((try q2.admit(g, n, bytes + 1)).fits);
        try t.expectEqual(n, try q2.maxTokens(g, bytes + 1));
    }
    try t.expectEqual(@as(u64, 0), try q2.maxTokens(g, 0));
    try t.expectEqual(@as(u64, 0), try q2.maxTokens(g, 1));
    const huge = try q2.maxTokens(g, std.math.maxInt(u64));
    try t.expect((try g.totalBytes(huge)) < std.math.maxInt(u64));
    try t.expectError(error.Overflow, g.totalBytes(huge + 2));
}

test "latent q2: sink count and bit width set the budget" {
    const n: u64 = 1_000_000;
    try t.expectEqual(@as(u64, 60 * n * 260), try (q2.Geometry{ .sinks = 0 }).totalBytes(n));
    try t.expectEqual(@as(u64, 60 * (4 * 1152 + (n - 4) * 324)), try (q2.Geometry{ .bits = 3 }).totalBytes(n));
    try t.expectEqual(@as(u64, 60 * (4 * 1152 + (n - 4) * 388)), try (q2.Geometry{ .bits = 4 }).totalBytes(n));
    try t.expectEqual(@as(u64, 60 * (16 * 1152 + (n - 16) * 260)), try (q2.Geometry{ .sinks = 16 }).totalBytes(n));
    try t.expectEqual(@as(u64, 60 * 3 * 1152), try (q2.Geometry{}).totalBytes(3));
    try t.expectEqual(@as(u64, 0), try (q2.Geometry{}).totalBytes(0));
    const fine: q2.Geometry = .{ .group = 32 };
    try t.expectEqual(@as(u64, 32), fine.scaleBytes());
    try t.expectEqual(@as(u64, 288), fine.rowBytes());
    const wide: q2.Geometry = .{ .latent = 768, .rope = 0, .bits = 3, .group = 128 };
    try t.expectEqual(@as(u64, 288 + 12), wide.rowBytes());
    try t.expectEqual(@as(u64, 1536), wide.sinkBytes());
}

test "latent q2: geometry refusals" {
    try t.expectError(error.BadLayers, (q2.Geometry{ .layers = 0 }).check());
    try t.expectError(error.BadLatent, (q2.Geometry{ .latent = 0 }).check());
    try t.expectError(error.BadLatent, (q2.Geometry{ .latent = 320 }).check());
    try t.expectError(error.BadLatent, (q2.Geometry{ .latent = q2.max_dim + 256 }).check());
    try (q2.Geometry{ .latent = q2.max_dim, .rope = q2.max_dim }).check();
    try t.expectError(error.BadRope, (q2.Geometry{ .rope = q2.max_dim + 1 }).check());
    for ([_]u32{ 0, 8, 48, 100, 512 }) |group| try t.expectError(error.BadGroup, (q2.Geometry{ .group = group }).check());
    for ([_]u32{ 16, 32, 64, 128, 256 }) |group| try (q2.Geometry{ .group = group }).check();
    for ([_]u8{ 0, 1, 5, 8 }) |bits| try t.expectError(error.BadBits, (q2.Geometry{ .bits = bits }).check());
    try t.expectError(error.BadBits, q2.admit(.{ .bits = 1 }, 1, q2.target_bytes));
    try t.expectError(error.BadGroup, q2.maxTokens(.{ .group = 48 }, q2.target_bytes));
    try t.expectError(error.BadLayers, (q2.Geometry{ .layers = 0 }).span(4, 0, 0));
}

test "latent q2: totals that overflow u64 are refused, not wrapped" {
    const g: q2.Geometry = .{};
    try t.expectError(error.Overflow, g.layerBytes(std.math.maxInt(u64)));
    try t.expectError(error.Overflow, g.totalBytes(std.math.maxInt(u64) / 260 + 1));
    const deep: q2.Geometry = .{ .layers = std.math.maxInt(u32) };
    try t.expectEqual(@as(u64, 4608 + ((1 << 33) - 4) * 260), try deep.layerBytes(1 << 33));
    try t.expectError(error.Overflow, deep.totalBytes(1 << 33));
    try t.expectError(error.Overflow, q2.admit(deep, 1 << 33, q2.target_bytes));
    const big: q2.Geometry = .{ .sinks = std.math.maxInt(u32) };
    const most: u64 = std.math.maxInt(u32) - 1;
    try t.expectEqual(1152 * most, try big.layerBytes(most));
    try t.expectEqual(1152 * (most + 1) + 260, try big.layerBytes(most + 2));
    try t.expectError(error.Overflow, deep.span(1 << 33, std.math.maxInt(u32) - 1, 0));
}

test "latent q2: spans tile every layer in position order without gaps" {
    const g: q2.Geometry = .{ .layers = 3, .sinks = 2 };
    const cap: u64 = 7;
    var next: u64 = 0;
    for (0..g.layers) |l| {
        for (0..cap) |p| {
            const s = try g.span(cap, @intCast(l), p);
            try t.expectEqual(next, s.offset);
            try t.expectEqual(if (p < 2) g.sinkBytes() else g.rowBytes(), s.len);
            next += s.len;
        }
    }
    try t.expectEqual(try g.totalBytes(cap), next);
    try t.expectEqual(@as(u64, 2 * 1152 + 260), (try g.span(cap, 1, 3)).offset - (try g.span(cap, 1, 0)).offset);
    try t.expectError(error.OutOfRange, g.span(cap, 3, 0));
    try t.expectError(error.OutOfRange, g.span(cap, 0, cap));
    try t.expectError(error.OutOfRange, g.span(0, 0, 0));
}

test "latent q2: span refuses a row whose start fits u64 while its end overflows" {
    const g: q2.Geometry = .{ .layers = 2 };
    const cap: u64 = 35_474_507_834_056_817;
    const pos: u64 = 35_474_507_834_056_815;
    try t.expectEqual(@as(u64, 9_223_372_036_854_775_988), try g.layerBytes(cap));
    try t.expectEqual(@as(u64, 9_223_372_036_854_775_468), try g.layerBytes(pos));
    const start = try std.math.add(u64, try g.layerBytes(cap), try g.layerBytes(pos));
    try t.expectEqual(@as(u64, std.math.maxInt(u64) - 159), start);
    try t.expectEqual(@as(u64, 260), g.rowLen(pos));
    try t.expectError(error.Overflow, std.math.add(u64, start, g.rowLen(pos)));
    try t.expectError(error.Overflow, g.totalBytes(cap));
    try t.expectError(error.Overflow, g.span(cap, 1, pos));
}

test "latent q2: no span is returned from a cache whose total overflows u64, even one that ends in range" {
    const g: q2.Geometry = .{ .layers = 2 };
    const cap: u64 = 35_474_507_834_056_817;
    for ([_]u32{ 0, 1 }) |l| for ([_]u64{ 0, 3, 4, cap - 3, cap - 2, cap - 1 }) |p| {
        try t.expectError(error.Overflow, g.span(cap, l, p));
    };
}

test "latent q2: the largest two-layer cache under u64 keeps every span, the last ending at its total" {
    const g: q2.Geometry = .{ .layers = 2 };
    const cap: u64 = 35_474_507_834_056_816;
    const total = try g.totalBytes(cap);
    try t.expectEqual(@as(u64, std.math.maxInt(u64) - 159), total);
    try t.expectEqual(cap, try q2.maxTokens(g, std.math.maxInt(u64)));
    const last = try g.span(cap, 1, cap - 1);
    try t.expectEqual(q2.Span{ .offset = std.math.maxInt(u64) - 419, .len = 260 }, last);
    try t.expectEqual(total, try std.math.add(u64, last.offset, last.len));
    const first = try g.span(cap, 1, 0);
    try t.expectEqual(q2.Span{ .offset = try g.layerBytes(cap), .len = 1152 }, first);
    try t.expectEqual(q2.Span{ .offset = 0, .len = 1152 }, try g.span(cap, 0, 0));
    const end0 = try g.span(cap, 0, cap - 1);
    try t.expectEqual(first.offset, end0.offset + end0.len);
}

test "latent q2: a span may end at the top of u64, and one more position is refused" {
    const g: q2.Geometry = .{ .layers = 1, .latent = 256, .rope = 16, .sinks = 0 };
    try t.expectEqual(@as(u64, 98), g.rowBytes());
    const cap: u64 = (std.math.maxInt(u64) - 1) / 98;
    try t.expectEqual(@as(u64, std.math.maxInt(u64) - 1), try g.totalBytes(cap));
    const s = try g.span(cap, 0, cap - 1);
    try t.expectEqual(@as(u64, std.math.maxInt(u64) - 1), try std.math.add(u64, s.offset, s.len));
    try t.expectError(error.Overflow, g.span(cap + 1, 0, cap));
    try t.expectError(error.Overflow, g.span(cap + 1, 0, 0));
}

test "latent q2: every span near the u64 edge lies inside its cache's checked total" {
    var kept: usize = 0;
    var refused: usize = 0;
    for ([_]u32{ 1, 2, 3, 7 }) |layers| for ([_]u32{ 0, 4 }) |sinks| for ([_]u8{ 2, 4 }) |bits| {
        const g: q2.Geometry = .{ .layers = layers, .sinks = sinks, .bits = bits };
        const edge = try q2.maxTokens(g, std.math.maxInt(u64));
        for (0..5) |d| {
            const cap = edge - 1 + d;
            for ([_]u32{ 0, 1, layers - 1 }) |l| for ([_]u64{ 0, 3, 4, cap - 3, cap - 2, cap - 1 }) |p| {
                if (l >= layers) continue;
                if (g.totalBytes(cap)) |total| {
                    const s = try g.span(cap, l, p);
                    try t.expect(try std.math.add(u64, s.offset, s.len) <= total);
                    kept += 1;
                } else |e| {
                    try t.expectEqual(error.Overflow, e);
                    try t.expectError(error.Overflow, g.span(cap, l, p));
                    refused += 1;
                }
            };
        }
    };
    try t.expectEqual(@as(usize, 528), kept);
    try t.expectEqual(@as(usize, 792), refused);
}

fn fill(r: std.Random, xs: []f16, sd: f32) void {
    for (xs) |*x| x.* = @floatCast(r.floatNorm(f32) * sd);
}

test "latent q2: a whole cache stores and loads every layer and position" {
    const g: q2.Geometry = .{ .layers = 2, .sinks = 4 };
    const cap: u64 = 9;
    const a = t.allocator;
    const cache = try a.alloc(u8, @intCast(try g.totalBytes(cap)));
    defer a.free(cache);
    @memset(cache, 0xa5);
    var prng = std.Random.DefaultPrng.init(91);
    var lat: [2][9][512]f16 = undefined;
    var key: [2][9][64]f16 = undefined;
    for (0..2) |l| for (0..cap) |p| {
        fill(prng.random(), &lat[l][p], 2.0);
        fill(prng.random(), &key[l][p], 1.0);
        try q2.store(g, cache, cap, @intCast(l), p, &lat[l][p], &key[l][p]);
    };
    var out: [512]f32 = undefined;
    var rope: [64]f16 = undefined;
    for (0..2) |l| for (0..cap) |p| {
        try q2.load(g, cache, cap, @intCast(l), p, &out, &rope);
        for (key[l][p], rope) |w, x| try t.expectEqual(@as(u16, @bitCast(w)), @as(u16, @bitCast(x)));
        var err: f64 = 0;
        var sig: f64 = 0;
        for (lat[l][p], out) |w, x| {
            if (p < 4) try t.expectEqual(@as(u16, @bitCast(w)), @as(u16, @bitCast(@as(f16, @floatCast(x)))));
            sig += @as(f64, w) * w;
            err += (@as(f64, w) - x) * (@as(f64, w) - x);
        }
        try t.expect(if (p < 4) err == 0 else err < 0.2 * sig);
    };
    try t.expectError(error.BadLength, q2.load(g, cache[1..], cap, 0, 0, &out, &rope));
    try t.expectError(error.BadLength, q2.store(g, cache[0 .. cache.len - 1], cap, 0, 0, &lat[0][0], &key[0][0]));
    try t.expectError(error.OutOfRange, q2.load(g, cache, cap, 2, 0, &out, &rope));
    try t.expectError(error.OutOfRange, q2.store(g, cache, cap, 0, cap, &lat[0][0], &key[0][0]));
}
