const std = @import("std");
const t = std.testing;
const cert = @import("certificate.zig");
const sc = @import("screener.zig");

const Observation = struct {
    top: sc.TopK,
    fallback_full_scan: bool,
    fallback: sc.Fallback,
    pruned_rows: usize,
    evaluated_rows: usize,
    suspects: usize,
};

fn compare(comptime vocab: usize, weights: [vocab]u16, activation: f32, k: usize, mask: u32) !Observation {
    const x = [_]f32{activation};
    var proxy: [vocab]f32 = undefined;
    var residual: [vocab]f32 = undefined;
    var norm: [vocab]f32 = undefined;
    var scores: [vocab]f32 = undefined;
    var scratch: [vocab]u32 = undefined;
    try t.expect(std.math.isFinite(activation));
    for (weights, &proxy) |word, *q| {
        q.* = cert.bf16(word);
        try t.expect(std.math.isFinite(q.*));
    }
    try t.expectEqual(@as(usize, 0), try cert.certify(&weights, &proxy, 1, &residual, &norm));
    for (&scores, 0..) |*score, row| {
        score.* = cert.proxyScore(&x, proxy[row..][0..1]);
        try t.expect(std.math.isFinite(score.*));
        try t.expectEqual(@as(u32, @bitCast(score.*)), @as(u32, @bitCast(cert.exactLogit(
            &x,
            weights[row..][0..1],
        ))));
    }
    const matrix = sc.Matrix{ .weights = &weights, .dim = 1, .vocab = vocab };
    const inputs = sc.Inputs{ .x = &x, .proxy_scores = &scores, .residual = &residual, .norm = &norm };
    const exact = try sc.exactTopK(matrix, &x, k, .bf16);
    try t.expectEqual(mask, exact.nonfinite);
    const got = try sc.certifiedTopK(.{ .k = k, .max_suspects = vocab, .format = .bf16 }, matrix, inputs, &scratch);
    try t.expectEqual(exact.count, got.top.count);
    try t.expectEqual(exact.nonfinite, got.top.nonfinite);
    for (exact.entries, got.top.entries) |want, have| {
        try t.expectEqual(want.token, have.token);
        try t.expectEqual(@as(u32, @bitCast(want.score)), @as(u32, @bitCast(have.score)));
    }
    try t.expectEqual(@as(usize, 0), sc.mismatchCount(&got.top, &exact));
    if (mask != 0) {
        try t.expectEqual(@as(usize, 0), exact.count);
        for (exact.entries) |entry| {
            try t.expectEqual(sc.invalid_token, entry.token);
            try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(entry.score)));
        }
    }
    return .{
        .top = got.top,
        .fallback_full_scan = got.fallback_full_scan,
        .fallback = got.screen.fallback,
        .pruned_rows = got.screen.pruned_rows,
        .evaluated_rows = got.screen.evaluated_rows,
        .suspects = got.screen.suspects.len,
    };
}

fn expectRange(result: Observation, vocab: usize) !void {
    try t.expect(result.fallback_full_scan);
    try t.expectEqual(sc.Fallback.range, result.fallback);
    try t.expectEqual(@as(usize, 0), result.pruned_rows);
    try t.expectEqual(vocab, result.evaluated_rows);
    try t.expectEqual(@as(usize, 0), result.suspects);
}

test "BF16 finite-input negative rounding overflow matches the complete exact scan" {
    const x: f32 = @bitCast(@as(u32, 0x3f808000));
    const weights = [2]u16{ 0xff7f, 0x0000 };
    try t.expectEqual(@as(u32, 0xff7fff00), @as(u32, @bitCast(cert.exactLogit(&.{x}, weights[0..1]))));
    try t.expectEqual(@as(u16, 0xff80), cert.toBf16(cert.exactLogit(&.{x}, weights[0..1])));
    try expectRange(try compare(2, weights, x, 1, 4), 2);
}

test "BF16 mixed positive and negative rounding overflow preserves the full mask in either order" {
    const x: f32 = @bitCast(@as(u32, 0x3f808000));
    const orders = [_][4]u16{
        .{ 0xff7f, 0x0000, 0x7f7f, 0x3f80 },
        .{ 0x7f7f, 0x0000, 0xff7f, 0x3f80 },
    };
    for (orders) |weights| {
        for ([_]usize{ 1, 2, 4 }) |k| try expectRange(try compare(4, weights, x, k, 6), 4);
    }
}

test "BF16 overflow midpoint and adjacent f32 values on both signs use the range fallback" {
    const midpoint: f32 = (2.0 - 0x1p-8) * 0x1p127;
    try t.expectEqual(@as(u32, 0x7f7f8000), @as(u32, @bitCast(midpoint)));
    const magnitudes = [_]u32{ 0x7f7f7fff, 0x7f7f8000, 0x7f7f8001 };
    for ([_]u32{ 0, 0x80000000 }) |sign| {
        for (magnitudes, 0..) |bits, i| {
            const x: f32 = @bitCast(bits | sign);
            const overflow = i != 0;
            const expected: u16 = @as(u16, @intCast(sign >> 16)) | @as(u16, if (overflow) 0x7f80 else 0x7f7f);
            try t.expectEqual(expected, cert.toBf16(x));
            const mask: u32 = if (!overflow) 0 else if (sign == 0) 2 else 4;
            const result = try compare(2, .{ 0x3f80, 0x0000 }, x, 1, mask);
            try expectRange(result, 2);
            if (!overflow) {
                try t.expectEqual(@as(usize, 1), result.top.count);
                try t.expectEqual(@as(u32, if (sign == 0) 0 else 1), result.top.entries[0].token);
            }
        }
    }
}

test "BF16 finite endpoints below the overflow midpoint keep screening enabled" {
    for ([_]u32{ 0x7f7f0000, 0xff7f0000 }) |bits| {
        const result = try compare(2, .{ 0x3f80, 0x0000 }, @bitCast(bits), 1, 0);
        try t.expect(!result.fallback_full_scan);
        try t.expectEqual(sc.Fallback.none, result.fallback);
        try t.expectEqual(@as(usize, 1), result.top.count);
        try t.expectEqual(@as(usize, 1), result.pruned_rows);
    }
}
