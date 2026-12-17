const std = @import("std");
const t = std.testing;
const p = @import("philox.zig");
const v = @import("verifier.zig");

test "gumbel: Philox4x32-10 fixed integer vectors and full-width key domains" {
    try t.expectEqualSlices(u32, &.{ 0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8 }, &p.block(.{ 0, 0, 0, 0 }, .{ 0, 0 }));
    const m = std.math.maxInt(u32);
    try t.expectEqualSlices(u32, &.{ 0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd }, &p.block(.{ m, m, m, m }, .{ m, m }));
    try t.expect(p.bits(1, 2, 3) != p.bits(1, 2, 3 + 0x100000000));
    try t.expect(p.bits(1, 2, 3) != p.bits(1, 2 + 0x100000000, 3));
    try t.expect(p.bits(1, 2, 3) != p.bits(1 + 0x100000000, 2, 3));
}

test "gumbel: exact midpoint endpoints, finite extreme transforms and portable golden bits" {
    try t.expectEqual(@as(f64, 0x1p-53), p.uniform52(0));
    try t.expectEqual(@as(f64, 1 - 0x1p-53), p.uniform52(std.math.maxInt(u64)));
    const raws = [_]u64{ 0, std.math.maxInt(u64), 0x8000000000000000, 0x123456789abcdef0 };
    const expected = [_]u64{ 0xc00cd48a14a68f37, 0x40425e4f7b2737fa, 0x3fd774f29bdd6ba4, 0xbfef1b82affaaf9a };
    for (raws, expected) |raw, golden| {
        const g = p.gumbelFromBits(raw);
        try t.expect(std.math.isFinite(g));
        try t.expectEqual(golden, @as(u64, @bitCast(g)));
    }
    for (0..4096) |i| {
        const raw = p.bits(0xaabbccdd11223344, 0x100000000 + i, i);
        const u = p.uniform52(raw);
        try t.expect(u >= 0x1p-53 and u <= 1 - 0x1p-53);
        try t.expect(std.math.isFinite(p.gumbelFromBits(raw)));
        try t.expectEqual(@as(u64, @bitCast(u)), @as(u64, @bitCast(p.uniform52(raw | 4095))));
    }
}

test "gumbel: portable log and exp accuracy, near-one cancellation and subnormal mass" {
    for ([_]f64{ 0x1p-1074, 0x1p-1022, 0x1p-53, 0.1, 0.5, 1 - 0x1p-53, 1, 2, 100 }) |x| {
        try t.expectApproxEqAbs(@log(x), p.log(x), 2e-13);
    }
    for ([_]f64{ 0, -0.001, -0.5, -1, -10, -100, -700 }) |x| {
        try t.expectApproxEqRel(@exp(x), p.expNegative(x), 2e-13);
    }
    try t.expect(p.log(1 - 0x1p-53) < 0);
    try t.expect(p.expNegative(-744) > 0);
    try t.expectEqual(@as(f64, 0), p.expNegative(-746));
}

fn oracle(logits: []const f64, config: v.Config, seed: u64, position: u64) usize {
    @setFloatMode(.strict);
    var ranked: [8]usize = undefined;
    var used: usize = 0;
    for (logits, 0..) |z, id| {
        var at = used;
        while (at > 0 and z > logits[ranked[at - 1]]) : (at -= 1) ranked[at] = ranked[at - 1];
        ranked[at] = id;
        used += 1;
    }
    if (config.temperature == 0) return ranked[0];
    used = if (config.top_k == 0) used else @min(used, config.top_k);
    var masses: [8]f64 = undefined;
    var total: f64 = 0;
    for (ranked[0..used], 0..) |id, i| {
        const delta = (@as(f128, logits[id]) - @as(f128, logits[ranked[0]])) / config.temperature;
        masses[i] = p.expNegative(@floatCast(delta));
        total += masses[i];
    }
    var prefix: usize = 0;
    var cumulative: f64 = 0;
    while (prefix < used) {
        cumulative += masses[prefix];
        prefix += 1;
        if (config.top_p < 1 and cumulative >= config.top_p * total) break;
    }
    var best = ranked[0];
    for (ranked[1..prefix]) |id| {
        const delta = @as(f128, logits[id]) - @as(f128, logits[best]);
        const threshold = @as(f128, config.temperature) *
            (@as(f128, p.gumbel(seed, position, best)) - @as(f128, p.gumbel(seed, position, id)));
        if (delta > threshold or (delta == threshold and id < best)) best = id;
    }
    return best;
}

test "gumbel: shared target equality across every acceptance prefix and filter combination" {
    const rows = [_][]const f64{
        &.{ 0, 1, -1, 0.25, 1, -2, 0.5 },
        &.{ -2, -1, 0, 1, 2, 1, 0 },
        &.{ 4, 4, 4, 4, 4, 4, 4 },
        &.{ 0, -1000, 0.1, 0.2, 0.3, 0.4, 0.5 },
        &.{ -2, 3, 0, 0, -1, 2, 1 },
    };
    const position = 0x100000017;
    for ([_]f64{ 0, 0.2, 1, 4, 0x1p-1074, std.math.floatMax(f64) }) |temperature| {
        for ([_]usize{ 0, 1, 3, 100 }) |top_k| {
            for ([_]f64{ 0, 0.2, 0.8, 1 }) |top_p| {
                const config = v.Config{ .temperature = temperature, .top_k = top_k, .top_p = top_p };
                for (0..4) |seed| {
                    var plain: [5]usize = undefined;
                    for (rows, 0..) |row, i| {
                        plain[i] = oracle(row, config, seed, position + i);
                        try t.expectEqual(plain[i], try v.draw(t.allocator, row, config, seed, position + i));
                    }
                    for (0..5) |accepted| {
                        var draft: [4]usize = plain[0..4].*;
                        if (accepted < draft.len) draft[accepted] = (plain[accepted] + 1) % 7;
                        const result = try v.verifyDraftSequence(t.allocator, &draft, &rows, config, seed, position);
                        defer result.deinit(t.allocator);
                        try t.expectEqual(accepted, result.accepted);
                        try t.expectEqualSlices(usize, plain[0 .. accepted + 1], result.tokens);
                    }
                }
            }
        }
    }
}

test "gumbel: nucleus boundary, ascending ties and equal huge logits preserve sampled noise" {
    const tied = [_]f64{ 7, 7, 7, 7 };
    const maximum = std.math.floatMax(f64);
    for (0..64) |seed| {
        try t.expectEqual(@as(usize, 0), try v.draw(t.allocator, &tied, .{ .temperature = 0 }, seed, 0));
        try t.expectEqual(@as(usize, 0), try v.draw(t.allocator, &tied, .{ .top_k = 1 }, seed, 0));
        try t.expectEqual(@as(usize, 0), try v.draw(t.allocator, &tied, .{ .top_p = 0 }, seed, 0));
        const nucleus = try v.draw(t.allocator, &tied, .{ .top_p = 0.5 }, seed, 0);
        try t.expect(nucleus < 2);
        try t.expectEqual(try v.draw(t.allocator, &.{ 0, 0, 0, 0 }, .{}, seed, 0), try v.draw(t.allocator, &.{ maximum, maximum, maximum, maximum }, .{ .temperature = 0x1p-1074 }, seed, 0));
    }
    try t.expectEqual(std.math.Order.eq, v.compare(.{ .logit = 1, .noise = 2 }, .{ .logit = 1, .noise = 2 }, 1));
}

test "gumbel: validation, nonfinite refusal, empty draft bonus and unreachable rows" {
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);
    for ([_]f64{ nan, inf, -inf }) |x| {
        try t.expectError(error.NonFiniteLogit, v.draw(t.allocator, &.{ 0, x }, .{}, 0, 0));
        try t.expectError(error.InvalidConfig, v.draw(t.allocator, &.{0}, .{ .temperature = x }, 0, 0));
        try t.expectError(error.InvalidConfig, v.draw(t.allocator, &.{0}, .{ .top_p = x }, 0, 0));
    }
    try t.expectError(error.InvalidConfig, v.draw(t.allocator, &.{0}, .{ .temperature = -1 }, 0, 0));
    try t.expectError(error.InvalidConfig, v.draw(t.allocator, &.{0}, .{ .top_p = 1.1 }, 0, 0));
    try t.expectError(error.InvalidConfig, v.draw(t.allocator, &.{0}, .{ .top_p = -0.1 }, 0, 0));
    try t.expectError(error.EmptyVocabulary, v.draw(t.allocator, &.{}, .{}, 0, 0));
    try t.expectError(error.InvalidRows, v.verifyDraftSequence(t.allocator, &.{}, &.{}, .{}, 0, 0));
    try t.expectError(error.PositionOverflow, v.verifyDraftSequence(t.allocator, &.{0}, &.{ &.{0}, &.{0} }, .{}, 0, std.math.maxInt(u64)));
    const bonus = try v.verifyDraftSequence(t.allocator, &.{}, &.{&.{1}}, .{}, 0, std.math.maxInt(u64));
    defer bonus.deinit(t.allocator);
    try t.expectEqualSlices(usize, &.{0}, bonus.tokens);
    const mismatch = try v.verifyDraftSequence(t.allocator, &.{1}, &.{ &.{1}, &.{nan} }, .{}, 0, 0);
    defer mismatch.deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), mismatch.accepted);
    try t.expectError(error.NonFiniteLogit, v.verifyDraftSequence(t.allocator, &.{0}, &.{ &.{1}, &.{nan} }, .{}, 0, 0));
}

test "gumbel: exact dyadic ranking distinguishes ties hidden by widened floating point" {
    const a = v.Score{ .logit = 1 + 0x1p-52, .noise = -0x1p-100 };
    const b = v.Score{ .logit = -0x1p-100, .noise = 1 };
    try t.expectEqual(std.math.Order.lt, v.compare(a, b, 1 + 0x1p-52));
    try t.expectEqual(std.math.Order.gt, v.compare(b, a, 1 + 0x1p-52));
    try t.expectEqual(std.math.Order.eq, v.compare(.{ .logit = 1, .noise = 0 }, .{ .logit = 0, .noise = 1 }, 1));
    const tiny = std.math.floatTrueMin(f64);
    try t.expectEqual(std.math.Order.gt, v.compare(.{ .logit = tiny, .noise = 0 }, .{ .logit = 0, .noise = tiny }, tiny));
}

fn allocationTrial(allocator: std.mem.Allocator) !void {
    const row = [_]f64{ 1, 2, 3 };
    const rows: [41][]const f64 = @splat(&row);
    var draft: [40]usize = undefined;
    for (&draft, 0..) |*id, i| id.* = try v.draw(allocator, &row, .{}, 7, i);
    const result = try v.verifyDraftSequence(allocator, &draft, &rows, .{}, 7, 0);
    defer result.deinit(allocator);
    try t.expectEqual(@as(usize, 40), result.accepted);
}

test "gumbel: every OOM with refused resize releases draft output and target scratch" {
    var resizing = t.FailingAllocator.init(t.allocator, .{ .resize_fail_index = 0 });
    try t.checkAllAllocationFailures(resizing.allocator(), allocationTrial, .{});
    try t.expectEqual(resizing.allocated_bytes, resizing.freed_bytes);
    try t.expectEqual(resizing.allocations, resizing.deallocations);
}
