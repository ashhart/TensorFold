const std = @import("std");
const t = std.testing;
const b = @import("bitplane.zig");
const p = @import("philox.zig");

fn Fixture(comptime F: type) type {
    return struct {
        h: [8]F,
        coarse: [128][8]i16,
        full: [128][8]F,
        rows: [128]b.Row(F),
        reads: [128]usize,

        fn init(self: *@This(), near_tie: bool) void {
            @setFloatMode(.strict);
            self.h = .{ 1, -0.5, 0.25, -2, 0, 1, 0, -1 };
            self.reads = @splat(0);
            for (&self.rows, 0..) |*row, token| {
                self.coarse[token] = @splat(0);
                self.coarse[token][0] = if (token < 8) 100 else -100;
                if (!near_tie and token < 8) self.coarse[token][0] -= @intCast(token);
                var l1: F = 0;
                for (&self.full[token], 0..) |*weight, i| {
                    const residue = @as(F, @floatFromInt(@as(i32, @intCast((token + i) % 7)) - 3)) / 64;
                    weight.* = @as(F, @floatFromInt(self.coarse[token][i])) + residue;
                    l1 += @abs(residue);
                }
                row.* = .{ .coarse = &self.coarse[token], .scale = 1, .residual_l1 = l1, .residual_l2 = l1 };
            }
        }

        fn dot(self: *@This(), token: usize) F {
            @setFloatMode(.strict);
            var sum: F = 0;
            for (self.h, self.full[token]) |value, weight| {
                const product = value * weight;
                sum += product;
            }
            return sum;
        }

        fn fine(context: *anyopaque, token: usize) F {
            const self: *@This() = @ptrCast(@alignCast(context));
            self.reads[token] += 1;
            return self.dot(token);
        }
    };
}

fn oracleLess(comptime F: type, a: b.Candidate(F), c: b.Candidate(F), temperature: f64) bool {
    @setFloatMode(.strict);
    const delta = @as(f128, a.logit) - @as(f128, c.logit);
    const threshold = @as(f128, temperature) * (@as(f128, c.score.noise) - @as(f128, a.score.noise));
    return delta > threshold or (delta == threshold and a.token < c.token);
}

fn compareExhaustive(comptime F: type, fixture: *Fixture(F), k: usize, scoring: b.Scoring, high_prune: bool) !void {
    const result = try b.select(F, t.allocator, &fixture.h, &fixture.rows, k, scoring, fixture, Fixture(F).fine);
    defer result.deinit(t.allocator);
    var expected: [128]b.Candidate(F) = undefined;
    var used: usize = 0;
    for (0..128) |id| {
        const z = fixture.dot(id);
        const bound = b.upperBound(F, &fixture.h, fixture.rows[id]);
        try t.expect(z <= bound);
        const candidate = b.Candidate(F){ .token = id, .logit = z, .score = .{
            .logit = z,
            .noise = if (scoring.temperature == 0) 0 else p.gumbel(scoring.seed, scoring.position, id),
        } };
        var at = used;
        while (at > 0 and oracleLess(F, candidate, expected[at - 1], scoring.temperature)) : (at -= 1) {
            expected[at] = expected[at - 1];
        }
        expected[at] = candidate;
        used += 1;
    }
    for (result.candidates, expected[0..k]) |actual, wanted| {
        try t.expectEqual(wanted.token, actual.token);
        const U = if (F == f32) u32 else u64;
        try t.expectEqual(@as(U, @bitCast(wanted.logit)), @as(U, @bitCast(actual.logit)));
        try t.expectEqual(@as(u64, @bitCast(wanted.score.noise)), @as(u64, @bitCast(actual.score.noise)));
    }
    var total_reads: usize = 0;
    for (fixture.reads) |count| {
        try t.expect(count <= 1);
        total_reads += count;
    }
    try t.expectEqual(result.evaluated, total_reads);
    try t.expectEqual(@as(usize, 128), result.evaluated + result.pruned);
    if (high_prune) try t.expect(result.pruned * 100 > 128 * 70);
}

test "bitplane: FP32 and FP64 normal and near-tie top-k and Gumbel match exhaustive with over 70 percent skipped" {
    inline for (.{ f32, f64 }) |F| {
        for ([_]bool{ false, true }) |near_tie| {
            for ([_]f64{ 0, 0.2, 1, 4 }) |temperature| {
                for ([_]usize{ 1, 4 }) |k| {
                    for (0..16) |seed| {
                        var fixture: Fixture(F) = undefined;
                        fixture.init(near_tie);
                        try compareExhaustive(F, &fixture, k, .{ .temperature = temperature, .seed = seed, .position = 0x100000000 }, true);
                    }
                }
            }
        }
    }
}

test "bitplane: wide dynamic ranges, cancellation and zero residual still bound serial rounding" {
    inline for (.{ f32, f64 }) |F| {
        const large: F = if (F == f32) 0x1p26 else 0x1p55;
        const h = [_]F{ large, 1, -large, 1, std.math.floatTrueMin(F) };
        const row = b.Row(F){ .coarse = &.{ 1, 1, 1, 1, 1 }, .scale = 1, .residual_l1 = 0, .residual_l2 = 0 };
        const bound = b.upperBound(F, &h, row);
        try t.expect(bound >= 2);
        try t.expect(std.math.isFinite(bound));
        var fixture: Fixture(F) = undefined;
        fixture.init(false);
        fixture.h = .{ large, 1, -large, 0.5, -0.5, 0, 1, std.math.floatTrueMin(F) };
        for (&fixture.rows, 0..) |*r, id| {
            fixture.coarse[id] = .{ 1, @intCast(id % 3), 1, 0, 0, 0, 0, 0 };
            for (&fixture.full[id], fixture.coarse[id]) |*w, q| w.* = @floatFromInt(q);
            r.residual_l1 = 0;
            r.residual_l2 = 0;
        }
        try compareExhaustive(F, &fixture, 8, .{}, false);
        fixture.reads = @splat(0);
        try compareExhaustive(F, &fixture, 1, .{ .temperature = 1, .seed = 19 }, false);
        fixture.reads = @splat(0);
        for (0..128) |id| {
            fixture.coarse[id][1] = if (id < 8) 10000 else -10000;
            fixture.full[id][1] = @floatFromInt(fixture.coarse[id][1]);
        }
        try compareExhaustive(F, &fixture, 1, .{ .temperature = 1, .seed = 19 }, true);
        const underflow_row = b.Row(F){ .coarse = &.{3}, .scale = 0.5, .residual_l1 = 0, .residual_l2 = 0 };
        const tiny = std.math.floatTrueMin(F);
        try t.expect(b.upperBound(F, &.{tiny}, underflow_row) >= 2 * tiny);
    }
}

test "bitplane: randomized signed rows include late winners and exact residual norm certificates" {
    inline for (.{ f32, f64 }) |F| {
        var state: u64 = 0x76419fbb;
        for (0..24) |_| {
            var fixture: Fixture(F) = undefined;
            fixture.init(false);
            for (&fixture.h) |*h| {
                state = state *% 6364136223846793005 +% 1;
                h.* = @as(F, @floatFromInt(@as(i32, @intCast(state >> 60)) - 8)) / 4;
            }
            for (&fixture.rows, 0..) |*row, id| {
                var l1: F = 0;
                for (&fixture.coarse[id], &fixture.full[id]) |*coarse, *full| {
                    state = state *% 6364136223846793005 +% 1;
                    coarse.* = @as(i16, @intCast(state >> 56)) - 128;
                    const residual = @as(F, @floatFromInt(state % 7)) / 128;
                    full.* = @as(F, @floatFromInt(coarse.*)) + residual;
                    l1 += residual;
                }
                row.residual_l1 = l1;
                row.residual_l2 = l1;
            }
            try compareExhaustive(F, &fixture, 4, .{ .temperature = 0.7, .seed = state }, false);
        }
    }
}

test "bitplane: nonfinite hidden, scale and envelopes fail closed without skipping fine rows" {
    inline for (.{ f32, f64 }) |F| {
        for ([_]F{ std.math.nan(F), std.math.inf(F), -std.math.inf(F) }) |bad| {
            for (0..4) |field| {
                var fixture: Fixture(F) = undefined;
                fixture.init(false);
                switch (field) {
                    0 => fixture.h[0] = bad,
                    1 => fixture.rows[127].scale = bad,
                    2 => fixture.rows[127].residual_l1 = bad,
                    else => fixture.rows[127].residual_l2 = bad,
                }
                try t.expectEqual(std.math.inf(F), b.upperBound(F, &fixture.h, fixture.rows[127]));
                if (field == 0) {
                    try t.expectError(error.NonFiniteLogit, b.select(F, t.allocator, &fixture.h, &fixture.rows, 1, .{}, &fixture, Fixture(F).fine));
                    try t.expectEqual(@as(usize, 1), fixture.reads[0]);
                } else {
                    const result = try b.select(F, t.allocator, &fixture.h, &fixture.rows, 1, .{}, &fixture, Fixture(F).fine);
                    defer result.deinit(t.allocator);
                    try t.expectEqual(@as(usize, 1), fixture.reads[127]);
                }
            }
        }
        var fixture: Fixture(F) = undefined;
        fixture.init(true);
        fixture.rows[127].residual_l1 = -1;
        try t.expectEqual(std.math.inf(F), b.upperBound(F, &fixture.h, fixture.rows[127]));
        fixture.rows[127].coarse = &.{};
        try t.expectEqual(std.math.inf(F), b.upperBound(F, &fixture.h, fixture.rows[127]));
        try t.expectError(error.InvalidShape, b.select(F, t.allocator, &fixture.h, &fixture.rows, 1, .{}, &fixture, Fixture(F).fine));
    }
}

fn allocationTrial(allocator: std.mem.Allocator) !void {
    var fixture: Fixture(f64) = undefined;
    fixture.init(false);
    const result = try b.select(f64, allocator, &fixture.h, &fixture.rows, 4, .{}, &fixture, Fixture(f64).fine);
    defer result.deinit(allocator);
    try t.expectEqual(@as(usize, 4), result.candidates.len);
}

test "bitplane: L2 tightening, strict ties and a late residual winner" {
    inline for (.{ f32, f64 }) |F| {
        const h = [_]F{ 1, 2, 3, 4 };
        var row = b.Row(F){ .coarse = &.{ 0, 0, 0, 0 }, .scale = 1, .residual_l1 = 4, .residual_l2 = 4 };
        const loose = b.upperBound(F, &h, row);
        row.residual_l2 = 2;
        const tight = b.upperBound(F, &h, row);
        try t.expect(tight < loose);
        try t.expect(tight >= 10);
        var fixture: Fixture(F) = undefined;
        fixture.init(false);
        for (&fixture.rows, 0..) |*r, id| {
            fixture.coarse[id] = @splat(0);
            fixture.full[id] = @splat(0);
            r.residual_l1 = 0;
            r.residual_l2 = 0;
        }
        const tied = try b.select(F, t.allocator, &fixture.h, &fixture.rows, 4, .{}, &fixture, Fixture(F).fine);
        defer tied.deinit(t.allocator);
        try t.expectEqual(@as(usize, 0), tied.pruned);
        for (tied.candidates, 0..) |candidate, id| try t.expectEqual(id, candidate.token);
        fixture.reads = @splat(0);
        fixture.full[127][0] = 1;
        fixture.rows[127].residual_l1 = 1;
        fixture.rows[127].residual_l2 = 1;
        const late = try b.select(F, t.allocator, &fixture.h, &fixture.rows, 1, .{}, &fixture, Fixture(F).fine);
        defer late.deinit(t.allocator);
        try t.expectEqual(@as(usize, 127), late.candidates[0].token);
        try t.expectEqual(@as(usize, 1), fixture.reads[127]);
    }
}

test "bitplane: invalid top-k and every selection OOM with resize refusal release all memory" {
    var fixture: Fixture(f64) = undefined;
    fixture.init(false);
    for ([_]usize{ 0, 129 }) |k| try t.expectError(error.InvalidTopK, b.select(f64, t.allocator, &fixture.h, &fixture.rows, k, .{}, &fixture, Fixture(f64).fine));
    try t.expectError(error.InvalidConfig, b.select(f64, t.allocator, &fixture.h, &fixture.rows, 1, .{ .temperature = -1 }, &fixture, Fixture(f64).fine));
    var resizing = t.FailingAllocator.init(t.allocator, .{ .resize_fail_index = 0 });
    try t.checkAllAllocationFailures(resizing.allocator(), allocationTrial, .{});
    try t.expectEqual(resizing.allocated_bytes, resizing.freed_bytes);
}
