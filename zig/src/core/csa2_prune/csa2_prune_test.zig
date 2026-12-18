const std = @import("std");
const t = std.testing;
const csa = @import("csa2_prune.zig");
const h = csa.higham;
const p = csa.pruner;
const a = t.allocator;

fn same(expected: []const csa.Candidate, actual: []const csa.Candidate) !void {
    try t.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, v| {
        try t.expectEqual(e.index, v.index);
        try t.expectEqual(@as(u32, @bitCast(e.score)), @as(u32, @bitCast(v.score)));
    }
}

fn check(query: []const f32, pages: []const csa.SubPage, k: usize) !csa.Telemetry {
    var exhaustive = try csa.exhaustiveTopK(a, query, pages, k);
    defer exhaustive.deinit(a);
    var pruned = try csa.topK(a, query, pages, k);
    defer pruned.deinit(a);
    try same(exhaustive.items, pruned.items);
    const telemetry = pruned.telemetry;
    try t.expectEqual(pages.len, telemetry.pages_total);
    try t.expectEqual(pages.len, telemetry.pages_scanned + telemetry.pages_pruned);
    const ratio = if (pages.len == 0) 0 else @as(u128, telemetry.pages_pruned) * 10000 / pages.len;
    try t.expectEqual(ratio, telemetry.prune_ratio_bps);
    return telemetry;
}

fn bounds(query: []const f32, page: csa.SubPage) !void {
    const upper = csa.upperScoreBound(query, page.summary);
    try t.expect(!std.math.isNan(upper));
    for (0..page.summary.rows) |row| {
        const value = p.score(query, page.keys[row * query.len ..][0..query.len]);
        if (!std.math.isNan(value)) try t.expect(value <= upper);
    }
}

test "csa2: gamma formula, singular dimensions and outward geometry" {
    try t.expectEqual(@as(f64, 0), h.gammaD(0));
    for ([_]usize{ 1, 2, 17, 128, 4096, (1 << 24) - 1 }) |d| {
        const du = @as(f64, @floatFromInt(d)) * 0x1p-24;
        try t.expectEqual(du / (1 - du), h.gammaD(d));
    }
    try t.expect(std.math.isPositiveInf(h.gammaD(1 << 24)));
    try t.expect(std.math.isPositiveInf(h.gammaD(std.math.maxInt(usize))));
    var page = try csa.SubPage.init(a, &.{ -3, 4, 5, -8, 1, 2 }, 2, 0, true);
    defer page.deinit(a);
    for ([_]f32{ 1, -1, 0, 1e-30, 1e30 }) |q| try bounds(&.{ q, -q }, page);
    for (0..3) |row| {
        var squared: f128 = 0;
        for (page.summary.center, 0..) |center, d| {
            const delta = @as(f128, page.keys[row * 2 + d]) - @as(f128, center);
            squared += delta * delta;
        }
        const radius: f128 = page.summary.radius_up;
        try t.expect(radius * radius >= squared);
    }
}

test "csa2: clustered fixture prunes above sixty percent with exact telemetry" {
    var keys: [32][8 * 16]f32 = undefined;
    var pages: [32]csa.SubPage = undefined;
    var used: usize = 0;
    defer for (pages[0..used]) |*page| page.deinit(a);
    for (&keys, &pages, 0..) |*page_keys, *page, i| {
        @memset(page_keys, if (i == 0) 10 else -10);
        page.* = try csa.SubPage.init(a, page_keys, 16, i * 8, true);
        used += 1;
    }
    const query: [16]f32 = @splat(1);
    const telemetry = try check(&query, &pages, 4);
    try t.expectEqual(@as(usize, 31), telemetry.pages_pruned);
    try t.expectEqual(@as(usize, 1), telemetry.pages_scanned);
    try t.expectEqual(@as(u16, 9687), telemetry.prune_ratio_bps);
    try t.expect(telemetry.prune_ratio_bps > 6000);
}

test "csa2: 4096 deterministic random, clustered, near-tie, negative and streaming cases" {
    var random = std.Random.DefaultPrng.init(0xc5a2_0021_4917);
    const rng = random.random();
    var clustered_cases: usize = 0;
    for (0..4096) |trial| {
        var query: [17]f32 = undefined;
        var keys: [7][5 * 17]f32 = undefined;
        var pages: [7]csa.SubPage = undefined;
        var used: usize = 0;
        defer for (pages[0..used]) |*page| page.deinit(a);
        const mode = trial % 6;
        for (&query) |*q| q.* = if (mode == 1) 1 else if (mode == 4) -rng.float(f32) else rng.float(f32) * 2 - 1;
        for (&keys, &pages, 0..) |*page_keys, *page, i| {
            for (page_keys, 0..) |*key, d| {
                key.* = switch (mode) {
                    1 => (if (i == 0) @as(f32, 8) else -8) + rng.float(f32) * 0.001,
                    2 => if (d % 2 == 0) 1e15 else -1e15,
                    3 => std.math.nextAfter(f32, 1, if (rng.boolean()) 2 else 0),
                    else => rng.float(f32) * 20 - 10,
                };
            }
            page.* = try csa.SubPage.init(a, page_keys, query.len, (6 - i) * 5, mode != 5 or i % 2 == 0);
            used += 1;
            try bounds(&query, page.*);
            if (!page.summary.finalized) try t.expect(!csa.canPrune(&query, page.summary, 1e30));
        }
        const telemetry = try check(&query, &pages, trial % 38);
        if (mode == 1 and trial % 38 > 0 and trial % 38 <= 5) {
            try t.expectEqual(@as(usize, 6), telemetry.pages_pruned);
            clustered_cases += 1;
        }
    }
    try t.expect(clustered_cases > 100);
}

test "csa2: ties, signed zeros and page order use canonical ascending indices" {
    var pages = [_]csa.SubPage{
        try csa.SubPage.init(a, &.{ 1, 1, 1 }, 1, 30, true),
        try csa.SubPage.init(a, &.{ 1, 1, 1 }, 1, 0, true),
        try csa.SubPage.init(a, &.{ -0.0, 0.0, -0.0 }, 1, 10, true),
    };
    defer for (&pages) |*page| page.deinit(a);
    var result = try csa.topK(a, &.{1}, &pages, 2);
    defer result.deinit(a);
    try t.expectEqual(@as(usize, 0), result.items[0].index);
    try t.expectEqual(@as(usize, 1), result.items[1].index);
    try t.expect(!csa.canPrune(&.{1}, pages[1].summary, 1));
    _ = try check(&.{0}, &pages, 6);
    _ = try check(&.{-1}, &pages, 6);
    const negative_zero: f32 = -0.0;
    try t.expect(p.better({}, .{ .index = 0, .score = negative_zero }, .{ .index = 1, .score = 0 }));
    const upper = csa.upperScoreBound(&.{1}, pages[1].summary);
    try t.expect(!csa.canPrune(&.{1}, pages[1].summary, upper));
    try t.expect(csa.canPrune(&.{1}, pages[1].summary, std.math.nextAfter(f32, upper, std.math.inf(f32))));
}

test "csa2: strict scorer distinguishes left-to-right addition and fused arithmetic" {
    try t.expectEqual(@as(f32, 0), p.score(&.{ 1, 1, 1 }, &.{ 0x1p24, 1, -0x1p24 }));
    try t.expectEqual(@as(f32, 1), p.score(&.{ 1, 1, 1 }, &.{ 0x1p24, -0x1p24, 1 }));
    try t.expectEqual(@as(f32, 0), p.score(&.{ -1, 0x1.000002p0 }, &.{ 1, 0x1.fffffcp-1 }));
}

test "csa2: cancellation bound prevents a planted unsafe prune" {
    const query = [_]f32{ 1, 1, 1 };
    var pages = [_]csa.SubPage{
        try csa.SubPage.init(a, &.{ 3.5, 0, 0 }, 3, 0, true),
        try csa.SubPage.init(a, &.{ 0x1.000002p24, 1, -0x1p24 }, 3, 1, true),
    };
    defer for (&pages) |*page| page.deinit(a);
    const naive_exact: f64 = @as(f64, pages[1].keys[0]) + 1 + @as(f64, pages[1].keys[2]);
    try t.expect(naive_exact < 3.5);
    try t.expectEqual(@as(f32, 4), p.score(&query, pages[1].keys));
    _ = try check(&query, &pages, 1);
    try bounds(&query, pages[1]);
    try t.expect(csa.upperScoreBound(&query, pages[1].summary) >= 4);
    var result = try csa.topK(a, &query, &pages, 1);
    defer result.deinit(a);
    try t.expectEqual(@as(usize, 1), result.items[0].index);
}

test "csa2: 1024 finite bit-pattern exponent sweeps across variable dimensions" {
    var random = std.Random.DefaultPrng.init(0xe1f3_0021);
    const rng = random.random();
    for (0..1024) |trial| {
        const dimensions = ([_]usize{ 1, 2, 3, 16, 33, 64, 128, 257 })[trial % 8];
        var query: [257]f32 = undefined;
        var keys: [4][3 * 257]f32 = undefined;
        var pages: [4]csa.SubPage = undefined;
        var used: usize = 0;
        defer for (pages[0..used]) |*page| page.deinit(a);
        for (query[0..dimensions]) |*q| q.* = @bitCast(rng.int(u32) & 0xfeffffff);
        for (&keys, &pages, 0..) |*page_keys, *page, i| {
            const data = page_keys[0 .. 3 * dimensions];
            for (data) |*key| key.* = @bitCast(rng.int(u32) & 0xfeffffff);
            page.* = try csa.SubPage.init(a, data, dimensions, i * 3, true);
            used += 1;
            try bounds(query[0..dimensions], page.*);
        }
        _ = try check(query[0..dimensions], &pages, trial % 14);
    }
}

test "csa2: open pages stay scanned as streaming keys change, then rebuild at finalization" {
    var keys = [_]f32{ -100, -100 };
    var pages = [_]csa.SubPage{
        try csa.SubPage.init(a, &.{10}, 1, 0, true),
        try csa.SubPage.init(a, &keys, 1, 1, false),
    };
    defer for (&pages) |*page| page.deinit(a);
    for ([_]f32{ -100, 100, std.math.nan(f32), -std.math.inf(f32) }) |value| {
        keys[0] = value;
        const telemetry = try check(&.{1}, &pages, 1);
        try t.expectEqual(@as(usize, 0), telemetry.pages_pruned);
        try t.expect(!csa.canPrune(&.{1}, pages[1].summary, 10));
    }
    keys = .{ -100, -100 };
    pages[1].deinit(a);
    pages[1] = try csa.SubPage.init(a, &keys, 1, 1, true);
    try t.expectEqual(@as(usize, 1), (try check(&.{1}, &pages, 1)).pages_pruned);
}

test "csa2: NaN and infinity query or key fail closed even with a full threshold" {
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |value| {
        var pages = [_]csa.SubPage{
            try csa.SubPage.init(a, &.{ 10, 10 }, 2, 0, true),
            try csa.SubPage.init(a, &.{ value, -100 }, 2, 1, true),
        };
        defer for (&pages) |*page| page.deinit(a);
        try t.expect(!pages[1].summary.finite);
        try t.expect(!csa.canPrune(&.{ 1, 1 }, pages[1].summary, 1000));
        try t.expectEqual(@as(usize, 0), (try check(&.{ 1, 1 }, &pages, 1)).pages_pruned);
        try t.expectEqual(@as(usize, 0), (try check(&.{ value, 1 }, &pages, 1)).pages_pruned);
        try t.expect(std.math.isPositiveInf(csa.upperScoreBound(&.{ value, 1 }, pages[0].summary)));
    }
}

test "csa2: tiny, subnormal, huge and overflowing arithmetic is bounded or scanned" {
    for ([_]f32{ 0x1p-149, 0x1p-126, 1e-30, 1e-10, 1, 1e10, 1e30, std.math.floatMax(f32) }) |scale| {
        var pages = [_]csa.SubPage{
            try csa.SubPage.init(a, &.{ scale, -scale, scale, scale }, 2, 4, true),
            try csa.SubPage.init(a, &.{ -scale, -scale, -scale, scale }, 2, 0, true),
        };
        defer for (&pages) |*page| page.deinit(a);
        for ([_]f32{ 0x1p-149, 1e-30, 0.25, 1, 1e30, std.math.floatMax(f32) }) |q| {
            for ([_][2]f32{ .{ q, q }, .{ q, -q }, .{ -q, -q } }) |query| {
                for (pages) |page| try bounds(&query, page);
                _ = try check(&query, &pages, 2);
            }
        }
    }
    var overflow = try csa.SubPage.init(a, &.{ 0x1p127, 0x1p127, -0x1p127 }, 3, 0, true);
    defer overflow.deinit(a);
    try t.expect(std.math.isPositiveInf(csa.upperScoreBound(&.{ 1, 1, 1 }, overflow.summary)));
    try t.expect(!csa.canPrune(&.{ 1, 1, 1 }, overflow.summary, 1));
}

test "csa2: empty inputs, zero K, large K and malformed shapes" {
    _ = try check(&.{1}, &.{}, 3);
    var page = try csa.SubPage.init(a, &.{ 1, 2, 3 }, 1, 5, true);
    defer page.deinit(a);
    _ = try check(&.{1}, &.{page}, 0);
    _ = try check(&.{1}, &.{page}, 100);
    try t.expectError(error.InvalidShape, csa.SubPage.init(a, &.{}, 1, 0, true));
    try t.expectError(error.InvalidShape, csa.SubPage.init(a, &.{1}, 0, 0, true));
    try t.expectError(error.InvalidShape, csa.SubPage.init(a, &.{1}, 2, 0, true));
    try t.expectError(error.InvalidShape, csa.SubPage.init(a, &.{ 1, 2 }, 1, std.math.maxInt(usize), true));
    try t.expectError(error.InvalidShape, csa.topK(a, &.{ 1, 2 }, &.{page}, 1));
    try t.expectError(error.InvalidShape, csa.exhaustiveTopK(a, &.{}, &.{page}, 1));
    try t.expect(!csa.canPrune(&.{ 1, 2 }, page.summary, 100));
    try t.expect(!csa.canPrune(&.{1}, page.summary, std.math.inf(f32)));
}

fn allocationLifecycle(allocator: std.mem.Allocator) !void {
    var page = try csa.SubPage.init(allocator, &.{ 1, 2, 3, 4 }, 2, 0, true);
    defer page.deinit(allocator);
    var result = try csa.topK(allocator, &.{ 1, -1 }, &.{page}, 1);
    defer result.deinit(allocator);
    var exhaustive = try csa.exhaustiveTopK(allocator, &.{ 1, -1 }, &.{page}, 1);
    defer exhaustive.deinit(allocator);
    try same(exhaustive.items, result.items);
}

test "csa2: failing allocator resize refusal and every OOM boundary leak zero bytes" {
    try t.checkAllAllocationFailures(a, allocationLifecycle, .{});
    for (0..5) |fail_index| {
        var failing = t.FailingAllocator.init(a, .{ .fail_index = fail_index, .resize_fail_index = 0 });
        if (fail_index < 4) {
            try t.expectError(error.OutOfMemory, allocationLifecycle(failing.allocator()));
            try t.expect(failing.has_induced_failure);
        } else {
            try allocationLifecycle(failing.allocator());
        }
        try t.expectEqual(failing.allocated_bytes, failing.freed_bytes);
    }
}
