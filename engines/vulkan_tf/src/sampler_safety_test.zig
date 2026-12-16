//! Standalone host safety tests for sampler.zig empty-distribution and non-finite guards.
const std = @import("std");
const sampler = @import("sampler.zig");

test "sampler safety: empty SparseDist sample and sampleResidual return 0 without panicking" {
    var rng = sampler.Rng.init(123);
    const empty = sampler.SparseDist{};
    try std.testing.expectEqual(@as(u32, 0), empty.sample(&rng));
    try std.testing.expectEqual(@as(u32, 0), sampler.sampleResidual(&empty, &empty, &rng));
}

test "sampler safety: non-finite penalties and temperatures fall back cleanly without NaN corruption" {
    const a = std.testing.allocator;
    var rng = sampler.Rng.init(42);
    const logits = [_]f32{ 10.0, 2.0, 1.0 };

    var seen = std.AutoHashMap(u32, u32).init(a);
    defer seen.deinit();
    try seen.put(0, 2);

    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    try std.testing.expectEqual(@as(u32, 0), try sampler.sampleF32(a, &logits, .{ .temperature = 0.0, .presence_penalty = nan }, &rng, &seen));
    try std.testing.expectEqual(@as(u32, 0), try sampler.sampleF32(a, &logits, .{ .temperature = 0.0, .frequency_penalty = inf }, &rng, &seen));
    try std.testing.expectEqual(@as(u32, 0), try sampler.sampleF32(a, &logits, .{ .temperature = 0.0, .repetition_penalty = nan }, &rng, &seen));
    try std.testing.expectEqual(@as(u32, 0), try sampler.sampleF32(a, &logits, .{ .temperature = inf }, &rng, &seen));
    try std.testing.expectEqual(@as(u32, 0), try sampler.sampleLogits(a, &logits, 0, 10.0, .{ .temperature = inf }, &rng));

    // NaN/Inf temperatures must take the zero-alloc greedy path in sampleLogits and SparseDist.build.
    var fail_alloc = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try std.testing.expectEqual(@as(u32, 0), try sampler.sampleLogits(fail_alloc.allocator(), &logits, 0, 10.0, .{ .temperature = nan }, &rng));
    try std.testing.expectEqual(@as(u32, 0), try sampler.sampleLogits(fail_alloc.allocator(), &logits, 0, 10.0, .{ .temperature = inf }, &rng));

    var dist_inf = try sampler.SparseDist.build(a, &logits, 0, 10.0, .{ .temperature = inf });
    defer dist_inf.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), dist_inf.cands.items.len);
    try std.testing.expectEqual(@as(u32, 0), dist_inf.cands.items[0].id);
    try std.testing.expectEqual(@as(f32, 1.0), dist_inf.cands.items[0].prob);
}

test "sampler safety: finite penalties and standard temperature sampling preserve exact outputs" {
    const a = std.testing.allocator;
    var rng1 = sampler.Rng.init(99);
    var rng2 = sampler.Rng.init(99);
    const logits = [_]f32{ 5.0, 4.0, 1.0, -2.0 };

    var seen = std.AutoHashMap(u32, u32).init(a);
    defer seen.deinit();
    try seen.put(0, 2);

    // Finite repetition_penalty=2.0 lowers seen token 0 from 5.0 -> 2.5, so token 1 (4.0) wins greedily.
    try std.testing.expectEqual(@as(u32, 1), try sampler.sampleF32(a, &logits, .{ .temperature = 0.0, .repetition_penalty = 2.0 }, &rng1, &seen));

    // NaN min_p is ignored while finite temperature/top_p still builds normalized finite probabilities.
    var d_clean = try sampler.SparseDist.build(a, &logits, 0, 5.0, .{ .temperature = 0.8, .top_p = 0.9 });
    defer d_clean.deinit(a);
    var d_nan_minp = try sampler.SparseDist.build(a, &logits, 0, 5.0, .{ .temperature = 0.8, .top_p = 0.9, .min_p = std.math.nan(f32) });
    defer d_nan_minp.deinit(a);
    try std.testing.expectEqual(d_clean.cands.items.len, d_nan_minp.cands.items.len);
    for (d_clean.cands.items, d_nan_minp.cands.items) |want, got| {
        try std.testing.expectEqual(want.id, got.id);
        try std.testing.expectEqual(@as(u32, @bitCast(want.prob)), @as(u32, @bitCast(got.prob)));
    }
    try std.testing.expectEqual(d_clean.sample(&rng1), d_nan_minp.sample(&rng2));
}
