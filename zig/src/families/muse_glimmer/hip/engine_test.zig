//! Host unit tests for Muse Glimmer HIP engine cache budget and scoped graph-cache capacity.
const std = @import("std");
const hip = @import("hip");
const engine = @import("engine.zig");

test "muse_glimmer hip: the prompt cache budget is finite and nonnegative" {
    try std.testing.expectEqual(@as(?usize, null), try engine.cacheAsked(null));
    try std.testing.expectEqual(@as(?usize, 0), try engine.cacheAsked(0));
    try std.testing.expectEqual(@as(?usize, 3 << 29), try engine.cacheAsked(1.5));
    for ([_]f64{ -1, std.math.nan(f64), std.math.inf(f64), 1 << 32 }) |g| try std.testing.expectError(error.BadCacheBudget, engine.cacheAsked(g));
}

test "muse_glimmer hip: graph cache capacity is 256 while shared default stays 64" {
    var def = hip.graph_cache.Cache(u32, void).init(std.testing.allocator);
    defer def.deinit();
    try std.testing.expectEqual(@as(usize, 64), def.max_entries);
    var mg = engine.initGraphs(std.testing.allocator);
    defer mg.deinit();
    try std.testing.expectEqual(@as(usize, 256), mg.max_entries);
}
