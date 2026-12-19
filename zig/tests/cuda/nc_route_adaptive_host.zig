//! Adaptive top-k fold (0x666c6f's L8): keep bounds, coverage rule and the pick-0/weight-0 remap.
const std = @import("std");
const t = std.testing;

extern fn tf_nc_route_adaptive_host(ids: [*]u32, w: [*]f32, topk: c_uint, min_keep: c_uint, cover: f32) c_uint;

const K = 10;

fn fold(ids: *[K]u32, w: *[K]f32, min_keep: u32, cover: f32) u32 {
    return @intCast(tf_nc_route_adaptive_host(ids, w, K, min_keep, cover));
}

test "adaptive top-k: the kept tail covers the share, folded slots ride pick 0 at weight 0" {
    // Tail weights below the cover share: 6 kept experts cover ~0.946 of the routed weight.
    var ids = [_]u32{ 7, 3, 9, 1, 0, 5, 2, 8, 4, 6 };
    var w = [_]f32{ 0.30, 0.20, 0.15, 0.10, 0.09, 0.07, 0.04, 0.03, 0.015, 0.005 };
    const keep = fold(&ids, &w, 6, 0.9);
    try t.expectEqual(@as(u32, 6), keep);
    try t.expectEqualSlices(u32, ids[0..4], &.{ 7, 3, 9, 1 });
    for (6..K) |k| {
        try t.expectEqual(ids[0], ids[k]);
        try t.expectEqual(@as(f32, 0), w[k]);
    }
}

test "adaptive top-k: a heavy tail keeps more than the floor" {
    var ids = [_]u32{ 7, 3, 9, 1, 0, 5, 2, 8, 4, 6 };
    var w = [_]f32{ 0.20, 0.15, 0.13, 0.12, 0.11, 0.10, 0.08, 0.06, 0.03, 0.02 };
    const keep = fold(&ids, &w, 6, 0.9);
    // after 7 kept: 0.89 covered; slot 7 (0.06) tips past 0.9 -> keep 8
    try t.expectEqual(@as(u32, 8), keep);
    for (8..K) |k| try t.expectEqual(@as(f32, 0), w[k]);
}

test "adaptive top-k: a flat route folds only the last slot" {
    // Ordered weights bound the last pick to a topk-th, so first topk-1 reach the share and the lightest slot folds.
    var ids = [_]u32{ 7, 3, 9, 1, 0, 5, 2, 8, 4, 6 };
    var w = [_]f32{ 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10 };
    const keep = fold(&ids, &w, 6, 0.9);
    try t.expectEqual(@as(u32, K - 1), keep);
    try t.expectEqual(ids[0], ids[K - 1]);
    try t.expectEqual(@as(f32, 0), w[K - 1]);
}

test "adaptive top-k: topk at or under the floor is a no-op" {
    var ids = [_]u32{ 7, 3, 9, 1, 0, 5, 2, 8, 4, 6 };
    const orig = ids;
    var w = [_]f32{ 0.30, 0.20, 0.15, 0.10, 0.09, 0.07, 0.04, 0.03, 0.015, 0.005 };
    const origw = w;
    try t.expectEqual(@as(u32, K), fold(&ids, &w, 10, 0.9));
    try t.expectEqualSlices(u32, &ids, &orig);
    try t.expectEqualSlices(f32, &w, &origw);
}
