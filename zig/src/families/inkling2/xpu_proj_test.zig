//! Inkling 2's fused projection tiles without a GPU: the joined weight's rows, tiles and slices.
const std = @import("std");
const p = @import("xpu_proj.zig");
const t = std.testing;

test "inkling2 xpu proj: a global layer joins eight projections in 8,672 rows, a sliding one six in 8,608" {
    var buf: [8]p.Seg = undefined;
    const global = p.attention(24, 8, true, &buf);
    try t.expectEqual(@as(usize, 8), global.len);
    try t.expectEqual(@as(usize, 8672), p.rows(global)); // 3,072 + 384 + 3,072 + 24 + 1,024 + 32 + 1,024 + 32, each up to 16
    var tiles: [8672 / 16]p.Tile = undefined;
    try p.tiles(global, &tiles);
    try t.expectEqual(p.Tile{ .xi = 0, .oc = 8576, .ld = 24, .jl = 16 }, tiles[(3072 + 384 + 3072) / 16 + 1]);
    try t.expectEqual(p.Tile{ .xi = 1, .oc = 3072, .ld = 1024, .jl = 0 }, tiles[(3072 + 384 + 3072 + 32) / 16]);
    try t.expectEqual(p.Tile{ .xi = 2, .oc = 8632, .ld = 32, .jl = 16 }, tiles[tiles.len - 1]);
    const sliding = p.attention(24, 8, false, &buf);
    try t.expectEqual(@as(usize, 6), sliding.len);
    try t.expectEqual(@as(usize, 8608), p.rows(sliding));
    try t.expectEqual(@as(u32, 2), sliding[5].xi); // the value, no taps
}

test "inkling2 xpu proj: each segment starts on a 16-row tile and its slice ends where the next begins" {
    var buf: [8]p.Seg = undefined;
    const g = p.attention(24, 8, true, &buf);
    var off: [8]u32 = undefined;
    p.offsets(g, &off);
    try t.expectEqualSlices(u32, &.{ 0, 3072, 3456, 6528, 6560, 7584, 7616, 8640 }, &off);
    // the slices q | k | v | rel | gate | sink | dyn k | dyn v tile a row of 8,664 columns exactly
    var cols: u32 = 0;
    for ([_]u32{ 0, 4, 6, 1, 2, 3, 5, 7 }) |i| {
        try t.expectEqual(cols, g[i].oc);
        cols += g[i].j;
    }
    try t.expectEqual(@as(u32, 8664), cols);
}

test "inkling2 xpu proj: the output and head weights are uniform tiles and a wrong count is refused" {
    var o: [144]p.Tile = undefined;
    try p.uniform(2304, &o);
    try t.expectEqual(p.Tile{ .xi = 0, .oc = 0, .ld = 2304, .jl = 2288 }, o[143]);
    var short: [143]p.Tile = undefined;
    try t.expectError(error.Inkling2Tiles, p.uniform(2304, &short));
    var odd: [1]p.Tile = undefined;
    try t.expectError(error.Inkling2Tiles, p.uniform(8, &odd));
    var buf: [8]p.Seg = undefined;
    try t.expectError(error.Inkling2Tiles, p.tiles(p.attention(24, 8, false, &buf), &short));
}

test "inkling2 xpu proj: a width or an output column past what ink2_proj_p addresses is refused" {
    const wide = try t.allocator.alloc(p.Tile, p.max_ld / 16);
    defer t.allocator.free(wide);
    try t.expectError(error.Inkling2Tiles, p.uniform(p.max_ld, wide));
    try p.uniform(p.max_ld - 16, wide[1..]);
    var one: [1]p.Tile = undefined;
    try t.expectError(error.Inkling2Tiles, p.tiles(&.{.{ .xi = 0, .j = 16, .oc = p.max_oc }}, &one));
    try p.tiles(&.{.{ .xi = 0, .j = 16, .oc = p.max_oc - 1 }}, &one);
}
