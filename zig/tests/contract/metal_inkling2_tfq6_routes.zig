//! TFQ6 GU contract envelope: production's prompt widths and clustered picks filling 15, 16 and 17-row tiles.
const std = @import("std");
pub const experts = 128;
pub const topk = 8;
pub const tile_rows = 16;
/// Production's row capacity and opt-in wide prompt chunk (`metal/state.zig` max_rows, `metal/prefill_rows.zig`).
pub const max_rows = 1024;
pub const Geometry = struct { rows: usize, n: usize, k: usize };
pub const served = [_]Geometry{
    .{ .rows = 1, .n = 128, .k = 256 },
    .{ .rows = 15, .n = 128, .k = 256 },
    .{ .rows = 16, .n = 256, .k = 256 },
    .{ .rows = 17, .n = 128, .k = 256 },
    .{ .rows = 64, .n = 128, .k = 256 },
    .{ .rows = 1, .n = 1152, .k = 2304 },
    .{ .rows = 256, .n = 1152, .k = 2304 },
    .{ .rows = max_rows, .n = 1152, .k = 2304 },
};
/// Rows each top-k slot sends to one expert of its own 16 before the next; the band's last expert takes the rest.
pub const runs = [topk]usize{ 15, 16, 17, 1, 7, 31, 32, 33 };
const band = experts / topk;

/// Row-major picks: each row's eight experts are distinct and valid; slot runs make 15/16/17-row buckets and tails.
pub fn route(picks: []i32) void {
    for (picks, 0..) |*e, i| {
        const slot = i % topk;
        e.* = @intCast(slot * band + @min(i / topk / runs[slot], band - 1));
    }
}

/// Rows per expert, as the bucket kernel counts them.
pub fn buckets(picks: []const i32) [experts]u32 {
    var count: [experts]u32 = @splat(0);
    for (picks) |e| count[@intCast(e)] += 1;
    return count;
}

const testing = std.testing;
fn has(count: []const u32, want: u32) bool {
    return std.mem.indexOfScalar(u32, count, want) != null;
}

test "TFQ6 contract envelope reaches production's 256 and 1024 prompt rows at release geometry" {
    const prefill = @import("../../src/families/inkling2/metal/prefill_rows.zig");
    const state = @embedFile("../../src/families/inkling2/metal/state.zig");
    try testing.expect(std.mem.indexOf(u8, state, "pub const max_rows = 1024;") != null);
    try testing.expect(std.mem.indexOf(u8, state, "pub const hidden = 2304;") != null);
    try testing.expectEqual(@as(usize, prefill.wide_rows), max_rows);
    var widest: usize = 0;
    for ([_]usize{ prefill.default_rows, prefill.wide_rows }) |rows| {
        var found = false;
        for (served) |s| found = found or std.meta.eql(s, Geometry{ .rows = rows, .n = 1152, .k = 2304 });
        try testing.expect(found);
    }
    for (served) |s| widest = @max(widest, s.rows);
    try testing.expectEqual(@as(usize, max_rows), widest);
}

test "TFQ6 clustered picks fill 15, 16 and 17-row expert tiles with tails at every served width" {
    const routed = @import("../../src/families/inkling2/tfp6_shards.zig").routedTiles;
    var picks: [max_rows * topk]i32 = undefined;
    for (served) |s| {
        const p = picks[0 .. s.rows * topk];
        route(p);
        for (0..s.rows) |row| {
            const mine = p[row * topk ..][0..topk];
            for (mine, 0..) |e, j| {
                try testing.expect(e >= 0 and e < experts);
                for (mine[0..j]) |f| try testing.expect(e != f);
            }
        }
        const count = buckets(p);
        var total: usize = 0;
        var tiles: usize = 0;
        var full = false;
        var tail = false;
        for (count) |c| {
            total += c;
            tiles += (c + tile_rows - 1) / tile_rows;
            full = full or c >= tile_rows;
            tail = tail or (c > tile_rows and c % tile_rows != 0);
        }
        try testing.expectEqual(s.rows * topk, total);
        try testing.expect(tiles <= routed(s.rows, .{ .experts = experts, .hidden = @intCast(s.k), .inter = @intCast(s.n), .topk = topk }));
        if (s.rows >= 15) try testing.expect(has(&count, @min(s.rows, 15)));
        if (s.rows >= 16) try testing.expect(has(&count, 16) and full);
        if (s.rows >= 17) try testing.expect(has(&count, 17) and tail);
        if (s.rows >= 256) for ([_]u32{ 1, 7, 15 }) |part| {
            var seen = false;
            for (count) |c| seen = seen or (c > tile_rows and c % tile_rows == part);
            try testing.expect(seen);
        };
    }
}

test "TFQ6 16th-row control edits only the GU launch's row loop" {
    const source = @import("kernel_sources").inkling2_tfq6;
    const controls = @import("metal_inkling2_tfq6_controls.zig");
    const text = try controls.text(testing.allocator, .row_tile);
    defer testing.allocator.free(text);
    const launch = std.mem.indexOf(u8, source, "kernel void tf_ink2_tfq6_gu_softcap_a8(").?;
    const at = std.mem.indexOfDiff(u8, source, text).?;
    try testing.expect(at > launch);
    try testing.expect(std.mem.indexOf(u8, text[launch..], "rl < min(tl.nb, 15u)") != null);
}
