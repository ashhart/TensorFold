//! Stream tile columns per lane: widest that fills the card, or narrowest on RDNA3.5 at 1-2 rows (3-4 for 8-bit).

const std = @import("std");
const affine = @import("affine.zig");
const Generation = @import("../caps.zig").Generation;

comptime {
    // a column's start round, (col0 >> 3) % rounds, stays the same at every width only while each width divides 8
    for (affine.stream_cbs) |cb| std.debug.assert(@mod(8, cb) == 0);
}

fn cdiv(n: c_int, by: c_int) c_uint {
    return @intCast(@divTrunc(n + by - 1, by));
}

// Output columns a block of the `c`th width: its waves' lane groups times a lane's outputs.
fn perBlock(c: usize, lpc_log2: u5, halves: c_int) c_int {
    return affine.stream_waves * (@as(c_int, 32) >> lpc_log2) * @divExact(affine.stream_cbs[c], halves);
}

/// The row tile of `m` rows, an index into `stream_rows`: 1, 2, 4, then 8 rows a block.
pub fn rowTile(m: c_int) usize {
    return if (m == 1) 0 else if (m == 2) 1 else if (m <= 4) 2 else 3;
}

/// A launch's columns a lane, an index into `stream_cbs`, and its output columns a block.
pub const Tile = struct { at: usize, per_block: c_int };

/// The tile for `m` rows of `n` outputs over `items`; a `pair` lane's columns are the gate and up halves of outputs.
pub fn pick(generation: Generation, m: c_int, lpc_log2: u5, bits: c_int, n: c_int, items: c_int, pair: bool) Tile {
    const ri = rowTile(m);
    // RDNA3.5 keeps the narrowest tile at 1-2 rows, and at 3-4 rows for 8-bit where CB=4 drops to 8 waves/SIMD.
    const narrowest = generation == .rdna3_5 and (ri < 2 or (bits == 8 and m <= 4));
    const halves: c_int = if (pair) 2 else 1;
    // the narrowest when no width fits the lane's registers
    var tile: Tile = .{ .at = 0, .per_block = perBlock(0, lpc_log2, halves) };
    var c: usize = affine.stream_cbs.len;
    while (c > 0) {
        c -= 1;
        const cb = affine.stream_cbs[c];
        // within the registers the lane's code words take
        if (cb * affine.stream_rows[ri] > 16 or cb * bits > affine.stream_code_words) continue;
        tile = .{ .at = c, .per_block = perBlock(c, lpc_log2, halves) };
        const waves = @as(u64, cdiv(n, tile.per_block)) * affine.stream_waves * @as(u64, @intCast(items)) * cdiv(m, affine.stream_rows[ri]);
        if (!narrowest and waves >= affine.streams_wanted) break;
    }
    return tile;
}

/// A variant of the stream tile (stream_variant.zig): `items` folds no row past an item's count.
pub const Variant = enum { none, items };

/// Maximum K (32 lanes * 32 codes) covered in one wave round before extra rounds amortize the fold.
pub const single_round_k: c_int = 32 * 32;

/// gfx1151's single-round plain routed 4-bit plans holding 3 or 4 rows skip dead-row folds.
pub fn variant(generation: Generation, m: c_int, k: c_int, bits: c_int, routed: bool, plain: bool) Variant {
    if (generation != .rdna3_5 or rowTile(m) != 2 or m > 4 or k < 1 or k > single_round_k) return .none;
    return if (routed and plain and bits == 4) .items else .none;
}

test "the widest columns that fill the card, and RDNA3.5's narrowest at one and two rows" {
    // 4-bit, K = 2048 (32 lanes a column): 12352 and 248320 columns
    try std.testing.expectEqual(@as(usize, 1), pick(.rdna3, 1, 5, 4, 12352, 1, false).at);
    try std.testing.expectEqual(@as(usize, 2), pick(.rdna3, 1, 5, 4, 248320, 1, false).at);
    try std.testing.expectEqual(@as(usize, 2), pick(.rdna3, 2, 5, 4, 248320, 1, false).at);
    try std.testing.expectEqual(@as(usize, 0), pick(.rdna3_5, 1, 5, 4, 12352, 1, false).at);
    try std.testing.expectEqual(@as(usize, 0), pick(.rdna3_5, 1, 5, 4, 248320, 1, false).at);
    try std.testing.expectEqual(@as(usize, 0), pick(.rdna3_5, 2, 5, 4, 248320, 1, false).at);
}

test "three rows and more keep the widest that fills the card for 4-bit on every generation" {
    try std.testing.expectEqual(@as(usize, 1), pick(.rdna3, 4, 5, 4, 248320, 1, false).at);
    try std.testing.expectEqual(@as(usize, 1), pick(.rdna3_5, 4, 5, 4, 248320, 1, false).at);
    try std.testing.expectEqual(@as(usize, 1), pick(.rdna3_5, 3, 5, 4, 248320, 1, false).at);
}

test "RDNA3.5 8-bit keeps the narrowest tile through four rows; five rows and more take 8x2" {
    try std.testing.expectEqual(@as(usize, 0), pick(.rdna3_5, 3, 5, 8, 248320, 1, false).at);
    try std.testing.expectEqual(@as(usize, 0), pick(.rdna3_5, 4, 5, 8, 12288, 1, false).at);
    try std.testing.expectEqual(@as(usize, 0), pick(.rdna3_5, 4, 5, 8, 248320, 1, false).at);
    try std.testing.expectEqual(@as(usize, 0), pick(.rdna3_5, 5, 5, 8, 248320, 1, false).at);
    try std.testing.expectEqual(@as(usize, 1), pick(.rdna3, 4, 5, 8, 248320, 1, false).at);
}

test "a routed pair counts its gate and up as one column, over every item" {
    // 512 gate and up pairs over 40 items fill the card at 8 columns a lane, 4 outputs a wave
    try std.testing.expectEqual(Tile{ .at = 2, .per_block = 16 }, pick(.rdna3, 1, 5, 4, 512, 40, true));
    try std.testing.expectEqual(Tile{ .at = 0, .per_block = 4 }, pick(.rdna3_5, 1, 5, 4, 512, 40, true));
}

test "a width no column count fits falls back to the narrowest tile and its block width" {
    try std.testing.expectEqual(Tile{ .at = 0, .per_block = 8 }, pick(.rdna3, 1, 5, 32, 12352, 1, false));
    try std.testing.expectEqual(Tile{ .at = 0, .per_block = 4 }, pick(.rdna3_5, 1, 5, 32, 512, 9, true));
}

test "the row tile takes 1, 2, 4, then 8 rows a block" {
    try std.testing.expectEqual(@as(usize, 0), rowTile(1));
    try std.testing.expectEqual(@as(usize, 1), rowTile(2));
    try std.testing.expectEqual(@as(usize, 2), rowTile(3));
    try std.testing.expectEqual(@as(usize, 2), rowTile(4));
    try std.testing.expectEqual(@as(usize, 3), rowTile(5));
    try std.testing.expectEqual(@as(usize, 3), rowTile(16));
}

test "only RDNA3.5's single-round plain routed 4-bit plans of 3 or 4 rows take item_rows; the rest keep it off" {
    const Caps = @import("../caps.zig").Caps;
    for ([_][]const u8{ "gfx1030", "gfx1100", "gfx1101", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201" }) |name| {
        const g = Caps.of(name).?.generation;
        for (affine.bit_widths) |bits| for ([_]c_int{ 512, 640, 1024, 1056, 1856, 2048, 2688 }) |k| {
            for (1..65) |rows| for ([_]bool{ false, true }) |routed| for ([_]bool{ false, true }) |plain| {
                const m: c_int = @intCast(rows);
                const want: Variant = if (g == .rdna3_5 and bits == 4 and routed and plain and (m == 3 or m == 4) and k <= single_round_k)
                    .items
                else
                    .none;
                try std.testing.expectEqual(want, variant(g, m, k, bits, routed, plain));
            };
        };
    }
}

test {
    _ = @import("stream_variant.zig");
}
