//! Checks both Day-0 image transformers share: rotary axes that fill a head, bounded widths and latent grids.
const std = @import("std");

/// The widest hidden size the contract admits; larger widths are refused before any buffer is sized.
pub const max_hidden: u32 = 1 << 16;

/// The widest MLP inner width the contract admits; validators enforce this bound before grid sizing.
pub const max_mlp_width: u32 = 4 * max_hidden;

/// One latent row a 16 x 16 pixel patch: the image decoder's 8x reduction and the 2 x 2 pack.
pub const pixels_per_row: u32 = 16;

/// The widest latent patch side either parser admits; validators refuse wider ones before squaring them.
pub const max_patch: u32 = 8;

/// heads x head_dim, refused past max_hidden.
pub fn hidden(heads: u32, head_dim: u32) error{WidthTooLarge}!u32 {
    const h = std.math.mul(u32, heads, head_dim) catch return error.WidthTooLarge;
    return if (h > max_hidden) error.WidthTooLarge else h;
}

/// Rotary axes: each a positive even count of channels, together exactly one head.
pub fn rope(axes: []const u32, head_dim: u32) error{RopeMismatch}!void {
    var sum: u64 = 0;
    for (axes) |a| {
        if (a == 0 or a % 2 != 0) return error.RopeMismatch;
        sum += a;
    }
    if (axes.len == 0 or sum != head_dim) return error.RopeMismatch;
}

/// The MLP's inner width, hidden x ratio, which must be a whole number of channels within 4 x max_hidden.
pub fn mlp(width: u32, ratio: f64) error{MlpNotWhole}!u32 {
    const w = @as(f64, @floatFromInt(width)) * ratio;
    if (!std.math.isFinite(w) or w < 1 or w > @as(f64, @floatFromInt(max_mlp_width)) or @floor(w) != w) return error.MlpNotWhole;
    return @intFromFloat(w);
}

/// A patch side from 1 to max_patch whose square tiles `channels`, bounded before the square is taken.
pub fn patch(side: u32, channels: u32) error{ BadPatch, PatchMismatch }!void {
    if (side == 0 or side > max_patch) return error.BadPatch;
    if (channels % (side * side) != 0) return error.PatchMismatch;
}

pub const Grid = struct { rows: u32, columns: u32 };

/// The latent grid of a width x height image, refused when a `widest`-element row buffer would pass u32 offsets.
pub fn grid(width: usize, height: usize, widest: u32) error{ BadImageSize, ImageTooLarge }!Grid {
    if (width == 0 or height == 0 or width % pixels_per_row != 0 or height % pixels_per_row != 0) return error.BadImageSize;
    const rows = height / pixels_per_row;
    const columns = width / pixels_per_row;
    const count = std.math.mul(usize, rows, columns) catch return error.ImageTooLarge;
    if (widest == 0 or rows > std.math.maxInt(u32) or columns > std.math.maxInt(u32) or count > std.math.maxInt(u32) / widest)
        return error.ImageTooLarge;
    return .{ .rows = @intCast(rows), .columns = @intCast(columns) };
}

test "Day-0 image geometry: widths, rotary axes and MLP ratios" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 4096), try hidden(32, 128));
    try t.expectEqual(max_hidden, try hidden(512, 128));
    try t.expectError(error.WidthTooLarge, hidden(513, 128));
    try t.expectError(error.WidthTooLarge, hidden(std.math.maxInt(u32), 2));
    try rope(&.{ 16, 56, 56 }, 128);
    try rope(&.{ 32, 32, 32, 32 }, 128);
    try t.expectError(error.RopeMismatch, rope(&.{ 16, 56, 54 }, 128));
    try t.expectError(error.RopeMismatch, rope(&.{ 17, 55, 56 }, 128));
    try t.expectError(error.RopeMismatch, rope(&.{ 0, 64, 64 }, 128));
    try t.expectError(error.RopeMismatch, rope(&.{}, 0));
    try t.expectEqual(@as(u32, 12288), try mlp(4096, 3));
    try t.expectEqual(@as(u32, 6144), try mlp(2048, 3.0));
    try t.expectError(error.MlpNotWhole, mlp(3, 0.5));
    try t.expectError(error.MlpNotWhole, mlp(max_hidden, 4.5));
    try t.expectError(error.MlpNotWhole, mlp(8, std.math.inf(f64)));
    try t.expectError(error.MlpNotWhole, mlp(8, std.math.nan(f64)));
}

test "Day-0 image geometry: latent grids refuse empty, unaligned and overflowing sizes" {
    const t = std.testing;
    const g = try grid(1344, 768, 12288);
    try t.expectEqual(@as(u32, 48), g.rows);
    try t.expectEqual(@as(u32, 84), g.columns);
    try t.expectEqual(Grid{ .rows = 1, .columns = 1 }, try grid(16, 16, 1));
    for ([_][2]usize{ .{ 0, 16 }, .{ 16, 0 }, .{ 1000, 768 }, .{ 768, 1000 }, .{ 15, 16 } }) |wh|
        try t.expectError(error.BadImageSize, grid(wh[0], wh[1], 12288));
    const huge: usize = std.math.maxInt(usize) - (@as(usize, pixels_per_row) - 1);
    try t.expectError(error.ImageTooLarge, grid(huge, huge, 1));
    try t.expectError(error.ImageTooLarge, grid(huge, pixels_per_row, 1));
    try t.expectError(error.ImageTooLarge, grid(16, 16, 0));
    // 65536 x 65536 pixels is 2^24 latent rows; at 256 elements a row that is 2^32 elements, one past u32 offsets
    try t.expectError(error.ImageTooLarge, grid(65536, 65536, 256));
    _ = try grid(65536, 65536, 255);
}
