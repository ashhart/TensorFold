//! Qwen3.5-VL pos_embed and RoPE tables: geometry the tables cannot hold refuses instead of indexing past them.
const std = @import("std");
const pos = @import("vision_positions.zig");
const VisionConfig = @import("vision_config.zig").VisionConfig;
const f32ToBf16 = @import("vision.zig").f32ToBf16;
const t = std.testing;

fn cfg(hidden: usize, heads: usize, num_pos: usize, merge: usize) VisionConfig {
    return .{ .kind = .qwen35_vl, .hidden_size = hidden, .num_heads = heads, .num_position_embeddings = num_pos, .spatial_merge_size = merge };
}

/// The bilinear pos_embed as published, kept scalar and independent of the module under test.
fn refPosEmbed(c: VisionConfig, table: []const f32, dst: []u16, grid_h: u32, grid_w: u32) void {
    const vh = c.hidden_size;
    const ms = c.spatial_merge_size;
    const side: usize = @intFromFloat(@round(@sqrt(@as(f64, @floatFromInt(c.num_position_embeddings)))));
    const side_f: f64 = @floatFromInt(side - 1);
    var p_idx: usize = 0;
    for (0..grid_h / ms) |bh| for (0..grid_w / ms) |bw| for (0..ms) |ih| for (0..ms) |iw| {
        const py = bh * ms + ih;
        const px = bw * ms + iw;
        const hy: f64 = if (grid_h > 1) (@as(f64, @floatFromInt(py)) * side_f) / @as(f64, @floatFromInt(grid_h - 1)) else 0.0;
        const wx: f64 = if (grid_w > 1) (@as(f64, @floatFromInt(px)) * side_f) / @as(f64, @floatFromInt(grid_w - 1)) else 0.0;
        const h0: usize = @intFromFloat(@floor(hy));
        const w0: usize = @intFromFloat(@floor(wx));
        const h1 = @min(h0 + 1, side - 1);
        const w1 = @min(w0 + 1, side - 1);
        const dh: f32 = @floatCast(hy - @as(f64, @floatFromInt(h0)));
        const dw: f32 = @floatCast(wx - @as(f64, @floatFromInt(w0)));
        for (0..vh) |d| {
            const v = (1.0 - dh) * (1.0 - dw) * table[(h0 * side + w0) * vh + d] + (1.0 - dh) * dw * table[(h0 * side + w1) * vh + d] +
                dh * (1.0 - dw) * table[(h1 * side + w0) * vh + d] + dh * dw * table[(h1 * side + w1) * vh + d];
            dst[p_idx * vh + d] = f32ToBf16(v);
        }
        p_idx += 1;
    };
}

fn fillTable(table: []f32) void {
    for (table, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i64, @intCast(i * 37 % 101)) - 50)) / 7.0;
}

test "vision positions: published-style geometry matches the scalar reference bit for bit" {
    const a = t.allocator;
    // 6x4 table (num_pos 36 is square: side 6) over 8 channels, merge 2, on square and non-square grids.
    const c = cfg(8, 2, 36, 2);
    const table = try a.alloc(f32, 36 * 8);
    defer a.free(table);
    fillTable(table);
    for ([_][2]u32{ .{ 4, 6 }, .{ 2, 2 }, .{ 8, 4 }, .{ 6, 10 } }) |g| {
        const n = @as(usize, g[0]) * g[1] * 8;
        const got = try a.alloc(u16, n);
        defer a.free(got);
        const want = try a.alloc(u16, n);
        defer a.free(want);
        try pos.qwenPosEmbed(c, table, got, g[0], g[1]);
        refPosEmbed(c, table, want, g[0], g[1]);
        try t.expectEqualSlices(u16, want, got);
    }
}

test "vision positions: RoPE tables hold head_dim 256 exactly and refuse 260" {
    const a = t.allocator;
    const grid = 4;
    for ([_]usize{ 256, 260, 512 }) |hd| {
        const c = cfg(hd * 2, 2, 36, 2);
        const half = hd / 2;
        const cos_t = try a.alloc(f32, grid * grid * half);
        defer a.free(cos_t);
        const sin_t = try a.alloc(f32, grid * grid * half);
        defer a.free(sin_t);
        if (hd > 4 * pos.max_rope_freqs) {
            try t.expectError(error.InvalidVisionGeometry, pos.qwenRopeTables(c, cos_t, sin_t, grid, grid));
            continue;
        }
        try pos.qwenRopeTables(c, cos_t, sin_t, grid, grid);
        // Patch 5 sits at row 0, column 3 of merge block (0, 1): angle 3 * inv_freq for the column half.
        const q = hd / 4;
        for (0..q) |i| {
            const inv = 1.0 / std.math.pow(f64, 10000.0, (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(half)));
            try t.expectEqual(@as(f32, @floatCast(@cos(0.0 * inv))), cos_t[5 * half + i]);
            try t.expectEqual(@as(f32, @floatCast(@sin(3.0 * inv))), sin_t[5 * half + q + i]);
        }
    }
}

test "vision positions: a pos_embed table shorter than num_position_embeddings refuses" {
    const a = t.allocator;
    const c = cfg(8, 2, 36, 2);
    const table = try a.alloc(f32, 35 * 8);
    defer a.free(table);
    fillTable(table);
    var dst: [4 * 4 * 8]u16 = undefined;
    try t.expectError(error.InvalidVisionGeometry, pos.qwenPosEmbed(c, table, &dst, 4, 4));
    // num_pos 30 rounds to side 5: a 25-row table is all the walk reads, so it is enough.
    try pos.qwenPosEmbed(cfg(8, 2, 30, 2), table[0 .. 25 * 8], &dst, 4, 4);
    // num_pos 33 rounds up to side 6, past a 33-row table.
    try t.expectError(error.InvalidVisionGeometry, pos.qwenPosEmbed(cfg(8, 2, 33, 2), table[0 .. 33 * 8], &dst, 4, 4));
}

test "vision positions: zero positions, zero merge, zero heads and short outputs refuse" {
    var table: [16 * 8]f32 = @splat(1.0);
    var dst: [4 * 4 * 8]u16 = undefined;
    var cos_t: [4 * 4 * 2]f32 = undefined;
    var sin_t: [4 * 4 * 2]f32 = undefined;
    try t.expectError(error.InvalidVisionGeometry, pos.qwenPosEmbed(cfg(8, 2, 0, 2), &table, &dst, 4, 4));
    try t.expectError(error.InvalidVisionGeometry, pos.qwenPosEmbed(cfg(8, 2, 16, 0), &table, &dst, 4, 4));
    try t.expectError(error.InvalidVisionGeometry, pos.qwenPosEmbed(cfg(8, 2, 16, 2), &table, dst[1..], 4, 4));
    try t.expectError(error.InvalidVisionGeometry, pos.qwenRopeTables(cfg(8, 2, 16, 0), &cos_t, &sin_t, 4, 4));
    try t.expectError(error.InvalidVisionGeometry, pos.qwenRopeTables(cfg(8, 0, 16, 2), &cos_t, &sin_t, 4, 4));
    try t.expectError(error.InvalidVisionGeometry, pos.qwenRopeTables(cfg(8, 2, 16, 2), &cos_t, sin_t[1..], 4, 4));
    try t.expectError(error.InvalidVisionGeometry, pos.qwenPosEmbed(cfg(8, 2, 16, 2), &table, &dst, 0xffff_ffff, 0xffff_ffff));
    try pos.qwenPosEmbed(cfg(8, 2, 16, 2), &table, &dst, 4, 4);
    try pos.qwenRopeTables(cfg(8, 2, 16, 2), &cos_t, &sin_t, 4, 4);
}
