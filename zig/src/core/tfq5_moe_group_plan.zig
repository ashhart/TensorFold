//! Host model of tf_tfq5_moe_group_plan: routed pairs bucketed by expert into items of at most 8 pairs.
const std = @import("std");

/// Pairs one item holds: the grouped kernels' TF5G_ROWS.
pub const rows_per_item: u32 = 8;
/// Pairs one plan holds: the planner's threadgroup table.
pub const max_pairs: u32 = 512;
/// Expert ids live in an item's top 16 bits; `experts` itself marks the item of invalid picks.
pub const max_experts: u32 = 65534;
/// Fewest rows for the grouped kernels: below 8, 256+ experts share under ~5% of reads, less than a dispatch.
pub const min_rows: u32 = 8;

pub const Item = struct { expert: u32, first: u32, len: u32 };

pub fn pack(it: Item) u32 {
    return (it.expert << 16) | (it.first << 4) | it.len;
}

pub fn unpack(word: u32) Item {
    return .{ .expert = word >> 16, .first = (word >> 4) & 0xFFF, .len = word & 15 };
}

/// Plan words: the item count, then one word an item at most, then the pairs' flat slots.
pub fn words(pairs: u32) usize {
    return 1 + 2 * @as(usize, pairs);
}

/// The tight bound on items for `pairs` pairs over `experts` experts and the invalid pseudo-expert.
pub fn maxItems(pairs: u32, experts: u32) u32 {
    const active = @min(experts + 1, pairs);
    return active + (pairs - active) / rows_per_item;
}

/// Whether a call takes the grouped kernels: min_rows or more, a plan that fits, the per-pair kernels' shapes.
pub fn takes(rows: u32, top_k: u32, experts: u32, dims: u32, inter: u32) bool {
    if (rows < min_rows or top_k == 0 or experts == 0 or experts > max_experts) return false;
    if (dims == 0 or inter == 0 or dims % 128 != 0 or inter % 128 != 0) return false;
    const pairs = std.math.mul(u32, rows, top_k) catch return false;
    return pairs <= max_pairs;
}

/// The planner's output for `picks` (row r's slot s at r * pick_stride + s) into `out`; returns the item count.
pub fn plan(picks: []const i32, rows: u32, top_k: u32, pick_stride: u32, experts: u32, out: []u32) u32 {
    const pairs = rows * top_k;
    std.debug.assert(pairs > 0 and pairs <= max_pairs and experts <= max_experts and out.len >= words(pairs));
    var ids: [max_pairs]u32 = undefined;
    for (0..pairs) |q| {
        const row = q / top_k;
        const e = picks[row * pick_stride + (q - row * top_k)];
        ids[q] = if (e < 0 or @as(u32, @intCast(e)) >= experts) experts else @intCast(e);
    }
    var n_items: u32 = 0;
    var at: u32 = 0;
    for (0..experts + 1) |e| {
        var cnt: u32 = 0;
        for (ids[0..pairs]) |id| cnt += @intFromBool(id == e);
        var t: u32 = 0;
        while (t * rows_per_item < cnt) : (t += 1) {
            const len = @min(rows_per_item, cnt - t * rows_per_item);
            out[1 + n_items] = pack(.{ .expert = @intCast(e), .first = at + t * rows_per_item, .len = len });
            n_items += 1;
        }
        for (ids[0..pairs], 0..) |id, q| if (id == e) {
            out[1 + pairs + at] = @intCast(q);
            at += 1;
        };
    }
    out[0] = n_items;
    return n_items;
}

test "TFQ5 group plan: items pack and unpack at their widest fields" {
    const it: Item = .{ .expert = max_experts, .first = max_pairs - 1, .len = rows_per_item };
    try std.testing.expectEqual(it, unpack(pack(it)));
    try std.testing.expectEqual(@as(u32, 4), maxItems(4, 384));
    try std.testing.expectEqual(@as(u32, 3), maxItems(17, 1));
}

test "TFQ5 group plan: one row, wide passes and odd shapes stay on the per-pair kernels" {
    try std.testing.expect(!takes(1, 8, 256, 2048, 512));
    try std.testing.expect(!takes(7, 8, 256, 2048, 512));
    try std.testing.expect(takes(8, 8, 256, 2048, 512));
    try std.testing.expect(takes(64, 8, 256, 2048, 512));
    try std.testing.expect(!takes(65, 8, 256, 2048, 512));
    try std.testing.expect(!takes(8, 8, 256, 2000, 512));
    try std.testing.expect(!takes(8, 8, max_experts + 1, 2048, 512));
    try std.testing.expect(!takes(std.math.maxInt(u32), 2, 256, 2048, 512));
}
