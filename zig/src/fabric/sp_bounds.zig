// Wide integer checks for SP payloads and windows before narrowing to native byte offsets.
const std = @import("std");
fn aligned(n: u128, a: u128) u128 {
    return (n + a - 1) / a * a;
}
pub fn capacity(p: anytype) !void {
    const world: u128 = p.world;
    const rows: u128 = p.rows;
    const shard: u128 = p.max_shard_rows;
    const hidden: u128 = p.hidden;
    const rb = aligned(hidden * 2, 16);
    const cb = aligned(@as(u128, p.compressed_dim) * 2, 16);
    const group: u128 = p.col_group_width;
    const slot = aligned(@max(@max(shard * @max(rb, cb), shard * group * 4), shard * @max(@as(u128, p.top_k), 1) * rb), 64);
    const window = aligned(2 * world * (8 + slot), 16384);
    const native = std.math.maxInt(usize);
    if (window > native or slot > native or shard * group * (world * 4 + 2) > native or rows * hidden * 4 > native) return error.TooLarge;
    const ep = shard * @as(u128, p.top_k) * (world - 1) / world * (rb + hidden * 2);
    if (ep > std.math.maxInt(u64) or (world - 1) * rows * hidden * 4 > std.math.maxInt(u64)) return error.TooLarge;
}
pub fn overlap(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len else x - y < b.len;
}
pub fn separate(a: []const u8, b: []const u8) !void {
    if (overlap(a, b)) return error.InvalidPlan;
}
