// Checked geometry and byte spans for additive W4A8/W8A8 prefill operators.
const std = @import("std");
pub const Layout = struct {
    groups: u32,
    row_tiles: u32,
    col_tiles: u32,
    x_bytes: usize,
    xq_bytes: usize,
    stats_bytes: usize,
    w4_bytes: usize,
    w8_bytes: usize,
    y_bytes: usize,
    pub fn init(m: u32, n: u32, k: u32, stride: u32) !Layout {
        const limit = std.math.maxInt(i32);
        if (m == 0 or m > limit - 127 or n == 0 or n > limit or n % 32 != 0 or
            k == 0 or k > limit or k % 64 != 0 or stride < m or stride > limit) return error.BadW4A8Shape;
        const xq = try mul(m, k);
        const blocks = try mul(n / 32, k / 64);
        return .{ .groups = k / 64, .row_tiles = (m - 1) / 128 + 1, .col_tiles = n / 32, .x_bytes = try mul(xq, 2), .xq_bytes = xq, .stats_bytes = try mul(try mul(k / 64, stride), 4), .w4_bytes = try mul(blocks, 1152), .w8_bytes = try mul(blocks, 2176), .y_bytes = try mul(try mul(m, n), 2) };
    }
};
pub fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b);
}
pub fn span(off: usize, len: usize, need: usize, alignment: usize) !void {
    if (alignment == 0 or off % alignment != 0) return error.BadProjectionAlignment;
    if (off > len or need > len - off) return error.ProjectionSpan;
}
pub fn overlap(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len else x - y < b.len;
}
pub fn packShape(n: usize, k: usize, block: usize) !struct { codes: usize, metadata: usize, bytes: usize } {
    if ((block != 1152 and block != 2176) or n == 0 or n % 32 != 0 or k == 0 or k % 64 != 0) return error.BadW4A8Shape;
    const nk = try mul(n, k);
    const metadata = try mul(n, k / 64);
    return .{ .codes = if (block == 1152) nk / 2 else nk, .metadata = metadata, .bytes = try mul(try mul(n / 32, k / 64), block) };
}
