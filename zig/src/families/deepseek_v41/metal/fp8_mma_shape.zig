// FP8 prompt projection spans, signed tensor extents and the legacy group-tree capacity.
const std = @import("std");
pub const max_k: u32 = 65536;
pub const tree_levels = 12;
pub const Layout = struct {
    x: usize,
    w: usize,
    s: usize,
    y: usize,
    gx: u32,
    gy: u32,
    pub fn init(k: u32, n: u32, rows: u32, bf16: bool, units: bool) !Layout {
        if (rows == 0 or rows > std.math.maxInt(i32) - 63 or k == 0 or k > max_k or k % 32 != 0 or
            n == 0 or n > std.math.maxInt(i32) or n % 32 != 0) return error.BadFp8Shape;
        const tile: u32 = if (units) 64 else 32;
        const gx = (n - 1) / tile + 1;
        const gy = (rows - 1) / tile + 1;
        if (@as(u64, gx) * gy > std.math.maxInt(u32)) return error.BadFp8Shape;
        return .{ .x = try mul(try mul(rows, k), 2), .w = try mul(n, k), .s = try mul(n / 32, k / 32), .y = try mul(try mul(rows, n), if (bf16) @as(usize, 2) else 4), .gx = gx, .gy = gy };
    }
};
fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b);
}
pub fn span(off: usize, len: usize, need: usize, alignment: usize) !void {
    if (alignment == 0 or off % alignment != 0) return error.BadFp8Alignment;
    if (off > len or need > len - off) return error.BadFp8Span;
}
pub fn qualified(text: []const u8) bool {
    return std.mem.indexOf(u8, text, "#define TF_DSV41_NAX_QUALIFIED 1") != null and
        std.mem.indexOf(u8, text, "#define TF_SIMD_FRAGS") == null;
}
