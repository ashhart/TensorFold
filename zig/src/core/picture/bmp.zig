//! BMP to RGB: uncompressed 24- and 32-bit BI_RGB rows, bottom-up or top-down.
const std = @import("std");
const Allocator = std.mem.Allocator;
const picture = @import("picture.zig");

fn le16(b: []const u8, off: usize) !u16 {
    if (off + 2 > b.len) return error.Invalid;
    return @as(u16, b[off]) | (@as(u16, b[off + 1]) << 8);
}

fn le32(b: []const u8, off: usize) !u32 {
    if (off + 4 > b.len) return error.Invalid;
    return @as(u32, b[off]) | (@as(u32, b[off + 1]) << 8) | (@as(u32, b[off + 2]) << 16) | (@as(u32, b[off + 3]) << 24);
}

pub fn decodeWithLimits(a: Allocator, bytes: []const u8, limits: picture.Limits) picture.Error!picture.Samples {
    if (bytes.len < 54 or !std.mem.startsWith(u8, bytes, "BM")) return error.Invalid;
    const pixel_off = try le32(bytes, 10);
    const dib = try le32(bytes, 14);
    if (dib < 40) return error.Invalid;
    const w = try le32(bytes, 18);
    const raw_h = try le32(bytes, 22);
    const planes = try le16(bytes, 26);
    const bpp = try le16(bytes, 28);
    const compression = try le32(bytes, 30);
    if (planes != 1 or compression != 0) return error.Invalid;
    if (bpp != 24 and bpp != 32) return error.Invalid;
    if (w == 0 or raw_h == 0) return error.Invalid;
    const top_down = (raw_h & 0x80000000) != 0;
    const h: u32 = if (top_down) ~raw_h +% 1 else raw_h;
    try limits.fits(w, h);
    const row = ((@as(usize, w) * bpp + 31) / 32) * 4;
    const need = std.math.mul(usize, row, h) catch return error.Invalid;
    if (pixel_off > bytes.len or need > bytes.len - pixel_off) return error.Invalid;
    const out = try a.alloc(u8, @as(usize, w) * h * 3);
    const bypp: usize = bpp / 8;
    for (0..h) |y| {
        const sy = if (top_down) y else h - 1 - y;
        const src = bytes[pixel_off + sy * row ..][0..row];
        for (0..w) |x| {
            const p = src[x * bypp ..][0..bypp];
            const o = (y * w + x) * 3;
            out[o + 0] = p[2];
            out[o + 1] = p[1];
            out[o + 2] = p[0];
        }
    }
    return .{ .width = w, .height = h, .channels = 3, .data = out, .orientation = 1 };
}
