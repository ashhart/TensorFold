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
    const pixels = bytes[pixel_off..][0..need];
    if (bpp == 24) {
        convertRows(3, pixels, out, w, h, row, top_down);
    } else {
        convertRows(4, pixels, out, w, h, row, top_down);
    }
    return .{ .width = w, .height = h, .channels = 3, .data = out, .orientation = 1 };
}

fn convertRows(comptime stride: usize, pixels: []const u8, out: []u8, w: usize, h: usize, row: usize, top_down: bool) void {
    const rgb_row = w * 3;
    for (0..h) |y| {
        const sy = if (top_down) y else h - 1 - y;
        const src = pixels[sy * row ..][0 .. w * stride];
        const dst = out[y * rgb_row ..][0..rgb_row];
        var x: usize = 0;
        // Each 16-byte store writes 12 RGB bytes; the next store or scalar tail replaces the extra four.
        while (x + 10 <= w) : (x += 8) {
            const block = src[x * stride ..][0 .. 8 * stride];
            const lo: @Vector(16, u8) = block[0..16].*;
            const hi: @Vector(16, u8) = block[block.len - 16 ..][0..16].*;
            dst[x * 3 ..][0..16].* = rgb4(stride, 0, lo);
            dst[x * 3 + 12 ..][0..16].* = rgb4(stride, 16 - 4 * stride, hi);
        }
        while (x < w) : (x += 1) {
            const p = src[x * stride ..][0..stride];
            dst[x * 3 ..][0..3].* = .{ p[2], p[1], p[0] };
        }
    }
}

fn rgb4(comptime stride: usize, comptime start: i32, v: @Vector(16, u8)) [16]u8 {
    const s: i32 = stride;
    return @shuffle(u8, v, undefined, @Vector(16, i32){
        start + 2,         start + 1,         start,
        start + s + 2,     start + s + 1,     start + s,
        start + 2 * s + 2, start + 2 * s + 1, start + 2 * s,
        start + 3 * s + 2, start + 3 * s + 1, start + 3 * s,
        0,                 0,                 0,
        0,
    });
}

test "BMP row conversion preserves order, padding and channel bytes across block boundaries" {
    const a = std.testing.allocator;
    const h = 3;
    for ([_]usize{ 1, 7, 8, 9, 10, 11, 17, 18, 19 }) |w| {
        for ([_]usize{ 3, 4 }) |stride| {
            for ([_]bool{ false, true }) |top_down| {
                const row = std.mem.alignForward(usize, w * stride, 4);
                var buf: [55 + 19 * 4 * h]u8 = @splat(0);
                const bytes = buf[0 .. 55 + row * h];
                bytes[0..2].* = "BM".*;
                std.mem.writeInt(u32, bytes[10..14], 55, .little);
                std.mem.writeInt(u32, bytes[14..18], 40, .little);
                std.mem.writeInt(u32, bytes[18..22], @intCast(w), .little);
                std.mem.writeInt(i32, bytes[22..26], if (top_down) -h else h, .little);
                std.mem.writeInt(u16, bytes[26..28], 1, .little);
                std.mem.writeInt(u16, bytes[28..30], @intCast(8 * stride), .little);
                @memset(bytes[55..], 0xff);
                for (0..h) |y| for (0..w) |x| {
                    const sy = if (top_down) y else h - 1 - y;
                    bytes[55 + sy * row + x * stride ..][0..3].* = .{ @intCast(5 * x), @intCast(40 * y), @intCast(x + 17 * y) };
                };
                const decoded = try decodeWithLimits(a, bytes, .{});
                defer a.free(decoded.data);
                try std.testing.expectEqual(w, decoded.width);
                try std.testing.expectEqual(h, decoded.height);
                try std.testing.expectEqual(3, decoded.channels);
                try std.testing.expectEqual(1, decoded.orientation);
                for (0..h) |y| for (0..w) |x| {
                    try std.testing.expectEqual([3]u8{ @intCast(x + 17 * y), @intCast(40 * y), @intCast(5 * x) }, decoded.data[(y * w + x) * 3 ..][0..3].*);
                };
                try std.testing.expectError(error.Invalid, decodeWithLimits(a, bytes[0 .. bytes.len - 1], .{}));
            }
        }
    }
}
