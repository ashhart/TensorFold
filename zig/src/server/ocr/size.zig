//! An image's pixel size from its header alone: PNG IHDR, JPEG frame, WebP VP8X/VP8/VP8L, GIF, BMP, and TIFF IFD.
const std = @import("std");
const pdf = @import("../pdf.zig");

/// The width and height the header names, or null when it names none (or a zero side).
pub fn of(bytes: []const u8) ?[2]u32 {
    const wh = png(bytes) orelse pdf.jpegSize(bytes) orelse webp(bytes) orelse gif(bytes) orelse bmp(bytes) orelse tiff(bytes) orelse return null;
    return if (wh[0] > 0 and wh[1] > 0) wh else null;
}

fn png(b: []const u8) ?[2]u32 {
    if (b.len < 24 or !std.mem.startsWith(u8, b, "\x89PNG\r\n\x1a\n") or !std.mem.eql(u8, b[12..16], "IHDR")) return null;
    return .{ std.mem.readInt(u32, b[16..20], .big), std.mem.readInt(u32, b[20..24], .big) };
}

fn webp(b: []const u8) ?[2]u32 {
    if (b.len < 30 or !std.mem.eql(u8, b[0..4], "RIFF") or !std.mem.eql(u8, b[8..12], "WEBP")) return null;
    const chunk = b[12..16];
    if (std.mem.eql(u8, chunk, "VP8X")) // canvas width and height less one, 24-bit little-endian
        return .{ 1 + @as(u32, std.mem.readInt(u24, b[24..27], .little)), 1 + @as(u32, std.mem.readInt(u24, b[27..30], .little)) };
    if (std.mem.eql(u8, chunk, "VP8 ")) { // a key frame: 3-byte tag, start code 9d 01 2a, then 14-bit sides
        if (!std.mem.eql(u8, b[23..26], "\x9d\x01\x2a")) return null;
        return .{ std.mem.readInt(u16, b[26..28], .little) & 0x3fff, std.mem.readInt(u16, b[28..30], .little) & 0x3fff };
    }
    if (std.mem.eql(u8, chunk, "VP8L")) { // signature 0x2f, then 14-bit sides less one
        if (b[20] != 0x2f) return null;
        const bits = std.mem.readInt(u32, b[21..25], .little);
        return .{ (bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1 };
    }
    return null;
}

fn gif(b: []const u8) ?[2]u32 {
    if (b.len < 13) return null;
    if (!std.mem.startsWith(u8, b, "GIF87a") and !std.mem.startsWith(u8, b, "GIF89a")) return null;
    return .{ std.mem.readInt(u16, b[6..8], .little), std.mem.readInt(u16, b[8..10], .little) };
}

fn bmp(b: []const u8) ?[2]u32 {
    if (b.len < 26 or !std.mem.startsWith(u8, b, "BM")) return null;
    const dib = std.mem.readInt(u32, b[14..18], .little);
    if (dib == 12) return .{ std.mem.readInt(u16, b[18..20], .little), std.mem.readInt(u16, b[20..22], .little) };
    if (dib < 40) return null;
    const w = std.mem.readInt(u32, b[18..22], .little);
    const raw_h = std.mem.readInt(u32, b[22..26], .little);
    const h: u32 = if ((raw_h & 0x80000000) != 0) ~raw_h +% 1 else raw_h;
    return .{ w, h };
}

fn tiffValue(b: []const u8, typ: u16, count: u32, field: usize, endian: std.builtin.Endian) ?u32 {
    if (count == 0) return null;
    const sz: usize = switch (typ) {
        3 => 2,
        4 => 4,
        else => return null,
    };
    const total = std.math.mul(usize, sz, count) catch return null;
    const pos: usize = if (total <= 4) field else blk: {
        if (field > b.len or b.len - field < 4) return null;
        break :blk std.mem.readInt(u32, b[field..][0..4], endian);
    };
    if (pos > b.len or b.len - pos < sz) return null;
    return switch (typ) {
        3 => std.mem.readInt(u16, b[pos..][0..2], endian),
        4 => std.mem.readInt(u32, b[pos..][0..4], endian),
        else => unreachable,
    };
}

fn tiff(b: []const u8) ?[2]u32 {
    if (b.len < 8) return null;
    const endian: std.builtin.Endian = if (std.mem.startsWith(u8, b, "II\x2a\x00"))
        .little
    else if (std.mem.startsWith(u8, b, "MM\x00\x2a"))
        .big
    else
        return null;
    const ifd: usize = std.mem.readInt(u32, b[4..8], endian);
    if (ifd > b.len or b.len - ifd < 2) return null;
    const n = std.mem.readInt(u16, b[ifd..][0..2], endian);
    const dir_bytes = std.math.mul(usize, n, 12) catch return null;
    if (b.len - ifd - 2 < dir_bytes) return null;
    var width: u32 = 0;
    var height: u32 = 0;
    for (0..n) |i| {
        const p = ifd + 2 + i * 12;
        const tag = std.mem.readInt(u16, b[p..][0..2], endian);
        const typ = std.mem.readInt(u16, b[p + 2 ..][0..2], endian);
        const count = std.mem.readInt(u32, b[p + 4 ..][0..4], endian);
        if (tag == 256) {
            width = tiffValue(b, typ, count, p + 8, endian) orelse return null;
        } else if (tag == 257) {
            height = tiffValue(b, typ, count, p + 8, endian) orelse return null;
        }
    }
    return .{ width, height };
}
