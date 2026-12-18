//! Baseline TIFF to RGB: uncompressed strips, 8-bit grayscale/RGB/RGBA.
const std = @import("std");
const Allocator = std.mem.Allocator;
const picture = @import("picture.zig");

const Entry = struct { tag: u16, typ: u16, count: u32, field: usize };

fn rd16(b: []const u8, off: usize, little: bool) !u16 {
    if (off + 2 > b.len) return error.Invalid;
    return if (little) @as(u16, b[off]) | (@as(u16, b[off + 1]) << 8) else (@as(u16, b[off]) << 8) | b[off + 1];
}
fn rd32(b: []const u8, off: usize, little: bool) !u32 {
    if (off + 4 > b.len) return error.Invalid;
    if (little) return @as(u32, b[off]) | (@as(u32, b[off + 1]) << 8) | (@as(u32, b[off + 2]) << 16) | (@as(u32, b[off + 3]) << 24);
    return (@as(u32, b[off]) << 24) | (@as(u32, b[off + 1]) << 16) | (@as(u32, b[off + 2]) << 8) | b[off + 3];
}

fn valueAt(a: Allocator, b: []const u8, e: Entry, index: usize, little: bool) !u32 {
    const sz: usize = switch (e.typ) {
        3 => 2,
        4 => 4,
        else => return error.Invalid,
    };
    const total = sz * e.count;
    const base = if (total <= 4) e.field else try rd32(b, e.field, little);
    _ = a;
    return switch (e.typ) {
        3 => @as(u32, try rd16(b, base + index * 2, little)),
        4 => try rd32(b, base + index * 4, little),
        else => unreachable,
    };
}

pub fn decodeWithLimits(a: Allocator, bytes: []const u8, limits: picture.Limits) picture.Error!picture.Samples {
    if (bytes.len < 8) return error.Invalid;
    const little = if (std.mem.startsWith(u8, bytes, "II")) true else if (std.mem.startsWith(u8, bytes, "MM")) false else return error.Invalid;
    if (try rd16(bytes, 2, little) != 42) return error.Invalid;
    const ifd = try rd32(bytes, 4, little);
    if (ifd + 2 > bytes.len) return error.Invalid;
    const n = try rd16(bytes, ifd, little);
    if (ifd + 2 + @as(usize, n) * 12 > bytes.len) return error.Invalid;
    var entries: [96]Entry = undefined;
    const m = @min(@as(usize, n), entries.len);
    for (0..m) |i| {
        const p = ifd + 2 + i * 12;
        entries[i] = .{ .tag = try rd16(bytes, p, little), .typ = try rd16(bytes, p + 2, little), .count = try rd32(bytes, p + 4, little), .field = p + 8 };
    }
    var width: u32 = 0;
    var height: u32 = 0;
    var spp: u32 = 1;
    var compression: u32 = 1;
    var photo: u32 = 2;
    var planar: u32 = 1;
    var rows_per_strip: u32 = 0;
    for (entries[0..m]) |e| switch (e.tag) {
        256 => width = try valueAt(a, bytes, e, 0, little),
        257 => height = try valueAt(a, bytes, e, 0, little),
        277 => spp = try valueAt(a, bytes, e, 0, little),
        259 => compression = try valueAt(a, bytes, e, 0, little),
        262 => photo = try valueAt(a, bytes, e, 0, little),
        284 => planar = try valueAt(a, bytes, e, 0, little),
        278 => rows_per_strip = try valueAt(a, bytes, e, 0, little),
        else => {},
    };
    if (width == 0 or height == 0) return error.Invalid;
    try limits.fits(width, height);
    if (compression != 1 or planar != 1) return error.Invalid;
    if (spp != 1 and spp != 3 and spp != 4) return error.Invalid;
    // BitsPerSample: every sample must be 8-bit.
    if (findTag(entries[0..m], 258)) |e| {
        for (0..e.count) |i| {
            if (try valueAt(a, bytes, e, i, little) != 8) return error.Invalid;
        }
    }
    if (photo != 2 and !(photo <= 1 and spp == 1)) return error.Invalid;
    const offs_e = findTag(entries[0..m], 273) orelse return error.Invalid;
    const cnts_e = findTag(entries[0..m], 279) orelse return error.Invalid;
    const strips = @min(offs_e.count, cnts_e.count);
    if (strips == 0) return error.Invalid;
    const want = @as(usize, width) * height * spp;
    const raw = try a.alloc(u8, want);
    defer a.free(raw);
    var made: usize = 0;
    for (0..strips) |i| {
        const off = try valueAt(a, bytes, offs_e, i, little);
        const cnt = try valueAt(a, bytes, cnts_e, i, little);
        if (off > bytes.len or cnt > bytes.len - off) return error.Invalid;
        const take = @min(@as(usize, cnt), want - made);
        @memcpy(raw[made .. made + take], bytes[off .. off + take]);
        made += take;
        if (made == want) break;
    }
    if (made < want) return error.Invalid;
    const out = try a.alloc(u8, @as(usize, width) * height * 3);
    if (spp == 1) {
        for (0..@as(usize, width) * height) |p| {
            out[p * 3 + 0] = raw[p];
            out[p * 3 + 1] = raw[p];
            out[p * 3 + 2] = raw[p];
        }
    } else {
        for (0..@as(usize, width) * height) |p| {
            out[p * 3 + 0] = raw[p * spp + 0];
            out[p * 3 + 1] = raw[p * spp + 1];
            out[p * 3 + 2] = raw[p * spp + 2];
        }
    }
    return .{ .width = width, .height = height, .channels = 3, .data = out, .orientation = 1 };
}

fn findTag(entries: []const Entry, tag: u16) ?Entry {
    for (entries) |e| if (e.tag == tag) return e;
    return null;
}
