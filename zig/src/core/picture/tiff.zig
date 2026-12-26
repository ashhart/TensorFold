//! Baseline TIFF to RGB/RGBA: uncompressed strips, 8-bit grayscale/RGB/RGBA, EXIF orientation.
const std = @import("std");
const Allocator = std.mem.Allocator;
const picture = @import("picture.zig");

const Entry = struct { tag: u16, typ: u16, count: u32, field: usize };

fn rd16(b: []const u8, off: usize, little: bool) !u16 {
    if (off > b.len or b.len - off < 2) return error.Invalid;
    return if (little) @as(u16, b[off]) | (@as(u16, b[off + 1]) << 8) else (@as(u16, b[off]) << 8) | b[off + 1];
}
fn rd32(b: []const u8, off: usize, little: bool) !u32 {
    if (off > b.len or b.len - off < 4) return error.Invalid;
    if (little) return @as(u32, b[off]) | (@as(u32, b[off + 1]) << 8) | (@as(u32, b[off + 2]) << 16) | (@as(u32, b[off + 3]) << 24);
    return (@as(u32, b[off]) << 24) | (@as(u32, b[off + 1]) << 16) | (@as(u32, b[off + 2]) << 8) | b[off + 3];
}

fn valueAt(a: Allocator, b: []const u8, e: Entry, index: usize, little: bool) !u32 {
    if (index >= e.count) return error.Invalid;
    const sz: usize = switch (e.typ) {
        3 => 2,
        4 => 4,
        else => return error.Invalid,
    };
    const total = std.math.mul(usize, sz, e.count) catch return error.Invalid;
    const base: usize = if (total <= 4) e.field else try rd32(b, e.field, little);
    const delta = std.math.mul(usize, index, sz) catch return error.Invalid;
    const pos = std.math.add(usize, base, delta) catch return error.Invalid;
    _ = a;
    return switch (e.typ) {
        3 => @as(u32, try rd16(b, pos, little)),
        4 => try rd32(b, pos, little),
        else => unreachable,
    };
}

const alpha_reciprocals = blk: {
    var table: [256]u32 = @splat(0);
    for (1..table.len) |a| table[a] = ((1 << 16) + @as(u32, @intCast(a)) - 1) / @as(u32, @intCast(a));
    break :blk table;
};

/// The rounded-up reciprocal overestimates division by at most one because the numerator is below 2^16.
fn unpremultiply(raw: []u8) void {
    const Bytes = @Vector(16, u8);
    const Wide = @Vector(16, u32);
    const alpha_slots: @Vector(16, bool) = .{ false, false, false, true, false, false, false, true, false, false, false, true, false, false, false, true };
    const spread = [_]i32{ 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3 };
    const blocks = raw.len / 16;
    for (0..blocks) |i| {
        const row = raw[i * 16 ..][0..16];
        const px: Bytes = row.*;
        const alpha = @shuffle(u8, px, undefined, [_]i32{ 3, 7, 11, 15 });
        const divisors: Wide = @shuffle(u32, @as(@Vector(4, u32), alpha), undefined, spread);
        const reciprocals: @Vector(4, u32) = .{
            alpha_reciprocals[alpha[0]], alpha_reciprocals[alpha[1]],
            alpha_reciprocals[alpha[2]], alpha_reciprocals[alpha[3]],
        };
        const numerators = @as(Wide, px) * @as(Wide, @splat(255)) + (divisors >> @splat(1));
        const estimates = (numerators * @shuffle(u32, reciprocals, undefined, spread)) >> @splat(16);
        const corrections: Wide = @intFromBool(estimates * divisors > numerators);
        const rgb: Bytes = @truncate(@min(estimates - corrections, @as(Wide, @splat(255))));
        row.* = @select(u8, alpha_slots, px, rgb);
    }
    var i = blocks * 16;
    while (i < raw.len) : (i += 4) {
        const alpha = raw[i + 3];
        for (raw[i..][0..3]) |*v| v.* = unpremultiplyChannel(v.*, alpha);
    }
}

fn unpremultiplyChannel(v: u8, alpha: u8) u8 {
    return if (alpha == 0) 0 else @intCast(@min(@as(u32, 255), (@as(u32, v) * 255 + alpha / 2) / alpha));
}

pub fn decodeWithLimits(a: Allocator, bytes: []const u8, limits: picture.Limits) picture.Error!picture.Samples {
    if (bytes.len < 8) return error.Invalid;
    const little = if (std.mem.startsWith(u8, bytes, "II")) true else if (std.mem.startsWith(u8, bytes, "MM")) false else return error.Invalid;
    if (try rd16(bytes, 2, little) != 42) return error.Invalid;
    const ifd: usize = try rd32(bytes, 4, little);
    if (ifd > bytes.len or bytes.len - ifd < 2) return error.Invalid;
    const n = try rd16(bytes, ifd, little);
    const dir_bytes = std.math.mul(usize, n, 12) catch return error.Invalid;
    if (bytes.len - ifd - 2 < dir_bytes) return error.Invalid;
    var width: u32 = 0;
    var height: u32 = 0;
    var spp: u32 = 1;
    var compression: u32 = 1;
    var photo: u32 = 2;
    var planar: u32 = 1;
    var orientation: u32 = 1;
    var extra_samples: u32 = 2;
    var bps_e: ?Entry = null;
    var offs_e: ?Entry = null;
    var cnts_e: ?Entry = null;
    for (0..n) |i| {
        const p = ifd + 2 + i * 12;
        const e: Entry = .{ .tag = try rd16(bytes, p, little), .typ = try rd16(bytes, p + 2, little), .count = try rd32(bytes, p + 4, little), .field = p + 8 };
        switch (e.tag) {
            256 => width = try valueAt(a, bytes, e, 0, little),
            257 => height = try valueAt(a, bytes, e, 0, little),
            258 => bps_e = e,
            259 => compression = try valueAt(a, bytes, e, 0, little),
            262 => photo = try valueAt(a, bytes, e, 0, little),
            273 => offs_e = e,
            274 => orientation = try valueAt(a, bytes, e, 0, little),
            277 => spp = try valueAt(a, bytes, e, 0, little),
            278 => _ = try valueAt(a, bytes, e, 0, little),
            279 => cnts_e = e,
            284 => planar = try valueAt(a, bytes, e, 0, little),
            338 => extra_samples = try valueAt(a, bytes, e, 0, little),
            else => {},
        }
    }
    if (width == 0 or height == 0) return error.Invalid;
    try limits.fits(width, height);
    if (compression != 1 or planar != 1) return error.Invalid;
    if (spp != 1 and spp != 3 and spp != 4) return error.Invalid;
    // BitsPerSample: every sample must be 8-bit.
    if (bps_e) |e| {
        if (e.count != spp) return error.Invalid;
        for (0..e.count) |i| {
            if (try valueAt(a, bytes, e, i, little) != 8) return error.Invalid;
        }
    }
    if (photo != 2 and !(photo <= 1 and spp == 1)) return error.Invalid;
    const strip_offs = offs_e orelse return error.Invalid;
    const strip_cnts = cnts_e orelse return error.Invalid;
    if (strip_offs.count == 0 or strip_offs.count != strip_cnts.count) return error.Invalid;
    const strips = strip_offs.count;
    const want = @as(usize, width) * height * spp;
    const raw = try a.alloc(u8, want);
    errdefer a.free(raw);
    var made: usize = 0;
    for (0..strips) |i| {
        const off = try valueAt(a, bytes, strip_offs, i, little);
        const cnt = try valueAt(a, bytes, strip_cnts, i, little);
        if (off > bytes.len or cnt > bytes.len - off) return error.Invalid;
        const take = @min(@as(usize, cnt), want - made);
        @memcpy(raw[made .. made + take], bytes[off .. off + take]);
        made += take;
        if (made == want) break;
    }
    if (made < want) return error.Invalid;
    const pixels = @as(usize, width) * height;
    if (spp == 1) {
        const out = try a.alloc(u8, pixels * 3);
        for (0..pixels) |p| {
            const v: u8 = if (photo == 0) 255 - raw[p] else raw[p];
            out[p * 3 + 0] = v;
            out[p * 3 + 1] = v;
            out[p * 3 + 2] = v;
        }
        a.free(raw);
        return .{ .width = width, .height = height, .channels = 3, .data = out, .orientation = orientation };
    }
    if (spp == 4 and extra_samples == 1) unpremultiply(raw);
    return .{ .width = width, .height = height, .channels = spp, .data = raw, .orientation = orientation };
}

test "TIFF rejects zero-count and overflowing IFD tags fail-closed" {
    // Little-endian TIFF with 1 IFD entry: tag 256 (ImageWidth), type 4 (LONG), count 0, inline value 1.
    const zero_width = [_]u8{
        'I',  'I',  42,   0,    8,    0,    0,    0,
        1,    0,    0x00, 0x01, 0x04, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    };
    try std.testing.expectError(error.Invalid, picture.decode(std.testing.io, std.testing.allocator, &zero_width));
    // Little-endian TIFF with overflowing IFD offset 0xFFFFFFFF.
    const bad_ifd = [_]u8{ 'I', 'I', 42, 0, 0xFF, 0xFF, 0xFF, 0xFF };
    try std.testing.expectError(error.Invalid, picture.decode(std.testing.io, std.testing.allocator, &bad_ifd));
}

const TestTiffSpec = struct {
    little: bool = true,
    width: u32,
    height: u32,
    spp: u16,
    photo: u16,
    orientation: ?u16 = null,
    extra_samples: ?u16 = null,
    pixels: []const u8,
};

fn writeTestU16(buf: []u8, v: u16, little: bool) void {
    std.mem.writeInt(u16, buf[0..2], v, if (little) .little else .big);
}

fn writeTestU32(buf: []u8, v: u32, little: bool) void {
    std.mem.writeInt(u32, buf[0..4], v, if (little) .little else .big);
}

fn appendIfdEntry(out: *std.ArrayList(u8), a: Allocator, little: bool, tag: u16, typ: u16, count: u32, val: u32) !void {
    var entry: [12]u8 = @splat(0);
    writeTestU16(entry[0..2], tag, little);
    writeTestU16(entry[2..4], typ, little);
    writeTestU32(entry[4..8], count, little);
    if (typ == 3 and count == 1) {
        writeTestU16(entry[8..10], @intCast(val), little);
    } else {
        writeTestU32(entry[8..12], val, little);
    }
    try out.appendSlice(a, &entry);
}

fn buildTestTiff(a: Allocator, spec: TestTiffSpec) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const n_entries: u16 = 10 + @as(u16, @intFromBool(spec.orientation != null)) + @as(u16, @intFromBool(spec.extra_samples != null));
    const bps_external = spec.spp > 2;
    const extra_off: u32 = 8 + 2 + @as(u32, n_entries) * 12 + 4;
    const strip_off: u32 = extra_off + if (bps_external) @as(u32, spec.spp) * 2 else 0;
    try out.appendSlice(a, if (spec.little) "II" else "MM");
    var hdr: [6]u8 = undefined;
    writeTestU16(hdr[0..2], 42, spec.little);
    writeTestU32(hdr[2..6], 8, spec.little);
    try out.appendSlice(a, &hdr);
    var cnt: [2]u8 = undefined;
    writeTestU16(&cnt, n_entries, spec.little);
    try out.appendSlice(a, &cnt);
    try appendIfdEntry(&out, a, spec.little, 256, 4, 1, spec.width);
    try appendIfdEntry(&out, a, spec.little, 257, 4, 1, spec.height);
    try appendIfdEntry(&out, a, spec.little, 258, 3, spec.spp, if (bps_external) extra_off else 8);
    try appendIfdEntry(&out, a, spec.little, 259, 3, 1, 1);
    try appendIfdEntry(&out, a, spec.little, 262, 3, 1, spec.photo);
    try appendIfdEntry(&out, a, spec.little, 273, 4, 1, strip_off);
    if (spec.orientation) |o| try appendIfdEntry(&out, a, spec.little, 274, 3, 1, o);
    try appendIfdEntry(&out, a, spec.little, 277, 3, 1, spec.spp);
    try appendIfdEntry(&out, a, spec.little, 278, 4, 1, spec.height);
    try appendIfdEntry(&out, a, spec.little, 279, 4, 1, @intCast(spec.pixels.len));
    try appendIfdEntry(&out, a, spec.little, 284, 3, 1, 1);
    if (spec.extra_samples) |es| try appendIfdEntry(&out, a, spec.little, 338, 3, 1, es);
    try out.appendSlice(a, &.{ 0, 0, 0, 0 });
    if (bps_external) {
        for (0..spec.spp) |_| {
            var b: [2]u8 = undefined;
            writeTestU16(&b, 8, spec.little);
            try out.appendSlice(a, &b);
        }
    }
    try out.appendSlice(a, spec.pixels);
    return out.toOwnedSlice(a);
}

test "TIFF WhiteIsZero inverts grayscale samples while BlackIsZero keeps them" {
    const a = std.testing.allocator;
    const raw = [_]u8{ 0, 64, 255 };
    const white_zero = try buildTestTiff(a, .{ .width = 3, .height = 1, .spp = 1, .photo = 0, .pixels = &raw });
    defer a.free(white_zero);
    var wz = try picture.decode(std.testing.io, a, white_zero);
    defer wz.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255, 191, 191, 191, 0, 0, 0 }, wz.pixels);
    const black_zero = try buildTestTiff(a, .{ .width = 3, .height = 1, .spp = 1, .photo = 1, .pixels = &raw });
    defer a.free(black_zero);
    var bz = try picture.decode(std.testing.io, a, black_zero);
    defer bz.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 64, 64, 64, 255, 255, 255 }, bz.pixels);
}

test "TIFF 4-channel RGBA preserves alpha for over-white compositing" {
    const a = std.testing.allocator;
    const straight = [_]u8{ 0, 0, 255, 0, 255, 0, 0, 128, 10, 20, 30, 255 };
    const rgba_bytes = try buildTestTiff(a, .{ .width = 3, .height = 1, .spp = 4, .photo = 2, .extra_samples = 2, .pixels = &straight });
    defer a.free(rgba_bytes);
    const samples = try decodeWithLimits(a, rgba_bytes, .{});
    defer a.free(samples.data);
    try std.testing.expectEqual(@as(usize, 4), samples.channels);
    try std.testing.expectEqualSlices(u8, &straight, samples.data);
    var rgb = try picture.decode(std.testing.io, a, rgba_bytes);
    defer rgb.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255, 255, 127, 127, 10, 20, 30 }, rgb.pixels);
    const premul = [_]u8{ 0, 0, 0, 0, 64, 0, 0, 128, 10, 20, 30, 255 };
    const premul_bytes = try buildTestTiff(a, .{ .width = 3, .height = 1, .spp = 4, .photo = 2, .extra_samples = 1, .pixels = &premul });
    defer a.free(premul_bytes);
    var premul_rgb = try picture.decode(std.testing.io, a, premul_bytes);
    defer premul_rgb.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255, 191, 127, 127, 10, 20, 30 }, premul_rgb.pixels);
}

test "TIFF associated alpha converts every channel and alpha exactly, including a partial SIMD block" {
    const a = std.testing.allocator;
    const side = 257;
    const raw = try a.alloc(u8, side * side * 4);
    defer a.free(raw);
    for (0..side * side) |i| {
        const v: u8 = @truncate(i);
        raw[i * 4 ..][0..4].* = .{ v, v ^ 0xff, v +% 73, @truncate(i / 256) };
    }
    const bytes = try buildTestTiff(a, .{ .width = side, .height = side, .spp = 4, .photo = 2, .extra_samples = 1, .pixels = raw });
    defer a.free(bytes);
    const got = try decodeWithLimits(a, bytes, .{});
    defer a.free(got.data);
    for (0..side * side) |i| {
        const before = raw[i * 4 ..][0..4];
        const after = got.data[i * 4 ..][0..4];
        try std.testing.expectEqual(before[3], after[3]);
        for (before[0..3], after[0..3]) |v, channel|
            try std.testing.expectEqual(unpremultiplyChannel(v, before[3]), channel);
    }
}

test "TIFF Orientation tag 274 passes through and transposes rotated pixels" {
    const a = std.testing.allocator;
    const pixels = [_]u8{ 10, 0, 0, 20, 0, 0, 30, 0, 0, 40, 0, 0, 50, 0, 0, 60, 0, 0 };
    const want = [_]u8{ 40, 0, 0, 10, 0, 0, 50, 0, 0, 20, 0, 0, 60, 0, 0, 30, 0, 0 };
    for ([_]bool{ true, false }) |little| {
        const bytes = try buildTestTiff(a, .{ .little = little, .width = 3, .height = 2, .spp = 3, .photo = 2, .orientation = 6, .pixels = &pixels });
        defer a.free(bytes);
        const samples = try decodeWithLimits(a, bytes, .{});
        defer a.free(samples.data);
        try std.testing.expectEqual(@as(u32, 6), samples.orientation);
        var rgb = try picture.decode(std.testing.io, a, bytes);
        defer rgb.deinit(a);
        try std.testing.expectEqual(@as(usize, 2), rgb.width);
        try std.testing.expectEqual(@as(usize, 3), rgb.height);
        try std.testing.expectEqualSlices(u8, &want, rgb.pixels);
    }
}

fn buildManyTagTiff(a: Allocator, extra_tags: u16, trailing_tag: ?struct { tag: u16, typ: u16, count: u32, val: u32 }, prefix_extra: bool) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const base_count: u16 = 7 + @as(u16, @intFromBool(trailing_tag != null));
    const n_entries: u16 = base_count + extra_tags;
    const strip_off: u32 = 8 + 2 + @as(u32, n_entries) * 12 + 4;
    try out.appendSlice(a, "II");
    var hdr: [6]u8 = undefined;
    writeTestU16(hdr[0..2], 42, true);
    writeTestU32(hdr[2..6], 8, true);
    try out.appendSlice(a, &hdr);
    var cnt: [2]u8 = undefined;
    writeTestU16(&cnt, n_entries, true);
    try out.appendSlice(a, &cnt);
    if (prefix_extra) {
        for (0..extra_tags) |i| try appendIfdEntry(&out, a, true, @intCast(1000 + i), 3, 1, 0);
    }
    try appendIfdEntry(&out, a, true, 256, 4, 1, 1);
    try appendIfdEntry(&out, a, true, 257, 4, 1, 1);
    try appendIfdEntry(&out, a, true, 262, 3, 1, 2);
    try appendIfdEntry(&out, a, true, 273, 4, 1, strip_off);
    try appendIfdEntry(&out, a, true, 277, 3, 1, 3);
    try appendIfdEntry(&out, a, true, 278, 4, 1, 1);
    try appendIfdEntry(&out, a, true, 279, 4, 1, 3);
    if (!prefix_extra) {
        for (0..extra_tags) |i| try appendIfdEntry(&out, a, true, @intCast(1000 + i), 3, 1, 0);
    }
    if (trailing_tag) |t| try appendIfdEntry(&out, a, true, t.tag, t.typ, t.count, t.val);
    try out.appendSlice(a, &.{ 0, 0, 0, 0, 10, 20, 30 });
    return out.toOwnedSlice(a);
}

test "security: TIFF inspects IFD entries past 96 without dropping compression or bits-per-sample checks" {
    const a = std.testing.allocator;
    const smuggled_comp = try buildManyTagTiff(a, 96, .{ .tag = 259, .typ = 3, .count = 1, .val = 5 }, false);
    defer a.free(smuggled_comp);
    try std.testing.expectError(error.Invalid, picture.decode(std.testing.io, a, smuggled_comp));
    const smuggled_planar = try buildManyTagTiff(a, 96, .{ .tag = 284, .typ = 3, .count = 1, .val = 2 }, false);
    defer a.free(smuggled_planar);
    try std.testing.expectError(error.Invalid, picture.decode(std.testing.io, a, smuggled_planar));
    const smuggled_bps = try buildManyTagTiff(a, 96, .{ .tag = 258, .typ = 3, .count = 1, .val = 16 }, false);
    defer a.free(smuggled_bps);
    try std.testing.expectError(error.Invalid, picture.decode(std.testing.io, a, smuggled_bps));
    const valid_many = try buildManyTagTiff(a, 96, null, true);
    defer a.free(valid_many);
    var rgb = try picture.decode(std.testing.io, a, valid_many);
    defer rgb.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), rgb.width);
    try std.testing.expectEqual(@as(usize, 1), rgb.height);
    try std.testing.expectEqualSlices(u8, &.{ 10, 20, 30 }, rgb.pixels);
}
