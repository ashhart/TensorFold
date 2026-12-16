//! PNG decoding: chunks, bounded zlib inflate, scanline filters and Adam7 interlace.
const owner = @import("image.zig");
const std = @import("std");
const Error = owner.Error;
const RgbImage = owner.RgbImage;
const compositeAlphaWhite = owner.compositeAlphaWhite;
const isPng = owner.isPng;
const inflateZlib = owner.inflateZlib;
const paethPredictor = owner.paethPredictor;

pub fn unfilterPngScanline(filter: u8, cur: []u8, prev: ?[]const u8, bpp: usize) Error!void {
    if (bpp == 0 or bpp > cur.len) return error.InvalidPng;
    switch (filter) {
        0 => {},
        1 => {
            for (bpp..cur.len) |i| cur[i] +%= cur[i - bpp];
        },
        2 => {
            if (prev) |pr| {
                for (0..cur.len) |i| cur[i] +%= pr[i];
            }
        },
        3 => {
            for (0..cur.len) |i| {
                const left: u16 = if (i >= bpp) cur[i - bpp] else 0;
                const up: u16 = if (prev) |pr| pr[i] else 0;
                cur[i] +%= @intCast((left + up) >> 1);
            }
        },
        4 => {
            for (0..cur.len) |i| {
                const left: u8 = if (i >= bpp) cur[i - bpp] else 0;
                const up: u8 = if (prev) |pr| pr[i] else 0;
                const ul: u8 = if (i >= bpp and prev != null) prev.?[i - bpp] else 0;
                cur[i] +%= paethPredictor(left, up, ul);
            }
        },
        else => return error.InvalidPng,
    }
}

pub fn scaleSampleToU8(val: u32, bit_depth: u8) u8 {
    return switch (bit_depth) {
        1 => if (val != 0) 255 else 0,
        2 => @intCast(val * 85),
        4 => @intCast(val * 17),
        8 => @intCast(val),
        16 => @intCast(val >> 8),
        else => 0,
    };
}

pub fn writePngRowToRgb(
    dst_rgb: []u8,
    img_w: u32,
    row_y: u32,
    x_start: u32,
    x_step: u32,
    pass_w: u32,
    scan: []const u8,
    color_type: u8,
    bit_depth: u8,
    palette: []const u8,
    trns: []const u8,
) void {
    for (0..pass_w) |px| {
        const dx: usize = x_start + px * x_step;
        const d = (@as(usize, row_y) * img_w + dx) * 3;
        switch (color_type) {
            0 => {
                var raw: u32 = 0;
                if (bit_depth < 8) {
                    const ppb: usize = 8 / bit_depth;
                    const shift: u3 = @intCast((ppb - 1 - (px % ppb)) * bit_depth);
                    const mask: u8 = @intCast((@as(u16, 1) << @intCast(bit_depth)) - 1);
                    raw = (scan[px / ppb] >> shift) & mask;
                } else if (bit_depth == 8) {
                    raw = scan[px];
                } else {
                    raw = std.mem.readInt(u16, scan[px * 2 ..][0..2], .big);
                }
                const g = scaleSampleToU8(raw, bit_depth);
                const is_trans = (trns.len >= 2 and raw == std.mem.readInt(u16, trns[0..2], .big));
                const v: u8 = if (is_trans) 255 else g;
                dst_rgb[d + 0] = v;
                dst_rgb[d + 1] = v;
                dst_rgb[d + 2] = v;
            },
            2 => {
                if (bit_depth == 8) {
                    const r = scan[px * 3 + 0];
                    const g = scan[px * 3 + 1];
                    const b = scan[px * 3 + 2];
                    const is_trans = (trns.len >= 6 and r == trns[1] and g == trns[3] and b == trns[5]);
                    dst_rgb[d + 0] = if (is_trans) 255 else r;
                    dst_rgb[d + 1] = if (is_trans) 255 else g;
                    dst_rgb[d + 2] = if (is_trans) 255 else b;
                } else {
                    const r16 = std.mem.readInt(u16, scan[px * 6 + 0 ..][0..2], .big);
                    const g16 = std.mem.readInt(u16, scan[px * 6 + 2 ..][0..2], .big);
                    const b16 = std.mem.readInt(u16, scan[px * 6 + 4 ..][0..2], .big);
                    const is_trans = (trns.len >= 6 and
                        r16 == std.mem.readInt(u16, trns[0..2], .big) and
                        g16 == std.mem.readInt(u16, trns[2..4], .big) and
                        b16 == std.mem.readInt(u16, trns[4..6], .big));
                    dst_rgb[d + 0] = if (is_trans) 255 else @intCast(r16 >> 8);
                    dst_rgb[d + 1] = if (is_trans) 255 else @intCast(g16 >> 8);
                    dst_rgb[d + 2] = if (is_trans) 255 else @intCast(b16 >> 8);
                }
            },
            3 => {
                const idx: usize = if (bit_depth < 8) blk: {
                    const ppb: usize = 8 / bit_depth;
                    const shift: u3 = @intCast((ppb - 1 - (px % ppb)) * bit_depth);
                    const mask: u8 = @intCast((@as(u16, 1) << @intCast(bit_depth)) - 1);
                    break :blk (scan[px / ppb] >> shift) & mask;
                } else scan[px];
                const alpha: u8 = if (idx < trns.len) trns[idx] else 255;
                if (idx * 3 + 2 < palette.len) {
                    dst_rgb[d + 0] = compositeAlphaWhite(palette[idx * 3 + 0], alpha);
                    dst_rgb[d + 1] = compositeAlphaWhite(palette[idx * 3 + 1], alpha);
                    dst_rgb[d + 2] = compositeAlphaWhite(palette[idx * 3 + 2], alpha);
                } else {
                    dst_rgb[d + 0] = 0;
                    dst_rgb[d + 1] = 0;
                    dst_rgb[d + 2] = 0;
                }
            },
            4 => {
                const g = if (bit_depth == 8) scan[px * 2 + 0] else scan[px * 4 + 0];
                const alpha = if (bit_depth == 8) scan[px * 2 + 1] else scan[px * 4 + 2];
                const v = compositeAlphaWhite(g, alpha);
                dst_rgb[d + 0] = v;
                dst_rgb[d + 1] = v;
                dst_rgb[d + 2] = v;
            },
            6 => {
                const r = if (bit_depth == 8) scan[px * 4 + 0] else scan[px * 8 + 0];
                const g = if (bit_depth == 8) scan[px * 4 + 1] else scan[px * 8 + 2];
                const b = if (bit_depth == 8) scan[px * 4 + 2] else scan[px * 8 + 4];
                const alpha = if (bit_depth == 8) scan[px * 4 + 3] else scan[px * 8 + 6];
                dst_rgb[d + 0] = compositeAlphaWhite(r, alpha);
                dst_rgb[d + 1] = compositeAlphaWhite(g, alpha);
                dst_rgb[d + 2] = compositeAlphaWhite(b, alpha);
            },
            else => {},
        }
    }
}

fn isValidPngBitDepth(color_type: u8, bit_depth: u8) bool {
    return switch (color_type) {
        0 => bit_depth == 1 or bit_depth == 2 or bit_depth == 4 or bit_depth == 8 or bit_depth == 16,
        2, 4, 6 => bit_depth == 8 or bit_depth == 16,
        3 => bit_depth == 1 or bit_depth == 2 or bit_depth == 4 or bit_depth == 8,
        else => false,
    };
}

const adam7_x0 = [7]u32{ 0, 4, 0, 2, 0, 1, 0 };
const adam7_y0 = [7]u32{ 0, 0, 4, 0, 2, 0, 1 };
const adam7_xs = [7]u32{ 8, 8, 4, 4, 2, 2, 1 };
const adam7_ys = [7]u32{ 8, 8, 8, 4, 4, 2, 2 };

/// Filtered bytes of an Adam7 image: each pass's rows, a filter byte each; called within the pixel cap only.
fn adam7Bytes(w: u32, h: u32, bits_per_pix: usize) usize {
    var total: usize = 0;
    for (0..7) |pass| {
        if (adam7_x0[pass] >= w or adam7_y0[pass] >= h) continue;
        const pw: usize = (w - adam7_x0[pass] + adam7_xs[pass] - 1) / adam7_xs[pass];
        const ph: usize = (h - adam7_y0[pass] + adam7_ys[pass] - 1) / adam7_ys[pass];
        total += ph * (1 + (pw * bits_per_pix + 7) / 8);
    }
    return total;
}

pub fn decodePng(a: std.mem.Allocator, bytes: []const u8) !RgbImage {
    if (!isPng(bytes)) return error.InvalidPng;

    var w: u32 = 0;
    var h: u32 = 0;
    var bit_depth: u8 = 0;
    var color_type: u8 = 0;
    var interlace: u8 = 0;
    var palette: []const u8 = &.{};
    var trns: []const u8 = &.{};

    var idat: std.ArrayList(u8) = .empty;
    defer idat.deinit(a);

    var pos: usize = 8;
    while (pos + 12 <= bytes.len) {
        const len = std.mem.readInt(u32, bytes[pos..][0..4], .big);
        const ctype = bytes[pos + 4 ..][0..4];
        const data_start = pos + 8;
        const len_usize: usize = len;
        if (bytes.len - data_start < 4 or len_usize > bytes.len - data_start - 4) return error.InvalidPng;
        const data_end = data_start + len_usize;
        const cdata = bytes[data_start..data_end];
        pos = data_end + 4;

        if (std.mem.eql(u8, ctype, "IHDR")) {
            if (len < 13) return error.InvalidPng;
            w = std.mem.readInt(u32, cdata[0..4], .big);
            h = std.mem.readInt(u32, cdata[4..8], .big);
            bit_depth = cdata[8];
            color_type = cdata[9];
            if (cdata[10] != 0 or cdata[11] != 0) return error.InvalidPng;
            interlace = cdata[12];
        } else if (std.mem.eql(u8, ctype, "PLTE")) {
            palette = cdata;
        } else if (std.mem.eql(u8, ctype, "tRNS")) {
            trns = cdata;
        } else if (std.mem.eql(u8, ctype, "IDAT")) {
            try idat.appendSlice(a, cdata);
        } else if (std.mem.eql(u8, ctype, "IEND")) {
            break;
        }
    }

    if (w == 0 or h == 0 or idat.items.len == 0) return error.InvalidPng;
    if (!isValidPngBitDepth(color_type, bit_depth)) return error.InvalidPng;
    if (interlace != 0 and interlace != 1) return error.InvalidPng;
    const channels: usize = switch (color_type) {
        0, 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        else => return error.InvalidPng,
    };
    const rgb_len = owner.rgbBytes(w, h) orelse return error.InvalidPng;
    const bits_per_pix = channels * bit_depth;
    const filter_bpp: usize = @max(@as(usize, 1), (bits_per_pix + 7) / 8);
    const w_bits = std.math.mul(usize, @as(usize, w), bits_per_pix) catch return error.InvalidPng;
    const w_bits_pad = std.math.add(usize, w_bits, 7) catch return error.InvalidPng;
    const full_stride: usize = w_bits_pad / 8;
    const row_bytes = std.math.add(usize, full_stride, 1) catch return error.InvalidPng;
    const expected_raw = std.math.mul(usize, row_bytes, @as(usize, h)) catch return error.InvalidPng;
    // Inflate only the bytes the image reads: a stream holding more stops there instead of growing without bound.
    const needed = if (interlace == 0) expected_raw else adam7Bytes(w, h, bits_per_pix);
    const raw = try inflateZlib(a, idat.items, needed);
    defer a.free(raw);
    if (raw.len < needed) return error.InvalidPng;

    const rgb = try a.alloc(u8, rgb_len);
    errdefer a.free(rgb);
    @memset(rgb, 255);

    if (interlace == 0) {
        const cur = try a.alloc(u8, full_stride);
        defer a.free(cur);
        const prev = try a.alloc(u8, full_stride);
        defer a.free(prev);
        var has_prev = false;

        for (0..h) |y| {
            const row_off = y * (full_stride + 1);
            const flt = raw[row_off];
            @memcpy(cur, raw[row_off + 1 ..][0..full_stride]);
            try unfilterPngScanline(flt, cur, if (has_prev) prev else null, filter_bpp);
            writePngRowToRgb(rgb, w, @intCast(y), 0, 1, w, cur, color_type, bit_depth, palette, trns);
            @memcpy(prev, cur);
            has_prev = true;
        }
        return .{ .width = w, .height = h, .pixels = rgb };
    }

    const cur = try a.alloc(u8, full_stride);
    defer a.free(cur);
    const prev = try a.alloc(u8, full_stride);
    defer a.free(prev);

    var rpos: usize = 0;
    for (0..7) |pass| {
        const x0 = adam7_x0[pass];
        const y0 = adam7_y0[pass];
        const xs = adam7_xs[pass];
        const ys = adam7_ys[pass];
        if (x0 >= w or y0 >= h) continue;
        const pw: u32 = (w - x0 + xs - 1) / xs;
        const ph: u32 = (h - y0 + ys - 1) / ys;
        const pstride: usize = (@as(usize, pw) * bits_per_pix + 7) / 8;
        var has_prev = false;
        for (0..ph) |py| {
            if (rpos + 1 + pstride > raw.len) return error.InvalidPng;
            const flt = raw[rpos];
            rpos += 1;
            @memcpy(cur[0..pstride], raw[rpos .. rpos + pstride]);
            rpos += pstride;
            try unfilterPngScanline(flt, cur[0..pstride], if (has_prev) prev[0..pstride] else null, filter_bpp);
            writePngRowToRgb(rgb, w, y0 + @as(u32, @intCast(py)) * ys, x0, xs, pw, cur[0..pstride], color_type, bit_depth, palette, trns);
            @memcpy(prev[0..pstride], cur[0..pstride]);
            has_prev = true;
        }
    }
    return .{ .width = w, .height = h, .pixels = rgb };
}

test "image_png: RGB16 PNG transparency compares every sample bit" {
    const scan = [_]u8{ 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0x12, 0x35, 0x56, 0x78, 0x9a, 0xbc };
    const key = [_]u8{ 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc };
    var out: [6]u8 = undefined;
    writePngRowToRgb(&out, 2, 0, 0, 1, 2, &scan, 2, 16, &.{}, &key);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255, 0x12, 0x56, 0x9a }, &out);
    writePngRowToRgb(&out, 2, 0, 0, 1, 2, &scan, 2, 16, &.{}, &.{});
    try std.testing.expectEqualSlices(u8, &.{ 0x12, 0x56, 0x9a, 0x12, 0x56, 0x9a }, &out);
}
