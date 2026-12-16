//! Operations moved from image.zig; bodies are unchanged.
const owner = @import("image.zig");
const std = @import("std");
const Error = owner.Error;
const RgbImage = owner.RgbImage;
const compositeAlphaWhite = owner.compositeAlphaWhite;

pub fn skipPnmWs(bytes: []const u8, pos: *usize) void {
    while (pos.* < bytes.len) {
        const ch = bytes[pos.*];
        if (ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r') {
            pos.* += 1;
        } else if (ch == '#') {
            while (pos.* < bytes.len and bytes[pos.*] != '\n') : (pos.* += 1) {}
        } else {
            break;
        }
    }
}

pub fn parsePnmUint(bytes: []const u8, pos: *usize) Error!u32 {
    skipPnmWs(bytes, pos);
    if (pos.* >= bytes.len or bytes[pos.*] < '0' or bytes[pos.*] > '9') return error.InvalidPnm;
    var val: u64 = 0;
    while (pos.* < bytes.len and bytes[pos.*] >= '0' and bytes[pos.*] <= '9') : (pos.* += 1) {
        val = val * 10 + (bytes[pos.*] - '0');
        if (val > 0xFFFF_FFFF) return error.InvalidPnm;
    }
    return @intCast(val);
}

pub fn decodePnm(a: std.mem.Allocator, bytes: []const u8) !RgbImage {
    const kind = bytes[1];
    var pos: usize = 2;
    const w = try parsePnmUint(bytes, &pos);
    const h = try parsePnmUint(bytes, &pos);
    const maxval = try parsePnmUint(bytes, &pos);
    if (w == 0 or h == 0 or maxval == 0 or maxval > 65535) return error.InvalidPnm;

    const rgb_len = owner.rgbBytes(w, h) orelse return error.InvalidPnm;
    const npix: usize = rgb_len / 3;
    const binary = (kind == '5' or kind == '6');
    const two_byte = (maxval > 255);
    if (binary) {
        if (pos >= bytes.len) return error.InvalidPnm;
        pos += 1;
        const chans: usize = if (kind == '5') 1 else 3;
        const need = std.math.mul(usize, npix, chans * (if (two_byte) @as(usize, 2) else 1)) catch return error.InvalidPnm;
        if (need > bytes.len - pos) return error.InvalidPnm;
    } else {
        // An ASCII sample needs a separator and a digit, so a shorter payload refuses before the allocation.
        const samples = npix * @as(usize, if (kind == '2') 1 else 3);
        if (samples > (bytes.len - pos) / 2) return error.InvalidPnm;
    }
    const rgb = try a.alloc(u8, rgb_len);
    errdefer a.free(rgb);

    if (binary) {
        const data = bytes[pos..];
        if (kind == '6' and !two_byte and maxval == 255) {
            @memcpy(rgb, data[0..rgb_len]);
            return .{ .width = w, .height = h, .pixels = rgb };
        }
        var si: usize = 0;
        for (0..npix) |p| {
            if (kind == '5') {
                const raw: u32 = if (two_byte) std.mem.readInt(u16, data[si..][0..2], .big) else data[si];
                si += if (two_byte) 2 else 1;
                const g: u8 = @intCast(@min(@as(u32, 255), (raw * 255 + maxval / 2) / maxval));
                rgb[p * 3 + 0] = g;
                rgb[p * 3 + 1] = g;
                rgb[p * 3 + 2] = g;
            } else {
                for (0..3) |c| {
                    const raw: u32 = if (two_byte) std.mem.readInt(u16, data[si..][0..2], .big) else data[si];
                    si += if (two_byte) 2 else 1;
                    rgb[p * 3 + c] = @intCast(@min(@as(u32, 255), (raw * 255 + maxval / 2) / maxval));
                }
            }
        }
        return .{ .width = w, .height = h, .pixels = rgb };
    }

    for (0..npix) |p| {
        if (kind == '2') {
            const raw = try parsePnmUint(bytes, &pos);
            const g: u8 = @intCast(@min(@as(u64, 255), (@as(u64, raw) * 255 + maxval / 2) / maxval));
            rgb[p * 3 + 0] = g;
            rgb[p * 3 + 1] = g;
            rgb[p * 3 + 2] = g;
        } else {
            for (0..3) |c| {
                const raw = try parsePnmUint(bytes, &pos);
                rgb[p * 3 + c] = @intCast(@min(@as(u64, 255), (@as(u64, raw) * 255 + maxval / 2) / maxval));
            }
        }
    }
    return .{ .width = w, .height = h, .pixels = rgb };
}

pub fn decodeBmp(a: std.mem.Allocator, bytes: []const u8) !RgbImage {
    if (bytes.len < 54) return error.InvalidBmp;
    const data_off = std.mem.readInt(u32, bytes[10..14], .little);
    const dib_size = std.mem.readInt(u32, bytes[14..18], .little);
    const w_i = std.mem.readInt(i32, bytes[18..22], .little);
    const h_i = std.mem.readInt(i32, bytes[22..26], .little);
    const bpp = std.mem.readInt(u16, bytes[28..30], .little);
    const comp = std.mem.readInt(u32, bytes[30..34], .little);
    if (w_i <= 0 or h_i == 0 or data_off >= bytes.len) return error.InvalidBmp;
    if (comp != 0 and comp != 3) return error.InvalidBmp;
    if (bpp != 8 and bpp != 16 and bpp != 24 and bpp != 32) return error.InvalidBmp;
    var is_rgb565 = false;
    if (bpp == 16 and comp == 3) {
        if (dib_size < 40 or data_off < 66 or bytes.len < 66) return error.InvalidBmp;
        const r_mask = std.mem.readInt(u32, bytes[54..58], .little);
        const g_mask = std.mem.readInt(u32, bytes[58..62], .little);
        const b_mask = std.mem.readInt(u32, bytes[62..66], .little);
        if (r_mask == 0xf800 and g_mask == 0x07e0 and b_mask == 0x001f) {
            is_rgb565 = true;
        } else if (!(r_mask == 0x7c00 and g_mask == 0x03e0 and b_mask == 0x001f)) {
            return error.InvalidBmp;
        }
    }
    var bitfield_alpha = false;
    if (bpp == 32 and comp == 3) {
        if (dib_size < 40 or data_off < 66 or bytes.len < 66) return error.InvalidBmp;
        const r_mask = std.mem.readInt(u32, bytes[54..58], .little);
        const g_mask = std.mem.readInt(u32, bytes[58..62], .little);
        const b_mask = std.mem.readInt(u32, bytes[62..66], .little);
        if (r_mask != 0x00ff0000 or g_mask != 0x0000ff00 or b_mask != 0x000000ff) return error.InvalidBmp;
        // Only a V3+ header carries an alpha mask; without one the fourth byte of each pixel is padding.
        const a_mask: u32 = if (dib_size >= 56 and bytes.len >= 70) std.mem.readInt(u32, bytes[66..70], .little) else 0;
        if (a_mask != 0 and a_mask != 0xff000000) return error.InvalidBmp;
        bitfield_alpha = a_mask != 0;
    }

    const w: u32 = @intCast(w_i);
    const top_down = (h_i < 0);
    const h: u32 = @intCast(if (top_down) -@as(i64, h_i) else @as(i64, h_i));
    const rgb_len = owner.rgbBytes(w, h) orelse return error.InvalidBmp;
    const w_bits = std.math.mul(usize, @as(usize, w), bpp) catch return error.InvalidBmp;
    const w_pad = std.math.add(usize, w_bits, 31) catch return error.InvalidBmp;
    const row_bytes: usize = (w_pad / 32) * 4;
    const need_bytes = std.math.mul(usize, row_bytes, @as(usize, h)) catch return error.InvalidBmp;
    if (need_bytes > bytes.len - @as(usize, data_off)) return error.InvalidBmp;
    const rgb = try a.alloc(u8, rgb_len);
    errdefer a.free(rgb);

    const pal_off: usize = 14 + @as(usize, dib_size); // widened first: a header DIB size near 2^32 must not wrap u32
    for (0..h) |y| {
        const src_y = if (top_down) y else (h - 1 - y);
        const row = bytes[@as(usize, data_off) + src_y * row_bytes ..][0..row_bytes];
        for (0..w) |x| {
            const d = (y * w + x) * 3;
            switch (bpp) {
                24 => {
                    rgb[d + 0] = row[x * 3 + 2];
                    rgb[d + 1] = row[x * 3 + 1];
                    rgb[d + 2] = row[x * 3 + 0];
                },
                32 => {
                    const alpha = row[x * 4 + 3];
                    const has_alpha = if (comp == 3) bitfield_alpha else alpha != 0;
                    if (has_alpha) {
                        rgb[d + 0] = compositeAlphaWhite(row[x * 4 + 2], alpha);
                        rgb[d + 1] = compositeAlphaWhite(row[x * 4 + 1], alpha);
                        rgb[d + 2] = compositeAlphaWhite(row[x * 4 + 0], alpha);
                    } else {
                        rgb[d + 0] = row[x * 4 + 2];
                        rgb[d + 1] = row[x * 4 + 1];
                        rgb[d + 2] = row[x * 4 + 0];
                    }
                },
                8 => {
                    const idx: usize = row[x];
                    if (pal_off + idx * 4 + 3 <= data_off) {
                        rgb[d + 0] = bytes[pal_off + idx * 4 + 2];
                        rgb[d + 1] = bytes[pal_off + idx * 4 + 1];
                        rgb[d + 2] = bytes[pal_off + idx * 4 + 0];
                    } else {
                        rgb[d + 0] = @intCast(idx);
                        rgb[d + 1] = @intCast(idx);
                        rgb[d + 2] = @intCast(idx);
                    }
                },
                16 => {
                    const v = std.mem.readInt(u16, row[x * 2 ..][0..2], .little);
                    if (is_rgb565) {
                        const r5: u8 = @intCast((v >> 11) & 0x1F);
                        const g6: u8 = @intCast((v >> 5) & 0x3F);
                        const b5: u8 = @intCast(v & 0x1F);
                        rgb[d + 0] = (r5 << 3) | (r5 >> 2);
                        rgb[d + 1] = (g6 << 2) | (g6 >> 4);
                        rgb[d + 2] = (b5 << 3) | (b5 >> 2);
                    } else {
                        const r5: u8 = @intCast((v >> 10) & 0x1F);
                        const g5: u8 = @intCast((v >> 5) & 0x1F);
                        const b5: u8 = @intCast(v & 0x1F);
                        rgb[d + 0] = (r5 << 3) | (r5 >> 2);
                        rgb[d + 1] = (g5 << 3) | (g5 >> 2);
                        rgb[d + 2] = (b5 << 3) | (b5 >> 2);
                    }
                },
                else => return error.InvalidBmp,
            }
        }
    }
    return .{ .width = w, .height = h, .pixels = rgb };
}

pub fn readTgaPixel(src: []const u8, bpp: u8, img_type: u8, cmap: []const u8, cmap_bpp: u8, cmap_first: u16) [3]u8 {
    if (img_type == 1 or img_type == 9) {
        const raw_idx: usize = if (bpp == 8) src[0] else std.mem.readInt(u16, src[0..2], .little);
        const rel = raw_idx -| cmap_first;
        // Entries sit at decodeTga's rounded-up stride; a 15-bit entry is stored and read as a 16-bit pixel.
        const cbytes: usize = @max(@as(usize, 1), (@as(usize, cmap_bpp) + 7) / 8);
        const entry_bpp: u8 = if (cmap_bpp == 15) 16 else cmap_bpp;
        if (rel * cbytes + cbytes <= cmap.len) {
            return readTgaPixel(cmap[rel * cbytes ..], entry_bpp, 2, &.{}, 0, 0);
        }
        return .{ 0, 0, 0 };
    }
    if (img_type == 3 or img_type == 11) {
        const g = src[0];
        return .{ g, g, g };
    }
    return switch (bpp) {
        16 => blk: {
            const v = std.mem.readInt(u16, src[0..2], .little);
            const r5: u8 = @intCast((v >> 10) & 0x1F);
            const g5: u8 = @intCast((v >> 5) & 0x1F);
            const b5: u8 = @intCast(v & 0x1F);
            break :blk .{ (r5 << 3) | (r5 >> 2), (g5 << 3) | (g5 >> 2), (b5 << 3) | (b5 >> 2) };
        },
        24 => .{ src[2], src[1], src[0] },
        32 => .{
            compositeAlphaWhite(src[2], src[3]),
            compositeAlphaWhite(src[1], src[3]),
            compositeAlphaWhite(src[0], src[3]),
        },
        else => .{ src[0], src[0], src[0] },
    };
}

pub fn decodeTga(a: std.mem.Allocator, bytes: []const u8) !RgbImage {
    if (bytes.len < 18) return error.InvalidTga;
    const id_len: usize = bytes[0];
    const cmap_type = bytes[1];
    const img_type = bytes[2];
    const cmap_first = std.mem.readInt(u16, bytes[3..5], .little);
    const cmap_len: usize = std.mem.readInt(u16, bytes[5..7], .little);
    const cmap_bpp = bytes[7];
    const w: u32 = std.mem.readInt(u16, bytes[12..14], .little);
    const h: u32 = std.mem.readInt(u16, bytes[14..16], .little);
    const bpp = bytes[16];
    const desc = bytes[17];
    const top_origin = (desc & 0x20) != 0;
    const right_origin = (desc & 0x10) != 0;

    if (w == 0 or h == 0) return error.InvalidTga;
    if (cmap_type > 1) return error.InvalidTga;
    const valid_type = (img_type == 1 or img_type == 2 or img_type == 3 or img_type == 9 or img_type == 10 or img_type == 11);
    if (!valid_type) return error.InvalidTga;
    if (bpp != 8 and bpp != 16 and bpp != 24 and bpp != 32) return error.InvalidTga;
    const pix_bytes: usize = bpp / 8;

    const cmap_bytes: usize = if (cmap_type == 1) cmap_len * ((@as(usize, cmap_bpp) + 7) / 8) else 0;
    const cmap_start: usize = 18 + id_len;
    const data_start: usize = cmap_start + cmap_bytes;
    if (data_start > bytes.len) return error.InvalidTga;
    const cmap = bytes[cmap_start..data_start];

    const rgb_len = owner.rgbBytes(w, h) orelse return error.InvalidTga;
    const npix: usize = rgb_len / 3;
    const is_rle = (img_type >= 9);
    const raw_need = if (is_rle)
        (npix + 127) / 128 * (1 + pix_bytes)
    else
        std.math.mul(usize, npix, pix_bytes) catch return error.InvalidTga;
    if (raw_need > bytes.len - data_start) return error.InvalidTga;
    const raw_rgb = try a.alloc(u8, rgb_len);
    errdefer a.free(raw_rgb);

    var pos: usize = data_start;
    var p: usize = 0;

    if (!is_rle) {
        while (p < npix) : (p += 1) {
            const c = readTgaPixel(bytes[pos .. pos + pix_bytes], bpp, img_type, cmap, cmap_bpp, cmap_first);
            raw_rgb[p * 3 + 0] = c[0];
            raw_rgb[p * 3 + 1] = c[1];
            raw_rgb[p * 3 + 2] = c[2];
            pos += pix_bytes;
        }
    } else {
        while (p < npix) {
            if (pos >= bytes.len) return error.InvalidTga;
            const hdr = bytes[pos];
            pos += 1;
            const count: usize = @as(usize, hdr & 0x7F) + 1;
            if ((hdr & 0x80) != 0) {
                if (pos + pix_bytes > bytes.len) return error.InvalidTga;
                const c = readTgaPixel(bytes[pos .. pos + pix_bytes], bpp, img_type, cmap, cmap_bpp, cmap_first);
                pos += pix_bytes;
                for (0..count) |_| {
                    if (p >= npix) break;
                    raw_rgb[p * 3 + 0] = c[0];
                    raw_rgb[p * 3 + 1] = c[1];
                    raw_rgb[p * 3 + 2] = c[2];
                    p += 1;
                }
            } else {
                if (pos + count * pix_bytes > bytes.len) return error.InvalidTga;
                for (0..count) |_| {
                    if (p >= npix) break;
                    const c = readTgaPixel(bytes[pos .. pos + pix_bytes], bpp, img_type, cmap, cmap_bpp, cmap_first);
                    pos += pix_bytes;
                    raw_rgb[p * 3 + 0] = c[0];
                    raw_rgb[p * 3 + 1] = c[1];
                    raw_rgb[p * 3 + 2] = c[2];
                    p += 1;
                }
            }
        }
    }

    if (top_origin and !right_origin) {
        return .{ .width = w, .height = h, .pixels = raw_rgb };
    }
    const out = try a.alloc(u8, npix * 3);
    defer a.free(raw_rgb);
    for (0..h) |y| {
        const dst_y = if (top_origin) y else (h - 1 - y);
        for (0..w) |x| {
            const dst_x = if (right_origin) (w - 1 - x) else x;
            const s = (y * w + x) * 3;
            const d = (dst_y * w + dst_x) * 3;
            out[d + 0] = raw_rgb[s + 0];
            out[d + 1] = raw_rgb[s + 1];
            out[d + 2] = raw_rgb[s + 2];
        }
    }
    return .{ .width = w, .height = h, .pixels = out };
}

test "colormapped TGA reads 15-bit palette entries at their 2-byte stride as 5-5-5 colors" {
    const a = std.testing.allocator;
    // 2x1 top-left type 1 image, two palette entries: red 0x7C00 and blue 0x001F, then pixel indices 0 and 1.
    var tga = [_]u8{ 0, 1, 1, 0, 0, 2, 0, 15, 0, 0, 0, 0, 2, 0, 1, 0, 8, 0x20, 0x00, 0x7C, 0x1F, 0x00, 0, 1 };
    for ([_]u8{ 15, 16 }) |entry_bits| {
        tga[7] = entry_bits;
        const img = try decodeTga(a, &tga);
        defer img.deinit(a);
        try std.testing.expectEqualSlices(u8, &.{ 255, 0, 0, 0, 0, 255 }, img.pixels);
    }
}

// Pure-Zig RFC 1950 zlib + RFC 1951 DEFLATE inflate engine for PNG IDAT streams.

test "image safety: a BMP whose DIB size is near 2^32 decodes without overflowing the palette offset" {
    const a = std.testing.allocator;
    var bmp: [58]u8 = @splat(0);
    bmp[0] = 'B';
    bmp[1] = 'M';
    std.mem.writeInt(u32, bmp[10..14], 54, .little);
    std.mem.writeInt(u32, bmp[14..18], 0xFFFF_FFFF, .little);
    std.mem.writeInt(i32, bmp[18..22], 1, .little);
    std.mem.writeInt(i32, bmp[22..26], 1, .little);
    std.mem.writeInt(u16, bmp[26..28], 1, .little);
    for ([_]u16{ 24, 8 }) |bpp| {
        std.mem.writeInt(u16, bmp[28..30], bpp, .little);
        bmp[54] = 7;
        bmp[55] = 2;
        bmp[56] = 3;
        const img = try decodeBmp(a, &bmp);
        defer a.free(img.pixels);
        // 24-bit reads BGR; 8-bit index 7 has no palette inside the file, so it reads as gray 7
        const want: [3]u8 = if (bpp == 24) .{ 3, 2, 7 } else .{ 7, 7, 7 };
        try std.testing.expectEqualSlices(u8, &want, img.pixels);
    }
}

test "image_formats: BMP RGB565 masks determine channel widths" {
    var bmp: [70]u8 = @splat(0);
    bmp[0] = 'B';
    bmp[1] = 'M';
    std.mem.writeInt(u32, bmp[2..6], bmp.len, .little);
    std.mem.writeInt(u32, bmp[10..14], 66, .little);
    std.mem.writeInt(u32, bmp[14..18], 40, .little);
    std.mem.writeInt(i32, bmp[18..22], 1, .little);
    std.mem.writeInt(i32, bmp[22..26], 1, .little);
    std.mem.writeInt(u16, bmp[26..28], 1, .little);
    std.mem.writeInt(u16, bmp[28..30], 16, .little);
    std.mem.writeInt(u32, bmp[30..34], 3, .little);
    std.mem.writeInt(u32, bmp[34..38], 4, .little);
    std.mem.writeInt(u32, bmp[54..58], 0xf800, .little);
    std.mem.writeInt(u32, bmp[58..62], 0x07e0, .little);
    std.mem.writeInt(u32, bmp[62..66], 0x001f, .little);
    const cases = [_]struct { pixel: u16, rgb: [3]u8 }{
        .{ .pixel = 0xf800, .rgb = .{ 255, 0, 0 } },
        .{ .pixel = 0x07e0, .rgb = .{ 0, 255, 0 } },
        .{ .pixel = 0x001f, .rgb = .{ 0, 0, 255 } },
    };
    for (cases) |c| {
        std.mem.writeInt(u16, bmp[66..68], c.pixel, .little);
        const image = try decodeBmp(std.testing.allocator, &bmp);
        defer image.deinit(std.testing.allocator);
        try std.testing.expectEqualSlices(u8, &c.rgb, image.pixels);
    }
    std.mem.writeInt(u32, bmp[54..58], 0x7c00, .little);
    std.mem.writeInt(u32, bmp[58..62], 0x03e0, .little);
    std.mem.writeInt(u32, bmp[62..66], 0x001f, .little);
    std.mem.writeInt(u16, bmp[66..68], 0x03e0, .little);
    const bf555 = try decodeBmp(std.testing.allocator, &bmp);
    defer bf555.deinit(std.testing.allocator);
    try std.testing.expectEqualSlices(u8, &.{ 0, 255, 0 }, bf555.pixels);

    std.mem.writeInt(u32, bmp[54..58], 0x0f00, .little);
    try std.testing.expectError(error.InvalidBmp, decodeBmp(std.testing.allocator, &bmp));

    std.mem.writeInt(u32, bmp[30..34], 0, .little);
    std.mem.writeInt(u16, bmp[66..68], 0x7c00, .little);
    const plain = try decodeBmp(std.testing.allocator, &bmp);
    defer plain.deinit(std.testing.allocator);
    try std.testing.expectEqualSlices(u8, &.{ 255, 0, 0 }, plain.pixels);
}

test "image_formats: 32-bit BMP bitfields read the fourth byte as alpha only under an alpha mask" {
    const a = std.testing.allocator;
    var bmp: [74]u8 = @splat(0);
    bmp[0] = 'B';
    bmp[1] = 'M';
    std.mem.writeInt(u32, bmp[10..14], 70, .little);
    std.mem.writeInt(u32, bmp[14..18], 40, .little);
    std.mem.writeInt(i32, bmp[18..22], 1, .little);
    std.mem.writeInt(i32, bmp[22..26], 1, .little);
    std.mem.writeInt(u16, bmp[26..28], 1, .little);
    std.mem.writeInt(u16, bmp[28..30], 32, .little);
    std.mem.writeInt(u32, bmp[30..34], 3, .little);
    std.mem.writeInt(u32, bmp[54..58], 0x00ff0000, .little);
    std.mem.writeInt(u32, bmp[58..62], 0x0000ff00, .little);
    std.mem.writeInt(u32, bmp[62..66], 0x000000ff, .little);
    bmp[70..74].* = .{ 30, 20, 10, 0 };
    const cases = [_]struct { dib: u32, a_mask: u32, alpha: u8, rgb: [3]u8 }{
        .{ .dib = 40, .a_mask = 0, .alpha = 0, .rgb = .{ 10, 20, 30 } },
        .{ .dib = 40, .a_mask = 0xff000000, .alpha = 0, .rgb = .{ 10, 20, 30 } },
        .{ .dib = 56, .a_mask = 0, .alpha = 0, .rgb = .{ 10, 20, 30 } },
        .{ .dib = 56, .a_mask = 0xff000000, .alpha = 0, .rgb = .{ 255, 255, 255 } },
        .{ .dib = 56, .a_mask = 0xff000000, .alpha = 255, .rgb = .{ 10, 20, 30 } },
    };
    for (cases) |c| {
        std.mem.writeInt(u32, bmp[14..18], c.dib, .little);
        std.mem.writeInt(u32, bmp[66..70], c.a_mask, .little);
        bmp[73] = c.alpha;
        const image = try decodeBmp(a, &bmp);
        defer image.deinit(a);
        try std.testing.expectEqualSlices(u8, &c.rgb, image.pixels);
    }
    std.mem.writeInt(u32, bmp[66..70], 0x000000ff, .little);
    try std.testing.expectError(error.InvalidBmp, decodeBmp(a, &bmp));
    std.mem.writeInt(u32, bmp[66..70], 0, .little);
    std.mem.writeInt(u32, bmp[54..58], 0x000000ff, .little);
    std.mem.writeInt(u32, bmp[62..66], 0x00ff0000, .little);
    try std.testing.expectError(error.InvalidBmp, decodeBmp(a, &bmp));
    std.mem.writeInt(u32, bmp[30..34], 0, .little);
    const plain = try decodeBmp(a, &bmp);
    defer plain.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 10, 20, 30 }, plain.pixels);
}

test "PNM and RLE TGA payloads too short for their header refuse before allocating the image" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    const fa = failing.allocator();
    const short_pnm = [_][]const u8{
        "P6 8192 8192 255\n", "P5 8192 8192 65535\nx", "P2 8192 8192 255\n1 2 3", "P3 2 1 255\n1 2 3 4 5 ",
    };
    for (short_pnm) |pnm| try std.testing.expectError(error.InvalidPnm, decodePnm(fa, pnm));
    var rle = [_]u8{ 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x20, 0, 0x20, 24, 0x20, 0xFF, 1, 2, 3 };
    try std.testing.expectError(error.InvalidTga, decodeTga(fa, &rle));
    try std.testing.expectEqual(@as(usize, 0), failing.alloc_index);

    const a = std.testing.allocator;
    const gray = try decodePnm(a, "P2 2 1 255\n0 255");
    defer gray.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 0, 0, 0, 255, 255, 255 }, gray.pixels);
    const rgb = try decodePnm(a, "P3 1 1 255\n1 2 3");
    defer rgb.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3 }, rgb.pixels);
    std.mem.writeInt(u16, rle[12..14], 2, .little);
    std.mem.writeInt(u16, rle[14..16], 1, .little);
    rle[18] = 0x81;
    const run = try decodeTga(a, &rle);
    defer run.deinit(a);
    try std.testing.expectEqualSlices(u8, &.{ 3, 2, 1, 3, 2, 1 }, run.pixels);
    try std.testing.expectError(error.InvalidTga, decodeTga(a, rle[0..21]));
}
