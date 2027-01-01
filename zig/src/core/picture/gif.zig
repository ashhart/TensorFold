//! GIF to RGBA, first frame only: GIF87a/GIF89a LZW, palettes, transparency and interlacing; later frames ignored.
const std = @import("std");
const Allocator = std.mem.Allocator;
const picture = @import("picture.zig");

fn le16(b: []const u8, off: usize) !u16 {
    if (off > b.len or b.len - off < 2) return error.Invalid;
    return @as(u16, b[off]) | (@as(u16, b[off + 1]) << 8);
}

fn skipSubBlocks(b: []const u8, off: *usize) error{Invalid}!void {
    while (off.* < b.len) {
        const n = b[off.*];
        off.* += 1;
        if (n == 0) return;
        if (n > b.len - off.*) return error.Invalid;
        off.* += n;
    }
}

const BitReader = struct {
    data: []const u8,
    bit: usize = 0,

    fn read(self: *BitReader, n: u4) ?u16 {
        if (n == 0 or n > 12) return null;
        const byte_off = self.bit / 8;
        if (byte_off >= self.data.len) return null;
        const tail = self.data[byte_off..];
        const shift: u3 = @truncate(self.bit);
        // A 12-bit LZW code starting at bit 7 fits in three bytes.
        const window: u24 = if (tail.len >= 3)
            std.mem.readInt(u24, tail[0..3], .little)
        else window: {
            if (@as(usize, shift) + n > tail.len * 8) return null;
            break :window if (tail.len == 2) std.mem.readInt(u16, tail[0..2], .little) else tail[0];
        };
        const mask = (@as(u16, 1) << n) - 1;
        self.bit += n;
        return @as(u16, @truncate(window >> shift)) & mask;
    }
};

fn lzwDecode(a: Allocator, data: []const u8, min_code_size: u8, out: []u8) !void {
    if (min_code_size < 2 or min_code_size > 8) return error.Invalid;
    const clear: u16 = @as(u16, 1) << @intCast(min_code_size);
    const end: u16 = clear + 1;
    var prefix: [4096]i16 = @splat(-1);
    var suffix: [4096]u8 = @splat(0);
    var first: [4096]u8 = @splat(0);
    var stack: [4096]u8 = undefined;
    var next = clear + 2;
    var code_size: u4 = @intCast(min_code_size + 1);
    var prev: ?u16 = null;
    var at: usize = 0;
    var br = BitReader{ .data = data };
    for (0..clear) |i| {
        prefix[i] = -1;
        suffix[i] = @intCast(i);
        first[i] = @intCast(i);
    }
    while (true) {
        const code = br.read(code_size) orelse break;
        if (code == clear) {
            next = clear + 2;
            code_size = @intCast(min_code_size + 1);
            prev = null;
            continue;
        }
        if (code == end) break;
        var cur = code;
        var first_byte: u8 = 0;
        var len: usize = 0;
        if (code == next and prev != null) {
            // KwKwK: the previous string plus its own first byte.
            cur = prev.?;
            first_byte = first[prev.?];
            while (cur >= clear) {
                if (cur >= next) return error.Invalid;
                if (len >= stack.len) return error.Invalid;
                stack[len] = suffix[cur];
                len += 1;
                const p = prefix[cur];
                if (p < 0) return error.Invalid;
                cur = @intCast(p);
            }
            if (len >= stack.len) return error.Invalid;
            stack[len] = @intCast(cur);
            len += 1;
            for (0..len) |i| {
                if (at >= out.len) break;
                out[at] = stack[len - 1 - i];
                at += 1;
            }
            if (at < out.len) out[at] = first_byte;
            at += 1;
        } else {
            if (code >= next) return error.Invalid;
            while (cur >= clear) {
                if (cur >= next) return error.Invalid;
                if (len >= stack.len) return error.Invalid;
                stack[len] = suffix[cur];
                len += 1;
                const p = prefix[cur];
                if (p < 0) return error.Invalid;
                cur = @intCast(p);
            }
            if (len >= stack.len) return error.Invalid;
            stack[len] = @intCast(cur);
            len += 1;
            first_byte = stack[len - 1];
            for (0..len) |i| {
                if (at >= out.len) break;
                out[at] = stack[len - 1 - i];
                at += 1;
            }
        }
        if (prev != null and next < 4096) {
            prefix[next] = @intCast(prev.?);
            suffix[next] = first_byte;
            first[next] = first[prev.?];
            next += 1;
            if (next == (@as(u16, 1) << @intCast(code_size)) and code_size < 12) code_size += 1;
        }
        prev = code;
        if (at >= out.len) break;
    }
    _ = a;
}

pub fn decodeWithLimits(a: Allocator, bytes: []const u8, limits: picture.Limits) picture.Error!picture.Samples {
    if (bytes.len < 13) return error.Invalid;
    if (!std.mem.startsWith(u8, bytes, "GIF87a") and !std.mem.startsWith(u8, bytes, "GIF89a")) return error.Invalid;
    const screen_w = try le16(bytes, 6);
    const screen_h = try le16(bytes, 8);
    if (screen_w == 0 or screen_h == 0) return error.Invalid;
    try limits.fits(screen_w, screen_h);
    const packed_bits = bytes[10];
    var off: usize = 13;
    var palette: []const u8 = &.{};
    if (packed_bits & 0x80 != 0) {
        const n = @as(usize, 2) << @intCast(packed_bits & 0x07);
        if (n * 3 > bytes.len - off) return error.Invalid;
        palette = bytes[off .. off + n * 3];
        off += n * 3;
    }
    const bg_index: u8 = bytes[11];
    var transparent: ?u8 = null;
    while (off < bytes.len) {
        const block = bytes[off];
        off += 1;
        if (block == 0x3B) break; // trailer
        if (block == 0x00) continue; // padding
        if (block == 0x21) { // extension
            if (off >= bytes.len) return error.Invalid;
            const label = bytes[off];
            off += 1;
            if (label == 0xF9) { // graphic control
                if (off >= bytes.len) return error.Invalid;
                const n = bytes[off];
                off += 1;
                if (n != 4 or 4 > bytes.len - off) return error.Invalid;
                const f = bytes[off];
                off += 4;
                transparent = if (f & 1 != 0) bytes[off - 1] else null;
            }
            try skipSubBlocks(bytes, &off);
            continue;
        }
        if (block != 0x2C) return error.Invalid; // only the first image is decoded
        if (9 > bytes.len - off) return error.Invalid;
        const left = try le16(bytes, off);
        const top = try le16(bytes, off + 2);
        const fw = try le16(bytes, off + 4);
        const fh = try le16(bytes, off + 6);
        const ip = bytes[off + 8];
        off += 9;
        if (fw == 0 or fh == 0) return error.Invalid;
        try limits.fits(fw, fh);
        if (ip & 0x80 != 0) {
            const n = @as(usize, 2) << @intCast(ip & 0x07);
            if (n * 3 > bytes.len - off) return error.Invalid;
            palette = bytes[off .. off + n * 3];
            off += n * 3;
        }
        const interlace = ip & 0x40 != 0;
        if (off >= bytes.len) return error.Invalid;
        const min_code = bytes[off];
        off += 1;
        var data = std.ArrayList(u8).empty;
        defer data.deinit(a);
        while (off < bytes.len) {
            const n = bytes[off];
            off += 1;
            if (n == 0) break;
            if (n > bytes.len - off) return error.Invalid;
            try data.appendSlice(a, bytes[off .. off + n]);
            off += n;
        }
        if (palette.len < 3) return error.Invalid;
        const frame_pixels = std.math.mul(usize, fw, fh) catch return error.Invalid;
        const idx = try a.alloc(u8, frame_pixels);
        defer a.free(idx);
        @memset(idx, 0);
        try lzwDecode(a, data.items, min_code, idx);
        const canvas_w: usize = screen_w;
        const canvas_h: usize = screen_h;
        const canvas_pixels = std.math.mul(usize, canvas_w, canvas_h) catch return error.Invalid;
        const out_bytes = std.math.mul(usize, canvas_pixels, 4) catch return error.Invalid;
        const out = try a.alloc(u8, out_bytes);
        errdefer a.free(out);
        @memset(out, 0);
        // GIF's background colour is opaque unless it is the transparent index.
        if (palette.len >= 3) {
            const bi = @as(usize, bg_index) * 3;
            const a_bg: u8 = if (transparent != null and transparent.? == bg_index) 0 else 255;
            if (bi + 2 < palette.len) for (0..canvas_w * canvas_h) |p| {
                out[p * 4 + 0] = palette[bi];
                out[p * 4 + 1] = palette[bi + 1];
                out[p * 4 + 2] = palette[bi + 2];
                out[p * 4 + 3] = a_bg;
            };
        }
        // Rows in the order GIF stores them; no offset accumulation past the canvas.
        const passes = [_][2]usize{ .{ 0, 8 }, .{ 4, 8 }, .{ 2, 4 }, .{ 1, 2 } };
        var src_row: usize = 0;
        if (interlace) {
            for (passes) |pass| {
                var y = pass[0];
                while (y < fh) : (y += pass[1]) {
                    if (src_row >= fh) break;
                    if (top + y < canvas_h) {
                        const sx = left;
                        const sy = top + y;
                        for (0..fw) |x| {
                            if (sx + x >= canvas_w) continue;
                            const i = idx[src_row * fw + x];
                            const pi = @as(usize, i) * 3;
                            if (pi + 2 >= palette.len) return error.Invalid;
                            const p = (sy * canvas_w + sx + x) * 4;
                            out[p + 0] = palette[pi];
                            out[p + 1] = palette[pi + 1];
                            out[p + 2] = palette[pi + 2];
                            out[p + 3] = if (transparent != null and transparent.? == i) 0 else 255;
                        }
                    }
                    src_row += 1;
                }
            }
        } else {
            for (0..fh) |y| {
                if (top + y < canvas_h) {
                    for (0..fw) |x| {
                        if (left + x >= canvas_w) continue;
                        const i = idx[y * fw + x];
                        const pi = @as(usize, i) * 3;
                        if (pi + 2 >= palette.len) return error.Invalid;
                        const p = ((top + y) * canvas_w + left + x) * 4;
                        out[p + 0] = palette[pi];
                        out[p + 1] = palette[pi + 1];
                        out[p + 2] = palette[pi + 2];
                        out[p + 3] = if (transparent != null and transparent.? == i) 0 else 255;
                    }
                }
            }
        }
        return .{ .width = canvas_w, .height = canvas_h, .channels = 4, .data = out, .orientation = 1 };
    }
    return error.Invalid;
}

test "GIF LZW code window matches bit order at every width, alignment and tail" {
    const bytes = [_]u8{ 0x6d, 0xb2, 0x8f, 0x17 };
    for (0..bytes.len + 1) |end| {
        for (0..end * 8 + 1) |pos| {
            for (3..13) |width| {
                var br = BitReader{ .data = bytes[0..end], .bit = pos };
                if (pos + width > end * 8) {
                    try std.testing.expectEqual(@as(?u16, null), br.read(@intCast(width)));
                    try std.testing.expectEqual(pos, br.bit);
                    continue;
                }
                var expected: u16 = 0;
                for (0..width) |i| {
                    const bit = pos + i;
                    const value = (bytes[bit / 8] >> @as(u3, @truncate(bit))) & 1;
                    expected |= @as(u16, value) << @intCast(i);
                }
                try std.testing.expectEqual(@as(?u16, expected), br.read(@intCast(width)));
                try std.testing.expectEqual(pos + width, br.bit);
            }
        }
    }
}

test "GIF rejects out-of-range palette indices without panicking or leaking" {
    // 1x1 GIF89a with a 2-entry global palette (packed 0x80) and LZW min_code_size=2 emitting literal index 2.
    for ([_]u8{ 0x00, 0x40 }) |image_packed| {
        const bytes = [_]u8{
            'G',  'I',  'F',  '8',  '9',          'a',
            0x01, 0x00, 0x01, 0x00, 0x80,         0x00,
            0x00, 0xFF, 0x00, 0x00, 0x00,         0xFF,
            0x00, 0x2C, 0x00, 0x00, 0x00,         0x00,
            0x01, 0x00, 0x01, 0x00, image_packed, 0x02,
            0x02, 0x54, 0x01, 0x00, 0x3B,
        };
        try std.testing.expectError(error.Invalid, picture.decode(std.testing.io, std.testing.allocator, &bytes));
    }
}

test "GIF89a transparency uses graphic control byte 3 instead of delay high byte" {
    // 2x1 GIF89a: palette [red, blue], GCE delay=0x0100 (high byte 1), transparent index=0, pixels [0, 1].
    const bytes = [_]u8{
        'G',  'I',  'F',  '8',  '9',  'a',
        0x02, 0x00, 0x01, 0x00, 0x80, 0x00,
        0x00, 0xFF, 0x00, 0x00, 0x00, 0x00,
        0xFF, 0x21, 0xF9, 0x04, 0x01, 0x00,
        0x01, 0x00, 0x00, 0x2C, 0x00, 0x00,
        0x00, 0x00, 0x02, 0x00, 0x01, 0x00,
        0x00, 0x02, 0x02, 0x44, 0x0A, 0x00,
        0x3B,
    };
    var rgb = try picture.decode(std.testing.io, std.testing.allocator, &bytes);
    defer rgb.deinit(std.testing.allocator);
    try std.testing.expectEqualSlices(u8, &.{ 255, 255, 255, 0, 0, 255 }, rgb.pixels);
}

test "GIF BitReader and LZW reject out-of-range offsets, widths and invalid code sizes" {
    var br = BitReader{ .data = &.{ 0x01, 0x02 }, .bit = 64 };
    try std.testing.expectEqual(@as(?u16, null), br.read(3));
    var br0 = BitReader{ .data = &.{0xFF}, .bit = 0 };
    try std.testing.expectEqual(@as(?u16, null), br0.read(0));
    try std.testing.expectEqual(@as(?u16, null), br0.read(13));
    try std.testing.expectError(error.Invalid, le16(&.{0x01}, std.math.maxInt(usize)));
    var out: [4]u8 = @splat(0);
    try std.testing.expectError(error.Invalid, lzwDecode(std.testing.allocator, &.{0x00}, 1, &out));
    try std.testing.expectError(error.Invalid, lzwDecode(std.testing.allocator, &.{0x00}, 9, &out));
    // min_code_size=2 -> clear=4, end=5, next=6; first 3-bit code=6 before any prev must fail.
    try std.testing.expectError(error.Invalid, lzwDecode(std.testing.allocator, &.{0x06}, 2, &out));
}
