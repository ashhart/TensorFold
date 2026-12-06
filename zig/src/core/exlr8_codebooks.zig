//! FORMAT.md 4376bd61: integer and pair trellis codebooks, their rounding, widths and circular states.
const std = @import("std");
const codec = @import("exlr8_codec.zig");
const old = @import("exl3_format.zig");

pub const Codebook = enum(u3) {
    mcg,
    mul1,
    pmcgx,
    pmul1x,
    mcg_f16,
    mul1_f16,
    pmcgx_f16,
    pmul1x_f16,

    pub fn parse(text: []const u8) !Codebook {
        inline for (std.meta.tags(Codebook)) |book| {
            if (std.mem.eql(u8, text, book.name())) return book;
        }
        return error.UnsupportedExlr8Codebook;
    }
    pub fn name(book: Codebook) []const u8 {
        return switch (book) {
            .mcg => "mcg",
            .mul1 => "mul1",
            .pmcgx => "pmcgx",
            .pmul1x => "pmul1x",
            .mcg_f16 => "mcg-f16",
            .mul1_f16 => "mul1-f16",
            .pmcgx_f16 => "pmcgx-f16",
            .pmul1x_f16 => "pmul1x-f16",
        };
    }
    pub fn pair(book: Codebook) bool {
        return @backingInt(book) & 2 != 0;
    }
    pub fn fp16(book: Codebook) bool {
        return @backingInt(book) & 4 != 0;
    }
    pub fn states(book: Codebook) usize {
        return if (book.pair()) 1 << 20 else 1 << 16;
    }
    fn sumBytes(x: u32) u32 {
        return (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24);
    }
    pub fn integer(book: Codebook, state: u32, odd: bool) i16 {
        const sum = if (book.pair()) blk: {
            const x = state *% 0x13755EC1;
            const y = state *% 0xF8D9B559;
            break :blk if (odd) sumBytes((x & 0xFFFF0000) | (y & 0xFFFF)) else sumBytes((x & 0xFFFF) | (y & 0xFFFF0000));
        } else sumBytes(state *% old.Mul1Mul);
        return @as(i16, @intCast(sum)) - 510;
    }
    fn half(bits: u16) f64 {
        return @as(f16, @bitCast(bits));
    }
    pub fn raw(book: Codebook, state: u32, odd: bool) f16 {
        const base = @backingInt(book) & 3;
        if (base == 1 or base == 3) {
            const h: f64 = @floatFromInt(@as(i32, book.integer(state, odd)) + 1534);
            return @floatCast(h * half(old.Mul1ScaleBits) + half(old.Mul1BiasBits));
        }
        const x = ((state *% old.McgMul) & old.Mask) ^ old.Flip;
        const y = ((state *% 0xBCA14C51) & old.Mask) ^ old.Flip;
        const a: u16 = @truncate(if (base == 2 and odd) x >> 16 else x);
        const b: u16 = @truncate(if (base == 2) (if (odd) y else y >> 16) else x >> 16);
        return @floatCast(half(a) + half(b));
    }
    pub fn value(book: Codebook, state: u32, odd: bool) f32 {
        if (book == .mul1_f16 or book == .pmul1x_f16) {
            return @as(f32, @floatFromInt(book.integer(state, odd))) * @as(f32, @floatCast(half(old.Mul1ScaleBits)));
        }
        const v: f32 = book.raw(state, odd);
        return if (book.fp16()) v else codec.e4m3Value(codec.e4m3FromF32(v));
    }
};

pub const Trellis = struct {
    pub const Book = Codebook;
    halves: u8,
    book: Codebook,

    pub fn init(halves: u8, book: Codebook) !Trellis {
        if (halves == 0 or halves > (if (book.fp16()) @as(u8, 12) else 10) or
            (!book.pair() and halves & 1 != 0)) return error.UnsupportedExlr8Width;
        return .{ .halves = halves, .book = book };
    }
    pub fn parse(name: []const u8, book: Codebook) !Trellis {
        if (name.len < 2 or name[0] != 'k') return error.UnsupportedExlr8Width;
        const half_width = std.mem.endsWith(u8, name, "p5");
        const digits = name[1 .. name.len - @as(usize, if (half_width) 2 else 0)];
        const k = std.fmt.parseInt(u8, digits, 10) catch return error.UnsupportedExlr8Width;
        const h = std.math.mul(u8, k, 2) catch return error.UnsupportedExlr8Width;
        return init(std.math.add(u8, h, @intFromBool(half_width)) catch return error.UnsupportedExlr8Width, book);
    }
    pub fn tileBytes(t: Trellis) usize {
        return 16 * @as(usize, t.halves);
    }
    pub fn gpuTag(t: Trellis) u32 {
        if (t.book == .mcg and t.halves >= 4 and t.halves <= 8 and t.halves & 1 == 0)
            return t.halves / 2;
        return 65536 | @as(u32, t.halves) | (@as(u32, @backingInt(t.book)) << 8);
    }
    pub fn state(t: Trellis, tile: []const u8, p: usize) u32 {
        const ring = 128 * @as(usize, t.halves);
        const count: usize = if (t.book.pair()) 20 else 16;
        const end = if (t.book.pair()) (p / 2 + 1) * t.halves else (p + 1) * t.halves / 2;
        const start = (end + ring - count) % ring;
        var s: u32 = 0;
        for (0..count) |i| {
            const bit = (start + i) % ring;
            const word = std.mem.readInt(u32, tile[bit / 32 * 4 ..][0..4], .little);
            s = (s << 1) | ((word >> @as(u5, @intCast(31 - bit % 32))) & 1);
        }
        return s;
    }
    pub fn decode(t: Trellis, tile: []const u8, out: []f32, stride: usize) !void {
        if (tile.len != t.tileBytes() or stride < 16 or out.len < 15 * stride + 16) return error.BadExlr8Tile;
        for (0..256) |p| {
            const at = codec.placement(p);
            out[@as(usize, at[0]) * stride + at[1]] = t.book.value(t.state(tile, p), p & 1 != 0);
        }
    }
};
