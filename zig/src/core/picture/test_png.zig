//! Minimal RFC 1950/1951 compressed 1-bit grayscale solid-black PNG generator for large-dimension host tests.
const std = @import("std");
const Allocator = std.mem.Allocator;

const Bits = struct {
    out: *std.ArrayList(u8),
    a: Allocator,
    acc: u32 = 0,
    n: u5 = 0,

    fn put(b: *Bits, val: u32, count: u5) Allocator.Error!void {
        b.acc |= val << b.n;
        b.n += count;
        while (b.n >= 8) {
            try b.out.append(b.a, @truncate(b.acc));
            b.acc >>= 8;
            b.n -= 8;
        }
    }

    fn flush(b: *Bits) Allocator.Error!void {
        if (b.n > 0) try b.out.append(b.a, @truncate(b.acc));
    }
};

fn writeChunk(a: Allocator, out: *std.ArrayList(u8), kind: *const [4]u8, data: []const u8) Allocator.Error!void {
    var len: [4]u8 = undefined;
    std.mem.writeInt(u32, &len, @intCast(data.len), .big);
    try out.appendSlice(a, &len);
    try out.appendSlice(a, kind);
    try out.appendSlice(a, data);
    var crc = std.hash.Crc32.init();
    crc.update(kind);
    crc.update(data);
    var sum: [4]u8 = undefined;
    std.mem.writeInt(u32, &sum, crc.final(), .big);
    try out.appendSlice(a, &sum);
}

/// A zlib stream of `total` zero bytes, about one byte for every 160.
pub fn zeros(a: Allocator, total: u64) Allocator.Error![]u8 {
    var z: std.ArrayList(u8) = .empty;
    errdefer z.deinit(a);
    try z.appendSlice(a, &.{ 0x78, 0x01 });
    var b: Bits = .{ .out = &z, .a = a };
    try b.put(0b011, 3); // BFINAL=1, BTYPE=01 (fixed Huffman)
    var left = total;
    if (left > 0) {
        try b.put(0x0c, 8); // literal 0x00 (reversed 0b00110000)
        left -= 1;
        while (left >= 258) : (left -= 258) {
            try b.put(0xa3, 8); // symbol 285 = length 258 (reversed 0b11000101)
            try b.put(0, 5); // distance code 0 = distance 1
        }
        while (left > 0) : (left -= 1) try b.put(0x0c, 8);
    }
    try b.put(0, 7); // end-of-block symbol 256
    try b.flush();
    const adler: u32 = (@as(u32, @intCast(total % 65521)) << 16) | 1;
    var adler_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &adler_be, adler, .big);
    try z.appendSlice(a, &adler_be);
    return z.toOwnedSlice(a);
}

/// A zlib stream that stores `bytes`, at most 65535 of them, in one block as they are.
pub fn stored(a: Allocator, bytes: []const u8) Allocator.Error![]u8 {
    var z: std.ArrayList(u8) = .empty;
    errdefer z.deinit(a);
    const len: u16 = @intCast(bytes.len);
    try z.appendSlice(a, &.{ 0x78, 0x01, 0x01, @truncate(len), @truncate(len >> 8), @truncate(~len), @truncate(~len >> 8) });
    try z.appendSlice(a, bytes);
    var s1: u32 = 1;
    var s2: u32 = 0;
    for (bytes) |x| {
        s1 = (s1 + x) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    var adler_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &adler_be, (s2 << 16) | s1, .big);
    try z.appendSlice(a, &adler_be);
    return z.toOwnedSlice(a);
}

/// `solid` with a chunk of `kind` for each of `bodies`, in order, between its image data and its end.
pub fn extended(a: Allocator, w: u32, h: u32, kind: *const [4]u8, bodies: []const []const u8) Allocator.Error![]u8 {
    const base = try solid(a, w, h);
    defer a.free(base);
    const iend = base.len - 12;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, base[0..iend]);
    for (bodies) |body| try writeChunk(a, &out, kind, body);
    try out.appendSlice(a, base[iend..]);
    return out.toOwnedSlice(a);
}

/// Returns a complete valid 1-bit grayscale solid-black PNG of `w` x `h` pixels (~14 KB for 4576 x 3900).
pub fn solid(a: Allocator, w: u32, h: u32) Allocator.Error![]u8 {
    const row_bytes: u64 = 1 + (@as(u64, w) + 7) / 8;
    const z = try zeros(a, row_bytes * h);
    defer a.free(z);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "\x89PNG\r\n\x1a\n");
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], w, .big);
    std.mem.writeInt(u32, ihdr[4..8], h, .big);
    @memcpy(ihdr[8..], &[_]u8{ 1, 0, 0, 0, 0 });
    try writeChunk(a, &out, "IHDR", &ihdr);
    try writeChunk(a, &out, "IDAT", z);
    try writeChunk(a, &out, "IEND", "");
    return out.toOwnedSlice(a);
}

/// Returns a complete valid PNG of `w` x `h` padded by an ancillary chunk of `extra_bytes` zero bytes.
pub fn padded(a: Allocator, w: u32, h: u32, extra_bytes: usize) Allocator.Error![]u8 {
    const base = try solid(a, w, h);
    defer a.free(base);
    const iend = base.len - 12;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, base[0..iend]);
    const pad = try a.alloc(u8, extra_bytes);
    defer a.free(pad);
    @memset(pad, 0);
    try writeChunk(a, &out, "pAdD", pad);
    try out.appendSlice(a, base[iend..]);
    return out.toOwnedSlice(a);
}
