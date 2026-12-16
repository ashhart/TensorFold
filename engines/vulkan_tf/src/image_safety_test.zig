//! Image decoding bounds: declared sizes and zlib output cannot outgrow the image a request actually carries.
const std = @import("std");
const image = @import("image.zig");
const t = std.testing;

/// Refuses any one request above `cap` bytes, so an unbounded decoder fails here instead of exhausting the host.
const Capped = struct {
    child: std.mem.Allocator,
    cap: usize,

    fn allocator(self: *Capped) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: std.mem.Allocator.VTable = .{ .alloc = alloc, .resize = resize, .remap = remap, .free = free };

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret: usize) ?[*]u8 {
        const self: *Capped = @ptrCast(@alignCast(ctx));
        if (len > self.cap) return null;
        return self.child.rawAlloc(len, alignment, ret);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret: usize) bool {
        const self: *Capped = @ptrCast(@alignCast(ctx));
        if (new_len > self.cap) return false;
        return self.child.rawResize(memory, alignment, new_len, ret);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret: usize) ?[*]u8 {
        const self: *Capped = @ptrCast(@alignCast(ctx));
        if (new_len > self.cap) return null;
        return self.child.rawRemap(memory, alignment, new_len, ret);
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret: usize) void {
        const self: *Capped = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ret);
    }
};

fn capped(cap: usize) Capped {
    return .{ .child = t.allocator, .cap = cap };
}

/// One zlib stream holding `data` in a single stored block.
fn storedZlib(a: std.mem.Allocator, data: []const u8) ![]u8 {
    std.debug.assert(data.len <= 0xffff);
    const out = try a.alloc(u8, 2 + 5 + data.len + 4);
    out[0] = 0x78;
    out[1] = 0x01;
    out[2] = 0x01; // BFINAL, stored
    std.mem.writeInt(u16, out[3..5], @intCast(data.len), .little);
    std.mem.writeInt(u16, out[5..7], ~@as(u16, @intCast(data.len)), .little);
    @memcpy(out[7..][0..data.len], data);
    std.mem.writeInt(u32, out[7 + data.len ..][0..4], std.hash.Adler32.hash(data), .big);
    return out;
}

/// A fixed-Huffman zlib stream of one 0 literal and `copies` length-258 distance-1 matches: 1 + 258 * copies zeros.
fn zeroBomb(a: std.mem.Allocator, copies: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, &.{ 0x78, 0x01 });
    var acc: u64 = 0;
    var n: u6 = 0;
    const W = struct {
        fn bits(list: *std.ArrayList(u8), gpa: std.mem.Allocator, buf: *u64, cnt: *u6, value: u32, len: u6) !void {
            buf.* |= @as(u64, value) << cnt.*;
            cnt.* += len;
            while (cnt.* >= 8) {
                try list.append(gpa, @truncate(buf.*));
                buf.* >>= 8;
                cnt.* -= 8;
            }
        }
        // Huffman codes go out most significant bit first.
        fn code(list: *std.ArrayList(u8), gpa: std.mem.Allocator, buf: *u64, cnt: *u6, value: u32, len: u5) !void {
            var r: u32 = 0;
            for (0..len) |i| r |= ((value >> @intCast(i)) & 1) << @intCast(len - 1 - i);
            try bits(list, gpa, buf, cnt, r, len);
        }
    };
    try W.bits(&out, a, &acc, &n, 1, 1); // BFINAL
    try W.bits(&out, a, &acc, &n, 1, 2); // fixed Huffman
    try W.code(&out, a, &acc, &n, 0x30, 8); // literal 0
    for (0..copies) |_| {
        try W.code(&out, a, &acc, &n, 0xc5, 8); // length 258
        try W.code(&out, a, &acc, &n, 0, 5); // distance 1
    }
    try W.code(&out, a, &acc, &n, 0, 7); // end of block
    if (n > 0) try W.bits(&out, a, &acc, &n, 0, 8 - n);
    try out.appendSlice(a, &.{ 0, 0, 0, 0 });
    return out.toOwnedSlice(a);
}

fn chunk(a: std.mem.Allocator, out: *std.ArrayList(u8), kind: *const [4]u8, data: []const u8) !void {
    var len: [4]u8 = undefined;
    std.mem.writeInt(u32, &len, @intCast(data.len), .big);
    try out.appendSlice(a, &len);
    try out.appendSlice(a, kind);
    try out.appendSlice(a, data);
    var crc = std.hash.Crc32.init();
    crc.update(kind);
    crc.update(data);
    std.mem.writeInt(u32, &len, crc.final(), .big);
    try out.appendSlice(a, &len);
}

/// An 8-bit RGB PNG of `w` x `h` whose IDAT is `zdata`.
fn png(a: std.mem.Allocator, w: u32, h: u32, interlace: u8, zdata: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, &.{ 0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n' });
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], w, .big);
    std.mem.writeInt(u32, ihdr[4..8], h, .big);
    ihdr[8] = 8;
    ihdr[9] = 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = interlace;
    try chunk(a, &out, "IHDR", &ihdr);
    try chunk(a, &out, "IDAT", zdata);
    try chunk(a, &out, "IEND", "");
    return out.toOwnedSlice(a);
}

test "image safety: an interlaced PNG declaring 60000x60000 is refused before any pixel buffer" {
    var cap = capped(64 << 20);
    const z = try storedZlib(t.allocator, &.{ 0, 1, 2, 3 });
    defer t.allocator.free(z);
    const bytes = try png(t.allocator, 60000, 60000, 1, z);
    defer t.allocator.free(bytes);
    try t.expectError(error.InvalidPng, image.decode(cap.allocator(), bytes));
}

test "image safety: 8192x8192 is the largest image admitted; one more column is refused" {
    try t.expectEqual(@as(?usize, 8192 * 8192 * 3), image.rgbBytes(8192, 8192));
    try t.expectEqual(@as(?usize, null), image.rgbBytes(8193, 8192));
    try t.expectEqual(@as(?usize, null), image.rgbBytes(1, 8192 * 8192 + 1));
    // Under a 1 MiB cap an admitted size reaches its inflate reserve; a refused one stops at the header.
    var cap = capped(1 << 20);
    const z = try storedZlib(t.allocator, &.{ 0, 1, 2, 3 });
    defer t.allocator.free(z);
    for ([_][3]u32{ .{ 8192, 8192, 0 }, .{ 8193, 8192, 1 }, .{ 1, 8192 * 8192 + 1, 1 } }) |case| {
        const bytes = try png(t.allocator, case[0], case[1], 1, z);
        defer t.allocator.free(bytes);
        const want: anyerror = if (case[2] == 0) error.OutOfMemory else error.InvalidPng;
        try t.expectError(want, image.decode(cap.allocator(), bytes));
    }
}

test "image safety: a zlib bomb inside a 16x16 PNG decodes in memory bounded by the image" {
    const bomb = try zeroBomb(t.allocator, 130_000);
    defer t.allocator.free(bomb);
    const bytes = try png(t.allocator, 16, 16, 0, bomb);
    defer t.allocator.free(bytes);
    var cap = capped(1 << 20);
    const img = try image.decode(cap.allocator(), bytes);
    defer img.deinit(cap.allocator());
    try t.expectEqual(@as(u32, 16), img.width);
    try t.expectEqual(@as(u32, 16), img.height);
    for (img.pixels) |p| try t.expectEqual(@as(u8, 0), p);
}

test "image safety: inflateZlib never writes past its limit" {
    const bomb = try zeroBomb(t.allocator, 4000);
    defer t.allocator.free(bomb);
    const out = try image.inflateZlib(t.allocator, bomb, 1000);
    defer t.allocator.free(out);
    try t.expectEqual(@as(usize, 1000), out.len);
    for (out) |b| try t.expectEqual(@as(u8, 0), b);
    const stored = try storedZlib(t.allocator, "0123456789");
    defer t.allocator.free(stored);
    const head = try image.inflateZlib(t.allocator, stored, 4);
    defer t.allocator.free(head);
    try t.expectEqualStrings("0123", head);
}

test "image safety: TGA, PNM and BMP headers declaring huge images are refused before allocation" {
    var cap = capped(64 << 20);
    // RLE true-color TGA, 65535 x 65535, one run packet.
    var tga: [18 + 4]u8 = @splat(0);
    tga[2] = 10;
    std.mem.writeInt(u16, tga[12..14], 65535, .little);
    std.mem.writeInt(u16, tga[14..16], 65535, .little);
    tga[16] = 24;
    tga[18] = 0xff;
    try t.expectError(error.InvalidTga, image.decode(cap.allocator(), &tga));
    try t.expectError(error.InvalidPnm, image.decode(cap.allocator(), "P6\n60000 60000\n255\nxyz"));
    var bmp: [58]u8 = @splat(0);
    bmp[0] = 'B';
    bmp[1] = 'M';
    std.mem.writeInt(u32, bmp[10..14], 54, .little);
    std.mem.writeInt(u32, bmp[14..18], 40, .little);
    std.mem.writeInt(i32, bmp[18..22], 60000, .little);
    std.mem.writeInt(i32, bmp[22..26], 60000, .little);
    std.mem.writeInt(u16, bmp[26..28], 1, .little);
    std.mem.writeInt(u16, bmp[28..30], 24, .little);
    try t.expectError(error.InvalidBmp, image.decode(cap.allocator(), &bmp));
}

test "image safety: a 3x3 interlaced PNG equals its plain twin, and trailing zlib data changes nothing" {
    const a = t.allocator;
    var plain_raw: [3 * 10]u8 = undefined;
    var px: [9][3]u8 = undefined;
    for (&px, 0..) |*p, i| p.* = .{ @intCast(i * 20), @intCast(255 - i), @intCast(i * 7) };
    for (0..3) |y| {
        plain_raw[y * 10] = 0;
        for (0..3) |x| @memcpy(plain_raw[y * 10 + 1 + x * 3 ..][0..3], &px[y * 3 + x]);
    }
    // Adam7 over 3x3: passes 1, 4, 5, 6 (two rows) and 7 carry pixels; 33 raw bytes against the plain 30.
    var lace: std.ArrayList(u8) = .empty;
    defer lace.deinit(a);
    const rows = [_][]const [2]usize{
        &.{.{ 0, 0 }},              &.{.{ 2, 0 }},
        &.{ .{ 0, 2 }, .{ 2, 2 } }, &.{.{ 1, 0 }},
        &.{.{ 1, 2 }},              &.{ .{ 0, 1 }, .{ 1, 1 }, .{ 2, 1 } },
    };
    for (rows) |row| {
        try lace.append(a, 0);
        for (row) |xy| try lace.appendSlice(a, &px[xy[1] * 3 + xy[0]]);
    }
    try t.expectEqual(@as(usize, 33), lace.items.len);
    const zp = try storedZlib(a, &plain_raw);
    defer a.free(zp);
    const zi = try storedZlib(a, lace.items);
    defer a.free(zi);
    const extra = try std.mem.concat(a, u8, &.{ &plain_raw, "trailing bytes past the image" });
    defer a.free(extra);
    const zx = try storedZlib(a, extra);
    defer a.free(zx);
    const want = std.mem.sliceAsBytes(&px);
    for ([_]struct { z: []const u8, lace: u8 }{ .{ .z = zp, .lace = 0 }, .{ .z = zi, .lace = 1 }, .{ .z = zx, .lace = 0 } }) |c| {
        const bytes = try png(a, 3, 3, c.lace, c.z);
        defer a.free(bytes);
        const img = try image.decode(a, bytes);
        defer img.deinit(a);
        try t.expectEqualSlices(u8, want, img.pixels);
    }
}

test "security: only data: URIs are inline, so the server gate refuses every path, file URI and UNC name" {
    const inline_png = "data:image/png;base64,SGVsbG8=";
    try t.expect(image.isInlineSource(inline_png));
    const paths = [_][]const u8{ "a.png", "/etc/hosts", "file:///etc/hosts", "\\\\host\\share\\x.png", "file:////host/share/x.png", " " ++ inline_png, "DATA:image/png;base64,SGVsbG8=", "" };
    for (paths) |path| {
        try t.expect(!image.isInlineSource(path));
        try t.expect(!image.allInline(&.{ inline_png, path }));
    }
    try t.expect(image.allInline(&.{}));
    try t.expect(image.allInline(&.{ inline_png, "data:image/jpeg;base64,AAAA" }));
}
