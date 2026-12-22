//! Page image sizes from headers alone: PNG, baseline JPEG, and WebP's three header forms.
const std = @import("std");
const size = @import("size.zig");
const harness = @import("harness_test.zig");
const t = std.testing;

/// A RIFF WEBP file of one chunk: its four-character code, then ``data`` (padded to 18 bytes).
fn webp(comptime code: *const [4]u8, data: []const u8) [30]u8 {
    var b: [30]u8 = @splat(0);
    @memcpy(b[0..4], "RIFF");
    @memcpy(b[8..12], "WEBP");
    @memcpy(b[12..16], code);
    @memcpy(b[20..][0..data.len], data);
    return b;
}

test "ocr size: each header form names its width and height; others and zero sides name none" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    try t.expectEqual(@as(?[2]u32, .{ 300, 7 }), size.of(try harness.png(arena.allocator(), 300, 7)));
    // SOI, then a baseline frame header: length 17, precision 8, height 0x0102, width 0x0304
    const jpeg = "\xff\xd8\xff\xc0\x00\x11\x08\x01\x02\x03\x04\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01";
    try t.expectEqual(@as(?[2]u32, .{ 0x0304, 0x0102 }), size.of(jpeg));
    // VP8X: flags and reserved bytes, then width - 1 and height - 1 as 24-bit little-endian
    try t.expectEqual(@as(?[2]u32, .{ 640, 70000 }), size.of(&webp("VP8X", &.{ 0, 0, 0, 0, 0x7f, 0x02, 0x00, 0x6f, 0x11, 0x01 })));
    // VP8: frame tag, start code, then 14-bit sides (the top two bits are scale)
    try t.expectEqual(@as(?[2]u32, .{ 400, 300 }), size.of(&webp("VP8 ", &.{ 0, 0, 0, 0x9d, 0x01, 0x2a, 0x90, 0x41, 0x2c, 0x01 })));
    // VP8L: signature, then (width - 1) | (height - 1) << 14 in 28 bits
    const bits: u32 = (100 - 1) | ((50 - 1) << 14);
    var l: [5]u8 = undefined;
    l[0] = 0x2f;
    std.mem.writeInt(u32, l[1..5], bits, .little);
    try t.expectEqual(@as(?[2]u32, .{ 100, 50 }), size.of(&webp("VP8L", &l)));
    try t.expectEqual(@as(?[2]u32, null), size.of(&webp("VP8 ", &.{ 0, 0, 0, 1, 2, 3, 0x90, 0x01, 0x2c, 0x01 })));
    try t.expectEqual(@as(?[2]u32, null), size.of(&webp("ALPH", &.{})));
    try t.expectEqual(@as(?[2]u32, null), size.of("\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR\x00\x00\x00\x00\x00\x00\x00\x01"));
    try t.expectEqual(@as(?[2]u32, null), size.of("\x89PNG\r\n\x1a\n"));
    try t.expectEqual(@as(?[2]u32, null), size.of("GIF89a......"));
}

test "ocr size: GIF, BMP and TIFF headers report dimensions and reject truncated or zero-side headers" {
    // GIF89a & GIF87a logical screen descriptors (13 bytes)
    var g89 = [_]u8{ 'G', 'I', 'F', '8', '9', 'a', 0, 0, 0, 0, 0, 0, 0 };
    std.mem.writeInt(u16, g89[6..8], 4096, .little);
    std.mem.writeInt(u16, g89[8..10], 3072, .little);
    try t.expectEqual(@as(?[2]u32, .{ 4096, 3072 }), size.of(&g89));
    var g87 = g89;
    g87[4] = '7';
    try t.expectEqual(@as(?[2]u32, .{ 4096, 3072 }), size.of(&g87));
    var g0 = g89;
    g0[6] = 0;
    g0[7] = 0;
    try t.expectEqual(@as(?[2]u32, null), size.of(&g0));

    // BMP BITMAPINFOHEADER bottom-up and top-down (negative height) + BITMAPCOREHEADER
    var b_info: [54]u8 = @splat(0);
    b_info[0] = 'B';
    b_info[1] = 'M';
    std.mem.writeInt(u32, b_info[14..18], 40, .little);
    std.mem.writeInt(u32, b_info[18..22], 2048, .little);
    std.mem.writeInt(u32, b_info[22..26], 1536, .little);
    try t.expectEqual(@as(?[2]u32, .{ 2048, 1536 }), size.of(&b_info));
    std.mem.writeInt(i32, b_info[22..26], -1536, .little);
    try t.expectEqual(@as(?[2]u32, .{ 2048, 1536 }), size.of(&b_info));
    var b_core: [26]u8 = @splat(0);
    b_core[0] = 'B';
    b_core[1] = 'M';
    std.mem.writeInt(u32, b_core[14..18], 12, .little);
    std.mem.writeInt(u16, b_core[18..20], 320, .little);
    std.mem.writeInt(u16, b_core[20..22], 240, .little);
    try t.expectEqual(@as(?[2]u32, .{ 320, 240 }), size.of(&b_core));
    try t.expectEqual(@as(?[2]u32, null), size.of("BMshort"));

    // Little-endian (II) and big-endian (MM) TIFF IFDs with SHORT and LONG tags
    for ([_]std.builtin.Endian{ .little, .big }) |endian| {
        var tf: [38]u8 = @splat(0);
        @memcpy(tf[0..4], if (endian == .little) "II\x2a\x00" else "MM\x00\x2a");
        std.mem.writeInt(u32, tf[4..8], 8, endian);
        std.mem.writeInt(u16, tf[8..10], 2, endian);
        std.mem.writeInt(u16, tf[10..12], 256, endian);
        std.mem.writeInt(u16, tf[12..14], 4, endian);
        std.mem.writeInt(u32, tf[14..18], 1, endian);
        std.mem.writeInt(u32, tf[18..22], 5000, endian);
        std.mem.writeInt(u16, tf[22..24], 257, endian);
        std.mem.writeInt(u16, tf[24..26], 3, endian);
        std.mem.writeInt(u32, tf[26..30], 1, endian);
        std.mem.writeInt(u16, tf[30..32], 3200, endian);
        try t.expectEqual(@as(?[2]u32, .{ 5000, 3200 }), size.of(&tf));
    }
    try t.expectEqual(@as(?[2]u32, null), size.of("II\x2a\x00\xff\xff\xff\xff"));
}
