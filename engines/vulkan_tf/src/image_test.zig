//! Operations moved from image.zig; bodies are unchanged.
const owner = @import("image.zig");
const std = @import("std");
const RgbImage = owner.RgbImage;
const loadImageSource = owner.loadImageSource;
const png_sig = owner.png_sig;
const probeImageSize = owner.probeImageSize;
const decode = owner.decode;
const resizeBilinear = owner.resizeBilinear;
const smartResizeQwen = owner.smartResizeQwen;
const packQwenPatchesF32 = owner.packQwenPatchesF32;
const packSiglipPatches = owner.packSiglipPatches;
const packSiglipPatchesF32 = owner.packSiglipPatchesF32;
const inflateZlib = owner.inflateZlib;
const paethPredictor = owner.paethPredictor;

pub fn appendPngChunk(out: *std.ArrayList(u8), a: std.mem.Allocator, ctype: *const [4]u8, data: []const u8) !void {
    var len_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_be, @intCast(data.len), .big);
    try out.appendSlice(a, &len_be);
    try out.appendSlice(a, ctype);
    try out.appendSlice(a, data);
    var crc = std.hash.Crc32.init();
    crc.update(ctype);
    crc.update(data);
    var crc_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &crc_be, crc.final(), .big);
    try out.appendSlice(a, &crc_be);
}

pub fn buildStoredZlib(a: std.mem.Allocator, payload: []const u8) ![]u8 {
    var z: std.ArrayList(u8) = .empty;
    errdefer z.deinit(a);
    try z.appendSlice(a, &.{ 0x78, 0x01 });
    try z.append(a, 0x01);
    const len16: u16 = @intCast(payload.len);
    var hdr: [4]u8 = undefined;
    std.mem.writeInt(u16, hdr[0..2], len16, .little);
    std.mem.writeInt(u16, hdr[2..4], ~len16, .little);
    try z.appendSlice(a, &hdr);
    try z.appendSlice(a, payload);
    var ad_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &ad_be, std.hash.Adler32.hash(payload), .big);
    try z.appendSlice(a, &ad_be);
    return z.toOwnedSlice(a);
}

test "pnm bmp tga png base64 resize and patch packing" {
    const a = std.testing.allocator;

    // 1. P6 PPM decode + probe.
    const ppm = "P6\n2 2\n255\n\xFF\x00\x00\x00\xFF\x00\x00\x00\xFF\x80\x80\x80";
    const ppm_sz = try probeImageSize(ppm);
    try std.testing.expectEqual([2]u32{ 2, 2 }, ppm_sz);
    const ppm_img = try decode(a, ppm);
    defer ppm_img.deinit(a);
    try std.testing.expectEqual(@as(u8, 255), ppm_img.pixels[0]);
    try std.testing.expectEqual(@as(u8, 255), ppm_img.pixels[4]);
    try std.testing.expectEqual(@as(u8, 255), ppm_img.pixels[8]);

    // 2. BMP 24-bit bottom-up decode.
    var bmp: [54 + 16]u8 = @splat(0);
    bmp[0] = 'B';
    bmp[1] = 'M';
    std.mem.writeInt(u32, bmp[10..14], 54, .little);
    std.mem.writeInt(u32, bmp[14..18], 40, .little);
    std.mem.writeInt(i32, bmp[18..22], 2, .little);
    std.mem.writeInt(i32, bmp[22..26], 2, .little);
    std.mem.writeInt(u16, bmp[26..28], 1, .little);
    std.mem.writeInt(u16, bmp[28..30], 24, .little);
    // Bottom row (y=1): blue, white; top row (y=0): red, green (BGR order, 8-byte stride).
    bmp[54 + 0] = 255;
    bmp[54 + 3] = 255;
    bmp[54 + 4] = 255;
    bmp[54 + 5] = 255;
    bmp[54 + 8 + 2] = 255;
    bmp[54 + 8 + 4] = 255;
    const bmp_img = try decode(a, &bmp);
    defer bmp_img.deinit(a);
    try std.testing.expectEqual(@as(u8, 255), bmp_img.pixels[0]);
    try std.testing.expectEqual(@as(u8, 255), bmp_img.pixels[4]);
    try std.testing.expectEqual(@as(u8, 255), bmp_img.pixels[8]);

    // 3. TGA RLE 24-bit top-left decode.
    const tga = [_]u8{
        0,    0,  10, 0,  0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 24, 0x20,
        0x81, 10, 20, 30,
    };
    const tga_img = try decode(a, &tga);
    defer tga_img.deinit(a);
    try std.testing.expectEqual([2]u32{ 2, 1 }, .{ tga_img.width, tga_img.height });
    try std.testing.expectEqualSlices(u8, &.{ 30, 20, 10, 30, 20, 10 }, tga_img.pixels);

    // 4. PNG with all 5 filters (None, Sub, Up, Average, Paeth) on a 2x5 RGB image + base64 URI.
    const expected_rgb = [_]u8{
        10, 20, 30, 40, 50, 60,
        15, 25, 35, 50, 60, 70,
        20, 30, 40, 60, 70, 80,
        25, 35, 45, 70, 80, 90,
        30, 40, 50, 80, 90, 100,
    };
    var scanlines: [5 * 7]u8 = undefined;
    for (0..5) |y| {
        const flt: u8 = @intCast(y);
        scanlines[y * 7] = flt;
        const row = expected_rgb[y * 6 ..][0..6];
        const prev: ?[]const u8 = if (y > 0) expected_rgb[(y - 1) * 6 ..][0..6] else null;
        for (0..6) |i| {
            const left: u8 = if (i >= 3) row[i - 3] else 0;
            const up: u8 = if (prev) |pr| pr[i] else 0;
            const ul: u8 = if (i >= 3 and prev != null) prev.?[i - 3] else 0;
            const pred: u8 = switch (flt) {
                0 => 0,
                1 => left,
                2 => up,
                3 => @intCast((@as(u16, left) + @as(u16, up)) >> 1),
                4 => paethPredictor(left, up, ul),
                else => 0,
            };
            scanlines[y * 7 + 1 + i] = row[i] -% pred;
        }
    }
    const zbuf = try buildStoredZlib(a, &scanlines);
    defer a.free(zbuf);
    var png_buf: std.ArrayList(u8) = .empty;
    defer png_buf.deinit(a);
    try png_buf.appendSlice(a, &png_sig);
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], 2, .big);
    std.mem.writeInt(u32, ihdr[4..8], 5, .big);
    ihdr[8] = 8;
    ihdr[9] = 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    try appendPngChunk(&png_buf, a, "IHDR", &ihdr);
    try appendPngChunk(&png_buf, a, "IDAT", zbuf);
    try appendPngChunk(&png_buf, a, "IEND", &.{});

    const b64_len = std.base64.standard.Encoder.calcSize(png_buf.items.len);
    const uri = try a.alloc(u8, "data:image/png;base64,".len + b64_len);
    defer a.free(uri);
    @memcpy(uri[0.."data:image/png;base64,".len], "data:image/png;base64,");
    _ = std.base64.standard.Encoder.encode(uri["data:image/png;base64,".len..], png_buf.items);

    const decoded_uri = try loadImageSource(a, uri);
    defer a.free(decoded_uri);
    const png_img = try decode(a, decoded_uri);
    defer png_img.deinit(a);
    try std.testing.expectEqualSlices(u8, &expected_rgb, png_img.pixels);

    // 5. Fixed-Huffman and dynamic-Huffman deflate stream tests.
    const fixed_zlib = [_]u8{
        0x78, 0x9C, 0xF3, 0x48, 0xCD, 0xC9, 0xC9, 0xF7, 0x00, 0x11, 0x00, 0x14, 0xDC, 0x03, 0xE9,
    };
    const inf = try inflateZlib(a, &fixed_zlib, 16);
    defer a.free(inf);
    try std.testing.expectEqualStrings("HelloHello", inf);

    const dyn_zlib = [_]u8{
        0x78, 0xDA, 0xED, 0xCF, 0xD5, 0x51, 0xC3, 0x00, 0x00, 0x00, 0xD0, 0x55, 0xE0, 0x90, 0x43, 0x8A,
        0x14, 0x6D, 0x8B, 0xC6, 0xDD, 0x3D, 0x1C, 0x12, 0x77, 0xF7, 0x20, 0xB3, 0xB3, 0x06, 0x1F, 0xBC,
        0x0D, 0x1E, 0x00, 0x00, 0x20, 0x08, 0x42, 0x10, 0x04, 0xC3, 0x30, 0x82, 0x20, 0x28, 0x8A, 0x62,
        0x18, 0x86, 0xE3, 0x38, 0x41, 0x10, 0x24, 0x49, 0x52, 0x14, 0x45, 0xD3, 0x34, 0xC3, 0x30, 0x2C,
        0xCB, 0x72, 0x1C, 0xC7, 0xF3, 0xBC, 0x20, 0x08, 0xA2, 0x28, 0x4A, 0x92, 0x24, 0xCB, 0xB2, 0xA2,
        0x28, 0xAA, 0xAA, 0x6A, 0x9A, 0xA6, 0xEB, 0xBA, 0x61, 0x18, 0xA6, 0x69, 0x5A, 0x96, 0x65, 0xDB,
        0xB6, 0xE3, 0x38, 0xAE, 0xEB, 0x7A, 0x9E, 0xE7, 0xFB, 0x7E, 0x10, 0x04, 0x61, 0x18, 0x46, 0x51,
        0x14, 0xC7, 0x71, 0x92, 0x24, 0x69, 0x9A, 0x66, 0x59, 0x96, 0xE7, 0x79, 0x51, 0x14, 0x65, 0x59,
        0x56, 0x55, 0x55, 0xD7, 0x75, 0xD3, 0x34, 0x6D, 0xDB, 0x76, 0x5D, 0xD7, 0xF7, 0xFD, 0x30, 0x0C,
        0xE3, 0x38, 0x4E, 0xD3, 0x34, 0xCF, 0xF3, 0xF9, 0xF2, 0xE2, 0xF2, 0xEA, 0xFA, 0xE6, 0x76, 0xB5,
        0xDE, 0x7E, 0xDE, 0xD9, 0xDD, 0x7B, 0xDB, 0x3F, 0x3A, 0x38, 0x7C, 0x3F, 0x3E, 0x79, 0x78, 0x79,
        0xFD, 0xFC, 0xFE, 0xBA, 0xDB, 0x2C, 0x4E, 0xEF, 0x1F, 0x9F, 0xCE, 0x7E, 0x3E, 0xB6, 0x80, 0xFF,
        0xC3, 0x9F, 0x38, 0xFC, 0x02, 0xBF, 0x7C, 0xC7, 0xF9,
    };
    const dyn_inf = try inflateZlib(a, &dyn_zlib, 588);
    defer a.free(dyn_inf);
    try std.testing.expectEqual(@as(usize, 588), dyn_inf.len);
    try std.testing.expect(std.mem.startsWith(u8, dyn_inf, "AAABBBCCCDDDEEEFFFGGG"));
    try std.testing.expect(std.mem.endsWith(u8, dyn_inf, "|;:,.<>?/~` "));

    // 6. Bilinear resize and Qwen/SigLIP patch packing.
    const resized = try resizeBilinear(a, png_img, 32, 32);
    defer resized.deinit(a);
    try std.testing.expectEqual([2]u32{ 32, 32 }, .{ resized.width, resized.height });

    const q_patches = try packQwenPatchesF32(a, resized, 16, 2);
    defer a.free(q_patches);
    try std.testing.expectEqual(@as(usize, 4 * 3 * 16 * 16), q_patches.len);

    const s_patches = try packSiglipPatches(a, resized, 16);
    defer a.free(s_patches);
    try std.testing.expectEqual(@as(usize, 4 * 3 * 16 * 16), s_patches.len);

    const hw = smartResizeQwen(500, 800, 32, 65536, 1_048_576);
    try std.testing.expect(hw[0] % 32 == 0 and hw[1] % 32 == 0);
}

test "crafted pnm headers and patch dims refuse instead of panicking" {
    const a = std.testing.allocator;

    // u32 dims whose pixel count overflows npix * 3 refuse cleanly.
    try std.testing.expectError(error.InvalidPnm, decode(a, "P6\n3000000000 3000000000\n255\nx"));
    try std.testing.expectError(error.InvalidPnm, decode(a, "P5\n3000000000 3000000000\n65535\nx"));
    // ASCII channel values wider than the u32 scale factor refuse or decode.
    var asc = try decode(a, "P3\n1 1\n255\n4294967295 0 0\n");
    defer asc.deinit(a);

    // A well-formed tiny P6 still decodes.
    var ok = try decode(a, "P6\n2 1\n255\n\xFF\x00\x00\x00\xFF\x00");
    defer ok.deinit(a);
    try std.testing.expectEqual(@as(u32, 2), ok.width);

    // smart_resize clamps targets outside u32 instead of panicking.
    const big = smartResizeQwen(64, 64, 28, std.math.maxInt(u64), std.math.maxInt(u64));
    try std.testing.expectEqual(std.math.maxInt(u32), big[0]);

    // Zero and oversized patch geometry refuse.
    var tiny_px: [48]u8 = @splat(0);
    const tiny = RgbImage{ .width = 4, .height = 4, .pixels = &tiny_px };
    try std.testing.expectError(error.InvalidImage, packQwenPatchesF32(a, tiny, 0, 2));
    try std.testing.expectError(error.InvalidImage, packQwenPatchesF32(a, tiny, 16, 0));
    try std.testing.expectError(error.InvalidImage, packQwenPatchesF32(a, tiny, std.math.maxInt(u32), 1));
    try std.testing.expectError(error.InvalidImage, packSiglipPatchesF32(a, tiny, 0));

    // Resize targets that overflow the output buffer size refuse.
    try std.testing.expectError(error.InvalidImage, resizeBilinear(a, tiny, 3000000000, 3000000000));
}

fn buildSyntheticPng(a: std.mem.Allocator, w: u32, h: u32, bit_depth: u8, color_type: u8, interlace: u8, raw: []const u8) ![]u8 {
    const zbuf = try buildStoredZlib(a, raw);
    defer a.free(zbuf);
    var png_buf: std.ArrayList(u8) = .empty;
    errdefer png_buf.deinit(a);
    try png_buf.appendSlice(a, &png_sig);
    var ihdr: [13]u8 = undefined;
    std.mem.writeInt(u32, ihdr[0..4], w, .big);
    std.mem.writeInt(u32, ihdr[4..8], h, .big);
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = interlace;
    try appendPngChunk(&png_buf, a, "IHDR", &ihdr);
    try appendPngChunk(&png_buf, a, "IDAT", zbuf);
    try appendPngChunk(&png_buf, a, "IEND", &.{});
    return png_buf.toOwnedSlice(a);
}

test "png rejects invalid color_type/bit_depth pairs and dimension overflows" {
    const a = std.testing.allocator;
    const raw_sub = [_]u8{1};
    const p_zero_sub = try buildSyntheticPng(a, 1, 1, 0, 2, 0, &raw_sub);
    defer a.free(p_zero_sub);
    try std.testing.expectError(error.InvalidPng, decode(a, p_zero_sub));

    const raw_zero = [_]u8{0};
    const p_zero_gray = try buildSyntheticPng(a, 1, 1, 0, 0, 0, &raw_zero);
    defer a.free(p_zero_gray);
    try std.testing.expectError(error.InvalidPng, decode(a, p_zero_gray));

    const raw_rgb4 = [_]u8{ 0, 0x12, 0x34 };
    const p_rgb4 = try buildSyntheticPng(a, 1, 1, 4, 2, 0, &raw_rgb4);
    defer a.free(p_rgb4);
    try std.testing.expectError(error.InvalidPng, decode(a, p_rgb4));

    const raw_rgba1 = [_]u8{ 0, 0xFF };
    const p_rgba1 = try buildSyntheticPng(a, 1, 1, 1, 6, 0, &raw_rgba1);
    defer a.free(p_rgba1);
    try std.testing.expectError(error.InvalidPng, decode(a, p_rgba1));

    const raw_gray3 = [_]u8{ 0, 0xFF, 0xFF };
    const p_gray3 = try buildSyntheticPng(a, 5, 1, 3, 0, 0, &raw_gray3);
    defer a.free(p_gray3);
    try std.testing.expectError(error.InvalidPng, decode(a, p_gray3));

    const p_idx16 = try buildSyntheticPng(a, 1, 1, 16, 3, 0, &.{ 0, 0, 0 });
    defer a.free(p_idx16);
    try std.testing.expectError(error.InvalidPng, decode(a, p_idx16));

    const p_overflow = try buildSyntheticPng(a, 0xFFFF_FFFF, 0xFFFF_FFFF, 8, 2, 0, &raw_zero);
    defer a.free(p_overflow);
    try std.testing.expectError(error.InvalidPng, decode(a, p_overflow));

    const p_huge_short = try buildSyntheticPng(a, 100_000, 100_000, 8, 2, 0, &raw_zero);
    defer a.free(p_huge_short);
    try std.testing.expectError(error.InvalidPng, decode(a, p_huge_short));

    try std.testing.expectError(error.InvalidPng, owner.unfilterPngScanline(1, &.{}, null, 1));
}

test "bmp and tga reject invalid bpp, overflow, and truncated payloads before alloc" {
    const a = std.testing.allocator;
    var bmp: [54]u8 = @splat(0);
    bmp[0] = 'B';
    bmp[1] = 'M';
    std.mem.writeInt(u32, bmp[10..14], 54, .little);
    std.mem.writeInt(u32, bmp[14..18], 40, .little);
    std.mem.writeInt(i32, bmp[18..22], 100_000, .little);
    std.mem.writeInt(i32, bmp[22..26], 100_000, .little);
    std.mem.writeInt(u16, bmp[28..30], 24, .little);
    try std.testing.expectError(error.InvalidBmp, decode(a, &bmp));

    std.mem.writeInt(i32, bmp[18..22], std.math.maxInt(i32), .little);
    std.mem.writeInt(i32, bmp[22..26], std.math.maxInt(i32), .little);
    std.mem.writeInt(u16, bmp[28..30], 65535, .little);
    try std.testing.expectError(error.InvalidBmp, decode(a, &bmp));

    const tga_bad_bpp = [_]u8{ 0, 1, 1, 0, 0, 1, 0, 24, 0, 0, 0, 0, 1, 0, 1, 0, 9, 0x20, 1, 2, 3, 0 };
    try std.testing.expectError(error.InvalidTga, owner.decodeTga(a, &tga_bad_bpp));

    const tga_trunc_huge = [_]u8{ 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 24, 0x20 };
    try std.testing.expectError(error.InvalidTga, decode(a, &tga_trunc_huge));
}

test "resize, smartResizeQwen, patch packing, and clean base64 URI guards" {
    const a = std.testing.allocator;
    var short_px: [12]u8 = @splat(0);
    const bad_rgb = RgbImage{ .width = 4, .height = 4, .pixels = &short_px };
    try std.testing.expectError(error.InvalidImage, resizeBilinear(a, bad_rgb, 2, 2));
    try std.testing.expectError(error.InvalidImage, packQwenPatchesF32(a, bad_rgb, 2, 2));
    try std.testing.expectError(error.InvalidImage, packSiglipPatchesF32(a, bad_rgb, 2));

    var unaligned_px: [6 * 6 * 3]u8 = @splat(0);
    const unaligned = RgbImage{ .width = 6, .height = 6, .pixels = &unaligned_px };
    try std.testing.expectError(error.InvalidImage, packQwenPatchesF32(a, unaligned, 2, 2));

    try std.testing.expectEqual([2]u32{ 0, 0 }, smartResizeQwen(64, 64, 0, 64, 1024));
    try std.testing.expectEqual([2]u32{ 0, 0 }, smartResizeQwen(0, 64, 28, 64, 1024));
    try std.testing.expectEqual([2]u32{ 0, 0 }, smartResizeQwen(64, 0, 28, 64, 1024));

    const CountingAlloc = struct {
        inner: std.mem.Allocator,
        allocs: usize = 0,
        fn allocator(self: *@This()) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            } };
        }
        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.allocs += 1;
            return self.inner.rawAlloc(len, alignment, ret_addr);
        }
        fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.inner.rawResize(memory, alignment, new_len, ret_addr);
        }
        fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.inner.rawRemap(memory, alignment, new_len, ret_addr);
        }
        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.inner.rawFree(memory, alignment, ret_addr);
        }
    };
    var ca = CountingAlloc{ .inner = a };
    const clean_bytes = try loadImageSource(ca.allocator(), "data:image/png;base64,SGVsbG8=");
    defer ca.allocator().free(clean_bytes);
    try std.testing.expectEqualStrings("Hello", clean_bytes);
    try std.testing.expectEqual(@as(usize, 1), ca.allocs);

    const ws_bytes = try loadImageSource(a, "data:image/png;base64,SGVs\n bG8=");
    defer a.free(ws_bytes);
    try std.testing.expectEqualStrings("Hello", ws_bytes);
}
