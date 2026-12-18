// Pure-Zig cross-platform image decoder (PNG, BMP, TGA, PPM/PGM), bilinear resizer, and VLM patch packer.
pub const std = @import("std");
pub const os = @import("os.zig");

pub const Error = error{
    InvalidDataUri,
    UnsupportedFormat,
    InvalidImage,
    InvalidPng,
    InvalidDeflate,
    InvalidBmp,
    InvalidTga,
    InvalidPnm,
    OutOfMemory,
};

/// Decoded images hold at most 8192 x 8192 pixels (192 MiB of RGB); larger headers are refused before allocating.
pub const max_pixels: u64 = 1 << 26;

/// RGB bytes of a `w` x `h` image, or null past `max_pixels`; each decoder refuses with its own format error.
pub fn rgbBytes(w: u32, h: u32) ?usize {
    const n = @as(u64, w) * h;
    if (n > max_pixels) return null;
    return @intCast(n * 3);
}

pub const RgbImage = struct {
    width: u32,
    height: u32,
    pixels: []u8,

    pub fn deinit(self: RgbImage, a: std.mem.Allocator) void {
        a.free(self.pixels);
    }
};

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

pub inline fn compositeAlphaWhite(c: u8, alpha: u8) u8 {
    if (alpha == 255) return c;
    if (alpha == 0) return 255;
    const a32: u32 = alpha;
    const num: u32 = @as(u32, c) * a32 + 255 * (255 - a32) + 127;
    return @intCast(num / 255);
}

// Padding is optional, as in browsers' data URIs: a whole quartet drops its trailing '='s before decoding.
fn decodeBase64Payload(a: std.mem.Allocator, payload: []const u8, url_safe: bool) ![]u8 {
    var digits = payload;
    if (digits.len % 4 == 0) {
        if (std.mem.endsWith(u8, digits, "=")) digits.len -= 1;
        if (std.mem.endsWith(u8, digits, "=")) digits.len -= 1;
    }
    const decoder = if (url_safe) std.base64.url_safe_no_pad.Decoder else std.base64.standard_no_pad.Decoder;
    const dec_len = decoder.calcSizeForSlice(digits) catch return error.InvalidDataUri;
    const out = try a.alloc(u8, dec_len);
    errdefer a.free(out);
    decoder.decode(out, digits) catch return error.InvalidDataUri;
    return out;
}

// Whether a source carries its own bytes: loadImageSource opens every other source as a local path.
pub fn isInlineSource(source: []const u8) bool {
    return std.mem.startsWith(u8, source, "data:");
}

// Whether every image of a network request is inline: a server never opens a path its client names.
pub fn allInline(sources: []const []const u8) bool {
    for (sources) |source| if (!isInlineSource(source)) return false;
    return true;
}

// Load raw image bytes from a local path, file:// URI, or data:image/...;base64,... URI.
pub fn loadImageSource(a: std.mem.Allocator, source: []const u8) ![]u8 {
    if (isInlineSource(source)) {
        const comma = std.mem.indexOfScalar(u8, source, ',') orelse return error.InvalidDataUri;
        const b64 = source[comma + 1 ..];
        if (std.mem.indexOfAny(u8, b64, "\n\r \t") == null) {
            const url_safe = std.mem.indexOfAny(u8, b64, "-_") != null;
            return decodeBase64Payload(a, b64, url_safe);
        }
        var clean: std.ArrayList(u8) = .empty;
        defer clean.deinit(a);
        try clean.ensureTotalCapacity(a, b64.len);
        var url_safe = false;
        for (b64) |ch| {
            if (ch == '\n' or ch == '\r' or ch == ' ' or ch == '\t') continue;
            if (ch == '-' or ch == '_') url_safe = true;
            try clean.append(a, ch);
        }
        return decodeBase64Payload(a, clean.items, url_safe);
    }
    if (!std.mem.startsWith(u8, source, "file://")) return try os.readFileAlloc(a, source);
    const path = try fileUriPath(a, source["file://".len..]);
    defer a.free(path);
    return try os.readFileAlloc(a, path);
}

// The local path a file URI names (RFC 8089): drop a localhost authority, then decode %XX escapes.
fn fileUriPath(a: std.mem.Allocator, uri_rest: []const u8) ![]u8 {
    const rest = if (std.ascii.startsWithIgnoreCase(uri_rest, "localhost/")) uri_rest["localhost".len..] else uri_rest;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.ensureTotalCapacity(a, rest.len);
    var i: usize = 0;
    while (i < rest.len) {
        if (rest[i] == '%' and i + 2 < rest.len) {
            const hi = std.fmt.charToDigit(rest[i + 1], 16) catch null;
            const lo = std.fmt.charToDigit(rest[i + 2], 16) catch null;
            if (hi != null and lo != null) {
                const byte = hi.? * 16 + lo.?;
                if (byte == 0) return error.InvalidFileUri;
                out.appendAssumeCapacity(byte);
                i += 3;
                continue;
            }
        }
        out.appendAssumeCapacity(rest[i]);
        i += 1;
    }
    return out.toOwnedSlice(a);
}

pub const png_sig = [8]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };

pub fn isPng(bytes: []const u8) bool {
    return bytes.len >= 24 and std.mem.eql(u8, bytes[0..8], &png_sig);
}

pub fn isBmp(bytes: []const u8) bool {
    return bytes.len >= 26 and bytes[0] == 'B' and bytes[1] == 'M';
}

pub fn isPnm(bytes: []const u8) bool {
    if (bytes.len < 4 or bytes[0] != 'P') return false;
    const c = bytes[1];
    const sep = bytes[2];
    const ok_magic = (c == '2' or c == '3' or c == '5' or c == '6');
    const ok_sep = (sep == ' ' or sep == '\n' or sep == '\r' or sep == '\t' or sep == '#');
    return ok_magic and ok_sep;
}

pub fn isTga(bytes: []const u8) bool {
    if (bytes.len < 18) return false;
    const cmap_type = bytes[1];
    const img_type = bytes[2];
    if (cmap_type > 1) return false;
    const valid_type = (img_type == 1 or img_type == 2 or img_type == 3 or img_type == 9 or img_type == 10 or img_type == 11);
    if (!valid_type) return false;
    const w = std.mem.readInt(u16, bytes[12..14], .little);
    const h = std.mem.readInt(u16, bytes[14..16], .little);
    const bpp = bytes[16];
    const valid_bpp = (bpp == 8 or bpp == 16 or bpp == 24 or bpp == 32);
    return w > 0 and h > 0 and valid_bpp;
}

// Query original (width, height) from PNG, BMP, PPM/PGM, or TGA headers.
pub fn probeImageSize(bytes: []const u8) ![2]u32 {
    if (isPng(bytes)) {
        if (!std.mem.eql(u8, bytes[12..16], "IHDR")) return error.InvalidPng;
        const w = std.mem.readInt(u32, bytes[16..20], .big);
        const h = std.mem.readInt(u32, bytes[20..24], .big);
        if (w == 0 or h == 0) return error.InvalidPng;
        return .{ w, h };
    }
    if (isBmp(bytes)) {
        const w_i = std.mem.readInt(i32, bytes[18..22], .little);
        const h_i = std.mem.readInt(i32, bytes[22..26], .little);
        if (w_i <= 0 or h_i == 0) return error.InvalidBmp;
        const h_abs: u32 = @intCast(if (h_i < 0) -@as(i64, h_i) else @as(i64, h_i));
        return .{ @intCast(w_i), h_abs };
    }
    if (isPnm(bytes)) {
        var pos: usize = 2;
        const w = try parsePnmUint(bytes, &pos);
        const h = try parsePnmUint(bytes, &pos);
        if (w == 0 or h == 0) return error.InvalidPnm;
        return .{ w, h };
    }
    if (isTga(bytes)) {
        const w: u32 = std.mem.readInt(u16, bytes[12..14], .little);
        const h: u32 = std.mem.readInt(u16, bytes[14..16], .little);
        return .{ w, h };
    }
    return error.UnsupportedFormat;
}

// Decode PNG, BMP, PPM/PGM, or TGA bytes into packed RGB u8 image.
pub fn decode(a: std.mem.Allocator, bytes: []const u8) !RgbImage {
    if (isPng(bytes)) return decodePng(a, bytes);
    if (isBmp(bytes)) return decodeBmp(a, bytes);
    if (isPnm(bytes)) return decodePnm(a, bytes);
    if (isTga(bytes)) return decodeTga(a, bytes);
    return error.UnsupportedFormat;
}

// Decode encoded image bytes and optionally resize with bilinear interpolation (0 keeps original dim).
pub fn decodeAndResize(a: std.mem.Allocator, bytes: []const u8, target_w: u32, target_h: u32) !RgbImage {
    const raw = try decode(a, bytes);
    const w = if (target_w > 0) target_w else raw.width;
    const h = if (target_h > 0) target_h else raw.height;
    if (w == raw.width and h == raw.height) return raw;
    defer raw.deinit(a);
    return resizeBilinear(a, raw, w, h);
}

pub const resizeBilinear = @import("image_resize.zig").resizeBilinear;
pub const smartResizeQwen = @import("image_resize.zig").smartResizeQwen;
pub const packQwenPatches = @import("image_resize.zig").packQwenPatches;
pub const packQwenPatchesF32 = @import("image_resize.zig").packQwenPatchesF32;
pub const packSiglipPatches = @import("image_resize.zig").packSiglipPatches;
pub const packSiglipPatchesF32 = @import("image_resize.zig").packSiglipPatchesF32;
pub const skipPnmWs = @import("image_formats.zig").skipPnmWs;
pub const parsePnmUint = @import("image_formats.zig").parsePnmUint;
pub const decodePnm = @import("image_formats.zig").decodePnm;
pub const decodeBmp = @import("image_formats.zig").decodeBmp;
pub const readTgaPixel = @import("image_formats.zig").readTgaPixel;
pub const decodeTga = @import("image_formats.zig").decodeTga;
pub const BitReader = @import("image_inflate.zig").BitReader;
pub const HuffTable = @import("image_inflate.zig").HuffTable;
pub const len_base = @import("image_inflate.zig").len_base;
pub const len_extra = @import("image_inflate.zig").len_extra;
pub const dist_base = @import("image_inflate.zig").dist_base;
pub const dist_extra = @import("image_inflate.zig").dist_extra;
pub const cl_order = @import("image_inflate.zig").cl_order;
pub const inflateZlib = @import("image_inflate.zig").inflateZlib;
pub const paethPredictor = @import("image_inflate.zig").paethPredictor;
pub const unfilterPngScanline = @import("image_png.zig").unfilterPngScanline;
pub const scaleSampleToU8 = @import("image_png.zig").scaleSampleToU8;
pub const writePngRowToRgb = @import("image_png.zig").writePngRowToRgb;
pub const decodePng = @import("image_png.zig").decodePng;
pub const appendPngChunk = @import("image_test.zig").appendPngChunk;
pub const buildStoredZlib = @import("image_test.zig").buildStoredZlib;
test {
    _ = @import("image_test.zig");
}

test "image: f32ToBf16 retains NaNs without wrapping to infinities or zeros" {
    const Case = struct { in_bits: u32, out_bits: u16 };
    const cases = [_]Case{
        .{ .in_bits = 0x7f800001, .out_bits = 0x7fc0 },
        .{ .in_bits = 0xff800001, .out_bits = 0xffc0 },
        .{ .in_bits = 0x7fffffff, .out_bits = 0x7fff },
        .{ .in_bits = 0xffffffff, .out_bits = 0xffff },
        .{ .in_bits = 0x00000000, .out_bits = 0x0000 },
        .{ .in_bits = 0x80000000, .out_bits = 0x8000 },
        .{ .in_bits = 0x7f800000, .out_bits = 0x7f80 },
        .{ .in_bits = 0xff800000, .out_bits = 0xff80 },
        .{ .in_bits = 0x3f808000, .out_bits = 0x3f80 },
        .{ .in_bits = 0x3f818000, .out_bits = 0x3f82 },
        .{ .in_bits = 0xbf808000, .out_bits = 0xbf80 },
        .{ .in_bits = 0xbf818000, .out_bits = 0xbf82 },
    };
    for (cases) |c| {
        try std.testing.expectEqual(c.out_bits, f32ToBf16(@bitCast(c.in_bits)));
    }
}

test "image: file URIs decode percent escapes and a localhost authority before opening" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "my image#1.png", .data = "spaced" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "100%.png", .data = "percent" });
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    const Case = struct { fmt: []const u8, want: []const u8 };
    const cases = [_]Case{
        .{ .fmt = "file://{s}/my%20image%231.png", .want = "spaced" },
        .{ .fmt = "file://localhost{s}/my%20image%231.png", .want = "spaced" },
        .{ .fmt = "file://LOCALHOST{s}/my%20image%231.png", .want = "spaced" },
        .{ .fmt = "file://{s}/my image#1.png", .want = "spaced" },
        .{ .fmt = "{s}/my image#1.png", .want = "spaced" },
        .{ .fmt = "file://{s}/100%25.png", .want = "percent" },
        .{ .fmt = "file://{s}/100%.png", .want = "percent" },
    };
    inline for (cases) |c| {
        const uri = try std.fmt.allocPrint(a, c.fmt, .{dir});
        defer a.free(uri);
        const got = try loadImageSource(a, uri);
        defer a.free(got);
        try std.testing.expectEqualStrings(c.want, got);
    }
    const nul = try std.fmt.allocPrint(a, "file://{s}/my%00image.png", .{dir});
    defer a.free(nul);
    try std.testing.expectError(error.InvalidFileUri, loadImageSource(a, nul));
}

test "image: base64 data URIs decode with or without padding, in either alphabet" {
    const a = std.testing.allocator;
    const Case = struct { uri: []const u8, want: []const u8 };
    const cases = [_]Case{
        .{ .uri = "data:image/png;base64,SGVsbG8=", .want = "Hello" },
        .{ .uri = "data:image/png;base64,SGVsbG8", .want = "Hello" },
        .{ .uri = "data:image/png;base64,SGVsbA==", .want = "Hell" },
        .{ .uri = "data:image/png;base64,SGVsbA", .want = "Hell" },
        .{ .uri = "data:image/png;base64,SGVs\n bA", .want = "Hell" },
        .{ .uri = "data:image/png;base64,AQID_-8", .want = "\x01\x02\x03\xff\xef" },
        .{ .uri = "data:image/png;base64,AQID_-8=", .want = "\x01\x02\x03\xff\xef" },
        .{ .uri = "data:image/png;base64,", .want = "" },
    };
    for (cases) |c| {
        const got = try loadImageSource(a, c.uri);
        defer a.free(got);
        try std.testing.expectEqualStrings(c.want, got);
    }
    for ([_][]const u8{ "SGVsb", "SGVsbG8==", "SGVsbA=", "SGV=bG8=", "S===", "====" }) |bad| {
        const uri = try std.fmt.allocPrint(a, "data:image/png;base64,{s}", .{bad});
        defer a.free(uri);
        try std.testing.expectError(error.InvalidDataUri, loadImageSource(a, uri));
    }
}
