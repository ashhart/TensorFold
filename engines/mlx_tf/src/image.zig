//! Native macOS ImageIO + CoreGraphics image decoder & VLM patch preprocessor (zero external deps).
//!
//! Decodes PNG, JPEG, WebP, HEIC, GIF, TIFF, BMP from local file paths, `file://` URIs, or
//! base64 `data:image/...;base64,...` strings, resizes with CoreGraphics high-quality interpolation,
//! and packs normalized BF16 patches for Qwen3.5-VL and Gemma 3-VL (SigLIP).
const std = @import("std");
const st = @import("safetensors.zig");

const CFDataRef = *const anyopaque;
const CGImageSourceRef = *const anyopaque;
const CGImageRef = *const anyopaque;
const CGColorSpaceRef = *const anyopaque;
const CGContextRef = *const anyopaque;

const CGRect = extern struct {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
};

const kCGImageAlphaPremultipliedLast: u32 = 1;
const kCGBitmapByteOrder32Big: u32 = 4 << 12;
const kCGInterpolationHigh: c_int = 3;

extern "c" fn CFDataCreate(allocator: ?*const anyopaque, bytes: [*]const u8, length: isize) ?CFDataRef;
extern "c" fn CFRelease(cf: ?*const anyopaque) void;
extern "c" fn CGImageSourceCreateWithData(data: CFDataRef, options: ?*const anyopaque) ?CGImageSourceRef;
extern "c" fn CGImageSourceCreateImageAtIndex(src: CGImageSourceRef, index: usize, options: ?*const anyopaque) ?CGImageRef;
extern "c" fn CGImageGetWidth(img: CGImageRef) usize;
extern "c" fn CGImageGetHeight(img: CGImageRef) usize;
extern "c" fn CGImageRelease(img: ?CGImageRef) void;
extern "c" fn CGColorSpaceCreateDeviceRGB() ?CGColorSpaceRef;
extern "c" fn CGColorSpaceRelease(cs: ?CGColorSpaceRef) void;
extern "c" fn CGBitmapContextCreate(
    data: ?*anyopaque,
    width: usize,
    height: usize,
    bits_per_component: usize,
    bytes_per_row: usize,
    space: CGColorSpaceRef,
    bitmap_info: u32,
) ?CGContextRef;
extern "c" fn CGContextSetInterpolationQuality(ctx: CGContextRef, quality: c_int) void;
extern "c" fn CGContextDrawImage(ctx: CGContextRef, rect: CGRect, img: CGImageRef) void;
extern "c" fn CGContextRelease(ctx: ?CGContextRef) void;

pub const RgbImage = struct {
    width: u32,
    height: u32,
    /// Packed RGB u8 [height * width * 3]
    pixels: []u8,

    pub fn deinit(self: RgbImage, a: std.mem.Allocator) void {
        a.free(self.pixels);
    }
};

inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

// Bit-exact BF16 table for mean=0.5, std=0.5 normalization across all 256 u8 pixel values.
const u8_to_norm_bf16: [256]u16 = blk: {
    var lut: [256]u16 = undefined;
    for (0..256) |i| {
        const norm = (@as(f32, @floatFromInt(i)) / 255.0 - 0.5) / 0.5;
        lut[i] = f32ToBf16(norm);
    }
    break :blk lut;
};

fn validateRgbBacking(rgb: RgbImage) !void {
    const px_count = std.math.mul(usize, @as(usize, rgb.height), rgb.width) catch return error.InvalidImage;
    const need_bytes = std.math.mul(usize, px_count, 3) catch return error.InvalidImage;
    if (rgb.pixels.len < need_bytes) return error.InvalidImage;
}

/// Whether a source carries its own bytes: loadImageSource opens every other source as a local path.
pub fn isInlineSource(source: []const u8) bool {
    return std.mem.startsWith(u8, source, "data:");
}

/// Base64 as browsers decode data URIs: padding is optional, so a whole quartet drops its trailing '='s first.
fn decodeBase64(a: std.mem.Allocator, payload: []const u8) ![]u8 {
    var digits = payload;
    if (digits.len % 4 == 0) {
        if (std.mem.endsWith(u8, digits, "=")) digits.len -= 1;
        if (std.mem.endsWith(u8, digits, "=")) digits.len -= 1;
    }
    const decoder = std.base64.standard_no_pad.Decoder;
    const out = try a.alloc(u8, try decoder.calcSizeForSlice(digits));
    errdefer a.free(out);
    try decoder.decode(out, digits);
    return out;
}

/// Load raw image file bytes from a local path, `file://` URI, or `data:image/...;base64,...` URI.
pub fn loadImageSource(a: std.mem.Allocator, source: []const u8) ![]u8 {
    if (isInlineSource(source)) {
        const comma = std.mem.indexOfScalar(u8, source, ',') orelse return error.InvalidDataUri;
        const b64 = source[comma + 1 ..];
        // Fast path: decode directly when payload has no ASCII whitespace (avoids full temp copy).
        if (std.mem.indexOfAny(u8, b64, "\n\r \t") == null) return decodeBase64(a, b64);
        var clean: std.ArrayList(u8) = .empty;
        defer clean.deinit(a);
        try clean.ensureTotalCapacity(a, b64.len);
        for (b64) |ch| {
            if (ch != '\n' and ch != '\r' and ch != ' ' and ch != '\t') clean.appendAssumeCapacity(ch);
        }
        return decodeBase64(a, clean.items);
    }
    const is_uri = std.mem.startsWith(u8, source, "file://");
    const path = if (is_uri) try fileUriPath(a, source["file://".len..]) else source;
    defer if (is_uri) a.free(path);
    if (path.len == 0) return error.InvalidImage;
    const mapped = try st.mapFile(a, path);
    defer st.unmapFile(mapped);
    return try a.dupe(u8, mapped);
}

/// The local path a file URI names (RFC 8089): drop a localhost authority, then decode %XX escapes.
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

pub const RgbaLayout = struct {
    pixels: usize,
    bytes_per_row: usize,
    rgba_len: usize,
    rgb_len: usize,
};

pub fn checkedRgbaLayout(w: u32, h: u32) !RgbaLayout {
    if (w == 0 or h == 0) return error.ImageDecodeFailed;
    const pixels = std.math.mul(usize, @as(usize, w), @as(usize, h)) catch return error.ImageDecodeFailed;
    const bytes_per_row = std.math.mul(usize, @as(usize, w), 4) catch return error.ImageDecodeFailed;
    const rgba_len = std.math.mul(usize, pixels, 4) catch return error.ImageDecodeFailed;
    const rgb_len = std.math.mul(usize, pixels, 3) catch return error.ImageDecodeFailed;
    return .{ .pixels = pixels, .bytes_per_row = bytes_per_row, .rgba_len = rgba_len, .rgb_len = rgb_len };
}

pub fn unpremultiplyRgbaToRgb(rgba: []const u8, rgb: []u8) !void {
    if (rgba.len % 4 != 0) return error.InvalidImage;
    const pixels = rgba.len / 4;
    const expected_rgb = std.math.mul(usize, pixels, 3) catch return error.InvalidImage;
    if (rgb.len != expected_rgb) return error.InvalidImage;
    for (0..pixels) |i| {
        const a_val = rgba[i * 4 + 3];
        if (a_val == 255) {
            rgb[i * 3 + 0] = rgba[i * 4 + 0];
            rgb[i * 3 + 1] = rgba[i * 4 + 1];
            rgb[i * 3 + 2] = rgba[i * 4 + 2];
        } else if (a_val == 0) {
            rgb[i * 3 + 0] = 255;
            rgb[i * 3 + 1] = 255;
            rgb[i * 3 + 2] = 255;
        } else {
            const inv_a = 255.0 / @as(f32, @floatFromInt(a_val));
            rgb[i * 3 + 0] = @intFromFloat(@min(255.0, @as(f32, @floatFromInt(rgba[i * 4 + 0])) * inv_a));
            rgb[i * 3 + 1] = @intFromFloat(@min(255.0, @as(f32, @floatFromInt(rgba[i * 4 + 1])) * inv_a));
            rgb[i * 3 + 2] = @intFromFloat(@min(255.0, @as(f32, @floatFromInt(rgba[i * 4 + 2])) * inv_a));
        }
    }
}

/// Query original (width, height) of encoded PNG/JPEG/WebP/HEIC bytes without full resize.
pub fn probeImageSize(bytes: []const u8) ![2]u32 {
    if (bytes.len == 0) return error.ImageDecodeFailed;
    const cf_len = std.math.cast(isize, bytes.len) orelse return error.ImageDecodeFailed;
    const cf_data = CFDataCreate(null, bytes.ptr, cf_len) orelse return error.ImageDecodeFailed;
    defer CFRelease(cf_data);
    const src = CGImageSourceCreateWithData(cf_data, null) orelse return error.ImageDecodeFailed;
    defer CFRelease(src);
    const img = CGImageSourceCreateImageAtIndex(src, 0, null) orelse return error.ImageDecodeFailed;
    defer CGImageRelease(img);
    const w = std.math.cast(u32, CGImageGetWidth(img)) orelse return error.ImageDecodeFailed;
    const h = std.math.cast(u32, CGImageGetHeight(img)) orelse return error.ImageDecodeFailed;
    if (w == 0 or h == 0) return error.ImageDecodeFailed;
    return .{ w, h };
}

/// Decode encoded image bytes into an RGB u8 buffer resized to (target_w, target_h) (0 = keep original).
pub fn decodeAndResize(a: std.mem.Allocator, bytes: []const u8, target_w: u32, target_h: u32) !RgbImage {
    if (bytes.len == 0) return error.ImageDecodeFailed;
    const cf_len = std.math.cast(isize, bytes.len) orelse return error.ImageDecodeFailed;
    const cf_data = CFDataCreate(null, bytes.ptr, cf_len) orelse return error.ImageDecodeFailed;
    defer CFRelease(cf_data);
    const src = CGImageSourceCreateWithData(cf_data, null) orelse return error.ImageDecodeFailed;
    defer CFRelease(src);
    const img = CGImageSourceCreateImageAtIndex(src, 0, null) orelse return error.ImageDecodeFailed;
    defer CGImageRelease(img);

    const ow = std.math.cast(u32, CGImageGetWidth(img)) orelse return error.ImageDecodeFailed;
    const oh = std.math.cast(u32, CGImageGetHeight(img)) orelse return error.ImageDecodeFailed;
    const w: u32 = if (target_w > 0) target_w else ow;
    const h: u32 = if (target_h > 0) target_h else oh;
    const layout = try checkedRgbaLayout(w, h);

    const rgba = try a.alloc(u8, layout.rgba_len);
    defer a.free(rgba);
    @memset(rgba, 255);

    const cs = CGColorSpaceCreateDeviceRGB() orelse return error.ImageDecodeFailed;
    defer CGColorSpaceRelease(cs);

    const ctx = CGBitmapContextCreate(
        rgba.ptr,
        w,
        h,
        8,
        layout.bytes_per_row,
        cs,
        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big,
    ) orelse return error.ImageDecodeFailed;
    defer CGContextRelease(ctx);

    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, .{ .x = 0, .y = 0, .w = @floatFromInt(w), .h = @floatFromInt(h) }, img);

    const rgb = try a.alloc(u8, layout.rgb_len);
    errdefer a.free(rgb);
    try unpremultiplyRgbaToRgb(rgba, rgb);
    return .{ .width = w, .height = h, .pixels = rgb };
}

/// Python's `round`, which transformers' `smart_resize` uses: a half goes to the even neighbour, unlike `@round`.
fn roundHalfEven(x: f64) f64 {
    const lower = @floor(x);
    const tail = x - lower;
    return lower + @as(f64, if (tail > 0.5 or (tail == 0.5 and @mod(lower, 2) != 0)) 1 else 0);
}

/// Qwen2VL / Qwen3.5-VL aspect-ratio-preserving smart resize to multiples of `factor` (= patch_size * merge_size).
pub fn smartResizeQwen(orig_h: u32, orig_w: u32, factor: u32, min_pixels: u64, max_pixels: u64) [2]u32 {
    if (factor == 0 or orig_h == 0 or orig_w == 0) return .{ 0, 0 };
    if (max_pixels == 0) return .{ factor, factor };
    const f_f: f64 = @floatFromInt(factor);
    var h_bar: f64 = roundHalfEven(@as(f64, @floatFromInt(orig_h)) / f_f) * f_f;
    var w_bar: f64 = roundHalfEven(@as(f64, @floatFromInt(orig_w)) / f_f) * f_f;
    if (h_bar < f_f) h_bar = f_f;
    if (w_bar < f_f) w_bar = f_f;

    const cur_px = h_bar * w_bar;
    const max_p: f64 = @floatFromInt(max_pixels);
    const min_p: f64 = @floatFromInt(min_pixels);
    if (cur_px > max_p) {
        const beta = @sqrt(@as(f64, @floatFromInt(@as(u64, orig_h) * orig_w)) / max_p);
        const h_fit = @floor(@as(f64, @floatFromInt(orig_h)) / beta / f_f) * f_f;
        const w_fit = @floor(@as(f64, @floatFromInt(orig_w)) / beta / f_f) * f_f;
        h_bar = @max(f_f, h_fit);
        w_bar = @max(f_f, w_fit);
        // A side raised to factor leaves the other at full scale: refit that one so the area stays in max_pixels.
        if (h_bar * w_bar > max_p) {
            if (h_fit < f_f and w_fit >= f_f) {
                w_bar = @max(f_f, @floor(max_p / f_f / f_f) * f_f);
            } else if (w_fit < f_f and h_fit >= f_f) {
                h_bar = @max(f_f, @floor(max_p / f_f / f_f) * f_f);
            }
        }
    } else if (cur_px < min_p) {
        const beta = @sqrt(min_p / @as(f64, @floatFromInt(@as(u64, orig_h) * orig_w)));
        h_bar = @ceil(@as(f64, @floatFromInt(orig_h)) * beta / f_f) * f_f;
        w_bar = @ceil(@as(f64, @floatFromInt(orig_w)) * beta / f_f) * f_f;
    }
    const u32_max_f: f64 = 4294967295.0;
    return .{ @intFromFloat(@min(h_bar, u32_max_f)), @intFromFloat(@min(w_bar, u32_max_f)) };
}

/// Pack RGB u8 image [H, W, 3] into Qwen3.5-VL BF16 patches [N, 3 * P * P] in 2x2 merge-block order
/// (bh, bw, ih, iw), channel-first [C, Ph, Pw], normalized with mean=0.5, std=0.5.
pub fn packQwenPatches(a: std.mem.Allocator, rgb: RgbImage, patch_size: u32, merge_size: u32) ![]u16 {
    if (patch_size == 0 or merge_size == 0) return error.InvalidImage;
    try validateRgbBacking(rgb);
    const gh = rgb.height / patch_size;
    const gw = rgb.width / patch_size;
    if (gh == 0 or gw == 0 or (gh % merge_size) != 0 or (gw % merge_size) != 0) return error.InvalidImage;
    const mh = gh / merge_size;
    const mw = gw / merge_size;
    const p2 = std.math.mul(usize, @as(usize, patch_size), patch_size) catch return error.InvalidImage;
    const k_dim = std.math.mul(usize, 3, p2) catch return error.InvalidImage;
    const n_patches = std.math.mul(usize, @as(usize, gh), gw) catch return error.InvalidImage;

    const out_len = std.math.mul(usize, n_patches, k_dim) catch return error.InvalidImage;
    const out = try a.alloc(u16, out_len);
    var p_idx: usize = 0;
    for (0..mh) |bh| {
        for (0..mw) |bw| {
            for (0..merge_size) |ih| {
                for (0..merge_size) |iw| {
                    const py = bh * merge_size + ih;
                    const px = bw * merge_size + iw;
                    const dst = out[p_idx * k_dim ..][0..k_dim];
                    for (0..patch_size) |dy| {
                        const y = py * patch_size + dy;
                        for (0..patch_size) |dx| {
                            const x = px * patch_size + dx;
                            const src_off = (y * rgb.width + x) * 3;
                            const sp = dy * patch_size + dx;
                            for (0..3) |c| {
                                dst[c * p2 + sp] = u8_to_norm_bf16[rgb.pixels[src_off + c]];
                            }
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }
    return out;
}

/// Pack RGB u8 image [S, S, 3] into Gemma 3-VL SigLIP BF16 patches [grid*grid, 3 * P * P] in raster order,
/// channel-first [C, Ph, Pw], normalized with mean=0.5, std=0.5.
pub fn packSiglipPatches(a: std.mem.Allocator, rgb: RgbImage, patch_size: u32) ![]u16 {
    if (patch_size == 0) return error.InvalidImage;
    try validateRgbBacking(rgb);
    const gh = rgb.height / patch_size;
    const gw = rgb.width / patch_size;
    if (gh == 0 or gw == 0) return error.InvalidImage;
    const p2 = std.math.mul(usize, @as(usize, patch_size), patch_size) catch return error.InvalidImage;
    const k_dim = std.math.mul(usize, 3, p2) catch return error.InvalidImage;
    const n_patches = std.math.mul(usize, @as(usize, gh), gw) catch return error.InvalidImage;
    const out_len = std.math.mul(usize, n_patches, k_dim) catch return error.InvalidImage;
    const out = try a.alloc(u16, out_len);
    var p_idx: usize = 0;
    for (0..gh) |py| {
        for (0..gw) |px| {
            const dst = out[p_idx * k_dim ..][0..k_dim];
            for (0..patch_size) |dy| {
                const y = py * patch_size + dy;
                for (0..patch_size) |dx| {
                    const x = px * patch_size + dx;
                    const src_off = (y * rgb.width + x) * 3;
                    const sp = dy * patch_size + dx;
                    for (0..3) |c| {
                        dst[c * p2 + sp] = u8_to_norm_bf16[rgb.pixels[src_off + c]];
                    }
                }
            }
            p_idx += 1;
        }
    }
    return out;
}

test "crafted patch dims refuse instead of panicking" {
    const a = std.testing.allocator;

    // smart_resize clamps targets outside u32 instead of panicking.
    const big = smartResizeQwen(64, 64, 28, std.math.maxInt(u64), std.math.maxInt(u64));
    try std.testing.expectEqual(std.math.maxInt(u32), big[0]);

    // Zero and oversized patch geometry refuse.
    var tiny_px: [48]u8 = @splat(0);
    const tiny = RgbImage{ .width = 4, .height = 4, .pixels = &tiny_px };
    try std.testing.expectError(error.InvalidImage, packQwenPatches(a, tiny, 0, 2));
    try std.testing.expectError(error.InvalidImage, packQwenPatches(a, tiny, 16, 0));
    try std.testing.expectError(error.InvalidImage, packQwenPatches(a, tiny, std.math.maxInt(u32), 1));
    try std.testing.expectError(error.InvalidImage, packSiglipPatches(a, tiny, 0));

    // Truncated pixel buffers and unaligned Qwen merge grids must refuse instead of panicking or leaking undef.
    var short_px: [12]u8 = @splat(7);
    const short_img = RgbImage{ .width = 4, .height = 4, .pixels = &short_px };
    try std.testing.expectError(error.InvalidImage, packQwenPatches(a, short_img, 2, 2));
    try std.testing.expectError(error.InvalidImage, packSiglipPatches(a, short_img, 2));
    const huge_img = RgbImage{ .width = std.math.maxInt(u32), .height = std.math.maxInt(u32), .pixels = &short_px };
    try std.testing.expectError(error.InvalidImage, packQwenPatches(a, huge_img, 2, 2));
    try std.testing.expectError(error.InvalidImage, packSiglipPatches(a, huge_img, 2));

    var odd_px: [6 * 6 * 3]u8 = @splat(128);
    const odd_img = RgbImage{ .width = 6, .height = 6, .pixels = &odd_px };
    try std.testing.expectError(error.InvalidImage, packQwenPatches(a, odd_img, 2, 2));

    var tiny_small_px: [2 * 2 * 3]u8 = @splat(0);
    const small_img = RgbImage{ .width = 2, .height = 2, .pixels = &tiny_small_px };
    try std.testing.expectError(error.InvalidImage, packQwenPatches(a, small_img, 4, 1));
    try std.testing.expectError(error.InvalidImage, packSiglipPatches(a, small_img, 4));

    // Degenerate zero geometry in smartResizeQwen must return {0, 0} without NaN/div-by-zero panic.
    try std.testing.expectEqual([2]u32{ 0, 0 }, smartResizeQwen(64, 64, 0, 3136, 1000000));
    try std.testing.expectEqual([2]u32{ 0, 0 }, smartResizeQwen(0, 64, 28, 3136, 1000000));
    try std.testing.expectEqual([2]u32{ 0, 0 }, smartResizeQwen(64, 0, 28, 3136, 1000000));
}

test "loadImageSource data URI avoids temp copy when clean and matches whitespace-wrapped payload" {
    const CountingAlloc = struct {
        child: std.mem.Allocator,
        allocs: usize = 0,

        fn allocator(self: *@This()) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            } };
        }
        fn allocFn(ctx: *anyopaque, len: usize, align_val: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.allocs += 1;
            return self.child.rawAlloc(len, align_val, ret_addr);
        }
        fn resizeFn(ctx: *anyopaque, mem: []u8, align_val: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.child.rawResize(mem, align_val, new_len, ret_addr);
        }
        fn remapFn(ctx: *anyopaque, mem: []u8, align_val: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.child.rawRemap(mem, align_val, new_len, ret_addr);
        }
        fn freeFn(ctx: *anyopaque, mem: []u8, align_val: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.child.rawFree(mem, align_val, ret_addr);
        }
    };

    var ca = CountingAlloc{ .child = std.testing.allocator };
    const clean = try loadImageSource(ca.allocator(), "data:image/png;base64,SGVsbG8gd29ybGQh");
    defer ca.allocator().free(clean);
    try std.testing.expectEqualStrings("Hello world!", clean);
    try std.testing.expectEqual(@as(usize, 1), ca.allocs);

    const wrapped = try loadImageSource(std.testing.allocator, "data:image/png;base64,SGVs\r\nbG8g d29y\tbGQh\n");
    defer std.testing.allocator.free(wrapped);
    try std.testing.expectEqualStrings("Hello world!", wrapped);
    try std.testing.expectError(error.InvalidDataUri, loadImageSource(std.testing.allocator, "data:image/png;base64"));
}

test "image: base64 data URIs decode with or without their padding, as browsers decode them" {
    const a = std.testing.allocator;
    const Case = struct { b64: []const u8, want: []const u8 };
    for ([_]Case{
        .{ .b64 = "SGVsbG8=", .want = "Hello" },
        .{ .b64 = "SGVsbG8", .want = "Hello" },
        .{ .b64 = "SGVsbA==", .want = "Hell" },
        .{ .b64 = "SGVsbA", .want = "Hell" },
        .{ .b64 = "SGVs\r\nbA", .want = "Hell" },
        .{ .b64 = "AQID/+8", .want = "\x01\x02\x03\xff\xef" },
        .{ .b64 = "", .want = "" },
    }) |c| {
        const uri = try std.fmt.allocPrint(a, "data:image/png;base64,{s}", .{c.b64});
        defer a.free(uri);
        const got = try loadImageSource(a, uri);
        defer a.free(got);
        try std.testing.expectEqualStrings(c.want, got);
    }
    for ([_][]const u8{ "SGVsb", "SGVsbG8==", "SGVsbA=", "SGV=bG8=", "S===", "====", "AQID_-8" }) |bad| {
        const uri = try std.fmt.allocPrint(a, "data:image/png;base64,{s}", .{bad});
        defer a.free(uri);
        try std.testing.expect(std.meta.isError(loadImageSource(a, uri)));
    }
}

test "security: only data: URIs are inline; every other source is a path the loader would open" {
    try std.testing.expect(isInlineSource("data:image/png;base64,SGVsbG8="));
    const paths = [_][]const u8{ "a.png", "/etc/hosts", "file:///etc/hosts", "\\\\host\\share\\x.png", "DATA:image/png;base64,SGVsbG8=", "" };
    for (paths) |path| try std.testing.expect(!isInlineSource(path));
}

test "patch packing matches scalar bf16 normalization bit-for-bit across all 256 byte values" {
    const a = std.testing.allocator;
    // 16x16 RGB image covers 256 pixels * 3 channels = 768 bytes, hitting every byte 0..255.
    var px: [16 * 16 * 3]u8 = undefined;
    for (0..px.len) |i| px[i] = @intCast((i * 13 + 7) & 0xFF);
    const rgb = RgbImage{ .width = 16, .height = 16, .pixels = &px };

    const qwen = try packQwenPatches(a, rgb, 4, 2);
    defer a.free(qwen);
    try std.testing.expectEqual(@as(usize, 16 * 3 * 16), qwen.len);

    var pi: usize = 0;
    for (0..2) |bh| {
        for (0..2) |bw| {
            for (0..2) |ih| {
                for (0..2) |iw| {
                    const py = bh * 2 + ih;
                    const px_i = bw * 2 + iw;
                    const dst = qwen[pi * 48 ..][0..48];
                    for (0..4) |dy| {
                        for (0..4) |dx| {
                            const src = ((py * 4 + dy) * 16 + (px_i * 4 + dx)) * 3;
                            const sp = dy * 4 + dx;
                            for (0..3) |c| {
                                const ref = f32ToBf16((@as(f32, @floatFromInt(px[src + c])) / 255.0 - 0.5) / 0.5);
                                try std.testing.expectEqual(ref, dst[c * 16 + sp]);
                            }
                        }
                    }
                    pi += 1;
                }
            }
        }
    }

    const siglip = try packSiglipPatches(a, rgb, 4);
    defer a.free(siglip);
    try std.testing.expectEqual(@as(usize, 16 * 3 * 16), siglip.len);
    for (0..4) |py| {
        for (0..4) |px_i| {
            const dst = siglip[(py * 4 + px_i) * 48 ..][0..48];
            for (0..4) |dy| {
                for (0..4) |dx| {
                    const src = ((py * 4 + dy) * 16 + (px_i * 4 + dx)) * 3;
                    const sp = dy * 4 + dx;
                    for (0..3) |c| {
                        const ref = f32ToBf16((@as(f32, @floatFromInt(px[src + c])) / 255.0 - 0.5) / 0.5);
                        try std.testing.expectEqual(ref, dst[c * 16 + sp]);
                    }
                }
            }
        }
    }
}

test "smartResizeQwen rounds a half to even like transformers' smart_resize, not away from zero" {
    // Python's round(12.5) is 12: a 400x400 image at factor 32 is 384x384, and 1280x720 (22.5 rows) is 704x1280.
    try std.testing.expectEqual([2]u32{ 384, 384 }, smartResizeQwen(400, 400, 32, 65536, 16_777_216));
    try std.testing.expectEqual([2]u32{ 704, 1280 }, smartResizeQwen(720, 1280, 32, 65536, 16_777_216));
    try std.testing.expectEqual([2]u32{ 64, 1600 }, smartResizeQwen(80, 1600, 32, 65536, 16_777_216));
    // An odd half still rounds up (3.5 to 4), and a non-tie keeps rounding to nearest (18.75 to 19).
    try std.testing.expectEqual([2]u32{ 128, 608 }, smartResizeQwen(112, 600, 32, 65536, 16_777_216));
}

test {
    _ = @import("image_bounds_test.zig");
}

test "smartResizeQwen keeps extreme aspect ratios within max_pixels" {
    const max: u64 = 1 << 20;
    for ([_][2]u32{ .{ 1, 1 << 26 }, .{ 1 << 26, 1 }, .{ 1, 100000 }, .{ 70000, 3 } }) |hw| {
        const out = smartResizeQwen(hw[0], hw[1], 32, 65536, max);
        try std.testing.expect(@as(u64, out[0]) * out[1] <= max);
        try std.testing.expect(out[0] >= 32 and out[1] >= 32 and out[0] % 32 == 0 and out[1] % 32 == 0);
    }
    try std.testing.expectEqual([2]u32{ 32, 32768 }, smartResizeQwen(1, 1 << 26, 32, 65536, max));
    try std.testing.expectEqual([2]u32{ 32768, 32 }, smartResizeQwen(1 << 26, 1, 32, 65536, max));
    try std.testing.expectEqual([2]u32{ 64, 14464 }, smartResizeQwen(200, 40000, 32, 65536, max));
    try std.testing.expectEqual([2]u32{ 28, 28 }, smartResizeQwen(64, 64, 28, 0, 0));
}

test "file URIs decode percent escapes and a localhost authority before opening" {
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
    try std.testing.expectError(error.InvalidImage, loadImageSource(a, "file://"));
}
