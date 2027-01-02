//! PNG, JPEG, WebP, GIF, BMP or TIFF bytes to RGB, EXIF-oriented, alpha over white (as images.py loaded them).

const std = @import("std");
const Allocator = std.mem.Allocator;
pub const png = @import("png.zig");
pub const png_writer = @import("png_writer.zig");
pub const jpeg = @import("jpeg.zig");
pub const webp = @import("webp.zig");
pub const gif = @import("gif.zig");
pub const bmp = @import("bmp.zig");
pub const tiff = @import("tiff.zig");
pub const runtime = @import("runtime.zig");
pub const resample = @import("resample.zig");
pub const tags = @import("tags.zig");
pub const identity = @import("identity.zig");
pub const patches = @import("patches.zig");
pub const glm5_next = @import("glm5_next.zig");
pub const normalize = @import("normalize.zig");
pub const test_png = @import("test_png.zig");

pub const Error = error{ Invalid, Oversized, Animated, CmykJpeg, NoJpegLibrary, JpegLibraryVersion, NoWebpLibrary, WebpLibraryVersion, OutOfMemory };

/// 0.6.6's ImageLimits for one picture.
pub const max_side = @import("sys").picture_limits.default_side;
pub const max_pixels = @import("sys").picture_limits.default_pixels;

/// Pillow's MAX_IMAGE_PIXELS: its open warned past it, and 0.6.6 raised that warning as invalid bytes.
pub const bomb_pixels = @import("sys").picture_limits.bomb_pixels;

/// A header's size as 0.6.6 judged it: Pillow's open (no pixels, or past its bomb bound: invalid), then its limits.
pub fn fits(width: u64, height: u64) error{ Invalid, Oversized }!void {
    return (Limits{}).fits(width, height);
}

/// A caller's decoded-image budget, checked before a codec allocates pixel storage.
pub const Limits = struct {
    side: u64 = max_side,
    pixels: u64 = max_pixels,

    pub fn fits(limits: Limits, width: u64, height: u64) error{ Invalid, Oversized }!void {
        if (limits.side == 0 or limits.pixels == 0 or width == 0 or height == 0) return error.Invalid;
        const count = std.math.mul(u64, width, height) catch return error.Invalid;
        if (count > bomb_pixels) return error.Invalid;
        if (@max(width, height) > limits.side or count > limits.pixels) return error.Oversized;
    }
};

/// Decoded samples before orientation: 3 (RGB) or 4 (RGBA) bytes a pixel, and the orientation the tags give.
pub const Samples = struct {
    width: usize,
    height: usize,
    channels: usize,
    data: []u8,
    orientation: u32 = 1,
};

/// Oriented RGB rows, three bytes a pixel.
pub const Rgb = struct {
    width: usize,
    height: usize,
    pixels: []u8,

    pub fn deinit(r: *Rgb, a: Allocator) void {
        a.free(r.pixels);
        r.* = undefined;
    }
};

pub const Format = enum { png, jpeg, webp, gif, bmp, tiff, unknown };

/// The format Pillow opens (0.6.6 opened PNG, JPEG and WebP; native also opens GIF, BMP and TIFF).
pub fn sniff(bytes: []const u8) Format {
    if (std.mem.startsWith(u8, bytes, png.signature)) return .png;
    if (std.mem.startsWith(u8, bytes, "\xff\xd8\xff")) return .jpeg;
    if (bytes.len >= 12 and std.mem.startsWith(u8, bytes, "RIFF") and std.mem.eql(u8, bytes[8..12], "WEBP")) return .webp;
    if (std.mem.startsWith(u8, bytes, "GIF87a") or std.mem.startsWith(u8, bytes, "GIF89a")) return .gif;
    if (std.mem.startsWith(u8, bytes, "BM")) return .bmp;
    if (std.mem.startsWith(u8, bytes, "II\x2a\x00") or std.mem.startsWith(u8, bytes, "MM\x00\x2a")) return .tiff;
    return .unknown;
}

/// The width and height named by a PNG, JPEG or WebP header without decoding pixels, or null if unrecognized.
pub fn headerSize(bytes: []const u8) ?[2]u32 {
    const wh = pngHeaderSize(bytes) orelse jpegHeaderSize(bytes) orelse webpHeaderSize(bytes) orelse return null;
    return if (wh[0] > 0 and wh[1] > 0) wh else null;
}

fn pngHeaderSize(b: []const u8) ?[2]u32 {
    if (b.len < 24 or !std.mem.startsWith(u8, b, png.signature) or !std.mem.eql(u8, b[12..16], "IHDR")) return null;
    return .{ std.mem.readInt(u32, b[16..20], .big), std.mem.readInt(u32, b[20..24], .big) };
}

fn jpegHeaderSize(b: []const u8) ?[2]u32 {
    if (b.len < 4 or b[0] != 0xFF or b[1] != 0xD8) return null;
    var i: usize = 2;
    while (i + 4 <= b.len) {
        if (b[i] != 0xFF) return null;
        while (i < b.len and b[i] == 0xFF) i += 1;
        if (i >= b.len) return null;
        const m = b[i];
        i += 1;
        if (m == 0xD8 or m == 0xD9 or (m >= 0xD0 and m <= 0xD7) or m == 0x01) continue;
        if (i + 2 > b.len) return null;
        const n: usize = std.mem.readInt(u16, b[i..][0..2], .big);
        if (n < 2 or i + n > b.len) return null;
        if (m == 0xC0 or m == 0xC1 or m == 0xC2) {
            if (n < 7) return null;
            return .{ std.mem.readInt(u16, b[i + 5 ..][0..2], .big), std.mem.readInt(u16, b[i + 3 ..][0..2], .big) };
        }
        i += n;
    }
    return null;
}

fn webpHeaderSize(b: []const u8) ?[2]u32 {
    if (b.len < 30 or !std.mem.eql(u8, b[0..4], "RIFF") or !std.mem.eql(u8, b[8..12], "WEBP")) return null;
    const chunk = b[12..16];
    if (std.mem.eql(u8, chunk, "VP8X"))
        return .{ 1 + @as(u32, std.mem.readInt(u24, b[24..27], .little)), 1 + @as(u32, std.mem.readInt(u24, b[27..30], .little)) };
    if (std.mem.eql(u8, chunk, "VP8 ") and std.mem.eql(u8, b[23..26], "\x9d\x01\x2a"))
        return .{ std.mem.readInt(u16, b[26..28], .little) & 0x3fff, std.mem.readInt(u16, b[28..30], .little) & 0x3fff };
    if (std.mem.eql(u8, chunk, "VP8L") and b[20] == 0x2f) {
        const bits = std.mem.readInt(u32, b[21..25], .little);
        return .{ (bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1 };
    }
    return null;
}

/// Active server-configured limits on this thread, or the built-in defaults (8192 px/side, 16 MiP).
pub fn effectiveLimits() Limits {
    if (@import("sys").picture_limits.current()) |l| return .{ .side = l.side, .pixels = l.pixels };
    return .{};
}

/// Active explicit server limits on this thread, keeping `defaults` for any field not explicitly configured.
pub fn effectiveLimitsWithDefaults(defaults: Limits) Limits {
    if (@import("sys").picture_limits.current()) |l| return .{
        .side = l.resolveSide(defaults.side),
        .pixels = l.resolvePixels(defaults.pixels),
    };
    return defaults;
}

/// PNG, JPEG, WebP, GIF, BMP or TIFF bytes to RGB: decoded, ImageOps.exif_transpose, alpha pasted over white.
pub fn decode(io: std.Io, a: Allocator, bytes: []const u8) Error!Rgb {
    return decodeWithLimits(io, a, bytes, effectiveLimits());
}

pub fn decodeWithLimits(io: std.Io, a: Allocator, bytes: []const u8, limits: Limits) Error!Rgb {
    const s = switch (sniff(bytes)) {
        .png => try png.decodeWithLimits(a, bytes, limits),
        .jpeg => try jpeg.decodeWithLimits(io, a, bytes, limits),
        .webp => try webp.decodeWithLimits(io, a, bytes, limits),
        .gif => try gif.decodeWithLimits(a, bytes, limits),
        .bmp => try bmp.decodeWithLimits(a, bytes, limits),
        .tiff => try tiff.decodeWithLimits(a, bytes, limits),
        .unknown => return error.Invalid,
    };
    return finishOwned(a, s);
}

/// 0.6.6's words for each refusal.
pub fn problem(err: Error) []const u8 {
    return switch (err) {
        error.Oversized => "image dimensions exceed the decoded pixel limit",
        error.Animated => "animated and multipage images are unsupported; send a single frame",
        error.CmykJpeg => cmyk,
        error.NoJpegLibrary => jpeg.missing,
        error.JpegLibraryVersion => jpeg.wrong_version,
        error.NoWebpLibrary => webp.missing,
        error.WebpLibraryVersion => webp.wrong_version,
        error.OutOfMemory => "out of memory decoding the image",
        error.Invalid => "image bytes are invalid or unsupported; use JPEG, PNG, WebP, GIF, BMP or TIFF",
    };
}

/// A CMYK JPEG: 0.6.6 converted it with Pillow's own CMYK formula; this decoder refuses it by name.
const cmyk = "CMYK JPEG images are unsupported here; send an RGB or grayscale JPEG, or a PNG";

/// The words for the refusals only the decoder knows (the libraries, CMYK), for callers that word the rest themselves.
pub fn decoderProblem(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.CmykJpeg => cmyk,
        error.NoJpegLibrary => jpeg.missing,
        error.JpegLibraryVersion => jpeg.wrong_version,
        error.NoWebpLibrary => webp.missing,
        error.WebpLibraryVersion => webp.wrong_version,
        else => null,
    };
}

/// The width and height of `s` once oriented: orientations 5-8 swap them.
pub fn orientedSize(s: Samples) [2]usize {
    return if (s.orientation >= 5 and s.orientation <= 8) .{ s.height, s.width } else .{ s.width, s.height };
}

/// The stored (column, row) the oriented pixel (x, y) reads; an orientation outside 2-8 keeps the picture as stored.
pub fn orientedFrom(s: Samples, x: usize, y: usize) [2]usize {
    return switch (s.orientation) {
        2 => .{ s.width - 1 - x, y },
        3 => .{ s.width - 1 - x, s.height - 1 - y },
        4 => .{ x, s.height - 1 - y },
        5 => .{ y, x },
        6 => .{ y, s.height - 1 - x },
        7 => .{ s.width - 1 - y, s.height - 1 - x },
        8 => .{ s.width - 1 - y, x },
        else => .{ x, y },
    };
}

/// The transpose for an orientation (2-8; any other value keeps the picture as stored), then alpha over white.
pub fn finish(a: Allocator, s: Samples) Allocator.Error!Rgb {
    const w, const h = orientedSize(s);
    const out = try a.alloc(u8, w * h * 3);
    // three channels and an orientation that keeps the picture as stored: overWhite(v, 255) is v
    if (s.channels == 3 and (s.orientation < 2 or s.orientation > 8)) {
        @memcpy(out, s.data[0 .. w * h * 3]);
        return .{ .width = w, .height = h, .pixels = out };
    }
    for (0..h) |y| for (0..w) |x| {
        const sx, const sy = orientedFrom(s, x, y);
        const px = s.data[(sy * s.width + sx) * s.channels ..][0..s.channels];
        const alpha: u8 = if (s.channels == 4) px[3] else 255;
        for (out[(y * w + x) * 3 ..][0..3], px[0..3]) |*c, v| c.* = overWhite(v, alpha);
    };
    return .{ .width = w, .height = h, .pixels = out };
}

/// `finish` for a `Samples` the caller owned: an identity pixel map moves `s.data` into `Rgb`; other paths free it.
pub fn finishOwned(a: Allocator, s: Samples) Allocator.Error!Rgb {
    const w, const h = orientedSize(s);
    if (s.channels == 3 and s.data.len == w * h * 3 and (s.orientation < 2 or s.orientation > 8)) {
        return .{ .width = w, .height = h, .pixels = s.data };
    }
    defer a.free(s.data);
    return finish(a, s);
}

/// `c` at `alpha` over white, rounded as an exact division by 255 (an opaque pixel keeps its value).
pub fn overWhite(c: u8, alpha: u8) u8 {
    const t = @as(u32, 255) * (255 - alpha) + @as(u32, c) * alpha + 128;
    return @intCast((t + (t >> 8)) >> 8);
}

test {
    _ = png;
    _ = png_writer;
    _ = jpeg;
    _ = webp;
    _ = gif;
    _ = bmp;
    _ = tiff;
    _ = resample;
    _ = tags;
    _ = identity;
    _ = patches;
    _ = normalize;
    _ = @import("normalize_test.zig");
    _ = @import("picture_test.zig");
    _ = glm5_next;
    _ = @import("finish_owned_test.zig");
}
