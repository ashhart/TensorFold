//! Deflated embedded images: the build packs one, and its first use unpacks it to the exact original bytes.
const std = @import("std");
const flate = std.compress.flate;
const Allocator = std.mem.Allocator;

/// Opens a packed image; no metallib, ELF object or source text begins with it.
const magic = "TFIMAGE\x01";
/// The magic, then the plain length and its XxHash64, both little-endian u64; a raw deflate stream follows.
pub const header_len = magic.len + 16;
/// Deflate never expands past this ratio, so a damaged length is refused before it is allocated.
const max_ratio = 1032;

pub const Error = error{ OutOfMemory, DamagedImage };

/// Whether `bytes` are an image `pack` wrote; anything else is used as it stands.
pub fn isPacked(bytes: []const u8) bool {
    return std.mem.startsWith(u8, bytes, magic);
}

/// The plain bytes of a packed image, the caller's to free; DamagedImage unless they match the header exactly.
pub fn unpack(a: Allocator, bytes: []const u8) Error![]u8 {
    if (bytes.len < header_len or !isPacked(bytes)) return error.DamagedImage;
    const claimed = std.mem.readInt(u64, bytes[magic.len..][0..8], .little);
    const want = std.mem.readInt(u64, bytes[magic.len + 8 ..][0..8], .little);
    const stream = bytes[header_len..];
    const len = std.math.cast(usize, claimed) orelse return error.DamagedImage;
    if (len / max_ratio > stream.len) return error.DamagedImage;
    const plain = try a.alloc(u8, len);
    errdefer a.free(plain);
    var in: std.Io.Reader = .fixed(stream);
    var out: std.Io.Writer = .fixed(plain);
    // without a window of its own the decoder reads its history back from `plain`, and cannot write past it
    var inflate: flate.Decompress = .init(&in, .raw, &.{});
    const got = inflate.reader.streamRemaining(&out) catch return error.DamagedImage;
    if (got != plain.len or in.seek != in.end or hash(plain) != want) return error.DamagedImage;
    return plain;
}

/// `plain` as the build embeds it, unpacked and compared here first, so an image that came back wrong never ships.
pub fn pack(a: Allocator, plain: []const u8) Error![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    deflate(&out.writer, plain) catch return error.OutOfMemory;
    const image = try out.toOwnedSlice();
    errdefer a.free(image);
    const back = try unpack(a, image);
    defer a.free(back);
    if (!std.mem.eql(u8, plain, back)) return error.DamagedImage;
    return image;
}

fn deflate(out: *std.Io.Writer, plain: []const u8) std.Io.Writer.Error!void {
    try out.writeAll(magic);
    try out.writeInt(u64, plain.len, .little);
    try out.writeInt(u64, hash(plain), .little);
    var window: [flate.max_window_len]u8 = undefined;
    var stream: flate.Compress = try .init(out, &window, .raw, .best);
    try stream.writer.writeAll(plain);
    try stream.finish();
}

fn hash(plain: []const u8) u64 {
    return std.hash.XxHash64.hash(0, plain);
}
