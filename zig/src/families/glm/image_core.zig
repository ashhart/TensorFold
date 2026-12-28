//! An image's bytes to GLM5-Next vision patches as TensorFold 0.6.6's --vision made them, over the caller's decoder.
const std = @import("std");
const vision = @import("vision_config.zig");

/// One image ready for the tower: its patches, its patch grid and its tokens (gh * gw / 4).
pub const Prepared = struct {
    pixels: []f32, // [gh * gw, 1176]
    gh: u32,
    gw: u32,
    tokens: u32,
    hash: u64, // its identity (core/picture/identity.zig): bytes and grid, so another budget is another image
};

/// The steps that read pixels, over `picture` (core/picture: the Metal build's relative import, a CUDA build's core).
pub fn For(comptime picture: type) type {
    const next = picture.glm5_next;
    comptime std.debug.assert(next.patch == vision.patch and next.merge == vision.merge and next.temporal == vision.temporal);
    return struct {
        /// The shared decoder's refusals, and a token budget too small for an image.
        pub const Error = picture.Error || error{ImageTooSmall};

        /// The words for a refusal the server cannot word: the JPEG library this machine lacks, or a CMYK JPEG.
        pub const decoderProblem = picture.decoderProblem;

        /// Bytes to patches: decoded as 0.6.6 decoded them, sized for `max_tokens`, resized, padded and cut.
        pub fn prepare(io: std.Io, gpa: std.mem.Allocator, bytes: []const u8, c: vision.Config, max_tokens: u32) Error!Prepared {
            var img = try picture.decode(io, gpa, bytes);
            defer img.deinit(gpa);
            return prepareRgb(gpa, img, picture.identity.ofBytes(0x1a6e, bytes), c, max_tokens);
        }

        /// RGB to patches (Pillow's bicubic resize, the padded canvas cut); the hash covers the bytes and the grid.
        pub fn prepareRgb(gpa: std.mem.Allocator, img: picture.Rgb, bytes_hash: u64, c: vision.Config, max_tokens: u32) Error!Prepared {
            const p = try next.prepare(gpa, img, bytes_hash, .{ .resize = .pillow, .values = .rescale_f32, .mean = c.mean, .std = c.std, .min_tokens = c.min_tokens, .max_tokens = max_tokens });
            return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
        }
    };
}
