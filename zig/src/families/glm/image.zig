//! An image's bytes to GLM5-Next vision patches as TensorFold 0.6.6's --vision made them (Pillow, then mlx-vlm).
const std = @import("std");
const picture = @import("../../core/picture/picture.zig");
const vision = @import("vision_config.zig");
const core = @import("image_core.zig");
const steps = core.For(picture);

pub const Prepared = core.Prepared;
pub const Error = steps.Error;
pub const decoderProblem = steps.decoderProblem;
pub const prepare = steps.prepare;
pub const prepareRgb = steps.prepareRgb;

test "the hash names the grid: one picture at two budgets is two images to the cache, at one budget the same" {
    const gpa = std.testing.allocator;
    const c: vision.Config = .{ .image_token = 1, .image_start = 2, .image_end = 3, .mean = @splat(0.5), .std = @splat(0.5), .min_tokens = 16, .max_tokens = 4096 };
    const pixels = try gpa.alloc(u8, 640 * 480 * 3);
    defer gpa.free(pixels);
    @memset(pixels, 9);
    const photo: picture.Rgb = .{ .width = 640, .height = 480, .pixels = pixels };
    const whole = try prepareRgb(gpa, photo, 7, c, 4096);
    defer gpa.free(whole.pixels);
    const cut = try prepareRgb(gpa, photo, 7, c, 64);
    defer gpa.free(cut.pixels);
    const again = try prepareRgb(gpa, photo, 7, c, 4096);
    defer gpa.free(again.pixels);
    try std.testing.expect(whole.tokens > cut.tokens);
    try std.testing.expect(whole.hash != cut.hash); // another grid: neither resumes a state the other kept
    try std.testing.expectEqual(whole.hash, again.hash); // the same picture at the same budget resumes
}
