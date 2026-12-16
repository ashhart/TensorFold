const std = @import("std");
const images = @import("slot_images_shape.zig");
const Image = @import("lanes").stream.Image;
const vision = struct {
    pub const patches_per_token: u32 = 4;
    pub const merge: u32 = 2;
    pub const patch_width: usize = 12;
};
const t = std.testing;

test "GLM image preflight: empty grids and missing pixels refuse before opening a command buffer" {
    const empty: Image = .{ .pixels = &.{}, .gh = 0, .gw = 0, .at = 0, .tokens = 0 };
    try t.expectError(error.ImageGrid, images.validate(&.{empty}, 16, 8, 2, 32, vision));
    const short: Image = .{ .pixels = &.{}, .gh = 2, .gw = 2, .at = 4, .tokens = 1 };
    try t.expectError(error.ImageGrid, images.validate(&.{short}, 16, 8, 2, 32, vision));
}

test "GLM image preflight: odd merge grids and tower capacity refuse before GPU work" {
    const pixels: [4 * vision.patch_width]f32 = @splat(0);
    var image: Image = .{ .pixels = &pixels, .gh = 1, .gw = 4, .at = 4, .tokens = 1 };
    try t.expectError(error.ImageGrid, images.validate(&.{image}, 16, 8, 2, 32, vision));
    image.gh = 2;
    image.gw = 2;
    try t.expectError(error.ImageTooLarge, images.validate(&.{image}, 16, 8, 2, 3, vision));
}

test "GLM image preflight: overflowing spans and grids refuse without integer traps" {
    const pixels: [4 * vision.patch_width]f32 = @splat(0);
    const good: Image = .{ .pixels = &pixels, .gh = 2, .gw = 2, .at = 4, .tokens = 1 };
    var bad = good;
    bad.at = std.math.maxInt(u32);
    try t.expectError(error.ImageOutOfPrompt, images.validate(&.{bad}, 16, 8, 2, 32, vision));
    bad = good;
    bad.tokens = std.math.maxInt(u32);
    try t.expectError(error.ImageTooLarge, images.validate(&.{ good, bad }, 16, 8, 2, 32, vision));
    bad = good;
    bad.gh = 65536;
    bad.gw = 65536;
    try t.expectError(error.ImageTooLarge, images.validate(&.{bad}, 16, 8, 2, 32, vision));
}

test "GLM image preflight: valid ordered images retain input bytes at exact bounds" {
    const pixels: [4 * vision.patch_width]f32 = @splat(0.25);
    const imgs = [_]Image{
        .{ .pixels = &pixels, .gh = 2, .gw = 2, .at = 4, .tokens = 1 },
        .{ .pixels = &pixels, .gh = 2, .gw = 2, .at = 15, .tokens = 1 },
    };
    try images.validate(&imgs, 16, 2, 2, 4, vision);
    try images.validate(&.{}, 0, 0, 0, 0, vision);
    try t.expectEqual(@as(f32, 0.25), pixels[0]);
    try t.expectEqual(@as(u32, 15), imgs[1].at);
    try t.expectError(error.TooManyImages, images.validate(&imgs, 16, 2, 1, 4, vision));
    try t.expectError(error.ImageTooLarge, images.validate(&imgs, 16, 1, 2, 4, vision));
    try t.expectError(error.ImageOutOfPrompt, images.validate(&imgs, 15, 2, 2, 4, vision));
}
