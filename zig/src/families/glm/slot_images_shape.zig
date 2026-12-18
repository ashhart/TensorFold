//! Image metadata checks before opening the GLM tower's command buffer.
const std = @import("std");
const Image = @import("lanes").stream.Image;

pub fn validate(imgs: []const Image, prompt_len: usize, image_tokens: usize, max_images: usize, max_patches: usize, comptime V: type) !void {
    if (imgs.len > max_images) return error.TooManyImages;
    var row: usize = 0;
    for (imgs) |img| {
        if (img.tokens > image_tokens -| row) return error.ImageTooLarge;
        if (img.at > prompt_len or img.tokens > prompt_len - img.at) return error.ImageOutOfPrompt;
        const patches = std.math.mul(usize, img.gh, img.gw) catch return error.ImageTooLarge;
        const expected = std.math.mul(usize, img.tokens, V.patches_per_token) catch return error.ImageTooLarge;
        if (patches != expected or patches > max_patches) return error.ImageTooLarge;
        if (patches == 0 or img.gh % V.merge != 0 or img.gw % V.merge != 0) return error.ImageGrid;
        const pixels = std.math.mul(usize, patches, V.patch_width) catch return error.ImageTooLarge;
        if (img.pixels.len != pixels) return error.ImageGrid;
        row += img.tokens;
    }
}
