//! Link capacity covers every offered image and frame pair.
const std = @import("std");
const images_mod = @import("cuda_images.zig");
const fw = @import("cuda_forward.zig");

// Enough words for every offered frame pair and image, even with a small text context.
pub fn linkCapacity(cap: usize, media: ?images_mod.Limits) !usize {
    const lim = media orelse return cap;
    const frames: usize = (@as(usize, lim.max_frames) + 1) / 2;
    const pairs = std.math.mul(usize, frames, lim.max_videos) catch return error.TooManyImages;
    const spans = std.math.add(usize, pairs, lim.max_images) catch return error.TooManyImages;
    const words = std.math.mul(usize, spans, 3) catch return error.TooManyImages;
    return @max(cap, words);
}
test "a small text context still sizes the link for every offered media span" {
    try std.testing.expectEqual(@as(usize, 792), try linkCapacity(64, .{ .image_tokens = 2048, .max_images = 8, .video_tokens = 4096, .max_videos = 2, .max_frames = 256 }));
}

/// Slots for `context` plus a verify window, a multiple of 64 so the sparse pool keeps the AOT set.
pub fn capacity(context: usize) usize {
    return std.mem.alignForward(usize, context + fw.window_rows, 64);
}
