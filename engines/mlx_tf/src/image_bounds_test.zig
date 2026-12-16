//! Host regression tests for image.zig RGBA layout/unpremultiply bounds, zero max_pixels, and OOM cleanup.
const std = @import("std");
const img = @import("image.zig");

test "smartResizeQwen clamps zero max_pixels without dividing by zero" {
    try std.testing.expectEqual([2]u32{ 28, 28 }, img.smartResizeQwen(64, 64, 28, 0, 0));
    try std.testing.expectEqual([2]u32{ 56, 84 }, img.smartResizeQwen(56, 84, 28, 28 * 28, 1_000_000));
}

test "loadImageSource refuses empty paths and cleans up across whitespace OOM sweep" {
    const a = std.testing.allocator;
    const ws_uri = "data:image/png;base64,SGVs\n bG8=\r\t";
    var fail_idx: usize = 0;
    var succeeded = false;
    while (fail_idx < 16) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        const decoded = img.loadImageSource(fa.allocator(), ws_uri) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer fa.allocator().free(decoded);
        try std.testing.expectEqualStrings("Hello", decoded);
        succeeded = true;
        break;
    }
    try std.testing.expect(succeeded);
    try std.testing.expectError(error.InvalidImage, img.loadImageSource(a, ""));
    try std.testing.expectError(error.InvalidImage, img.loadImageSource(a, "file://"));
}

test "checkedRgbaLayout and unpremultiplyRgbaToRgb enforce bounds and exact alpha math" {
    try std.testing.expectError(error.ImageDecodeFailed, img.checkedRgbaLayout(0, 16));
    try std.testing.expectError(error.ImageDecodeFailed, img.checkedRgbaLayout(16, 0));
    try std.testing.expectError(error.ImageDecodeFailed, img.checkedRgbaLayout(std.math.maxInt(u32), std.math.maxInt(u32)));

    const lay = try img.checkedRgbaLayout(3, 2);
    try std.testing.expectEqual(@as(usize, 6), lay.pixels);
    try std.testing.expectEqual(@as(usize, 12), lay.bytes_per_row);
    try std.testing.expectEqual(@as(usize, 24), lay.rgba_len);
    try std.testing.expectEqual(@as(usize, 18), lay.rgb_len);

    // Opaque, transparent (onto white), and semi-transparent pixels.
    const rgba = [_]u8{
        10, 20,  30,  255,
        99, 88,  77,  0,
        50, 100, 200, 128,
    };
    var rgb: [9]u8 = undefined;
    try img.unpremultiplyRgbaToRgb(&rgba, &rgb);
    try std.testing.expectEqualSlices(u8, &.{ 10, 20, 30, 255, 255, 255, 99, 199, 255 }, &rgb);

    var short_rgb: [6]u8 = undefined;
    try std.testing.expectError(error.InvalidImage, img.unpremultiplyRgbaToRgb(&rgba, &short_rgb));
    try std.testing.expectError(error.InvalidImage, img.unpremultiplyRgbaToRgb(rgba[0..3], &short_rgb));
}
