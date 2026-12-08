const std = @import("std");
const images = @import("images.zig");

test "formats from their first bytes" {
    try std.testing.expectEqual(images.Format.png, images.sniff("\x89PNG\r\n\x1a\nrest"));
    try std.testing.expectEqual(images.Format.jpeg, images.sniff("\xff\xd8\xff\xe0"));
    try std.testing.expectEqual(images.Format.gif, images.sniff("GIF89a..."));
    try std.testing.expectEqual(images.Format.webp, images.sniff("RIFF\x10\x00\x00\x00WEBPVP8 "));
    try std.testing.expectEqual(images.Format.other, images.sniff("\x00\x00\x00\x18ftypheic"));
}
