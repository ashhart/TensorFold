//! The embedded Qwen4 images are distinct compute modules with an entry point and workgroup size, without a GPU.
const std = @import("std");
const localSize = @import("vulkan").dispatch.localSize;
const images = @import("qwen4_spirv");

test "qwen4 images: each is its own compute module with an entry point main and a workgroup size" {
    const names = comptime std.meta.declarations(images);
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(std.testing.allocator);
    inline for (names) |name| {
        errdefer std.debug.print("image {s}\n", .{name});
        const image = &@field(images, name);
        _ = try localSize(image);
        try std.testing.expect(!(try seen.getOrPut(std.testing.allocator, image)).found_existing);
    }
    try std.testing.expect(names.len > 0);
}
