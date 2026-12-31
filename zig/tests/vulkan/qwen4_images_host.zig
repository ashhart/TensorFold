//! The embedded Qwen4 images are distinct compute modules with an entry point and workgroup size, without a GPU.
const std = @import("std");
const localSize = @import("vulkan").dispatch.localSize;
const images = @import("qwen4_spirv");
const meta = @import("qwen4_spirv_meta");

test "qwen4 images: each is its own compute module with an entry point main and a workgroup size" {
    const names = comptime std.meta.declarations(images);
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(std.testing.allocator);
    inline for (names) |name| {
        if (comptime std.mem.eql(u8, name, "nvfp4_experts")) {
            if (meta.nvfp4_experts_absent) {
                try std.testing.expectEqual(@as(usize, 0), (&@field(images, name)).len);
                continue;
            }
        }
        errdefer std.debug.print("image {s}\n", .{name});
        const image = &@field(images, name);
        _ = try localSize(image);
        try std.testing.expect(!(try seen.getOrPut(std.testing.allocator, image)).found_existing);
    }
    try std.testing.expect(names.len > 0);
}
