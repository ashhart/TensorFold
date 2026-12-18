//! Emit the actual paired device-call bodies on a host without running them or compiling shader images.
const std = @import("std");
const vk = @import("vulkan");
const pair = @import("contract_norm_pair.zig");
export fn normPairCalls(dev: *const vk.Device, cmds: *vk.Commands, images: *const [6]pair.Pair) bool {
    return pair.run(std.heap.page_allocator, dev, cmds, images, 10_000_000_000) catch false;
}
