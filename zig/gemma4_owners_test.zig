//! The production packed loader's publication boundary with a recording allocator and inert Metal.
const std = @import("std");
const mtl = @import("metal");
/// checkpoint_metal.zig's `core`: gemma4/weights.zig's `later` pulls that file's tests in.
pub const safetensors = @import("src/core/safetensors.zig");
pub const checkpoint_file_cache = @import("src/core/checkpoint_file_cache.zig");
pub const entropy_weight_load = @import("src/core/entropy_weight_load.zig");
const weights = @import("src/families/gemma4/weights.zig");
const cfg = @import("src/families/gemma4/config.zig");
test "packed pair second publication failure releases every buffer once" {
    mtl.reset();
    var w: weights.Weights = undefined;
    w.owned = try .initCapacity(std.testing.allocator, 1);
    var fail = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0, .resize_fail_index = 0 });
    const words: [1024]u32 = @splat(0);
    const scales: [128]u16 = @splat(0);
    const biases: [128]u16 = @splat(0);
    const result = weights.packArrays(fail.allocator(), .{}, &w.owned, cfg.dense31b, &words, &scales, &biases, .{ .w = undefined, .sb = undefined, .n = 32, .k = 256 });
    w.deinit(std.testing.allocator);
    try std.testing.expectError(error.OutOfMemory, result);
    try std.testing.expectEqual(@as(usize, 2), mtl.made);
    for (mtl.releases[0..mtl.made]) |n| try std.testing.expectEqual(@as(usize, 1), n);
    try std.testing.expectEqual(@as(usize, 0), mtl.pipes + mtl.libraries + mtl.queues);
}
