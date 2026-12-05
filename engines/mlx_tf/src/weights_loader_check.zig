//! Compile the real loader and all its runtime-selected family branches.
const std = @import("std");
const weights = @import("weights.zig");
const metal = @import("metal4.zig");

export fn checkWeightsLoader(ctx: *metal.Context, config: *const weights.ModelConfig, dir: [*]const u8, len: usize) void {
    var model = weights.ModelWeights.load(std.heap.page_allocator, ctx, config.*, dir[0..len]) catch return;
    model.deinit();
}
