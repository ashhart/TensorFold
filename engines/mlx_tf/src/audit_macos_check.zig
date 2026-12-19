//! Compile-check all audited macOS Metal/C-API modules for aarch64-macos without linking frameworks.
const std = @import("std");
const c_api = @import("c_api.zig");
const vision = @import("vision.zig");
const batch = @import("batch.zig");
const convert = @import("convert.zig");
const weights = @import("weights.zig");
const mtl = @import("metal4.zig");

export fn checkAuditedMacos(ctx: *mtl.Context, fe: *batch.ForkBatchEngine, ve: *vision.VisionEncoder, dir: [*]const u8, len: usize) void {
    _ = c_api.mlxtf_version();
    _ = vision.VisionEncoder.tryInit(std.heap.page_allocator, ctx, dir[0..len]) catch null;
    _ = ve.encodePatches(std.heap.page_allocator, &.{}, 0, 0) catch {};
    fe.ensureCapacity(4) catch {};
    fe.executeForkedSingleStream(0, 0, 1, false) catch {};
    _ = convert.convertModel(std.heap.page_allocator, dir[0..len], dir[0..len], .{}) catch {};
    const cfg: weights.ModelConfig = undefined;
    var w = weights.ModelWeights.load(std.heap.page_allocator, ctx, cfg, dir[0..len]) catch return;
    w.deinit();
}
