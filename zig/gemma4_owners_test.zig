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
test "PLE pipelines failing at each creation release every earlier pipeline and library" {
    const kernels = @import("src/families/gemma4/kernels.zig");
    const ple_steps = 6; // ple.metal's library and two pipelines, then dense.metal's library and two pipelines
    for (0..ple_steps) |n| {
        mtl.reset();
        mtl.budget = n;
        try std.testing.expectError(error.InjectedMetalFailure, kernels.Ple.init(std.testing.allocator, .{}, cfg.e4b));
        try std.testing.expectEqual(@as(usize, 0), mtl.pipes + mtl.libraries);
    }
    mtl.reset();
    mtl.budget = ple_steps;
    const ple = try kernels.Ple.init(std.testing.allocator, .{}, cfg.e4b);
    try std.testing.expectEqual(@as(usize, 4), mtl.pipes);
    ple.deinit();
    try std.testing.expectEqual(@as(usize, 0), mtl.pipes + mtl.libraries);
    // the whole E4B set: its four layer kinds come first, so a failure inside the PLE pipelines releases them too
    mtl.reset();
    mtl.budget = std.math.maxInt(usize);
    const all = try kernels.Kernels.init(std.testing.allocator, .{}, cfg.e4b, 4, true);
    const steps = std.math.maxInt(usize) - mtl.budget.?;
    all.deinit();
    try std.testing.expectEqual(@as(usize, 0), mtl.pipes + mtl.libraries);
    for (steps - ple_steps..steps) |n| {
        mtl.reset();
        mtl.budget = n;
        try std.testing.expectError(error.InjectedMetalFailure, kernels.Kernels.init(std.testing.allocator, .{}, cfg.e4b, 4, true));
        try std.testing.expectEqual(@as(usize, 0), mtl.pipes + mtl.libraries);
    }
}

test "EXLR8 E4B kernels keep the full-width glue and no MLX per-layer pipelines" {
    const kernels = @import("src/families/gemma4/kernels.zig");
    const exlr8 = kernels.Kernels.wants(cfg.e4b, false);
    try std.testing.expect(!exlr8.shared and !exlr8.ple);
    mtl.reset();
    mtl.budget = std.math.maxInt(usize);
    const built = try kernels.Kernels.init(std.testing.allocator, .{}, cfg.e4b, 4, false);
    try std.testing.expect(built.shared == null and built.ple == null);
    built.deinit();
    try std.testing.expectEqual(@as(usize, 0), mtl.pipes + mtl.libraries);
    const mlx = kernels.Kernels.wants(cfg.e4b, true);
    try std.testing.expect(mlx.shared and mlx.ple);
    for ([_]bool{ false, true }) |m| {
        const w = kernels.Kernels.wants(cfg.unified12b, m);
        try std.testing.expect(!w.shared and !w.ple);
    }
}
