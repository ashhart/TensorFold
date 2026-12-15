//! Driver-free use of the actual gdn_split fold policy; source guards keep the native and probe callers attached.
const std = @import("std");
const t = std.testing;
const policy = @import("split_policy");
fn source(path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(t.io, path, t.allocator, .limited(1 << 20));
}
test "gdn split fold policy: unset and zero withhold a populated subgroup image" {
    const subgroup align(4) = [_]u8{ 2, 0, 0, 0 };
    for ([_]?[]const u8{ null, "0", "1" }, 0..) |raw, index| {
        const enabled = try policy.fold.splitOptIn(raw);
        try t.expectEqual(index == 2, enabled);
        const selected = policy.fold.bundleSplit(&subgroup, enabled);
        try t.expectEqual(enabled, selected != null);
        if (selected) |image| {
            try t.expect(image.ptr == &subgroup);
            try t.expectEqual(@as(usize, 4), image.len);
        }
        try t.expect(policy.fold.bundleSplit(null, enabled) == null);
    }
    for ([_][]const u8{ "", " ", "2", "true", "on", "01", " 1", "1\n", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, policy.fold.splitOptIn(raw));
}
test "gdn split fold policy: native alias and the forced-path bundle keep the Vulkan import" {
    const native = try source("zig/src/native/vulkan.zig");
    defer t.allocator.free(native);
    try t.expect(std.mem.indexOf(u8, native, "const vk_api = @import(\"vulkan\");") != null);
    try t.expect(std.mem.indexOf(u8, native, "const vk = @import(\"vulkan\");") == null);
    try t.expect(std.mem.indexOf(u8, native, "vk_api.gdn.fold.bundleSplit(&sh.gdn_split_bf16_sg, vk_api.gdn.fold.splitOptInProcess())") != null);
    try t.expect(std.mem.indexOf(u8, native, "vk_api.gdn.fold.bundleSplit(&sh.gdn_split_f32_sg, vk_api.gdn.fold.splitOptInProcess())") != null);
    const forced = try source("zig/src/families/qwen3_5/forced_path_device.zig");
    defer t.allocator.free(forced);
    try t.expect(std.mem.indexOf(u8, forced, "vk.gdn.fold.bundleSplit(&q35s.gdn_split_bf16_sg, vk.gdn.fold.splitOptInProcess())") != null);
    try t.expect(std.mem.indexOf(u8, forced, "vk.gdn.fold.bundleSplit(&q35s.gdn_split_f32_sg, vk.gdn.fold.splitOptInProcess())") != null);
}
test "gdn split fold policy: only an exact 32-lane subgroup takes the fold image" {
    const fold_image align(4) = [_]u8{ 2, 0, 0, 0 };
    const tree_image align(4) = [_]u8{ 1, 0, 0, 0 };
    const W = policy.fold.Widths;
    const base: W = .{ .compute = true, .shuffle = true, .pinned = null, .default = 32, .min = 32, .max = 32 };
    const cases = [_]struct { w: W, folds: bool }{
        .{ .w = base, .folds = true },
        .{ .w = .{ .compute = true, .shuffle = true, .pinned = null, .default = 32, .min = 0, .max = 0 }, .folds = true },
        .{ .w = .{ .compute = true, .shuffle = true, .pinned = 32, .default = 16, .min = 8, .max = 64 }, .folds = true },
        .{ .w = .{ .compute = true, .shuffle = true, .pinned = 32, .default = 64, .min = 32, .max = 64 }, .folds = true },
        .{ .w = .{ .compute = true, .shuffle = true, .pinned = null, .default = 64, .min = 64, .max = 64 }, .folds = false },
        .{ .w = .{ .compute = true, .shuffle = true, .pinned = null, .default = 64, .min = 0, .max = 0 }, .folds = false },
        .{ .w = .{ .compute = true, .shuffle = true, .pinned = null, .default = 128, .min = 128, .max = 128 }, .folds = false },
        .{ .w = .{ .compute = true, .shuffle = true, .pinned = null, .default = 16, .min = 16, .max = 16 }, .folds = false },
        .{ .w = .{ .compute = true, .shuffle = true, .pinned = null, .default = 32, .min = 16, .max = 64 }, .folds = false },
        .{ .w = .{ .compute = true, .shuffle = true, .pinned = null, .default = 32, .min = 32, .max = 64 }, .folds = false },
        .{ .w = .{ .compute = true, .shuffle = true, .pinned = null, .default = 32, .min = 8, .max = 32 }, .folds = false },
        .{ .w = .{ .compute = false, .shuffle = true, .pinned = 32, .default = 32, .min = 32, .max = 32 }, .folds = false },
        .{ .w = .{ .compute = true, .shuffle = false, .pinned = 32, .default = 32, .min = 32, .max = 32 }, .folds = false },
    };
    for (cases) |case| {
        try t.expectEqual(case.folds, policy.fold.foldsExact32(case.w));
        const want: []const u8 = if (case.folds) &fold_image else &tree_image;
        try t.expect(policy.fold.splitImage(policy.fold.foldsExact32(case.w), &fold_image, &tree_image).ptr == want.ptr);
        try t.expect(policy.fold.splitImage(policy.fold.foldsExact32(case.w), null, &tree_image).ptr == &tree_image);
    }
    try t.expect(policy.fold.splitImage(false, policy.fold.bundleSplit(&fold_image, try policy.fold.splitOptIn(null)), &tree_image).ptr == &tree_image);
    const gdn = try source("zig/src/vulkan/gdn.zig");
    defer t.allocator.free(gdn);
    try t.expect(std.mem.indexOf(u8, gdn, "fold.splitImage(fold_split, shaders.gdn_split_bf16_sg, shaders.gdn_split_bf16)") != null);
    try t.expect(std.mem.indexOf(u8, gdn, "fold.splitImage(fold_split, shaders.gdn_split_f32_sg, shaders.gdn_split_f32)") != null);
}
