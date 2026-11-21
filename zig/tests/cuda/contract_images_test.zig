//! The live resolver with distinct inert image bytes and no CUDA calls.
const std = @import("std");
const limits = @import("contract_limits.zig");

fn resolve(name: []const u8) ![]const u8 {
    return limits.image(name);
}

test "contract image: GLM top1 selects its own image" {
    try std.testing.expectEqualStrings("glm_glue", try resolve("glm_glue"));
}

test "contract image: GLM decode gather-post selects the RoCE gather image" {
    try std.testing.expectEqualStrings("roce_gather", try resolve("roce_gather"));
}

test "contract image: qmm prefill launch fusion selects its own image" {
    try std.testing.expectEqualStrings("qmm_prefill", try resolve("qmm_prefill"));
}

test "contract image: only explicit controls select the controls image" {
    try std.testing.expectEqualStrings("contract_controls", try resolve("contract_controls"));
    try std.testing.expectEqualStrings("h3", try resolve("h3"));
    try std.testing.expectEqualStrings("sample", try resolve("sample"));
    for ([_][]const u8{ "unknown_image", "glm_glu", "", "contract_control", "GLM_GLUE" }) |name|
        try std.testing.expectError(error.UnknownContractImage, resolve(name));
}

test "contract image: every registered DeepSeek image selects distinct matching bytes" {
    const registry = @import("core").contract.registry;
    var names: std.StringHashMapUnmanaged(void) = .empty;
    defer names.deinit(std.testing.allocator);
    for (registry.all_cuda) |r| {
        if (!std.mem.startsWith(u8, r.launch.image, "dsv41_")) continue;
        try std.testing.expectEqualStrings(r.launch.image, try resolve(r.launch.image));
        try names.put(std.testing.allocator, r.launch.image, {});
    }
    try std.testing.expectEqual(@as(usize, 33), names.count());
    for (@import("contract_deepseek_images.zig").names) |name| {
        try std.testing.expectEqualStrings(name, try resolve(name));
        try names.put(std.testing.allocator, name, {});
    }
    try std.testing.expectEqual(@as(usize, 34), names.count());
}

test "contract image: all Qwen4 launches select their own embedded images" {
    const registry = @import("core").contract.registry;
    var names: std.StringHashMapUnmanaged(void) = .empty;
    defer names.deinit(std.testing.allocator);
    var count: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.startsWith(u8, r.launch.image, "qwen4_")) continue;
        try std.testing.expectEqualStrings(r.launch.image, try resolve(r.launch.image));
        try names.put(std.testing.allocator, r.launch.image, {});
        count += 1;
    }
    // 32 existing launches and the two routed kernels with four controls each.
    try std.testing.expectEqual(@as(usize, 42), count);
    try std.testing.expectEqual(@as(usize, 4), names.count());
}

test "contract image: every registered CUDA launch and control selects its own image" {
    const registry = @import("core").contract.registry;
    for (registry.all_cuda ++ registry.cuda_controls) |r|
        try std.testing.expectEqualStrings(r.launch.image, try resolve(r.launch.image));
}

test "contract image: EXLR8 projection and dense launches select distinct matching bytes" {
    for ([_][]const u8{ "exlr8", "exlr8_dense" }) |name|
        try std.testing.expectEqualStrings(name, try resolve(name));
    for ([_][]const u8{ "exlr8_dens", "EXLR8", "exlr8_controls" }) |name|
        try std.testing.expectError(error.UnknownContractImage, resolve(name));
}
