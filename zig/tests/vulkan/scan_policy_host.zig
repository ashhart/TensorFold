//! Driver-free use of the actual finite-scan policy; source guards keep the receipt and native callers attached.
const std = @import("std");
const t = std.testing;
const policy = @import("scan_policy");
fn source(path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(t.io, path, t.allocator, .limited(1 << 20));
}
test "finite scan bundle policy: unset and zero withhold a populated subgroup image" {
    const subgroup align(4) = [_]u8{ 2, 0, 0, 0 };
    for ([_]?[]const u8{ null, "0", "1" }, 0..) |raw, index| {
        const enabled = try policy.scanOptIn(raw);
        try t.expectEqual(index == 2, enabled);
        const selected = policy.bundleScan(&subgroup, enabled);
        try t.expectEqual(enabled, selected != null);
        if (selected) |image| {
            try t.expect(image.ptr == &subgroup);
            try t.expectEqual(@as(usize, 4), image.len);
        }
        try t.expect(policy.bundleScan(null, enabled) == null);
    }
    for ([_][]const u8{ "", " ", "2", "true", "on", "01", " 1", "1\n", "-1" }) |raw| try t.expectError(error.InvalidEnvironment, policy.scanOptIn(raw));
}
test "finite scan bundle policy: receipt construction uses the requested production policy" {
    const text = try source("zig/tests/vulkan/qwen35_model_probe.zig");
    defer t.allocator.free(text);
    try t.expect(std.mem.indexOf(u8, text, "fn bundle(opt_in: bool) engine_mod.ShaderBundle") != null);
    try t.expect(std.mem.indexOf(u8, text, ".finite_logits_sg = vk_api.greedy.bundleScan(&q35s.finite_logits_sg, opt_in)") != null);
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, text, "bundle(vk_api.greedy.scanOptInProcess())"));
}
test "finite scan bundle policy: native alias and all three model artifacts keep the Vulkan import" {
    const native = try source("zig/src/native/vulkan.zig");
    defer t.allocator.free(native);
    try t.expect(std.mem.indexOf(u8, native, "const vk_api = @import(\"vulkan\");") != null);
    try t.expect(std.mem.indexOf(u8, native, "const vk = @import(\"vulkan\");") == null);
    try t.expect(std.mem.indexOf(u8, native, "vk_api.greedy.bundleScan(&sh.finite_logits_sg, vk_api.greedy.scanOptInProcess())") != null);
    const build = try source("zig/build/vulkan_model.zig");
    defer t.allocator.free(build);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, build, ".name = \"vulkan\", .module = m.qwen35_vulkan.import_table.get(\"vulkan\").?"));
    try t.expectEqual(@as(usize, 3), std.mem.count(u8, build, ".name = \"vulkan\", .module = h.qwen35_vulkan.import_table.get(\"vulkan\").?"));
}
