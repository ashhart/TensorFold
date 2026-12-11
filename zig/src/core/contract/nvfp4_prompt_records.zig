//! Explicit NVFP4 prompt variants: nvcc 13.0.88 software s3 receipts; native and later compilers pending.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");
fn usage(regs: [5]u32, threads: u32) [5]limits.Usage {
    var out: [5]limits.Usage = undefined;
    for (&out, regs) |*u, n| u.* = .{ .regs = n, .static = 0, .bound = threads };
    return out;
}
pub const measured = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "nvfp4_experts tf_nvfp4_prompt_relu2_s3", .symbol = "tf_nvfp4_prompt_relu2_s3", .image = "nvfp4_experts", .threads = 256, .dynamic = 52224, .opt_in = true, .min_sm = 80 }, .usage = usage(.{ 143, 143, 143, 127, 127 }, 256), .later_pending = true, .optional_shared = true },
    .{ .launch = .{ .name = "nvfp4_experts tf_nvfp4_prompt_swiglu_s3", .symbol = "tf_nvfp4_prompt_swiglu_s3", .image = "nvfp4_experts", .threads = 128, .dynamic = 52224, .opt_in = true, .min_sm = 80 }, .usage = usage(.{ 240, 240, 240, 211, 211 }, 128), .later_pending = true, .optional_shared = true },
    .{ .launch = .{ .name = "nvfp4_experts tf_nvfp4_prompt_down_s3", .symbol = "tf_nvfp4_prompt_down_s3", .image = "nvfp4_experts", .threads = 256, .dynamic = 52224, .opt_in = true, .min_sm = 80 }, .usage = usage(.{ 143, 143, 143, 127, 127 }, 256), .later_pending = true, .optional_shared = true },
};
pub const pending = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "nvfp4_experts tf_nvfp4_prompt_relu2_native", .symbol = "tf_nvfp4_prompt_relu2_native", .image = "nvfp4_experts", .threads = 256, .dynamic = 34816, .opt_in = true, .min_sm = 120 }, .usage = registry.none, .optional_shared = true },
    .{ .launch = .{ .name = "nvfp4_experts tf_nvfp4_prompt_swiglu_native", .symbol = "tf_nvfp4_prompt_swiglu_native", .image = "nvfp4_experts", .threads = 128, .dynamic = 34816, .opt_in = true, .min_sm = 120 }, .usage = registry.none, .optional_shared = true },
    .{ .launch = .{ .name = "nvfp4_experts tf_nvfp4_prompt_down_native", .symbol = "tf_nvfp4_prompt_down_native", .image = "nvfp4_experts", .threads = 256, .dynamic = 34816, .opt_in = true, .min_sm = 120 }, .usage = registry.none, .optional_shared = true },
    .{ .launch = .{ .name = "nvfp4_experts tf_nvfp4_prompt_relu2_native_s3", .symbol = "tf_nvfp4_prompt_relu2_native_s3", .image = "nvfp4_experts", .threads = 256, .dynamic = 52224, .opt_in = true, .min_sm = 120 }, .usage = registry.none, .optional_shared = true },
    .{ .launch = .{ .name = "nvfp4_experts tf_nvfp4_prompt_swiglu_native_s3", .symbol = "tf_nvfp4_prompt_swiglu_native_s3", .image = "nvfp4_experts", .threads = 128, .dynamic = 52224, .opt_in = true, .min_sm = 120 }, .usage = registry.none, .optional_shared = true },
    .{ .launch = .{ .name = "nvfp4_experts tf_nvfp4_prompt_down_native_s3", .symbol = "tf_nvfp4_prompt_down_native_s3", .image = "nvfp4_experts", .threads = 256, .dynamic = 52224, .opt_in = true, .min_sm = 120 }, .usage = registry.none, .optional_shared = true },
};
test "NVFP4 prompt records: measured s3 geometry fits; native and later compilers retain missing usage" {
    try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &measured, false));
    for (measured) |v| {
        try std.testing.expectEqual(@as(u32, 52224), v.launch.dynamic);
        try std.testing.expect(v.launch.opt_in);
        try std.testing.expectEqualDeep(registry.none, registry.usageFor(v, .{ .major = 13, .minor = 2 }));
    }
    for (pending) |v| try std.testing.expectEqualDeep(registry.none, v.usage);
}
