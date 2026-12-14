//! Bind the host shuffle model to both native helper sources, so an offset mutation reaches the numeric tests.
const std = @import("std");
const cuda = @embedFile("../kernels/cuda/qwen4_projection_fast_math.cuh");
const metal = @embedFile("../kernels/metal/core/weight_only_fast_math.metal");
fn number(text: []const u8, prefix: []const u8) !u32 {
    const start = (std.mem.indexOf(u8, text, prefix) orelse return error.ProjectionOrderSource) + prefix.len;
    var end = start;
    while (end < text.len and std.ascii.isDigit(text[end])) : (end += 1) {}
    return std.fmt.parseInt(u32, text[start..end], 10);
}
pub fn wire(b: *std.Build, module: *std.Build.Module) void {
    const flags = sourceFlags(b.allocator) catch @panic("Projection shuffle source binding changed");
    module.addCSourceFile(.{ .file = b.path("zig/tests/qwen4/weight_only_host.cpp"), .flags = flags });
}
fn sourceFlags(a: std.mem.Allocator) ![]const []const u8 {
    const pairs = [_][3][]const u8{
        .{ "TF_WO_QUAD_FIRST", "p0 += __shfl_xor_sync(0xffffffffu, p0, ", "p0 += simd_shuffle_xor(p0, ushort(" },
        .{ "TF_WO_REDUCE32", "tf_wo_c_reduce32(float partial) {\n    for (int offset = ", "tf_wo_m_reduce32(float partial) {\n    for (int offset = " },
        .{ "TF_WO_REDUCE16", "tf_wo_c_reduce16_pair(float p0, float p1) {\n    for (int offset = ", "tf_wo_m_reduce16_pair(float p0, float p1) {\n    for (int offset = " },
    };
    var flags: std.array_list.Managed([]const u8) = .init(a);
    try flags.appendSlice(&.{ "-std=c++17", "-fno-fast-math", "-ffp-contract=off" });
    for (pairs) |pair| {
        const c = try number(cuda, pair[1]);
        if (c != try number(metal, pair[2])) return error.ProjectionOrderBackendMismatch;
        try flags.append(try std.fmt.allocPrint(a, "-D{s}={d}", .{ pair[0], c }));
    }
    return flags.toOwnedSlice();
}
pub fn steps(b: *std.Build) void {
    const lm = b.createModule(.{ .root_source_file = b.path("zig/qwen4_projection_limits_host.zig"), .target = b.graph.host });
    lm.addImport("gpu_memory", @import("gpu_memory.zig").module(b, b.graph.host));
    const limits = b.addTest(.{ .root_module = lm, .filters = &.{"weight-only fast limits:"} });
    b.step("test-qwen4-fast-limits-host", "Fast projection launches against their nvcc 13.0 receipts on every pinned SM").dependOn(&b.addRunArtifact(limits).step);
    const run = b.addSystemCommand(&.{"python3"});
    run.addFileArg(b.path("tools/zig/qwen4_projection_order_test.py"));
    b.step("test-qwen4-projection-order-host", "Source expression trees and per-output operation order").dependOn(&run.step);
}
