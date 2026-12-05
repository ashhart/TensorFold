//! Execute the unedited scalar and wide CUDA sources with host-only warp shuffles.
const std = @import("std");
pub fn wire(b: *std.Build, step: *std.Build.Step, parent: *std.Build.Step, core: *std.Build.Module) void {
    if (b.graph.host.result.os.tag != .linux) return;
    const root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_projection_cuda_host.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    root.addIncludePath(b.path("zig/tests/qwen4/projection_host_cuda"));
    root.addCSourceFile(.{ .file = b.path("zig/tests/qwen4/projection_cuda_host.cpp"), .flags = &.{ "-std=c++17", "-fno-fast-math", "-ffp-contract=off", "-fno-strict-aliasing" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    const own = b.step("test-qwen4-projection-cuda-host", "Actual CUDA scalar and wide bodies, exact warp shuffles and negative controls");
    own.dependOn(&run.step);
    step.dependOn(own);
    parent.dependOn(own);
}
