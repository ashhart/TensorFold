//! Adaptive top-k fold host check: the device .cuh drives a scalar ABI, no GPU or fatbin needed.
const std = @import("std");
pub fn steps(b: *std.Build, all: *std.Build.Step, cuda: *std.Build.Module) void {
    const mod = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/nc_route_adaptive_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    mod.addImport("cuda", cuda);
    mod.addIncludePath(b.path("zig/kernels/cuda"));
    mod.addCSourceFile(.{ .file = b.path("zig/tests/cuda/nc_route_adaptive_host.cpp"), .flags = &.{ "-std=c++17", "-fno-exceptions", "-fno-rtti", "-fno-fast-math", "-ffp-contract=off" } });
    const test_ = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-nc-route-adaptive-host", "NemoChonk adaptive top-k fold rules under a scalar host ABI (no GPU)").dependOn(&test_.step);
    all.dependOn(&test_.step);
}
