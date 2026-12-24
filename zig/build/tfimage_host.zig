//! `test-tfimage-host`: model images built, read back, tampered with and matched to chips, without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-tfimage-host", "Model image format: build, read, tamper refusal and chip selection without a GPU");
    for ([_]std.builtin.OptimizeMode{ optimize, .safe }, 0..) |mode, i| {
        if (i == 1 and mode == optimize) continue;
        const root = b.createModule(.{ .root_source_file = b.path("zig/src/formats/tfimage/root.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
    const kernels = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/kernels.zig"), .target = b.graph.host, .optimize = optimize });
    kernels.addOptions("kernel_options", @import("cuda_runtime.zig").kernelOptions(b, false, null));
    const names = b.createModule(.{ .root_source_file = b.path("zig/src/core/checkpoint_names.zig"), .target = b.graph.host, .optimize = optimize });
    const agreement = b.createModule(.{ .root_source_file = b.path("zig/src/formats/tfimage/agreement_test.zig"), .target = b.graph.host, .optimize = optimize });
    agreement.addImport("cuda_kernels", kernels);
    agreement.addImport("checkpoint_names", names);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = agreement })).step);
}
