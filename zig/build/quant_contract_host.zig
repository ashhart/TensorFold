const std = @import("std");

/// `test-quant-contract-host`: the arithmetic reference for quantized weights, every input of every format.
pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const tests = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/quant_contract/root.zig"),
        .target = b.graph.host,
        .optimize = .safe,
    }) });
    const step = b.step("test-quant-contract-host", "Exact FP8, MXFP4, NVFP4, EXL3 and TFQ3 values: every code, state and scale byte against pinned digests");
    step.dependOn(&b.addRunArtifact(tests).step);
    all.dependOn(step);
}
