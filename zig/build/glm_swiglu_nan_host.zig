//! Compile the shipped glm_swiglu.cuh for the host, with empty CUDA headers beside it, and run its swiglu1.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const files = b.addWriteFiles();
    _ = files.addCopyFile(b.path("zig/kernels/cuda/glm_swiglu.cuh"), "glm_swiglu.cuh");
    for ([_][]const u8{ "glm_pdl.cuh", "glm_triton.cuh" }) |name| _ = files.add(name, "");
    const mod = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/glm_swiglu_nan_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    mod.addIncludePath(files.getDirectory());
    mod.addCSourceFile(.{ .file = b.path("zig/tests/cuda/glm_swiglu_nan_host.cpp"), .flags = &.{ "-std=c++17", "-O2", "-fno-exceptions", "-fno-rtti", "-fno-fast-math", "-ffp-contract=off" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-glm-swiglu-nan-host", "GLM's and Ling's CUDA SwiGLU clamps on NaN and every other bf16 input without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
}
