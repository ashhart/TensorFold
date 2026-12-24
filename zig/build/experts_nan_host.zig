//! Compile the shipped experts.cuh for the host, with empty CUDA headers beside it, and run its SwiGLU epilogue.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const files = b.addWriteFiles();
    for ([_][]const u8{ "experts.cuh", "common/act.cuh", "common/fclamp.cuh" }) |name| {
        _ = files.addCopyFile(b.path(b.pathJoin(&.{ "zig/kernels/cuda", name })), name);
    }
    for ([_][]const u8{ "cuda_bf16.h", "common/cp_async.cuh", "common/qmm_frag.cuh" }) |name| _ = files.add(name, "");
    const mod = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/experts_nan_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    mod.addIncludePath(files.getDirectory());
    mod.addCSourceFile(.{ .file = b.path("zig/tests/cuda/experts_nan_host.cpp"), .flags = &.{ "-std=c++17", "-O2", "-fno-exceptions", "-fno-rtti", "-fno-fast-math", "-ffp-contract=off" } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    b.step("test-experts-nan-host", "The CUDA experts' clamped SwiGLU epilogue without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
}
