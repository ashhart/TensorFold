//! Gemma 4's CUDA family (#1048 step 8) over the maintained runtime, the core and the lane core; its host tests.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/gemma4/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes } } });
    // the fused PLE gather's image, the cuda module's own: zig/src/cuda/kernels.zig keeps no export for it
    if (cuda.import_table.get("fatbin_gemma4_ple_gather")) |image| m.addImport("fatbin_gemma4_ple_gather", image);
    return m;
}

pub fn host(b: *std.Build, m: *std.Build.Module, all: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-gemma4-cuda-host", "Gemma 4 CUDA config copies, RoPE tables, snapshot runs and refusals without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
}
