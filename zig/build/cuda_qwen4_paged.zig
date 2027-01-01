//! Build registration for Qwen4's selected CUDA paging gate.
const std = @import("std");

pub fn target(
    b: *std.Build,
    target_: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    images: []const ?std.Build.LazyPath,
    nvcc: ?[]const u8,
    prebuilt: ?[]const u8,
    sms: []const u8,
    strip: bool,
    qwen4: *std.Build.Module,
    lanes: *std.Build.Module,
) void {
    const names = [_][]const u8{
        "qwen4_projection",
        "qwen4_hc",
        "qwen4_gdn",
        "qwen4_ple",
        "flashnext_hc",
        "flashnext_attn",
        "flashnext_batch",
        "sample",
        "torch_argmax",
    };
    const device = @import("cuda_runtime.zig").runtimeSelectedWithTargets(
        b,
        target_,
        optimize,
        images,
        &names,
        nvcc != null or prebuilt != null,
        null,
        if (nvcc != null and prebuilt == null) sms else "",
    );
    const cuda = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/qwen4_cuda.zig"), .target = target_, .optimize = optimize, .link_libc = true });
    cuda.addImport("device_runtime", device);
    const runner = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/qwen4_paged_main.zig"), .target = target_, .optimize = optimize, .link_libc = true, .strip = strip });
    runner.addImport("cuda", cuda);
    runner.addImport("qwen4", qwen4);
    runner.addImport("lanes", lanes);
    const exe = b.addExecutable(.{ .name = "tf-qwen4-paged-cuda-test", .root_module = runner });
    const run = b.addRunArtifact(exe);
    b.step("qwen4-cuda-paged", "Qwen4 paged KV, prefix, rollback and lane CUDA gate").dependOn(&run.step);
}
