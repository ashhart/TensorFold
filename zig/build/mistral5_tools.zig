//! Standalone CUDA tool for Mistral 5 NemoChonk (tf-mistral5): Nano 95B & Flash 422B.
const std = @import("std");

pub fn install(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: ?bool,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    tokenizer: *std.Build.Module,
) void {
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/mistral5/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "tokenizer", .module = tokenizer },
        },
    });
    const exe = b.addExecutable(.{ .name = "tf-mistral5", .root_module = exe_mod });
    const inst = b.addInstallArtifact(exe, .{});

    // Compile m5_kernels.cu -> zig-out/fatbin/m5_kernels.fatbin via nvcc
    const nvcc_cmd = b.addSystemCommand(&.{
        "/usr/local/cuda/bin/nvcc",
        "--fatbin",
        "-O3",
        "-gencode",
        "arch=compute_121a,code=sm_121a",
        "-o",
    });
    const fatbin_out = nvcc_cmd.addOutputFileArg("m5_kernels.fatbin");
    nvcc_cmd.addFileArg(b.path("zig/kernels/cuda/m5_kernels.cu"));
    const inst_fb = b.addInstallFile(fatbin_out, "fatbin/m5_kernels.fatbin");

    const step = b.step("mistral5-cuda", "Build tf-mistral5 native CUDA Mistral 5 NemoChonk engine");
    step.dependOn(&inst.step);
    step.dependOn(&inst_fb.step);
}
