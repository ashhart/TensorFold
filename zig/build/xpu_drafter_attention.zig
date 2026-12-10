//! Host and device qualification of the split-key drafter attention candidate.
const std = @import("std");

pub fn host(b: *std.Build, xpu: *std.Build.Module) void {
    const plan = b.createModule(.{ .root_source_file = b.path("zig/src/xpu/drafter_attention.zig"), .target = b.graph.host });
    const tests = b.addTest(.{ .root_module = plan });
    b.step("test-drafter-attention-xpu-host", "Drafter ring windows and serial-order score staging without devices")
        .dependOn(&b.addRunArtifact(tests).step);
    const empty = b.createModule(.{ .root_source_file = b.addWriteFiles().add("drafter_empty.zig", "pub const bytes = [_]u8{};\npub const bytes128 = [_]u8{};\n") });
    const check = executable(b, xpu, plan, empty);
    b.step("compile-drafter-attention-xpu-host", "Compile the drafter attention device comparison without kernel images")
        .dependOn(&check.step);

    const image = b.option([]const u8, "xpu-drafter-image", "Native drafter attention qualification image built with ocloc");
    const source = b.addWriteFiles();
    const data = if (image) |path| std.Build.LazyPath{ .cwd_relative = path } else blk: {
        const ocloc = b.addSystemCommand(&.{ "ocloc", "compile", "-q", "-file" });
        ocloc.addFileArg(b.path("zig/kernels/xpu/qwen27/drafter_attention.cl"));
        ocloc.addFileInput(b.path("zig/kernels/xpu/qwen27/drafter.cl"));
        ocloc.addArgs(&.{ "-device", "bmg", "-options", "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -I zig/kernels/xpu/qwen27", "-output_no_suffix", "-output", "drafter_attention", "-out_dir" });
        ocloc.setCwd(b.path("."));
        break :blk ocloc.addOutputDirectoryArg("drafter-attention").path(b, "drafter_attention.bin");
    };
    _ = source.addCopyFile(data, "image.bin");
    // dscore4 and dchain_s as the engine runs them: the same drafter.cl at 128 registers a thread
    const ocloc128 = b.addSystemCommand(&.{ "ocloc", "compile", "-q", "-file" });
    ocloc128.addFileArg(b.path("zig/kernels/xpu/qwen27/drafter.cl"));
    ocloc128.addArgs(&.{ "-device", "bmg", "-options", "-cl-std=CL3.0 -cl-intel-128-GRF-per-thread -I zig/kernels/xpu/qwen27", "-output_no_suffix", "-output", "drafter128", "-out_dir" });
    ocloc128.setCwd(b.path("."));
    _ = source.addCopyFile(ocloc128.addOutputDirectoryArg("drafter-attention128").path(b, "drafter128.bin"), "image128.bin");
    const images = b.createModule(.{ .root_source_file = source.add("drafter_image.zig", "pub const bytes align(8) = @embedFile(\"image.bin\").*;\npub const bytes128 align(8) = @embedFile(\"image128.bin\").*;\n") });
    const runner = executable(b, xpu, plan, images);
    b.step("xpu-drafter-attention-contract", "Build the split-key drafter attention byte comparison for an Arc Pro B70")
        .dependOn(&b.addInstallArtifact(runner, .{}).step);
}

fn executable(b: *std.Build, xpu: *std.Build.Module, plan: *std.Build.Module, images: *std.Build.Module) *std.Build.Step.Compile {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/tests/xpu/drafter_attention.zig"),
        .target = b.graph.host,
        .link_libc = true,
        .imports = &.{ .{ .name = "xpu", .module = xpu }, .{ .name = "plan", .module = plan }, .{ .name = "images", .module = images } },
    });
    return b.addExecutable(.{ .name = "tf-xpu-drafter-attention", .root_module = root });
}
