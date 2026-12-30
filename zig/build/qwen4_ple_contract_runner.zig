const std = @import("std");

pub fn add(b: *std.Build, runner: *std.Build.Step.Compile) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/qwen4_ple_qualification.zig"),
        .target = runner.root_module.resolved_target.?,
        .optimize = runner.root_module.optimize.?,
        .link_libc = true,
    });
    for ([_][]const u8{ "cuda", "core", "qwen4", "lanes" }) |name|
        root.addImport(name, runner.root_module.import_table.get(name).?);
    const executable = b.addExecutable(.{ .name = "tf-cuda-qwen4-ple", .root_module = root });
    b.step("install-qwen4-ple-contract-runner", "Install the focused Qwen4 CUDA PLE and serving qualification runner").dependOn(&b.addInstallArtifact(executable, .{}).step);
}
