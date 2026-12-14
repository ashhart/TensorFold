//! Ling's CUDA family for the test runner, and tf-ling-vision: the Qwen tower on Ling-3.2's reference inputs.
const std = @import("std");

pub fn targets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    qwen_vision: *std.Build.Module,
    runner: *std.Build.Module,
) void {
    const glm = runner.import_table.get("glm_cuda").?;
    runner.addImport("ling_cuda", @import("cuda_engines.zig").lingCuda(b, target, optimize, cuda, core, lanes, glm, qwen_vision));
    const rope_src = b.path("zig/src/families/ling/vision_rope.zig");
    const rope = b.createModule(.{ .root_source_file = rope_src, .target = target });
    const main = b.createModule(.{
        .root_source_file = b.path("zig/tests/ling_vision_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "qwen_vision", .module = qwen_vision },
            .{ .name = "ling_vision", .module = rope },
        },
    });
    const exe = b.addExecutable(.{ .name = "tf-ling-vision", .root_module = main });
    b.step("tf-ling-vision", "Ling-3.2's tower, preprocessing and 3D positions against the checkpoint's own outputs")
        .dependOn(&b.addInstallArtifact(exe, .{}).step);
}
