//! MiniMax-H3-Image's prompt path on CUDA: tf-h3-image-prompt-cuda, its kernel image built by `-Dnvcc` or compile-only
const std = @import("std");

/// `zig build tf-h3-image-prompt-cuda`: a prompt to the refiner's text rows on CUDA, and its synthetic selftest
pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, opts: @import("options.zig").Cuda, test_step: *std.Build.Step) void {
    const image = if (opts.nvcc) |nvcc|
        @import("cuda_fatbin.zig").fatbin(b, nvcc, b.addSystemCommand(&.{ nvcc, "--version" }).captureStdOut(.{}), .{ .name = "h3_image_prompt", .flags = &.{"-O3"}, .min_sm = 80 }, opts.sms)
    else
        b.addWriteFiles().add("h3-image-prompt-compile-only.fatbin", "");
    const core = @import("h3_host.zig").coreModule(b, target);
    const makePair = struct {
        fn build(build_: *std.Build, tgt: std.Build.ResolvedTarget, opt: std.builtin.OptimizeMode, core_mod: *std.Build.Module, img: std.Build.LazyPath) struct { prompt: *std.Build.Module, tool: *std.Build.Module } {
            const cuda = @import("cuda.zig").runtime(build_, tgt, opt, &.{});
            const prompt = build_.createModule(.{
                .root_source_file = build_.path("zig/src/families/h3/prompt_cuda.zig"),
                .target = tgt,
                .optimize = opt,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "cuda", .module = cuda },
                    .{ .name = "core", .module = core_mod },
                },
            });
            prompt.addAnonymousImport("fatbin_h3_image_prompt", .{ .root_source_file = img });
            const tool = build_.createModule(.{
                .root_source_file = build_.path("zig/tests/h3_image_prompt_cuda.zig"),
                .target = tgt,
                .optimize = opt,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "h3_prompt_cuda", .module = prompt },
                    .{ .name = "tokenizer", .module = build_.createModule(.{ .root_source_file = build_.path("zig/src/core/tokenizer/tokenizer.zig"), .target = tgt, .optimize = opt, .link_libc = true }) },
                    .{ .name = "core", .module = core_mod },
                    .{ .name = "moss_noise", .module = build_.createModule(.{ .root_source_file = build_.path("zig/src/families/moss_image/noise.zig"), .target = tgt, .optimize = opt, .imports = &.{.{ .name = "core", .module = core_mod }} }) },
                },
            });
            return .{ .prompt = prompt, .tool = tool };
        }
    };
    const release = makePair.build(b, target, optimize, core, image);
    const exe = b.addExecutable(.{ .name = "tf-h3-image-prompt-cuda", .root_module = release.tool });
    b.step("tf-h3-image-prompt-cuda", "MiniMax-H3-Image's prompt to its text rows on CUDA: Qwen3-VL to layer 50, the token refiner").dependOn(&b.addInstallArtifact(exe, .{}).step);
    const host_check = makePair.build(b, target, .debug, core, image);
    const check_exe = b.addExecutable(.{ .name = "tf-h3-image-prompt-cuda", .root_module = host_check.tool });
    test_step.dependOn(&check_exe.step);
    const prompt_test = b.addRunArtifact(b.addTest(.{ .root_module = host_check.prompt }));
    test_step.dependOn(&prompt_test.step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host_check.tool })).step);
    if (b.top_level_steps.get("test-h3-image-prompt")) |s| s.step.dependOn(&prompt_test.step);
}
