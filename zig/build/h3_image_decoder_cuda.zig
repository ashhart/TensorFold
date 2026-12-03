//! MiniMax-H3-Image's image decoder on CUDA: the fatbin via `-Dnvcc` (compile-only without it) and the CLI.
const std = @import("std");

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, opts: @import("options.zig").Cuda, test_step: *std.Build.Step) void {
    // no FMA contraction: the norms', attention's and SwiGLU's fp32 multiply-adds round as the host reference's do
    const image = if (opts.nvcc) |nvcc| @import("cuda_fatbin.zig").fatbin(b, nvcc, b.addSystemCommand(&.{ nvcc, "--version" }).captureStdOut(.{}), .{ .name = "h3_image_decoder", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 }, opts.sms) else b.addWriteFiles().add("h3-image-decoder-compile-only.fatbin", "");
    const makeExe = struct {
        fn build(build_: *std.Build, tgt: std.Build.ResolvedTarget, opt: std.builtin.OptimizeMode, img: std.Build.LazyPath) *std.Build.Step.Compile {
            const cuda = @import("cuda.zig").runtime(build_, tgt, opt, &.{});
            const host = @import("h3_image_decoder.zig").hostImports(build_, tgt, opt);
            const decoder = build_.createModule(.{ .root_source_file = build_.path("zig/src/families/h3/image_decoder_cuda.zig"), .target = tgt, .optimize = opt, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, host[0], host[1] } });
            decoder.addAnonymousImport("fatbin_h3_image_decoder", .{ .root_source_file = img });
            return build_.addExecutable(.{ .name = "tf-h3-image-decoder-cuda", .root_module = build_.createModule(.{ .root_source_file = build_.path("zig/tests/h3_image_decoder_cuda.zig"), .target = tgt, .optimize = opt, .link_libc = true, .imports = &.{
                .{ .name = "h3_image_decoder_cuda", .module = decoder },
            } }) });
        }
    };
    const exe = makeExe.build(b, target, optimize, image);
    b.step("tf-h3-image-decoder-cuda", "MiniMax-H3-Image's image decoder on CUDA: a latent to a PNG, or its self-test").dependOn(&b.addInstallArtifact(exe, .{}).step);
    // a build compiles the Zig side only; nvcc and a CUDA device are needed for the fatbin and the run.
    test_step.dependOn(&makeExe.build(b, target, .debug, image).step);
}
