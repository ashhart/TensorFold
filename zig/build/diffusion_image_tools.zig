//! Diffusion image CUDA tools (MOSS-Image, Qwen-Image-2.1 and Ideogram 4.6).
const std = @import("std");

pub fn install(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: ?bool, cuda: *std.Build.Module, core: *std.Build.Module, runner: *std.Build.Module) void {
    runner.addImport("diffusion_cuda", @import("diffusion_cuda.zig").module(b, target, optimize, cuda));
    @import("moss_image_tools.zig").install(b, target, optimize, strip orelse false, cuda, core);
    @import("qwen_image_tools.zig").install(b, target, optimize, strip, cuda, core);
    @import("ideogram46_tools.zig").install(b, target, optimize, strip, cuda, core);
    @import("ltx2_tools.zig").install(b, target, optimize, strip, cuda, core);
}
