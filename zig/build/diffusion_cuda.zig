//! Shared diffusion_cuda build module forwarding diffusion fatbins from the cuda runtime module.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/diffusion_cuda/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "cuda", .module = cuda }},
    });
    if (cuda.import_table.get("sys")) |sys_mod| mod.addImport("sys", sys_mod);
    const names = [_][]const u8{
        "fatbin_qwen_image",
        "fatbin_qwen_image_vae",
        "fatbin_qwen_image_nvfp4",
        "fatbin_ideogram46",
        "fatbin_ideogram46_vae",
        "fatbin_ideogram46_nvfp4",
        "fatbin_ltx2_dit",
        "fatbin_ltx2_vae",
        "fatbin_ltx2_audio",
    };
    for (names) |name| {
        if (cuda.import_table.get(name)) |m| mod.addImport(name, m);
    }
    return mod;
}
