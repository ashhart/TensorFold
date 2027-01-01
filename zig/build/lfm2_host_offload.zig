const std = @import("std");

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, strip: bool) void {
    const module = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/lfm2_host_offload_main.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = strip });
    module.addImport("cuda", cuda);
    module.addImport("core", core);
    const exe = b.addExecutable(.{ .name = "tf-lfm2-host-offload", .root_module = module });
    b.step("compile-lfm2-moe-host-offload", "Compile the focused LFM2-MoE mapped embedding/head qualifier without executing a GPU").dependOn(&exe.step);
    const run = b.addRunArtifact(exe);
    b.step("lfm2-moe-host-offload", "Production-size mapped LFM2-MoE head parity and guard qualification").dependOn(&run.step);
}
