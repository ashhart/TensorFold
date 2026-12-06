//! ERNIE 5.5's served CUDA family module and its GPU-free host tests.
const std = @import("std");

pub fn module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    api: *std.Build.Module,
) *std.Build.Module {
    const st = b.createModule(.{ .root_source_file = b.path("zig/src/families/ernie5_5/st.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} });
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/ernie5_5/serve.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "engine_api", .module = api },
            .{ .name = "safetensors", .module = st },
        },
    });
}

pub fn host(b: *std.Build, m: *std.Build.Module, all: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    run.has_side_effects = true;
    b.step("test-ernie5_5-serve-host", "ERNIE 5.5's served CUDA family entry without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
}
