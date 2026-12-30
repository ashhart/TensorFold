//! GLM-5.4 (glm_loop) Metal module, metallib, parity check CLI, and test wiring.
const std = @import("std");
const embedded = @import("metal_targets.zig").embedded;
const embeddedDual = @import("metal_targets.zig").embeddedDual;
const lists = @import("metal_source_lists.zig");

pub fn metallib(b: *std.Build, flags: []const []const u8) std.Build.LazyPath {
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "-o" });
    const out = link.addOutputFileArg("glm_loop.metallib");
    for (lists.glm_loop_kernels) |name| {
        const cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal" });
        cc.addArgs(flags);
        cc.addPrefixedDirectoryArg("-I", b.path(lists.glm_loop_dir));
        for (lists.glm_loop_headers) |hdr| cc.addFileInput(b.path(b.fmt("{s}/{s}", .{ lists.glm_loop_dir, hdr })));
        cc.addArg("-c");
        cc.addFileArg(b.path(b.fmt("{s}/{s}", .{ lists.glm_loop_dir, name })));
        cc.addArg("-o");
        link.addFileArg(cc.addOutputFileArg(b.fmt("gl_{s}.air", .{std.fs.path.stem(name)})));
    }
    return out;
}

pub fn module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
    lanes: *std.Build.Module,
) *std.Build.Module {
    const gl = b.createModule(.{
        .root_source_file = b.path("zig/src/families/glm_loop/glm_loop.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core_bridge", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/families/glm_loop/core_bridge.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "core", .module = engine }},
            }) },
        },
    });
    gl.addImport("lanes", lanes);
    if (engine.import_table.get("fabric")) |fab| gl.addImport("fabric", fab);
    return gl;
}

pub fn addTargets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
    lanes: *std.Build.Module,
    engines: *std.Build.Module,
    test_step: *std.Build.Step,
    flags: []const []const u8,
    shaders: bool,
    no_shaders: std.Build.LazyPath,
    no_compiler: ?*std.Build.Step,
) void {
    const gl_lib = metallib(b, flags);
    b.getInstallStep().dependOn(&b.addInstallFile(gl_lib, "lib/glm_loop.metallib").step);
    const gl_mod = module(b, target, optimize, metal, engine, lanes);
    const gl_bytes = embedded(b, if (shaders) gl_lib else no_shaders, "glm_loop.metallib");
    engines.addImport("glm_loop", gl_mod);
    engines.addImport("glm_loop_metallib", gl_bytes);

    const check_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/glm_loop/check.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "glm_loop", .module = gl_mod },
            .{ .name = "glm_loop_metallib", .module = gl_bytes },
        },
    });
    const check_exe = b.addExecutable(.{ .name = "tf-glm-loop-check", .root_module = check_mod });
    b.installArtifact(check_exe);
    const check_step = b.step("tf-glm-loop-check", "GLM-5.4 (glm_loop) live parity check and throughput benchmark");
    check_step.dependOn(&b.addInstallArtifact(check_exe, .{}).step);
    if (no_compiler) |fail| check_step.dependOn(fail);

    const worker_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/glm_loop/worker.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "glm_loop", .module = gl_mod },
            .{ .name = "glm_loop_metallib", .module = gl_bytes },
            .{ .name = "fabric", .module = engine.import_table.get("fabric").? },
        },
    });
    const worker_exe = b.addExecutable(.{ .name = "tf-glm-loop-worker", .root_module = worker_mod });
    b.installArtifact(worker_exe);
    const worker_step = b.step("tf-glm-loop-worker", "GLM-5.4 (glm_loop) Rank-1 Thunderbolt 5 RDMA MoE worker");
    worker_step.dependOn(&b.addInstallArtifact(worker_exe, .{}).step);
    if (no_compiler) |fail| worker_step.dependOn(fail);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/glm_loop/test_root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "glm_loop", .module = gl_mod },
            .{ .name = "glm_loop_metallib", .module = gl_bytes },
        },
    });
    const gl_run = b.addRunArtifact(b.addTest(.{ .root_module = test_mod }));
    const gl_unit_run = b.addRunArtifact(b.addTest(.{ .root_module = gl_mod }));
    const gl_test_step = b.step("test-glm-loop", "GLM-5.4 (glm_loop) host and Metal unit tests");
    gl_test_step.dependOn(&gl_run.step);
    gl_test_step.dependOn(&gl_unit_run.step);
    if (no_compiler) |fail| gl_test_step.dependOn(fail);
    test_step.dependOn(&gl_run.step);
    test_step.dependOn(&gl_unit_run.step);
}

/// Cross-platform host unit tests for glm_loop config and DFlash2 taps/config/ABI (no Metal device).
pub fn hostStep(b: *std.Build, lanes: *std.Build.Module, step: *std.Build.Step) void {
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = b.graph.host, .link_libc = true });
    const unit = b.createModule(.{
        .root_source_file = b.path("zig/src/families/glm_loop/glm_loop.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "lanes", .module = lanes },
        },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = unit }));
    b.step("test-glm-loop-dflash2-host", "GLM-5.4 DFlash2 config, kernel ABI, and TapStore host unit tests without devices").dependOn(&run.step);
    step.dependOn(&run.step);
}

pub fn addDist(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
    lanes: *std.Build.Module,
    engines: *std.Build.Module,
    base_flags: []const []const u8,
    m4_flags: ?[]const []const u8,
    shaders: bool,
    no_shaders: std.Build.LazyPath,
) void {
    engines.addImport("glm_loop", module(b, target, .ReleaseFast, metal, engine, lanes));
    const mod = if (!shaders)
        embedded(b, no_shaders, "glm_loop.metallib")
    else if (m4_flags) |mf|
        embeddedDual(b, metallib(b, base_flags), metallib(b, mf), "glm_loop.metallib", "glm_loop_metal4.metallib")
    else
        embedded(b, metallib(b, base_flags), "glm_loop.metallib");
    engines.addImport("glm_loop_metallib", mod);
}
