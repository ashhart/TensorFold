//! Muse Glimmer 1.5 Metal module, metallib, parity check, and test wiring.
const std = @import("std");
const embedded = @import("metal_targets.zig").embedded;
const embeddedDual = @import("metal_targets.zig").embeddedDual;
const lists = @import("metal_source_lists.zig");

pub fn metallib(b: *std.Build, flags: []const []const u8) std.Build.LazyPath {
    const link = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metallib", "-o" });
    const out = link.addOutputFileArg("muse_glimmer.metallib");
    for (lists.muse_glimmer_kernels) |name| {
        const cc = b.addSystemCommand(&.{ "xcrun", "-sdk", "macosx", "metal" });
        cc.addArgs(flags);
        cc.addPrefixedDirectoryArg("-I", b.path(lists.muse_glimmer_dir));
        for (lists.muse_glimmer_headers) |hdr| cc.addFileInput(b.path(b.fmt("{s}/{s}", .{ lists.muse_glimmer_dir, hdr })));
        cc.addArg("-c");
        cc.addFileArg(b.path(b.fmt("{s}/{s}", .{ lists.muse_glimmer_dir, name })));
        cc.addArg("-o");
        link.addFileArg(cc.addOutputFileArg(b.fmt("mg_{s}.air", .{std.fs.path.stem(name)})));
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
    const mg = b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer/muse_glimmer.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core_bridge", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/families/muse_glimmer/core_bridge.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "core", .module = engine }},
            }) },
        },
    });
    mg.addImport("lanes", lanes);
    return mg;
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
    const mg_lib = metallib(b, flags);
    b.getInstallStep().dependOn(&b.addInstallFile(mg_lib, "lib/muse_glimmer.metallib").step);
    const mg_mod = module(b, target, optimize, metal, engine, lanes);
    const mg_bytes = embedded(b, if (shaders) mg_lib else no_shaders, "muse_glimmer.metallib");
    engines.addImport("muse_glimmer", mg_mod);
    engines.addImport("muse_glimmer_metallib", mg_bytes);

    const check_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/muse_glimmer/check.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "muse_glimmer", .module = mg_mod },
            .{ .name = "muse_glimmer_metallib", .module = mg_bytes },
        },
    });
    const check_exe = b.addExecutable(.{ .name = "tf-muse-glimmer-check", .root_module = check_mod });
    b.installArtifact(check_exe);
    const check_step = b.step("tf-muse-glimmer-check", "Muse Glimmer 1.5 live parity check and throughput benchmark");
    check_step.dependOn(&b.addInstallArtifact(check_exe, .{}).step);
    if (no_compiler) |fail| check_step.dependOn(fail);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer/test_root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "muse_glimmer", .module = mg_mod },
            .{ .name = "muse_glimmer_metallib", .module = mg_bytes },
            .{ .name = "lanes", .module = lanes },
        },
    });
    const mg_run = b.addRunArtifact(b.addTest(.{ .root_module = test_mod }));
    const fix_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/muse_glimmer/fixtures_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "muse_glimmer", .module = mg_mod }},
    });
    const fix_run = b.addRunArtifact(b.addTest(.{ .root_module = fix_mod }));
    const snap_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer/snapshot_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "muse_glimmer", .module = mg_mod }},
    });
    const snap_run = b.addRunArtifact(b.addTest(.{ .root_module = snap_mod }));
    b.step("test-muse-glimmer-snapshot-host", "Muse Glimmer 1.5 pure-CPU prompt-cache snapshot unit tests").dependOn(&snap_run.step);
    const q4_head_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer/dflash2_q4_head_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "muse_glimmer", .module = mg_mod },
        },
    });
    const q4_head_run = b.addRunArtifact(b.addTest(.{ .root_module = q4_head_mod }));
    b.step("test-muse-glimmer-dflash2-q4-host", "Muse Glimmer 1.5 pure-CPU batched Q4 lm_head selector unit tests").dependOn(&q4_head_run.step);
    const mg_test_step = b.step("test-muse-glimmer", "Muse Glimmer 1.5 host and Metal 4 parity unit tests");
    mg_test_step.dependOn(&mg_run.step);
    mg_test_step.dependOn(&fix_run.step);
    test_step.dependOn(&mg_run.step);
    test_step.dependOn(&fix_run.step);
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
    engines.addImport("muse_glimmer", module(b, target, .fast, metal, engine, lanes));
    const mod = if (!shaders)
        embedded(b, no_shaders, "muse_glimmer.metallib")
    else if (m4_flags) |mf|
        embeddedDual(b, metallib(b, base_flags), metallib(b, mf), "muse_glimmer.metallib", "muse_glimmer_metal4.metallib")
    else
        embedded(b, metallib(b, base_flags), "muse_glimmer.metallib");
    engines.addImport("muse_glimmer_metallib", mod);
}
