//! Metal build target for the standalone LTX-2.5 CLI (`tf-ltx2-metal`) and native server module.
const std = @import("std");

/// Attaches the `ltx2_metal` module (and shared `tokenizer` if absent) to Metal `native_engines`.
pub fn attach(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
    sources: *std.Build.Module,
    engines: *std.Build.Module,
) void {
    const tokenizer = engines.import_table.get("tokenizer") orelse blk: {
        const t = b.createModule(.{
            .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .link_libc = true,
        });
        engines.addImport("tokenizer", t);
        break :blk t;
    };
    const ltx2_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ltx2/metal_pipeline.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core", .module = engine },
            .{ .name = "kernel_sources", .module = sources },
            .{ .name = "tokenizer", .module = tokenizer },
            .{ .name = "engine_api", .module = engine.import_table.get("engine_api").? },
        },
    });
    engines.addImport("ltx2_metal", ltx2_mod);
}

pub fn targets(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    metal: *std.Build.Module,
    engine: *std.Build.Module,
    sources: *std.Build.Module,
    tokenizer: *std.Build.Module,
) void {
    const ltx2_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ltx2/metal_pipeline.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core", .module = engine },
            .{ .name = "kernel_sources", .module = sources },
            .{ .name = "tokenizer", .module = tokenizer },
            .{ .name = "engine_api", .module = engine.import_table.get("engine_api").? },
        },
    });
    const run_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/ltx2/metal_run.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "core", .module = engine },
            .{ .name = "ltx2_metal", .module = ltx2_mod },
        },
    });
    const exe = b.addExecutable(.{ .name = "tf-ltx2-metal", .root_module = run_mod });
    const install = b.addInstallArtifact(exe, .{});
    b.installArtifact(exe);
    b.step("ltx2-metal", "Build LTX-2.5 Metal engine verification and generation CLI (tf-ltx2-metal)").dependOn(&install.step);
    b.step("tf-ltx2-metal", "Build tf-ltx2-metal CLI").dependOn(&install.step);
}
