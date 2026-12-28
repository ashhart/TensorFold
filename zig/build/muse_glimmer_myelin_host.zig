//! Muse Glimmer's optional Myelin hook on the host: this build's options, then with and without a bridge.
const std = @import("std");

/// Debug and ReleaseSafe; `real` is skipped when it names a bridge only the tf-myelin package holds.
pub fn steps(b: *std.Build, real: *std.Build.Module, real_has_bridge: bool, all: *std.Build.Step) void {
    const step = b.step("test-muse-glimmer-myelin-host", "Muse Glimmer --myelin: refused without a bridge, attached and detached through one");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/myelin_api.zig"), .target = b.graph.host, .optimize = mode });
        const fake = b.createModule(.{
            .root_source_file = b.path("zig/tests/muse_glimmer_myelin_fake_bridge.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .imports = &.{.{ .name = "myelin_api", .module = api }},
        });
        for ([_]?[2]bool{ null, .{ true, false }, .{ true, true } }) |variant| {
            if (variant == null and real_has_bridge) continue;
            const opts = if (variant) |v| options(b, v[0], v[1]) else real;
            const adapter = b.createModule(.{
                .root_source_file = b.path("zig/src/native/muse_glimmer_myelin.zig"),
                .target = b.graph.host,
                .optimize = mode,
                .imports = &.{.{ .name = "myelin_build_options", .module = opts }},
            });
            if (variant) |v| if (v[1]) adapter.addImport("tf_myelin_muse_glimmer", fake);
            const root = b.createModule(.{
                .root_source_file = b.path("zig/tests/muse_glimmer_myelin_host_test.zig"),
                .target = b.graph.host,
                .optimize = mode,
                .imports = &.{
                    .{ .name = "myelin_build_options", .module = opts },
                    .{ .name = "muse_glimmer_myelin", .module = adapter },
                    .{ .name = "myelin_api", .module = api },
                },
            });
            root.addAnonymousImport("muse_glimmer_metal_src", .{ .root_source_file = b.path("zig/src/native/muse_glimmer_metal.zig") });
            step.dependOn(&b.addRunArtifact(b.addTest(.{ .name = "muse-glimmer-myelin-host", .root_module = root })).step);
        }
    }
    all.dependOn(step);
}

fn options(b: *std.Build, enabled: bool, bridge: bool) *std.Build.Module {
    const o = b.addOptions();
    o.addOption(bool, "enabled", enabled);
    o.addOption(bool, "has_hive_v1", false);
    o.addOption(bool, "has_league", false);
    o.addOption(bool, "has_muse_glimmer", bridge);
    o.addOption([]const u8, "package", "tf_myelin");
    return o.createModule();
}

/// Always type-check Q4_K. The optional companion adds the real Myelin host.
pub fn compileMetalHosts(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    mods: anytype,
    empty: std.Build.LazyPath,
    has_bridge: bool,
) void {
    @import("muse_glimmer_q4k_host.zig").compileMetal(b, target, mods.metal, mods.engine, mods.lanes);
    if (!has_bridge) return;
    const bytes = @import("metal_targets.zig").embedded(b, empty, "muse_glimmer.metallib");
    const api = mods.engine.import_table.get("engine_api").?;
    const family = @import("metal_muse_glimmer.zig").module(b, target, .debug, mods.metal, mods.engine, mods.lanes);
    const native = b.createModule(.{
        .root_source_file = b.path("zig/src/native/muse_glimmer_metal.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = mods.metal },
            .{ .name = "muse_glimmer", .module = family },
            .{ .name = "muse_glimmer_metallib", .module = bytes },
            .{ .name = "engine_api", .module = api },
            .{ .name = "tensorfold", .module = mods.engine },
            .{ .name = "automatic_lanes", .module = mods.engine.import_table.get("automatic_lanes").? },
        },
    });
    const root = b.createModule(.{
        .root_source_file = b.path("zig/tests/muse_glimmer_myelin_compile.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "native", .module = native }, .{ .name = "engine_api", .module = api } },
    });
    const object = b.addObject(.{ .name = "muse-glimmer-myelin", .root_module = root });
    b.step("compile-muse-glimmer-myelin-metal", "Type-check Muse Glimmer with the real tf-myelin bridge for macOS").dependOn(&object.step);
}
