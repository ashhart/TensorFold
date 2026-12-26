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
