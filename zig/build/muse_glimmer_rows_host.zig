//! Muse Glimmer #12100 host tests: verify-pass NAX EXL3 launch rows keep the SK=8 order (Debug, ReleaseSafe).
const std = @import("std");

pub fn add(b: *std.Build) void {
    const step = b.step("test-muse-glimmer-rows-host", "Muse Glimmer 1..8-stream verify passes keep solo EXL3 bits (#12100)");
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const launch = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_nax_launch.zig"), .target = b.graph.host, .optimize = mode });
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/families/muse_glimmer/exl3_rows_test.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .imports = &.{.{ .name = "muse_glimmer", .module = bridge(b, mode, launch) }},
        });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = launch })).step);
    }
}

/// `muse_glimmer` with only the launch-rows files, so the test imports them as test_root's Metal build does.
fn bridge(b: *std.Build, mode: std.builtin.OptimizeMode, launch: *std.Build.Module) *std.Build.Module {
    const rows = b.createModule(.{ .root_source_file = b.path("zig/src/families/muse_glimmer/exl3_rows.zig"), .target = b.graph.host, .optimize = mode });
    return b.createModule(.{
        .root_source_file = b.addWriteFiles().add("muse-glimmer-rows.zig", "pub const exl3_rows = @import(\"exl3_rows\");\npub const exl3_nax_launch = @import(\"exl3_nax_launch\");\n"),
        .target = b.graph.host,
        .optimize = mode,
        .imports = &.{ .{ .name = "exl3_rows", .module = rows }, .{ .name = "exl3_nax_launch", .module = launch } },
    });
}
