//! TENSORFOLD_PREFILL_BETWEEN's lane host tests on any host (no device); the full api test binary also runs them.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "sys", .module = sys }} });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "sys", .module = sys } } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"prefill between:"} }));
    const step = b.step("test-prefill-between-host", "A long prompt's whole chunks a visit beside decoders, up to a row bound; replies unchanged");
    step.dependOn(&run.step);
    const files = [_][]const u8{ "build.zig", "zig/build/prefill_between_host.zig", "zig/build/prefill_between_oracle.zig", "zig/src/core/lane_host.zig", "zig/src/core/lane_host_between.zig", "zig/src/core/lane_host_between_oracle_test.zig", "zig/src/core/lane_host_between_rig.zig", "zig/src/core/lane_host_between_served_test.zig", "zig/src/core/lane_host_between_test.zig", "zig/src/core/lane_host_env.zig", "zig/src/core/lane_host_fill.zig", "zig/src/core/lane_host_share_test.zig", "zig/src/platform/environment_prefill_between_valid.zig", "zig/src/platform/environment_safe_rules.zig", "zig/src/platform/environment_valid_cases.zig", "zig/src/server/cli.zig" }; // every Zig file the change touches
    var paths: [files.len]std.Build.LazyPath = undefined;
    for (&paths, files) |*p, f| p.* = b.path(f);
    step.dependOn(&b.addFmt(.{ .paths = &paths, .check = true }).step);
}
