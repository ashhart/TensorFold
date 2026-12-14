//! The frozen-main oracle alone, as tools/zig/prefill_between_oracle.py adds it to main's build and a candidate's.
const std = @import("std");

/// `test-prefill-between-oracle`: the oracle test file and its rig, rooted at the file so a tree without them runs it.
pub fn steps(b: *std.Build) void {
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "sys", .module = sys }} });
    const oracle = b.createModule(.{ .root_source_file = b.path("zig/src/core/lane_host_between_oracle_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "sys", .module = sys } } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = oracle, .filters = &.{"prefill between: oracle:"} }));
    run.has_side_effects = true; // receipts require fresh printed observations even when the test binary is cached
    b.step("test-prefill-between-oracle", "The frozen-main oracle's events and digests, unset and 0, on this tree").dependOn(&run.step);
}
