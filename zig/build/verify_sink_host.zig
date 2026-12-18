//! The verify sink contract, TF_VERIFY_SINK_AUDIT and planted faults on the host reference step, without devices.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/verify_sink_host_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    m.addImport("sys", b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true }));
    b.step("test-verify-sink-host", "Per-pool verify sink rows and the TF_VERIFY_SINK_AUDIT canary audit with planted faults, without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
}
