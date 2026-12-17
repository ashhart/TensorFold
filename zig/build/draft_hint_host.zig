//! Serving hint requests and the shared proposer checked in both host safety modes.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    const all = b.step("test-serving-draft-hint-host", "Non-binding serving hints, exact tokens, no masks and cleanup");
    inline for (.{ .debug, .safe }) |mode| {
        const lanes = b.createModule(.{
            .root_source_file = b.path("zig/src/core/lanes/lanes.zig"),
            .target = b.graph.host,
            .optimize = mode,
            .link_libc = true,
        });
        const server = @import("server.zig").plain(b, "zig/src/server/draft_hint_test.zig", b.graph.host, mode, lanes);
        const step = b.step("test-serving-draft-hint-" ++ @tagName(mode) ++ "-host", "Serving hint tests without sockets or devices");
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"serving draft hint:"} })).step);
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lanes, .filters = &.{"draft hint:"} })).step);
        all.dependOn(step);
    }
}
