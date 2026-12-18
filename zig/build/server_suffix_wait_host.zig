//! Suffix gate leases and the prompt-only wait's backoff and cancel re-sends, in Debug and ReleaseSafe.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    const step = b.step("test-server-suffix-wait-host", "Suffix gate leases and prompt-only wait backoff and cancel re-sends");
    for ([_]std.builtin.OptimizeMode{ .debug, .safe }) |mode| {
        const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
        for ([_][]const u8{ "zig/src/server/suffix_gate.zig", "zig/src/server/prompt_only_wait.zig" }) |root| {
            const tests = b.createModule(.{ .root_source_file = b.path(root), .target = b.graph.host, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "engine_api", .module = api }} });
            step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = tests })).step);
        }
    }
}
