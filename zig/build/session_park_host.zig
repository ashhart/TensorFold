//! Turn-boundary session parking: the registry and the store's park in Debug and ReleaseSafe, then the server.
const std = @import("std");

pub fn steps(b: *std.Build, server: *std.Build.Module) void {
    const step = b.step("test-session-park-host", "Turn-boundary session parking, its fail-closed resume and its live counters");
    for ([_]std.builtin.OptimizeMode{ .debug, .safe }) |mode| {
        const registry = b.createModule(.{ .root_source_file = b.path("zig/src/server/session_park.zig"), .target = b.graph.host, .optimize = mode });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = registry })).step);
        const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true });
        const cache = b.createModule(.{ .root_source_file = b.path("zig/src/core/prompt_cache.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cache, .filters = &.{"prompt cache park:"} })).step);
    }
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"session park"} })).step);
}
