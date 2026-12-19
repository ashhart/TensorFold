//! Focused cache and HTTP lifecycle checks in both checked optimization modes, without listening sockets.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    inline for (.{ .{ "debug", std.builtin.OptimizeMode.Debug }, .{ "safe", std.builtin.OptimizeMode.ReleaseSafe } }) |mode| {
        const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = mode[1], .link_libc = true });
        const server = @import("server.zig").plain(b, "zig/src/server/root.zig", b.graph.host, mode[1], lanes);
        const api = server.import_table.get("engine_api").?;
        b.step("test-imprint-forget-unit-" ++ mode[0], "Only the prefix forgetting core regressions").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"forget one:"} })).step);
        const check = b.step("test-imprint-forget-" ++ mode[0], "Per-conversation forgetting, exactness, isolation and HTTP refusals");
        check.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{ "imprint forget:", "keyless_destructive_test.", "auth_scope_test.", "cache_salt_test.", "cache_flush_test." } })).step);
        check.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{ "forget one:", "rows_", "prompt_cache", "prompt_radix" } })).step);
    }
}
