const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const step = b.step("test-inflight-prefix-host", "In-flight prefix joins, handoff, audit isolation and allocation rollback");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const module = b.createModule(.{
            .root_source_file = b.path("zig/src/core/inflight_prefix/root.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        const tests = b.addTest(.{ .name = b.fmt("inflight-prefix-{s}", .{@tagName(mode)}), .root_module = module });
        step.dependOn(&b.addRunArtifact(tests).step);
    }
    all.dependOn(step);
}
