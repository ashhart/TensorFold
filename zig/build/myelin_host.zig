//! Myelin's host checks: the rules that keep it exact and refused by default, without a GPU or a model.
const std = @import("std");

pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const step = b.step("test-myelin-host", "Myelin host admission, exactness and signed Hive storage in Debug and ReleaseSafe");
    inline for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const metal = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/schedule_fake_metal.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
        const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
        const module = b.createModule(.{ .root_source_file = b.path("zig/src/core/myelin_host_root.zig"), .target = b.graph.host, .optimize = mode, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });
        const run = b.addRunArtifact(b.addTest(.{ .name = b.fmt("myelin-host-{s}", .{@tagName(mode)}), .root_module = module }));
        step.dependOn(&run.step);
    }
    all.dependOn(step);
}
