//! Myelin's host checks: the rules that keep it exact and refused by default, without a GPU or a model.
const std = @import("std");

pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/families/qwen3_5/schedule_fake_metal.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    const module = b.createModule(.{ .root_source_file = b.path("zig/src/core/myelin_host_root.zig"), .target = b.graph.host, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources } } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    const step = b.step("test-myelin-host", "Myelin's Day-0 admission, exact-only acceptance, gate inputs and install refusals");
    step.dependOn(&run.step);
    all.dependOn(step);
}
