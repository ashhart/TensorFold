//! The Looped Flash-Next overlay (--loop-adapter) host side: its tests and the real-checkpoint reference run.
const std = @import("std");

pub fn tests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target });
    const root = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/loop_adapter_test.zig"), .target = target, .imports = &.{.{ .name = "core", .module = core }} });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    b.step("test-flashnext-loop-adapter-host", "Flash Next loop adapter: sidecar, layer order, slots, fold and CPU reference").dependOn(&run.step);
    test_step.dependOn(&run.step);
    const check = b.addExecutable(.{ .name = "flashnext-loop-adapter-check", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/flashnext_loop_adapter_check.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "core", .module = core }},
    }) });
    const put = b.addInstallArtifact(check, .{});
    b.step("flashnext-loop-adapter-check", "Install zig-out/bin/flashnext-loop-adapter-check <ckpt.safetensors> <dir>").dependOn(&put.step);
}

pub fn group(b: *std.Build) void {
    const step = b.step("test-flashnext-loop-host", "Flash Next loop adapter, penalties, snapshots, graphs and startup refusals without a GPU");
    for ([_][]const u8{
        "test-flashnext-loop-adapter-host",
        "test-flashnext-cuda-penalties-host",
        "test-flashnext-loop-snap-host",
        "test-flashnext-loop-graphs-host",
        "test-flashnext-loop-refusal-host",
    }) |name| step.dependOn(&b.top_level_steps.get(name).?.step);
}
