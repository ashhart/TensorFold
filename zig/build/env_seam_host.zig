const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-env-seam-host", "Injectable FixedClock and MemFs seams: idle reclaim, spill cap and SSE keepalive");
    step.dependOn(run(b, optimize));
    if (optimize != .safe) step.dependOn(run(b, .safe));
}

fn run(b: *std.Build, optimize: std.builtin.OptimizeMode) *std.Build.Step {
    // A module root cannot reach `../`, so the reclaim owner comes in as a named module beside the seam root.
    const reclaim = b.createModule(.{
        .root_source_file = b.path("zig/src/core/lane_idle_reclaim.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    // seams_test.zig is the test root: it pulls in root.zig and mem_fs.zig, which core can import std-only.
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/env_seam/seams_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    root.addImport("lane_idle_reclaim", reclaim);
    return &b.addRunArtifact(b.addTest(.{ .root_module = root })).step;
}
