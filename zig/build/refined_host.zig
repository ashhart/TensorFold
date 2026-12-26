const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const step = b.step("test-refined-host", "Zero-cost comptime refinement types and serving-config boundary admission");
    step.dependOn(run(b, optimize));
    if (optimize != .safe) step.dependOn(run(b, .safe));
}

fn run(b: *std.Build, optimize: std.builtin.OptimizeMode) *std.Build.Step {
    // The test file is the root so root.zig stays std-only and core can reference it without test-only imports.
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/refined/refined_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const tests = b.addTest(.{ .name = b.fmt("refined-{t}", .{optimize}), .root_module = module });
    return &b.addRunArtifact(tests).step;
}
