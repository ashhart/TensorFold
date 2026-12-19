const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/glp_steer/root.zig"),
        .target = b.graph.host,
        .optimize = if (b.user_input_options.contains("optimize")) optimize else .Debug,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    run.has_side_effects = true;
    b.step("test-glp-steer-host", "GLP integrity, exact FP32 admission and BF16 rounding boundary")
        .dependOn(&run.step);
}
