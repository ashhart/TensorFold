//! GLM-5.3 on MLX affine weights (glm_ax) host checks (no GPU).
const std = @import("std");

pub fn tests(b: *std.Build, target: std.Build.ResolvedTarget, test_step: *std.Build.Step) void {
    const m = b.createModule(.{
        .root_source_file = b.path("zig/src/glm_ax_host_test.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"glm_ax:"} }));
    run.has_side_effects = true; // the folder TF_GLM_AX_PACK names is not a cached input
    b.step("test-glm-ax-host", "GLM-5.3 MLX 4-bit family package: config, weight map, folder admission and named refusals").dependOn(&run.step);
    test_step.dependOn(&run.step);
}
